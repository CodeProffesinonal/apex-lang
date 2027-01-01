//! Writes a checked module as LLVM IR text.
//!
//! Layout: every field of a `soa` is its own 64-byte aligned heap buffer. A borrowed `soa` is passed as one `noalias`
//! pointer per column plus the length, so LLVM never has to prove that two columns are separate.
//!
//! A `soa` that grows has its length, the length it has room for and its column pointers in a header on the stack. Any
//! statement that does not change the length reads those once, and then works with the columns like with any others.
//!
//! Every operation is defined: integers wrap, shift amounts wrap at the bit width, float-to-integer casts saturate,
//! and a bad index or an integer division by zero stops the program. The one exception is an index inside `simd for`,
//! which is not checked on the CPU.
//!
//! A `simd for` around another `for` runs in batches that fit in the cache, see `simd_loop`.
//!
//! A `parallel for` becomes a function that runs one chunk of the loop, called by the thread pool in
//! `PARALLEL_RUNTIME`.
//!
//! A `gpu for` is written twice: as a `parallel for`, and as a kernel in a second module that `main.rs` has clang turn
//! into PTX. While the program runs, `runtime/gpu.ll` decides which of the two is used. It also leaves columns on the
//! card. Functions that can start such a loop therefore call `apx.gpu.host` before they use one, see `Writer::touch`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;
use std::rc::Rc;

use crate::ast::{BinaryOp, UnaryOp};
use crate::comptime::Value;
use crate::diagnostics::Span;
use crate::ir::*;
use crate::source::Source;

/// What differs between operating systems. LLVM drops the parts that a program does not use.
const SYSTEM: &str = if cfg!(windows) { include_str!("runtime/windows.ll") } else { include_str!("runtime/linux.ll") };

/// How the lines of a `print` end.
const NEW_LINE: &str = if cfg!(windows) { "\r\n" } else { "\n" };

// Functions are named `@apx.<name>`. The second dot keeps these helpers apart from any name a program can use.
const RUNTIME: &str = r#"
declare void @exit(i32) noreturn
declare i32 @atexit(ptr)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

@apx.rt.true = private constant [5 x i8] c"true\00"
@apx.rt.false = private constant [6 x i8] c"false\00"
@apx.rt.no_memory = private constant [22 x i8] c"error: out of memory\0A\00"

@apx.rt.failing = internal global i8 0
; A parallel loop is running.
@apx.rt.busy = internal global i8 0

; Prints a message to stderr and stops the program with exit code 101. When several threads fail, the first one reports.
define internal void @apx.rt.fail(ptr %message, i64 %a, i64 %b) cold noinline noreturn {
  %failing = atomicrmw xchg ptr @apx.rt.failing, i8 1 seq_cst
  %first = icmp eq i8 %failing, 0
  br i1 %first, label %report, label %wait
wait:
  call void @apx.os.rest()
  br label %wait
report:
  call void @apx.os.complain(ptr %message, i64 %a, i64 %b)
  call void @exit(i32 101)
  unreachable
}

; Zeroed memory at a multiple of 64. The pointer that `free` needs is kept in the 8 bytes before it.
; `%stagger`, also a multiple of 64, moves the start. Large blocks otherwise all begin at the same offset within a
; page, where the CPU confuses stores to one column with loads from another. In `apex bench` that made one run in ten
; take 60% longer.
define internal noalias align 64 ptr @apx.rt.alloc(i64 %bytes, i64 %stagger) noinline {
  %extra = add i64 %stagger, 64
  %size = add i64 %bytes, %extra
  %raw = call ptr @calloc(i64 1, i64 %size)
  %failed = icmp eq ptr %raw, null
  br i1 %failed, label %none, label %some
none:
  call void @apx.rt.fail(ptr @apx.rt.no_memory, i64 0, i64 0)
  unreachable
some:
  %address = ptrtoint ptr %raw to i64
  %past = and i64 %address, 63
  %skip = sub i64 %extra, %past
  %buffer = getelementptr inbounds i8, ptr %raw, i64 %skip
  %header = getelementptr inbounds i8, ptr %buffer, i64 -8
  store ptr %raw, ptr %header, align 8
  ret ptr %buffer
}

; A `soa` that never grew has no buffers.
define internal void @apx.rt.free(ptr %buffer) noinline {
  %none = icmp eq ptr %buffer, null
  br i1 %none, label %end, label %some
some:
  %header = getelementptr inbounds i8, ptr %buffer, i64 -8
  %raw = load ptr, ptr %header, align 8
  call void @free(ptr %raw)
  br label %end
end:
  ret void
}

; A `str` never changes, so LLVM may remember its length instead of asking again in every pass of a loop.
define internal i64 @apx.rt.length(ptr %text) noinline nounwind willreturn speculatable memory(none) {
  %bytes = call i64 @strlen(ptr %text)
  ret i64 %bytes
}

define internal i1 @apx.rt.same(ptr %a, i64 %a.bytes, ptr %b, i64 %b.bytes) {
entry:
  %fits = icmp eq i64 %a.bytes, %b.bytes
  br i1 %fits, label %look, label %end
look:
  %order = call i32 @memcmp(ptr %a, ptr %b, i64 %a.bytes)
  %none = icmp eq i32 %order, 0
  br label %end
end:
  %same = phi i1 [ false, %entry ], [ %none, %look ]
  ret i1 %same
}
"#;

/// What makes a `soa` of one kind of element longer or shorter.
fn list_functions(module: &TypedModule, id: StructId) -> String {
    let name = module.structs[id].name;
    let [mut grow, mut clear] = [String::new(), String::new()];
    for (i, field) in module.structs[id].fields.iter().enumerate() {
        let (at, size) = (16 + 8 * i, align(module, field.ty));
        // Nine cache lines apart, as in `Writer::let_stmt`.
        let stagger = i * 9 % 64 * 64;
        write!(
            grow,
            "  %at.{i} = getelementptr inbounds i8, ptr %list, i64 {at}
  %old.{i} = load ptr, ptr %at.{i}
  %bytes.{i} = mul i64 %room, {size}
  %new.{i} = call ptr @apx.rt.alloc(i64 %bytes.{i}, i64 {stagger})
  %used.{i} = mul i64 %len, {size}
  call void @llvm.memcpy.p0.p0.i64(ptr %new.{i}, ptr %old.{i}, i64 %used.{i}, i1 false)
  call void @apx.rt.free(ptr %old.{i})
  store ptr %new.{i}, ptr %at.{i}
"
        )
        .unwrap();
        write!(
            clear,
            "  %at.{i} = getelementptr inbounds i8, ptr %list, i64 {at}
  %column.{i} = load ptr, ptr %at.{i}
  %used.{i} = mul i64 %len, {size}
  %from.{i} = getelementptr inbounds i8, ptr %column.{i}, i64 %used.{i}
  %bytes.{i} = mul i64 %more, {size}
  call void @llvm.memset.p0.i64(ptr %from.{i}, i8 0, i64 %bytes.{i}, i1 false)
"
        )
        .unwrap();
    }
    format!(
        "
; Makes room for at least `%least` elements, and for twice as many as before.
define internal void @apx.rt.grow.{name}(ptr %list, i64 %least) cold noinline {{
  %len = load i64, ptr %list
  %room.at = getelementptr inbounds i8, ptr %list, i64 8
  %old = load i64, ptr %room.at
  %twice = shl i64 %old, 1
  %some = call i64 @llvm.umax.i64(i64 %twice, i64 16)
  %room = call i64 @llvm.umax.i64(i64 %some, i64 %least)
  store i64 %room, ptr %room.at
{grow}  ret void
}}

; New elements are all zero, also where something was before.
define internal void @apx.rt.resize.{name}(ptr %list, i64 %count) noinline {{
  %len = load i64, ptr %list
  %room.at = getelementptr inbounds i8, ptr %list, i64 8
  %room = load i64, ptr %room.at
  %fits = icmp ule i64 %count, %room
  br i1 %fits, label %ready, label %grow
grow:
  call void @apx.rt.grow.{name}(ptr %list, i64 %count)
  br label %ready
ready:
  %longer = icmp ugt i64 %count, %len
  br i1 %longer, label %clear, label %end
clear:
  %more = sub i64 %count, %len
{clear}  br label %end
end:
  store i64 %count, ptr %list
  ret void
}}
"
    )
}

/// The thread pool, only included in programs with a `parallel for`.
///
/// Every loop is cut into 64 chunks, whatever the number of threads, so sums come out the same on every computer. One
/// with another loop inside takes long, and some passes often far longer than others, so it gets 256: that leaves less
/// waiting for whichever core works on the last one. The lowest bit of a loop's number (`generation`) says which of the
/// two it is, so even a thread that wakes up late never mixes them up. Each thread starts at its own chunk, which keeps
/// data in the same core's cache from loop to loop, and then helps with what is left. A chunk is claimed by writing the
/// number of the current loop over an older one. A thread that wakes up late therefore finds everything claimed, and the
/// main thread never has to wait for it.
///
/// There is a thread for every logical processor. On a CPU with fast and slow cores, the slow ones only join loops that
/// take longer than about 50 microseconds. In `apex bench`, where a loop takes 10, letting them join from the start made
/// the parallel version slower than a single fast core: chunks they had worked on had to move between caches.
// shortcut: only uses the first 64 logical processors, use wider masks when larger computers matter.
const PARALLEL_RUNTIME: &str = r#"
declare i64 @llvm.ctpop.i64(i64)
declare i64 @llvm.readcyclecounter()
declare void @llvm.x86.sse2.pause()

; Each on a cache line of its own, since different threads write them.
@apx.rt.generation = internal global i64 0, align 64
@apx.rt.finished = internal global i64 0, align 64
@apx.rt.claims = internal global [256 x i64] zeroinitializer, align 64
; The last loop that the slow cores were called to.
@apx.rt.called = internal global i64 0, align 64
@apx.rt.body = internal global ptr null, align 64
@apx.rt.context = internal global ptr null
@apx.rt.started = internal global i8 0

; Runs `%body(%context, chunk)` for all `%chunks`, 64 or 256. Inside another parallel loop, simply one after the other.
define internal void @apx.rt.parallel(ptr %body, ptr %context, i64 %chunks) noinline {
entry:
  %busy = load i8, ptr @apx.rt.busy
  %nested = icmp ne i8 %busy, 0
  br i1 %nested, label %serial, label %prepare
serial:
  %chunk = phi i64 [ 0, %entry ], [ %chunk.next, %serial ]
  call void %body(ptr %context, i64 %chunk)
  %chunk.next = add i64 %chunk, 1
  %more = icmp ult i64 %chunk.next, %chunks
  br i1 %more, label %serial, label %end
prepare:
  store i8 1, ptr @apx.rt.busy
  %running = load i8, ptr @apx.rt.started
  %started = icmp ne i8 %running, 0
  br i1 %started, label %publish, label %start
start:
  call void @apx.rt.start_threads()
  br label %publish
publish:
  store atomic ptr %body, ptr @apx.rt.body monotonic, align 8
  store atomic ptr %context, ptr @apx.rt.context monotonic, align 8
  store atomic i64 0, ptr @apx.rt.finished monotonic, align 8
  %old = load atomic i64, ptr @apx.rt.generation monotonic, align 8
  %even = and i64 %old, -2
  %later = add i64 %even, 2
  %many = icmp ne i64 %chunks, 64
  %bit = zext i1 %many to i64
  %generation = or i64 %later, %bit
  %swapped = atomicrmw xchg ptr @apx.rt.generation, i64 %generation seq_cst
  call void @apx.os.wake_all(ptr @apx.rt.generation)
  call void @apx.rt.work(i64 %generation, i64 0, i1 true)
  br label %check
check:
  %finished = load atomic i64, ptr @apx.rt.finished acquire, align 8
  %all = icmp eq i64 %finished, %chunks
  br i1 %all, label %done, label %wait
wait:
  %rounds = call i64 @apx.rt.wait(ptr @apx.rt.finished, i64 %finished, i64 20000)
  br label %check
done:
  store i8 0, ptr @apx.rt.busy
  br label %end
end:
  ret void
}

; Claims and runs chunks until none are left, starting `%first` 64ths into the loop. The main thread also watches the
; time.
define internal void @apx.rt.work(i64 %generation, i64 %first, i1 %main) {
entry:
  %bit = and i64 %generation, 1
  %many = icmp ne i64 %bit, 0
  %chunks = select i1 %many, i64 256, i64 64
  %chunk.last = add i64 %chunks, -1
  %scale = lshr i64 %chunks, 6
  %from = mul i64 %first, %scale
  ; A late thread may read the next loop's values here, but then it cannot claim anything.
  %body = load atomic ptr, ptr @apx.rt.body monotonic, align 8
  %context = load atomic ptr, ptr @apx.rt.context monotonic, align 8
  %begin = call i64 @llvm.readcyclecounter()
  br label %next
next:
  %offset = phi i64 [ 0, %entry ], [ %offset.next, %skip ]
  %done = phi i64 [ 0, %entry ], [ %done.next, %skip ]
  %over = icmp eq i64 %offset, %chunks
  br i1 %over, label %report, label %look
look:
  %sum = add i64 %from, %offset
  %chunk = and i64 %sum, %chunk.last
  %claim = getelementptr inbounds [256 x i64], ptr @apx.rt.claims, i64 0, i64 %chunk
  %seen = load atomic i64, ptr %claim monotonic, align 8
  %free = icmp ult i64 %seen, %generation
  br i1 %free, label %try, label %skip
try:
  %swap = cmpxchg ptr %claim, i64 %seen, i64 %generation acq_rel monotonic, align 8
  %won = extractvalue { i64, i1 } %swap, 1
  br i1 %won, label %run, label %skip
run:
  call void %body(ptr %context, i64 %chunk)
  %done.more = add i64 %done, 1
  br i1 %main, label %clock, label %skip
clock:
  %now = call i64 @llvm.readcyclecounter()
  %spent = sub i64 %now, %begin
  %long = icmp ugt i64 %spent, 100000
  br i1 %long, label %remember, label %skip
remember:
  %called = load atomic i64, ptr @apx.rt.called monotonic, align 8
  %fresh = icmp ne i64 %called, %generation
  br i1 %fresh, label %call, label %skip
call:
  %swapped = atomicrmw xchg ptr @apx.rt.called, i64 %generation seq_cst
  call void @apx.os.wake_all(ptr @apx.rt.called)
  br label %skip
skip:
  %done.next = phi i64 [ %done, %look ], [ %done, %try ], [ %done.more, %run ], [ %done.more, %clock ], [ %done.more, %remember ], [ %done.more, %call ]
  %offset.next = add i64 %offset, 1
  br label %next
report:
  %any = icmp ne i64 %done, 0
  br i1 %any, label %count, label %end
count:
  %before = atomicrmw add ptr @apx.rt.finished, i64 %done acq_rel
  %after = add i64 %before, %done
  %last = icmp eq i64 %after, %chunks
  br i1 %last, label %wake, label %end
wake:
  call void @apx.os.wake_one(ptr @apx.rt.finished)
  br label %end
end:
  ret void
}

; Returns once the value at `%address` is no longer `%old`. Loops often follow each other closely and waking a sleeping
; thread is slow, so this first watches the value for a moment, for up to `%rounds`. With a tenth of 20000, short loops
; took 20 times as long on Linux: while the main thread woke some threads, the others fell asleep.
;
; Also returns how many rounds the next wait is worth. In a program that waits for something else between its loops, such
; as the next frame on the screen, watching only keeps all cores busy for nothing. So a long wait, of about a millisecond,
; halves the rounds, and every short one adds a few. Falling faster is worse: now and then the system pauses a thread, and
; that one long wait would make it sleep through the next loops.
define internal i64 @apx.rt.wait(ptr %address, i64 %old, i64 %rounds) {
entry:
  %begin = call i64 @llvm.readcyclecounter()
  br label %watch
watch:
  %round = phi i64 [ 0, %entry ], [ %round.next, %pause ]
  %now = load atomic i64, ptr %address acquire, align 8
  %changed = icmp ne i64 %now, %old
  br i1 %changed, label %end, label %pause
pause:
  call void @llvm.x86.sse2.pause()
  %round.next = add i64 %round, 1
  %again = icmp ult i64 %round.next, %rounds
  br i1 %again, label %watch, label %sleep
sleep:
  call void @apx.os.sleep(ptr %address, i64 %old)
  %then = load atomic i64, ptr %address acquire, align 8
  %woken = icmp ne i64 %then, %old
  br i1 %woken, label %end, label %sleep
end:
  %over = call i64 @llvm.readcyclecounter()
  %spent = sub i64 %over, %begin
  %short = icmp ult i64 %spent, 2000000
  %more = add i64 %rounds, 1000
  %most = call i64 @llvm.umin.i64(i64 %more, i64 20000)
  %fewer = lshr i64 %rounds, 1
  %next = select i1 %short, i64 %most, i64 %fewer
  ret i64 %next
}

; Works on every loop whose number appears at `%bell`.
define internal void @apx.rt.serve(ptr %bell, i64 %first) noreturn {
entry:
  br label %loop
loop:
  %seen = phi i64 [ 0, %entry ], [ %generation, %loop ]
  %rounds = phi i64 [ 20000, %entry ], [ %rounds.next, %loop ]
  %rounds.next = call i64 @apx.rt.wait(ptr %bell, i64 %seen, i64 %rounds)
  %generation = load atomic i64, ptr %bell acquire, align 8
  call void @apx.rt.work(i64 %generation, i64 %first, i1 false)
  br label %loop
}

define internal i32 @apx.rt.fast_worker(ptr %argument) {
  %first = ptrtoint ptr %argument to i64
  call void @apx.rt.serve(ptr @apx.rt.generation, i64 %first)
  unreachable
}

define internal i32 @apx.rt.slow_worker(ptr %argument) {
  %first = ptrtoint ptr %argument to i64
  call void @apx.rt.serve(ptr @apx.rt.called, i64 %first)
  unreachable
}

define internal void @apx.rt.start_threads() {
entry:
  %allowed = call i64 @apx.os.processors()
  %fastest = call i64 @apx.os.fast_processors()
  %both = and i64 %allowed, %fastest
  %none = icmp eq i64 %both, 0
  %fast = select i1 %none, i64 %allowed, i64 %both
  %others = xor i64 %fast, -1
  %slow = and i64 %allowed, %others
  store i8 1, ptr @apx.rt.started
  ; The main thread is the first of the fast ones.
  call void @apx.os.stay(i64 %fast)
  call void @apx.rt.start(ptr @apx.rt.fast_worker, i64 1, i64 %fast)
  call void @apx.rt.start(ptr @apx.rt.slow_worker, i64 0, i64 %slow)
  ret void
}

; Starts a thread for each processor in `%mask`, except for the first `%from`.
define internal void @apx.rt.start(ptr %code, i64 %from, i64 %mask) {
entry:
  %count = call i64 @llvm.ctpop.i64(i64 %mask)
  br label %next
next:
  %thread = phi i64 [ %from, %entry ], [ %thread.next, %create ]
  %more = icmp ult i64 %thread, %count
  br i1 %more, label %create, label %end
create:
  %scaled = mul i64 %thread, 64
  %first = udiv i64 %scaled, %count
  %argument = inttoptr i64 %first to ptr
  call void @apx.os.thread(ptr %code, ptr %argument, i64 %mask)
  %thread.next = add i64 %thread, 1
  br label %next
end:
  ret void
}

; First and last (excluded) pass of one of the `%chunks` chunks of `%len` passes. In long loops and those with `%batches`,
; chunks start at multiples of 16 passes, so that two threads do not write to the same cache line.
define internal { i64, i64 } @apx.rt.chunk(i64 %len, i64 %chunk, i64 %chunks, i1 %batches) alwaysinline {
  %whole = udiv i64 %len, %chunks
  %rest = urem i64 %len, %chunks
  %some = icmp ne i64 %rest, 0
  %one = zext i1 %some to i64
  %exact = add i64 %whole, %one
  %up = add i64 %exact, 15
  %rounded = and i64 %up, -16
  %enough = icmp uge i64 %len, 1024
  %long = or i1 %enough, %batches
  %size = select i1 %long, i64 %rounded, i64 %exact
  %at = mul i64 %size, %chunk
  %first = call i64 @llvm.umin.i64(i64 %at, i64 %len)
  %left = sub i64 %len, %first
  %take = call i64 @llvm.umin.i64(i64 %size, i64 %left)
  %last = add i64 %first, %take
  %half = insertvalue { i64, i64 } poison, i64 %first, 0
  %range = insertvalue { i64, i64 } %half, i64 %last, 1
  ret { i64, i64 } %range
}
"#;

/// Most threads that a `gpu for` starts, a multiple of 256. With more passes than this, each thread runs several. Keeps
/// GPUs full, and the results of a reduction small.
const GPU_THREADS: usize = 1 << 20;

/// Most bytes for `soa`s that the GPU's functions create, all together. A thread cannot have more than 512 KiB.
const GPU_LOCAL_BYTES: u64 = 256 << 10;

/// Most bytes for `soa`s that one call of a function keeps on the stack.
const STACK_BYTES: u64 = 4 << 10;

/// The functions of the NVIDIA driver that `runtime/gpu.ll` uses. The numbers belong to the names, for versions.
const CUDA: [&str; 14] = [
    "cuInit",
    "cuDeviceGet",
    "cuDevicePrimaryCtxRetain",
    "cuCtxSetCurrent",
    "cuModuleLoadData",
    "cuModuleGetFunction",
    "cuModuleGetGlobal_v2",
    "cuMemAlloc_v2",
    "cuMemFree_v2",
    "cuMemcpyHtoD_v2",
    "cuMemcpyDtoH_v2",
    "cuLaunchKernel",
    "cuCtxSynchronize",
    "cuCtxSetLimit",
];

const METADATA: &str = r#"
!1 = !{!"llvm.loop.vectorize.enable", i1 true}
"#;

/// A program as LLVM IR.
pub struct Code {
    /// Complete, unless there is something for the GPU: then `embed` has to add that.
    pub host: String,
    /// The `gpu for` loops, to be compiled to PTX.
    pub gpu: Option<String>,
    /// What the linker has to add for `extern` functions.
    pub libraries: Vec<Rc<str>>,
}

impl Code {
    /// The whole program, given the compiled `gpu` part.
    pub fn embed(self, ptx: &str) -> String {
        format!("{}{}", self.host, text_constant("@apx.gpu.code", ptx))
    }
}

/// `source` is only used for the locations in runtime error messages.
pub fn generate(module: &TypedModule, path: &str, source: &Source) -> Code {
    let mut output = Output::new(source, false);
    let functions = &module.functions;
    output.starters = reaching(functions, TypedStmt::starts_gpu);
    output.loopers = reaching(functions, TypedStmt::has_loop);
    // A function that returns a `soa` with a fixed length only ever runs inside the compiler.
    for f in module.functions.iter().filter(|f| !f.external && !matches!(f.ret.base, Base::Soa { grows: false, .. })) {
        Writer::new(module, f, &mut output).function();
    }
    let mut gpu = output.gpu.take();
    if let Some(gpu) = &mut gpu {
        // What the loops call, and what that calls. Before `gpu_tables`, which needs all error messages.
        let mut called: Vec<_> = gpu.kernels.iter().flat_map(|kernel| kernel.calls.clone()).collect();
        while let Some(id) = called.pop() {
            if !gpu.called.contains_key(&id) {
                Writer::new(module, &module.functions[id], gpu).function();
                let needs = std::mem::take(&mut gpu.needs);
                called.extend(&needs.calls);
                gpu.called.insert(id, needs);
            }
        }
    }

    let mut out = format!("; Generated by apex from {path}\n\n");
    declarations(module, &mut output, &mut out);
    out += SYSTEM;
    out += RUNTIME;
    out += include_str!("runtime/print.ll");
    if output.uses_bytes {
        out += include_str!("runtime/bytes.ll");
        output.lists.extend(module.structs.iter().position(|s| s.name == "u8"));
    }
    for &id in &output.lists {
        out += &list_functions(module, id);
    }
    if output.uses_math {
        // LLVM would drop the unused functions before it gets to the loops.
        out += include_str!("runtime/math.ll");
        out += "@llvm.compiler.used = appending global [2 x ptr] [ptr @apx.rt.far.v64, ptr @apx.rt.far.remainder.v64], section \"llvm.metadata\"\n";
    }
    if output.next_parallel > 0 {
        out += PARALLEL_RUNTIME;
    }
    if let Some(gpu) = &gpu {
        out += include_str!("runtime/gpu.ll");
        gpu_tables(gpu, &mut out);
    }
    for f in module.functions.iter().filter(|f| f.external) {
        // The runtime may need the same one, and LLVM wants to hear about it only once.
        if !out.contains(&format!(" @{}(", f.name)) {
            let params: Vec<_> = f.locals.iter().map(|param| c_type(module, param.ty)).collect();
            writeln!(out, "declare {} @{}({})", value_type(module, f.ret), f.name, params.join(", ")).unwrap();
        }
    }
    out += &output.texts;
    out += &output.functions;
    if let Some(main) = module.functions.iter().find(|f| f.name == "main") {
        out += "\ndefine i32 @main(i32 %count, ptr %args) {\n";
        if output.uses_args {
            out += "  call void @apx.os.args(i32 %count, ptr %args)\n";
        }
        if output.uses_bytes || output.strings.keys().any(|text| !text.is_ascii()) {
            out += "  call void @apx.os.utf8()\n";
        }
        // The first one runs last, so this also writes what the program prints when C stops it, or calls it at the end.
        out += "  %registered = call i32 @atexit(ptr @apx.print.finish)\n";
        out += match main.ret.base {
            Base::Nothing => "  call void @apx.main()\n  ret i32 0\n}\n",
            _ => "  %code = call i32 @apx.main()\n  ret i32 %code\n}\n",
        };
    }
    out += METADATA;
    out += &output.loops;
    let gpu = gpu.map(|mut gpu| device_module(module, &mut gpu));
    Code { host: out, gpu, libraries: module.libraries.clone() }
}

/// The functions for which `test` holds for some statement, given the functions found so far.
fn reaching(functions: &[TypedFunction], test: fn(&TypedStmt, &[bool]) -> bool) -> Vec<bool> {
    let mut found = vec![false; functions.len()];
    loop {
        let next: Vec<_> = functions.iter().map(|f| f.body.iter().any(|s| test(s, &found))).collect();
        if next == found {
            return found;
        }
        found = next;
    }
}

/// The types, constants and LLVM functions that generated code uses, on the CPU as well as on the GPU.
fn declarations(module: &TypedModule, output: &mut Output, out: &mut String) {
    for s in &module.structs {
        let fields: Vec<_> = s.fields.iter().map(|f| memory_type(module, f.ty)).collect();
        *out += &format!("%{} = type {{ {} }}\n", s.name, fields.join(", "));
    }
    for (id, constant) in module.constants.iter().enumerate() {
        // Text only exists on the CPU, and sema keeps such constants out of `gpu for`.
        if !(output.device && constant.ty.holds_str(&module.structs)) {
            constant_data(module, id, constant, output, out);
        }
    }
    *out += &math_declarations();
}

/// The module for the GPU, with all kernels.
fn device_module(module: &TypedModule, gpu: &mut Output) -> String {
    let mut out = String::new();
    declarations(module, gpu, &mut out);
    out + include_str!("runtime/device.ll") + include_str!("runtime/math.ll") + &gpu.functions
}

/// What `runtime/gpu.ll` leaves open: the driver's functions, the error messages, and adding up reductions.
fn gpu_tables(gpu: &Output, out: &mut String) {
    let mut tables = [String::new(), String::new()];
    for name in CUDA {
        *out += &text_constant(&format!("@apx.cuda.name.{name}"), name);
        writeln!(out, "@apx.cuda.{name} = internal global ptr null").unwrap();
        for (table, kind) in tables.iter_mut().zip(["name.", ""]) {
            write!(table, "{}ptr @apx.cuda.{kind}{name}", if table.is_empty() { "" } else { ", " }).unwrap();
        }
    }
    for (table, name) in tables.iter().zip(["names", "slots"]) {
        writeln!(out, "@apx.cuda.{name} = private constant [{} x ptr] [{table}]", CUDA.len()).unwrap();
    }
    *out += &text_constant("@apx.gpu.report.name", "apx_report");
    *out += &gpu.texts;
    let messages: Vec<_> = (0..gpu.next_text).map(|i| format!("ptr @apx.gpu.text.{i}")).collect();
    writeln!(out, "@apx.gpu.messages = private constant [{} x ptr] [{}]", messages.len(), messages.join(", ")).unwrap();
    let printers: Vec<_> = (0..gpu.next_printer).map(|i| format!("ptr @apx.gpu.printer.{i}")).collect();
    writeln!(out, "@apx.gpu.printers = private constant [{} x ptr] [{}]", printers.len(), printers.join(", ")).unwrap();
    *out += &gpu.printers;

    let reachable = |start: &Needs| {
        let (mut found, mut left) = (BTreeSet::new(), start.calls.clone());
        while let Some(id) = left.pop() {
            if found.insert(id) {
                left.extend(&gpu.called[&id].calls);
            }
        }
        found
    };
    let recursive: BTreeSet<_> =
        gpu.called.iter().filter(|(id, f)| reachable(f).contains(id)).map(|(id, _)| *id).collect();
    writeln!(out, "@apx.gpu.recursive = private constant i1 {}", !recursive.is_empty()).unwrap();
    for (i, kernel) in gpu.kernels.iter().enumerate() {
        let careful =
            kernel.careful || reachable(kernel).iter().any(|id| gpu.called[id].careful || recursive.contains(id));
        writeln!(out, "@apx.gpu.careful.{i} = private constant i1 {careful}").unwrap();
    }
    for (ty, float) in [("i8", ""), ("i32", ""), ("i64", ""), ("float", "f"), ("double", "f")] {
        for (op, neutral) in [("add", ["0", "-0.0"]), ("mul", ["1", "1.0"])] {
            let neutral = neutral[float.len()];
            // In pairs, then pairs of pairs: always the same order, and more exact than one after the other.
            write!(
                out,
                "
define internal {ty} @apx.gpu.{op}.{ty}(ptr %values, i64 %count) {{
entry:
  %none = icmp eq i64 %count, 0
  br i1 %none, label %empty, label %round
empty:
  ret {ty} {neutral}
round:
  %left = phi i64 [ %count, %entry ], [ %half, %carry ]
  %single = icmp eq i64 %left, 1
  br i1 %single, label %end, label %pairs
pairs:
  %up = add i64 %left, 1
  %half = lshr i64 %up, 1
  %whole = lshr i64 %left, 1
  br label %pair
pair:
  %i = phi i64 [ 0, %pairs ], [ %i.next, %pair ]
  %first = shl i64 %i, 1
  %second = or i64 %first, 1
  %a.at = getelementptr inbounds {ty}, ptr %values, i64 %first
  %b.at = getelementptr inbounds {ty}, ptr %values, i64 %second
  %a = load {ty}, ptr %a.at
  %b = load {ty}, ptr %b.at
  %both = {float}{op} {ty} %a, %b
  %to = getelementptr inbounds {ty}, ptr %values, i64 %i
  store {ty} %both, ptr %to
  %i.next = add i64 %i, 1
  %more = icmp ult i64 %i.next, %whole
  br i1 %more, label %pair, label %odd
odd:
  %even = icmp eq i64 %whole, %half
  br i1 %even, label %carry, label %move
move:
  %last.index = add i64 %left, -1
  %last.at = getelementptr inbounds {ty}, ptr %values, i64 %last.index
  %last = load {ty}, ptr %last.at
  %last.to = getelementptr inbounds {ty}, ptr %values, i64 %whole
  store {ty} %last, ptr %last.to
  br label %carry
carry:
  br label %round
end:
  %result = load {ty}, ptr %values
  ret {ty} %result
}}
"
            )
            .unwrap();
        }
    }
}

/// A constant that ends in a zero byte, as C and the NVIDIA driver expect it.
fn text_constant(name: &str, text: &str) -> String {
    let mut escaped = String::new();
    for b in text.bytes() {
        match b {
            b' '..=b'~' if b != b'"' && b != b'\\' => escaped.push(b as char),
            _ => write!(escaped, "\\{b:02X}").unwrap(),
        }
    }
    format!("{name} = private unnamed_addr constant [{} x i8] c\"{escaped}\\00\"\n", text.len() + 1)
}

/// LLVM's name for a math function on `ty`, without the type at the end.
fn intrinsic(function: Math, ty: Ty) -> &'static str {
    match (function, ty.base) {
        (Math::Sqrt, _) => "sqrt",
        (Math::Floor, _) => "floor",
        (Math::Ceil, _) => "ceil",
        (Math::Sin, _) => "sin",
        (Math::Cos, _) => "cos",
        (Math::Exp, _) => "exp",
        (Math::Ln, _) => "log",
        (Math::Pow, _) => "pow",
        (Math::Fma, _) => "fma",
        (Math::Abs, Base::F32 | Base::F64) => "fabs",
        (Math::Min, Base::F32 | Base::F64) => "minnum",
        (Math::Max, Base::F32 | Base::F64) => "maxnum",
        (Math::Abs, _) => "abs",
        (Math::Min, Base::U8 | Base::Usize) => "umin",
        (Math::Max, Base::U8 | Base::Usize) => "umax",
        (Math::Min, _) => "smin",
        (Math::Max, _) => "smax",
    }
}

/// Whether this CPU can multiply and add in one step. If not, every `fma` in `runtime/math.ll` is a slow call.
fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    true
}

fn math_declarations() -> String {
    let mut out = String::from("declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)\n");
    for (ty, bits) in [("float", "f32"), ("double", "f64")] {
        for name in ["sqrt", "fabs", "floor", "ceil", "sin", "cos", "exp", "log"] {
            writeln!(out, "declare {ty} @llvm.{name}.{bits}({ty})").unwrap();
        }
        for name in ["pow", "minnum", "maxnum"] {
            writeln!(out, "declare {ty} @llvm.{name}.{bits}({ty}, {ty})").unwrap();
        }
        writeln!(out, "declare {ty} @llvm.fma.{bits}({ty}, {ty}, {ty})").unwrap();
        writeln!(out, "declare {ty} @llvm.rint.{bits}({ty})").unwrap();
        writeln!(out, "declare {ty} @llvm.copysign.{bits}({ty}, {ty})").unwrap();
        for (kind, int) in [("si", "i32"), ("si", "i64"), ("ui", "i64")] {
            writeln!(out, "declare {int} @llvm.fpto{kind}.sat.{int}.{bits}({ty})").unwrap();
        }
    }
    for ty in ["i8", "i32", "i64"] {
        for name in ["smin", "smax", "umin", "umax"] {
            writeln!(out, "declare {ty} @llvm.{name}.{ty}({ty}, {ty})").unwrap();
        }
        writeln!(out, "declare {ty} @llvm.abs.{ty}({ty}, i1)").unwrap();
    }
    out
}

/// Each `comptime let` is stored in the program ready to use, like a variable of its type.
fn constant_data(module: &TypedModule, id: ConstantId, constant: &Constant, output: &mut Output, out: &mut String) {
    let name = constant_name(id, constant);
    let (Value::Soa { len, columns }, Base::Soa { element, .. }) = (&constant.value, constant.ty.base) else {
        let align = align(module, constant.ty);
        return writeln!(
            out,
            "{name} = internal constant {}, align {align}",
            data(module, constant.ty, &constant.value, output)
        )
        .unwrap();
    };
    for (field, column) in module.structs[element].fields.iter().zip(columns) {
        let values: Vec<_> = column.iter().map(|value| data(module, field.ty, value, output)).collect();
        let (ty, values) = (memory_type(module, field.ty), values.join(", "));
        writeln!(out, "{name}.{} = internal constant [{len} x {ty}] [{values}], align 64", field.name).unwrap();
    }
}

fn constant_name(id: ConstantId, constant: &Constant) -> String {
    format!("@apx.constant.{id}.{}", constant.name)
}

/// A type and a value of it, as they are in memory.
fn data(module: &TypedModule, ty: Ty, value: &Value, output: &mut Output) -> String {
    let text = match (value, ty.base) {
        (Value::Int(n), _) => n.to_string(),
        (Value::Bool(b), _) => (*b as u8).to_string(),
        (Value::Float(n), _) => float(*n, ty),
        (Value::Str(text), _) => output.string(text),
        (Value::Struct(values), Base::Struct(id)) => {
            let fields = module.structs[id].fields.iter().zip(values);
            let fields: Vec<_> = fields.map(|(field, value)| data(module, field.ty, value, output)).collect();
            format!("{{ {} }}", fields.join(", "))
        }
        _ => unreachable!("sema only stores scalars, `str`s, structs and `soa`s"),
    };
    format!("{} {text}", memory_type(module, ty))
}

fn value_type(module: &TypedModule, ty: Ty) -> String {
    if ty.by != By::Value {
        return "ptr".into();
    }
    match ty.base {
        Base::Nothing => "void".into(),
        Base::U8 => "i8".into(),
        Base::I32 | Base::Enum(_) => "i32".into(),
        Base::I64 | Base::Usize => "i64".into(),
        Base::F32 => "float".into(),
        Base::F64 => "double".into(),
        Base::Bool => "i1".into(),
        Base::Str => "ptr".into(),
        Base::Struct(id) => format!("%{}", module.structs[id].name),
        // Its length, the length it has room for, and its columns.
        Base::Soa { element, grows: true, .. } => {
            format!("{{ i64, i64, [{} x ptr] }}", module.structs[element].fields.len())
        }
        Base::Soa { .. } => unreachable!("a `soa` is only handled through its columns"),
    }
}

/// How C passes this to a function.
fn c_type(module: &TypedModule, ty: Ty) -> String {
    if ty == Ty::U8 { "i8 zeroext".into() } else { value_type(module, ty) }
}

/// Like C, a `bool` takes a whole byte in memory, so columns of them can be vectorized.
fn memory_type(module: &TypedModule, ty: Ty) -> String {
    if ty == Ty::BOOL { "i8".into() } else { value_type(module, ty) }
}

/// For scalars, also the size.
fn align(module: &TypedModule, ty: Ty) -> u64 {
    match ty.base {
        _ if ty.by != By::Value => 8,
        Base::U8 | Base::Bool | Base::Nothing => 1,
        Base::I32 | Base::F32 | Base::Enum(_) => 4,
        Base::Struct(id) => module.structs[id].fields.iter().map(|f| align(module, f.ty)).max().unwrap_or(1),
        _ => 8,
    }
}

/// About a function or loop on the GPU.
#[derive(Default)]
struct Needs {
    calls: Vec<FunctionId>,
    /// Has a `print` or a `soa` of its own, so the loop may have to run a second time.
    careful: bool,
}

/// What all functions of a module add to.
struct Output<'m> {
    /// This is the module for the GPU.
    device: bool,
    /// Belongs to the module for the CPU, once there is a `gpu for`.
    gpu: Option<Box<Output<'m>>>,
    /// Which functions can start a `gpu for`.
    starters: Vec<bool>,
    /// Which functions can run a loop.
    loopers: Vec<bool>,
    /// For the GPU: about the function being written, about the finished functions, and about the loops.
    needs: Needs,
    called: HashMap<FunctionId, Needs>,
    kernels: Vec<Needs>,
    /// Bytes for `soa`s so far.
    local_bytes: u64,
    /// Functions for the CPU that print what a `print` on the GPU has left behind.
    printers: String,
    next_printer: usize,
    source: &'m Source,
    /// Error messages and string literals, as global constants.
    texts: String,
    next_text: usize,
    /// Names of the constants with string literals. They are in `texts` as well.
    strings: HashMap<Rc<str>, String>,
    functions: String,
    next_parallel: usize,
    /// The elements of `soa`s that grow.
    lists: BTreeSet<StructId>,
    /// Calls something from `runtime/bytes.ll`, or needs the program's arguments.
    uses_bytes: bool,
    uses_args: bool,
    /// Which enums have a table with the names of their variants.
    named: BTreeSet<EnumId>,
    /// Calls something from `runtime/math.ll`.
    uses_math: bool,
    /// Metadata of the vectorized loops.
    loops: String,
    next_loop: usize,
}

impl<'m> Output<'m> {
    fn new(source: &'m Source, device: bool) -> Self {
        Output {
            device,
            gpu: None,
            starters: Vec::new(),
            loopers: Vec::new(),
            needs: Needs::default(),
            called: HashMap::new(),
            kernels: Vec::new(),
            local_bytes: 0,
            printers: String::new(),
            next_printer: 0,
            source,
            texts: String::new(),
            next_text: 0,
            strings: HashMap::new(),
            functions: String::new(),
            next_parallel: 0,
            lists: BTreeSet::new(),
            uses_bytes: false,
            uses_args: false,
            named: BTreeSet::new(),
            uses_math: false,
            loops: String::new(),
            next_loop: 2,
        }
    }

    /// `message` is a `printf` format that may use two integers. Returns the constant's name.
    fn error(&mut self, message: &str, span: Span) -> String {
        let (path, line, col) = self.source.locate(span.start);
        self.text(&format!("error: {message}\n --> {}:{line}:{col}\n", path.replace('%', "%%")))
    }

    fn text(&mut self, text: &str) -> String {
        // The texts of the GPU are needed on the CPU, which prints them.
        let name = format!("@apx.{}text.{}", if self.device { "gpu." } else { "" }, self.next_text);
        self.next_text += 1;
        self.texts += &text_constant(&name, text);
        name
    }

    /// The constant with this string literal. Equal ones share it.
    fn string(&mut self, text: &Rc<str>) -> String {
        let next = self.strings.len();
        let name = self.strings.entry(text.clone()).or_insert_with(|| {
            let name = format!("@apx.string.{next}");
            self.texts += &text_constant(&name, text);
            name
        });
        name.clone()
    }

    /// The constant with the names of all variants, in order.
    fn names(&mut self, id: EnumId, variants: &[&str]) -> String {
        let name = format!("@apx.enum.{id}");
        if self.named.insert(id) {
            let names: Vec<_> = variants.iter().map(|v| format!("ptr {}", self.string(&(*v).into()))).collect();
            writeln!(self.texts, "{name} = private constant [{} x ptr] [{}]", names.len(), names.join(", ")).unwrap();
        }
        name
    }
}

/// Where a local lives.
#[derive(Clone)]
enum Slot {
    /// Stack slot of a scalar or struct.
    Stack(String),
    /// A borrow. It can never be reassigned, so the pointer itself is enough.
    Pointer(String),
    /// A `soa` or a borrow of one.
    Columns { columns: Vec<String>, len: String },
    /// The header of a `soa` that grows, or a `&mut` borrow of one.
    List { header: String, element: StructId },
}

/// Something to free at the end of a block.
#[derive(Clone)]
enum Owned {
    Column(String),
    /// Whatever columns it has by then.
    List(LocalId),
}

/// Labels that `continue` and `break` go to, and how many blocks of `owned` stay alive there.
struct Jump {
    next: String,
    end: String,
    depth: usize,
}

/// What an ordinary loop does, for `Writer::look_ahead`.
#[derive(Default)]
struct Ahead {
    /// Variables that are declared inside, in this order.
    lets: Vec<(LocalId, TypedExpr)>,
    /// Variables that something inside can change.
    changed: Vec<LocalId>,
    /// Every index that is checked, with the `soa` it is for and the length it has to stay below.
    indexes: Vec<(TypedExpr, LocalId, String)>,
}

/// Writes one function.
struct Writer<'w, 'm> {
    module: &'w TypedModule<'m>,
    function: &'w TypedFunction<'m>,
    output: &'w mut Output<'m>,
    /// Stack slots, which belong at the start: inside a loop, each pass would take more stack.
    allocas: String,
    out: String,
    /// Locals that have been declared so far.
    slots: HashMap<LocalId, Slot>,
    next_name: usize,
    /// Label of the block being written, for `phi`.
    block: String,
    /// The current block has ended, so whatever follows cannot be reached.
    terminated: bool,
    /// What to free, for each enclosing block.
    owned: Vec<Vec<Owned>>,
    /// How many buffers this function has allocated so far.
    buffers: usize,
    /// Bytes for `soa`s on the stack so far.
    stack_bytes: u64,
    jumps: Vec<Jump>,
    /// In a `parallel for`: the `soa`s in which each pass has a row of its own, the loop's index and the length of a row.
    rows: Vec<(LocalId, LocalId, TypedExpr)>,
    in_simd: bool,
    /// Inside a loop that is marked with `vector`.
    vector: bool,
    /// Collects what the loop being written does.
    ahead: Option<Ahead>,
    /// For the next indexes: whether they are known to be in range.
    known: std::vec::IntoIter<bool>,
    /// Columns that this function assigns to, by local and field.
    written: BTreeSet<(LocalId, usize)>,
    /// This function can start a `gpu for`, so columns may be on the card.
    tracked: bool,
    /// Columns that the current statement uses, and whether it changes them. `None` if it may start a `gpu for`.
    touched: Option<BTreeMap<String, bool>>,
    /// Columns read from a header in the middle of a statement, if `tracked`. Too late to copy them before it starts.
    late: BTreeSet<String>,
}

impl<'w, 'm> Writer<'w, 'm> {
    fn new(module: &'w TypedModule<'m>, function: &'w TypedFunction<'m>, output: &'w mut Output<'m>) -> Self {
        Writer {
            module,
            function,
            output,
            allocas: String::new(),
            out: String::new(),
            slots: HashMap::new(),
            next_name: 0,
            block: "entry".into(),
            terminated: false,
            owned: Vec::new(),
            buffers: 0,
            stack_bytes: 0,
            jumps: Vec::new(),
            rows: Vec::new(),
            in_simd: false,
            vector: false,
            ahead: None,
            known: Vec::new().into_iter(),
            written: BTreeSet::new(),
            tracked: false,
            touched: None,
            late: BTreeSet::new(),
        }
    }

    fn line(&mut self, text: &str) {
        writeln!(self.out, "  {text}").unwrap();
    }

    /// Writes an instruction and returns the name of its result.
    fn value(&mut self, instruction: &str) -> String {
        self.next_name += 1;
        let name = format!("%t{}", self.next_name);
        self.line(&format!("{name} = {instruction}"));
        name
    }

    /// Always `word.word.number`, a shape that no local variable's name has.
    fn new_label(&mut self, name: &str) -> String {
        self.next_name += 1;
        format!("{name}.{}", self.next_name)
    }

    fn start_block(&mut self, label: String) {
        writeln!(self.out, "{label}:").unwrap();
        self.block = label;
        self.terminated = false;
    }

    fn jump(&mut self, label: &str) {
        if !self.terminated {
            self.line(&format!("br label %{label}"));
            self.terminated = true;
        }
    }

    fn branch(&mut self, cond: &str, yes: &str, no: &str) {
        self.line(&format!("br i1 {cond}, label %{yes}, label %{no}"));
        self.terminated = true;
    }

    /// Stops the program with `message` unless `ok` holds.
    fn require(&mut self, ok: &str, message: &str, args: [&str; 2], span: Span) {
        let (good, bad) = (self.new_label("check.ok"), self.new_label("check.fail"));
        self.branch(ok, &good, &bad);
        self.start_block(bad);
        let name = self.output.error(message, span);
        // The GPU cannot print, so it hands over the number of the message.
        let message =
            if self.output.device { format!("i64 {}", self.output.next_text - 1) } else { format!("ptr {name}") };
        self.line(&format!("call void @apx.rt.fail({message}, i64 {}, i64 {})", args[0], args[1]));
        self.line("unreachable");
        self.start_block(good);
    }

    fn value_type(&self, ty: Ty) -> String {
        value_type(self.module, ty)
    }

    fn memory_type(&self, ty: Ty) -> String {
        memory_type(self.module, ty)
    }

    fn field_type(&self, id: StructId, field: usize) -> Ty {
        self.module.structs[id].fields[field].ty
    }

    // ---- Functions and statements ----

    fn function(mut self) {
        let f = self.function;
        let id = self.module.functions.iter().position(|other| std::ptr::eq(f, other)).expect("part of the module");
        self.tracked = !self.output.device && self.output.starters[id];
        let mut params = Vec::new();
        for (id, param) in f.params.iter().enumerate() {
            if let Base::Soa { element, grows: true, .. } = f.locals[id].ty.base {
                let header = self.local_name(id);
                params.push(format!("ptr noalias align 8 {header}"));
                self.slots.insert(id, Slot::List { header, element });
                continue;
            }
            let noalias = if param.noalias { " noalias" } else { "" };
            // `apx.gpu.host` writes to columns that the program itself only reads.
            let readonly = if param.readonly && !self.tracked { " readonly" } else { "" };
            params.extend(self.param(id, &format!("{noalias}{readonly}")));
        }
        self.stmts(&f.body);
        if !self.terminated {
            self.line("ret void");
        }
        let (kind, name) = (if f.comptime { "comptime fn" } else { "fn" }, f.name);
        let ret = self.value_type(f.ret);
        let scope = match f.ret {
            _ if self.output.device => "internal ",
            // C may rely on this if it is the one to call.
            Ty::U8 => "zeroext ",
            _ => "",
        };
        self.finish(&format!("; {kind} {name}\ndefine {scope}{ret} @apx.{name}({})", params.join(", ")));
    }

    fn finish(self, header: &str) {
        let (allocas, code) = (self.allocas, self.out);
        write!(self.output.functions, "\n{header} {{\nentry:\n{allocas}{code}}}\n").unwrap();
    }

    fn local_name(&self, id: LocalId) -> String {
        format!("%{}.{id}", self.function.locals[id].name)
    }

    /// Names for the column pointers and the length of a `soa` local.
    fn column_names(&self, id: LocalId, element: StructId) -> (Vec<String>, String) {
        let fields = &self.module.structs[element].fields;
        let columns = fields.iter().map(|f| format!("{}.{}", self.local_name(id), f.name)).collect();
        (columns, format!("%len.{}.{id}", self.function.locals[id].name))
    }

    /// Declares a local that arrives as a parameter, or for a `soa` as several. `attributes` are for pointers. Apart from
    /// `function`, nothing makes a `soa` longer that comes from outside.
    fn param(&mut self, id: LocalId, attributes: &str) -> Vec<String> {
        let ty = self.function.locals[id].ty;
        let name = self.local_name(id);
        if let Base::Soa { element, .. } = ty.base {
            let (columns, len) = self.column_names(id, element);
            // It may be a part of another one, which can start anywhere.
            let fields = columns.iter().zip(&self.module.structs[element].fields);
            let column =
                |(c, f): (&String, &FieldDef)| format!("ptr{attributes} align {} {c}", align(self.module, f.ty));
            let mut params: Vec<_> = fields.map(column).collect();
            params.push(format!("i64 {len}"));
            self.slots.insert(id, Slot::Columns { columns, len });
            return params;
        }
        if ty.by != By::Value {
            self.slots.insert(id, Slot::Pointer(name.clone()));
            return vec![format!("ptr{attributes} align {} {name}", align(self.module, Ty::value(ty.base)))];
        }
        let slot = self.stack_slot(id);
        self.store(&slot, ty, &format!("{name}.arg"));
        vec![format!("{} {name}.arg", self.value_type(ty))]
    }

    /// Types and values that make the local available in another function that declares it with `param`.
    fn pass(&mut self, id: LocalId) -> Vec<(String, String)> {
        match self.flat_slot(id) {
            Slot::List { .. } => unreachable!("`flat_slot` reads it"),
            Slot::Columns { columns, len } => {
                let columns = columns.into_iter().map(|column| ("ptr".into(), column));
                columns.chain([("i64".into(), len)]).collect()
            }
            Slot::Pointer(pointer) => vec![("ptr".into(), pointer)],
            Slot::Stack(slot) => {
                let ty = self.function.locals[id].ty;
                vec![(self.value_type(ty), self.load(&slot, ty))]
            }
        }
    }

    fn stack_slot(&mut self, id: LocalId) -> String {
        let (name, ty) = (self.local_name(id), self.function.locals[id].ty);
        // Exists already in the second copy of a loop.
        if self.slots.insert(id, Slot::Stack(name.clone())).is_none() {
            self.alloca(&name, &self.memory_type(ty), align(self.module, ty));
        }
        name
    }

    fn alloca(&mut self, name: &str, ty: &str, align: u64) {
        writeln!(self.allocas, "  {name} = alloca {ty}, align {align}").unwrap();
    }

    fn slot(&self, id: LocalId) -> Slot {
        let Some(constant_id) = self.function.locals[id].constant else { return self.slots[&id].clone() };
        let constant = &*self.module.constants[constant_id];
        let name = constant_name(constant_id, constant);
        match constant.ty.base {
            Base::Soa { element, len: Some(len), .. } => {
                let fields = &self.module.structs[element].fields;
                let columns = fields.iter().map(|f| format!("{name}.{}", f.name)).collect();
                Slot::Columns { columns, len: len.to_string() }
            }
            _ => Slot::Stack(name),
        }
    }

    /// The same, but with the columns of a `soa` that grows as they are now.
    fn flat_slot(&mut self, id: LocalId) -> Slot {
        match self.slot(id) {
            Slot::List { header, element } => {
                let (columns, len) = self.read_list(&header, element);
                Slot::Columns { columns, len }
            }
            slot => slot,
        }
    }

    fn read_list(&mut self, header: &str, element: StructId) -> (Vec<String>, String) {
        let len = self.load(header, Ty::USIZE);
        let columns = (0..self.module.structs[element].fields.len()).map(|field| {
            let at = self.value(&format!("getelementptr inbounds i8, ptr {header}, i64 {}", 16 + 8 * field));
            self.value(&format!("load ptr, ptr {at}, align 8"))
        });
        (columns.collect(), len)
    }

    /// For a statement that uses a `soa` that grows, but does not change its length now: reads its header once. Returns
    /// the slots to put back after the statement.
    fn read_lists(&mut self, s: &TypedStmt) -> Vec<(LocalId, Slot)> {
        if !self.slots.values().any(|slot| matches!(slot, Slot::List { .. })) {
            return Vec::new();
        }
        let (used, changed) = (RefCell::new(BTreeSet::new()), RefCell::new(BTreeSet::new()));
        let mut target = |s: &TypedStmt| {
            if let TypedStmt::Assign { target, .. } = s {
                used.borrow_mut().insert(target.root);
            }
            false
        };
        let mut expr = |e: &TypedExpr| {
            if let TypedExprKind::Load(place) | TypedExprKind::Borrow(place) | TypedExprKind::SoaLen(place) = &e.kind {
                used.borrow_mut().insert(place.root);
                if let Base::Soa { grows: true, .. } = e.ty.base {
                    changed.borrow_mut().insert(place.root);
                }
            }
            false
        };
        s.any(&mut target, &mut expr);
        let mut before = Vec::new();
        for &id in used.borrow().difference(&changed.borrow()) {
            if let Some(slot @ Slot::List { .. }) = self.slots.get(&id).cloned() {
                let columns = self.flat_slot(id);
                self.slots.insert(id, columns);
                before.push((id, slot));
            }
        }
        before
    }

    fn stmts(&mut self, stmts: &[TypedStmt]) {
        self.owned.push(Vec::new());
        for s in stmts {
            if self.terminated {
                break;
            }
            let lists = self.read_lists(s);
            self.synced_stmt(s);
            self.slots.extend(lists);
        }
        if !self.terminated {
            self.free_down_to(self.owned.len() - 1, None);
        }
        self.owned.pop();
    }

    /// Frees what every block deeper than `depth` owns, for the path being written. Apart from the `soa` that is returned.
    fn free_down_to(&mut self, depth: usize, returned: Option<LocalId>) {
        for owned in self.owned[depth..].concat().into_iter().rev() {
            let columns = match owned {
                Owned::Column(column) => vec![column],
                Owned::List(id) if returned == Some(id) => continue,
                Owned::List(id) => match self.flat_slot(id) {
                    Slot::Columns { columns, .. } => columns,
                    _ => unreachable!("a `soa` has columns"),
                },
            };
            for column in columns {
                if self.tracked {
                    self.line(&format!("call void @apx.gpu.forget(ptr {column})"));
                }
                self.line(&format!("call void @apx.rt.free(ptr {column})"));
            }
        }
    }

    /// A statement without any `gpu for` copies what it needs from the card once, before it starts. So this costs
    /// nothing inside of loops.
    fn synced_stmt(&mut self, s: &TypedStmt) {
        // An `if` may not need anything at all, so its branches do this for themselves.
        let on_its_own = |s: &TypedStmt| !matches!(s, TypedStmt::If { .. }) && !s.starts_gpu(&self.output.starters);
        if !self.tracked || self.touched.is_some() || !on_its_own(s) {
            return self.stmt(s);
        }
        let known: BTreeSet<_> = self
            .slots
            .values()
            .filter_map(|slot| match slot {
                Slot::Columns { columns, .. } => Some(columns.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        let before = std::mem::take(&mut self.out);
        self.touched = Some(BTreeMap::new());
        self.stmt(s);
        let code = std::mem::replace(&mut self.out, before);
        for (column, write) in self.touched.take().expect("only taken here") {
            // The others are created by this statement itself.
            if known.contains(&column) {
                self.touch(&column, write);
            }
        }
        self.out += &code;
    }

    /// The CPU is about to use a column, and to change it if `write` is set. The borrow checker makes sure that this is
    /// also enough for borrows: no `gpu for` can write to a `soa` while there is another borrow of any part of it.
    fn touch(&mut self, column: &str, write: bool) {
        // Constants never change.
        if !self.tracked || column.starts_with('@') {
            return;
        }
        match &mut self.touched {
            Some(touched) if !self.late.contains(column) => *touched.entry(column.into()).or_default() |= write,
            _ => self.line(&format!("call void @apx.gpu.host(ptr {column}, i1 {write})")),
        }
    }

    fn stmt(&mut self, s: &TypedStmt) {
        match s {
            TypedStmt::Let { local, value } => self.let_stmt(*local, value),
            TypedStmt::Assign { target, op, value, reduction } => self.assign(target, *op, value, *reduction),
            TypedStmt::Expr(e) => {
                // An unused borrow has no effect, and a borrowed `soa` is not a single value.
                if e.ty.by == By::Value {
                    self.expr(e);
                }
            }
            TypedStmt::Return(value) => {
                let returned = value.as_ref().filter(|e| e.ty.is_soa()).and_then(|e| match &e.kind {
                    TypedExprKind::Load(place) => Some(place.root),
                    _ => None,
                });
                let value = value.as_ref().map(|e| format!("{} {}", self.value_type(e.ty), self.expr(e)));
                self.free_down_to(0, returned);
                self.line(&format!("ret {}", value.as_deref().unwrap_or("void")));
                self.terminated = true;
            }
            TypedStmt::If { cond, then, otherwise } => {
                let (yes, no, end) = (self.new_label("if.then"), self.new_label("if.else"), self.new_label("if.end"));
                let cond = self.expr(cond);
                self.branch(&cond, &yes, &no);
                self.start_block(yes);
                self.stmts(then);
                let mut reaches_end = !self.terminated;
                self.jump(&end);
                self.start_block(no);
                self.stmts(otherwise);
                reaches_end |= !self.terminated;
                self.jump(&end);
                if reaches_end {
                    self.start_block(end);
                }
            }
            TypedStmt::While { cond, body } => {
                let (test, inside, end) =
                    (self.new_label("while.cond"), self.new_label("while.body"), self.new_label("while.end"));
                self.jump(&test);
                self.start_block(test.clone());
                let cond = self.expr(cond);
                self.branch(&cond, &inside, &end);
                self.start_block(inside);
                self.jumps.push(Jump { next: test.clone(), end: end.clone(), depth: self.owned.len() });
                self.stmts(body);
                self.jumps.pop();
                self.jump(&test);
                self.start_block(end);
            }
            TypedStmt::For { index, start, end, body, simd, reductions, parallel, rows, gpu, vector } => {
                let range = [self.expr(start), self.expr(end)];
                self.vector = *vector;
                if parallel.is_some() {
                    self.rows = rows.iter().map(|(soa, length)| (*soa, *index, length.clone())).collect();
                }
                match parallel {
                    // Inside of another one, where every thread is busy already.
                    _ if self.output.device => self.counted_loop(*index, &range, None, |w| w.stmts(body)),
                    Some(captures) if *gpu => self.gpu_loop(*index, &range, body, *simd, reductions, captures),
                    Some(captures) => self.parallel_loop(*index, &range, body, *simd, reductions, captures),
                    None if *simd => self.simd_loop(*index, &range, body, reductions),
                    None => self.ordinary_loop(*index, &range, body),
                }
                if parallel.is_some() {
                    self.rows.clear();
                }
                self.vector = false;
            }
            TypedStmt::Break | TypedStmt::Continue => {
                let jump = self.jumps.last().expect("sema only allows this inside a loop");
                let (depth, label) = (jump.depth, if matches!(s, TypedStmt::Break) { &jump.end } else { &jump.next });
                let label = label.clone();
                self.free_down_to(depth, None);
                self.jump(&label);
            }
        }
    }

    fn let_stmt(&mut self, local: LocalId, value: &TypedExpr) {
        if let Base::Soa { grows, .. } = value.ty.base
            && (grows || !matches!(value.kind, TypedExprKind::Borrow(_)))
        {
            // Its length is not known before the loop, and in a copy of the loop its columns would get the same names.
            self.ahead = None;
        }
        match (&value.kind, value.ty) {
            (kind, Ty { base: Base::Soa { element, grows: true, .. }, by: By::Value }) => {
                let new = matches!(kind, TypedExprKind::Soa(_));
                let whole = if new { "zeroinitializer".into() } else { self.expr(value) };
                let header = self.local_name(local);
                let ty = self.value_type(value.ty);
                self.alloca(&header, &ty, 8);
                self.line(&format!("store {ty} {whole}, ptr {header}, align 8"));
                self.owned.last_mut().expect("inside a block").push(Owned::List(local));
                self.slots.insert(local, Slot::List { header, element });
            }
            (TypedExprKind::Borrow(place), Ty { base: Base::Soa { grows: true, .. }, .. }) => {
                let slot = self.slot(place.root);
                self.slots.insert(local, slot);
            }
            (TypedExprKind::Soa(_), Ty { base: Base::Soa { element, len: Some(n), .. }, .. }) if self.output.device => {
                let (columns, _) = self.column_names(local, element);
                let sizes: Vec<_> =
                    (0..columns.len()).map(|field| align(self.module, self.field_type(element, field))).collect();
                self.output.needs.careful = true;
                let bytes = n.saturating_mul(sizes.iter().sum());
                self.output.local_bytes = self.output.local_bytes.saturating_add(bytes);
                let fits = self.output.local_bytes <= GPU_LOCAL_BYTES;
                if !fits {
                    self.line("call void @apx.rt.give_up()");
                }
                for (column, size) in columns.iter().zip(sizes) {
                    let bytes = if fits { n * size } else { 0 };
                    self.alloca(column, &format!("[{bytes} x i8]"), 64);
                    self.line(&format!("call void @llvm.memset.p0.i64(ptr {column}, i8 0, i64 {bytes}, i1 false)"));
                }
                self.slots.insert(local, Slot::Columns { columns, len: n.to_string() });
            }
            (TypedExprKind::Soa(_), Ty { base: Base::Soa { element, len: Some(n), .. }, .. })
                if self.on_stack(element, n) =>
            {
                let (columns, _) = self.column_names(local, element);
                for (field, column) in columns.iter().enumerate() {
                    let bytes = n * align(self.module, self.field_type(element, field));
                    self.alloca(column, &format!("[{bytes} x i8]"), 64);
                    self.line(&format!("call void @llvm.memset.p0.i64(ptr {column}, i8 0, i64 {bytes}, i1 false)"));
                }
                self.slots.insert(local, Slot::Columns { columns, len: n.to_string() });
            }
            (TypedExprKind::Soa(from), Ty { base: Base::Soa { element, len, .. }, .. }) => {
                let count = from.as_ref().map(|from| {
                    let count = self.expr(from);
                    // The same limit as for constants.
                    let fits = self.value(&format!("icmp ule i64 {count}, {}", 1u64 << 48));
                    self.require(&fits, "a `soa` cannot have a length of %llu", [&count, "0"], from.span);
                    count
                });
                let (columns, _) = self.column_names(local, element);
                for (field, column) in columns.iter().enumerate() {
                    let size = align(self.module, self.field_type(element, field));
                    let bytes = match &count {
                        Some(count) => self.value(&format!("mul i64 {count}, {size}")),
                        None => (len.expect("the length is in one of the two") * size).to_string(),
                    };
                    // Nine cache lines apart. In a small loop that runs over and over, one line apart was 10% slower.
                    let stagger = self.buffers * 9 % 64 * 64;
                    self.buffers += 1;
                    self.line(&format!(
                        "{column} = call noalias align 64 ptr @apx.rt.alloc(i64 {bytes}, i64 {stagger})"
                    ));
                }
                self.owned.last_mut().expect("inside a block").extend(columns.iter().cloned().map(Owned::Column));
                let len = count.or(len.map(|n| n.to_string())).expect("the length is in one of the two");
                self.slots.insert(local, Slot::Columns { columns, len });
            }
            (_, Ty { base: Base::Soa { .. }, .. }) => {
                let (columns, len) = self.borrowed(value);
                self.slots.insert(local, Slot::Columns { columns, len });
            }
            (_, ty) => {
                if let Some(ahead) = &mut self.ahead {
                    ahead.lets.push((local, value.clone()));
                }
                let value = self.expr(value);
                if ty.by == By::Value {
                    let slot = self.stack_slot(local);
                    self.store(&slot, ty, &value);
                } else {
                    self.slots.insert(local, Slot::Pointer(value));
                }
            }
        }
    }

    /// Whether a new `soa` is small enough for the stack, which costs nothing. Recursion would run out of stack, and
    /// `runtime/gpu.ll` has to hear about every buffer that is gone.
    fn on_stack(&mut self, element: StructId, len: u64) -> bool {
        let sizes = self.module.structs[element].fields.iter().map(|f| align(self.module, f.ty));
        let bytes = len.saturating_mul(sizes.sum()).saturating_add(self.stack_bytes);
        let fits = bytes <= STACK_BYTES && !self.function.recursive && !self.tracked;
        if fits {
            self.stack_bytes = bytes;
        }
        fits
    }

    fn assign(&mut self, target: &Place, op: Option<BinaryOp>, value: &TypedExpr, reduction: bool) {
        if let Some(ahead) = &mut self.ahead {
            ahead.changed.push(target.root);
        }
        let mut flags = "";
        let new = match &value.kind {
            // `total += a * b` can only become one fused multiply-add if the multiplication allows it as well.
            TypedExprKind::Binary(BinaryOp::Mul, l, r) if reduction && value.ty.is_float() => {
                flags = "reassoc contract ";
                let (l, r) = (self.expr(l), self.expr(r));
                self.binary(BinaryOp::Mul, value.ty, &l, &r, "contract ", value.span)
            }
            _ => self.expr(value),
        };
        if reduction && value.ty.is_float() {
            flags = "reassoc contract ";
        }
        if let Some(Step::Column { field, .. }) = target.path.last() {
            self.written.insert((target.root, *field));
        }
        if let Some(Step::Element(index)) = target.path.last() {
            let (columns, index) = self.element(target, index);
            columns.iter().for_each(|column| self.touch(column, true));
            self.written.extend((0..columns.len()).map(|field| (target.root, field)));
            return self.store_element(&columns, &index, target.ty, &new);
        }
        let address = self.address(target, true);
        let new = match op {
            None => new,
            Some(op) => {
                let old = self.load(&address, target.ty);
                self.binary(op, target.ty, &old, &new, flags, value.span)
            }
        };
        self.store(&address, target.ty, &new);
    }

    /// A loop inside a `simd for` moves to the outside, because only innermost loops can be vectorized:
    ///
    ///     for each batch of passes { for i in start..end { simd for p in batch { body } } }
    ///
    /// The checker made sure that no lane sees what another one does. A batch stays in the fastest cache while the inner
    /// loop goes over it again and again, instead of all the data coming from memory every time.
    // shortcut: always 512 passes, which suits elements of up to about 64 bytes, go by the element size if larger ones
    // turn out slow.
    fn simd_loop(&mut self, index: LocalId, [start, stop]: &[String; 2], body: &[TypedStmt], reductions: &[Reduction]) {
        let [TypedStmt::For { index: inner, start: first, end: last, body, .. }] = body else {
            return self.counted_loop(index, &[start.clone(), stop.clone()], Some(reductions), |w| w.stmts(body));
        };
        let ty = self.function.locals[index].ty;
        let ty_name = self.value_type(ty);
        let [test, inside, end] = ["batch.cond", "batch.body", "batch.end"].map(|name| self.new_label(name));
        let slot = format!("%{test}.at");
        self.alloca(&slot, &ty_name, align(self.module, ty));
        self.store(&slot, ty, start);
        self.jump(&test);
        self.start_block(test.clone());
        let at = self.load(&slot, ty);
        let less = if ty.is_unsigned() { "ult" } else { "slt" };
        let more = self.value(&format!("icmp {less} {ty_name} {at}, {stop}"));
        self.branch(&more, &inside, &end);

        self.start_block(inside);
        // The last batch takes up to 1,023 passes, so there is never a tiny one.
        let left = self.value(&format!("sub {ty_name} {stop}, {at}"));
        let final_one = self.value(&format!("icmp ult {ty_name} {left}, 1024"));
        let after = self.value(&format!("add {ty_name} {at}, 512"));
        let until = self.value(&format!("select i1 {final_one}, {ty_name} {stop}, {ty_name} {after}"));
        let range = [self.expr(first), self.expr(last)];
        // Every round and every batch is added up by itself first. One long `f32` sum would lose far more precision.
        self.subtotal(reductions, |w| {
            w.counted_loop(*inner, &range, None, |w| {
                w.subtotal(reductions, |w| {
                    w.counted_loop(index, &[at, until.clone()], Some(reductions), |w| w.stmts(body));
                });
            });
        });
        self.store(&slot, ty, &until);
        self.jump(&test);
        self.start_block(end);
    }

    /// Lets `inside` start its reductions from nothing, and only then combines them with what was there before.
    fn subtotal(&mut self, reductions: &[Reduction], inside: impl FnOnce(&mut Self)) {
        let mut totals = Vec::new();
        for r in reductions {
            let (slot, ty) = self.reduction(r);
            totals.push(self.load(&slot, ty));
            self.store(&slot, ty, neutral(r.op, ty));
        }
        inside(self);
        for (r, total) in reductions.iter().zip(totals) {
            let (slot, ty) = self.reduction(r);
            let part = self.load(&slot, ty);
            let total = self.binary(r.op, ty, &total, &part, "", Span { start: 0, end: 0 });
            self.store(&slot, ty, &total);
        }
    }

    /// Stack slot and type of a reduction variable.
    fn reduction(&self, r: &Reduction) -> (String, Ty) {
        self.number(r.local)
    }

    /// Stack slot and type of a variable that holds a number.
    fn number(&self, id: LocalId) -> (String, Ty) {
        let Slot::Stack(slot) = self.slot(id) else { unreachable!("numbers are always on the stack") };
        (slot, self.function.locals[id].ty)
    }

    /// A loop that checks its indexes. If there is no other loop inside, it is written twice: when it starts, the program
    /// looks at whether all indexes that move in even steps will stay in range, and then runs the copy that does not
    /// check those. LLVM can turn that one into vector code also if only some passes use an index.
    fn ordinary_loop(&mut self, index: LocalId, range: &[String; 2], body: &[TypedStmt]) {
        if body.iter().any(|s| s.has_loop(&self.output.loopers)) {
            return self.counted_loop(index, range, None, |w| w.stmts(body));
        }
        let before = std::mem::take(&mut self.out);
        self.ahead = Some(Ahead::default());
        self.counted_loop(index, range, None, |w| w.stmts(body));
        let checked = std::mem::replace(&mut self.out, before);
        let Some((fits, known)) = self.ahead.take().and_then(|ahead| self.look_ahead(index, range, ahead)) else {
            self.out += &checked;
            return;
        };
        let [free, careful, end] = ["loop.free", "loop.careful", "loop.end"].map(|name| self.new_label(name));
        self.branch(&fits, &free, &careful);
        self.start_block(free);
        self.known = known.into_iter();
        self.counted_loop(index, range, None, |w| w.stmts(body));
        self.jump(&end);
        self.start_block(careful);
        self.out += &checked;
        self.jump(&end);
        self.start_block(end);
    }

    /// Whether the indexes that move in even steps are in range in every pass, and which of all `indexes` those are.
    fn look_ahead(
        &mut self,
        index: LocalId,
        [start, stop]: &[String; 2],
        Ahead { lets, changed, indexes }: Ahead,
    ) -> Option<(String, Vec<bool>)> {
        let mut inside = HashMap::from([(index, Some(true))]);
        inside.extend(changed.iter().map(|&local| (local, None)));
        for (local, value) in &lets {
            let moves = if changed.contains(local) { None } else { moves(value, index, &inside) };
            inside.insert(*local, moves);
        }
        let known: Vec<_> = indexes.iter().map(|(e, ..)| moves(e, index, &inside).is_some()).collect();
        if !known.contains(&true) {
            return None;
        }

        // The indexes in the first, the second and the last pass. Nothing here can fail or change anything.
        let ty = self.function.locals[index].ty;
        let name = self.value_type(ty);
        let second = self.value(&format!("add {name} {start}, 1"));
        let last = self.value(&format!("sub {name} {stop}, 1"));
        let passes = [start, &second, &last].map(|at| {
            let (counter, _) = self.number(index);
            self.store(&counter, ty, at);
            for (local, value) in lets.iter().filter(|(local, _)| inside[local].is_some()) {
                let value = self.expr(value);
                let (slot, ty) = self.number(*local);
                self.store(&slot, ty, &value);
            }
            let known = indexes.iter().zip(&known).filter(|(_, known)| **known);
            let at = known.map(|((e, soa, _), _)| {
                let at = self.expr(e);
                let in_row = self.in_row(*soa, &at).map(|(fits, _)| fits);
                (at, in_row)
            });
            at.collect::<Vec<_>>()
        });

        // Fewer than 2^32 steps of at most 2^31 cannot go all the way around the 64 bits. So if the first and the last
        // index are in range, all others lie between them. The same goes for the row of a pass.
        let (_, count) = self.passes(ty, [start, stop]);
        let none = self.value(&format!("icmp eq i64 {count}, 0"));
        let mut all = self.value(&format!("icmp ult i64 {count}, 4294967296"));
        let lens = indexes.iter().zip(&known).filter(|(_, known)| **known).map(|((_, _, len), _)| len.as_str());
        for (i, len) in lens.enumerate() {
            for fits in [0, 2].iter().filter_map(|pass: &usize| passes[*pass][i].1.as_ref()) {
                all = self.value(&format!("and i1 {all}, {fits}"));
            }
            let [first, second, last] = [0, 1, 2].map(|pass: usize| passes[pass][i].0.as_str());
            let step = self.value(&format!("sub i64 {second}, {first}"));
            let step = self.value(&format!("add i64 {step}, 2147483648"));
            for (value, limit) in [(step.as_str(), "4294967296"), (first, len), (last, len)] {
                let fits = self.value(&format!("icmp ult i64 {value}, {limit}"));
                all = self.value(&format!("and i1 {all}, {fits}"));
            }
        }
        Some((self.value(&format!("or i1 {none}, {all}")), known))
    }

    /// `simd` has the reductions of a `simd for`.
    fn counted_loop(
        &mut self,
        index: LocalId,
        [start, stop]: &[String; 2],
        simd: Option<&[Reduction]>,
        body: impl FnOnce(&mut Self),
    ) {
        let ty = self.function.locals[index].ty;
        let counter = self.stack_slot(index);
        self.store(&counter, ty, start);

        let [test, inside, next, end] =
            ["for.cond", "for.body", "for.next", "for.end"].map(|name| self.new_label(name));
        self.jump(&test);
        self.start_block(test.clone());
        if let Some(reductions) = simd {
            let names: Vec<_> = reductions.iter().map(|r| self.function.locals[r.local].name).collect();
            writeln!(self.out, "  ; simd for, reductions: [{}]", names.join(", ")).unwrap();
        }
        let at = self.load(&counter, ty);
        let (less, no_wrap) = if ty.is_unsigned() { ("ult", "nuw") } else { ("slt", "nsw") };
        let more = self.value(&format!("icmp {less} {} {at}, {stop}", self.value_type(ty)));
        self.branch(&more, &inside, &end);

        self.start_block(inside);
        self.jumps.push(Jump { next: next.clone(), end: end.clone(), depth: self.owned.len() });
        self.in_simd = simd.is_some();
        body(self);
        self.in_simd = false;
        self.jumps.pop();
        self.jump(&next);

        self.start_block(next);
        let at = self.load(&counter, ty);
        let after = self.value(&format!("add {no_wrap} {} {at}, 1", self.value_type(ty)));
        self.store(&counter, ty, &after);
        if simd.is_some() {
            let id = self.output.next_loop;
            self.output.next_loop += 1;
            writeln!(self.output.loops, "!{id} = distinct !{{!{id}, !1}}").unwrap();
            self.line(&format!("br label %{test}, !llvm.loop !{id}"));
        } else {
            self.jump(&test);
        }
        self.start_block(end);
    }

    /// Moves the loop into a function that runs one chunk of it, and has the thread pool call that for every chunk.
    fn parallel_loop(
        &mut self,
        index: LocalId,
        [start, stop]: &[String; 2],
        body: &[TypedStmt],
        simd: bool,
        reductions: &[Reduction],
        captures: &[LocalId],
    ) {
        let f = self.function;
        let id = self.output.next_parallel;
        self.output.next_parallel += 1;
        let name = format!("@apx.{}.parallel.{id}", f.name);
        let index_ty = f.locals[index].ty;
        let index_type = self.value_type(index_ty);
        // Each chunk has reduction variables of its own.
        let rounds = body.iter().any(|s| s.has_loop(&self.output.loopers));
        let most = if rounds { 256 } else { 64 };
        let captures: Vec<_> =
            captures.iter().copied().filter(|id| reductions.iter().all(|r| r.local != *id)).collect();

        let mut passed: Vec<_> = captures.iter().flat_map(|&id| self.pass(id)).collect();
        passed.extend([(index_type.clone(), start.clone()), (index_type.clone(), stop.clone())]);
        let results: Vec<_> = reductions.iter().map(|r| format!("%results.{id}.{}", r.local)).collect();
        for (r, results) in reductions.iter().zip(&results) {
            self.alloca(results, &format!("[{most} x {}]", self.value_type(f.locals[r.local].ty)), 64);
            passed.push(("ptr".into(), results.clone()));
        }

        // The borrow checker made sure that nothing the loop writes can also be reached through something else.
        let mut chunk = Writer::new(self.module, f, self.output);
        chunk.vector = self.vector;
        chunk.rows = self.rows.clone();
        let mut params: Vec<_> = captures.iter().flat_map(|&id| chunk.param(id, " noalias")).collect();
        params.extend(["start", "stop"].map(|end| format!("{index_type} %range.{end}")));
        params.extend(results.iter().map(|results| format!("ptr noalias {results}")));
        params.push("i64 %chunk".into());
        for r in reductions {
            let slot = chunk.stack_slot(r.local);
            let ty = f.locals[r.local].ty;
            chunk.store(&slot, ty, neutral(r.op, ty));
        }
        let (first, len) = chunk.passes(index_ty, ["%range.start", "%range.stop"]);
        let batches = simd && rounds;
        let chunks = chunk.chunks(&len, rounds, batches);
        let range = chunk
            .value(&format!("call {{ i64, i64 }} @apx.rt.chunk(i64 {len}, i64 %chunk, i64 {chunks}, i1 {batches})"));
        let range = [0, 1].map(|end| {
            let offset = chunk.value(&format!("extractvalue {{ i64, i64 }} {range}, {end}"));
            let at = chunk.value(&format!("add i64 {first}, {offset}"));
            chunk.cast(&at, Ty::value(Base::I64), index_ty)
        });
        if simd {
            chunk.simd_loop(index, &range, body, reductions);
        } else {
            chunk.ordinary_loop(index, &range, body);
        }
        for (r, results) in reductions.iter().zip(&results) {
            let (slot, ty) = chunk.reduction(r);
            let value = chunk.load(&slot, ty);
            let at =
                chunk.value(&format!("getelementptr inbounds {}, ptr {results}, i64 %chunk", chunk.value_type(ty)));
            chunk.store(&at, ty, &value);
        }
        chunk.line("ret void");
        let written = std::mem::take(&mut chunk.written);
        // Kept as a function, because `noalias` says the most on its parameters.
        chunk.finish(&format!(
            "; parallel for in {}\ndefine internal void {name}({}) noinline",
            f.name,
            params.join(", ")
        ));

        // The thread pool only hands over a single pointer, so everything goes through a struct.
        let types: Vec<_> = passed.iter().map(|(ty, _)| ty.as_str()).collect();
        let context_type = format!("{{ {} }}", types.join(", "));
        let context = format!("%context.{id}");
        self.alloca(&context, &context_type, 8);
        let mut entry = Writer::new(self.module, f, self.output);
        let mut args = Vec::new();
        for (i, (ty, _)) in passed.iter().enumerate() {
            let at = entry.value(&format!("getelementptr inbounds {context_type}, ptr %context, i32 0, i32 {i}"));
            args.push(format!("{ty} {}", entry.value(&format!("load {ty}, ptr {at}"))));
        }
        entry.line(&format!("call void {name}({}, i64 %chunk)", args.join(", ")));
        entry.line("ret void");
        entry.finish(&format!("define internal void {name}.entry(ptr %context, i64 %chunk)"));

        for &id in &captures {
            if let Slot::Columns { columns, .. } = self.slot(id) {
                for (field, column) in columns.iter().enumerate() {
                    self.touch(column, written.contains(&(id, field)));
                }
            }
        }
        for (i, (ty, value)) in passed.iter().enumerate() {
            let at = self.value(&format!("getelementptr inbounds {context_type}, ptr {context}, i32 0, i32 {i}"));
            self.line(&format!("store {ty} {value}, ptr {at}"));
        }
        let (_, len) = self.passes(index_ty, [start, stop]);
        let chunks = self.chunks(&len, rounds, batches);
        self.line(&format!("call void @apx.rt.parallel(ptr {name}.entry, ptr {context}, i64 {chunks})"));
        self.combine(reductions, &results, &chunks);
    }

    /// How many chunks a parallel loop of `len` passes is cut into. Handing out 256 takes half a microsecond longer than
    /// 64, which shows in a loop with few passes.
    fn chunks(&mut self, len: &str, rounds: bool, batches: bool) -> String {
        if !rounds || batches {
            return if batches { "256" } else { "64" }.into();
        }
        let enough = self.value(&format!("icmp uge i64 {len}, 256"));
        self.value(&format!("select i1 {enough}, i64 256, i64 64"))
    }

    /// First index of a range as `i64`, and how many passes it takes.
    fn passes(&mut self, ty: Ty, [start, stop]: [&str; 2]) -> (String, String) {
        let less = if ty.is_unsigned() { "ult" } else { "slt" };
        let any = self.value(&format!("icmp {less} {} {start}, {stop}", self.value_type(ty)));
        let [first, last] = [start, stop].map(|n| self.cast(n, ty, Ty::value(Base::I64)));
        let distance = self.value(&format!("sub i64 {last}, {first}"));
        let len = self.value(&format!("select i1 {any}, i64 {distance}, i64 0"));
        (first, len)
    }

    /// Runs the loop on the GPU, or as a `parallel for` if that is not possible.
    fn gpu_loop(
        &mut self,
        index: LocalId,
        range: &[String; 2],
        body: &[TypedStmt],
        simd: bool,
        reductions: &[Reduction],
        captures: &[LocalId],
    ) {
        let f = self.function;
        let used: Vec<_> = captures.iter().copied().filter(|id| reductions.iter().all(|r| r.local != *id)).collect();
        let (id, written) = self.kernel(index, body, reductions, &used);

        // Numbers are arguments of the kernel. Everything else is copied, and the kernel gets the address of the copy.
        let index_ty = f.locals[index].ty;
        let (first, passes) = self.passes(index_ty, [&range[0], &range[1]]);
        // `apx.gpu.run` fills in the first one.
        let (mut items, mut args) = (Vec::new(), vec![Ok(("ptr".to_string(), "null".to_string()))]);
        let copied = |items: &mut Vec<[String; 3]>, args: &mut Vec<_>, host: String, size: String, kind: usize| {
            items.push([host, size, kind.to_string()]);
            args.push(Err(items.len() - 1));
        };
        for id in used {
            let ty = f.locals[id].ty;
            match self.flat_slot(id) {
                Slot::List { .. } => unreachable!("`flat_slot` reads it"),
                Slot::Columns { columns, len } => {
                    let Base::Soa { element, .. } = ty.base else { unreachable!("only a `soa` has columns") };
                    for (field, column) in columns.into_iter().enumerate() {
                        let size = align(self.module, self.field_type(element, field));
                        let size = self.value(&format!("mul i64 {len}, {size}"));
                        copied(&mut items, &mut args, column, size, if written.contains(&(id, field)) { 7 } else { 5 });
                    }
                    args.push(Ok(("i64".to_string(), len)));
                }
                Slot::Stack(slot) if ty.is_numeric() => {
                    args.push(Ok((self.value_type(ty), self.load(&slot, ty))));
                }
                Slot::Stack(address) | Slot::Pointer(address) => {
                    let ty = self.memory_type(Ty::value(ty.base));
                    let size = format!("ptrtoint (ptr getelementptr ({ty}, ptr null, i64 1) to i64)");
                    copied(&mut items, &mut args, address, size, 1);
                }
            }
        }
        let few = self.value(&format!("icmp ult i64 {passes}, {GPU_THREADS}"));
        let threads = self.value(&format!("select i1 {few}, i64 {passes}, i64 {GPU_THREADS}"));
        args.extend([Ok(("i64".into(), first)), Ok(("i64".into(), passes))]);
        let mut results = Vec::new();
        for r in reductions {
            let size = align(self.module, f.locals[r.local].ty);
            let size = self.value(&format!("mul i64 {threads}, {size}"));
            let result = self.value(&format!("call ptr @apx.rt.alloc(i64 {size}, i64 0)"));
            results.push(result.clone());
            copied(&mut items, &mut args, result, size, 2);
        }

        let (items_at, args_at) = (format!("%gpu.{id}.items"), format!("%gpu.{id}.args"));
        self.alloca(&items_at, &format!("[{} x %apx.gpu.Item]", items.len()), 8);
        self.alloca(&args_at, &format!("[{} x ptr]", args.len()), 8);
        let item = |i: usize, part: usize| {
            format!("getelementptr inbounds %apx.gpu.Item, ptr {items_at}, i64 {i}, i32 {part}")
        };
        for (i, values) in items.iter().enumerate() {
            for (part, value) in values.iter().enumerate() {
                let at = self.value(&item(i, part));
                self.line(&format!("store {} {value}, ptr {at}", if part == 0 { "ptr" } else { "i64" }));
            }
        }
        for (i, arg) in args.iter().enumerate() {
            let address = match arg {
                Err(copy) => self.value(&item(*copy, 3)),
                Ok((ty, value)) => {
                    let slot = format!("%gpu.{id}.arg.{i}");
                    self.alloca(&slot, ty, 8);
                    self.line(&format!("store {ty} {value}, ptr {slot}"));
                    slot
                }
            };
            let at = self.value(&format!("getelementptr inbounds ptr, ptr {args_at}, i64 {i}"));
            self.line(&format!("store ptr {address}, ptr {at}"));
        }
        let careful = self.value(&format!("load i1, ptr @apx.gpu.careful.{id}"));
        let ran = self.value(&format!(
            "call i1 @apx.gpu.run(ptr @apx.gpu.name.{id}, ptr {items_at}, i64 {}, ptr {args_at}, i64 {threads}, i1 {careful})",
            items.len()
        ));
        let [done, instead, end] = ["gpu.done", "gpu.instead", "gpu.end"].map(|name| self.new_label(name));
        self.branch(&ran, &done, &instead);
        self.start_block(done);
        for (r, results) in reductions.iter().zip(&results) {
            let (slot, ty) = self.reduction(r);
            let (name, op) = (self.value_type(ty), if r.op == BinaryOp::Mul { "mul" } else { "add" });
            let part = self.value(&format!("call {name} @apx.gpu.{op}.{name}(ptr {results}, i64 {threads})"));
            let total = self.load(&slot, ty);
            let total = self.binary(r.op, ty, &total, &part, "", Span { start: 0, end: 0 });
            self.store(&slot, ty, &total);
        }
        self.jump(&end);
        self.start_block(instead);
        self.parallel_loop(index, range, body, simd, reductions, captures);
        self.jump(&end);
        self.start_block(end);
        for result in results {
            self.line(&format!("call void @apx.rt.free(ptr {result})"));
        }
    }

    /// Writes the GPU's version of a loop, which every thread runs. Returns its number and the columns it writes.
    fn kernel(
        &mut self,
        index: LocalId,
        body: &[TypedStmt],
        reductions: &[Reduction],
        used: &[LocalId],
    ) -> (usize, BTreeSet<(LocalId, usize)>) {
        let f = self.function;
        let source = self.output.source;
        let device = self.output.gpu.get_or_insert_with(|| Box::new(Output::new(source, true)));
        let id = device.next_parallel;
        device.next_parallel += 1;

        let mut kernel = Writer::new(self.module, f, device);
        kernel.rows = self.rows.clone();
        let mut params = vec!["i64 %thread.first".to_string()];
        for &id in used {
            let ty = f.locals[id].ty;
            if ty.by == By::Value && !matches!(ty.base, Base::Soa { .. }) && !ty.is_numeric() {
                let name = kernel.local_name(id);
                params.push(format!("ptr noalias {name}"));
                kernel.slots.insert(id, Slot::Stack(name));
            } else {
                params.extend(kernel.param(id, " noalias"));
            }
        }
        params.extend(["i64 %range.first".into(), "i64 %range.passes".into()]);
        for r in reductions {
            params.push(format!("ptr noalias %results.{}", r.local));
            let slot = kernel.stack_slot(r.local);
            let ty = f.locals[r.local].ty;
            kernel.store(&slot, ty, neutral(r.op, ty));
        }
        // Threads come in blocks of 256, so the last ones may have nothing to do.
        let i64_ty = Ty::value(Base::I64);
        let thread = kernel.value("call i64 @apx.rt.thread()");
        let thread = kernel.value(&format!("add i64 %thread.first, {thread}"));
        let any = kernel.value(&format!("icmp ult i64 {thread}, %range.passes"));
        kernel.alloca("%pass.at", "i64", 8);
        kernel.store("%pass.at", i64_ty, &thread);
        let [run, done, end] = ["run", "done", "end"].map(|name| kernel.new_label(name));
        kernel.branch(&any, &run, &end);
        kernel.start_block(run.clone());
        // Neighbouring threads run neighbouring passes, which is how GPUs like to read memory.
        let pass = kernel.load("%pass.at", i64_ty);
        let next = kernel.value(&format!("add i64 {pass}, {GPU_THREADS}"));
        kernel.store("%pass.at", i64_ty, &next);
        let at = kernel.value(&format!("add i64 %range.first, {pass}"));
        let ty = f.locals[index].ty;
        let at = kernel.cast(&at, i64_ty, ty);
        let after = kernel.value(&format!("add {} {at}, 1", kernel.value_type(ty)));
        // A loop of a single pass, for `continue`.
        kernel.counted_loop(index, &[at, after], None, |w| w.stmts(body));
        let more = kernel.value(&format!("icmp ult i64 {next}, %range.passes"));
        kernel.branch(&more, &run, &done);
        kernel.start_block(done);
        for r in reductions {
            let (slot, ty) = kernel.reduction(r);
            let value = kernel.load(&slot, ty);
            let name = kernel.value_type(ty);
            let to = kernel.value(&format!("getelementptr inbounds {name}, ptr %results.{}, i64 {thread}", r.local));
            kernel.store(&to, ty, &value);
        }
        kernel.jump(&end);
        kernel.start_block(end);
        kernel.line("ret void");
        let written = std::mem::take(&mut kernel.written);
        // PTX allows no dots in names.
        kernel.finish(&format!("; gpu for in {}\ndefine ptx_kernel void @apx_gpu_{id}({})", f.name, params.join(", ")));
        let needs = std::mem::take(&mut device.needs);
        device.kernels.push(needs);
        self.output.texts += &text_constant(&format!("@apx.gpu.name.{id}"), &format!("apx_gpu_{id}"));
        (id, written)
    }

    /// Adds up what the chunks of a parallel loop found, always in the same order.
    fn combine(&mut self, reductions: &[Reduction], results: &[String], chunks: &str) {
        if reductions.is_empty() {
            return;
        }
        let (combine, end) = (self.new_label("combine.loop"), self.new_label("combine.end"));
        let before = self.block.clone();
        self.jump(&combine);
        self.start_block(combine.clone());
        let chunk = self.value(&format!("phi i64 [ 0, %{before} ], [ %{combine}.next, %{combine} ]"));
        for (r, results) in reductions.iter().zip(results) {
            let (slot, ty) = self.reduction(r);
            let at = self.value(&format!("getelementptr inbounds {}, ptr {results}, i64 {chunk}", self.value_type(ty)));
            let (total, part) = (self.load(&slot, ty), self.load(&at, ty));
            let total = self.binary(r.op, ty, &total, &part, "", Span { start: 0, end: 0 });
            self.store(&slot, ty, &total);
        }
        self.line(&format!("%{combine}.next = add i64 {chunk}, 1"));
        let more = self.value(&format!("icmp ult i64 %{combine}.next, {chunks}"));
        self.branch(&more, &combine, &end);
        self.start_block(end);
    }

    // ---- Memory ----

    fn load(&mut self, address: &str, ty: Ty) -> String {
        let value =
            self.value(&format!("load {}, ptr {address}, align {}", self.memory_type(ty), align(self.module, ty)));
        self.unpack(ty, value)
    }

    fn store(&mut self, address: &str, ty: Ty, value: &str) {
        let value = self.pack(ty, value);
        self.line(&format!("store {} {value}, ptr {address}, align {}", self.memory_type(ty), align(self.module, ty)));
    }

    fn pack(&mut self, ty: Ty, value: &str) -> String {
        if ty == Ty::BOOL { self.value(&format!("zext i1 {value} to i8")) } else { value.into() }
    }

    fn unpack(&mut self, ty: Ty, value: String) -> String {
        if ty == Ty::BOOL { self.value(&format!("trunc i8 {value} to i1")) } else { value }
    }

    /// Column pointers and length of a `soa` place.
    fn columns(&mut self, place: &Place) -> (Vec<String>, String) {
        match self.slot(place.root) {
            Slot::Columns { columns, len } => (columns, len),
            Slot::List { header, element } => {
                let (columns, len) = self.read_list(&header, element);
                if self.tracked {
                    self.late.extend(columns.iter().cloned());
                }
                (columns, len)
            }
            _ => unreachable!("a `soa` cannot be inside anything else"),
        }
    }

    /// The same for anything that borrows a `soa`.
    fn borrowed(&mut self, e: &TypedExpr) -> (Vec<String>, String) {
        match &e.kind {
            TypedExprKind::Borrow(place) => self.columns(place),
            TypedExprKind::Builtin(Builtin::Bytes, args) => {
                let text = self.expr(&args[0]);
                let len = self.length(&args[0], &text);
                (vec![text], len)
            }
            TypedExprKind::Builtin(Builtin::Slice, args) => {
                let start = self.expr(&args[1]);
                let end = args.get(2).map(|end| (self.expr(end), end.span));
                let (columns, len) = self.borrowed(&args[0]);
                // `runtime/gpu.ll` only knows the whole columns. No loop there can change them as long as this borrow lasts.
                columns.iter().for_each(|column| self.touch(column, e.ty.by == By::Mut));
                let end = match end {
                    Some((end, span)) => {
                        let ok = self.value(&format!("icmp ule i64 {end}, {len}"));
                        self.require(&ok, "this part ends at %llu, but the length is %llu", [&end, &len], span);
                        end
                    }
                    None => len,
                };
                let ok = self.value(&format!("icmp ule i64 {start}, {end}"));
                let message = "this part starts at %llu, which is after its end at %llu";
                self.require(&ok, message, [&start, &end], args[1].span);
                let Base::Soa { element, .. } = e.ty.base else { unreachable!("sema checked this") };
                let part = columns.iter().enumerate().map(|(field, column)| {
                    let ty = self.memory_type(self.field_type(element, field));
                    self.value(&format!("getelementptr inbounds {ty}, ptr {column}, i64 {start}"))
                });
                (part.collect(), self.value(&format!("sub i64 {end}, {start}")))
            }
            _ => unreachable!("nothing else borrows a `soa`"),
        }
    }

    /// The length of a `str`, whose value is `text`.
    fn length(&mut self, e: &TypedExpr, text: &str) -> String {
        match &e.kind {
            TypedExprKind::Str(text) => text.len().to_string(),
            _ => self.value(&format!("call i64 @apx.rt.length(ptr {text})")),
        }
    }

    /// The header of a `soa` whose length is about to change, and what its elements are. `runtime/gpu.ll` knows columns by
    /// their address and length, so none of them can stay on the card.
    fn growing(&mut self, e: &TypedExpr) -> (String, StructId) {
        let TypedExprKind::Borrow(place) = &e.kind else { unreachable!("sema only allows a borrow") };
        let Slot::List { header, element } = self.slot(place.root) else { unreachable!("`read_lists` leaves it") };
        // Looking ahead would need a length that stays the same.
        self.ahead = None;
        if self.tracked {
            for column in self.read_list(&header, element).0 {
                self.line(&format!("call void @apx.gpu.host(ptr {column}, i1 true)"));
                self.line(&format!("call void @apx.gpu.forget(ptr {column})"));
            }
        }
        self.output.lists.insert(element);
        (header, element)
    }

    /// Makes sure that there is room for `more` elements. Returns the columns, the old and the new length.
    fn make_room(&mut self, header: &str, element: StructId, more: &str) -> (Vec<String>, String, String) {
        let len = self.load(header, Ty::USIZE);
        let sum = self.value(&format!("add i64 {len}, {more}"));
        let room = self.value(&format!("getelementptr inbounds i8, ptr {header}, i64 8"));
        let room = self.load(&room, Ty::USIZE);
        let fits = self.value(&format!("icmp ule i64 {sum}, {room}"));
        let [grow, ready] = ["list.grow", "list.ready"].map(|name| self.new_label(name));
        self.branch(&fits, &ready, &grow);
        self.start_block(grow);
        self.line(&format!("call void @apx.rt.grow.{}(ptr {header}, i64 {sum})", self.module.structs[element].name));
        self.jump(&ready);
        self.start_block(ready);
        (self.read_list(header, element).0, len, sum)
    }

    /// Element `index` of a `soa` with these columns.
    fn load_element(&mut self, columns: &[String], index: &str, ty: Ty) -> String {
        let Base::Struct(id) = ty.base else {
            let at = self.value(&format!(
                "getelementptr inbounds {}, ptr {}, i64 {index}",
                self.memory_type(ty),
                columns[0]
            ));
            return self.load(&at, ty);
        };
        let name = self.value_type(ty);
        let mut whole = "poison".to_string();
        for (field, column) in columns.iter().enumerate() {
            let ty = self.field_type(id, field);
            let (memory, align) = (self.memory_type(ty), align(self.module, ty));
            let at = self.value(&format!("getelementptr inbounds {memory}, ptr {column}, i64 {index}"));
            let part = self.value(&format!("load {memory}, ptr {at}, align {align}"));
            whole = self.value(&format!("insertvalue {name} {whole}, {memory} {part}, {field}"));
        }
        whole
    }

    fn store_element(&mut self, columns: &[String], index: &str, ty: Ty, value: &str) {
        for (field, column) in columns.iter().enumerate() {
            let (ty, part) = match ty.base {
                // Struct values hold fields in their memory form already.
                Base::Struct(id) => {
                    let part = self.value(&format!("extractvalue {} {value}, {field}", self.value_type(ty)));
                    (self.field_type(id, field), part)
                }
                _ => (ty, self.pack(ty, value)),
            };
            let memory = self.memory_type(ty);
            let at = self.value(&format!("getelementptr inbounds {memory}, ptr {column}, i64 {index}"));
            self.line(&format!("store {memory} {part}, ptr {at}, align {}", align(self.module, ty)));
        }
    }

    /// Column pointers and checked index for an element of a `soa`.
    fn element(&mut self, place: &Place, index: &TypedExpr) -> (Vec<String>, String) {
        // First, because it can change the length.
        let at = self.expr(index);
        let (columns, len) = self.columns(place);
        if !self.in_simd && !self.known.next().unwrap_or(false) {
            if let Some(ahead) = &mut self.ahead {
                ahead.indexes.push((index.clone(), place.root, len.clone()));
            }
            let ok = self.value(&format!("icmp ult i64 {at}, {len}"));
            self.require(&ok, "index %llu is out of range for length %llu", [&at, &len], index.span);
            if let Some((ok, start)) = self.in_row(place.root, &at) {
                let message = "index %llu is not in the row of this pass, which starts at %llu";
                self.require(&ok, message, [&at, &start], index.span);
            }
        }
        (columns, at)
    }

    /// Whether the index `at` is in the row that belongs to this pass of a `parallel for`, and where the row starts. `None`
    /// if the `soa` is not divided into rows.
    fn in_row(&mut self, soa: LocalId, at: &str) -> Option<(String, String)> {
        let (_, index, length) = self.rows.iter().find(|(row_of, ..)| *row_of == soa)?.clone();
        let (slot, ty) = self.number(index);
        let pass = self.load(&slot, ty);
        let pass = self.cast(&pass, ty, Ty::USIZE);
        let value = self.expr(&length);
        let length = self.cast(&value, length.ty, Ty::USIZE);
        // Rows that start beyond 2^64 would end up on top of the first ones.
        let product = self.value(&format!("call {{ i64, i1 }} @llvm.umul.with.overflow.i64(i64 {pass}, i64 {length})"));
        let start = self.value(&format!("extractvalue {{ i64, i1 }} {product}, 0"));
        let wraps = self.value(&format!("extractvalue {{ i64, i1 }} {product}, 1"));
        let offset = self.value(&format!("sub i64 {at}, {start}"));
        let before_end = self.value(&format!("icmp ult i64 {offset}, {length}"));
        let after_start = self.value(&format!("icmp uge i64 {at}, {start}"));
        let inside = self.value(&format!("and i1 {before_end}, {after_start}"));
        Some((self.value(&format!("select i1 {wraps}, i1 false, i1 {inside}")), start))
    }

    /// Address of anything but a whole `soa` or `soa` element. `write`: it may be used to change the value.
    fn address(&mut self, place: &Place, write: bool) -> String {
        if let Some(Step::Column { field, index }) = place.path.last() {
            let (columns, at) = self.element(place, index);
            self.touch(&columns[*field], write);
            let ty = self.memory_type(place.ty);
            return self.value(&format!("getelementptr inbounds {ty}, ptr {}, i64 {at}", columns[*field]));
        }
        let (Slot::Stack(mut address) | Slot::Pointer(mut address) | Slot::List { header: mut address, .. }) =
            self.slot(place.root)
        else {
            unreachable!("handled through its columns")
        };
        let mut base = self.function.locals[place.root].ty.base;
        for step in &place.path {
            if let (Step::Field(field), Base::Struct(id)) = (step, base) {
                let ty = self.value_type(Ty::value(base));
                address = self.value(&format!("getelementptr inbounds {ty}, ptr {address}, i32 0, i32 {field}"));
                base = self.field_type(id, *field).base;
            }
        }
        address
    }

    // ---- Expressions ----

    fn expr(&mut self, e: &TypedExpr) -> String {
        match &e.kind {
            TypedExprKind::Int(n) => n.to_string(),
            TypedExprKind::Float(n) => float(*n, e.ty),
            TypedExprKind::Bool(b) => b.to_string(),
            TypedExprKind::Str(text) => self.output.string(text),
            TypedExprKind::Load(place) => match (place.path.last(), place.ty.base) {
                (Some(Step::Element(index)), _) => {
                    let (columns, index) = self.element(place, index);
                    columns.iter().for_each(|column| self.touch(column, false));
                    self.load_element(&columns, &index, place.ty)
                }
                _ => {
                    let address = self.address(place, false);
                    self.load(&address, place.ty)
                }
            },
            TypedExprKind::Borrow(place) => {
                if let Some(ahead) = self.ahead.as_mut().filter(|_| e.ty.by == By::Mut) {
                    ahead.changed.push(place.root);
                }
                self.address(place, e.ty.by == By::Mut)
            }
            TypedExprKind::SoaLen(place) => self.columns(place).1,
            TypedExprKind::Soa(_) => unreachable!("only appears in a `let`"),
            TypedExprKind::Unary(op, x) => {
                let ty = self.value_type(x.ty);
                let x_value = self.expr(x);
                self.value(&match op {
                    UnaryOp::Neg if x.ty.is_float() => format!("fneg {ty} {x_value}"),
                    UnaryOp::Neg => format!("sub {ty} 0, {x_value}"),
                    _ if x.ty == Ty::BOOL => format!("xor i1 {x_value}, true"),
                    _ => format!("xor {ty} {x_value}, -1"),
                })
            }
            TypedExprKind::Binary(op @ (BinaryOp::And | BinaryOp::Or), l, r) => {
                let (rest, end) = (self.new_label("logic.rest"), self.new_label("logic.end"));
                let left = self.expr(l);
                let from_left = self.block.clone();
                let known = *op == BinaryOp::Or;
                let (yes, no) = if known { (&end, &rest) } else { (&rest, &end) };
                self.branch(&left, yes, no);
                self.start_block(rest);
                let right = self.expr(r);
                let from_right = self.block.clone();
                self.jump(&end);
                self.start_block(end);
                self.value(&format!("phi i1 [ {known}, %{from_left} ], [ {right}, %{from_right} ]"))
            }
            TypedExprKind::Binary(op, l, r) if matches!(l.ty.base, Base::Soa { .. }) => {
                let [l, r] = [l, r].map(|e| self.bytes(e));
                let same = self.value(&format!("call i1 @apx.rt.same({l}, {r})"));
                if *op == BinaryOp::Eq { same } else { self.value(&format!("xor i1 {same}, true")) }
            }
            TypedExprKind::Binary(op, l, r) => {
                let (left, right) = (self.expr(l), self.expr(r));
                if l.ty == Ty::STR {
                    let order = self.value(&format!("call i32 @strcmp(ptr {left}, ptr {right})"));
                    return self.binary(*op, Ty::value(Base::I32), &order, "0", "", e.span);
                }
                self.binary(*op, l.ty, &left, &right, "", e.span)
            }
            TypedExprKind::Cast(x) => {
                let value = self.expr(x);
                self.cast(&value, x.ty, e.ty)
            }
            TypedExprKind::Call(id, args) => self.call(*id, args),
            TypedExprKind::Function(id) => {
                let f = &self.module.functions[*id];
                let prefix = if f.external { "" } else { "apx." };
                self.value(&format!("ptrtoint ptr @{prefix}{} to i64", f.name))
            }
            // LLVM's `abs` is for signed numbers.
            TypedExprKind::Math(Math::Abs, args) if e.ty.is_unsigned() => self.expr(&args[0]),
            TypedExprKind::Math(function, args) => {
                let ty = self.value_type(e.ty);
                let slow = function.is_slow(args);
                let mut args: Vec<_> = args.iter().map(|arg| format!("{ty} {}", self.expr(arg))).collect();
                let name = intrinsic(*function, e.ty);
                if name == "abs" {
                    // The lowest number has no positive counterpart and stays as it is.
                    args.push("i1 false".into());
                }
                let bits = match e.ty.base {
                    Base::F32 => "f32",
                    Base::F64 => "f64",
                    _ => ty.as_str(),
                };
                let own = slow && (self.output.device || self.for_simd() && has_fma());
                self.output.uses_math |= own;
                let from = if own { "apx.rt" } else { "llvm" };
                self.value(&format!("call {ty} @{from}.{name}.{bits}({})", args.join(", ")))
            }
            TypedExprKind::Print(args) => {
                let values: Vec<_> = args.iter().map(|x| (self.printed(x), x.ty)).collect();
                if self.output.device {
                    self.device_print(&values);
                } else {
                    let code = self.print(&values);
                    self.out += &code;
                }
                String::new()
            }
            TypedExprKind::PrintTo(to, args) => {
                let grows = matches!(to.ty.base, Base::Soa { grows: true, .. });
                if grows {
                    let values: Vec<_> = args.iter().map(|x| (self.printed(x), x.ty)).collect();
                    let (header, _) = self.growing(to);
                    return self.print_to_list(&header, &values);
                }
                let (columns, size) = self.borrowed(to);
                self.touch(&columns[0], true);
                let values: Vec<_> = args.iter().map(|x| (self.printed(x), x.ty)).collect();
                self.print_to(&format!("ptr {}, i64 {size}", columns[0]), &values)
            }
            TypedExprKind::Builtin(builtin, args) => self.builtin(*builtin, args, e.ty, e.span),
            TypedExprKind::With(local, parts) => {
                self.let_stmt(*local, &parts[0]);
                self.expr(&parts[1])
            }
            TypedExprKind::If(parts) => {
                let [cond, then, otherwise] = &**parts;
                let [yes, no, end] = ["value.then", "value.else", "value.end"].map(|name| self.new_label(name));
                let cond = self.expr(cond);
                self.branch(&cond, &yes, &no);
                let [a, b] = [(yes, then), (no, otherwise)].map(|(label, value)| {
                    self.start_block(label);
                    let value = self.expr(value);
                    let from = self.block.clone();
                    self.jump(&end);
                    format!("[ {value}, %{from} ]")
                });
                self.start_block(end);
                self.value(&format!("phi {} {a}, {b}", self.value_type(e.ty)))
            }
            TypedExprKind::Struct(fields) => {
                let name = self.value_type(e.ty);
                let mut whole = "poison".to_string();
                for (field, value) in fields {
                    let part = self.expr(value);
                    let part = self.pack(value.ty, &part);
                    let ty = self.memory_type(value.ty);
                    whole = self.value(&format!("insertvalue {name} {whole}, {ty} {part}, {field}"));
                }
                whole
            }
            TypedExprKind::FieldOf(base, field) => {
                let whole = self.expr(base);
                let part = self.value(&format!("extractvalue {} {whole}, {field}", self.value_type(base.ty)));
                self.unpack(e.ty, part)
            }
        }
    }

    fn builtin(&mut self, builtin: Builtin, args: &[TypedExpr], ty: Ty, span: Span) -> String {
        match builtin {
            Builtin::Push => {
                let value = self.expr(&args[1]);
                let (header, element) = self.growing(&args[0]);
                let (columns, len, longer) = self.make_room(&header, element, "1");
                self.store_element(&columns, &len, args[1].ty, &value);
                self.store(&header, Ty::USIZE, &longer);
            }
            Builtin::Pop => {
                let (header, element) = self.growing(&args[0]);
                let (columns, len) = self.read_list(&header, element);
                let some = self.value(&format!("icmp ne i64 {len}, 0"));
                self.require(&some, "there is nothing left to `pop`", ["0", "0"], span);
                let last = self.value(&format!("sub i64 {len}, 1"));
                let value = self.load_element(&columns, &last, ty);
                self.store(&header, Ty::USIZE, &last);
                return value;
            }
            Builtin::Resize => {
                let count = self.expr(&args[1]);
                let fits = self.value(&format!("icmp ule i64 {count}, {}", 1u64 << 48));
                self.require(&fits, "a `soa` cannot have a length of %llu", [&count, "0"], args[1].span);
                let (header, element) = self.growing(&args[0]);
                let name = self.module.structs[element].name;
                self.line(&format!("call void @apx.rt.resize.{name}(ptr {header}, i64 {count})"));
            }
            Builtin::Append => {
                let (from, count) = self.borrowed(&args[1]);
                from.iter().for_each(|column| self.touch(column, false));
                let (header, element) = self.growing(&args[0]);
                let (columns, len, longer) = self.make_room(&header, element, &count);
                for (field, (to, from)) in columns.iter().zip(from).enumerate() {
                    let ty = self.field_type(element, field);
                    let memory = self.memory_type(ty);
                    let to = self.value(&format!("getelementptr inbounds {memory}, ptr {to}, i64 {len}"));
                    let bytes = self.value(&format!("mul i64 {count}, {}", align(self.module, ty)));
                    self.line(&format!(
                        "call void @llvm.memcpy.p0.p0.i64(ptr {to}, ptr {from}, i64 {bytes}, i1 false)"
                    ));
                }
                self.store(&header, Ty::USIZE, &longer);
            }
            Builtin::Length => {
                let text = self.expr(&args[0]);
                return self.length(&args[0], &text);
            }
            Builtin::Byte => {
                let text = self.expr(&args[0]);
                let index = self.expr(&args[1]);
                let len = self.length(&args[0], &text);
                let ok = self.value(&format!("icmp ult i64 {index}, {len}"));
                self.require(&ok, "index %llu is out of range for length %llu", [&index, &len], args[1].span);
                return self.load_element(&[text], &index, Ty::U8);
            }
            Builtin::Name => {
                let Base::Enum(id) = args[0].ty.base else { unreachable!("sema checked this") };
                let value = self.expr(&args[0]);
                let names = self.output.names(id, &self.module.enums[id]);
                let at = self.value(&format!("getelementptr inbounds ptr, ptr {names}, i32 {value}"));
                return self.value(&format!("load ptr, ptr {at}, align 8"));
            }
            Builtin::ReadFile => {
                let path = self.bytes(&args[0]);
                let header = self.value_type(ty);
                let list = format!("%{}", self.new_label("file.list"));
                self.alloca(&list, &header, 8);
                self.line(&format!("store {header} zeroinitializer, ptr {list}, align 8"));
                self.output.uses_bytes = true;
                let ok = self.value(&format!("call i1 @apx.file.read({path}, ptr {list})"));
                self.require_file(&ok, "cannot read", &path, args[0].span);
                return self.load(&list, ty);
            }
            Builtin::WriteFile => {
                let [path, text] = [0, 1].map(|i| self.bytes(&args[i]));
                self.output.uses_bytes = true;
                let ok = self.value(&format!("call i1 @apx.file.write({path}, {text})"));
                self.require_file(&ok, "cannot write", &path, args[0].span);
            }
            Builtin::FileExists => {
                let path = self.bytes(&args[0]);
                self.output.uses_bytes = true;
                return self.value(&format!("call i1 @apx.file.exists({path})"));
            }
            Builtin::ReadLine => {
                let (header, _) = self.growing(&args[0]);
                self.output.uses_bytes = true;
                return self.value(&format!("call i1 @apx.file.line(ptr {header})"));
            }
            Builtin::Argument => {
                let index = self.expr(&args[0]);
                self.output.uses_args = true;
                self.output.uses_bytes = true;
                let count = self.value("load i64, ptr @apx.os.arg_count");
                let ok = self.value(&format!("icmp ult i64 {index}, {count}"));
                let message = "there is no argument %llu: the program got %llu";
                self.require(&ok, message, [&index, &count], args[0].span);
                let all = self.value("load ptr, ptr @apx.os.arg_list");
                let at = self.value(&format!("getelementptr inbounds ptr, ptr {all}, i64 {index}"));
                return self.value(&format!("load ptr, ptr {at}, align 8"));
            }
            Builtin::ArgumentCount => {
                self.output.uses_args = true;
                self.output.uses_bytes = true;
                return self.value("load i64, ptr @apx.os.arg_count");
            }
            Builtin::Slice | Builtin::Bytes => unreachable!("only used through `borrowed`"),
        }
        String::new()
    }

    /// The address and the length of borrowed bytes, as two arguments of a call.
    fn bytes(&mut self, e: &TypedExpr) -> String {
        let (columns, len) = self.borrowed(e);
        self.touch(&columns[0], false);
        format!("ptr {}, i64 {len}", columns[0])
    }

    /// A value for `print`. Of borrowed bytes, what `bytes` gives.
    fn printed(&mut self, e: &TypedExpr) -> String {
        if let Base::Soa { .. } = e.ty.base { self.bytes(e) } else { self.expr(e) }
    }

    /// Stops the program with the name of the file, whose address and length are in `path`.
    fn require_file(&mut self, ok: &str, what: &str, path: &str, span: Span) {
        let (address, len) = path.split_once(", i64 ").expect("made by `bytes`");
        let address = self.value(&format!("ptrtoint {address} to i64"));
        self.require(ok, &format!("{what} `%.*s`"), [len, &address], span);
    }

    /// Code that prints one line, with `runtime/print.ll`.
    fn print(&mut self, values: &[(String, Ty)]) -> String {
        let before = std::mem::take(&mut self.out);
        self.line("call void @apx.print.begin()");
        for (i, (value, ty)) in values.iter().enumerate() {
            // A space or the end of the line. As many digits as the type can be trusted for.
            let after = match i + 1 < values.len() {
                true => 32,
                false => NEW_LINE.bytes().rev().fold(0, |all, b| all << 8 | b as u16),
            };
            let (function, operands) = self.printer(value, *ty);
            self.line(&format!("call void @apx.print.{function}({operands}, i16 {after})"));
        }
        self.line("call void @apx.print.end()");
        std::mem::replace(&mut self.out, before)
    }

    /// The function in `runtime/print.ll` for a value, and its operands apart from the last one.
    fn printer(&mut self, value: &str, ty: Ty) -> (&'static str, String) {
        match ty.base {
            Base::Bool => {
                let word = self.value(&format!("select i1 {value}, ptr @apx.rt.true, ptr @apx.rt.false"));
                ("text", format!("ptr {word}"))
            }
            Base::Str => ("text", format!("ptr {value}")),
            Base::Soa { .. } => ("piece", value.into()),
            Base::F32 => ("float", format!("double {}, i64 7", self.cast(value, ty, Ty::value(Base::F64)))),
            Base::F64 => ("float", format!("double {value}, i64 15")),
            Base::Usize => ("usize", format!("i64 {value}")),
            _ => ("i64", format!("i64 {}", self.cast(value, ty, Ty::value(Base::I64)))),
        }
    }

    /// Writes the values to memory, with a space between them. `to` has its address and size. Returns how many bytes
    /// are used.
    fn print_to(&mut self, to: &str, values: &[(String, Ty)]) -> String {
        self.line("call void @apx.print.begin()");
        let mut used = "0".to_string();
        for (i, (value, ty)) in values.iter().enumerate() {
            if i > 0 {
                used = self.value(&format!("call i64 @apx.print.add({to}, i64 {used}, ptr @apx.print.space, i64 1)"));
            }
            let (function, operands) = self.printer(value, *ty);
            used = if function == "piece" {
                self.value(&format!("call i64 @apx.print.add({to}, i64 {used}, {operands})"))
            } else if function == "text" {
                // Can be longer than the buffer that numbers go through.
                let bytes = self.value(&format!("call i64 @strlen({operands})"));
                self.value(&format!("call i64 @apx.print.add({to}, i64 {used}, {operands}, i64 {bytes})"))
            } else {
                let mark = self.value("call i64 @apx.print.mark()");
                self.line(&format!("call void @apx.print.{function}({operands}, i16 32)"));
                self.value(&format!("call i64 @apx.print.move({to}, i64 {used}, i64 {mark})"))
            };
        }
        self.line("call void @apx.print.unlock()");
        used
    }

    /// The same, but at the end of a `soa` that grows, so everything fits.
    fn print_to_list(&mut self, header: &str, values: &[(String, Ty)]) -> String {
        self.output.uses_bytes = true;
        let before = self.load(header, Ty::USIZE);
        self.line("call void @apx.print.begin()");
        for (i, (value, ty)) in values.iter().enumerate() {
            if i > 0 {
                self.line(&format!("call void @apx.bytes.add(ptr {header}, ptr @apx.print.space, i64 1)"));
            }
            let (function, operands) = self.printer(value, *ty);
            match function {
                "piece" => self.line(&format!("call void @apx.bytes.add(ptr {header}, {operands})")),
                "text" => {
                    let bytes = self.value(&format!("call i64 @apx.rt.length({operands})"));
                    self.line(&format!("call void @apx.bytes.add(ptr {header}, {operands}, i64 {bytes})"));
                }
                _ => {
                    let mark = self.value("call i64 @apx.print.mark()");
                    self.line(&format!("call void @apx.print.{function}({operands}, i16 32)"));
                    self.line(&format!("call void @apx.bytes.move(ptr {header}, i64 {mark})"));
                }
            }
        }
        self.line("call void @apx.print.unlock()");
        let after = self.load(header, Ty::USIZE);
        self.value(&format!("sub i64 {after}, {before}"))
    }

    /// Leaves the number of a function and the values it should print in a buffer that the CPU reads after the loop.
    fn device_print(&mut self, values: &[(String, Ty)]) {
        self.output.needs.careful = true;
        let id = self.output.next_printer;
        self.output.next_printer += 1;
        let bytes = 8 * (values.len() + 1);

        let line = self.value(&format!("call ptr @apx.rt.record(i64 {bytes})"));
        let fits = self.value(&format!("icmp ne ptr {line}, null"));
        let [write, end] = ["print.write", "print.end"].map(|name| self.new_label(name));
        self.branch(&fits, &write, &end);
        self.start_block(write);
        self.line(&format!("store i64 {id}, ptr {line}"));
        let mut printer = String::new();
        let mut loaded = Vec::new();
        for (i, (value, ty)) in values.iter().enumerate() {
            let at = format!("getelementptr inbounds i64, ptr {{}}, i64 {}", i + 1);
            let to = self.value(&at.replace("{}", &line));
            self.store(&to, *ty, value);
            writeln!(printer, "  %at.{i} = {}", at.replace("{}", "%line")).unwrap();
            writeln!(printer, "  %value.{i} = load {}, ptr %at.{i}", self.memory_type(*ty)).unwrap();
            if *ty == Ty::BOOL {
                writeln!(printer, "  %bit.{i} = trunc i8 %value.{i} to i1").unwrap();
            }
            loaded.push((format!("%{}.{i}", if *ty == Ty::BOOL { "bit" } else { "value" }), *ty));
        }
        self.jump(&end);
        self.start_block(end);
        printer += &self.print(&loaded);
        writeln!(
            self.output.printers,
            "\ndefine internal i64 @apx.gpu.printer.{id}(ptr %line) {{\n{printer}  ret i64 {bytes}\n}}"
        )
        .unwrap();
    }

    /// Whether LLVM has to be able to turn this code into vector code.
    fn for_simd(&self) -> bool {
        self.in_simd || self.vector || self.function.in_simd
    }

    fn call(&mut self, id: FunctionId, args: &[TypedExpr]) -> String {
        let callee = &self.module.functions[id];
        if self.output.device {
            self.output.needs.calls.push(id);
        }
        let mut operands = Vec::new();
        for arg in args {
            match arg.ty.base {
                Base::Soa { grows: true, .. } => {
                    // A function that starts loops on the GPU itself takes care of what it needs.
                    let tracked = self.tracked;
                    self.tracked &= !self.output.starters[id];
                    operands.push(format!("ptr {}", self.growing(arg).0));
                    self.tracked = tracked;
                }
                Base::Soa { .. } => {
                    let (columns, len) = self.borrowed(arg);
                    // A function that starts loops on the GPU itself takes care of what it needs.
                    if self.tracked && !self.output.starters[id] {
                        columns.iter().for_each(|column| self.touch(column, arg.ty.by == By::Mut));
                    }
                    operands.extend(columns.iter().map(|column| format!("ptr {column}")));
                    if !callee.external {
                        operands.push(format!("i64 {len}"));
                    }
                }
                _ => {
                    let value = self.expr(arg);
                    let ty = if callee.external { c_type(self.module, arg.ty) } else { self.value_type(arg.ty) };
                    operands.push(format!("{ty} {value}"));
                }
            }
        }
        // A loop only vectorizes once every call in it is inlined.
        let inline = if self.for_simd() { " alwaysinline" } else { "" };
        let prefix = if callee.external { "" } else { "apx." };
        let ret = self.value_type(callee.ret);
        let call = format!("call {ret} @{prefix}{}({}){inline}", callee.name, operands.join(", "));
        if callee.ret.base == Base::Nothing {
            self.line(&call);
            return String::new();
        }
        self.value(&call)
    }

    /// `ty` is the type of both operands. `flags` are fast-math flags, each followed by a space.
    fn binary(&mut self, op: BinaryOp, ty: Ty, l: &str, r: &str, flags: &str, span: Span) -> String {
        use BinaryOp::*;
        let name = self.value_type(ty);
        if self.output.device && ty.is_float() && op == Rem {
            let wide = Ty::value(Base::F64);
            let (l, r) = (self.cast(l, ty, wide), self.cast(r, ty, wide));
            let result = self.value(&format!("call double @apx.rt.fmod(double {l}, double {r})"));
            return self.cast(&result, wide, ty);
        }
        if ty.is_float() && op == Rem && self.for_simd() && has_fma() {
            self.output.uses_math = true;
            let wide = Ty::value(Base::F64);
            let (l, r) = (self.cast(l, ty, wide), self.cast(r, ty, wide));
            let result = self.value(&format!("call double @apx.rt.remainder(double {l}, double {r})"));
            return self.cast(&result, wide, ty);
        }
        if ty.is_float() {
            let instruction = match op {
                Add => "fadd",
                Sub => "fsub",
                Mul => "fmul",
                Div => "fdiv",
                Rem => "frem",
                Eq => "fcmp oeq",
                Ne => "fcmp une",
                Lt => "fcmp olt",
                Le => "fcmp ole",
                Gt => "fcmp ogt",
                Ge => "fcmp oge",
                _ => unreachable!("sema rejects this on floats"),
            };
            return self.value(&format!("{instruction} {flags}{name} {l}, {r}"));
        }

        let signed = !ty.is_unsigned() && ty != Ty::BOOL;
        if matches!(op, Div | Rem) {
            // Kept inside `simd for` too: x86 has no SIMD integer division, so the check costs no vectorization.
            let ok = self.value(&format!("icmp ne {name} {r}, 0"));
            self.require(&ok, "division by zero", ["0", "0"], span);
            if signed {
                let lowest = if ty.base == Base::I32 { i32::MIN as i64 } else { i64::MIN };
                let a = self.value(&format!("icmp ne {name} {l}, {lowest}"));
                let b = self.value(&format!("icmp ne {name} {r}, -1"));
                let ok = self.value(&format!("or i1 {a}, {b}"));
                self.require(&ok, "the result of this division does not fit", ["0", "0"], span);
            }
        }
        let mut r = r.to_string();
        if matches!(op, Shl | Shr) {
            r = self.value(&format!("and {name} {r}, {}", ty.bits() - 1));
        }
        let instruction = match (op, signed) {
            (Add, _) => "add",
            (Sub, _) => "sub",
            (Mul, _) => "mul",
            (Div, true) => "sdiv",
            (Div, false) => "udiv",
            (Rem, true) => "srem",
            (Rem, false) => "urem",
            (Shl, _) => "shl",
            (Shr, true) => "ashr",
            (Shr, false) => "lshr",
            (BitAnd, _) => "and",
            (BitOr, _) => "or",
            (BitXor, _) => "xor",
            (Eq, _) => "icmp eq",
            (Ne, _) => "icmp ne",
            (Lt, true) => "icmp slt",
            (Lt, false) => "icmp ult",
            (Le, true) => "icmp sle",
            (Le, false) => "icmp ule",
            (Gt, true) => "icmp sgt",
            (Gt, false) => "icmp ugt",
            (Ge, true) => "icmp sge",
            (Ge, false) => "icmp uge",
            (And | Or, _) => unreachable!("written as branches"),
        };
        self.value(&format!("{instruction} {name} {l}, {r}"))
    }

    fn cast(&mut self, value: &str, from: Ty, to: Ty) -> String {
        let from = if from.is_enum() { Ty::value(Base::I32) } else { from };
        let (a, b) = (self.value_type(from), self.value_type(to));
        let vector = is_slow_cast(from, to) && self.for_simd() && !self.output.device;
        let instruction = match (from.is_float(), to.is_float()) {
            _ if a == b => return value.into(),
            (true, false) if vector => return self.float_to_int_in_vectors(value, from, to),
            (false, true) if vector => return self.usize_to_f32_in_vectors(value),
            (true, true) => if b == "double" { "fpext" } else { "fptrunc" }.to_string(),
            // `fptoui` has no result for numbers that do not fit. Within these limits, LLVM can do it in vectors.
            (true, false) if to == Ty::U8 => {
                let low = self.limit(value, &a, "ogt", "0.0");
                let inside = self.limit(&low, &a, "olt", "255.0");
                let whole = self.value(&format!("fptosi {a} {inside} to i32"));
                return self.value(&format!("trunc i32 {whole} to i8"));
            }
            (true, false) => {
                let kind = if to == Ty::USIZE { "ui" } else { "si" };
                let bits = if a == "float" { "f32" } else { "f64" };
                return self.value(&format!("call {b} @llvm.fpto{kind}.sat.{b}.{bits}({a} {value})"));
            }
            (false, true) => if from.is_unsigned() { "uitofp" } else { "sitofp" }.to_string(),
            (false, false) if from == Ty::BOOL || from == Ty::U8 => "zext".into(),
            (false, false) => if b == "i64" { "sext" } else { "trunc" }.to_string(),
        };
        self.value(&format!("{instruction} {a} {value} to {b}"))
    }

    /// The same result as `llvm.fptosi.sat` and `llvm.fptoui.sat`, which x86 only has for one number at a time.
    fn float_to_int_in_vectors(&mut self, x: &str, from: Ty, to: Ty) -> String {
        let ty = self.value_type(from);
        if to == Ty::USIZE {
            let x = self.cast(x, from, Ty::value(Base::F64));
            let low = self.limit(&x, "double", "ogt", "0.0");
            // Cuts it into two halves of 32 bits. Added to 2^52, each ends up in the lowest bits of a float.
            let high = self.value(&format!("fmul double {low}, 0x3DF0000000000000"));
            let high = self.value(&format!("call double @llvm.floor.f64(double {high})"));
            let above = self.value(&format!("fmul double {high}, 0x41F0000000000000"));
            let low = self.value(&format!("fsub double {low}, {above}"));
            let low = self.value(&format!("call double @llvm.floor.f64(double {low})"));
            let [high, low] = [high, low].map(|half| {
                let bits = self.value(&format!("fadd double {half}, 0x4330000000000000"));
                self.value(&format!("bitcast double {bits} to i64"))
            });
            let high = self.value(&format!("shl i64 {high}, 32"));
            let low = self.value(&format!("and i64 {low}, 4294967295"));
            let result = self.value(&format!("or i64 {high}, {low}"));
            let too_large = self.value(&format!("fcmp oge double {x}, 0x43F0000000000000"));
            return self.value(&format!("select i1 {too_large}, i64 -1, i64 {result}"));
        }
        let number = self.value(&format!("fcmp ord {ty} {x}, 0.0"));
        let x = self.value(&format!("select i1 {number}, {ty} {x}, {ty} 0.0"));
        let low = self.limit(&x, &ty, "ogt", "-2147483648.0");
        if from.base == Base::F64 {
            let inside = self.limit(&low, &ty, "olt", "2147483647.0");
            return self.value(&format!("fptosi double {inside} to i32"));
        }
        // An `f32` cannot hold the upper limit. Beyond it the result is undefined, which `freeze` turns into any number.
        let result = self.value(&format!("fptosi float {low} to i32"));
        let result = self.value(&format!("freeze i32 {result}"));
        let too_large = self.value(&format!("fcmp oge float {x}, 2147483648.0"));
        self.value(&format!("select i1 {too_large}, i32 2147483647, i32 {result}"))
    }

    /// `x` if it compares like that to the limit, otherwise the limit. That is a single instruction.
    fn limit(&mut self, x: &str, ty: &str, compare: &str, limit: &str) -> String {
        let inside = self.value(&format!("fcmp {compare} {ty} {x}, {limit}"));
        self.value(&format!("select i1 {inside}, {ty} {x}, {ty} {limit}"))
    }

    /// Goes through `f64`, which x86 can do for several numbers at once. To round only once, whatever an `f64` has no
    /// room for is first squeezed into one bit, far below the last one of an `f32`.
    fn usize_to_f32_in_vectors(&mut self, x: &str) -> String {
        let fits = self.value(&format!("icmp ult i64 {x}, {}", 1u64 << 53));
        let rest = self.value(&format!("and i64 {x}, 2047"));
        let bit = self.value(&format!("add i64 {rest}, 2047"));
        let squeezed = self.value(&format!("or i64 {x}, {bit}"));
        let squeezed = self.value(&format!("and i64 {squeezed}, -2048"));
        let exact = self.value(&format!("select i1 {fits}, i64 {x}, i64 {squeezed}"));
        let wide = self.value(&format!("uitofp i64 {exact} to double"));
        self.value(&format!("fptrunc double {wide} to float"))
    }
}

/// Whether an integer moves with the loop over `index`, always by the same step from one pass to the next. `None` if it
/// can do anything else. `inside` has the same for the variables of the loop. The others keep their value.
fn moves(e: &TypedExpr, index: LocalId, inside: &HashMap<LocalId, Option<bool>>) -> Option<bool> {
    let of = |e: &TypedExpr| moves(e, index, inside);
    match &e.kind {
        _ if !e.ty.is_int() => None,
        TypedExprKind::Int(_) | TypedExprKind::SoaLen(_) => Some(false),
        TypedExprKind::Load(place) if place.path.is_empty() => inside.get(&place.root).copied().unwrap_or(Some(false)),
        TypedExprKind::Load(place) => {
            let in_struct = place.path.iter().all(|step| matches!(step, Step::Deref | Step::Field(_)));
            (in_struct && !inside.contains_key(&place.root)).then_some(false)
        }
        // Smaller types wrap around earlier than an index does, except for the loop's own.
        TypedExprKind::Cast(x) => of(x).filter(|moves| {
            let own = matches!(&x.kind, TypedExprKind::Load(place) if place.root == index);
            !moves || e.ty.bits() == 64 && (own || x.ty.bits() == 64)
        }),
        TypedExprKind::Binary(BinaryOp::Add | BinaryOp::Sub, l, r) => Some(of(l)? | of(r)?),
        TypedExprKind::Binary(BinaryOp::Mul, l, r) => match (of(l)?, of(r)?) {
            (true, true) => None,
            (l, r) => Some(l | r),
        },
        _ => None,
    }
}

/// What a reduction starts from without changing the result.
fn neutral(op: BinaryOp, ty: Ty) -> &'static str {
    match (op, ty.is_float()) {
        (BinaryOp::Mul, true) => "1.0",
        (BinaryOp::Mul, false) => "1",
        // Adding 0.0 would turn -0.0 into 0.0.
        (_, true) => "-0.0",
        (_, false) => "0",
    }
}

/// Text that LLVM reads back as exactly this value. It insists on a dot in decimals.
fn float(n: f64, ty: Ty) -> String {
    let n = if ty.base == Base::F32 { n as f32 as f64 } else { n };
    if !n.is_finite() {
        return format!("0x{:016X}", n.to_bits());
    }
    let text = format!("{n:?}");
    if text.contains('.') { text } else { text.replace('e', ".0e") }
}
