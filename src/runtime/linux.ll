
; ---- What the runtime needs from Linux on x86-64. `windows.ll` defines the same functions. ----

declare i32 @dprintf(i32, ptr, ...)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare i32 @isatty(i32)
declare i32 @pause()
declare i64 @syscall(i64, ...)
declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_setaffinity_np(i64, i64, ptr)
declare i32 @sched_getaffinity(i32, i64, ptr)
declare i32 @sched_setaffinity(i32, i64, ptr)
declare ptr @fopen(ptr, ptr)
declare i32 @fscanf(ptr, ptr, ...)
declare i32 @fgetc(ptr)
declare i32 @fclose(ptr)
declare ptr @dlopen(ptr, i32)
declare ptr @dlsym(ptr, ptr)

; Writes a message with two numbers to stderr.
define internal void @apx.os.complain(ptr %message, i64 %a, i64 %b) {
  %written = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr %message, i64 %a, i64 %b)
  ret void
}

@stdout = external global ptr

; Writes to stdout.
define internal void @apx.os.write(ptr %text, i64 %bytes) {
  %stdout = load ptr, ptr @stdout
  %written = call i64 @fwrite(ptr %text, i64 1, i64 %bytes, ptr %stdout)
  ret void
}

; Whether someone may be watching stdout.
define internal i1 @apx.os.terminal() {
  %device = call i32 @isatty(i32 1)
  %terminal = icmp ne i32 %device, 0
  ret i1 %terminal
}

; Linux always uses UTF-8.
define internal void @apx.os.utf8() {
  ret void
}

define internal void @apx.os.rest() {
  %interrupted = call i32 @pause()
  ret void
}

; Sleeps until woken, unless the value at `%address` is no longer `%old`. May also return for no reason.
; System call 202 is `futex`: 128 waits and 129 wakes, both within this process. It compares 32 bits, which are the lower
; ones here. They only repeat after two billion loops.
define internal void @apx.os.sleep(ptr %address, i64 %old) {
  %low = trunc i64 %old to i32
  %slept = call i64 (i64, ...) @syscall(i64 202, ptr %address, i32 128, i32 %low, ptr null)
  ret void
}

define internal void @apx.os.wake_all(ptr %address) {
  %woken = call i64 (i64, ...) @syscall(i64 202, ptr %address, i32 129, i32 2147483647)
  ret void
}

define internal void @apx.os.wake_one(ptr %address) {
  %woken = call i64 (i64, ...) @syscall(i64 202, ptr %address, i32 129, i32 1)
  ret void
}

; Starts a thread on the processors in `%mask`. If the system refuses, the other threads do the work.
define internal void @apx.os.thread(ptr %code, ptr %argument, i64 %mask) {
  %thread = alloca i64, align 8
  %set = alloca [16 x i64], align 8
  store [16 x i64] zeroinitializer, ptr %set, align 8
  store i64 %mask, ptr %set, align 8
  %error = call i32 @pthread_create(ptr %thread, ptr null, ptr %code, ptr %argument)
  %started = icmp eq i32 %error, 0
  br i1 %started, label %move, label %end
move:
  %id = load i64, ptr %thread, align 8
  %moved = call i32 @pthread_setaffinity_np(i64 %id, i64 128, ptr %set)
  br label %end
end:
  ret void
}

; Keeps the current thread on the processors in `%mask`.
define internal void @apx.os.stay(i64 %mask) {
  %set = alloca [16 x i64], align 8
  store [16 x i64] zeroinitializer, ptr %set, align 8
  store i64 %mask, ptr %set, align 8
  %moved = call i32 @sched_setaffinity(i32 0, i64 128, ptr %set)
  ret void
}

; Bit mask of the processors this program may use.
define internal i64 @apx.os.processors() {
  %set = alloca [16 x i64], align 8
  store [16 x i64] zeroinitializer, ptr %set, align 8
  %known = call i32 @sched_getaffinity(i32 0, i64 128, ptr %set)
  %allowed = load i64, ptr %set, align 8
  ret i64 %allowed
}

@apx.os.fast.path = private constant [28 x i8] c"/sys/devices/cpu_core/cpus\00\00"
@apx.os.fast.mode = private constant [2 x i8] c"r\00"
@apx.os.fast.range = private constant [6 x i8] c"%d-%d\00"

; Bit mask of the fast processors, or 0 if they are all alike. Linux lists them as in `0-15,20` on Intel's hybrid CPUs.
define internal i64 @apx.os.fast_processors() {
entry:
  %first.at = alloca i32, align 4
  %last.at = alloca i32, align 4
  %file = call ptr @fopen(ptr @apx.os.fast.path, ptr @apx.os.fast.mode)
  %missing = icmp eq ptr %file, null
  br i1 %missing, label %none, label %next
none:
  ret i64 0
next:
  %mask = phi i64 [ 0, %entry ], [ %mask.next, %separator ]
  %found = call i32 (ptr, ptr, ...) @fscanf(ptr %file, ptr @apx.os.fast.range, ptr %first.at, ptr %last.at)
  %any = icmp sge i32 %found, 1
  br i1 %any, label %range, label %done
range:
  %first = load i32, ptr %first.at, align 4
  %last.read = load i32, ptr %last.at, align 4
  %single = icmp eq i32 %found, 1
  %last = select i1 %single, i32 %first, i32 %last.read
  br label %add
add:
  %cpu = phi i32 [ %first, %range ], [ %cpu.next, %add.bit ]
  %mask.next = phi i64 [ %mask, %range ], [ %with, %add.bit ]
  %ordered = icmp ule i32 %cpu, %last
  %fits = icmp ult i32 %cpu, 64
  %use = and i1 %ordered, %fits
  br i1 %use, label %add.bit, label %separator
add.bit:
  %shift = zext i32 %cpu to i64
  %bit = shl i64 1, %shift
  %with = or i64 %mask.next, %bit
  %cpu.next = add i32 %cpu, 1
  br label %add
separator:
  %comma = call i32 @fgetc(ptr %file)
  br label %next
done:
  %closed = call i32 @fclose(ptr %file)
  ret i64 %mask
}

@apx.os.cuda.name = private constant [13 x i8] c"libcuda.so.1\00"

; The library of the NVIDIA driver, or null.
define internal ptr @apx.os.cuda() {
  %library = call ptr @dlopen(ptr @apx.os.cuda.name, i32 2)
  ret ptr %library
}

define internal ptr @apx.os.symbol(ptr %library, ptr %name) {
  %symbol = call ptr @dlsym(ptr %library, ptr %name)
  ret ptr %symbol
}
