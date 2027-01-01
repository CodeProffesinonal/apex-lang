
; ---- What the runtime needs from Windows. `linux.ll` defines the same functions. ----

declare ptr @__acrt_iob_func(i32)
declare i32 @fprintf(ptr, ptr, ...)
declare ptr @GetStdHandle(i32)
declare i32 @WriteFile(ptr, ptr, i32, ptr, ptr)
declare i32 @_isatty(i32)
declare i32 @GetConsoleOutputCP()
declare i32 @SetConsoleOutputCP(i32)
declare void @Sleep(i32)
declare i32 @WaitOnAddress(ptr, ptr, i64, i32)
declare void @WakeByAddressAll(ptr)
declare void @WakeByAddressSingle(ptr)
declare ptr @CreateThread(ptr, i64, ptr, ptr, i32, ptr)
declare ptr @GetCurrentProcess()
declare i32 @GetProcessAffinityMask(ptr, ptr, ptr)
declare ptr @GetCurrentThread()
declare i64 @SetThreadAffinityMask(ptr, i64)
declare i32 @GetLogicalProcessorInformationEx(i32, ptr, ptr)
declare ptr @LoadLibraryExA(ptr, ptr, i32)
declare ptr @GetProcAddress(ptr, ptr)
declare ptr @memchr(ptr, i32, i64)
declare i32 @MultiByteToWideChar(i32, i32, ptr, i32, ptr, i32)
declare i32 @WideCharToMultiByte(i32, i32, ptr, i32, ptr, i32, ptr, ptr)
declare ptr @_wfopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare i32 @fgetc(ptr)
declare i32 @ferror(ptr)
declare i32 @fclose(ptr)
declare i32 @_fseeki64(ptr, i64, i32)
declare i64 @_ftelli64(ptr)
declare void @_lock_file(ptr)
declare void @_unlock_file(ptr)
declare i32 @_fgetc_nolock(ptr)
declare i32 @_configure_wide_argv(i32)
declare ptr @__p___wargv()

; Writes a message with two numbers to stderr.
define internal void @apx.os.complain(ptr %message, i64 %a, i64 %b) {
  %stderr = call ptr @__acrt_iob_func(i32 2)
  call i32 (ptr, ptr, ...) @fprintf(ptr %stderr, ptr %message, i64 %a, i64 %b)
  ret void
}

; Writes to stdout. The C library would look at every character once more, to turn `\n` into `\r\n`.
define internal void @apx.os.write(ptr %text, i64 %bytes) {
  %written = alloca i32, align 4
  %stdout = call ptr @GetStdHandle(i32 -11)
  %size = trunc i64 %bytes to i32
  %ok = call i32 @WriteFile(ptr %stdout, ptr %text, i32 %size, ptr %written, ptr null)
  ret void
}

; The first `\n` in a text that Windows would rather see as `\r\n`, or null.
define internal ptr @apx.os.line_end(ptr %text, i64 %bytes) {
  %at = call ptr @memchr(ptr %text, i32 10, i64 %bytes)
  ret ptr %at
}

@apx.os.read_mode = private constant [3 x i16] [i16 114, i16 98, i16 0]
@apx.os.write_mode = private constant [3 x i16] [i16 119, i16 98, i16 0]

; Opens a file whose name is in UTF-8, or returns null. No path has more than 32767 characters.
define internal ptr @apx.os.open(ptr %path, i1 %write) {
  %wide = alloca [32768 x i16], align 2
  %size = call i32 @MultiByteToWideChar(i32 65001, i32 8, ptr %path, i32 -1, ptr %wide, i32 32768)
  %bad = icmp eq i32 %size, 0
  br i1 %bad, label %none, label %open
open:
  %mode = select i1 %write, ptr @apx.os.write_mode, ptr @apx.os.read_mode
  %file = call ptr @_wfopen(ptr %wide, ptr %mode)
  ret ptr %file
none:
  ret ptr null
}

; The size of a file that has just been opened. Negative if it has none.
define internal i64 @apx.os.size(ptr %file) {
  %end = call i32 @_fseeki64(ptr %file, i64 0, i32 2)
  %size = call i64 @_ftelli64(ptr %file)
  %start = call i32 @_fseeki64(ptr %file, i64 0, i32 0)
  ret i64 %size
}

define internal ptr @apx.os.stdin() {
  %stdin = call ptr @__acrt_iob_func(i32 0)
  ret ptr %stdin
}

; Keeps other threads from reading until `release`, so that `next_byte` does not have to.
define internal void @apx.os.hold(ptr %file) {
  call void @_lock_file(ptr %file)
  ret void
}

define internal void @apx.os.release(ptr %file) {
  call void @_unlock_file(ptr %file)
  ret void
}

define internal i32 @apx.os.next_byte(ptr %file) {
  %c = call i32 @_fgetc_nolock(ptr %file)
  ret i32 %c
}

; The arguments of the program, without its own name.
@apx.os.arg_count = internal global i64 0
@apx.os.arg_list = internal global ptr null

; Keeps the arguments in UTF-8. What `main` gets is in an older encoding that lacks most letters.
define internal void @apx.os.args(i32 %count, ptr %args) {
entry:
  %ready = call i32 @_configure_wide_argv(i32 1)
  %wide.at = call ptr @__p___wargv()
  %wide = load ptr, ptr %wide.at
  %all = sext i32 %count to i64
  %others = add i64 %all, -1
  %number = call i64 @llvm.smax.i64(i64 %others, i64 0)
  store i64 %number, ptr @apx.os.arg_count
  %bytes = shl i64 %number, 3
  %list = call ptr @apx.rt.alloc(i64 %bytes, i64 0)
  store ptr %list, ptr @apx.os.arg_list
  br label %next
next:
  %i = phi i64 [ 0, %entry ], [ %behind, %convert ]
  %more = icmp ult i64 %i, %number
  br i1 %more, label %convert, label %end
convert:
  %behind = add i64 %i, 1
  %from.at = getelementptr inbounds ptr, ptr %wide, i64 %behind
  %from = load ptr, ptr %from.at
  %size = call i32 @WideCharToMultiByte(i32 65001, i32 0, ptr %from, i32 -1, ptr null, i32 0, ptr null, ptr null)
  %size.long = zext i32 %size to i64
  %text = call ptr @apx.rt.alloc(i64 %size.long, i64 0)
  %written = call i32 @WideCharToMultiByte(i32 65001, i32 0, ptr %from, i32 -1, ptr %text, i32 %size, ptr null, ptr null)
  %to.at = getelementptr inbounds ptr, ptr %list, i64 %i
  store ptr %text, ptr %to.at
  br label %next
end:
  ret void
}

; Whether someone may be watching stdout.
define internal i1 @apx.os.terminal() {
  %device = call i32 @_isatty(i32 1)
  %terminal = icmp ne i32 %device, 0
  ret i1 %terminal
}

@apx.os.code_page = internal global i32 0

; Makes the console read what the program prints as UTF-8. The setting belongs to the console, not to the program, so
; everything that is started there later would get it too.
define internal void @apx.os.utf8() {
  %old = call i32 @GetConsoleOutputCP()
  store i32 %old, ptr @apx.os.code_page
  %set = call i32 @SetConsoleOutputCP(i32 65001)
  %later = call i32 @atexit(ptr @apx.os.old_code_page)
  ret void
}

define internal void @apx.os.old_code_page() {
  %old = load i32, ptr @apx.os.code_page
  %set = call i32 @SetConsoleOutputCP(i32 %old)
  ret void
}

define internal void @apx.os.rest() {
  call void @Sleep(i32 -1)
  ret void
}

; Sleeps until woken, unless the value at `%address` is no longer `%old`. May also return for no reason.
define internal void @apx.os.sleep(ptr %address, i64 %old) {
  %copy = alloca i64, align 8
  store i64 %old, ptr %copy, align 8
  %slept = call i32 @WaitOnAddress(ptr %address, ptr %copy, i64 8, i32 -1)
  ret void
}

define internal void @apx.os.wake_all(ptr %address) {
  call void @WakeByAddressAll(ptr %address)
  ret void
}

define internal void @apx.os.wake_one(ptr %address) {
  call void @WakeByAddressSingle(ptr %address)
  ret void
}

; Starts a thread on the processors in `%mask`. If the system refuses, the other threads do the work.
define internal void @apx.os.thread(ptr %code, ptr %argument, i64 %mask) {
  %handle = call ptr @CreateThread(ptr null, i64 0, ptr %code, ptr %argument, i32 0, ptr null)
  %moved = call i64 @SetThreadAffinityMask(ptr %handle, i64 %mask)
  ret void
}

; Keeps the current thread on the processors in `%mask`.
define internal void @apx.os.stay(i64 %mask) {
  %thread = call ptr @GetCurrentThread()
  %moved = call i64 @SetThreadAffinityMask(ptr %thread, i64 %mask)
  ret void
}

; Bit mask of the processors this program may use.
define internal i64 @apx.os.processors() {
  %mask = alloca i64, align 8
  %system = alloca i64, align 8
  store i64 0, ptr %mask, align 8
  %process = call ptr @GetCurrentProcess()
  %known = call i32 @GetProcessAffinityMask(ptr %process, ptr %mask, ptr %system)
  %allowed = load i64, ptr %mask, align 8
  ret i64 %allowed
}

; Bit mask of the processors in the highest efficiency class, or 0 if Windows does not say.
define internal i64 @apx.os.fast_processors() {
entry:
  %buffer = alloca [16384 x i8], align 8
  %size = alloca i32, align 4
  store i32 16384, ptr %size, align 4
  %ok = call i32 @GetLogicalProcessorInformationEx(i32 0, ptr %buffer, ptr %size)
  %failed = icmp eq i32 %ok, 0
  %written = load i32, ptr %size, align 4
  %end = select i1 %failed, i32 0, i32 %written
  br label %next
next:
  %at = phi i32 [ 0, %entry ], [ %at.next, %core ]
  %best = phi i8 [ 0, %entry ], [ %best.next, %core ]
  %mask = phi i64 [ 0, %entry ], [ %mask.next, %core ]
  %more = icmp ult i32 %at, %end
  br i1 %more, label %core, label %done
core:
  ; One SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX for each core: size at 4, efficiency class at 9, processors at 32.
  %info = getelementptr inbounds i8, ptr %buffer, i32 %at
  %info.size = getelementptr inbounds i8, ptr %info, i32 4
  %info.class = getelementptr inbounds i8, ptr %info, i32 9
  %info.mask = getelementptr inbounds i8, ptr %info, i32 32
  %bytes = load i32, ptr %info.size, align 4
  %class = load i8, ptr %info.class, align 1
  %processors = load i64, ptr %info.mask, align 8
  %better = icmp ugt i8 %class, %best
  %same = icmp eq i8 %class, %best
  %joined = or i64 %mask, %processors
  %kept = select i1 %same, i64 %joined, i64 %mask
  %mask.next = select i1 %better, i64 %processors, i64 %kept
  %best.next = select i1 %better, i8 %class, i8 %best
  %at.next = add i32 %at, %bytes
  br label %next
done:
  ret i64 %mask
}

@apx.os.cuda.name = private constant [11 x i8] c"nvcuda.dll\00"

; The library of the NVIDIA driver, or null. 2048 only looks in the system folder, where the driver puts it.
define internal ptr @apx.os.cuda() {
  %library = call ptr @LoadLibraryExA(ptr @apx.os.cuda.name, ptr null, i32 2048)
  ret ptr %library
}

define internal ptr @apx.os.symbol(ptr %library, ptr %name) {
  %symbol = call ptr @GetProcAddress(ptr %library, ptr %name)
  ret ptr %symbol
}

!llvm.linker.options = !{!0}
!0 = !{!"/DEFAULTLIB:legacy_stdio_definitions.lib", !"/DEFAULTLIB:synchronization.lib"}
