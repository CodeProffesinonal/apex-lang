
; ---- What the runtime needs from Windows. `linux.ll` defines the same functions. ----

declare ptr @__acrt_iob_func(i32)
declare i32 @fprintf(ptr, ptr, ...)
declare ptr @GetStdHandle(i32)
declare i32 @WriteFile(ptr, ptr, i32, ptr, ptr)
declare i32 @_isatty(i32)
declare i32 @GetConsoleOutputCP()
declare i32 @SetConsoleOutputCP(i32)
declare i32 @atexit(ptr)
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
