
; ---- The part of the runtime that runs on the GPU. `gpu.ll` is the other side of it. ----

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare void @llvm.nvvm.exit() noreturn
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; 0 to 2: the first error, as 1 + the number of its message and two numbers, or -1 in the first place from
; `apx.rt.give_up`. 3 to 5: where printed lines go, how many bytes fit there, and how many there are.
@apx_report = addrspace(1) global [6 x i64] zeroinitializer, align 8

; Notes the first error and ends this thread. The program prints it and stops once the others are done.
define internal void @apx.rt.fail(i64 %message, i64 %a, i64 %b) noinline noreturn {
  %code = add i64 %message, 1
  %swap = cmpxchg ptr addrspace(1) @apx_report, i64 0, i64 %code monotonic monotonic, align 8
  %first = extractvalue { i64, i1 } %swap, 1
  br i1 %first, label %write, label %end
write:
  %a.at = getelementptr inbounds i64, ptr addrspace(1) @apx_report, i64 1
  %b.at = getelementptr inbounds i64, ptr addrspace(1) @apx_report, i64 2
  store i64 %a, ptr addrspace(1) %a.at, align 8
  store i64 %b, ptr addrspace(1) %b.at, align 8
  br label %end
end:
  call void @llvm.nvvm.exit()
  unreachable
}

; For what does not fit on a GPU: the whole loop runs on the CPU instead.
define internal void @apx.rt.give_up() noinline noreturn {
  store i64 -1, ptr addrspace(1) @apx_report, align 8
  call void @llvm.nvvm.exit()
  unreachable
}

; Room for a printed line, or null if there is none left. The loop then runs again with more.
define internal ptr @apx.rt.record(i64 %bytes) noinline {
  %buffer.at = getelementptr inbounds i64, ptr addrspace(1) @apx_report, i64 3
  %room.at = getelementptr inbounds i64, ptr addrspace(1) @apx_report, i64 4
  %used.at = getelementptr inbounds i64, ptr addrspace(1) @apx_report, i64 5
  %used = atomicrmw add ptr addrspace(1) %used.at, i64 %bytes monotonic, align 8
  %end = add i64 %used, %bytes
  %room = load i64, ptr addrspace(1) %room.at, align 8
  %fits = icmp ule i64 %end, %room
  %buffer = load i64, ptr addrspace(1) %buffer.at, align 8
  %address = add i64 %buffer, %used
  %result = select i1 %fits, i64 %address, i64 0
  %pointer = inttoptr i64 %result to ptr
  ret ptr %pointer
}

; Number of this thread among all of the current launch.
define internal i64 @apx.rt.thread() alwaysinline {
  %in.block = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %threads = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %block = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %in.block.wide = zext i32 %in.block to i64
  %threads.wide = zext i32 %threads to i64
  %block.wide = zext i32 %block to i64
  %before = mul i64 %block.wide, %threads.wide
  %thread = add i64 %before, %in.block.wide
  ret i64 %thread
}
