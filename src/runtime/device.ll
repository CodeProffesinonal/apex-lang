
; ---- The part of the runtime that runs on the GPU. `gpu.ll` is the other side of it. ----

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare void @llvm.nvvm.exit() noreturn

@apx_report = addrspace(1) global [4 x i64] zeroinitializer, align 8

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

; Number of this thread among all of the loop.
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
