
; ---- Runs `gpu for` loops through the NVIDIA driver, which needs no CUDA installation. ----
;
; `@apx.gpu.code` holds the loops as PTX, which the driver compiles for the card at hand and remembers for next time.
; Everything a loop uses is copied to the card, and what it wrote is copied back once all of it has worked. So whenever
; something fails before that, the loop can still run on the CPU as if nothing had happened.
; shortcut: copies the data for every loop, keep it on the card between loops when many short ones follow each other.
; shortcut: only the first card, spread loops over all of them when someone has several.

; 0: not tried yet, 1: ready, 2: there is none, or it failed
@apx.gpu.state = internal global i8 0
@apx.gpu.module = internal global ptr null
; Address on the card of what `apx.rt.fail` leaves there: 1 + the number of the message, and its two numbers.
@apx.gpu.report = internal global i64 0
; One block of memory on the card, for everything a loop uses.
@apx.gpu.memory = internal global i64 0
@apx.gpu.memory.size = internal global i64 0
@apx.gpu.lost = private constant [63 x i8] c"error: the GPU failed while results were being copied from it\0A\00"

; Something to copy: where it is, its size in bytes, 1 to copy it in + 2 to copy it out, and its address on the card.
%apx.gpu.Item = type { ptr, i64, i64, i64 }

define internal i1 @apx.gpu.start() noinline {
entry:
  %device.at = alloca i32, align 4
  %context.at = alloca ptr, align 8
  %module.at = alloca ptr, align 8
  %report.at = alloca i64, align 8
  %report.size = alloca i64, align 8
  store i8 2, ptr @apx.gpu.state
  %library = call ptr @apx.os.cuda()
  %missing = icmp eq ptr %library, null
  br i1 %missing, label %no, label %next
next:
  %i = phi i64 [ 0, %entry ], [ %i.next, %found ]
  %more = icmp ult i64 %i, 13
  br i1 %more, label %find, label %init
find:
  %name.at = getelementptr inbounds ptr, ptr @apx.cuda.names, i64 %i
  %name = load ptr, ptr %name.at
  %function = call ptr @apx.os.symbol(ptr %library, ptr %name)
  %absent = icmp eq ptr %function, null
  br i1 %absent, label %no, label %found
found:
  %slot.at = getelementptr inbounds ptr, ptr @apx.cuda.slots, i64 %i
  %slot = load ptr, ptr %slot.at
  store ptr %function, ptr %slot
  %i.next = add i64 %i, 1
  br label %next
init:
  %cuInit = load ptr, ptr @apx.cuda.cuInit
  %e0 = call i32 %cuInit(i32 0)
  %ok0 = icmp eq i32 %e0, 0
  br i1 %ok0, label %device, label %no
device:
  %cuDeviceGet = load ptr, ptr @apx.cuda.cuDeviceGet
  %e1 = call i32 %cuDeviceGet(ptr %device.at, i32 0)
  %ok1 = icmp eq i32 %e1, 0
  br i1 %ok1, label %retain, label %no
retain:
  %device.id = load i32, ptr %device.at
  %cuDevicePrimaryCtxRetain = load ptr, ptr @apx.cuda.cuDevicePrimaryCtxRetain
  %e2 = call i32 %cuDevicePrimaryCtxRetain(ptr %context.at, i32 %device.id)
  %ok2 = icmp eq i32 %e2, 0
  br i1 %ok2, label %set, label %no
set:
  %context = load ptr, ptr %context.at
  %cuCtxSetCurrent = load ptr, ptr @apx.cuda.cuCtxSetCurrent
  %e3 = call i32 %cuCtxSetCurrent(ptr %context)
  %ok3 = icmp eq i32 %e3, 0
  br i1 %ok3, label %compile, label %no
compile:
  %cuModuleLoadData = load ptr, ptr @apx.cuda.cuModuleLoadData
  %e4 = call i32 %cuModuleLoadData(ptr %module.at, ptr @apx.gpu.code)
  %ok4 = icmp eq i32 %e4, 0
  br i1 %ok4, label %global, label %no
global:
  %module = load ptr, ptr %module.at
  store ptr %module, ptr @apx.gpu.module
  %cuModuleGetGlobal = load ptr, ptr @apx.cuda.cuModuleGetGlobal_v2
  %e5 = call i32 %cuModuleGetGlobal(ptr %report.at, ptr %report.size, ptr %module, ptr @apx.gpu.report.name)
  %ok5 = icmp eq i32 %e5, 0
  br i1 %ok5, label %yes, label %no
yes:
  %report = load i64, ptr %report.at
  store i64 %report, ptr @apx.gpu.report
  store i8 1, ptr @apx.gpu.state
  ret i1 true
no:
  ret i1 false
}

; Makes sure there is a block of at least `%size` bytes on the card.
define internal i1 @apx.gpu.reserve(i64 %size) {
entry:
  %new.at = alloca i64, align 8
  %have = load i64, ptr @apx.gpu.memory.size
  %enough = icmp ule i64 %size, %have
  br i1 %enough, label %yes, label %grow
grow:
  %none = icmp eq i64 %have, 0
  br i1 %none, label %take, label %drop
drop:
  %old = load i64, ptr @apx.gpu.memory
  %cuMemFree = load ptr, ptr @apx.cuda.cuMemFree_v2
  %freed = call i32 %cuMemFree(i64 %old)
  store i64 0, ptr @apx.gpu.memory.size
  br label %take
take:
  %cuMemAlloc = load ptr, ptr @apx.cuda.cuMemAlloc_v2
  %error = call i32 %cuMemAlloc(ptr %new.at, i64 %size)
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %keep, label %no
keep:
  %new = load i64, ptr %new.at
  store i64 %new, ptr @apx.gpu.memory
  store i64 %size, ptr @apx.gpu.memory.size
  br label %yes
yes:
  ret i1 true
no:
  ret i1 false
}

; Runs the loop `%name` with `%threads` threads on the card, at most 2^20. `%args` points to its arguments, some of which
; are the addresses in `%items`. False if the loop did not run and has to run on the CPU.
define internal i1 @apx.gpu.run(ptr %name, ptr %items, i64 %count, ptr %args, i64 %threads) noinline {
entry:
  %function.at = alloca ptr, align 8
  %report = alloca [4 x i64], align 8
  ; Called from a `parallel for`: the card is not shared between threads.
  %busy = load i8, ptr @apx.rt.busy
  %nested = icmp ne i8 %busy, 0
  br i1 %nested, label %no, label %look
look:
  %state = load i8, ptr @apx.gpu.state
  switch i8 %state, label %no [
    i8 0, label %start
    i8 1, label %ready
  ]
start:
  %started = call i1 @apx.gpu.start()
  br i1 %started, label %ready, label %no
ready:
  %nothing = icmp eq i64 %threads, 0
  br i1 %nothing, label %yes, label %measure

measure:
  %m = phi i64 [ 0, %ready ], [ %m.next, %measure.item ]
  %total = phi i64 [ 0, %ready ], [ %total.next, %measure.item ]
  %m.more = icmp ult i64 %m, %count
  br i1 %m.more, label %measure.item, label %reserve
measure.item:
  %m.size.at = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %m, i32 1
  %m.size = load i64, ptr %m.size.at
  %m.up = add i64 %m.size, 255
  %m.rounded = and i64 %m.up, -256
  %total.next = add i64 %total, %m.rounded
  %m.next = add i64 %m, 1
  br label %measure
reserve:
  %reserved = call i1 @apx.gpu.reserve(i64 %total)
  br i1 %reserved, label %place, label %no
place:
  %memory = load i64, ptr @apx.gpu.memory
  br label %in

in:
  %i = phi i64 [ 0, %place ], [ %i.next, %in.done ]
  %address = phi i64 [ %memory, %place ], [ %address.next, %in.done ]
  %i.more = icmp ult i64 %i, %count
  br i1 %i.more, label %in.item, label %launch
in.item:
  %i.item = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %i
  %i.size.at = getelementptr inbounds %apx.gpu.Item, ptr %i.item, i32 0, i32 1
  %i.kind.at = getelementptr inbounds %apx.gpu.Item, ptr %i.item, i32 0, i32 2
  %i.address.at = getelementptr inbounds %apx.gpu.Item, ptr %i.item, i32 0, i32 3
  store i64 %address, ptr %i.address.at
  %i.host = load ptr, ptr %i.item
  %i.size = load i64, ptr %i.size.at
  %i.kind = load i64, ptr %i.kind.at
  %i.up = add i64 %i.size, 255
  %i.rounded = and i64 %i.up, -256
  %address.next = add i64 %address, %i.rounded
  %i.next = add i64 %i, 1
  %i.bit = and i64 %i.kind, 1
  %i.wanted = icmp ne i64 %i.bit, 0
  %i.any = icmp ne i64 %i.size, 0
  %i.copy = and i1 %i.wanted, %i.any
  br i1 %i.copy, label %in.copy, label %in.done
in.copy:
  %cuMemcpyHtoD = load ptr, ptr @apx.cuda.cuMemcpyHtoD_v2
  %i.error = call i32 %cuMemcpyHtoD(i64 %address, ptr %i.host, i64 %i.size)
  %i.ok = icmp eq i32 %i.error, 0
  br i1 %i.ok, label %in.done, label %broken
in.done:
  br label %in

launch:
  %module = load ptr, ptr @apx.gpu.module
  %cuModuleGetFunction = load ptr, ptr @apx.cuda.cuModuleGetFunction
  %f.error = call i32 %cuModuleGetFunction(ptr %function.at, ptr %module, ptr %name)
  %f.ok = icmp eq i32 %f.error, 0
  br i1 %f.ok, label %go, label %broken
go:
  %function = load ptr, ptr %function.at
  ; Threads run in blocks of 256.
  %up = add i64 %threads, 255
  %blocks = lshr i64 %up, 8
  %width = trunc i64 %blocks to i32
  %cuLaunchKernel = load ptr, ptr @apx.cuda.cuLaunchKernel
  %l.error = call i32 %cuLaunchKernel(ptr %function, i32 %width, i32 1, i32 1, i32 256, i32 1, i32 1, i32 0, ptr null, ptr %args, ptr null)
  %l.ok = icmp eq i32 %l.error, 0
  br i1 %l.ok, label %finish, label %broken
finish:
  ; Windows can stop a loop that keeps the card busy for seconds. That also ends up here, as an error.
  %cuCtxSynchronize = load ptr, ptr @apx.cuda.cuCtxSynchronize
  %s.error = call i32 %cuCtxSynchronize()
  %s.ok = icmp eq i32 %s.error, 0
  br i1 %s.ok, label %check, label %broken
check:
  %report.from = load i64, ptr @apx.gpu.report
  %cuMemcpyDtoH = load ptr, ptr @apx.cuda.cuMemcpyDtoH_v2
  %r.error = call i32 %cuMemcpyDtoH(ptr %report, i64 %report.from, i64 32)
  %r.ok = icmp eq i32 %r.error, 0
  br i1 %r.ok, label %judge, label %broken
judge:
  %code = load i64, ptr %report
  %clean = icmp eq i64 %code, 0
  br i1 %clean, label %out, label %failed
failed:
  %number = add i64 %code, -1
  %message.at = getelementptr inbounds ptr, ptr @apx.gpu.messages, i64 %number
  %message = load ptr, ptr %message.at
  %a.at = getelementptr inbounds i64, ptr %report, i64 1
  %b.at = getelementptr inbounds i64, ptr %report, i64 2
  %a = load i64, ptr %a.at
  %b = load i64, ptr %b.at
  call void @apx.rt.fail(ptr %message, i64 %a, i64 %b)
  unreachable

out:
  %o = phi i64 [ 0, %judge ], [ %o.next, %out.done ]
  %o.more = icmp ult i64 %o, %count
  br i1 %o.more, label %out.item, label %yes
out.item:
  %o.item = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %o
  %o.size.at = getelementptr inbounds %apx.gpu.Item, ptr %o.item, i32 0, i32 1
  %o.kind.at = getelementptr inbounds %apx.gpu.Item, ptr %o.item, i32 0, i32 2
  %o.address.at = getelementptr inbounds %apx.gpu.Item, ptr %o.item, i32 0, i32 3
  %o.host = load ptr, ptr %o.item
  %o.size = load i64, ptr %o.size.at
  %o.kind = load i64, ptr %o.kind.at
  %o.address = load i64, ptr %o.address.at
  %o.next = add i64 %o, 1
  %o.bit = and i64 %o.kind, 2
  %o.wanted = icmp ne i64 %o.bit, 0
  %o.any = icmp ne i64 %o.size, 0
  %o.copy = and i1 %o.wanted, %o.any
  br i1 %o.copy, label %out.copy, label %out.done
out.copy:
  %o.error = call i32 %cuMemcpyDtoH(ptr %o.host, i64 %o.address, i64 %o.size)
  %o.ok = icmp eq i32 %o.error, 0
  br i1 %o.ok, label %out.done, label %lost
out.done:
  br label %out

lost:
  ; Some of the results may already have replaced the old values, so there is no way back.
  call void @apx.rt.fail(ptr @apx.gpu.lost, i64 0, i64 0)
  unreachable
broken:
  store i8 2, ptr @apx.gpu.state
  br label %no
yes:
  ret i1 true
no:
  ret i1 false
}
