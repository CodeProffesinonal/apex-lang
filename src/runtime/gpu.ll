
; ---- Runs `gpu for` loops through the NVIDIA driver, which needs no CUDA installation. ----
;
; `@apx.gpu.code` holds the loops as PTX, which the driver compiles for the card at hand and remembers for next time.
;
; Columns of a `soa` stay on the card, listed in `@apx.gpu.columns`. After a loop, the card has the only up-to-date copy
; of what it wrote. Generated code calls `apx.gpu.host` before the CPU uses a column, which copies it back if necessary.
; Everything else a loop uses is small, and copied for each loop.
;
; When a loop does not work on the card, it runs on the CPU as if nothing had happened. That is not possible any more
; when the card itself fails while it has the only copy of something, and only then the program stops.
; shortcut: only the first card, spread loops over all of them when someone has several.

; 0: not tried yet, 1: ready, 2: there is none, or it failed
@apx.gpu.state = internal global i8 0
@apx.gpu.module = internal global ptr null
; Address on the card of `apx_report`, see `device.ll`.
@apx.gpu.report = internal global i64 0
; Blocks of memory on the card for printed lines, and for everything but columns.
@apx.gpu.lines = internal global i64 0
@apx.gpu.lines.size = internal global i64 0
@apx.gpu.memory = internal global i64 0
@apx.gpu.memory.size = internal global i64 0
@apx.gpu.lost = private constant [70 x i8] c"error: the GPU failed while it had the only copy of some of the data\0A\00"

; Something to copy: where it is, its size in bytes, 1 to copy it in + 2 to copy it out + 4 for a column, and its address
; on the card.
%apx.gpu.Item = type { ptr, i64, i64, i64 }

; The next one, where it is on the CPU, its size in bytes, its address on the card, and whether the copies on the card and
; on the CPU are up to date. One of the two always is.
; shortcut: a list that is searched from the start, use a hash table when programs have thousands of them on the card.
%apx.gpu.Column = type { ptr, ptr, i64, i64, i8, i8 }
@apx.gpu.columns = internal global ptr null

define internal i1 @apx.gpu.start() noinline {
entry:
  %device.at = alloca i32, align 4
  %context.at = alloca ptr, align 8
  %module.at = alloca ptr, align 8
  %report.at = alloca i64, align 8
  %report.size = alloca i64, align 8
  %lines.at = alloca i64, align 8
  store i8 2, ptr @apx.gpu.state
  %library = call ptr @apx.os.cuda()
  %missing = icmp eq ptr %library, null
  br i1 %missing, label %no, label %next
next:
  %i = phi i64 [ 0, %entry ], [ %i.next, %found ]
  %more = icmp ult i64 %i, 14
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
  br i1 %ok5, label %lines, label %no
lines:
  ; Room for the first printed lines. More follows when a loop needs it.
  %cuMemAlloc = load ptr, ptr @apx.cuda.cuMemAlloc_v2
  %e6 = call i32 %cuMemAlloc(ptr %lines.at, i64 1048576)
  %ok6 = icmp eq i32 %e6, 0
  br i1 %ok6, label %stack, label %no
stack:
  ; Only for functions that call themselves: the driver knows what all others need. 0 is `CU_LIMIT_STACK_SIZE`.
  %recursive = load i1, ptr @apx.gpu.recursive
  br i1 %recursive, label %limit, label %yes
limit:
  %cuCtxSetLimit = load ptr, ptr @apx.cuda.cuCtxSetLimit
  %e7 = call i32 %cuCtxSetLimit(i32 0, i64 16384)
  br label %yes
yes:
  %lines.first = load i64, ptr %lines.at
  store i64 %lines.first, ptr @apx.gpu.lines
  store i64 1048576, ptr @apx.gpu.lines.size
  %report = load i64, ptr %report.at
  store i64 %report, ptr @apx.gpu.report
  store i8 1, ptr @apx.gpu.state
  ret i1 true
no:
  ret i1 false
}

; The column's entry in the list, or null.
define internal ptr @apx.gpu.find(ptr %host) noinline {
entry:
  %first = load ptr, ptr @apx.gpu.columns
  br label %next
next:
  %column = phi ptr [ %first, %entry ], [ %after, %look ]
  %none = icmp eq ptr %column, null
  br i1 %none, label %end, label %look
look:
  %host.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 1
  %this = load ptr, ptr %host.at
  %after = load ptr, ptr %column
  %found = icmp eq ptr %this, %host
  br i1 %found, label %end, label %next
end:
  ret ptr %column
}

; Has to be called before the CPU uses a column that may be on the card. `%write`: it will also change the column.
define internal void @apx.gpu.host(ptr %host, i1 %write) noinline {
  ; In a `parallel for`, this happened before the loop, and there may be other threads.
  %busy = load i8, ptr @apx.rt.busy
  %nested = icmp ne i8 %busy, 0
  br i1 %nested, label %end, label %look
look:
  %column = call ptr @apx.gpu.find(ptr %host)
  %unknown = icmp eq ptr %column, null
  br i1 %unknown, label %end, label %check
check:
  %on.host.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 5
  %on.host = load i8, ptr %on.host.at
  %old = icmp eq i8 %on.host, 0
  br i1 %old, label %copy, label %ready
copy:
  %size.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 2
  %address.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 3
  %size = load i64, ptr %size.at
  %address = load i64, ptr %address.at
  %cuMemcpyDtoH = load ptr, ptr @apx.cuda.cuMemcpyDtoH_v2
  %error = call i32 %cuMemcpyDtoH(ptr %host, i64 %address, i64 %size)
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %copied, label %lost
lost:
  call void @apx.rt.fail(ptr @apx.gpu.lost, i64 0, i64 0)
  unreachable
copied:
  store i8 1, ptr %on.host.at
  br label %ready
ready:
  br i1 %write, label %change, label %end
change:
  %on.card.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 4
  store i8 0, ptr %on.card.at
  br label %end
end:
  ret void
}

; Has to be called before a column's memory is freed.
define internal void @apx.gpu.forget(ptr %host) noinline {
entry:
  %busy = load i8, ptr @apx.rt.busy
  %nested = icmp ne i8 %busy, 0
  br i1 %nested, label %end, label %next
next:
  ; `%link` points to the pointer that leads to `%column`.
  %link = phi ptr [ @apx.gpu.columns, %entry ], [ %column, %look ]
  %column = load ptr, ptr %link
  %none = icmp eq ptr %column, null
  br i1 %none, label %end, label %look
look:
  %host.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 1
  %this = load ptr, ptr %host.at
  %found = icmp eq ptr %this, %host
  br i1 %found, label %remove, label %next
remove:
  %after = load ptr, ptr %column
  store ptr %after, ptr %link
  %address.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 3
  %address = load i64, ptr %address.at
  %cuMemFree = load ptr, ptr @apx.cuda.cuMemFree_v2
  %freed = call i32 %cuMemFree(i64 %address)
  call void @free(ptr %column)
  br label %end
end:
  ret void
}

; Copies everything back that only the card has. With `%forget`, also takes all columns off the card, to make room.
define internal void @apx.gpu.save(i1 %forget) noinline {
entry:
  %first = load ptr, ptr @apx.gpu.columns
  br label %next
next:
  %column = phi ptr [ %first, %entry ], [ %after, %done ]
  %none = icmp eq ptr %column, null
  br i1 %none, label %end, label %one
one:
  %after = load ptr, ptr %column
  %host.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 1
  %host = load ptr, ptr %host.at
  call void @apx.gpu.host(ptr %host, i1 false)
  br i1 %forget, label %remove, label %done
remove:
  call void @apx.gpu.forget(ptr %host)
  br label %done
done:
  br label %next
end:
  ret void
}

; Makes sure that the card has an up-to-date copy of a column. False if that is not possible.
define internal i1 @apx.gpu.place(ptr %item) noinline {
entry:
  %new.at = alloca i64, align 8
  %size.at = getelementptr inbounds %apx.gpu.Item, ptr %item, i64 0, i32 1
  %item.address.at = getelementptr inbounds %apx.gpu.Item, ptr %item, i64 0, i32 3
  %host = load ptr, ptr %item
  %size = load i64, ptr %size.at
  %empty = icmp eq i64 %size, 0
  br i1 %empty, label %yes, label %look
look:
  %known = call ptr @apx.gpu.find(ptr %host)
  %unknown = icmp eq ptr %known, null
  br i1 %unknown, label %take, label %have
take:
  %cuMemAlloc = load ptr, ptr @apx.cuda.cuMemAlloc_v2
  %full = call i32 %cuMemAlloc(ptr %new.at, i64 %size)
  %room = icmp eq i32 %full, 0
  br i1 %room, label %add, label %no
add:
  %new = call ptr @apx.gpu.column()
  %new.address = load i64, ptr %new.at
  %new.host.at = getelementptr inbounds %apx.gpu.Column, ptr %new, i64 0, i32 1
  %new.size.at = getelementptr inbounds %apx.gpu.Column, ptr %new, i64 0, i32 2
  %new.address.at = getelementptr inbounds %apx.gpu.Column, ptr %new, i64 0, i32 3
  %new.on.host.at = getelementptr inbounds %apx.gpu.Column, ptr %new, i64 0, i32 5
  store ptr %host, ptr %new.host.at
  store i64 %size, ptr %new.size.at
  store i64 %new.address, ptr %new.address.at
  store i8 1, ptr %new.on.host.at
  br label %have
have:
  %column = phi ptr [ %known, %look ], [ %new, %add ]
  %address.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 3
  %address = load i64, ptr %address.at
  store i64 %address, ptr %item.address.at
  %on.card.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 4
  %on.card = load i8, ptr %on.card.at
  %old = icmp eq i8 %on.card, 0
  br i1 %old, label %copy, label %yes
copy:
  %cuMemcpyHtoD = load ptr, ptr @apx.cuda.cuMemcpyHtoD_v2
  %error = call i32 %cuMemcpyHtoD(i64 %address, ptr %host, i64 %size)
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %copied, label %no
copied:
  store i8 1, ptr %on.card.at
  br label %yes
yes:
  ret i1 true
no:
  ret i1 false
}

; A new entry at the start of the list.
define internal ptr @apx.gpu.column() {
  %new = call ptr @calloc(i64 1, i64 40)
  %none = icmp eq ptr %new, null
  br i1 %none, label %fail, label %some
fail:
  call void @apx.rt.fail(ptr @apx.rt.no_memory, i64 0, i64 0)
  unreachable
some:
  %first = load ptr, ptr @apx.gpu.columns
  store ptr %first, ptr %new
  store ptr %new, ptr @apx.gpu.columns
  ret ptr %new
}

; Makes sure that a block on the card has at least `%size` bytes. What it held is gone if it had to grow.
define internal i1 @apx.gpu.reserve(ptr %block, ptr %block.size, i64 %size) noinline {
entry:
  %new.at = alloca i64, align 8
  %have = load i64, ptr %block.size
  %enough = icmp ule i64 %size, %have
  br i1 %enough, label %yes, label %grow
grow:
  %none = icmp eq i64 %have, 0
  br i1 %none, label %take, label %drop
drop:
  %old = load i64, ptr %block
  %cuMemFree = load ptr, ptr @apx.cuda.cuMemFree_v2
  %freed = call i32 %cuMemFree(i64 %old)
  store i64 0, ptr %block.size
  br label %take
take:
  %cuMemAlloc = load ptr, ptr @apx.cuda.cuMemAlloc_v2
  %error = call i32 %cuMemAlloc(ptr %new.at, i64 %size)
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %keep, label %no
keep:
  %new = load i64, ptr %new.at
  store i64 %new, ptr %block
  store i64 %size, ptr %block.size
  br label %yes
yes:
  ret i1 true
no:
  ret i1 false
}

; Puts everything a loop uses on the card and fills in the addresses. False if that is not possible.
define internal i1 @apx.gpu.prepare(ptr %items, i64 %count) noinline {
entry:
  br label %measure
measure:
  %m = phi i64 [ 0, %entry ], [ %m.next, %measure.item ]
  %total = phi i64 [ 0, %entry ], [ %total.next, %measure.item ]
  %m.more = icmp ult i64 %m, %count
  br i1 %m.more, label %measure.item, label %reserve
measure.item:
  %m.size.at = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %m, i32 1
  %m.kind.at = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %m, i32 2
  %m.size = load i64, ptr %m.size.at
  %m.kind = load i64, ptr %m.kind.at
  %m.up = add i64 %m.size, 255
  %m.rounded = and i64 %m.up, -256
  %m.column = icmp uge i64 %m.kind, 4
  %m.bytes = select i1 %m.column, i64 0, i64 %m.rounded
  %total.next = add i64 %total, %m.bytes
  %m.next = add i64 %m, 1
  br label %measure
reserve:
  %reserved = call i1 @apx.gpu.reserve(ptr @apx.gpu.memory, ptr @apx.gpu.memory.size, i64 %total)
  br i1 %reserved, label %place, label %no
place:
  %memory = load i64, ptr @apx.gpu.memory
  br label %next
next:
  %i = phi i64 [ 0, %place ], [ %i.next, %done ]
  %address = phi i64 [ %memory, %place ], [ %address.next, %done ]
  %more = icmp ult i64 %i, %count
  br i1 %more, label %one, label %yes
one:
  %item = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %i
  %size.at = getelementptr inbounds %apx.gpu.Item, ptr %item, i64 0, i32 1
  %kind.at = getelementptr inbounds %apx.gpu.Item, ptr %item, i64 0, i32 2
  %address.at = getelementptr inbounds %apx.gpu.Item, ptr %item, i64 0, i32 3
  %size = load i64, ptr %size.at
  %kind = load i64, ptr %kind.at
  %i.next = add i64 %i, 1
  %column = icmp uge i64 %kind, 4
  br i1 %column, label %keep, label %other
keep:
  %kept = call i1 @apx.gpu.place(ptr %item)
  br i1 %kept, label %done, label %no
other:
  store i64 %address, ptr %address.at
  %up = add i64 %size, 255
  %rounded = and i64 %up, -256
  %after = add i64 %address, %rounded
  %in.bit = and i64 %kind, 1
  %in = icmp ne i64 %in.bit, 0
  br i1 %in, label %copy, label %done
copy:
  %host = load ptr, ptr %item
  %cuMemcpyHtoD = load ptr, ptr @apx.cuda.cuMemcpyHtoD_v2
  %error = call i32 %cuMemcpyHtoD(i64 %address, ptr %host, i64 %size)
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %done, label %no
done:
  %address.next = phi i64 [ %address, %keep ], [ %after, %other ], [ %after, %copy ]
  br label %next
yes:
  ret i1 true
no:
  ret i1 false
}

; Goes through the columns that a loop writes. If it has worked, the copies on the card are the new ones. If not, they are
; useless.
define internal void @apx.gpu.mark(ptr %items, i64 %count, i1 %worked) noinline {
entry:
  br label %next
next:
  %i = phi i64 [ 0, %entry ], [ %i.next, %done ]
  %more = icmp ult i64 %i, %count
  br i1 %more, label %one, label %end
one:
  %item = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %i
  %kind.at = getelementptr inbounds %apx.gpu.Item, ptr %item, i64 0, i32 2
  %kind = load i64, ptr %kind.at
  %host = load ptr, ptr %item
  %i.next = add i64 %i, 1
  ; 1 to copy it in + 2 to copy it out + 4 for a column
  %written = icmp eq i64 %kind, 7
  br i1 %written, label %look, label %done
look:
  %column = call ptr @apx.gpu.find(ptr %host)
  %unknown = icmp eq ptr %column, null
  br i1 %unknown, label %done, label %choose
choose:
  %on.card.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 4
  %on.host.at = getelementptr inbounds %apx.gpu.Column, ptr %column, i64 0, i32 5
  br i1 %worked, label %new, label %useless
new:
  store i8 0, ptr %on.host.at
  br label %done
useless:
  store i8 0, ptr %on.card.at
  %on.host = load i8, ptr %on.host.at
  %gone = icmp eq i8 %on.host, 0
  br i1 %gone, label %lost, label %done
lost:
  call void @apx.rt.fail(ptr @apx.gpu.lost, i64 0, i64 0)
  unreachable
done:
  br label %next
end:
  ret void
}

; Prints the lines that a loop has left on the card.
define internal i1 @apx.gpu.print(i64 %used) noinline {
entry:
  %none = icmp eq i64 %used, 0
  br i1 %none, label %yes, label %fetch
fetch:
  %lines = call ptr @apx.rt.alloc(i64 %used, i64 0)
  %from = load i64, ptr @apx.gpu.lines
  %cuMemcpyDtoH = load ptr, ptr @apx.cuda.cuMemcpyDtoH_v2
  %error = call i32 %cuMemcpyDtoH(ptr %lines, i64 %from, i64 %used)
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %next, label %no
next:
  %at = phi i64 [ 0, %fetch ], [ %at.next, %next ]
  %line = getelementptr inbounds i8, ptr %lines, i64 %at
  %id = load i64, ptr %line
  %printer.at = getelementptr inbounds ptr, ptr @apx.gpu.printers, i64 %id
  %printer = load ptr, ptr %printer.at
  %size = call i64 %printer(ptr %line)
  %at.next = add i64 %at, %size
  %more = icmp ult i64 %at.next, %used
  br i1 %more, label %next, label %free
free:
  call void @apx.rt.free(ptr %lines)
  br label %yes
yes:
  ret i1 true
no:
  ret i1 false
}

; Runs the loop `%name` with `%threads` threads on the card, at most 2^20. `%args` points to its arguments. The first one
; is for this function, some others are the addresses in `%items`. `%careful`: the loop may have to run again, or give
; up. False if the loop did not run and has to run on the CPU.
define internal i1 @apx.gpu.run(ptr %name, ptr %items, i64 %count, ptr %args, i64 %threads, i1 %careful) noinline {
entry:
  %function.at = alloca ptr, align 8
  %first.at = alloca i64, align 8
  %report = alloca [6 x i64], align 8
  %report.lines.at = getelementptr inbounds i64, ptr %report, i64 3
  %report.size.at = getelementptr inbounds i64, ptr %report, i64 4
  %report.used.at = getelementptr inbounds i64, ptr %report, i64 5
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
  br i1 %nothing, label %yes, label %find
find:
  store ptr %first.at, ptr %args
  %module = load ptr, ptr @apx.gpu.module
  %cuModuleGetFunction = load ptr, ptr @apx.cuda.cuModuleGetFunction
  %f.error = call i32 %cuModuleGetFunction(ptr %function.at, ptr %module, ptr %name)
  %f.ok = icmp eq i32 %f.error, 0
  br i1 %f.ok, label %begin, label %no

begin:
  br i1 %careful, label %save, label %prepare
save:
  ; Functions that call themselves too often crash the card, and everything on it is gone.
  call void @apx.gpu.save(i1 false)
  br label %prepare
prepare:
  %prepared = call i1 @apx.gpu.prepare(ptr %items, i64 %count)
  br i1 %prepared, label %tell, label %full
full:
  ; Other columns may be in the way.
  call void @apx.gpu.save(i1 true)
  %prepared.now = call i1 @apx.gpu.prepare(ptr %items, i64 %count)
  br i1 %prepared.now, label %tell, label %no
tell:
  ; For every loop, because the last one may have left something there.
  %report.to = load i64, ptr @apx.gpu.report
  %lines = load i64, ptr @apx.gpu.lines
  %lines.size = load i64, ptr @apx.gpu.lines.size
  store [6 x i64] zeroinitializer, ptr %report
  store i64 %lines, ptr %report.lines.at
  store i64 %lines.size, ptr %report.size.at
  %cuMemcpyHtoD = load ptr, ptr @apx.cuda.cuMemcpyHtoD_v2
  %t.error = call i32 %cuMemcpyHtoD(i64 %report.to, ptr %report, i64 48)
  %t.ok = icmp eq i32 %t.error, 0
  br i1 %t.ok, label %launch.first, label %no

launch.first:
  %function = load ptr, ptr %function.at
  %cuLaunchKernel = load ptr, ptr @apx.cuda.cuLaunchKernel
  %cuCtxSynchronize = load ptr, ptr @apx.cuda.cuCtxSynchronize
  br label %launch
launch:
  ; Not all threads at once: Windows resets a card that works on one launch for more than about two seconds, and the screen
  ; cannot change in the meantime. 2^18 threads are about three times what a large card runs at the same time.
  %from = phi i64 [ 0, %launch.first ], [ %from.next, %launched ]
  %most = phi i64 [ 262144, %launch.first ], [ %most.next, %launched ]
  store i64 %from, ptr %first.at
  %left = sub i64 %threads, %from
  %few = icmp ult i64 %left, %most
  %part = select i1 %few, i64 %left, i64 %most
  ; Threads run in blocks of 256.
  %up = add i64 %part, 255
  %blocks = lshr i64 %up, 8
  %width = trunc i64 %blocks to i32
  %before = call i64 @llvm.readcyclecounter()
  %l.error = call i32 %cuLaunchKernel(ptr %function, i32 %width, i32 1, i32 1, i32 256, i32 1, i32 1, i32 0, ptr null, ptr %args, ptr null)
  %l.ok = icmp eq i32 %l.error, 0
  br i1 %l.ok, label %wait, label %refused
refused:
  ; The first launch was too much for this card. After others, some of the results are already there.
  %untouched = icmp eq i64 %from, 0
  br i1 %untouched, label %no, label %undo
wait:
  %s.error = call i32 %cuCtxSynchronize()
  %s.ok = icmp eq i32 %s.error, 0
  br i1 %s.ok, label %launched, label %broken
launched:
  %after = call i64 @llvm.readcyclecounter()
  %cycles = sub i64 %after, %before
  ; 2^28 cycles are about a tenth of a second.
  %quick = icmp ult i64 %cycles, 268435456
  %most.more = shl i64 %most, 2
  %most.next = select i1 %quick, i64 %most.more, i64 65536
  %from.next = add i64 %from, %part
  %more = icmp ult i64 %from.next, %threads
  br i1 %more, label %launch, label %check

check:
  %cuMemcpyDtoH = load ptr, ptr @apx.cuda.cuMemcpyDtoH_v2
  %r.error = call i32 %cuMemcpyDtoH(ptr %report, i64 %report.to, i64 48)
  %r.ok = icmp eq i32 %r.error, 0
  br i1 %r.ok, label %judge, label %broken
judge:
  %code = load i64, ptr %report
  %gave.up = icmp eq i64 %code, -1
  br i1 %gave.up, label %undo, label %count.lines
count.lines:
  %used = load i64, ptr %report.used.at
  %room = load i64, ptr @apx.gpu.lines.size
  %all = icmp ule i64 %used, %room
  br i1 %all, label %out, label %more.lines
more.lines:
  ; Runs again, with enough room for all lines.
  call void @apx.gpu.mark(ptr %items, i64 %count, i1 false)
  %longer = call i1 @apx.gpu.reserve(ptr @apx.gpu.lines, ptr @apx.gpu.lines.size, i64 %used)
  br i1 %longer, label %begin, label %no

out:
  %o = phi i64 [ 0, %count.lines ], [ %o.next, %out.done ]
  %o.more = icmp ult i64 %o, %count
  br i1 %o.more, label %out.item, label %print
out.item:
  %o.item = getelementptr inbounds %apx.gpu.Item, ptr %items, i64 %o
  %o.size.at = getelementptr inbounds %apx.gpu.Item, ptr %o.item, i64 0, i32 1
  %o.kind.at = getelementptr inbounds %apx.gpu.Item, ptr %o.item, i64 0, i32 2
  %o.address.at = getelementptr inbounds %apx.gpu.Item, ptr %o.item, i64 0, i32 3
  %o.host = load ptr, ptr %o.item
  %o.size = load i64, ptr %o.size.at
  %o.kind = load i64, ptr %o.kind.at
  %o.address = load i64, ptr %o.address.at
  %o.next = add i64 %o, 1
  %o.copy = icmp eq i64 %o.kind, 2
  br i1 %o.copy, label %out.copy, label %out.done
out.copy:
  %o.error = call i32 %cuMemcpyDtoH(ptr %o.host, i64 %o.address, i64 %o.size)
  %o.ok = icmp eq i32 %o.error, 0
  br i1 %o.ok, label %out.done, label %broken
out.done:
  br label %out
print:
  ; Last, because it cannot be undone.
  %printed = call i1 @apx.gpu.print(i64 %used)
  br i1 %printed, label %errors, label %broken
errors:
  %clean = icmp eq i64 %code, 0
  br i1 %clean, label %finish, label %failed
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
finish:
  call void @apx.gpu.mark(ptr %items, i64 %count, i1 true)
  br label %yes

broken:
  store i8 2, ptr @apx.gpu.state
  br label %undo
undo:
  call void @apx.gpu.mark(ptr %items, i64 %count, i1 false)
  br label %no
yes:
  ret i1 true
no:
  ret i1 false
}
