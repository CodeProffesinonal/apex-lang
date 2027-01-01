
; ---- Text in a `soa[u8; ..]`, files and lines from stdin. ----
;
; `%list` is the header of such a `soa`: its length, the length it has room for, and the address of its bytes.

define internal void @apx.bytes.add(ptr %list, ptr %text, i64 %bytes) {
  %len = load i64, ptr %list
  %room.at = getelementptr inbounds i8, ptr %list, i64 8
  %room = load i64, ptr %room.at
  %sum = add i64 %len, %bytes
  %fits = icmp ule i64 %sum, %room
  br i1 %fits, label %ready, label %grow
grow:
  call void @apx.rt.grow.u8(ptr %list, i64 %sum)
  br label %ready
ready:
  %column.at = getelementptr inbounds i8, ptr %list, i64 16
  %column = load ptr, ptr %column.at
  %to = getelementptr inbounds i8, ptr %column, i64 %len
  call void @llvm.memcpy.p0.p0.i64(ptr %to, ptr %text, i64 %bytes, i1 false)
  store i64 %sum, ptr %list
  ret void
}

; Like `apx.print.move`, for the number behind `%mark` in the buffer of `print`.
define internal void @apx.bytes.move(ptr %list, i64 %mark) {
  %end = load i64, ptr @apx.print.used
  store i64 %mark, ptr @apx.print.used
  %text = getelementptr inbounds i8, ptr @apx.print.buffer, i64 %mark
  %all = sub i64 %end, %mark
  %bytes = add i64 %all, -1
  call void @apx.bytes.add(ptr %list, ptr %text, i64 %bytes)
  ret void
}

; Null if that fails. The system needs a zero byte after the name, and none inside.
define internal ptr @apx.file.open(ptr %path, i64 %bytes, i1 %write) noinline {
entry:
  %size = add i64 %bytes, 1
  %copy = call ptr @apx.rt.alloc(i64 %size, i64 0)
  call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %path, i64 %bytes, i1 false)
  %seen = call i64 @strlen(ptr %copy)
  %whole = icmp eq i64 %seen, %bytes
  br i1 %whole, label %open, label %end
open:
  %opened = call ptr @apx.os.open(ptr %copy, i1 %write)
  br label %end
end:
  %file = phi ptr [ null, %entry ], [ %opened, %open ]
  call void @apx.rt.free(ptr %copy)
  ret ptr %file
}

; Whether the whole file is in `%list` now.
define internal i1 @apx.file.read(ptr %path, i64 %bytes, ptr %list) noinline {
entry:
  %file = call ptr @apx.file.open(ptr %path, i64 %bytes, i1 false)
  %missing = icmp eq ptr %file, null
  br i1 %missing, label %no, label %opened
opened:
  ; Pipes have no size. One more byte than needed, to see the end of the file without growing.
  %size = call i64 @apx.os.size(ptr %file)
  %known = call i64 @llvm.smax.i64(i64 %size, i64 0)
  %least = add i64 %known, 1
  call void @apx.rt.grow.u8(ptr %list, i64 %least)
  %room.at = getelementptr inbounds i8, ptr %list, i64 8
  %column.at = getelementptr inbounds i8, ptr %list, i64 16
  br label %next
next:
  %len = phi i64 [ 0, %opened ], [ %sum, %read ]
  %room = load i64, ptr %room.at
  %full = icmp eq i64 %len, %room
  br i1 %full, label %grow, label %read
grow:
  %more = add i64 %len, 1
  call void @apx.rt.grow.u8(ptr %list, i64 %more)
  br label %read
read:
  %room.now = load i64, ptr %room.at
  %column = load ptr, ptr %column.at
  %to = getelementptr inbounds i8, ptr %column, i64 %len
  %left = sub i64 %room.now, %len
  %got = call i64 @fread(ptr %to, i64 1, i64 %left, ptr %file)
  %sum = add i64 %len, %got
  store i64 %sum, ptr %list
  %end = icmp eq i64 %got, 0
  br i1 %end, label %close, label %next
close:
  ; Linux can open a folder, but not read it.
  %error = call i32 @ferror(ptr %file)
  %closed = call i32 @fclose(ptr %file)
  %ok = icmp eq i32 %error, 0
  ret i1 %ok
no:
  ret i1 false
}

; Whether the file holds exactly this now.
define internal i1 @apx.file.write(ptr %path, i64 %bytes, ptr %text, i64 %count) noinline {
entry:
  %file = call ptr @apx.file.open(ptr %path, i64 %bytes, i1 true)
  %missing = icmp eq ptr %file, null
  br i1 %missing, label %no, label %write
write:
  %written = call i64 @fwrite(ptr %text, i64 1, i64 %count, ptr %file)
  %all = icmp eq i64 %written, %count
  ; The last part is only written here.
  %error = call i32 @fclose(ptr %file)
  %closed = icmp eq i32 %error, 0
  %ok = and i1 %all, %closed
  ret i1 %ok
no:
  ret i1 false
}

; Whether there is a file that can be read.
define internal i1 @apx.file.exists(ptr %path, i64 %bytes) noinline {
entry:
  %file = call ptr @apx.file.open(ptr %path, i64 %bytes, i1 false)
  %missing = icmp eq ptr %file, null
  br i1 %missing, label %no, label %look
look:
  %first = call i32 @fgetc(ptr %file)
  %error = call i32 @ferror(ptr %file)
  %closed = call i32 @fclose(ptr %file)
  %ok = icmp eq i32 %error, 0
  ret i1 %ok
no:
  ret i1 false
}

; Replaces what is in `%list` by the next line of stdin, without its end. False if there is none left.
; shortcut: what is typed in a Windows console keeps the encoding of the console, use `ReadConsoleW` when letters other
; than ASCII matter there.
define internal i1 @apx.file.line(ptr %list) noinline {
entry:
  %byte.at = alloca i8, align 1
  store i64 0, ptr %list
  %stdin = call ptr @apx.os.stdin()
  call void @apx.os.hold(ptr %stdin)
  br label %next
next:
  %c = call i32 @apx.os.next_byte(ptr %stdin)
  switch i32 %c, label %add [
    i32 -1, label %over
    i32 10, label %line
  ]
add:
  %byte = trunc i32 %c to i8
  store i8 %byte, ptr %byte.at
  call void @apx.bytes.add(ptr %list, ptr %byte.at, i64 1)
  br label %next
over:
  ; The last line may have no end.
  %rest = load i64, ptr %list
  %some = icmp ne i64 %rest, 0
  br label %end
line:
  %len = load i64, ptr %list
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %end, label %look
look:
  ; Files from Windows have a `\r` there.
  %column.at = getelementptr inbounds i8, ptr %list, i64 16
  %column = load ptr, ptr %column.at
  %before = add i64 %len, -1
  %last.at = getelementptr inbounds i8, ptr %column, i64 %before
  %last = load i8, ptr %last.at
  %return = icmp eq i8 %last, 13
  br i1 %return, label %cut, label %end
cut:
  store i64 %before, ptr %list
  br label %end
end:
  %found = phi i1 [ %some, %over ], [ true, %line ], [ true, %look ], [ true, %cut ]
  call void @apx.os.release(ptr %stdin)
  ret i1 %found
}
