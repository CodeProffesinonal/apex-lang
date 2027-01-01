
; ---- `print` ----
;
; A line is put together in a buffer of our own, because C's `printf` takes 10 times as long for the same text. Between
; `begin` and `end` no other thread can print. Every value comes with the character that follows it.

declare i32 @snprintf(ptr, i64, ptr, ...)
declare i64 @strlen(ptr)
declare i32 @strcmp(ptr, ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i64 @llvm.cttz.i64(i64, i1)
declare i128 @llvm.ctlz.i128(i128, i1)

; Once `used` is past 65536, the buffer is written out. No number takes more than the 64 bytes behind that.
@apx.print.buffer = internal global [65600 x i8] zeroinitializer, align 64
@apx.print.used = internal global i64 0
; 0: free, 1: taken, 2: taken and others may be asleep until it is free.
@apx.print.lock = internal global i64 0
; The output is known not to be a terminal, so lines can wait in the buffer.
@apx.print.file = internal global i8 0
@apx.print.general = private constant [5 x i8] c"%.*g\00"

; 10^-16 to 10^36. Those from 1 to 10^22 are exact.
@apx.print.powers = private constant [53 x double] [
  double 1.0e-16, double 1.0e-15, double 1.0e-14, double 1.0e-13, double 1.0e-12, double 1.0e-11, double 1.0e-10,
  double 1.0e-9, double 1.0e-8, double 1.0e-7, double 1.0e-6, double 1.0e-5, double 1.0e-4, double 1.0e-3,
  double 1.0e-2, double 1.0e-1, double 1.0, double 1.0e1, double 1.0e2, double 1.0e3, double 1.0e4, double 1.0e5,
  double 1.0e6, double 1.0e7, double 1.0e8, double 1.0e9, double 1.0e10, double 1.0e11, double 1.0e12, double 1.0e13,
  double 1.0e14, double 1.0e15, double 1.0e16, double 1.0e17, double 1.0e18, double 1.0e19, double 1.0e20,
  double 1.0e21, double 1.0e22, double 1.0e23, double 1.0e24, double 1.0e25, double 1.0e26, double 1.0e27,
  double 1.0e28, double 1.0e29, double 1.0e30, double 1.0e31, double 1.0e32, double 1.0e33, double 1.0e34,
  double 1.0e35, double 1.0e36]

; Outside of parallel loops there is only one thread, and nothing to wait for.
define internal void @apx.print.begin() {
  %busy = load i8, ptr @apx.rt.busy
  %alone = icmp eq i8 %busy, 0
  br i1 %alone, label %end, label %try
try:
  %swap = cmpxchg ptr @apx.print.lock, i64 0, i64 1 acquire monotonic
  %free = extractvalue { i64, i1 } %swap, 1
  br i1 %free, label %end, label %wait
wait:
  %old = atomicrmw xchg ptr @apx.print.lock, i64 2 acquire
  %freed = icmp eq i64 %old, 0
  br i1 %freed, label %end, label %sleep
sleep:
  call void @apx.os.sleep(ptr @apx.print.lock, i64 2)
  br label %wait
end:
  ret void
}

define internal void @apx.print.end() {
  %file = load i8, ptr @apx.print.file
  %known = icmp ne i8 %file, 0
  br i1 %known, label %unlock, label %look
look:
  %terminal = call i1 @apx.os.terminal()
  br i1 %terminal, label %show, label %remember
show:
  call void @apx.print.write()
  br label %unlock
remember:
  store i8 1, ptr @apx.print.file
  br label %unlock
unlock:
  call void @apx.print.unlock()
  ret void
}

define internal void @apx.print.unlock() {
  %busy = load i8, ptr @apx.rt.busy
  %alone = icmp eq i8 %busy, 0
  br i1 %alone, label %end, label %free
free:
  %old = atomicrmw xchg ptr @apx.print.lock, i64 0 release
  %waiting = icmp eq i64 %old, 2
  br i1 %waiting, label %wake, label %end
wake:
  call void @apx.os.wake_one(ptr @apx.print.lock)
  br label %end
end:
  ret void
}

; ---- `print_to` ----
;
; Numbers are first written behind whatever waits in the buffer, between `begin` and `unlock`, and then moved.

@apx.print.space = private constant [1 x i8] c" "

; Copies a text to `%to`, where `%used` of `%size` bytes are taken, as far as it fits. Returns how many are taken then.
define internal i64 @apx.print.add(ptr %to, i64 %size, i64 %used, ptr %text, i64 %bytes) {
  %left = sub i64 %size, %used
  %copied = call i64 @llvm.umin.i64(i64 %bytes, i64 %left)
  %at = getelementptr inbounds i8, ptr %to, i64 %used
  call void @llvm.memcpy.p0.p0.i64(ptr %at, ptr %text, i64 %copied, i1 false)
  %sum = add i64 %used, %copied
  ret i64 %sum
}

; Where the next number starts, for `move`.
define internal i64 @apx.print.mark() {
  %at = call ptr @apx.print.room()
  %mark = load i64, ptr @apx.print.used
  ret i64 %mark
}

; Takes the number behind `%mark` out of the buffer, without the character that follows it, and adds it to `%to`.
define internal i64 @apx.print.move(ptr %to, i64 %size, i64 %used, i64 %mark) {
  %end = load i64, ptr @apx.print.used
  store i64 %mark, ptr @apx.print.used
  %text = getelementptr inbounds i8, ptr @apx.print.buffer, i64 %mark
  %all = sub i64 %end, %mark
  %bytes = add i64 %all, -1
  %sum = call i64 @apx.print.add(ptr %to, i64 %size, i64 %used, ptr %text, i64 %bytes)
  ret i64 %sum
}

; Empties the buffer before the program ends.
define internal void @apx.print.finish() {
  call void @apx.print.begin()
  call void @apx.print.write()
  call void @apx.print.end()
  ret void
}

define internal void @apx.print.write() noinline {
  %used = load i64, ptr @apx.print.used
  store i64 0, ptr @apx.print.used
  call void @apx.os.write(ptr @apx.print.buffer, i64 %used)
  ret void
}

; Where the next number goes.
define internal ptr @apx.print.room() {
  %used = load i64, ptr @apx.print.used
  %full = icmp ugt i64 %used, 65536
  br i1 %full, label %write, label %end
write:
  call void @apx.print.write()
  br label %end
end:
  %offset = phi i64 [ %used, %0 ], [ 0, %write ]
  %at = getelementptr inbounds i8, ptr @apx.print.buffer, i64 %offset
  ret ptr %at
}

; The value ends at `%end`. Windows ends lines with two characters, and `%after` holds both.
define internal void @apx.print.done(ptr %end, i16 %after) {
  store i16 %after, ptr %end, align 1
  %last = ptrtoint ptr %end to i64
  %distance = sub i64 %last, ptrtoint (ptr @apx.print.buffer to i64)
  %one = add i64 %distance, 1
  %two.characters = icmp ugt i16 %after, 255
  %second = zext i1 %two.characters to i64
  %used = add i64 %one, %second
  store i64 %used, ptr @apx.print.used
  ret void
}

; A `str`, whose lines end like those of the system.
define internal void @apx.print.text(ptr %text, i16 %after) {
entry:
  %bytes = call i64 @strlen(ptr %text)
  br label %next
next:
  %from = phi ptr [ %text, %entry ], [ %behind, %line ]
  %left = phi i64 [ %bytes, %entry ], [ %rest, %line ]
  %end.at = call ptr @apx.os.line_end(ptr %from, i64 %left)
  %none = icmp eq ptr %end.at, null
  br i1 %none, label %last, label %line
line:
  %start = ptrtoint ptr %from to i64
  %end = ptrtoint ptr %end.at to i64
  %size = sub i64 %end, %start
  ; The bytes 13 and 10.
  call void @apx.print.piece(ptr %from, i64 %size, i16 2573)
  %behind = getelementptr inbounds i8, ptr %end.at, i64 1
  %taken = add i64 %size, 1
  %rest = sub i64 %left, %taken
  br label %next
last:
  call void @apx.print.piece(ptr %from, i64 %left, i16 %after)
  ret void
}

define internal void @apx.print.piece(ptr %text, i64 %bytes, i16 %after) {
entry:
  %used = load i64, ptr @apx.print.used
  %sum = add i64 %used, %bytes
  %fits = icmp ule i64 %sum, 65536
  br i1 %fits, label %copy, label %full
full:
  call void @apx.print.write()
  %small = icmp ule i64 %bytes, 65536
  br i1 %small, label %copy, label %direct
direct:
  call void @apx.os.write(ptr %text, i64 %bytes)
  br label %end
copy:
  %offset = phi i64 [ %used, %entry ], [ 0, %full ]
  %at = getelementptr inbounds i8, ptr @apx.print.buffer, i64 %offset
  call void @llvm.memcpy.p0.p0.i64(ptr %at, ptr %text, i64 %bytes, i1 false)
  %behind = getelementptr inbounds i8, ptr %at, i64 %bytes
  br label %end
end:
  %last = phi ptr [ @apx.print.buffer, %direct ], [ %behind, %copy ]
  call void @apx.print.done(ptr %last, i16 %after)
  ret void
}

; The 8 digits of a number below 10^8, one in each byte and the first one in the lowest. Splits it into two halves, those
; into two pairs each, and the pairs into digits, all halves and all pairs at once.
define internal i64 @apx.print.digits(i64 %n) alwaysinline {
  %high = udiv i64 %n, 10000
  %high.all = mul i64 %high, 10000
  %low = sub i64 %n, %high.all
  %low.up = shl i64 %low, 32
  %halves = or i64 %high, %low.up
  ; 10486 / 2^20 is close enough to 1 / 100 for numbers below 10000, and 103 / 2^10 to 1 / 10 below 100.
  %hundreds.scaled = mul i64 %halves, 10486
  %hundreds.mixed = lshr i64 %hundreds.scaled, 20
  %hundreds = and i64 %hundreds.mixed, 545460846719
  %hundreds.all = mul i64 %hundreds, 100
  %rest = sub i64 %halves, %hundreds.all
  %rest.up = shl i64 %rest, 16
  %pairs = or i64 %hundreds, %rest.up
  %tens.scaled = mul i64 %pairs, 103
  %tens.mixed = lshr i64 %tens.scaled, 10
  %tens = and i64 %tens.mixed, 4222189076152335
  %tens.all = mul i64 %tens, 10
  %ones = sub i64 %pairs, %tens.all
  %ones.up = shl i64 %ones, 8
  %digits = or i64 %tens, %ones.up
  ret i64 %digits
}

; Writes a number without a sign to `%at` and returns where it ends. 3472328296227680304 is "00000000".
define internal ptr @apx.print.whole(ptr %at, i64 %n) {
  %small = icmp ult i64 %n, 100000000
  br i1 %small, label %first, label %split
first:
  %digits = call i64 @apx.print.digits(i64 %n)
  ; The mark is in the last digit, so that one always stays.
  %marked = or i64 %digits, 72057594037927936
  %zeros = call i64 @llvm.cttz.i64(i64 %marked, i1 true)
  %skip = and i64 %zeros, 56
  %text = or i64 %digits, 3472328296227680304
  %shown = lshr i64 %text, %skip
  store i64 %shown, ptr %at, align 1
  %skipped = lshr i64 %skip, 3
  %count = sub i64 8, %skipped
  %end = getelementptr inbounds i8, ptr %at, i64 %count
  ret ptr %end
split:
  %high = udiv i64 %n, 100000000
  %high.all = mul i64 %high, 100000000
  %low = sub i64 %n, %high.all
  %middle = call ptr @apx.print.whole(ptr %at, i64 %high)
  %low.digits = call i64 @apx.print.digits(i64 %low)
  %low.text = or i64 %low.digits, 3472328296227680304
  store i64 %low.text, ptr %middle, align 1
  %low.end = getelementptr inbounds i8, ptr %middle, i64 8
  ret ptr %low.end
}

define internal void @apx.print.usize(i64 %n, i16 %after) {
  %at = call ptr @apx.print.room()
  %end = call ptr @apx.print.whole(ptr %at, i64 %n)
  call void @apx.print.done(ptr %end, i16 %after)
  ret void
}

define internal void @apx.print.i64(i64 %n, i16 %after) {
  %at = call ptr @apx.print.room()
  store i8 45, ptr %at
  %sign = lshr i64 %n, 63
  %begin = getelementptr inbounds i8, ptr %at, i64 %sign
  %size = call i64 @llvm.abs.i64(i64 %n, i1 false)
  %end = call ptr @apx.print.whole(ptr %begin, i64 %size)
  call void @apx.print.done(ptr %end, i16 %after)
  ret void
}

; Writes exactly what `%.7g` or `%.15g` does in C, depending on `%precision`.
;
; Multiplied with or divided by a power of ten, the number has as many digits before the point as it may show. Up to 10^22
; those powers are exact, and `fma` gives the rounding error of the result, so it is always clear which way to round. What
; does not work like that is left to C.
define internal void @apx.print.float(double %x, i64 %precision, i16 %after) {
entry:
  %at = call ptr @apx.print.room()
  %bits = bitcast double %x to i64
  store i8 45, ptr %at
  %sign = lshr i64 %bits, 63
  %begin = getelementptr inbounds i8, ptr %at, i64 %sign
  %size = call double @llvm.fabs.f64(double %x)
  %is.zero = fcmp oeq double %size, 0.0
  br i1 %is.zero, label %zero, label %range
zero:
  store i8 48, ptr %begin
  %zero.end = getelementptr inbounds i8, ptr %begin, i64 1
  br label %end
range:
  ; Neither holds for a NaN.
  %above = fcmp oge double %size, 1.0e-16
  %below = fcmp olt double %size, 1.0e36
  %usual = and i1 %above, %below
  br i1 %usual, label %guess, label %slow

guess:
  ; The power of two times log10(2) is the power of ten, or one less.
  %size.bits = bitcast double %size to i64
  %biased = lshr i64 %size.bits, 52
  %two = add i64 %biased, -1023
  %two.scaled = mul i64 %two, 1233
  %ten.low = ashr i64 %two.scaled, 12
  %ten.high = add i64 %ten.low, 1
  %high.index = add i64 %ten.high, 16
  %high.at = getelementptr inbounds [53 x double], ptr @apx.print.powers, i64 0, i64 %high.index
  %high.power = load double, ptr %high.at
  %is.high = fcmp oge double %size, %high.power
  %ten = select i1 %is.high, i64 %ten.high, i64 %ten.low
  %most = add i64 %precision, -1
  %shift = sub i64 %most, %ten
  %shift.size = call i64 @llvm.abs.i64(i64 %shift, i1 false)
  %exact = icmp ule i64 %shift.size, 22
  br i1 %exact, label %scale, label %slow
scale:
  %factor.index = add i64 %shift.size, 16
  %factor.at = getelementptr inbounds [53 x double], ptr @apx.print.powers, i64 0, i64 %factor.index
  %factor = load double, ptr %factor.at
  %up = icmp sge i64 %shift, 0
  br i1 %up, label %multiply, label %divide
multiply:
  %product = fmul double %size, %factor
  %product.negative = fneg double %product
  %product.error = call double @llvm.fma.f64(double %size, double %factor, double %product.negative)
  br label %round
divide:
  %quotient = fdiv double %size, %factor
  %quotient.negative = fneg double %quotient
  %quotient.error = call double @llvm.fma.f64(double %quotient.negative, double %factor, double %size)
  br label %round

round:
  ; Of the error only the sign matters, since it is smaller than any other difference here.
  %scaled = phi double [ %product, %multiply ], [ %quotient, %divide ]
  %error = phi double [ %product.error, %multiply ], [ %quotient.error, %divide ]
  %floor = fptosi double %scaled to i64
  %floor.double = sitofp i64 %floor to double
  %fraction = fsub double %scaled, %floor.double
  %past.half = fcmp ogt double %fraction, 0.5
  %half = fcmp oeq double %fraction, 0.5
  %more = fcmp ogt double %error, 0.0
  ; Exactly in the middle, the even one counts.
  %none = fcmp oeq double %error, 0.0
  %odd = trunc i64 %floor to i1
  %tie.up = and i1 %none, %odd
  %up.at.half = or i1 %more, %tie.up
  %half.up = and i1 %half, %up.at.half
  %carry = or i1 %past.half, %half.up
  %carry.int = zext i1 %carry to i64
  %rounded = add i64 %floor, %carry.int
  ; The guess may have been wrong right next to a power of ten.
  %least.index = add i64 %most, 16
  %least.at = getelementptr inbounds [53 x double], ptr @apx.print.powers, i64 0, i64 %least.index
  %least = load double, ptr %least.at
  %least.int = fptosi double %least to i64
  %limit = mul i64 %least.int, 10
  %is.more = fcmp ogt double %scaled, %least
  %is.least = fcmp oeq double %scaled, %least
  %not.less = fcmp oge double %error, 0.0
  %least.fits = and i1 %is.least, %not.less
  %enough = or i1 %is.more, %least.fits
  %not.too.much = icmp ule i64 %rounded, %limit
  %fits = and i1 %enough, %not.too.much
  br i1 %fits, label %write, label %slow

write:
  ; 9.99 can become 10.0.
  %overflow = icmp eq i64 %rounded, %limit
  %overflow.int = zext i1 %overflow to i64
  %power = add i64 %ten, %overflow.int
  %number = select i1 %overflow, i64 %least.int, i64 %rounded
  ; Always 15 digits, and a zero before them.
  %is.long = icmp eq i64 %precision, 15
  %number.long = mul i64 %number, 100000000
  %all = select i1 %is.long, i64 %number, i64 %number.long
  %high = udiv i64 %all, 100000000
  %high.all = mul i64 %high, 100000000
  %low = sub i64 %all, %high.all
  %high.digits = call i64 @apx.print.digits(i64 %high)
  %low.digits = call i64 @apx.print.digits(i64 %low)
  %high.wide = zext i64 %high.digits to i128
  %low.wide = zext i64 %low.digits to i128
  %low.up = shl i128 %low.wide, 64
  %digits = or i128 %high.wide, %low.up
  %zero.bits = call i128 @llvm.ctlz.i128(i128 %digits, i1 true)
  %zero.bits.int = trunc i128 %zero.bits to i64
  %zeros = lshr i64 %zero.bits.int, 3
  %count = sub i64 15, %zeros
  %zero.text = zext i64 3472328296227680304 to i128
  %zero.text.up = shl i128 %zero.text, 64
  %zero.texts = or i128 %zero.text, %zero.text.up
  %text.zero = or i128 %digits, %zero.texts
  %text = lshr i128 %text.zero, 8
  %tiny = icmp slt i64 %power, -4
  %huge = icmp sge i64 %power, %precision
  %scientific = or i1 %tiny, %huge
  br i1 %scientific, label %exponent, label %plain
plain:
  %is.whole = icmp sge i64 %power, 0
  br i1 %is.whole, label %point, label %fraction.only

point:
  ; 12.5: all digits, and then those behind the point once more.
  store i128 %text, ptr %begin, align 1
  %before = add i64 %power, 1
  %point.at = getelementptr inbounds i8, ptr %begin, i64 %before
  store i8 46, ptr %point.at
  %before.bits = shl i64 %before, 3
  %before.wide = zext i64 %before.bits to i128
  %behind = lshr i128 %text, %before.wide
  %behind.at = getelementptr inbounds i8, ptr %point.at, i64 1
  store i128 %behind, ptr %behind.at, align 1
  %has.point = icmp sgt i64 %count, %before
  %with.point = add i64 %count, 1
  %point.length = select i1 %has.point, i64 %with.point, i64 %before
  %point.end = getelementptr inbounds i8, ptr %begin, i64 %point.length
  br label %end

fraction.only:
  ; 0.00125. The number is "0.000000".
  store i64 3472328296227679792, ptr %begin, align 1
  %leading = sub i64 1, %power
  %fraction.at = getelementptr inbounds i8, ptr %begin, i64 %leading
  store i128 %text, ptr %fraction.at, align 1
  %fraction.end = getelementptr inbounds i8, ptr %fraction.at, i64 %count
  br label %end

exponent:
  ; 1.25e-07
  %first = trunc i128 %text to i8
  store i8 %first, ptr %begin
  %dot.at = getelementptr inbounds i8, ptr %begin, i64 1
  store i8 46, ptr %dot.at
  %others = lshr i128 %text, 8
  %others.at = getelementptr inbounds i8, ptr %begin, i64 2
  store i128 %others, ptr %others.at, align 1
  %has.others = icmp sgt i64 %count, 1
  %with.dot = add i64 %count, 1
  %mantissa = select i1 %has.others, i64 %with.dot, i64 1
  %e.at = getelementptr inbounds i8, ptr %begin, i64 %mantissa
  store i8 101, ptr %e.at
  %e.sign.at = getelementptr inbounds i8, ptr %e.at, i64 1
  %e.negative = icmp slt i64 %power, 0
  %e.sign = select i1 %e.negative, i8 45, i8 43
  store i8 %e.sign, ptr %e.sign.at
  ; At most 36.
  %e.size = call i64 @llvm.abs.i64(i64 %power, i1 false)
  %e.tens = udiv i64 %e.size, 10
  %e.ones = urem i64 %e.size, 10
  %e.tens.int = trunc i64 %e.tens to i8
  %e.ones.int = trunc i64 %e.ones to i8
  %e.tens.text = add i8 %e.tens.int, 48
  %e.ones.text = add i8 %e.ones.int, 48
  %e.tens.at = getelementptr inbounds i8, ptr %e.at, i64 2
  %e.ones.at = getelementptr inbounds i8, ptr %e.at, i64 3
  store i8 %e.tens.text, ptr %e.tens.at
  store i8 %e.ones.text, ptr %e.ones.at
  %exponent.end = getelementptr inbounds i8, ptr %e.at, i64 4
  br label %end

slow:
  %precision.int = trunc i64 %precision to i32
  %written = call i32 (ptr, i64, ptr, ...) @snprintf(ptr %at, i64 64, ptr @apx.print.general, i32 %precision.int, double %x)
  %written.wide = sext i32 %written to i64
  %slow.end = getelementptr inbounds i8, ptr %at, i64 %written.wide
  br label %end

end:
  %last = phi ptr [ %zero.end, %zero ], [ %point.end, %point ], [ %fraction.end, %fraction.only ], [ %exponent.end, %exponent ], [ %slow.end, %slow ]
  call void @apx.print.done(ptr %last, i16 %after)
  ret void
}
