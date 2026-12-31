
; ---- Math that GPUs have no instructions for. Only the GPU uses it, the CPU has its C library. ----
;
; In tests at most 1.1 units in the last place from the exact result, and `apx.rt.fmod` is always exact. The polynomials are
; Taylor series.
; shortcut: `f32` goes through these as well, write shorter ones when a program spends its time here.

declare i64 @llvm.ctlz.i64(i64, i1)

; Bits of 2/pi behind the point, lowest byte first, and 16 bytes of zeros.
@apx.rt.two_over_pi = private constant [162 x i8] c"\03\56\08\5D\8D\1F\B1\5F\FB\6B\EA\92\52\8A\F7\39\07\3D\7B\F1\E5\EB\C7\BA\27\75\2D\EA\5F\9E\66\3F\46\4F\B7\09\CB\27\CF\7E\36\6D\1F\6D\0A\5A\8B\11\2F\EF\0F\98\05\DE\FF\97\F8\1F\3B\28\F9\BD\8B\5F\84\9C\F4\39\53\83\39\D6\91\39\41\7E\5F\B4\26\70\9C\E9\84\44\BB\2E\F5\35\82\E8\3E\A7\29\B1\1C\EB\1D\FE\1C\92\D1\09\EA\2E\49\06\E0\D2\4D\42\3A\6E\24\B7\61\C5\BB\DE\AB\63\51\FE\41\90\43\3C\99\95\62\DB\C0\DD\34\F5\D1\57\27\FC\29\15\44\4E\6E\83\F9\A2\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00"

; Splits an angle above pi/4 into quarter turns (only the last two bits count) and a rest from -pi/4 to pi/4, in two parts.
;
; Exact for the largest numbers too: with `x = m * 2^e`, only those bits of 2/pi matter whose product with `m * 2^e`
; neither is a whole number of full turns nor far below the precision of the result.
define internal { i64, double, double } @apx.rt.quarters(double %x) noinline {
  %bits = bitcast double %x to i64
  %exponent = lshr i64 %bits, 52
  %fraction = and i64 %bits, 4503599627370495
  %m = or i64 %fraction, 4503599627370496
  ; The table counts from bit 1168 = 2/pi * 2^1168. The product keeps two bits before the point and 190 behind it.
  %start = sub i64 2053, %exponent
  %byte = lshr i64 %start, 3
  %shift = and i64 %start, 7
  %at = getelementptr inbounds i8, ptr @apx.rt.two_over_pi, i64 %byte
  %window = load i256, ptr %at, align 1
  %shift.wide = zext i64 %shift to i256
  %shifted = lshr i256 %window, %shift.wide
  %part = trunc i256 %shifted to i192
  %m.wide = zext i64 %m to i192
  %product = mul i192 %part, %m.wide
  ; Rounds to the nearest quarter, so the rest can be negative.
  %half = shl i192 1, 189
  %up = add i192 %product, %half
  %quarters.wide = lshr i192 %up, 190
  %quarters = trunc i192 %quarters.wide to i64
  %whole = shl i192 %quarters.wide, 190
  %rest = sub i192 %product, %whole
  %negative = icmp slt i192 %rest, 0
  %minus = sub i192 0, %rest
  %size = select i1 %negative, i192 %minus, i192 %rest
  ; The highest 128 bits that are not zero, as two numbers. The rest is never closer to zero than about 2^-65.
  %high.wide = lshr i192 %size, 128
  %high = trunc i192 %high.wide to i64
  %middle.wide = lshr i192 %size, 64
  %middle = trunc i192 %middle.wide to i64
  %low = trunc i192 %size to i64
  %none = icmp eq i64 %high, 0
  %a = select i1 %none, i64 %middle, i64 %high
  %b = select i1 %none, i64 %low, i64 %middle
  %base = select i1 %none, double 0x3810000000000000, double 0x3C10000000000000
  %zeros = call i64 @llvm.ctlz.i64(i64 %a, i1 false)
  %pair.a = zext i64 %a to i128
  %pair.b = zext i64 %b to i128
  %pair.high = shl i128 %pair.a, 64
  %pair = or i128 %pair.high, %pair.b
  %zeros.wide = zext i64 %zeros to i128
  %top = shl i128 %pair, %zeros.wide
  %top.high.wide = lshr i128 %top, 75
  %top.high = trunc i128 %top.high.wide to i64
  %top.low.wide = lshr i128 %top, 22
  %top.low.all = trunc i128 %top.low.wide to i64
  %top.low = and i64 %top.low.all, 9007199254740991
  ; 2^11 for the bits below `top.high`, less what the leading zeros take away.
  %scale.exponent = sub i64 1034, %zeros
  %scale.bits = shl i64 %scale.exponent, 52
  %scale.zeros = bitcast i64 %scale.bits to double
  %scale.size = fmul double %scale.zeros, %base
  %scale.minus = fneg double %scale.size
  %scale = select i1 %negative, double %scale.minus, double %scale.size
  %h.whole = uitofp i64 %top.high to double
  %l.whole = uitofp i64 %top.low to double
  %h = fmul double %h.whole, %scale
  %l.scaled = fmul double %l.whole, %scale
  %l = fmul double %l.scaled, 0x3CA0000000000000
  ; Times pi/2.
  %r = fmul double %h, 0x3FF921FB54442D18
  %r.minus = fneg double %r
  %lost = call double @llvm.fma.f64(double %h, double 0x3FF921FB54442D18, double %r.minus)
  %lost.2 = call double @llvm.fma.f64(double %h, double 0x3C91A62633145C07, double %lost)
  %r.low = call double @llvm.fma.f64(double %l, double 0x3FF921FB54442D18, double %lost.2)
  %result.0 = insertvalue { i64, double, double } poison, i64 %quarters, 0
  %result.1 = insertvalue { i64, double, double } %result.0, double %r, 1
  %result = insertvalue { i64, double, double } %result.1, double %r.low, 2
  ret { i64, double, double } %result
}

; The sine of `x` plus a number of quarter turns.
define internal double @apx.rt.sine(double %x, i64 %turn) {
entry:
  %size = call double @llvm.fabs.f64(double %x)
  %finite = fcmp olt double %size, 0x7FF0000000000000
  br i1 %finite, label %some, label %none
none:
  %nan = fsub double %x, %x
  ret double %nan
some:
  %small = fcmp ole double %size, 0x3FE921FB54442D18
  br i1 %small, label %ready, label %reduce
reduce:
  %parts = call { i64, double, double } @apx.rt.quarters(double %size)
  %q.size = extractvalue { i64, double, double } %parts, 0
  %r.size = extractvalue { i64, double, double } %parts, 1
  %l.size = extractvalue { i64, double, double } %parts, 2
  %below = fcmp olt double %x, 0.0
  %q.minus = sub i64 0, %q.size
  %r.minus = fneg double %r.size
  %l.minus = fneg double %l.size
  %q.signed = select i1 %below, i64 %q.minus, i64 %q.size
  %r.signed = select i1 %below, double %r.minus, double %r.size
  %l.signed = select i1 %below, double %l.minus, double %l.size
  br label %ready
ready:
  %q.x = phi i64 [ 0, %some ], [ %q.signed, %reduce ]
  %r = phi double [ %x, %some ], [ %r.signed, %reduce ]
  %l = phi double [ 0.0, %some ], [ %l.signed, %reduce ]
  %q = add i64 %q.x, %turn
  %z = fmul double %r, %r
  %z.half = fmul double %z, 0.5
  %odd.bit = and i64 %q, 1
  %odd = icmp ne i64 %odd.bit, 0
  br i1 %odd, label %cosine, label %sine
sine:
  ; r + r^3 * poly + l * (1 - r^2 / 2)
  %s6 = call double @llvm.fma.f64(double %z, double 0x3CE952C77030AD4A, double 0xBD6AE7F3E733B81F)
  %s5 = call double @llvm.fma.f64(double %z, double %s6, double 0x3DE6124613A86D09)
  %s4 = call double @llvm.fma.f64(double %z, double %s5, double 0xBE5AE64567F544E4)
  %s3 = call double @llvm.fma.f64(double %z, double %s4, double 0x3EC71DE3A556C734)
  %s2 = call double @llvm.fma.f64(double %z, double %s3, double 0xBF2A01A01A01A01A)
  %s1 = call double @llvm.fma.f64(double %z, double %s2, double 0x3F81111111111111)
  %sin.poly = call double @llvm.fma.f64(double %z, double %s1, double 0xBFC5555555555555)
  %cube = fmul double %r, %z
  %l.part = call double @llvm.fma.f64(double %z.half, double %l, double 0.0)
  %l.rest = fsub double %l, %l.part
  %sin.rest = call double @llvm.fma.f64(double %cube, double %sin.poly, double %l.rest)
  %sin.sum = fadd double %r, %sin.rest
  ; Keeps the sign of -0.
  %tiny = fcmp olt double %size, 0x3E40000000000000
  %sin = select i1 %tiny, double %r, double %sin.sum
  br label %end
cosine:
  ; 1 - r^2 / 2 + r^4 * poly - r * l, with what the first subtraction loses.
  %c5 = call double @llvm.fma.f64(double %z, double 0x3D2AE7F3E733B81F, double 0xBDA93974A8C07C9D)
  %c4 = call double @llvm.fma.f64(double %z, double %c5, double 0x3E21EED8EFF8D898)
  %c3 = call double @llvm.fma.f64(double %z, double %c4, double 0xBE927E4FB7789F5C)
  %c2 = call double @llvm.fma.f64(double %z, double %c3, double 0x3EFA01A01A01A01A)
  %c1 = call double @llvm.fma.f64(double %z, double %c2, double 0xBF56C16C16C16C17)
  %cos.poly = call double @llvm.fma.f64(double %z, double %c1, double 0x3FA5555555555555)
  %one = fsub double 1.0, %z.half
  %one.lost.0 = fsub double 1.0, %one
  %one.lost = fsub double %one.lost.0, %z.half
  %fourth = fmul double %z, %z
  %rl = fmul double %r, %l
  %rl.minus = fneg double %rl
  %cos.rest.0 = call double @llvm.fma.f64(double %fourth, double %cos.poly, double %rl.minus)
  %cos.rest = fadd double %one.lost, %cos.rest.0
  %cos = fadd double %one, %cos.rest
  br label %end
end:
  %value = phi double [ %sin, %sine ], [ %cos, %cosine ]
  %value.minus = fneg double %value
  %back.bit = and i64 %q, 2
  %back = icmp ne i64 %back.bit, 0
  %result = select i1 %back, double %value.minus, double %value
  ret double %result
}

define internal double @apx.rt.sin(double %x) {
  %result = call double @apx.rt.sine(double %x, i64 0)
  ret double %result
}

define internal double @apx.rt.cos(double %x) {
  %result = call double @apx.rt.sine(double %x, i64 1)
  ret double %result
}

; e^(x + low), where `low` is far smaller than `x`.
define internal double @apx.rt.exp.wide(double %x, double %low) {
  %n.exact = fmul double %x, 0x3FF71547652B82FE
  %n = call double @llvm.rint.f64(double %n.exact)
  %n.minus = fneg double %n
  ; x - n * ln(2). The high part of ln(2) ends in zeros, so the first step is exact.
  %r = call double @llvm.fma.f64(double %n.minus, double 0x3FE62E4200000000, double %x)
  %r.low = call double @llvm.fma.f64(double %n.minus, double 0x3E9FDF473DE6AF28, double %low)
  %s = fadd double %r, %r.low
  %s.lost.0 = fsub double %r, %s
  %s.lost = fadd double %s.lost.0, %r.low
  %p10 = call double @llvm.fma.f64(double %s, double 0x3DE6124613A86D09, double 0x3E21EED8EFF8D898)
  %p9 = call double @llvm.fma.f64(double %s, double %p10, double 0x3E5AE64567F544E4)
  %p8 = call double @llvm.fma.f64(double %s, double %p9, double 0x3E927E4FB7789F5C)
  %p7 = call double @llvm.fma.f64(double %s, double %p8, double 0x3EC71DE3A556C734)
  %p6 = call double @llvm.fma.f64(double %s, double %p7, double 0x3EFA01A01A01A01A)
  %p5 = call double @llvm.fma.f64(double %s, double %p6, double 0x3F2A01A01A01A01A)
  %p4 = call double @llvm.fma.f64(double %s, double %p5, double 0x3F56C16C16C16C17)
  %p3 = call double @llvm.fma.f64(double %s, double %p4, double 0x3F81111111111111)
  %p2 = call double @llvm.fma.f64(double %s, double %p3, double 0x3FA5555555555555)
  %p1 = call double @llvm.fma.f64(double %s, double %p2, double 0x3FC5555555555555)
  %poly = call double @llvm.fma.f64(double %s, double %p1, double 0x3FE0000000000000)
  %square = fmul double %s, %s
  %rest = call double @llvm.fma.f64(double %square, double %poly, double %s.lost)
  %above = fadd double %s, %rest
  %value = fadd double 1.0, %above
  ; Times 2^n in two steps, because 2^n alone can be too large or too small.
  %n.int = call i64 @llvm.fptosi.sat.i64.f64(double %n)
  %n.1 = ashr i64 %n.int, 1
  %n.2 = sub i64 %n.int, %n.1
  %e.1 = add i64 %n.1, 1023
  %e.2 = add i64 %n.2, 1023
  %b.1 = shl i64 %e.1, 52
  %b.2 = shl i64 %e.2, 52
  %f.1 = bitcast i64 %b.1 to double
  %f.2 = bitcast i64 %b.2 to double
  %scaled.1 = fmul double %value, %f.1
  %scaled = fmul double %scaled.1, %f.2
  %huge = fcmp ogt double %x, 710.0
  %tiny = fcmp olt double %x, -746.0
  %nan = fcmp uno double %x, 0.0
  %result.1 = select i1 %huge, double 0x7FF0000000000000, double %scaled
  %result.2 = select i1 %tiny, double 0.0, double %result.1
  %result = select i1 %nan, double %x, double %result.2
  ret double %result
}

define internal double @apx.rt.exp(double %x) {
  %result = call double @apx.rt.exp.wide(double %x, double 0.0)
  ret double %result
}

; The logarithm of a positive finite number as the sum of two, good for about 65 bits.
define internal { double, double } @apx.rt.ln.wide(double %x) {
  %subnormal = fcmp olt double %x, 0x0010000000000000
  %raised = fmul double %x, 0x4350000000000000
  %normal = select i1 %subnormal, double %raised, double %x
  %offset = select i1 %subnormal, i64 -54, i64 0
  ; x = m * 2^k, with m from sqrt(1/2) to sqrt(2).
  %bits = bitcast double %normal to i64
  %past = sub i64 %bits, 4604544271217802189
  %k.0 = ashr i64 %past, 52
  %k.bits = shl i64 %k.0, 52
  %m.bits = sub i64 %bits, %k.bits
  %m = bitcast i64 %m.bits to double
  %k.int = add i64 %k.0, %offset
  %k = sitofp i64 %k.int to double
  ; s = (m - 1) / (m + 1), and ln(m) = 2 s + 2/3 s^3 + 2/5 s^5 + ...
  %f = fsub double %m, 1.0
  %t = fadd double %m, 1.0
  %t.one = fsub double %t, %m
  %t.m = fsub double %t, %t.one
  %t.lost.m = fsub double %m, %t.m
  %t.lost.one = fsub double 1.0, %t.one
  %t.low = fadd double %t.lost.m, %t.lost.one
  %s = fdiv double %f, %t
  %s.minus = fneg double %s
  %s.rest.0 = call double @llvm.fma.f64(double %s.minus, double %t, double %f)
  %s.rest = call double @llvm.fma.f64(double %s.minus, double %t.low, double %s.rest.0)
  %s.low = fdiv double %s.rest, %t
  %z = fmul double %s, %s
  %z.minus = fneg double %z
  %z.lost = call double @llvm.fma.f64(double %s, double %s, double %z.minus)
  %s.twice = fadd double %s, %s
  %z.low = call double @llvm.fma.f64(double %s.twice, double %s.low, double %z.lost)
  %cube = fmul double %s, %z
  %cube.minus = fneg double %cube
  %cube.lost = call double @llvm.fma.f64(double %s, double %z, double %cube.minus)
  %cube.lost.2 = call double @llvm.fma.f64(double %s, double %z.low, double %cube.lost)
  %cube.low = call double @llvm.fma.f64(double %s.low, double %z, double %cube.lost.2)
  %d = fmul double %cube, 0x3FE5555555555555
  %d.minus = fneg double %d
  %d.lost = call double @llvm.fma.f64(double %cube, double 0x3FE5555555555555, double %d.minus)
  %d.lost.2 = call double @llvm.fma.f64(double %cube, double 0x3C85555555555555, double %d.lost)
  %d.low = call double @llvm.fma.f64(double %cube.low, double 0x3FE5555555555555, double %d.lost.2)
  %q9 = call double @llvm.fma.f64(double %z, double 0x3FB47AE147AE147B, double 0x3FB642C8590B2164)
  %q8 = call double @llvm.fma.f64(double %z, double %q9, double 0x3FB8618618618618)
  %q7 = call double @llvm.fma.f64(double %z, double %q8, double 0x3FBAF286BCA1AF28)
  %q6 = call double @llvm.fma.f64(double %z, double %q7, double 0x3FBE1E1E1E1E1E1E)
  %q5 = call double @llvm.fma.f64(double %z, double %q6, double 0x3FC1111111111111)
  %q4 = call double @llvm.fma.f64(double %z, double %q5, double 0x3FC3B13B13B13B14)
  %q3 = call double @llvm.fma.f64(double %z, double %q4, double 0x3FC745D1745D1746)
  %q2 = call double @llvm.fma.f64(double %z, double %q3, double 0x3FCC71C71C71C71C)
  %q1 = call double @llvm.fma.f64(double %z, double %q2, double 0x3FD2492492492492)
  %poly = call double @llvm.fma.f64(double %z, double %q1, double 0x3FD999999999999A)
  %fifth = fmul double %cube, %z
  %rest.0 = call double @llvm.fma.f64(double %fifth, double %poly, double %d.low)
  %rest = call double @llvm.fma.f64(double 2.0, double %s.low, double %rest.0)
  %h = fadd double %s.twice, %d
  %h.lost.0 = fsub double %s.twice, %h
  %h.lost = fadd double %h.lost.0, %d
  %l = fadd double %h.lost, %rest
  ; Plus k * ln(2).
  %k.high = fmul double %k, 0x3FE62E4200000000
  %sum = fadd double %k.high, %h
  %sum.lost.0 = fsub double %k.high, %sum
  %sum.lost = fadd double %sum.lost.0, %h
  %l.k = call double @llvm.fma.f64(double %k, double 0x3E9FDF473DE6AF28, double %l)
  %low = fadd double %sum.lost, %l.k
  %high = fadd double %sum, %low
  %high.lost = fsub double %sum, %high
  %low.end = fadd double %high.lost, %low
  %result.0 = insertvalue { double, double } poison, double %high, 0
  %result = insertvalue { double, double } %result.0, double %low.end, 1
  ret { double, double } %result
}

define internal double @apx.rt.ln(double %x) {
  %parts = call { double, double } @apx.rt.ln.wide(double %x)
  %value = extractvalue { double, double } %parts, 0
  %finite = fcmp olt double %x, 0x7FF0000000000000
  %zero = fcmp oeq double %x, 0.0
  %negative = fcmp olt double %x, 0.0
  ; Infinity and NaN stay as they are.
  %result.1 = select i1 %finite, double %value, double %x
  %result.2 = select i1 %zero, double 0xFFF0000000000000, double %result.1
  %result = select i1 %negative, double 0x7FF8000000000000, double %result.2
  ret double %result
}

; Follows the C standard for zeros, infinities and NaNs.
define internal double @apx.rt.pow(double %x, double %y) {
  %size = call double @llvm.fabs.f64(double %x)
  %parts = call { double, double } @apx.rt.ln.wide(double %size)
  %ln = extractvalue { double, double } %parts, 0
  %ln.low = extractvalue { double, double } %parts, 1
  %p = fmul double %y, %ln
  %p.minus = fneg double %p
  %p.lost = call double @llvm.fma.f64(double %y, double %ln, double %p.minus)
  %p.low = call double @llvm.fma.f64(double %y, double %ln.low, double %p.lost)
  %usual = call double @apx.rt.exp.wide(double %p, double %p.low)
  ; Zero or infinity to any power, and anything to an infinite power.
  %y.size = call double @llvm.fabs.f64(double %y)
  %y.infinite = fcmp oeq double %y.size, 0x7FF0000000000000
  %x.infinite = fcmp oeq double %size, 0x7FF0000000000000
  %x.zero = fcmp oeq double %size, 0.0
  %x.edge = or i1 %x.infinite, %x.zero
  %edge = or i1 %x.edge, %y.infinite
  %large = fcmp ogt double %size, 1.0
  %positive = fcmp ogt double %y, 0.0
  %same = icmp eq i1 %large, %positive
  %edge.value.0 = select i1 %same, double 0x7FF0000000000000, double 0.0
  %is.one = fcmp oeq double %size, 1.0
  %edge.value = select i1 %is.one, double 1.0, double %edge.value.0
  %value = select i1 %edge, double %edge.value, double %usual
  ; A negative number to a whole power, or not a number to any other one.
  %y.floor = call double @llvm.floor.f64(double %y)
  %whole = fcmp oeq double %y.floor, %y
  %y.half = fmul double %y, 0.5
  %y.half.floor = call double @llvm.floor.f64(double %y.half)
  %even = fcmp oeq double %y.half.floor, %y.half
  %odd.0 = xor i1 %even, true
  %odd = and i1 %whole, %odd.0
  %x.bits = bitcast double %x to i64
  %x.signed = icmp slt i64 %x.bits, 0
  %flip = and i1 %x.signed, %odd
  %value.minus = fneg double %value
  %value.signed = select i1 %flip, double %value.minus, double %value
  %below = fcmp olt double %x, 0.0
  %fraction = xor i1 %whole, true
  %inside = xor i1 %edge, true
  %bad.0 = and i1 %below, %fraction
  %bad = and i1 %bad.0, %inside
  %result.1 = select i1 %bad, double 0x7FF8000000000000, double %value.signed
  %nan = fcmp uno double %x, %y
  %result.2 = select i1 %nan, double 0x7FF8000000000000, double %result.1
  %y.zero = fcmp oeq double %y, 0.0
  %x.one = fcmp oeq double %x, 1.0
  %one = or i1 %y.zero, %x.one
  %result = select i1 %one, double 1.0, double %result.2
  ret double %result
}

; What is left of `x` after taking away `y` as often as possible: long division on the bits, 11 at a time.
define internal double @apx.rt.fmod(double %x, double %y) {
entry:
  %x.size = call double @llvm.fabs.f64(double %x)
  %y.size = call double @llvm.fabs.f64(double %y)
  %x.finite = fcmp olt double %x.size, 0x7FF0000000000000
  %y.good = fcmp ogt double %y.size, 0.0
  %good = and i1 %x.finite, %y.good
  br i1 %good, label %compare, label %none
none:
  ret double 0x7FF8000000000000
compare:
  %less = fcmp olt double %x.size, %y.size
  br i1 %less, label %same, label %split
same:
  ret double %x
split:
  %x.bits = bitcast double %x.size to i64
  %y.bits = bitcast double %y.size to i64
  %x.field = lshr i64 %x.bits, 52
  %y.field = lshr i64 %y.bits, 52
  %x.low = and i64 %x.bits, 4503599627370495
  %y.low = and i64 %y.bits, 4503599627370495
  ; Subnormal numbers have no leading 1, and the same exponent as the smallest normal ones.
  %x.normal = icmp ne i64 %x.field, 0
  %y.normal = icmp ne i64 %y.field, 0
  %x.one = select i1 %x.normal, i64 4503599627370496, i64 0
  %y.one = select i1 %y.normal, i64 4503599627370496, i64 0
  %x.m = or i64 %x.low, %x.one
  %y.m = or i64 %y.low, %y.one
  %x.e = select i1 %x.normal, i64 %x.field, i64 1
  %y.e = select i1 %y.normal, i64 %y.field, i64 1
  %first = urem i64 %x.m, %y.m
  %distance = sub i64 %x.e, %y.e
  br label %next
next:
  %rest = phi i64 [ %first, %split ], [ %rest.next, %digits ]
  %left = phi i64 [ %distance, %split ], [ %left.next, %digits ]
  %more = icmp ne i64 %left, 0
  br i1 %more, label %digits, label %end
digits:
  %many = icmp ugt i64 %left, 11
  %count = select i1 %many, i64 11, i64 %left
  %shifted = shl i64 %rest, %count
  %rest.next = urem i64 %shifted, %y.m
  %left.next = sub i64 %left, %count
  br label %next
end:
  ; `y / y.m` is a power of two, so nothing gets rounded.
  %rest.float = uitofp i64 %rest to double
  %y.m.float = uitofp i64 %y.m to double
  %unit = fdiv double %y.size, %y.m.float
  %size = fmul double %rest.float, %unit
  %result = call double @llvm.copysign.f64(double %size, double %x)
  ret double %result
}
