
; ---- Math without branches, so that LLVM can turn a `simd for` that uses it into vector code ----
;
; For GPUs, which have no instructions for it, and for `simd for`, where the C library would do one number at a time.
; In tests at most 1.3 units in the last place from the exact result, and `apx.rt.fmod` is always exact. The versions
; for `f32` calculate with `double`, so that short polynomials are enough: they nearly always gave the closest `f32`.
; The polynomials equal the exact function at Chebyshev nodes.
;
; To round, 1.5 * 2^52 is added. The whole number is then in the lowest bits, which saves converting it to an `i64`:
; AVX2 has no instruction for that.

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

; The sine of `r + l` plus `q` quarter turns, where `l` is far smaller than `r`.
define internal double @apx.rt.turned(double %r, double %l, i64 %q) alwaysinline {
  %z = fmul double %r, %r
  %z.half = fmul double %z, 0.5
  ; r + r^3 * poly + l * (1 - r^2 / 2)
  %s4 = call double @llvm.fma.f64(double %z, double 0x3DE5E098556D302E, double 0xBE5AE60069E53EF1)
  %s3 = call double @llvm.fma.f64(double %z, double %s4, double 0x3EC71DE379252004)
  %s2 = call double @llvm.fma.f64(double %z, double %s3, double 0xBF2A01A019E80693)
  %s1 = call double @llvm.fma.f64(double %z, double %s2, double 0x3F81111111110BA5)
  %sin.poly = call double @llvm.fma.f64(double %z, double %s1, double 0xBFC5555555555555)
  %cube = fmul double %r, %z
  %l.part = fmul double %z.half, %l
  %l.rest = fsub double %l, %l.part
  %sin.rest = call double @llvm.fma.f64(double %cube, double %sin.poly, double %l.rest)
  %sin.sum = fadd double %r, %sin.rest
  ; Keeps the sign of -0.
  %zero = fcmp oeq double %r, 0.0
  %sin = select i1 %zero, double %r, double %sin.sum
  ; 1 - r^2 / 2 + r^4 * poly - r * l, with what the first subtraction loses.
  %c4 = call double @llvm.fma.f64(double %z, double 0xBDA907C0E63ADBB6, double 0x3E21EEB66B683028)
  %c3 = call double @llvm.fma.f64(double %z, double %c4, double 0xBE927E4FA15BD814)
  %c2 = call double @llvm.fma.f64(double %z, double %c3, double 0x3EFA01A019F4D0ED)
  %c1 = call double @llvm.fma.f64(double %z, double %c2, double 0xBF56C16C16C16960)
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
  %odd.bit = and i64 %q, 1
  %odd = icmp ne i64 %odd.bit, 0
  %value = select i1 %odd, double %cos, double %sin
  %back.0 = shl i64 %q, 62
  %back = and i64 %back.0, -9223372036854775808
  %value.bits = bitcast double %value to i64
  %result.bits = xor i64 %value.bits, %back
  %result = bitcast i64 %result.bits to double
  ret double %result
}

; The sine of `x` plus a number of quarter turns, for the angles that `apx.rt.sine` leaves out.
define internal double @apx.rt.far(double %x, i64 %turn) noinline memory(none) nounwind willreturn {
  %size = call double @llvm.fabs.f64(double %x)
  %finite = fcmp olt double %size, 0x7FF0000000000000
  br i1 %finite, label %some, label %none
none:
  %nan = fsub double %x, %x
  ret double %nan
some:
  %parts = call { i64, double, double } @apx.rt.quarters(double %size)
  %q.size = extractvalue { i64, double, double } %parts, 0
  %r.size = extractvalue { i64, double, double } %parts, 1
  %l.size = extractvalue { i64, double, double } %parts, 2
  %below = fcmp olt double %x, 0.0
  %q.minus = sub i64 0, %q.size
  %r.minus = fneg double %r.size
  %l.minus = fneg double %l.size
  %q.signed = select i1 %below, i64 %q.minus, i64 %q.size
  %r = select i1 %below, double %r.minus, double %r.size
  %l = select i1 %below, double %l.minus, double %l.size
  %q = add i64 %q.signed, %turn
  %result = call double @apx.rt.turned(double %r, double %l, i64 %q)
  ret double %result
}

; The sine of `x` plus a number of quarter turns.
define internal double @apx.rt.sine(double %x, i64 %turn) alwaysinline {
  ; x - q * pi/2, with pi/2 in three parts. The first step is exact.
  %q.raised = call double @llvm.fma.f64(double %x, double 0x3FE45F306DC9C883, double 0x4338000000000000)
  %q.bits = bitcast double %q.raised to i64
  %q.float = fsub double %q.raised, 0x4338000000000000
  %q.minus = fneg double %q.float
  %r.0 = call double @llvm.fma.f64(double %q.minus, double 0x3FF921FB54442D18, double %x)
  %p = fmul double %q.minus, 0x3C91A62633145C07
  %p.minus = fneg double %p
  %p.lost = call double @llvm.fma.f64(double %q.minus, double 0x3C91A62633145C07, double %p.minus)
  %r = fadd double %r.0, %p
  %l.0 = fsub double %r.0, %r
  %l.1 = fadd double %l.0, %p
  %l.2 = fadd double %l.1, %p.lost
  %l = call double @llvm.fma.f64(double %q.minus, double 0xB91F1976B7ED8FBC, double %l.2)
  %q = add i64 %q.bits, %turn
  %near.value = call double @apx.rt.turned(double %r, double %l, i64 %q)
  %result = call double @apx.rt.unless.far(double %x, i64 %turn, double %near.value)
  ret double %result
}

; Up to 2^40, `near` is right.
define internal double @apx.rt.unless.far(double %x, i64 %turn, double %near.value) alwaysinline {
entry:
  %size = call double @llvm.fabs.f64(double %x)
  %near = fcmp olt double %size, 0x4270000000000000
  br i1 %near, label %end, label %far, !prof !{!"branch_weights", i32 1000000, i32 1}
far:
  ; LLVM only makes vector code from a loop with a call in it if there is a vector version of the function. It then
  ; prefers to branch around this call, because no CPU has vectors that fit `apx.rt.far.v64`.
  %far.value = call double @apx.rt.far(double %x, i64 %turn) "vector-function-abi-variant"="_ZGV_LLVM_M64vu_apx.rt.far(apx.rt.far.v64)"
  br label %end
end:
  %result = phi double [ %near.value, %entry ], [ %far.value, %far ]
  ret double %result
}

define internal <64 x double> @apx.rt.far.v64(<64 x double> %x, i64 %turn, <64 x i1> %mask) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %end ]
  %results = phi <64 x double> [ zeroinitializer, %entry ], [ %results.next, %end ]
  %on = extractelement <64 x i1> %mask, i64 %i
  br i1 %on, label %far, label %end
far:
  %one = extractelement <64 x double> %x, i64 %i
  %value = call double @apx.rt.far(double %one, i64 %turn)
  br label %end
end:
  %result = phi double [ 0.0, %loop ], [ %value, %far ]
  %results.next = insertelement <64 x double> %results, double %result, i64 %i
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, 64
  br i1 %more, label %loop, label %done
done:
  ret <64 x double> %results.next
}

define internal double @apx.rt.sin.f64(double %x) alwaysinline {
  %result = call double @apx.rt.sine(double %x, i64 0)
  ret double %result
}

define internal double @apx.rt.cos.f64(double %x) alwaysinline {
  %result = call double @apx.rt.sine(double %x, i64 1)
  ret double %result
}

; The sine of `r`, from -pi/2 to pi/2, or minus that if `q` is odd.
define internal double @apx.rt.half.turned(double %r, i64 %q) alwaysinline {
  %z = fmul double %r, %r
  %s3 = call double @llvm.fma.f64(double %z, double 0xBE59DAD9AAF55915, double 0x3EC71966D40F5096)
  %s2 = call double @llvm.fma.f64(double %z, double %s3, double 0xBF2A01904FA690DA)
  %s1 = call double @llvm.fma.f64(double %z, double %s2, double 0x3F811110FD9738C0)
  %poly = call double @llvm.fma.f64(double %z, double %s1, double 0xBFC555555545F1AA)
  %factor = call double @llvm.fma.f64(double %z, double %poly, double 1.0)
  %value = fmul double %r, %factor
  %back = shl i64 %q, 63
  %value.bits = bitcast double %value to i64
  %result.bits = xor i64 %value.bits, %back
  %result = bitcast i64 %result.bits to double
  ret double %result
}

define internal float @apx.rt.sin.f32(float %x.float) alwaysinline {
  %x = fpext float %x.float to double
  ; x - q * pi
  %q.raised = call double @llvm.fma.f64(double %x, double 0x3FD45F306DC9C883, double 0x4338000000000000)
  %q = bitcast double %q.raised to i64
  %q.float = fsub double %q.raised, 0x4338000000000000
  %q.minus = fneg double %q.float
  %r.0 = call double @llvm.fma.f64(double %q.minus, double 0x400921FB54442D18, double %x)
  %r = call double @llvm.fma.f64(double %q.minus, double 0x3CA1A62633145C07, double %r.0)
  %near.value = call double @apx.rt.half.turned(double %r, i64 %q)
  %value = call double @apx.rt.unless.far(double %x, i64 0, double %near.value)
  %result = fptrunc double %value to float
  ret float %result
}

define internal float @apx.rt.cos.f32(float %x.float) alwaysinline {
  %x = fpext float %x.float to double
  ; x - (q - 1/2) * pi
  %x.turns = call double @llvm.fma.f64(double %x, double 0x3FD45F306DC9C883, double 0.5)
  %q.raised = fadd double %x.turns, 0x4338000000000000
  %q.bits = bitcast double %q.raised to i64
  %q = add i64 %q.bits, 1
  %q.whole = fsub double %q.raised, 0x4338000000000000
  %q.minus = fsub double 0.5, %q.whole
  %r.0 = call double @llvm.fma.f64(double %q.minus, double 0x400921FB54442D18, double %x)
  %r = call double @llvm.fma.f64(double %q.minus, double 0x3CA1A62633145C07, double %r.0)
  %near.value.minus = call double @apx.rt.half.turned(double %r, i64 %q)
  %near.value = fneg double %near.value.minus
  %value = call double @apx.rt.unless.far(double %x, i64 1, double %near.value)
  %result = fptrunc double %value to float
  ret float %result
}

; e^(x + low), where `low` is far smaller than `x`.
define internal double @apx.rt.exp.wide(double %x.any, double %low) alwaysinline {
  ; Beyond this it is infinity or 0 in any case. NaN stays.
  %huge = fcmp ogt double %x.any, 800.0
  %x.0 = select i1 %huge, double 800.0, double %x.any
  %tiny = fcmp olt double %x.0, -800.0
  %x = select i1 %tiny, double -800.0, double %x.0
  %n.raised = call double @llvm.fma.f64(double %x, double 0x3FF71547652B82FE, double 0x4338000000000000)
  %n.bits = bitcast double %n.raised to i64
  %n = fsub double %n.raised, 0x4338000000000000
  %n.minus = fneg double %n
  ; x - n * ln(2). The high part of ln(2) ends in zeros, so the first step is exact.
  %r = call double @llvm.fma.f64(double %n.minus, double 0x3FE62E4200000000, double %x)
  %r.low = call double @llvm.fma.f64(double %n.minus, double 0x3E9FDF473DE6AF28, double %low)
  %s = fadd double %r, %r.low
  %s.lost.0 = fsub double %r, %s
  %s.lost = fadd double %s.lost.0, %r.low
  %p9 = call double @llvm.fma.f64(double %s, double 0x3E21F7340DBC337E, double 0x3E5AF4E554377204)
  %p8 = call double @llvm.fma.f64(double %s, double %p9, double 0x3E927E4DB46CDDD1)
  %p7 = call double @llvm.fma.f64(double %s, double %p8, double 0x3EC71DE01FDBF9CA)
  %p6 = call double @llvm.fma.f64(double %s, double %p7, double 0x3EFA01A01A6E1E2A)
  %p5 = call double @llvm.fma.f64(double %s, double %p6, double 0x3F2A01A01ABF85AB)
  %p4 = call double @llvm.fma.f64(double %s, double %p5, double 0x3F56C16C16C162C3)
  %p3 = call double @llvm.fma.f64(double %s, double %p4, double 0x3F811111111100BE)
  %p2 = call double @llvm.fma.f64(double %s, double %p3, double 0x3FA5555555555556)
  %p1 = call double @llvm.fma.f64(double %s, double %p2, double 0x3FC5555555555557)
  %poly = call double @llvm.fma.f64(double %s, double %p1, double 0x3FE0000000000000)
  %square = fmul double %s, %s
  %rest = call double @llvm.fma.f64(double %square, double %poly, double %s.lost)
  %above = fadd double %s, %rest
  %value = fadd double 1.0, %above
  ; Times 2^n in two steps, because 2^n alone can be too large or too small.
  %n.int = sub i64 %n.bits, 4843621399236968448
  %e = add i64 %n.int, 2046
  %e.1 = lshr i64 %e, 1
  %e.2 = sub i64 %e, %e.1
  %b.1 = shl i64 %e.1, 52
  %b.2 = shl i64 %e.2, 52
  %f.1 = bitcast i64 %b.1 to double
  %f.2 = bitcast i64 %b.2 to double
  %scaled = fmul double %value, %f.1
  %result = fmul double %scaled, %f.2
  ret double %result
}

define internal double @apx.rt.exp.f64(double %x) alwaysinline {
  %result = call double @apx.rt.exp.wide(double %x, double 0.0)
  ret double %result
}

; Good for `f32`, whose results all lie between e^-200 and e^200.
define internal double @apx.rt.exp.short(double %x.any) alwaysinline {
  %huge = fcmp ogt double %x.any, 200.0
  %x.0 = select i1 %huge, double 200.0, double %x.any
  %tiny = fcmp olt double %x.0, -200.0
  %x = select i1 %tiny, double -200.0, double %x.0
  %n.raised = call double @llvm.fma.f64(double %x, double 0x3FF71547652B82FE, double 0x4338000000000000)
  %n.bits = bitcast double %n.raised to i64
  %n = fsub double %n.raised, 0x4338000000000000
  %n.minus = fneg double %n
  %r = call double @llvm.fma.f64(double %n.minus, double 0x3FE62E42FEFA39EF, double %x)
  %p7 = call double @llvm.fma.f64(double %r, double 0x3EFA113930CCBFF5, double 0x3F2A152099DA25BA)
  %p6 = call double @llvm.fma.f64(double %r, double %p7, double 0x3F56C1685542FCB2)
  %p5 = call double @llvm.fma.f64(double %r, double %p6, double 0x3F81110C5ED7D6C9)
  %p4 = call double @llvm.fma.f64(double %r, double %p5, double 0x3FA5555555C910D6)
  %p3 = call double @llvm.fma.f64(double %r, double %p4, double 0x3FC555555676C1BB)
  %p2 = call double @llvm.fma.f64(double %r, double %p3, double 0x3FE0000000000000)
  %p1 = call double @llvm.fma.f64(double %r, double %p2, double 0x3FF0000000000000)
  %value = call double @llvm.fma.f64(double %r, double %p1, double 0x3FF0000000000000)
  %e = add i64 %n.bits, 1023
  %b = shl i64 %e, 52
  %scale = bitcast i64 %b to double
  %result = fmul double %value, %scale
  ret double %result
}

define internal float @apx.rt.exp.f32(float %x.float) alwaysinline {
  %x = fpext float %x.float to double
  %value = call double @apx.rt.exp.short(double %x)
  %result = fptrunc double %value to float
  ret float %result
}

; Splits a positive finite number into m * 2^k, with m from sqrt(1/2) to sqrt(2).
define internal { double, double } @apx.rt.split(double %x) alwaysinline {
  %subnormal = fcmp olt double %x, 0x0010000000000000
  %raised = fmul double %x, 0x4350000000000000
  %normal = select i1 %subnormal, double %raised, double %x
  %offset = select i1 %subnormal, double 0x4330000000000436, double 0x4330000000000400
  %result = call { double, double } @apx.rt.split.normal(double %normal, double %offset)
  ret { double, double } %result
}

; The same for a number that is not subnormal. `offset` is 2^52 + 1024, or more to get a smaller `k`.
define internal { double, double } @apx.rt.split.normal(double %x, double %offset) alwaysinline {
  %bits = bitcast double %x to i64
  ; 1024 more than `k`, because AVX2 only shifts zeros into an `i64`. In the lowest bits of 2^52, that is a `double`.
  %past = sub i64 %bits, -7141747209585715
  %k.raised = lshr i64 %past, 52
  %k.bits = or i64 %k.raised, 4841369599423283200
  %k.float = bitcast i64 %k.bits to double
  %k = fsub double %k.float, %offset
  %past.k = and i64 %past, -4503599627370496
  %m.raised = sub i64 %bits, %past.k
  %m.bits = add i64 %m.raised, 4611686018427387904
  %m = bitcast i64 %m.bits to double
  %result.0 = insertvalue { double, double } poison, double %m, 0
  %result = insertvalue { double, double } %result.0, double %k, 1
  ret { double, double } %result
}

; The logarithm of a positive finite number as the sum of two, good for about 65 bits.
define internal { double, double } @apx.rt.ln.wide(double %x) alwaysinline {
  %split = call { double, double } @apx.rt.split(double %x)
  %m = extractvalue { double, double } %split, 0
  %k = extractvalue { double, double } %split, 1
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
  %q6 = call double @llvm.fma.f64(double %z, double 0x3FBE02E6FFF27908, double 0x3FBDF7CC8E5FA539)
  %q5 = call double @llvm.fma.f64(double %z, double %q6, double 0x3FC1118C7E4B0917)
  %q4 = call double @llvm.fma.f64(double %z, double %q5, double 0x3FC3B1395D2190C1)
  %q3 = call double @llvm.fma.f64(double %z, double %q4, double 0x3FC745D177A96056)
  %q2 = call double @llvm.fma.f64(double %z, double %q3, double 0x3FCC71C71C6EAA10)
  %q1 = call double @llvm.fma.f64(double %z, double %q2, double 0x3FD2492492492521)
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

; `value`, or infinity if `x` is infinite, minus infinity if it is 0, and NaN if it is NaN or negative.
define internal double @apx.rt.ln.rules(double %x, double %value) alwaysinline {
  %finite = fcmp olt double %x, 0x7FF0000000000000
  %zero = fcmp oeq double %x, 0.0
  %negative = fcmp olt double %x, 0.0
  %result.1 = select i1 %finite, double %value, double %x
  %result.2 = select i1 %zero, double 0xFFF0000000000000, double %result.1
  %result = select i1 %negative, double 0x7FF8000000000000, double %result.2
  ret double %result
}

define internal double @apx.rt.log.f64(double %x) alwaysinline {
  %split = call { double, double } @apx.rt.split(double %x)
  %m = extractvalue { double, double } %split, 0
  %k = extractvalue { double, double } %split, 1
  ; With f = m - 1 and s = f / (2 + f): ln(m) = f - f^2 / 2 + s * (f^2 / 2 + z * poly). Only small parts get rounded.
  %f = fsub double %m, 1.0
  %t = fadd double %f, 2.0
  %s = fdiv double %f, %t
  %z = fmul double %s, %s
  %q6 = call double @llvm.fma.f64(double %z, double 0x3FC0C04595972AB8, double 0x3FC0FBE83C2CBCF3)
  %q5 = call double @llvm.fma.f64(double %z, double %q6, double 0x3FC3B1C360763B8A)
  %q4 = call double @llvm.fma.f64(double %z, double %q5, double 0x3FC745CF901605F7)
  %q3 = call double @llvm.fma.f64(double %z, double %q4, double 0x3FCC71C720160B47)
  %q2 = call double @llvm.fma.f64(double %z, double %q3, double 0x3FD2492492476C87)
  %q1 = call double @llvm.fma.f64(double %z, double %q2, double 0x3FD9999999999A38)
  %poly = call double @llvm.fma.f64(double %z, double %q1, double 0x3FE5555555555555)
  %f.half = fmul double %f, 0.5
  %square = fmul double %f, %f.half
  %inner = call double @llvm.fma.f64(double %z, double %poly, double %square)
  %k.low = fmul double %k, 0x3E9FDF473DE6AF28
  %small = call double @llvm.fma.f64(double %s, double %inner, double %k.low)
  %less = fsub double %square, %small
  %rest = fsub double %f, %less
  %value = call double @llvm.fma.f64(double %k, double 0x3FE62E4200000000, double %rest)
  %result = call double @apx.rt.ln.rules(double %x, double %value)
  ret double %result
}

; Good for `f32`. None of those are subnormal as a `double`.
define internal double @apx.rt.ln.short(double %x) alwaysinline {
  %split = call { double, double } @apx.rt.split.normal(double %x, double 0x4330000000000400)
  %m = extractvalue { double, double } %split, 0
  %k = extractvalue { double, double } %split, 1
  %f = fsub double %m, 1.0
  %t = fadd double %m, 1.0
  %s = fdiv double %f, %t
  %z = fmul double %s, %s
  %q3 = call double @llvm.fma.f64(double %z, double 0x3FC8C8CB725E2DB5, double 0x3FCC67AD18010D25)
  %q2 = call double @llvm.fma.f64(double %z, double %q3, double 0x3FD249323F5FE0A4)
  %q1 = call double @llvm.fma.f64(double %z, double %q2, double 0x3FD999998CAE671F)
  %poly = call double @llvm.fma.f64(double %z, double %q1, double 0x3FE5555555564EB7)
  %cube = fmul double %s, %z
  %s.twice = fadd double %s, %s
  %ln.m = call double @llvm.fma.f64(double %cube, double %poly, double %s.twice)
  %result = call double @llvm.fma.f64(double %k, double 0x3FE62E42FEFA39EF, double %ln.m)
  ret double %result
}

define internal float @apx.rt.log.f32(float %x.float) alwaysinline {
  %x = fpext float %x.float to double
  %short = call double @apx.rt.ln.short(double %x)
  %value = call double @apx.rt.ln.rules(double %x, double %short)
  %result = fptrunc double %value to float
  ret float %result
}

; x^y by the rules of the C standard. `usual` is |x|^y, which is only wrong if y = 0 or |x| = 1, and `ln` is the
; logarithm of |x|.
define internal double @apx.rt.pow.rules(double %x, double %y, double %ln, double %usual) alwaysinline {
  %size = call double @llvm.fabs.f64(double %x)
  %y.zero = fcmp oeq double %y, 0.0
  %is.one = fcmp oeq double %size, 1.0
  %y.number = fcmp ord double %y, 0.0
  %one = and i1 %is.one, %y.number
  %value = select i1 %one, double 1.0, double %usual
  ; -0 is negative here too.
  %x.bits = bitcast double %x to i64
  %negative = icmp slt i64 %x.bits, 0
  %y.half = fmul double %y, 0.5
  %y.floor = call double @llvm.floor.f64(double %y)
  %y.half.floor = call double @llvm.floor.f64(double %y.half)
  %part = fcmp one double %y.floor, %y
  %half.part = fcmp one double %y.half.floor, %y.half
  %below = fcmp olt double %x, 0.0
  %finite = fcmp olt double %ln, 0x7FF0000000000000
  %root.0 = and i1 %below, %finite
  %root = and i1 %root.0, %part
  %flip.0 = and i1 %negative, %half.part
  %whole = xor i1 %part, true
  %flip = and i1 %flip.0, %whole
  %value.minus = fneg double %value
  %signed = select i1 %flip, double %value.minus, double %value
  %result.0 = select i1 %root, double 0x7FF8000000000000, double %signed
  ; 1 to any power, and anything to the power of 0, also NaN.
  %x.one = fcmp oeq double %x, 1.0
  %always = or i1 %x.one, %y.zero
  %result = select i1 %always, double 1.0, double %result.0
  ret double %result
}

define internal double @apx.rt.pow.f64(double %x, double %y) alwaysinline {
  %size = call double @llvm.fabs.f64(double %x)
  %parts = call { double, double } @apx.rt.ln.wide(double %size)
  %ln.usual = extractvalue { double, double } %parts, 0
  %ln.low = extractvalue { double, double } %parts, 1
  %ln = call double @apx.rt.ln.rules(double %size, double %ln.usual)
  %p = fmul double %y, %ln
  %p.minus = fneg double %p
  %p.lost = call double @llvm.fma.f64(double %y, double %ln, double %p.minus)
  %p.low.all = call double @llvm.fma.f64(double %y, double %ln.low, double %p.lost)
  ; Without this, infinity minus infinity would make it NaN.
  %p.size = call double @llvm.fabs.f64(double %p)
  %usable = fcmp olt double %p.size, 800.0
  %p.low = select i1 %usable, double %p.low.all, double 0.0
  %usual = call double @apx.rt.exp.wide(double %p, double %p.low)
  %result = call double @apx.rt.pow.rules(double %x, double %y, double %ln, double %usual)
  ret double %result
}

define internal float @apx.rt.pow.f32(float %x.float, float %y.float) alwaysinline {
  %x = fpext float %x.float to double
  %y = fpext float %y.float to double
  %size = call double @llvm.fabs.f64(double %x)
  %ln.usual = call double @apx.rt.ln.short(double %size)
  %ln = call double @apx.rt.ln.rules(double %size, double %ln.usual)
  %p = fmul double %y, %ln
  %usual = call double @apx.rt.exp.short(double %p)
  %value = call double @apx.rt.pow.rules(double %x, double %y, double %ln, double %usual)
  %result = fptrunc double %value to float
  ret float %result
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

; The remainder of a division. Up to 2^51 times `y`, this is several times faster than the C library.
;
; The quotient may have been rounded up to the next whole number. `fma` makes no such error, so its result is then just
; below zero, and one more `y` makes it right.
define internal double @apx.rt.remainder(double %x, double %y) alwaysinline {
entry:
  %a = call double @llvm.fabs.f64(double %x)
  %b = call double @llvm.fabs.f64(double %y)
  %quotient = fdiv double %a, %b
  %times = call double @llvm.floor.f64(double %quotient)
  %minus = fneg double %times
  %rest = call double @llvm.fma.f64(double %minus, double %b, double %a)
  %more = fadd double %rest, %b
  %below = fcmp olt double %rest, 0.0
  %right = select i1 %below, double %more, double %rest
  ; Also covers an infinite `y`.
  %less = fcmp olt double %a, %b
  %size = select i1 %less, double %a, double %right
  %signed = call double @llvm.copysign.f64(double %size, double %x)
  %near = fcmp olt double %quotient, 0x4320000000000000
  br i1 %near, label %end, label %far, !prof !{!"branch_weights", i32 1000000, i32 1}
far:
  ; As in `apx.rt.unless.far`.
  %far.value = call double @apx.rt.far.remainder(double %x, double %y) "vector-function-abi-variant"="_ZGV_LLVM_M64vv_apx.rt.far.remainder(apx.rt.far.remainder.v64)"
  br label %end
end:
  %result = phi double [ %signed, %entry ], [ %far.value, %far ]
  ret double %result
}

define internal double @apx.rt.far.remainder(double %x, double %y) noinline memory(none) nounwind willreturn {
  %result = frem double %x, %y
  ret double %result
}

define internal <64 x double> @apx.rt.far.remainder.v64(<64 x double> %x, <64 x double> %y, <64 x i1> %mask) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %end ]
  %results = phi <64 x double> [ zeroinitializer, %entry ], [ %results.next, %end ]
  %on = extractelement <64 x i1> %mask, i64 %i
  br i1 %on, label %far, label %end
far:
  %x.one = extractelement <64 x double> %x, i64 %i
  %y.one = extractelement <64 x double> %y, i64 %i
  %value = call double @apx.rt.far.remainder(double %x.one, double %y.one)
  br label %end
end:
  %result = phi double [ 0.0, %loop ], [ %value, %far ]
  %results.next = insertelement <64 x double> %results, double %result, i64 %i
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, 64
  br i1 %more, label %loop, label %done
done:
  ret <64 x double> %results.next
}
