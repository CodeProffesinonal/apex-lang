//! End to end: runs the real compiler, clang, and the programs they produce. Needs clang and a CPU with AVX and FMA.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

const SAMPLE: &str = include_str!("../examples/particles.apx");

/// A path for this test's own files.
fn temp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn apex(name: &str, command: &str, src: &str, extra: &[&str]) -> Output {
    prepare(name, command, src).args(extra).output().unwrap()
}

fn prepare(name: &str, command: &str, src: &str) -> Command {
    let file = temp(&format!("{name}.apx"));
    std::fs::write(&file, src).unwrap();
    let mut apex = Command::new(env!("CARGO_BIN_EXE_apex"));
    apex.arg(command).arg(file);
    apex
}

/// The same program with and without a GPU. On a computer that has none, both run on the CPU.
fn on_gpu_and_cpu(name: &str, src: &str) -> [Output; 2] {
    let gpu = apex(name, "run", src, &[]);
    // NVIDIA's driver then reports that there is no GPU.
    [gpu, prepare(name, "run", src).env("CUDA_VISIBLE_DEVICES", "-1").output().unwrap()]
}

/// The C runtime writes `\r\n` on Windows.
fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).replace("\r\n", "\n")
}

/// Exit code of the program. Anything on stderr, such as a clang warning, is a failure.
#[track_caller]
fn run(name: &str, src: &str) -> i32 {
    let output = apex(name, "run", src, &[]);
    assert_eq!(stderr(&output), "");
    output.status.code().unwrap()
}

fn llvm(name: &str, src: &str) -> String {
    let output = apex(name, "emit-llvm", src, &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    String::from_utf8(output.stdout).unwrap()
}

/// One function's part of the IR or assembly.
fn function<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let text = &text[text.find(start).unwrap()..];
    &text[..text.find(end).unwrap()]
}

/// Runs `setup` in `main`, then expects every Apex expression in `checks` to be true.
#[track_caller]
fn all_true(name: &str, items: &str, setup: &str, checks: &[&str]) {
    let checked: String =
        checks.iter().enumerate().map(|(i, check)| format!("if !({check}) {{ return {}; }}\n", i + 1)).collect();
    let code = run(name, &format!("{items}\nfn main() -> i32 {{\n{setup}\n{checked}return 0;\n}}"));
    assert!(code == 0, "false: {}", checks.get(code as usize - 1).unwrap_or(&"(crashed)"));
}

#[test]
fn sample_program_builds_and_runs() {
    assert_eq!(run("sample", SAMPLE), 0);
    let exe = temp("sample_built.exe");
    let output = apex("sample_build", "build", SAMPLE, &["-o", exe.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(Command::new(exe).status().unwrap().code(), Some(0));
}

#[test]
fn sample_ir_has_the_promised_annotations() {
    let ir = llvm("sample_ir", SAMPLE);
    for (i, column) in ["x", "y", "vx", "vy"].iter().enumerate() {
        assert!(ir.contains(&format!("ptr noalias align 4 %particles.0.{column}")), "{ir}");
        assert!(
            ir.contains(&format!(
                "%swarm.0.{column} = call noalias align 64 ptr @apx.rt.alloc(i64 400000, i64 {})",
                i * 576
            )),
            "{ir}"
        );
    }
    assert!(ir.contains(r#"!1 = !{!"llvm.loop.vectorize.enable", i1 true}"#) && ir.contains("!2 = distinct !{!2, !1}"));
    assert!(function(&ir, "@apx.update_particles(", "\n}").contains(", !llvm.loop !2"));
    // Only the sum may be reordered, and only the multiplication feeding it may be fused with it.
    let flagged: Vec<_> = ir.lines().filter(|l| l.contains("reassoc") || l.contains("contract")).collect();
    let [mul, add] = flagged[..] else { panic!("{flagged:#?}") };
    assert!(mul.contains("= fmul contract float") && add.contains("= fadd reassoc contract float"), "{flagged:#?}");
}

#[test]
fn ordinary_loops_stay_exact_and_checked() {
    let ir = llvm("exact", &SAMPLE.replace("simd for", "for"));
    assert!(!ir.contains("reassoc") && !ir.contains("contract") && !ir.contains("!llvm.loop"), "{ir}");

    let ir = llvm(
        "checks",
        "struct P { x: f32 }
         fn checked(ps: &soa[P], n: usize) -> f32 { let mut t: f32 = 0.0; for i in 0..n { t += ps[i].x; } return t; }
         fn fast(ps: &soa[P], n: usize) -> f32 { let mut t: f32 = 0.0; simd for i in 0..n { t += sqrt(ps[i].x); } return t; }
         fn wide(x: f64) -> f64 { return sqrt(x); }",
    );
    assert!(function(&ir, "@apx.checked(", "\n}").contains("call void @apx.rt.fail"));
    let fast = function(&ir, "@apx.fast(", "\n}");
    assert!(!fast.contains("@apx.rt.fail") && fast.contains("call float @llvm.sqrt.f32"), "{fast}");
    assert!(fast.contains("ptr noalias readonly align 4 %ps.0.x"), "{fast}");
    assert!(ir.contains("call double @llvm.sqrt.f64"));
}

#[test]
fn loops_that_stay_in_range_need_no_checks() {
    let out = temp("asm_in_range.s");
    let src = "struct C { now: i32, next: i32 }
        fn step(c: &mut soa[C], w: usize, h: usize) {
            for y in 1..h - 1 { for x in 1..w - 1 {
                let at = y * w + x; let n = c[at - 1].now + c[at + 1].now;
                if n > 3 || n < 2 && c[at - w].now == 1 { c[at + w].next = n; }
            } }
        }";
    assert!(apex("asm_in_range", "emit-asm", src, &["-o", out.to_str().unwrap()]).status.success());
    let assembly = std::fs::read_to_string(out).unwrap();
    let step = function(&assembly, "\napx.step:", "-- End function");
    assert!(step.contains("%ymm") && step.contains("apx.rt.fail"), "{step}");

    // Everything before the mistake still happens, and only what really goes wrong is one.
    for (i, (body, printed, index)) in [
        ("for i in 0..9 { print(i); if i > 2 { ps[i * 2].x = 1; } }", "0 1 2 3 4 5", "10"),
        ("for i in 0..9 { if i > 0 { ps[i - 1].x = 1; } } for i in 0..9 { ps[8 - i].x += 1; } print(ps[0].x); ps[n].x = 1;", "2", "10"),
        ("let mut k: usize = 0; for i in 0..4 { print(k); ps[k].x = 1; k += 4; }", "0 4 8 12", "12"),
        ("let mut k: usize = 0; for i in 0..4 { let j = k + i; print(j); ps[j].x = 1; grow(&mut k); }", "0 8 16", "16"),
        // First and last are in range, but not what lies between them.
        ("for i in 0..3 { print(i); ps[i * 9223372036854775808].x = 1; }", "0 1", "9223372036854775808"),
        ("for i in 0..5 { let c = i as i32 * 1073741824; print(c); ps[c as usize].x = 1; }", "0 1073741824", "1073741824"),
        ("for i in -1 as i32..3 { print(i); ps[i as usize].x = 1; }", "-1", "18446744073709551615"),
        ("for i in 5..2 { ps[i * 100].x = 1; } for i in n..n { ps[i].x = 1; } print(n); ps[n].x = 1;", "10", "10"),
    ]
    .iter()
    .enumerate()
    {
        let src = format!(
            "struct P {{ x: i32 }} fn grow(k: &mut usize) {{ *k += 7; }}
             fn main() {{ let mut ps = soa[P; 10]; let mut n: usize = 9; n += 1; {body} }}"
        );
        let output = apex(&format!("in_range_{i}"), "run", &src, &[]);
        let lines = String::from_utf8_lossy(&output.stdout).split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!((lines.as_str(), output.status.code()), (*printed, Some(101)), "{body}");
        assert!(stderr(&output).contains(&format!("index {index} is out of range for length 10")), "{body}");
    }
}

#[test]
fn small_soas_need_no_allocation() {
    let src = "struct T { a: i32, b: f64 }
        fn scratch(k: usize) -> i32 {
            let mut sum = 0;
            for r in 0..3 { let mut t = soa[T; 8]; sum += t[k].a; t[k].a = 7; sum += t[k].a; }
            return sum;
        }
        fn large() -> i32 { let t = soa[T; 5000]; return t[9].a; }
        fn deep(n: i32) -> i32 { let mut t = soa[T; 8]; t[0].a = n; if n > 0 { t[0].a += deep(n - 1); } return t[0].a; }
        fn main() -> i32 { return scratch(3) + large() + deep(20); }";
    let ir = llvm("small_soas_ir", src);
    // Recursion would run out of stack.
    for (name, allocates) in [("scratch", false), ("large", true), ("deep", true)] {
        let f = function(&ir, &format!("@apx.{name}("), "\n}");
        assert_eq!(f.contains("@apx.rt.alloc"), allocates, "{f}");
    }
    // A new one is always empty.
    assert_eq!(run("small_soas", src), 21 + 210);
}

#[test]
fn simd_loops_become_vector_instructions() {
    let assembly = |name: &str, src: &str| {
        let out = temp(&format!("{name}.s"));
        let output = apex(name, "build", src, &["-o", out.to_str().unwrap()]);
        assert!(output.status.success() && stderr(&output).is_empty(), "{}", stderr(&output));
        function(&std::fs::read_to_string(out).unwrap(), "\napx.update_particles:", "-- End function").to_string()
    };
    let simd = assembly("asm_simd", SAMPLE);
    for instruction in ["vaddps", "vmulps", "vfmadd"] {
        assert!(simd.lines().any(|l| l.contains(instruction) && l.contains("%ymm")), "no {instruction} in\n{simd}");
    }
    let exact = assembly("asm_exact", &SAMPLE.replace("simd for", "for"));
    assert!(!exact.contains("vfmadd"), "{exact}");
}

#[test]
fn ordinary_loops_add_in_order() {
    let src = "struct P { x: f32, y: f64 }
        fn sums(ps: &soa[P], n: usize) {
            let mut s: f32 = 0.0; let mut t = 0.0; let mut u: f32 = 1.0;
            for i in 0..n { s += sqrt(ps[i].x) / (ps[i].x + 0.3); t += sqrt(ps[i].y) / (ps[i].y + 0.3); }
            for p in ps { u -= sqrt(p.x) * 0.7 + p.x; }
            print(s as f64, t, u as f64);
        }
        fn main() {
            let mut ps = soa[P; 10007];
            for i in 0..ps.len { ps[i].x = (i * 7919 % 1013) as f32 * 0.37; ps[i].y = (i * 7919 % 1013) as f64 * 0.37; }
            sums(&ps, 10007);
        }";
    let (mut s, mut t, mut u) = (0f32, 0f64, 1f32);
    for i in 0..10007 {
        let (x, y) = ((i * 7919 % 1013) as f32 * 0.37, (i * 7919 % 1013) as f64 * 0.37);
        s += x.sqrt() / (x + 0.3);
        t += y.sqrt() / (y + 0.3);
        u -= x.sqrt() * 0.7 + x;
    }
    let output = apex("sums_in_order", "run", src, &[]);
    let text = String::from_utf8(output.stdout).unwrap();
    let printed: Vec<f64> = text.split_whitespace().map(|n| n.parse().unwrap()).collect();
    // 15 digits are enough to tell any two `f32` apart.
    assert_eq!((printed[0] as f32, printed[2] as f32), (s, u));
    assert!((printed[1] - t).abs() <= t * 1e-15, "{} {t}", printed[1]);

    // The square roots and divisions are still done for several passes at once.
    let out = temp("asm_in_order.s");
    assert!(apex("asm_in_order", "emit-asm", src, &["-o", out.to_str().unwrap()]).status.success());
    let assembly = std::fs::read_to_string(out).unwrap();
    let sums = function(&assembly, "\napx.sums:", "-- End function");
    assert!(sums.contains("vdivps") && sums.contains("vdivpd") && sums.contains("%ymm"), "{sums}");
}

#[test]
fn math_in_loops_becomes_vector_instructions() {
    let out = temp("asm_math.s");
    let src = "struct P { x: f32, y: f64 }
        fn wave(x: f32) -> f32 { if x > 1.0 { return sin(x) * exp(-x); } return pow(x, 0.3) + ln(x) + cos(x); }
        fn inner(x: f32) -> f32 { return wave(x) * 2.0; }
        fn plain(x: f32) -> f32 { return sin(x); }
        fn ordinary(ps: &mut soa[P], n: usize) -> f64 {
            let mut sum = 0.0;
            for i in 0..n { ps[i].x = inner(ps[i].x); sum += exp(ps[i].y); }
            return sum;
        }
        fn chain(ps: &mut soa[P]) { for i in 1..ps.len { ps[i].x = sin(ps[i - 1].x) + pow(ps[i].x, 2.0); } }
        fn short(ps: &mut soa[P]) { simd for p in ps { p.x = inner(p.x); } }
        fn long(ps: &mut soa[P]) { simd for p in ps { p.y = sin(p.y) + cos(p.y) + exp(p.y) + ln(p.y) + pow(p.y, 0.3); } }
        fn convert(ps: &mut soa[P]) { for i in 0..ps.len { ps[i].x = (ps[i].y as i32) as f32 + i as f32 + ps[i].x % 0.7; } }";
    let output = apex("asm_math", "emit-asm", src, &["-o", out.to_str().unwrap()]);
    assert!(output.status.success() && stderr(&output).is_empty(), "{}", stderr(&output));
    let assembly = std::fs::read_to_string(out).unwrap();
    for name in ["short", "long", "ordinary"] {
        let f = function(&assembly, &format!("\napx.{name}:"), "-- End function");
        assert!(f.lines().any(|l| l.contains("vfmadd") && l.contains("pd") && l.contains("%ymm")), "{f}");
        // Only for angles above 2^40.
        let other = |l: &&str| l.contains("\tcall") && !l.contains("apx.rt.fa");
        assert!(!f.lines().any(|l| other(&l)), "{f}");
    }
    let f = function(&assembly, "\napx.convert:", "-- End function");
    assert!(f.contains("vcvttpd2dq\t%ymm") && f.contains("vcvtpd2ps\t%ymm") && !f.contains("fmod"), "{f}");
    // One number at a time is the C library's job, except for squares.
    for name in ["plain", "chain"] {
        let f = function(&assembly, &format!("\napx.{name}:"), "-- End function");
        assert!(f.contains("sinf") && !f.contains("vfmadd") && !f.contains("powf"), "{f}");
    }
}

#[test]
fn conversions_in_vectors_are_exact() {
    let src = "struct N { d: f64, f: f32, u: usize, di: i32, fi: i32, du: usize, fu: usize, uf: f32 }
        fn all(n: &mut N) {
            n.di = n.d as i32; n.fi = n.f as i32; n.du = n.d as usize; n.fu = n.f as usize; n.uf = n.u as f32;
        }
        fn main() {
            let mut a = soa[N; 4096]; let inf = 1.0 / (a.len as f64 - 4096.0);
            // Around every power of two, and what is not a number that fits.
            for i in 0..a.len {
                let mut d = 1.0; for k in 0..i / 32 { d *= 2.0; }
                let step = (i % 8) as f64 - 4.0; d += d * step * 2.220446049250313e-16 + step * 0.5;
                if i % 16 > 7 { d = -d; } if i > 4090 { d = inf; } if i > 4092 { d = -inf; } if i > 4094 { d = inf - inf; }
                a[i].d = d; a[i].f = d as f32; if i % 32 > 15 { a[i].f = (d * 0.99999994) as f32; }
                a[i].u = ((1 as usize) << i / 64) * (1 + 16777216 * (i % 2)) + i % 64 - 32;
            }
            let mut b = soa[N; 4096]; for i in 0..b.len { b[i] = a[i]; }
            simd for i in 0..a.len {
                a[i].di = a[i].d as i32; a[i].fi = a[i].f as i32; a[i].du = a[i].d as usize; a[i].fu = a[i].f as usize;
                a[i].uf = a[i].u as f32;
            }
            let mut wrong = 0;
            for i in 0..b.len {
                let mut n = b[i]; all(&mut n); let v = a[i];
                if v.di != n.di || v.fi != n.fi || v.du != n.du || v.fu != n.fu || v.uf != n.uf { wrong += 1; print(i, n.d, n.u); }
            }
            print(wrong, a[4095].di, a[4094].du, a[4091].fi, a[4091].fu);
        }";
    let output = apex("conversions", "run", src, &[]);
    let printed = String::from_utf8(output.stdout).unwrap();
    assert_eq!(printed.trim_end(), "0 0 0 2147483647 18446744073709551615");
}

#[test]
fn arithmetic() {
    all_true(
        "arithmetic",
        "struct V { x: f64, n: i32 }",
        // Read back from memory filled in a loop, so clang cannot work the answers out in advance.
        "let mut vs = soa[V; 100];
         for i in 0..vs.len { vs[i].x = i as f64 * 0.5; vs[i].n = i as i32 - 50; }
         let one = vs[51].n; let minus = vs[49].n; let seven = vs[57].n; let zero = vs[0].x; let x = vs[11].x;
         let big = minus as usize; let max = 2147483647;",
        &[
            "seven / 2 == 3 && -seven / 2 == -3 && -seven % 3 == -1 && seven % -3 == 1",
            "max + one == -2147483648",
            "one << 33 == 2 && one << 4 == 16 && -8 >> one == -4 && big >> 63 == 1",
            "seven & 3 == 3 && seven | 8 == 15 && seven ^ 1 == 6 && !seven == -8",
            "big == 18446744073709551615 && big > 1 && big / 2 == 9223372036854775807 && big % 10 == 5",
            "minus < one && minus <= minus && one > minus && one >= one && one != minus",
            "x == 5.5 && x % 2.0 == 1.5 && x / 2.0 == 2.75 && -x < zero",
            "0.1 * (x - 2.5) == 0.30000000000000004 && 0.1 * (x - 2.5) != 0.3",
            "(x + 0.49) as i32 == 5 && (-x) as i32 == -5 && (x * 1e30) as i32 == max && (x * -1e30) as i64 < -9e18 as i64",
            "(zero / zero) as i32 == 0 && zero / zero != zero / zero && (-x) as usize == 0",
            "minus as i64 == -1 && big as i32 == -1 && seven as f32 == 7.0 && big as f64 > 1.8e19 && true as i32 == one",
            "x as f32 as f64 == x && (0.1 as f32) as f64 != 0.1 && 1e300 > x && 1.5e-7 < x",
            "sqrt(x + 30.75) > 6.02 && sqrt(x * 0.0 + 16.0) == 4.0 && sqrt(-x) != sqrt(-x)",
            "(true ^ (one == 1)) == false && !(one == 2) && ((one == 1) | (one == 2))",
        ],
    );
}

#[test]
fn control_flow() {
    all_true(
        "control_flow",
        "fn bump(n: &mut i32) -> bool { *n += 1; return true; }
         fn fib(n: i32) -> i32 { if n < 2 { return n; } return fib(n - 1) + fib(n - 2); }
         fn sign(n: i32) -> i32 { if n < 0 { return -1; } else if n == 0 { return 0; } else { return 1; } }
         fn find(limit: i32) -> i32 { let mut i = 0; while true { if i * i > limit { return i; } i += 1; } return -1; }",
        "let mut skipped = 0; let a = false && bump(&mut skipped); let b = true || bump(&mut skipped);
         let mut ran = 0; let c = true && bump(&mut ran); let d = false || bump(&mut ran);
         let mut odd = 0; for i in 0..10 { if i % 2 == 0 { continue; } if i > 7 { break; } odd += i as i32; }
         let mut none = 0; for i in 5..3 { none += 1; }
         let mut below = 0; for i in -3 as i32..3 { below += i; }
         let mut end = 3; let mut times = 0; for i in 0..end { end = 100; times += 1; }
         let mut nested = 0; for i in 0..4 { for j in 0..4 { if j == i { break; } nested += 1; } }",
        &[
            "!a && b && skipped == 0",
            "c && d && ran == 2",
            "odd == 1 + 3 + 5 + 7",
            "none == 0 && below == -3 && times == 3 && nested == 6",
            "fib(20) == 6765 && find(99) == 10",
            "sign(-5) == -1 && sign(0) == 0 && sign(5) == 1",
        ],
    );
}

#[test]
fn structs_and_memory() {
    all_true(
        "structs_and_memory",
        "struct P { id: i32, on: bool, x: f64 } struct Pair { a: P, b: P }
         fn make(id: i32) -> P { return P { x: id as f64, id: id, on: id > 1 }; }
         fn swap(p: &mut Pair) { let a = p.a; p.a = p.b; p.b = a; }
         fn fill(ps: &mut soa[P], from: i32) { for i in 0..ps.len { ps[i] = make(from + i as i32); } }
         fn add(ps: &mut soa[P]) { for p in ps { p.x += 0.5; p.on = !p.on; } }
         fn total(ps: &soa[P]) -> f64 { let mut t = 0.0; for p in ps { t += p.x; } return t; }
         fn set(x: &mut f64, flag: &mut bool) { *x = 9.0; *flag = true; }",
        "let mut fresh = soa[P; 3]; let mut ps = soa[P; 5]; fill(&mut ps, 0); add(&mut ps);
         let mut copy = ps[2]; copy.id = 77;
         let mut pair = Pair { a: make(1), b: make(2) }; swap(&mut pair);
         let before = pair; pair.a.x = 50.0;
         let mut on = false; let mut value = 0.0; set(&mut value, &mut on);
         if true { let r = &mut ps[4].x; *r *= 2.0; }
         let view = &ps; let inner = &pair.b;",
        &[
            "fresh[0].id == 0 && !fresh[1].on && fresh[2].x == 0.0 && fresh.len == 3",
            "ps[0].on && ps[1].on && !ps[2].on && ps[3].x == 3.5 && view[4].x == 9.0 && view.len == 5",
            "copy.id == 77 && ps[2].id == 2 && copy.x == 2.5 && !copy.on",
            "pair.a.id == 2 && pair.b.id == 1 && before.a.x == 2.0 && pair.a.x == 50.0",
            "inner.id == 1 && (*inner).x == 1.0 && !inner.on && before.a.on",
            "make(7).x == 7.0 && make(7).on && (P { id: 3, on: false, x: 0.0 }).id == 3",
            "on && value == 9.0",
            "total(view) == 0.5 + 1.5 + 2.5 + 3.5 + 9.0",
        ],
    );
}

#[test]
fn simd_loops_compute_the_right_answers() {
    // Whole numbers add up exactly in any order. 1003 is not a multiple of any vector width.
    all_true(
        "simd_answers",
        "struct P { x: f32, n: i32, on: bool }
         fn half(x: f32) -> f32 { if x < 0.0 { return 0.0; } return twice(x) * 0.25; }
         fn twice(x: f32) -> f32 { return x + x; }",
        "let mut ps = soa[P; 1003]; let mut out = soa[P; 1003];
         simd for i in 0..ps.len { ps[i].x = i as f32; ps[i].n = i as i32; ps[i].on = i > 500; }
         let mut sum: f32 = 0.0; let mut down: f32 = 0.0; let mut count = 0; let mut some: f32 = 0.0; let mut product = 1;
         simd for p in ps { sum += p.x; down -= p.x * 1.0; count += p.n; product *= 1 - 2 * (p.n & 1); }
         simd for p in &ps { if p.on && p.x < 600.0 { some += p.x; } else { some -= 1.0; } }
         simd for i in 0..out.len { out[i].x = half(ps[i].x) + sqrt(ps[i].x * ps[i].x); out[i].on = !ps[i].on; }
         let mut wrong = 0; for i in 0..out.len { if out[i].x != i as f32 * 1.5 || out[i].on != (i <= 500) { wrong += 1; } }",
        &[
            "sum == 502503.0 && down == -502503.0 && count == 502503",
            "product == -1",
            "some == 54450.0 - 904.0",
            "wrong == 0",
        ],
    );
}

#[test]
fn n_body_with_sqrt() {
    // Two equal masses at distance 2 pull each other with 1 / 2^2, so nothing moves the centre of mass.
    all_true(
        "n_body",
        "struct Body { x: f32, vx: f32, mass: f32 }
         fn step(bodies: &mut soa[Body], dt: f32) {
             for i in 0..bodies.len {
                 let at = bodies[i].x;
                 let mut ax: f32 = 0.0;
                 simd for b in &bodies {
                     let dx = b.x - at;
                     let d2 = dx * dx + 0.000001;
                     ax += b.mass * dx / (d2 * sqrt(d2));
                 }
                 bodies[i].vx += ax * dt;
             }
             simd for b in bodies { b.x += b.vx * dt; }
         }",
        "let mut bodies = soa[Body; 2];
         bodies[0] = Body { x: -1.0, vx: 0.0, mass: 1.0 }; bodies[1] = Body { x: 1.0, vx: 0.0, mass: 1.0 };
         step(&mut bodies, 0.5); let v = bodies[0].vx;",
        &["v > 0.12499 && v < 0.12501", "bodies[1].vx == -v", "bodies[0].x == -1.0 + v * 0.5"],
    );
}

#[test]
fn buffers_are_freed_on_every_path() {
    let src = "struct P { x: f64 }
        fn early(i: usize) -> f64 {
            let mut a = soa[P; 1000];
            a[1].x = 1.0;
            for j in 0..3 {
                let b = soa[P; 1000];
                if j == 0 { continue; }
                if i % 2 == 0 { break; }
                if j == 2 { return a[1].x; }
            }
            return a[1].x;
        }
        fn main() -> i32 { let mut t = 0.0; for i in 0..5000 { t += early(i); } return (t == 5000.0) as i32; }";
    // Counted, not run until memory is gone: a real leak would then take the whole PC down with it.
    let ir = llvm("freed_ir", src);
    let freed: Vec<_> = function(&ir, "@apx.early(", "\n}")
        .lines()
        .filter_map(|l| l.trim().strip_prefix("call void @apx.rt.free(ptr %")?.split('.').next())
        .collect();
    // `continue`, `break`, the inner `return`, the end of the loop body, the last `return`.
    assert_eq!(freed, ["b", "b", "b", "a", "b", "a"]);
    // Freeing something twice would crash here.
    assert_eq!(run("freed", src), 1);
}

#[test]
fn runtime_errors_stop_the_program() {
    let fails = |name: &str, body: &str, message: &str, at: &str| {
        let src = format!(
            "struct P {{ x: i32 }}\nfn main() {{\nlet mut ps = soa[P; 4]; let mut n: usize = 4;\n{body}\nps[0].x = 7; }}"
        );
        let output = apex(name, "run", &src, &[]);
        let text = stderr(&output);
        assert_eq!(output.status.code(), Some(101), "{body}\n{text}");
        assert!(text.starts_with(&format!("error: {message}\n --> ")), "{text}");
        assert!(text.trim_end().ends_with(&format!("{name}.apx:{at}")), "{text}");
    };
    fails("oob_write", "ps[n].x = 1;", "index 4 is out of range for length 4", "4:4");
    fails(
        "oob 100%s read",
        "n -= 5; let x = ps[n].x;",
        "index 18446744073709551615 is out of range for length 4",
        "4:20",
    );
    fails("oob_element", "let p = ps[n + 1];", "index 5 is out of range for length 4", "4:12");
    fails("oob_borrow", "if true { let r = &mut ps[n].x; }", "index 4 is out of range for length 4", "4:27");
    fails("div_zero", "ps[0].x /= ps[1].x;", "division by zero", "4:12");
    fails(
        "div_overflow",
        "ps[1].x = -2147483648; ps[2].x = ps[1].x % -1;",
        "the result of this division does not fit",
        "4:34",
    );

    let output = apex("oom", "run", "struct P { x: f64 } fn main() { let ps = soa[P; 1 << 48]; ps[1]; }", &[]);
    assert_eq!((output.status.code(), stderr(&output).trim()), (Some(101), "error: out of memory"));
}

#[test]
fn names_never_collide_with_generated_ones() {
    all_true(
        "names",
        "struct t1 { x: i32, len: i32 } struct main { alloc: t1 }
         fn alloc(free: i32) -> i32 { return free + 1; } fn free(t2: i32) -> i32 { return alloc(t2); }
         fn fail() -> i32 { return 3; } fn malloc() -> i32 { return 4; } fn exit(entry: i32) -> i32 { return entry; }
         fn count(len: &soa[t1]) -> i32 { let mut n = 0; for x in len { n += x.len; } return n; }",
        "let mut len = soa[t1; 2]; len[1].len = 5; let len2 = len.len;
         let x = 1; let y = x; let x = 2; let m = main { alloc: t1 { x: 8, len: 9 } };",
        &[
            "free(1) == 2 && fail() == 3 && malloc() == 4 && exit(5) == 5",
            "count(&len) == 5 && len2 == 2 && x == 2 && y == 1 && m.alloc.len == 9",
        ],
    );
}

#[test]
fn print_writes_numbers() {
    let src = "struct P { x: f32 } fn main() { let mut ps = soa[P; 2]; ps[1].x = 0.1; let big: usize = 18446744073709551615;
        print(-5); print(-5000000000 as i64); print(big); print(ps[1].x); print(0.1); print(1.0 / 3.0); print(1e300); }";
    let output = apex("print", "run", src, &[]);
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines, ["-5", "-5000000000", "18446744073709551615", "0.1", "0.1", "0.333333333333333", "1e+300"]);
}

/// What `%.7g` or `%.15g` writes in C.
fn general(x: f64, precision: usize) -> String {
    let trim = |text: &str| match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => text.to_string(),
    };
    let text = format!("{x:.*e}", precision - 1);
    let Some((digits, power)) = text.split_once('e') else { return text };
    match power.parse::<i32>().unwrap() {
        power if power < -4 || power >= precision as i32 => {
            format!("{}e{}{:02}", trim(digits), if power < 0 { '-' } else { '+' }, power.abs())
        }
        power => trim(&format!("{x:.*}", (precision as i32 - 1 - power) as usize)),
    }
}

#[test]
fn print_writes_numbers_like_c() {
    let src = "fn show(x: f64) { print(x, -x, x as f32); }
        fn main() {
            let mut x = 1e-310;
            while x < 1e300 { show(x); x *= 1.0371; }
            for i in 0..4000 { show(i as f64 * 0.125 + 1234567.0); show(i as f64 / 1000.0); }
            let mut n: usize = 1;
            for i in 0..64 { print(n, n - 1, n as i64, -(n as i64), n as i32); n *= 2; }
            n = 1;
            for i in 0..20 { print(n, n - 1, n as i64, -(n as i64), n as i32); n *= 10; }
        }";
    let mut expected = String::new();
    let mut show = |x: f64| {
        expected += &format!("{} {} {}\n", general(x, 15), general(-x, 15), general(x as f32 as f64, 7));
    };
    let mut x = 1e-310;
    while x < 1e300 {
        show(x);
        x *= 1.0371;
    }
    for i in 0..4000 {
        show(i as f64 * 0.125 + 1234567.0);
        show(i as f64 / 1000.0);
    }
    for n in (0..64).map(|i| 1u64 << i).chain((0..20).map(|i| 10u64.pow(i))) {
        expected += &format!("{n} {} {} {} {}\n", n - 1, n as i64, (n as i64).wrapping_neg(), n as i32);
    }
    let text = printed(&apex("print_like_c", "run", src, &[]));
    for (line, expected) in text.lines().zip(expected.lines()) {
        assert_eq!(line, expected);
    }
    assert_eq!(text.len(), expected.len());
}

#[test]
fn print_writes_text_of_any_length() {
    // More than the buffer holds, exactly as much, one less, and what fills it up bit by bit.
    for len in [70000, 65536, 65535, 1000] {
        let long = "x".repeat(len);
        let src = format!("fn main() {{ for i in 0..200 {{ print(i, \"{long}\", 0.5); print(\"\"); }} }}");
        let expected: String = (0..200).map(|i| format!("{i} {long} 0.5\n\n")).collect();
        assert!(printed(&apex(&format!("print_long_{len}"), "run", &src, &[])) == expected, "{len}");
    }
}

/// What a program prints, with `\n` at the end of each line on all systems.
#[track_caller]
fn printed(output: &Output) -> String {
    assert!(output.status.success() && stderr(output).is_empty(), "{}", stderr(output));
    String::from_utf8(output.stdout.clone()).unwrap().replace("\r\n", "\n")
}

#[test]
fn hello_example() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/hello.apx");
    let output = Command::new(env!("CARGO_BIN_EXE_apex")).args(["run", path]).output().unwrap();
    assert_eq!(printed(&output), "Hello, World!\n");
}

#[test]
fn print_writes_text() {
    let src = r#"struct Unit { name: str, size: f64, metric: bool }
        struct Outer { unit: Unit, label: str }
        comptime let TITLE = "50% %s %d";
        comptime let METER = Unit { name: "metre", size: 1.0, metric: true };
        comptime fn pick(n: i32) -> str { if n > 2 { return "many"; } return "few"; }
        fn change(s: &mut str) { *s = "changed"; }
        fn show(u: &Unit) { print(u.name, u.size, u.metric); }
        fn main() {
            let energy = 1.5;
            print("energy =", energy); print("result:", 42, true); print(false, "last"); print("");
            print("tab\tnew\nline \"quoted\" back\\slash", "// no comment");
            print("zwölf € 🚀"); print(TITLE, METER.name, comptime { let s = "block"; s });
            for n in 2..4 { print(pick(n as i32)); }
            let mut s = "before"; let old = s; change(&mut s); print(old, s);
            let mut o = Outer { unit: METER, label: "label" }; o.unit.name = "yard"; show(&o.unit); show(&METER);
            let copy = o; print(copy.unit.name, copy.label);
            parallel for i in 0..64 { if i == 40 { print("thread", i, s, o.label); } }
        }"#;
    let expected = "energy = 1.5\nresult: 42 true\nfalse last\n\ntab\tnew\nline \"quoted\" back\\slash // no comment
zwölf € 🚀\n50% %s %d metre block\nfew\nmany\nbefore changed\nyard 1 true\nmetre 1 true\nyard label
thread 40 changed label\n";
    assert_eq!(printed(&apex("text", "run", src, &[])), expected);
}

#[test]
fn equal_strings_share_one_constant() {
    let ir = llvm(
        "text_ir",
        r#"struct S { s: str } comptime let C = S { s: "same" }; fn borrow(s: &S) { print(s.s); }
           fn f() { print("same", 1); print("same"); print("say \"hi\"\n"); borrow(&C); } fn g() -> str { return "same"; }"#,
    );
    // Windows ends lines with two characters.
    let ir = ir.replace(r#"[11 x i8] c"say \22hi\22\0D\0A"#, r#"[10 x i8] c"say \22hi\22\0A"#);
    let constants: Vec<_> = ir.lines().filter(|l| l.starts_with("@apx.string.")).collect();
    assert_eq!(
        constants,
        [
            r#"@apx.string.0 = private unnamed_addr constant [5 x i8] c"same\00""#,
            r#"@apx.string.1 = private unnamed_addr constant [10 x i8] c"say \22hi\22\0A\00""#,
        ]
    );
    assert!(ir.contains("%S { ptr @apx.string.0 }"), "{ir}");
    // Known while compiling, so there is no call left.
    let ir = llvm("text_known", r#"comptime fn same(s: str) -> str { return s; } fn f() { print(same("a")); }"#);
    assert!(!ir.contains("call ptr @apx.same("), "{ir}");
    // Only for text that a console could misread.
    assert!(!ir.contains("call void @apx.os.utf8()"));
    assert!(llvm("text_utf8", r#"fn main() { print("é"); }"#).contains("call void @apx.os.utf8()"));
}

#[test]
fn text_around_gpu_loops() {
    // The GPU's module gets neither the text nor the constant with some in it.
    let src = r#"struct P { x: i64 } struct Unit { name: str, size: i64 }
        comptime let NAME = "name"; comptime let UNIT = Unit { name: "unit", size: 3 };
        fn show(u: &Unit) { print(u.name, u.size); }
        fn main() {
            let mut ps = soa[P; 1000]; let u = Unit { name: "local", size: 2 }; let mut t: i64 = 0;
            print("before", NAME);
            gpu for i in 0..ps.len { ps[i].x = i as i64 * u.size * UNIT.size; t += ps[i].x; }
            show(&UNIT); show(&u); let r = &NAME; print("after", t, ps[999].x, *r);
        }"#;
    for output in on_gpu_and_cpu("text_gpu", src) {
        assert_eq!(printed(&output), "before name\nunit 3\nlocal 2\nafter 2997000 5994 name\n");
    }
}

#[test]
fn errors_in_strings_point_at_the_exact_place() {
    let output = apex("text_errors", "check", "fn main() {\n    print(\"a\\qb\", 1);\n    print(\"open);\n}\n", &[]);
    let text = stderr(&output);
    assert_eq!(output.status.code(), Some(1));
    for expected in [
        ":2:13\n  |\n2 |     print(\"a\\qb\", 1);\n  |             ^^\n",
        ":3:11\n  |\n3 |     print(\"open);\n  |           ^^^^^^^\n",
    ] {
        assert!(text.contains(expected), "{text}");
    }
    assert_eq!(text.matches("error: ").count(), 2, "{text}");
}

#[test]
fn print_writes_whole_lines() {
    let src = "fn main() { let n: usize = 3; print(n, true, 1 == 2, -0.5, 0.1 as f32); parallel for i in 0..500 { print(i, i); } }";
    let output = apex("print_lines", "run", src, &[]);
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("3 true false -0.5 0.1"));
    let mut rest: Vec<usize> =
        lines.map(|l| l.split_once(' ').filter(|(a, b)| a == b).unwrap().0.parse().unwrap()).collect();
    rest.sort();
    assert_eq!(rest, (0..500).collect::<Vec<_>>());
}

#[test]
fn math_functions() {
    all_true(
        "math",
        "struct V { x: f64, y: f32, n: i32 }",
        "let mut vs = soa[V; 100];
         for i in 0..vs.len { vs[i].x = i as f64 * 0.5; vs[i].y = i as f32 * -0.5; vs[i].n = i as i32 - 50; }
         let x = vs[5].x; let y = vs[5].y; let n = vs[43].n; let zero = vs[0].x; let big = 5 as usize;
         let tiny = 1.0 / 134217728.0;
         let mut most: f32 = 0.0; for v in &vs { most = max(most, abs(v.y)); }
         simd for v in vs { v.y = min(floor(v.y), -2.0) + fma(v.y, 2.0, 1.0); }",
        &[
            "abs(-x) == 2.5 && abs(y) == 2.5 && abs(n) == 7 && abs(big) == 5 && abs(-2147483648 + n + 7) == -2147483648",
            "floor(x) == 2.0 && ceil(x) == 3.0 && floor(y) == -3.0 && ceil(y) == -2.0",
            "min(x, 2.0) == 2.0 && max(x, 2.0) == 2.5 && min(n, -8) == -8 && max(n, 3) == 3 && max(big - 6, 1) == big - 6",
            "min(zero / zero, x) == 2.5 && max(x, zero / zero) == 2.5",
            "fma(1.0 + tiny, 1.0 - tiny, -1.0 + zero) == -(tiny * tiny) && (1.0 + tiny) * (1.0 - tiny) - 1.0 + zero == 0.0",
            "abs(sin(x) - 0.5984721441039564) < 1e-15 && abs(cos(x) + 0.8011436155469337) < 1e-15",
            "abs(exp(x) - 12.182493960703473) < 1e-14 && abs(ln(x) - 0.9162907318741551) < 1e-15",
            "pow(x, 2.0) == 6.25 && abs(pow(x, 0.5) - sqrt(x)) < 1e-15 && abs(exp(ln(abs(y))) - 2.5) < 0.000001",
            "most == 49.5 && vs[1].y == -2.0 && vs[9].y == -5.0 - 8.0",
        ],
    );
}

#[test]
fn compile_time_results_match_run_time() {
    // `mix` runs once inside the compiler and once in the program, with inputs that clang cannot see through.
    let items = "struct P { n: i32, x: f32, d: f64, on: bool, u: usize } struct Pair { a: P, b: P }
         comptime let N: usize = 1 << 4;
         comptime fn mix(seed: i32) -> P {
             let mut t = soa[P; N]; let mut state = seed; let mut h: usize = 14695981039346656037;
             for p in t {
                 state = state * 1103515245 + 12345;
                 p.n = (state >> 7) ^ (state << 33); p.x = state as f32 / 65536.0; p.d = p.x as f64 / 3.0;
                 p.on = state % 3 == 0 || p.x < 0.0 && !(state / 5 > 7); p.u = state as usize % 1000;
             }
             let mut out = P { n: 0, x: 0.0, d: 0.0, on: false, u: 0 };
             for i in 0..t.len {
                 if i == 5 { continue; } if i == 14 { break; }
                 let me = t[i]; let r = &mut out;
                 r.n += min(me.n, 1000) - (-me.n) / 7; r.x += sqrt(abs(me.x)) * 0.1; r.d -= me.d * 1.1 + fma(me.d, 0.1, 1.0);
                 r.d += sin(me.d) + pow(abs(me.d), 0.3) + floor(me.d) + (me.x * 0.7) as f64; r.on = r.on ^ me.on;
                 h = (h ^ (me.d * 1e3) as usize ^ me.u) * 1099511628211;
             }
             simd for q in &t { out.x = out.x; }
             out.u = h; swap(&mut out.n, &mut t[3].n);
             let mut pair = Pair { a: out, b: t[3] }; pair.b.n = pair.a.n + fib(12);
             return if_true(pair.b.n > 0, pair);
         }
         comptime fn swap(a: &mut i32, b: &mut i32) { let c = *a; *a = *b; *b = c; }
         comptime fn fib(n: i32) -> i32 { if n < 2 { return n; } return fib(n - 1) + fib(n - 2); }
         comptime fn if_true(which: bool, p: Pair) -> P { if which { return p.a; } let mut a = p.a; a.n = -p.b.n; return a; }
         comptime let ONE = mix(1); comptime let TWO = mix(-77);
         comptime fn table() -> soa[P; N] { let mut t = soa[P; N]; for i in 0..N { t[i] = P { n: i as i32 * 3, x: 0.1, d: 0.1, on: i % 2 == 1, u: i }; } return t; }
         comptime let TABLE = table(); comptime let NOWHERE = 0.0 / 0.0; comptime let FAR: f32 = -1.0 / 0.0;
         fn sum(ps: &soa[P]) -> i32 { let mut t = 0; simd for p in ps { t += p.n; } return t; }"
        // Reduction variables cannot be read, so a `simd for` that only reads is enough here.
        .replace("simd for q in &t { out.x = out.x; }", "let mut s = 0; simd for q in &t { s += q.n; } out.n += s;");
    all_true(
        "comptime",
        &items,
        "let mut seeds = soa[P; 2]; seeds[0].n = 1; seeds[1].n = -77;
         let one = mix(seeds[0].n); let two = mix(seeds[1].n); let at = N - 1; let view = &TABLE;",
        &[
            "one.n == ONE.n && one.on == ONE.on && one.u == ONE.u",
            "one.x == ONE.x && one.d == ONE.d",
            "two.n == TWO.n && two.on == TWO.on && two.u == TWO.u",
            "two.x == TWO.x && two.d == TWO.d && ONE.d != TWO.d && ONE.u != TWO.u",
            "TABLE.len == 16 && TABLE[at].n == 45 && TABLE[at].on && !TABLE[0].on && TABLE[2].d == 0.1 && view[3].u == 3",
            "TABLE[1].x == 0.1 && sum(&TABLE) == 360 && sum(view) == 360",
            "NOWHERE != NOWHERE && FAR < -3e38 && FAR == FAR",
        ],
    );
    // Finished at compile time means no code is left to run.
    let ir = llvm(
        "comptime_ir",
        "struct P { x: f32 } comptime let T = t(); comptime fn t() -> soa[P; 2] { let mut t = soa[P; 2]; t[1].x = 0.5; return t; }",
    );
    assert!(
        ir.contains("@apx.constant.0.T.x = internal constant [2 x float] [float 0.0, float 0.5], align 64"),
        "{ir}"
    );
    assert!(!ir.contains("@apx.t("), "{ir}");

    let endless = "comptime let N = f(0); comptime fn f(n: i32) -> i32 { return f(n + 1); }";
    assert!(stderr(&apex("comptime_deep", "check", endless, &[])).contains("nested more than 1000 deep"));
}

#[test]
fn parallel_loops_compute_the_right_answers() {
    all_true(
        "parallel",
        "struct P { x: f32, n: i32, on: bool }
         // Every pass has to run exactly once, whatever the length and the start of the range.
         fn once(ps: &mut soa[P], from: usize, to: usize) -> bool {
             for p in ps { p.n = 0; }
             let mut count = 0; let mut sum: usize = 0; let mut left = 0;
             parallel for i in from..to { ps[i].n += 1; count += 1; sum += i; left -= 1; }
             let mut want = 0; let mut expected: usize = 0;
             for i in 0..ps.len {
                 let inside = i >= from && i < to;
                 if inside { want += 1; expected += i; }
                 if ps[i].n != inside as i32 { return false; }
             }
             return count == want && sum == expected && left == -want;
         }
         fn all_lengths(ps: &mut soa[P]) -> bool {
             for n in 0..200 { if !once(ps, 0, n) || !once(ps, 7, n) { return false; } }
             for n in 1000..1100 { if !once(ps, 0, n) || !once(ps, 3, n) { return false; } }
             return once(ps, 0, ps.len) && once(ps, 1, ps.len) && once(ps, 50, 20);
         }
         fn inner(from: i32) -> i32 { let mut t = 0; parallel for i in from..100 { t += i; } return t; }
         fn dot(a: &soa[P], b: &soa[P], scale: &f32) -> f32 {
             let mut t: f32 = 0.0; parallel simd for i in 0..a.len { t += a[i].x * b[i].x * *scale; } return t;
         }",
        "let mut ps = soa[P; 5003]; let lengths = all_lengths(&mut ps);
         let scale: f32 = 2.0; let pair = P { x: 3.0, n: 4, on: true }; let view = &scale;
         parallel simd for i in 0..ps.len { ps[i].x = i as f32 * scale; ps[i].n = i as i32 + pair.n; ps[i].on = pair.on; }
         let mut sum: f32 = 1.0; let mut n = 5; let mut product = 1; let mut on = 0;
         parallel simd for p in &ps { sum += p.x * 0.5; n -= p.n; on += p.on as i32; }
         parallel for i in 0..20 { product *= -1 + 3 * (i == 3) as i32; }
         let mut nested = 0; parallel for i in 0..100 { nested += inner(-3 as i32); }
         let mut skipped = 0; parallel for i in 0..300 { if i % 3 == 0 { continue; } skipped += 1; }
         let mut own = 0.0; parallel for i in 0..70 { let mut t = soa[P; 9]; t[i % 9].x = 1.0; for p in &t { own += p.x as f64; } }
         let mut unit = soa[P; 1000]; for p in unit { p.x = 1.0; } let twice = dot(&unit, &unit, &scale) + *view;
         let mut zero = -0.0; parallel for i in 0..10 { zero += -0.0; }
         let mut outer = 0; for p in &ps { if p.n > 14 { break; } parallel for i in 0..3 { outer += p.n; } }",
        &[
            "lengths",
            "sum == 12512504.0 && on == 5003",
            "n == 5 - 12512503 - 4 * 5003",
            "product == 2 * -1",
            "nested == 100 * (4950 - 6) && inner(100) == 0 && inner(200) == 0",
            "skipped == 200 && own == 70.0",
            "twice == 2002.0",
            "1.0 / zero < 0.0",
            "outer == 3 * (4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14)",
        ],
    );
}

#[test]
fn long_parallel_loops_also_get_the_slow_cores() {
    // Long loops call the slow cores in. Short ones in between make them arrive when there is nothing left to do.
    all_true(
        "long_loops",
        "struct P { n: usize }
         fn work(seed: usize) -> usize { let mut x = seed; for j in 0..3000 { x = (x * 31 + j) % 1000003; } return x; }",
        "let mut ps = soa[P; 2000]; let mut total: usize = 0; let mut short: usize = 0;
         for round in 0..30 {
             parallel for i in 0..ps.len { let x = work(i + round); ps[i].n += x; total += x; }
             for i in 0..20 { parallel for j in 0..100 { short += j; } }
         }
         let mut want: usize = 0; let mut stored: usize = 0;
         parallel for i in 0..30 { for j in 0..ps.len { want += work(i + j); } }
         for p in &ps { stored += p.n; }",
        &["total == want && stored == want && want > 1000000", "short == 30 * 20 * 4950"],
    );
    let ir = llvm("long_loops_ir", "fn main() { parallel for i in 0..9 { } }");
    assert!(ir.contains("call void @apx.rt.start(ptr @apx.rt.slow_worker, i64 0, i64 %slow)"));
}

#[test]
fn parallel_loops_around_others_are_cut_finer() {
    let src = "struct P { n: usize } struct S { n: usize }
        fn main() -> i32 {
            let mut sizes = soa[S; 9]; let mut wrong = 0;
            for i in 0..8 { sizes[i].n = 1 << i * 2; } sizes[7].n = 1023; sizes[8].n = 5000;
            for k in 0..sizes.len {
                let n = sizes[k].n; let mut ps = soa[P; 5000]; let mut total: usize = 0;
                parallel for i in 0..n { for r in 0..3 { ps[i].n += i + r; total += 1; } }
                if total != n * 3 { wrong += 1; }
                for i in 0..ps.len { if ps[i].n != once(i, n) * (i * 3 + 3) { wrong += 1; } }
            }
            return wrong;
        }
        fn once(i: usize, n: usize) -> usize { if i < n { return 1; } return 0; }";
    assert_eq!(run("finer", src), 0);
    assert!(llvm("finer_ir", src).contains(", i64 256, i64 64\n"));
}

#[test]
fn loops_inside_simd_loops_run_in_batches() {
    // Around the batch size, the 1,024 passes that a last batch may just miss, and both ways to cut chunks.
    let setup = "let mut right = true; let mut chained = true; let mut sums = true; let mut signed = true;
         for k in 0..12 {
             let n = SIZES[k].n;
             let mut a = soa[P; 5000]; let mut b = soa[P; 5000];
             for i in 0..a.len { a[i].x = i as f32 * 0.25; b[i].x = a[i].x; }
             let mut e: f32 = 0.0; let mut count: usize = 0; let mut product = 1;
             simd for i in 0..n { for s in 0..7 { a[i].x = a[i].x * 0.5 + s as f32; a[i].n += i; e += 1.0; count += i; } }
             let mut f: f32 = 0.0; let mut all: usize = 0;
             parallel simd for i in 0..n { for s in 0..7 { b[i].x = b[i].x * 0.5 + s as f32; b[i].n += i; f += 1.0; all += i; } }
             let mut want: usize = 0;
             for i in 0..a.len {
                 let mut x = i as f32 * 0.25;
                 let mut m: usize = 0;
                 if i < n { for s in 0..7 { x = x * 0.5 + s as f32; m += i; } }
                 want += m;
                 right = right && a[i].x == x && a[i].n == m;
                 chained = chained && b[i].x == x && b[i].n == m;
             }
             sums = sums && count == want && all == want && e == (n * 7) as f32 && f == e;
             let end = n as i32 - 600;
             let mut low = 0; let mut passes = 0;
             simd for i in -600..end { for s in 3..5 { low += i * s as i32; passes += 1; } }
             let mut low2 = 0; for i in -600..end { low2 += i * 7; }
             simd for i in 0..n { for s in 0..2 { product *= 3; } } let mut product2 = 1; for i in 0..n * 2 { product2 *= 3; }
             signed = signed && low == low2 && passes == n as i32 * 2 && product == product2;
         }
         // 30 million equal parts in an `f32`: one long sum would be off by far more.
         let mut long: f32 = 0.0; simd for i in 0..100000 { for s in 0..300 { long += 0.1; } }";
    let items = "struct P { x: f32, n: usize } struct S { n: usize } comptime let SIZES = sizes();
         comptime fn sizes() -> soa[S; 12] {
             let mut s = soa[S; 12];
             s[1].n = 1; s[2].n = 15; s[3].n = 17; s[4].n = 511; s[5].n = 512; s[6].n = 1023; s[7].n = 1024;
             s[8].n = 1025; s[9].n = 1537; s[10].n = 4095; s[11].n = 5000;
             return s;
         }";
    all_true("batches", items, setup, &["right", "chained", "sums", "signed", "abs(long - 3000000.0) < 100.0"]);
}

#[test]
fn loops_inside_simd_loops_over_elements() {
    // Every body feels every source, and both kinds of loop mix in one program, also inside a parallel loop.
    all_true(
        "batched_elements",
        "struct B { x: f32, pull: f32 }
         fn pulls(bodies: &mut soa[B], from: &soa[B]) {
             simd for b in bodies { for f in from { b.pull += (f.x - b.x) * 0.5; } }
         }
         fn count() -> usize {
             let mut n: usize = 0; parallel simd for i in 0..2000 { for s in 0..3 { n += 1; } } return n;
         }",
        "let mut a = soa[B; 700]; let mut c = soa[B; 700]; let mut from = soa[B; 9];
         for i in 0..700 { a[i].x = i as f32; c[i].x = i as f32; } for i in 0..9 { from[i].x = i as f32; }
         pulls(&mut a, &from);
         parallel simd for b in c { for f in &from { b.pull += (f.x - b.x) * 0.5; } }
         let mut same = true; for i in 0..700 { same = same && a[i].pull == c[i].pull && a[i].pull == 18.0 - i as f32 * 4.5; }
         let mut turns: usize = 0; let mut inner: usize = 0;
         for round in 0..300 {
             parallel simd for i in 0..50 { for s in 0..3 { turns += 1; } }
             parallel for i in 0..100 { turns += 1; }
         }
         parallel for i in 0..5 { inner += count(); }",
        &["same", "turns == 300 * 250", "inner == 5 * 6000"],
    );
}

#[test]
fn thread_pool_survives_many_loops_and_pauses() {
    // Back to back loops keep the threads watching, the pauses in between send them to sleep.
    let code = run(
        "pool_stress",
        "struct P { n: usize }
         fn main() -> i32 {
             let mut ps = soa[P; 100]; let mut total: usize = 0; let mut noise = 0.5;
             for round in 0..100000 {
                 parallel for i in 0..ps.len { ps[i].n += i; total += 1; }
                 if round % 1000 == 0 { for i in 0..300000 { noise = noise * 1.0000001 + 1e-9; } }
             }
             for i in 0..ps.len { if ps[i].n != i * 100000 { return 1; } }
             if total != 10000000 || noise < 0.5 { return 2; }
             return 0;
         }",
    );
    assert_eq!(code, 0);
}

#[test]
fn parallel_sums_do_not_depend_on_the_number_of_threads() {
    let src = "struct P { x: f32 }
        fn main() {
            let mut ps = soa[P; 100000]; for i in 0..ps.len { ps[i].x = 1.0 / (i + 1) as f32; }
            let mut a: f32 = 0.0; parallel for p in &ps { a += p.x; } print(a as f64);
            let mut b: f32 = 0.0; parallel simd for p in &ps { b += p.x; } print(b as f64);
            let mut c: f32 = 0.0; for p in &ps { c += p.x; } print(c as f64);
        }";
    let exe = temp("threads.exe");
    let output = apex("threads", "build", src, &["-o", exe.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    let run = |affinity: &str| {
        let output = if cfg!(windows) {
            Command::new("cmd").args(["/c", "start", "/b", "/wait", "/affinity", affinity]).arg(&exe).output()
        } else {
            Command::new("taskset").arg(affinity).arg(&exe).output()
        };
        String::from_utf8(output.unwrap().stdout).unwrap()
    };
    let one = run("1");
    let sums: Vec<_> = one.lines().collect();
    // The order of the additions does show, so the comparison below means something.
    assert!(sums.len() == 3 && sums[0] != sums[2], "{sums:?}");
    for affinity in ["3", "7", "FF"] {
        assert_eq!(run(affinity), one, "{affinity}");
    }
    assert_eq!(String::from_utf8(Command::new(&exe).output().unwrap().stdout).unwrap(), one);
}

#[test]
fn an_error_in_a_parallel_loop_is_reported_once() {
    let src = "struct P { x: i32 } fn main() { let ps = soa[P; 10]; let mut t = 0; parallel for i in 0..5000 { t += ps[i].x; } }";
    let output = apex("parallel_error", "run", src, &[]);
    let text = stderr(&output);
    assert_eq!(output.status.code(), Some(101), "{text}");
    assert!(text.matches("error:").count() == 1 && text.contains("is out of range for length 10"), "{text}");
}

#[test]
fn parallel_loops_vectorize_in_their_own_function() {
    let src = SAMPLE.replace("simd for", "parallel simd for");
    let ir = llvm("parallel_ir", &src);
    let chunk = function(&ir, "define internal void @apx.update_particles.parallel.0(", "\n}");
    assert!(chunk.contains("ptr noalias align 4 %particles.0.x") && chunk.contains("!llvm.loop !2"), "{chunk}");
    assert!(!llvm("serial_ir", SAMPLE).contains("@apx.rt.parallel("));
    let out = temp("parallel.s");
    let output = apex("parallel_asm", "build", &src, &["-o", out.to_str().unwrap()]);
    assert!(output.status.success() && stderr(&output).is_empty(), "{}", stderr(&output));
    let assembly = std::fs::read_to_string(out).unwrap();
    let chunk = function(&assembly, "\napx.update_particles.parallel.0:", "-- End function");
    assert!(chunk.lines().any(|l| l.contains("vfmadd") && l.contains("%ymm")), "{chunk}");
}

#[test]
fn extern_functions_call_the_c_library() {
    let items = "struct B { v: u8 } struct Pair { a: i32, b: i32 } struct N { n: i32 }
        extern {
            fn strlen(text: str) -> usize; fn toupper(c: i32) -> i32; fn ldexp(x: f64, by: i32) -> f64;
            fn atoi(text: &soa[B]) -> i32; fn memcpy(to: &mut soa[B], from: str, bytes: usize) -> usize;
            fn memset(to: &mut Pair, byte: i32, bytes: usize) -> usize; fn frexp(x: f64, power: &mut i32) -> f64;
            fn sqrtf(x: f32) -> f32;
        }
        fn upper(ns: &mut soa[N]) { parallel for n in ns { n.n = toupper(n.n); } }";
    all_true(
        "extern_c",
        items,
        "let mut text = soa[B; 8]; memcpy(&mut text, \"1234x\", 5);
         let mut pair = Pair { a: 1, b: 2 }; memset(&mut pair, 1, 4);
         let mut power = 0; let part = frexp(12.0, &mut power);
         let mut ns = soa[N; 1000]; for n in ns { n.n = 97; } upper(&mut ns);
         let mut wrong = 0; for n in ns { if n.n != 65 { wrong += 1; } }",
        &[
            "strlen(\"four\") == 4 && toupper(98) == 66 && ldexp(0.75, 4) == 12.0 && sqrtf(6.25) == 2.5",
            "text[0].v == 49 && text[4].v == 120 && text[5].v == 0 && atoi(&text) == 1234",
            "pair.a == 0x01010101 && pair.b == 2",
            "part == 0.75 && power == 4",
            "wrong == 0",
        ],
    );
    // What the linker cannot find.
    let output =
        apex("extern_missing", "run", "extern { fn no_such_function(); } fn main() { no_such_function(); }", &[]);
    assert!(!output.status.success() && stderr(&output).contains("no_such_function"), "{}", stderr(&output));
    let output = apex("extern_library", "run", "extern \"no_such_library\" { fn f(); } fn main() { f(); }", &[]);
    assert!(!output.status.success() && stderr(&output).contains("no_such_library"), "{}", stderr(&output));
}

#[test]
fn c_calls_apex_functions() {
    let src = r#"struct N { n: i32 }
        extern {
            fn qsort(items: &mut soa[N], count: usize, size: usize, compare: usize);
            fn atexit(f: usize) -> i32; fn exit(code: i32);
        }
        fn up(a: &N, b: &N) -> i32 { return if a.n < b.n { -1 } else if a.n > b.n { 1 } else { 0 }; }
        fn down(a: &N, b: &N) -> i32 { return up(b, a); }
        fn sort(ns: &mut soa[N], order: usize) { qsort(ns, ns.len, 4, order); }
        fn bye() { print("bye"); }
        fn main() {
            let mut ns = soa[N; 1000]; let mut bad = 0;
            for i in 0..1000 { ns[i].n = i as i32 * 7919 % 1000; }
            sort(&mut ns, up as usize); for i in 0..1000 { if ns[i].n != i as i32 { bad += 1; } }
            sort(&mut ns, down as usize); for i in 0..1000 { if ns[i].n != 999 - i as i32 { bad += 1; } }
            atexit(bye as usize); print("bad:", bad); exit(7); print("never");
        }"#;
    let output = apex("callbacks", "run", src, &[]);
    // Nothing that was printed gets lost, no matter how the program ends.
    assert_eq!(
        (String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n").as_str(), stderr(&output).as_str()),
        ("bad: 0\nbye\n", "")
    );
    assert_eq!(output.status.code(), Some(7));
}

#[test]
fn rows_of_a_matrix() {
    let src = "struct C { v: f32, n: i32 } struct Size { w: usize, h: usize } comptime let W: usize = 7;
        fn fill(g: &mut soa[C], s: &Size) { parallel for y in 0..s.h { for x in 0..s.w { g[y * s.w + x].n = (y * 1000 + x) as i32; } } }
        fn card(g: &mut soa[C], w: usize) { gpu for y in 0..g.len / w { for x in 0..w { let at = y * w + x; g[at].n += (y * 1000 + x) as i32; } } }
        fn blur(from: &soa[C], to: &mut soa[C], w: usize) {
            parallel for y in 1..from.len / w - 1 {
                let row = y * w;
                for x in 1..w - 1 { to[row + x].v = from[row - w + x].v + from[row + w + x].v + from[row + x - 1].v + from[row + x + 1].v; }
                to[row].v = to[row + 1].v; to[row + w - 1].v = to[row + w - 2].v;
            }
        }
        fn triangle(g: &mut soa[C], n: i32) { parallel for y in 0..n { for x in y..n { g[(y * n + x) as usize].n = x - y; } } }
        fn wide(g: &mut soa[C], w: usize) { parallel for y in 0..g.len / w { simd for x in 0..w { g[w * y + x].v = (x + y) as f32; } } }
        fn main() -> i32 {
            let s = Size { w: 130, h: 77 }; let mut g = soa[C; s.w * s.h]; let mut bad = 0;
            fill(&mut g, &s); for i in 0..g.len { if g[i].n != (i / 130 * 1000 + i % 130) as i32 { bad += 1; } }
            card(&mut g, s.w); for i in 0..g.len { if g[i].n != 2 * (i / 130 * 1000 + i % 130) as i32 { bad += 1; } g[i].v = (i % 11) as f32; }
            let mut b = soa[C; g.len]; blur(&g, &mut b, s.w);
            for y in 1..76 {
                for x in 1..129 { let i = y * 130 + x; if b[i].v != g[i - 130].v + g[i + 130].v + g[i - 1].v + g[i + 1].v { bad += 1; } }
                if b[y * 130].v != b[y * 130 + 1].v || b[y * 130 + 129].v != b[y * 130 + 128].v { bad += 1; }
            }
            let mut t = soa[C; 10000]; triangle(&mut t, 100);
            for y in 0..100 { for x in 0..100 { if t[y * 100 + x].n != max(x as i32 - y as i32, 0) { bad += 1; } } }
            let mut c = soa[C; W * 50]; parallel for y in 0..50 { for x in 0..W { c[y * W + x].n = y as i32; } }
            for i in 0..350 { if c[i].n != (i / 7) as i32 { bad += 1; } }
            wide(&mut g, s.w); for i in 0..g.len { if g[i].v != (i / 130 + i % 130) as f32 { bad += 1; } }
            return bad;
        }";
    assert_eq!(run("rows", src), 0);

    // Whoever leaves the row of a pass is stopped, before another thread could notice.
    for (i, (body, message)) in [
        (
            "parallel for y in 3..4 { for x in 0..w + 1 { g[y * w + x].v = 1.0; } }",
            "index 40 is not in the row of this pass, which starts at 30",
        ),
        (
            "gpu for y in 3..4 { for x in 0..w + 1 { g[y * w + x].v = 1.0; } }",
            "index 40 is not in the row of this pass, which starts at 30",
        ),
        (
            "parallel for y in 3..4 { g[y * w].v += g[y * w - 1].v; }",
            "index 29 is not in the row of this pass, which starts at 30",
        ),
        ("parallel for y in 0..w - 1 { g[y * w + y * 2].v = 1.0; }", "is not in the row of this pass"),
        ("parallel for y in 9..11 { g[y * w].v = 1.0; }", "index 100 is out of range for length 100"),
        // Two passes would share a row that starts beyond 2^64.
        (
            "parallel for y in 2..3 { g[y * 9223372036854775808 + 5].v = 1.0; }",
            "index 5 is not in the row of this pass, which starts at 0",
        ),
    ]
    .iter()
    .enumerate()
    {
        let src = format!(
            "struct C {{ v: f32 }} fn f(g: &mut soa[C], w: usize) {{ {body} }} fn main() {{ let mut g = soa[C; 100]; f(&mut g, 10); }}"
        );
        let output = apex(&format!("rows_bad_{i}"), "run", &src, &[]);
        assert!(output.status.code() == Some(101) && stderr(&output).contains(message), "{body}\n{}", stderr(&output));
    }
}

#[test]
fn compound_operators_and_equal_texts() {
    all_true(
        "compound",
        r#"struct P { on: bool, n: i32 } comptime fn name(k: i32) -> str { if k == 1 { return "one"; } return "other"; }
         comptime fn bits(x: u8) -> u8 { let mut a = x; a |= 0x0F; a &= 0x3C; a ^= 0xFF; a <<= 1; a >>= 3; return a; }
         comptime let SAME: bool = name(1) == "one" && name(2) != "one"; comptime let BITS: u8 = bits(0xF0);
         fn equal(a: str, b: str) -> bool { return a == b; }"#,
        r#"let mut x: u8 = 0; x |= 0xF0; let mut s = -64; s >>= 2; let mut f = true; f &= false; f |= true; f ^= true;
         let mut ps = soa[P; 400]; simd for p in ps { p.n |= 6; p.n <<= 2; p.on |= p.n == 24; }"#,
        &[
            "bits(x) == 16 && BITS == 16 && s == -16 && !f && ps[399].n == 24 && ps[399].on",
            r#"SAME && equal("abc", "abc") && !equal("abc", "abcd") && !equal("", "a") && equal("", "")"#,
            r#"name(s) != name(1) && name(s) == "other""#,
        ],
    );
}

#[test]
fn imports() {
    let folder = temp("import_folder");
    std::fs::create_dir_all(&folder).unwrap();
    // Relative to the file with the `import`. Every file counts once, even if two of them import each other.
    std::fs::write(folder.join("a.apx"), "\u{feff}import \"b.apx\"; fn a() -> i32 { return b() + 1; }").unwrap();
    std::fs::write(
        folder.join("b.apx"),
        "import \"a.apx\"; import \"../import_folder/b.apx\"; fn b() -> i32 { return 41; }",
    )
    .unwrap();
    let both = "import \"import_folder/a.apx\"; import \"import_folder/b.apx\"; fn main() -> i32 { return a(); }";
    assert_eq!(run("imports", both), 42);

    // Mistakes are shown where they are, in all files at once, and so are those that only show up later.
    std::fs::write(folder.join("bad.apx"), "fn fine() { }\nfn bad() -> i32 { return 1.5; }").unwrap();
    let output =
        apex("import_bad", "check", "import \"import_folder/bad.apx\";\nfn f() { let x: f32 = 1 as i32; }", &[]);
    let text = stderr(&output);
    assert!(text.contains("bad.apx:2:26\n") && text.contains("import_bad.apx:2:23\n"), "{text}");
    assert!(text.contains("2 | fn bad() -> i32 { return 1.5; }\n"), "{text}");
    std::fs::write(
        folder.join("late.apx"),
        "struct P { x: i32 }\n\nfn at(ps: &soa[P], i: usize) -> i32 { return ps[i].x; }",
    )
    .unwrap();
    let src = "import \"import_folder/late.apx\"; fn main() { let ps = soa[P; 3]; print(at(&ps, 3)); }";
    let output = apex("import_late", "run", src, &[]);
    assert_eq!(output.status.code(), Some(101));
    assert!(stderr(&output).contains("late.apx:3:"), "{}", stderr(&output));

    let output = apex("import_missing", "check", "fn f() { }\nimport \"nowhere.apx\";", &[]);
    let text = stderr(&output);
    assert!(text.contains("cannot read `") && text.contains("import_missing.apx:2:8\n"), "{text}");
}

#[test]
fn bytes_work_like_other_numbers() {
    let items = "struct B { v: u8, n: i32 } struct Out { sum: u8, max: u8, wide: i32, half: f32 }
         comptime fn mix(seed: i32) -> Out {
             let mut out = Out { sum: seed as u8, max: 0, wide: 0, half: 0.0 };
             for i in 0..600 {
                 let x = (i as i32 * 7 - seed) as u8; out.sum += x * 3; out.max = max(out.max, x >> 1); out.wide += x as i32;
                 out.sum = out.sum ^ (x << 3) | 1; out.half += x as f32 * 0.5; out.wide -= (x / 7 % 5) as i32;
                 if x > 200 { out.wide += 1; }
             }
             return out;
         }
         comptime let MIXED = mix(5);
         fn fill(bs: &mut soa[B]) { for i in 0..bs.len { bs[i].n = i as i32 - 100; } simd for b in bs { b.v = b.n as u8; } }";
    all_true(
        "bytes",
        items,
        "let mut bs = soa[B; 1000]; fill(&mut bs); let mixed = mix(bs[105].n); let mut big: u8 = 255; big += 1;
         let mut simd_sum: u8 = 0; simd for b in bs { simd_sum += b.v; }
         let mut threads: u8 = 0; parallel for b in bs { threads += b.v; }
         let mut card: u8 = 0; gpu for b in bs { card += b.v; }
         let mut all = 0; for b in bs { all += b.v as i32; } let far = bs[999].n as f32 * 1000.0;",
        &[
            "mixed.sum == MIXED.sum && mixed.max == MIXED.max && mixed.wide == MIXED.wide && mixed.half == MIXED.half",
            "big == 0 && bs[0].v == 156 && bs[355].v == 255 && bs[356].v == 0",
            "all as u8 == simd_sum && simd_sum == threads && threads == card",
            "far as u8 == 255 && (-far) as u8 == 0 && (bs[100].n as f32 / 0.0) as u8 == 0 && 200.9 as u8 == 200",
            "abs(bs[355].v) == 255 && min(bs[355].v, 7) == 7 && bs[355].v > bs[356].v && bs[355].v as i64 == 255",
            "(bs[355].v >> 7) == 1 && bs[355].v as usize + 1 == 256",
        ],
    );
    let output = apex("bytes_print", "run", "fn main() { let x: u8 = 200; print(x, x + 100); }", &[]);
    assert_eq!(printed(&output), "200 44\n");
}

#[test]
fn print_to_writes_as_much_as_fits() {
    let src = "struct B { v: u8 } struct C { code: i32 }
        fn main() {
            let mut t = soa[B; 32];
            print(print_to(&mut t, \"x =\", 1.5, -7, true), t[0].v, t[3].v, t[15].v, t[16].v);
            let mut small = soa[B; 5];
            print(print_to(&mut small, \"ab\", 12345), small[0].v, small[2].v, small[4].v, print_to(&mut small, \"longer\"));
            let mut none = soa[B; small.len - 5];
            print(print_to(&mut none, 1), print_to(&mut small, 0.1, \"\", 2), small[4].v, \"end\");
            let mut codes = soa[C; 1000]; let mut wrong = 0;
            parallel for i in 0..1000 {
                let mut own = soa[B; 16]; let n = print_to(&mut own, i);
                for k in 0..n { codes[i].code = codes[i].code * 10 + own[k].v as i32 - 48; }
            }
            for i in 0..1000 { if codes[i].code != i as i32 { wrong += 1; } }
            print(\"wrong:\", wrong);
        }";
    let expected = "15 120 32 0 0\n5 97 32 50 5\n0 5 32 end\nwrong: 0\n";
    assert_eq!(printed(&apex("print_to", "run", src, &[])), expected);
}

#[test]
fn soa_lengths_from_run_time() {
    let items = "struct P { x: i32, y: f64 }
        fn sum(n: usize) -> i32 {
            let mut ps = soa[P; n]; let mut others = soa[P; ps.len * 2];
            for i in 0..n { ps[i].x = i as i32; others[n + i].x = 1; if i == 5000 { return -1; } }
            let mut t = 0; simd for p in ps { t += p.x; } parallel for p in others { t += p.x; } return t;
        }
        fn empty(n: usize) -> usize { let ps = soa[P; n]; for p in &ps { return 99; } parallel for p in &ps { let x = p.x; } return ps.len; }";
    all_true(
        "run_time_length",
        items,
        // Without freeing, the last loop would need 320 GB.
        "let mut n: usize = 10; n += 90; let mut ok = true;
         for i in 0..1000 { let big = soa[P; n * 200000 + i]; ok = ok && big[i].x == 0 && big.len == 20000000 + i; }",
        &["sum(n) == 5050", "sum(n * 60) == -1", "empty(n - 100) == 0", "ok"],
    );
    for (n, message) in
        [("n", "index 3 is out of range"), ("n - 4", "a `soa` cannot have a length of 18446744073709551615")]
    {
        let src = format!(
            "struct P {{ x: i32 }} fn main() {{ let mut n: usize = 2; n += 1; let ps = soa[P; {n}]; print(ps[n].x); }}"
        );
        let output = apex("run_time_length_bad", "run", &src, &[]);
        assert_eq!(output.status.code(), Some(101));
        assert!(stderr(&output).contains(message), "{}", stderr(&output));
    }
}

/// What a Python program with the same steps prints.
#[test]
fn soas_grow_and_shrink() {
    let src = r#"
        struct V { a: f32, b: u8, c: f64 }
        enum Color { Red, Green }
        struct W { n: i32, color: Color, on: bool }
        comptime let NONE = nothing();
        comptime fn nothing() -> soa[i32; ..] { let none = soa[i32; ..]; return none; }
        fn make(n: usize) -> soa[i32; ..] {
            let mut xs = soa[i32; ..];
            for i in 0..n { push(&mut xs, i as i32); if i == 50 { let other = make(3); return other; } }
            return xs;
        }
        fn grow_all(xs: &mut soa[i32; ..], n: usize) { for i in 0..n { let k = xs.len; push(xs, k as i32); xs[i] += 1; } }
        fn deep(xs: &mut soa[i32; ..], n: i32) { if n > 0 { push(xs, n); deep(xs, n - 1); } }
        fn bump(xs: &mut soa[i32]) { simd for x in xs { x += 1; } }
        fn sum(xs: &soa[i32]) -> i32 { let mut t = 0; simd for x in xs { t += x; } return t; }
        fn fsum(xs: &soa[V]) -> f64 { let mut t: f64 = 0.0; simd for x in xs { t += x.a as f64 + x.b as f64 + x.c; } return t; }
        fn stop(n: usize) -> usize { for i in 0..n { let mut a = make(i); let b = make(2); if a.len > 4 { return a.len + b.len; } push(&mut a, 1); } return 0; }
        fn main() { print(in_loop(5));
            let mut xs = make(10);
            print(xs.len, make_len(51), stop(9), NONE.len);
            grow_all(&mut xs, 15); print(xs.len, sum(&xs), xs[0], xs[14], xs[24]);
            deep(&mut xs, 4); print(xs.len, xs[25], xs[28]);
            for start in 0..9 { bump(&mut xs[start..]); } print(sum(&xs), sum(&xs[3..]), xs[0], xs[8], xs[28]);
            for x in &mut xs[27..] { x = 7; } print(xs[26], xs[27], xs[28]);
            for i in 0..3 { push(&mut xs, pop(&mut xs) + xs[pop(&mut xs) as usize]); } print(xs.len, xs[xs.len - 1]);
            let mut vs = soa[V; ..];
            for i in 0..1000 { push(&mut vs, V { a: i as f32, b: i as u8, c: 0.5 }); }
            print(fsum(&vs), fsum(&vs[1..]), fsum(&vs[1..18]), fsum(&vs[7..7]));
            let mut ws = [W { n: 1, color: Color.Green, on: true }, W { n: 2, color: Color.Red, on: false }];
            for w in ws { w.on = !w.on; if w.color == Color.Green { w.color = Color.Red; } print(w.n, w.color, w.on); }
            let mut more: soa[W; ..] = [W { n: 3, color: Color.Green, on: true }];
            append(&mut more, &ws); append(&mut more, &ws[1..]); let last = pop(&mut more); print(more.len, last.n, last.color, last.on, more[0].color);
            let mut total: usize = 0;
            for i in 0..1000 { let own = make(i % 40); total += own.len; for k in 0..own.len { total += own[k] as usize; } }
            print(total);
            let mut n: usize = 0;
            while true { let t = make(5); n += t.len; if n > 20 { break; } if n > 10 { continue; } }
            print(n);
            resize(&mut xs, 0); print(xs.len, sum(&xs)); push(&mut xs, 4); print(xs[0]);
            let mut all = soa[i64; 64];
            parallel for i in 0..64 { let mut own = soa[i64; ..]; for k in 0..i { push(&mut own, k as i64); } for o in own { all[i] += o; } }
            let mut t: i64 = 0; for a in all { t += a; } print(t);
        }
        fn make_len(n: usize) -> usize { let a = make(n); return a.len; }
        fn in_loop(n: usize) -> i32 { let mut t = 0; for i in 0..n { let own = make(3); t += own[0] + own[1]; } for i in 0..n { let mut b = soa[i32; n]; b[i] = 2; t += b[i]; } return t; }
    "#;
    let expected = "15\n10 3 7 0\n25 315 1 15 24\n29 4 1\n550 538 2 18 10\n12 7 7\n26 68\n624716 624715.5 314.5 0
1 Red false\n2 Red true\n3 2 Red true Green\n266500\n25\n0 0\n4\n41664\n";
    let output = apex("grow", "run", src, &[]);
    assert_eq!((printed(&output).as_str(), stderr(&output).as_str()), (expected, ""));
}

#[test]
fn loops_over_soas_that_change() {
    let src = r#"
        fn f(xs: &mut soa[i32], n: usize) -> i32 {
            let mut t = 0;
            for i in 0..n { let part = &xs[i..]; t += part[0] * part.len as i32; }
            for i in 0..n { let part = &mut xs[i..i + 1]; part[0] += 1; }
            for i in 0..n { let text = "abcdef"; t += text[i] as i32; }
            for i in 0..n { let a = [1, 2, 3, 4]; t += a[i]; }
            return t;
        }
        fn main() { h(); let mut o = soa[u8; ..]; sizes("hal", &mut o); print(o); let mut xs = [1, 2, 3, 4, 5]; print(f(&mut xs, 4), xs[0], xs[3], xs[4]); }
        struct P { x: i32, y: i32 }
        fn g(xs: &mut soa[P; ..], n: usize) -> i32 {
            let mut t = 0;
            for i in 0..n { let m = &mut xs; push(m, P { x: 1, y: i as i32 }); }
            for i in 0..n { let m = &mut xs; t += m[0].x + m[i].y; }
            for i in 0..n { xs[i].x += 1; push(xs, xs[i]); t += xs[i].x; }
            return t;
        }
        fn h() { let mut xs = soa[P; ..]; print(g(&mut xs, 20), xs.len); }
        fn sizes(text: &soa[u8], out: &mut soa[u8; ..]) { for i in 0..3 { append(out, &text[i..]); append(out, "-"); } for c in text { push(out, c + 1); } }
    "#;
    let output = apex("parts", "run", src, &[]);
    let expected = "250 40\nhal-al-l-ibm\n434 2 5 5\n";
    assert_eq!((printed(&output).as_str(), stderr(&output).as_str()), (expected, ""));
}

#[test]
fn a_match_can_change_what_it_looked_at() {
    let src = r#"
        enum K { A, B }
        fn grow(t: &mut soa[u8; ..]) -> i32 { for i in 0..50000 { push(t, 'z'); } return 2; }
        fn main() {
            let mut t = soa[u8; ..]; append(&mut t, "ab");
            for i in 0..3 {
                match t { "ab" => push(&mut t, 'c'), "abc" => { resize(&mut t, 0); } _ => { append(&mut t, "ab"); } }
                print(i, t);
            }
            let n = match t { "ab" => grow(&mut t), _ => 0 }; print(n, t.len);
            let mut k = K.A; for i in 0..3 { match k { K.A => k = K.B, K.B => k = K.A } print(k); }
        }
    "#;
    let output = apex("match_change", "run", src, &[]);
    let expected = "0 abc\n1 \n2 ab\n2 50002\nB\nA\nB\n";
    assert_eq!((printed(&output).as_str(), stderr(&output).as_str()), (expected, ""));
}

#[test]
fn errors_in_lists_parts_and_files_stop_the_program() {
    std::thread::scope(|scope| {
        for (i, (body, message, at)) in [
            ("pop(&mut g); pop(&mut g);", "there is nothing left to `pop`", 14),
            ("let p = &xs[n + 1..n + 9];", "this part ends at 9, but the length is 3", 20),
            ("let p = &xs[n + 2..n + 1];", "this part starts at 2, which is after its end at 1", 13),
            ("let p = &text[n + 4..];", "this part starts at 4, which is after its end at 3", 15),
            ("print(text[n + 3]);", "index 3 is out of range for length 3", 12),
            ("for i in 0..5 { push(&mut g, xs[i]); }", "index 3 is out of range for length 3", 33),
            ("resize(&mut g, n - 1);", "a `soa` cannot have a length of 18446744073709551615", 16),
            ("let f = read_file(\"not here.txt\");", "cannot read `not here.txt`", 19),
            ("let f = read_file(\".\");", "cannot read `.`", 19),
            ("write_file(\"not/here.txt\", text);", "cannot write `not/here.txt`", 12),
            ("print(arg(n));", "there is no argument 0: the program got 0", 11),
        ]
        .into_iter()
        .enumerate()
        {
            scope.spawn(move || {
                let src = format!(
                    "fn main() {{\nlet xs = [1, 2, 3]; let mut g: soa[i32; ..] = [5]; let n = arg_count(); let text = \"abc\";\n{body}\n}}"
                );
                let output = apex(&format!("list_error{i}"), "run", &src, &[]);
                let text = stderr(&output);
                assert_eq!(output.status.code(), Some(101), "{body}\n{text}");
                assert!(text.starts_with(&format!("error: {message}\n --> ")), "{text}");
                assert!(text.trim_end().ends_with(&format!("list_error{i}.apx:3:{at}")), "{text}");
            });
        }
    });
}

#[test]
fn growing_soas_on_the_gpu() {
    let src = "enum Side { Left, Right } struct P { x: f32, side: Side }
        fn add(ps: &mut soa[P; ..], n: usize) { for i in 0..n { push(ps, P { x: i as f32, side: Side.Left }); } }
        fn move_all(ps: &mut soa[P]) { gpu for p in ps { p.x += 1.0; if p.x > 5.0 { p.side = Side.Right; } } }
        fn first(ps: &soa[P]) -> f32 { return ps[0].x; }
        fn main() {
            let mut ps = soa[P; ..];
            move_all(&mut ps);
            add(&mut ps, 50000); move_all(&mut ps);
            // The card has the newest numbers now, and the columns move to another place.
            add(&mut ps, 50000); move_all(&mut ps);
            print(ps.len, ps[7].x, ps[7].side, ps[50007].x, ps[50001].side, first(&ps[3..]));
            let last = pop(&mut ps); push(&mut ps, last); resize(&mut ps, 100001); move_all(&mut ps);
            print(last.x, ps[99999].x, ps[100000].x);
            let mut flags = soa[bool; 1000]; let scale = [2.0, 3.0];
            for round in 0..3 { gpu for i in 0..flags.len { flags[i] = !flags[i] || i as f64 * scale[1] < 30.0; } }
            let mut on = 0; for flag in flags { if flag { on += 1; } } print(on, flags[9]);
            gpu for p in ps { p.x = 0.0; } let mut copy = soa[P; ..]; append(&mut copy, &ps[1..]); print(copy.len, copy[5].x);
        }";
    for output in on_gpu_and_cpu("gpu_lists", src) {
        let expected = "100000 9 Right 8 Left 5\n50000 50001 1\n1000 true\n100000 0\n";
        assert_eq!((printed(&output).as_str(), stderr(&output).as_str()), (expected, ""));
    }
}

/// Runs the program with something on standard input.
fn with_input(mut program: Command, input: &[u8]) -> Output {
    let mut child = program.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn files_input_and_arguments() {
    let path = temp("text é.txt");
    let src = "fn load(path: &soa[u8]) -> soa[u8; ..] { let mut all = read_file(path); push(&mut all, '!'); return all; }
        fn main() {
            for i in 0..arg_count() { print(i, arg(i), arg(i).len); }
            let path = arg(0);
            write_file(path, \"one\\ntwo\\n\"); let back = load(path);
            print(file_exists(path), file_exists(\".\"), file_exists(\"nope\"), back.len, back == \"one\\ntwo\\n!\");
            write_file(path, \"\"); let empty = read_file(path); print(empty.len);
            let mut line = soa[u8; ..]; let mut big = soa[u8; ..];
            while read_line(&mut line) {
                print(line.len, line, match line { \"quit\" => 1, \"\" => 2, _ => 3 });
                append(&mut big, &line);
            }
            for i in 0..18 { let size = big.len; let mut copy = soa[u8; ..]; append(&mut copy, &big); append(&mut big, &copy); }
            write_file(path, &big); let all = read_file(path); print(all.len, all == big, line.len);
        }";
    let mut program = prepare("files", "run", src);
    program.args([path.to_str().unwrap(), "two words", ""]);
    let output = with_input(program, "héllo\r\n\nquit\nend".as_bytes());
    let name = path.display();
    let expected = format!(
        "0 {name} {}\n1 two words 9\n2  0\ntrue false false 9 true\n0\n6 héllo 3\n0  2\n4 quit 1\n3 end 3\n{} true 0\n",
        name.to_string().len(),
        13 << 18
    );
    assert_eq!((printed(&output), stderr(&output)), (expected, String::new()));
    // Files keep every byte as it is, also on Windows.
    assert_eq!(std::fs::read(&path).unwrap()[..13], *"hélloquitend".as_bytes());
}

#[test]
fn words_example() {
    let src = include_str!("../examples/words.apx");
    let output = with_input(prepare("words", "run", src), b"To be, or not to be:\nthat is the question");
    assert!(printed(&output).starts_with("8 different words\n2 to\n2 be\n1 or\n"), "{}", printed(&output));
    // Enough different words to need more room several times.
    let text: String =
        (0..30000).map(|i| format!("{}x ", "abcdefghij".repeat(i % 7)) + &"ab".repeat(i / 300)).collect();
    std::fs::write(temp("words.txt"), &text).unwrap();
    let mut counts = std::collections::BTreeMap::new();
    for word in text.split_whitespace() {
        *counts.entry(word).or_insert(0) += 1;
    }
    let output = apex("words_file", "run", src, &[temp("words.txt").to_str().unwrap(), "1"]);
    let (word, count) = counts.iter().max_by_key(|(_, count)| **count).unwrap();
    let all = printed(&output);
    let (different, most) = all.trim_end().split_once('\n').unwrap();
    assert_eq!(different, format!("{} different words", counts.len()));
    assert_eq!(most.split_once(' ').unwrap().0, count.to_string(), "{word}");
}

#[test]
fn if_values_only_compute_one_side() {
    all_true(
        "if_value",
        "struct P { x: f32 } struct N { n: i32 } fn count(n: &mut i32) -> i32 { *n += 1; return *n; }
         comptime fn size(x: i32) -> i32 { return if x < 0 { -1 } else if x == 0 { 0 } else { 1 }; }
         comptime let SIZES: i32 = size(-5) * 100 + size(0) * 10 + size(7);",
        "let mut calls = 0; let mut ps = soa[P; 3]; let mut i: usize = 3; i += 1;
         let x = if i < 3 { ps[i].x } else { -1.0 }; let n = if i == 4 { count(&mut calls) } else { count(&mut calls) * 50 };
         let s = if i == 4 { P { x: 2.5 } } else { P { x: 0.0 } };
         simd for p in &mut ps { p.x = if p.x < 1.0 { 7.0 } else { p.x }; }
         let mut ns = soa[N; 500]; gpu for j in 0..500 { ns[j].n = if j % 2 == 0 { size(j as i32) } else { 5 }; }
         let mut t = 0; for m in ns { t += m.n; }",
        &["x == -1.0", "n == 1 && calls == 1", "s.x == 2.5", "ps[2].x == 7.0", "SIZES == -99", "t == 1499"],
    );
}

#[test]
#[cfg(windows)]
fn gui_example() {
    for name in ["gui", "playground"] {
        let path = format!("{}/examples/{name}.apx", env!("CARGO_MANIFEST_DIR"));
        let output = Command::new(env!("CARGO_BIN_EXE_apex")).args(["check", &path]).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
    }
    // Without a window or anything to draw on, only the mouse matters.
    all_true(
        "widgets",
        &format!("import \"{}/examples/gui.apx\";", env!("CARGO_MANIFEST_DIR").replace('\\', "/")),
        "let none: usize = 0;
         let mut ui = Ui { window: none, screen: none, canvas: none, bitmap: none, width: 300, height: 300,
             mouse: Point { x: 15, y: 15 }, down: true, pressed: true, held: -1, ticks: 0, seconds: 0.0 };
         let on = button(&ui, 10, 10, 50, \"on\"); let off = button(&ui, 70, 10, 50, \"off\");
         let missed = slider(&mut ui, 10, 100, 200, \"missed\", 0.25);
         ui.mouse = Point { x: 110, y: 130 }; let middle = slider(&mut ui, 10, 100, 200, \"middle\", 0.25);
         ui.pressed = false; ui.mouse = Point { x: 900, y: 10 };
         let end = slider(&mut ui, 10, 100, 200, \"end\", middle); let other = slider(&mut ui, 10, 0, 200, \"other\", 0.25);
         let held = button(&ui, 890, 0, 50, \"held\"); ui.held = -1; let after = slider(&mut ui, 10, 100, 200, \"after\", end);",
        &["on && !off", "missed == 0.25", "middle == 0.5", "end == 1.0 && other == 0.25", "!held && after == 1.0"],
    );
}

#[test]
fn every_error_is_reported() {
    let output = apex("many", "check", "fn main() { let a: i32 = 1.5; b = 2; }\nfn f() -> f32 { return 1; }", &[]);
    assert_eq!(stderr(&output).matches("error: ").count(), 3, "{}", stderr(&output));
    let output = apex("many_syntax", "check", "fn main() { let = 1; let b 2; }\nfn f( { }", &[]);
    assert_eq!(stderr(&output).matches("error: ").count(), 3, "{}", stderr(&output));
}

#[test]
fn readme_examples_work() {
    let readme = include_str!("../README.md").replace("\r\n", "\n");
    let examples: Vec<_> = readme.split("```rust\n").skip(1).map(|rest| rest.split("```").next().unwrap()).collect();
    assert_eq!(examples.len(), 11);
    for (i, example) in examples.into_iter().enumerate() {
        let name = format!("readme{i}");
        let command = if example.contains("fn main") { "run" } else { "check" };
        // One of them writes a file.
        let output = prepare(&name, command, example).current_dir(temp("")).output().unwrap();
        assert!(output.status.success() && stderr(&output).is_empty(), "{example}\n{}", stderr(&output));
        let text = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
        assert_eq!(
            text.trim_end(),
            [
                "100000",
                "Medium needs a bag",
                "1.5",
                "25 97 24\n2\n3\n5",
                "one, two, 3 11 2 2 true",
                "true true",
                &format!("{}: ok", temp("readme6.apx").display()),
                "2 2",
                "1 10000",
                "256 1 5050",
                "HALF OF 5 IS 2.5"
            ][i]
        );
    }
}

#[test]
fn every_stage_can_be_shown() {
    for (command, expected) in [
        ("tokens", "Comptime\tcomptime"),
        ("parse", "Program {"),
        ("check", ": ok"),
        ("emit-llvm", "define i32 @apx.f()"),
        ("emit-asm", "\napx.f:"),
    ] {
        // No `main`, which only `build` and `run` need.
        let output = apex("stages", command, "comptime let N = 21; fn f() -> i32 { return N * 2; }", &[]);
        let text = String::from_utf8(output.stdout).unwrap().replace("\r\n", "\n");
        assert!(output.status.success() && text.contains(expected), "{command}\n{text}");
        if command == "emit-asm" {
            assert!(text.contains("movl\t$42, %eax"), "{text}");
        }
    }
    let out = temp("stages.txt");
    let output = apex("stages_out", "emit-asm", "fn f() { }", &["-o", out.to_str().unwrap()]);
    assert!(output.status.success() && std::fs::read_to_string(out).unwrap().contains("retq"));
}

#[test]
fn typed_print_functions() {
    let src = "fn main() { print_f32(0.1); print_f64(0.1 + 0.2); print_i64(-9000000000); print_i64(comptime { let mut t: i64 = 1; for i in 0..40 { t *= 2; } t }); }";
    let output = apex("typed_print", "run", src, &[]);
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.lines().collect::<Vec<_>>(), ["0.1", "0.3", "-9000000000", "1099511627776"]);
}

#[test]
fn command_line_errors() {
    let output = apex("no_main", "run", "fn f() { }", &[]);
    assert!(!output.status.success() && stderr(&output).contains("has no `main` function"), "{}", stderr(&output));
    let output =
        apex("bad_type", "build", "fn main() { let x: i32 = 1.5; }", &["-o", temp("never.exe").to_str().unwrap()]);
    assert!(!output.status.success() && stderr(&output).contains("expected `i32`, found `f64`"), "{}", stderr(&output));
    assert!(!temp("never.exe").exists());
    let output = apex("no_out", "build", "fn main() { }", &[]);
    assert!(!output.status.success() && stderr(&output).contains("usage:"), "{}", stderr(&output));
    assert_eq!(run("exit_code", "fn main() -> i32 { return 42; }"), 42);
}

fn has_gpu() -> bool {
    Command::new("nvidia-smi").output().is_ok_and(|output| output.status.success())
}

#[test]
fn gpu_loops_compute_exactly_what_the_cpu_does() {
    let src = "struct P { a: f32, b: f32, c: f64, d: f64, n: i32, m: i64, u: usize, on: bool }
        fn main() {
            let mut ps = soa[P; 4096];
            for i in 0..ps.len {
                ps[i].a = 0.3 + i as f32 * 0.7; ps[i].b = 1.0 / (i as f32 + 0.1);
                ps[i].c = i as f64 * 1.1; ps[i].d = 1.0 / (i as f64 + 3.0);
                ps[i].n = i as i32 * 77777 - 90000000; ps[i].m = (i as i64 - 2000) * 123456789012; ps[i].u = i * 9999991;
            }
            gpu for p in &mut ps {
                p.a = sqrt(p.a / p.b) - floor(p.a * p.b + 0.5) + ceil(p.b) + abs(p.b - p.a) + min(p.a, p.b) * max(p.a, 3.0)
                    + fma(p.a, p.b, p.a);
                p.c = sqrt(p.c / p.d) - floor(p.c * p.d + 0.5) + ceil(p.d) + abs(p.d - p.c) + min(p.c, p.d) * max(p.c, 3.0)
                    + fma(p.c, p.d, p.c);
                p.on = p.a > 1.0 && p.c < 5000.0;
                p.n = (p.n / 7) % 1000 + (p.n << 33) + (p.n >> 3) + (p.a * 1e9) as i32 + abs(p.n) + min(p.n, 5);
                p.m = (p.m / 7) % 1000003 + (p.m << 67) + (p.m >> 3) + (p.c * 1e18) as i64 + p.on as i64;
                p.u = (p.u / 7) % 1003 + (p.u >> 3) + (p.b * -4.0) as usize + max(p.u, 77) ^ 12345;
            }
            for p in &ps { print(p.a, p.b, p.c, p.d, p.n, p.m, p.u, p.on); }
        }";
    let [gpu, cpu] = on_gpu_and_cpu("gpu_math", src);
    assert!(gpu.status.success() && stderr(&gpu).is_empty(), "{}", stderr(&gpu));
    let [gpu, cpu] = [gpu, cpu].map(|output| String::from_utf8(output.stdout).unwrap());
    assert_eq!(gpu.lines().count(), 4096);
    assert!(gpu.lines().eq(cpu.lines()), "{:?}", gpu.lines().zip(cpu.lines()).find(|(gpu, cpu)| gpu != cpu));
}

#[test]
fn gpu_loops_use_what_is_around_them() {
    all_true(
        "gpu_captures",
        "struct V { a: f32, b: i32 }
         struct P { x: f32, y: f32 }
         struct T { v: f64 }
         comptime fn table() -> soa[T; 64] {
             let mut t = soa[T; 64]; for i in 0..64 { t[i].v = (i * i) as f64 / 4.0; } return t;
         }
         comptime let TABLE = table();
         fn look(i: usize) -> f64 { return TABLE[i % 64].v; }
         fn both(ps: &soa[P], i: usize, v: &V) -> f32 { return ps[i].x * v.a + v.b as f32; }
         fn part(ps: &mut soa[P], qs: &soa[P], v: V, on: bool, flag: &bool, scale: &V, more: &f32) {
             gpu for i in 0..ps.len {
                 if i == 998 { continue; }
                 if on && *flag {
                     let mut w = v; w.a += 1.0;
                     ps[i] = P { x: w.a, y: both(qs, i, &v) + scale.a + *more };
                 } else { ps[i].y = look(i) as f32; }
             }
         }
         fn total(ps: &soa[P]) -> i64 { let mut t: i64 = 0; gpu for p in ps { t += p.x as i64; } return t; }",
        "let mut ps = soa[P; 1000]; let mut qs = soa[P; 1000];
         for i in 0..qs.len { qs[i].x = i as f32; }
         let v = V { a: 1.5, b: 7 }; let s = V { a: 100.0, b: 0 }; let yes = true; let no = false; let more: f32 = 0.5;
         part(&mut ps, &qs, v, true, &yes, &s, &more);
         let first = ps[999]; let skipped = ps[998];
         part(&mut ps, &qs, v, true, &no, &s, &more);
         let mut nested: i64 = 0; parallel for i in 0..8 { nested += total(&qs); }
         let mut rounds: f64 = 0.0; for r in 0..100 { gpu for i in 0..64 { rounds += look(i + r); } }
         let mut product = 3; let mut left = 0; let from: i32 = -5;
         gpu for i in from..12 { if i > 0 { product *= i; } left -= 2; }
         gpu for i in 7..3 { product *= 5; left += 1; }
         let mut many: usize = 0; let big: usize = 5000001; gpu for i in 0..big { many += i; }",
        &[
            "first.x == 2.5 && first.y == 999.0 * 1.5 + 107.5",
            "skipped.x == 0.0 && skipped.y == 0.0",
            "ps[999].x == 2.5 && ps[999].y == (39 * 39) as f32 / 4.0",
            "nested == 8 * 499500",
            "rounds == 100.0 * 85344.0 / 4.0",
            "product == 119750400 && left == -34",
            "many == 12500002500000",
        ],
    );
}

#[test]
fn gpu_loops_really_run_on_the_gpu() {
    // A GPU adds up one result for each pass, in pairs. The CPU does it in 64 pieces, and rounds differently on the way.
    let src =
        "fn main() { let mut s: f32 = 0.0; gpu for i in 0..100000 { s += 1.0 / (i + 1) as f32; } print(s as f64); }";
    let [gpu, cpu] = on_gpu_and_cpu("gpu_used", src).map(|output| {
        assert!(output.status.success() && stderr(&output).is_empty(), "{}", stderr(&output));
        String::from_utf8(output.stdout).unwrap().trim().parse::<f64>().unwrap()
    });
    assert!((gpu - 12.090146).abs() < 1e-5 && (cpu - 12.090146).abs() < 1e-3, "{gpu} {cpu}");
    assert_eq!(gpu != cpu, has_gpu(), "{gpu} {cpu}");
}

#[test]
fn errors_on_the_gpu_look_like_all_others() {
    for (name, body, message, at) in [
        ("gpu_oob", "t += ps[i / 100].x;", "is out of range for length 10", "2:9"),
        ("gpu_div", "t += 1 / (i as i32 - 4000);", "division by zero", "2:6"),
        ("gpu_inner", "t += third(ps[0].x);", "division by zero", "1:54"),
    ] {
        let src = format!(
            "struct P {{ x: i32 }} fn third(x: i32) -> i32 {{ return 1 / x; }} fn main() {{ let ps = soa[P; 10]; let mut t = 0; gpu for i in 0..5000 {{\n{body} }} print(t); }}"
        );
        for output in on_gpu_and_cpu(name, &src) {
            let text = stderr(&output);
            assert_eq!((output.status.code(), text.matches("error:").count()), (Some(101), 1), "{text}");
            assert!(text.contains(message) && text.trim_end().ends_with(&format!("{name}.apx:{at}")), "{text}");
            assert!(output.stdout.is_empty());
        }
    }
}

#[test]
fn gpu_loops_only_copy_what_they_have_to() {
    let ir = llvm(
        "gpu_ir",
        "struct P { x: f32, y: f32 } fn f(ps: &mut soa[P], qs: &soa[P]) { gpu for i in 0..ps.len { ps[i].y = qs[i].x; } }
         fn main() { }",
    );
    let f = function(&ir, "define void @apx.f(", "\n}");
    let kinds: Vec<_> = (0..4)
        .map(|item| {
            let field = format!("ptr %gpu.0.items, i64 {item}, i32 2\n  store i64 ");
            f.split(&field).nth(1).unwrap_or_else(|| panic!("{field}\n{f}")).chars().next().unwrap()
        })
        .collect();
    // 1 to copy it in + 2 to copy it back + 4 because it can stay on the card
    assert_eq!(kinds, ['5', '7', '5', '5']);
    // Copying back changes memory that `qs` is only borrowed for.
    assert!(!f.lines().next().unwrap().contains("readonly"), "{f}");
    // The CPU uses the column in the branch and after the loop. In between, it stays on the card.
    let ir = llvm(
        "gpu_stay_ir",
        "struct P { x: f32 } fn f(ps: &mut soa[P]) { gpu for p in ps { p.x += 1.0; } }
         fn main() { let mut ps = soa[P; 9]; for i in 0..100 { f(&mut ps); if i == 50 { ps[1].x = 0.0; } } print(ps[0].x); }",
    );
    let main = function(&ir, "define void @apx.main(", "\n}");
    let blocks: Vec<_> = main
        .split(":\n")
        .zip(main.split(":\n").skip(1))
        .filter(|(_, code)| code.contains("@apx.gpu.host("))
        .map(|(before, _)| before.lines().last().unwrap().trim_end_matches(char::is_numeric))
        .collect();
    assert_eq!(blocks, ["if.then.", "for.end."], "{main}");
}

#[test]
fn powers_with_an_instruction_need_no_function() {
    let src = "struct P { x: f64, a: f64, b: f64, c: f64, d: f64 } comptime let TWO: f64 = 2.0;
        fn main() {
            let mut ps = soa[P; 5000]; let mut wrong = 0;
            for i in 0..ps.len { ps[i].x = i as f64 * 0.37 - 5.0; } ps[7].x = -1.0 / 0.0; ps[8].x = -0.0;
            LOOP p in &mut ps { p.a = pow(p.x, TWO); p.b = pow(p.x, 1.0); p.c = pow(p.x, -1.0); p.d = pow(p.x, 0.5); }
            for p in &ps {
                if p.a != p.x * p.x || p.b != p.x || p.c != 1.0 / p.x { wrong += 1; }
                if p.x < 0.0 && p.x > -1000.0 { if p.d == p.d { wrong += 1; } } else if p.d != sqrt(abs(p.x)) { wrong += 1; }
            }
            print(wrong, 1.0 / ps[8].d > 0.0);
        }";
    for each in ["for", "simd for", "gpu for"] {
        let (name, src) = (format!("powers_{}", each.replace(' ', "_")), src.replace("LOOP", each));
        for output in on_gpu_and_cpu(&name, &src) {
            assert_eq!((stderr(&output), String::from_utf8_lossy(&output.stdout).trim()), (String::new(), "0 true"));
        }
        let ir = llvm(&name, &src);
        assert!(ir.contains("call double @llvm.pow.f64(") && !ir.contains("call double @apx.rt.pow.f64("), "{ir}");
    }
}

#[test]
fn math_for_gpus_and_vectors_agrees_with_the_c_library() {
    let src = "struct V { x: f64, y: f64, sin: f64, cos: f64, exp: f64, ln: f64, pow: f64, rem: f64,
            s: f32, c: f32, e: f32, l: f32, p: f32, r: f32 }
        fn all(x: f64, y: f64) -> V {
            let a = x as f32; let b = y as f32;
            return V { x: x, y: y, sin: sin(x), cos: cos(x), exp: exp(x), ln: ln(x), pow: pow(x, y), rem: x % y,
                s: sin(a), c: cos(a), e: exp(a), l: ln(a), p: pow(a, b), r: a % b };
        }
        fn close(a: f64, b: f64, by: f64) -> bool {
            if a == b { return 1.0 / a == 1.0 / b; }
            return a != a && b != b || abs(a - b) <= abs(b) * by;
        }
        // The C library may turn a result below the smallest `f32` into zero.
        fn close32(a: f32, b: f32) -> bool {
            return close(a as f64, b as f64, 1.3e-7) || a != b && abs(a as f64 - b as f64) < 1.5e-45;
        }
        fn special(i: usize) -> f64 {
            let inf = 1.0 / 0.0;
            if i < 6 { return (i as f64 - 3.0) * 0.5; } if i == 6 { return inf; } if i == 7 { return -inf; }
            if i == 8 { return inf - inf; } if i == 9 { return -0.0; } if i == 10 { return 1e300; } if i == 11 { return -1e22; }
            if i == 12 { return 5e-324; } if i == 13 { return 9007199254740993.0; } if i == 14 { return 3.0; } return -7.0;
        }
        fn main() {
            let mut a = soa[V; 20000]; let mut wrong = 0; let mut h = 0.0;
            for i in 0..a.len {
                if i < 256 { a[i].x = special(i / 16); a[i].y = special(i % 16); continue; }
                a[i].x = (i as f64 - 9000.0) * 0.0371; a[i].y = (i * 7919 % 1000) as f64 * 0.021 - 7.3;
                if i % 3 == 0 { a[i].x = abs(a[i].x); } if i % 5 == 0 { a[i].x *= 1e7; } if i % 7 == 0 { a[i].x *= 1e200; }
            }
            let mut b = soa[V; 20000]; for i in 0..b.len { b[i] = a[i]; }
            LOOP i in 0..a.len { a[i] = all(a[i].x, a[i].y); }
            for i in 0..b.len {
                let v = one(b[i].x, b[i].y); let w = a[i];
                if !close(w.sin, v.sin, 1e-15) || !close(w.cos, v.cos, 1e-15) || !close(w.exp, v.exp, 1e-15) { wrong += 1; }
                if !close(w.ln, v.ln, 1e-15) || !close(w.pow, v.pow, 1e-15) || !close(w.rem, v.rem, 0.0) { wrong += 1; }
                if !close32(w.s, v.s) || !close32(w.c, v.c) || !close32(w.e, v.e) { wrong += 1; }
                if !close32(w.l, v.l) || !close32(w.p, v.p) { wrong += 1; }
                // Ends up different if a single result does.
                if w.sin == w.sin { h = h * 0.9 + w.sin; } if w.cos == w.cos { h = h * 0.9 + w.cos; }
                if abs(w.exp) < 9.0 { h = h * 0.9 + w.exp; } if abs(w.ln) < 999.0 { h = h * 0.9 + w.ln; }
                if abs(w.pow) < 9.0 { h = h * 0.9 + w.pow; }
                if i % 1000 == 999 { print(h, w.s, w.c, w.e, w.l, w.p); }
                if !close(w.r as f64, v.r as f64, 0.0) { wrong += 1; }
            }
            print(wrong);
        }";
    // One at a time, the CPU calls the C library.
    let all = &src[src.find("fn all").unwrap()..src.find("fn close(").unwrap()];
    let src = src.replace("fn main", &(all.replace("fn all", "fn one") + "fn main"));
    let [gpu, cpu] = ["gpu for", "gpu simd for"].map(|each| {
        let outputs = on_gpu_and_cpu(&each.replace(' ', "_"), &src.replace("LOOP", each));
        outputs.map(|output| {
            let text = String::from_utf8(output.stdout.clone()).unwrap();
            assert_eq!((stderr(&output), text.lines().last()), (String::new(), Some("0")), "{text}");
            text
        })
    });
    // Vectors calculate exactly what the GPU does.
    assert!(gpu[0] == cpu[0] && cpu[0] == cpu[1] && cpu[0].lines().count() == 21, "{gpu:?}\n{cpu:?}");
}

#[test]
fn gpu_loops_print_and_use_memory_and_recursion() {
    // 100000 lines are more than the first buffer can hold, so the loop runs twice, but only counts once.
    let src = "struct P { x: i64, y: f64 }
        fn walk(n: i64) -> i64 { if n <= 0 { return 7; } let r = walk(n - 1); return (r * 31 + n) ^ (r >> 3); }
        fn sum(ps: &soa[P]) -> i64 { let mut t: i64 = 0; parallel for p in ps { t += p.x; } return t; }
        fn main() {
            let mut ps = soa[P; 100000];
            for k in 0..2 {
                let mut n = 0;
                gpu for i in 0..ps.len {
                    let mut own = soa[P; 8];
                    for j in 0..8 { own[j].x = (i * j) as i64; if i % 8 == 3 && j == 3 { continue; } own[j].y = 0.5; }
                    ps[i].x += sum(&own) + walk(i as i64 % 90);
                    ps[i].y += own[i % 8].y;
                    print(i, ps[i].x, ps[i].y, i % 2 == 0, -1);
                    n += 1;
                }
                print(n, k);
                // Has nothing to print, so it must not print the lines of the last loop again.
                gpu for p in &mut ps { p.x += 1; }
            }
            // So many passes that the GPU gets them in more than two parts. Each has to run once.
            let mut many = soa[P; 3000000]; gpu for i in 0..many.len { many[i].x += i as i64; }
            let mut wrong = 0; for i in 0..many.len { if many[i].x != i as i64 { wrong += 1; } } print(wrong);
            // Too large for a GPU, so the CPU does this one.
            gpu for i in 0..100 { let mut own = soa[P; 100000]; own[i].x = 5; ps[i].x += sum(&own); }
            // Shows that the GPU still works, see `gpu_loops_really_run_on_the_gpu`.
            let mut s: f32 = 0.0; gpu for i in 0..100000 { s += 1.0 / (i + 1) as f32; } print(s as f64);
            // Too deep: this crashes the program on the GPU, but not on the CPU.
            gpu for i in 0..100 { ps[i].x += walk(20000 + i as i64); }
            let mut t: i64 = 0; for p in &ps { t = t * 3 + p.x; } print(t);
        }";
    let [gpu, cpu] = on_gpu_and_cpu("gpu_all", src).map(|output| {
        assert!(output.status.success() && stderr(&output).is_empty(), "{}", stderr(&output));
        let text = String::from_utf8(output.stdout).unwrap();
        let (sum, mut lines): (Vec<_>, Vec<_>) = text.lines().map(String::from).partition(|l| l.starts_with("12.09"));
        lines.sort();
        (sum, lines)
    });
    assert_eq!((gpu.0.len(), gpu.1.len()), (1, 200004));
    assert!(gpu.1 == cpu.1, "{:?}", gpu.1.iter().zip(&cpu.1).find(|(gpu, cpu)| gpu != cpu));
    assert_eq!(gpu.0 != cpu.0, has_gpu(), "{:?} {:?}", gpu.0, cpu.0);
}

#[test]
fn the_cpu_and_the_gpu_see_what_the_other_one_writes() {
    let src = "struct P { x: i64, y: i64, on: bool }
        struct S { a: i64, b: bool }
        fn add(ps: &mut soa[P], by: i64) { gpu for p in ps { p.x += by; } }
        fn sum(ps: &soa[P]) -> i64 { let mut t: i64 = 0; gpu for p in ps { t += p.x; } return t; }
        fn cpu_sum(ps: &soa[P]) -> i64 { let mut t: i64 = 0; for p in ps { t += p.x; } return t; }
        fn set(x: &mut i64, to: i64) { *x = to; }
        fn cpu_add(ps: &mut soa[P], by: i64) { for p in ps { p.x += by; } }
        fn mixed(ps: &mut soa[P]) -> i64 { add(ps, 1); return ps[0].x * 1000 + sum(ps); }
        fn early(ps: &mut soa[P], stop: bool) -> i64 {
            add(ps, 1); if stop { return ps[1].x; } let own = soa[P; 10]; return cpu_sum(ps) + sum(&own);
        }
        fn copy_all(to: &mut soa[P], from: &soa[P]) { gpu for i in 0..to.len { to[i] = from[i]; } }
        fn main() {
            let mut ps = soa[P; 100]; let mut qs = soa[P; 100];
            add(&mut ps, 5); ps[3].x = 100; add(&mut ps, 1); print(ps[3].x, ps[4].x);
            if true { let r = &mut ps[4].x; *r += 1; } print(sum(&ps));
            add(&mut ps, 1); set(&mut ps[5].x, 0); print(sum(&ps), cpu_sum(&ps));
            print(mixed(&mut ps), early(&mut ps, true), early(&mut ps, false));
            add(&mut ps, 1); parallel for p in &mut ps { p.x *= 2; p.y = p.x; } print(sum(&ps));
            add(&mut ps, 1); let mut t: i64 = 0; parallel for i in 0..100 { t += ps[i].x; } print(t, sum(&ps));
            add(&mut ps, 1); let mut u: i64 = 0; simd for p in &ps { u += p.x; } print(u);
            let mut n = 0; while ps[0].x < 60 { add(&mut ps, 7); n += 1; } print(n, ps[0].x);
            for i in ps[1].x..ps[1].x + 3 { add(&mut ps, 1); print(i, ps[1].x); }
            copy_all(&mut qs, &ps); add(&mut ps, 1); print(cpu_sum(&qs), cpu_sum(&ps), qs[7].y);
            ps[9] = P { x: 1, y: 2, on: true }; copy_all(&mut qs, &ps);
            let whole = qs[9]; print(whole.x, whole.y, whole.on, qs[8].on);
            for k in 0..5 { let mut own = soa[P; 50]; add(&mut own, k as i64); own[0].x += 1; print(sum(&own)); }
            let mut a: i64 = 0; for k in 0..3 { add(&mut ps, 1); if k == 1 { ps[2].x = 0; } a += ps[2].x; } print(a);
            let mut deep: i64 = 0;
            parallel for i in 0..8 {
                let mut own = soa[P; 20]; add(&mut own, i as i64); deep += sum(&own) + own[1].x + ps[0].x;
            }
            print(deep);
            let s = S { a: ps[0].x, b: ps[0].on || sum(&ps) > 0 }; print(s.a, s.b, min(ps[0].x, sum(&ps)));
            if sum(&ps) > 0 && ps[0].x > 0 { add(&mut ps, 1); } else { ps[0].x = 0; } print(ps[0].x);
            if true { let view = &ps; print(view[0].x, sum(view)); }
            add(&mut ps, 1); cpu_add(&mut ps, 10); print(sum(&ps));
        }";
    let expected = apex("gpu_shared_plain", "run", &src.replace("gpu for", "for"), &[]);
    for output in on_gpu_and_cpu("gpu_shared", src) {
        assert_eq!((stderr(&output), output.stdout == expected.stdout), (String::new(), true), "{output:?}");
    }
    assert_eq!(expected.stdout.iter().filter(|&&b| b == b'\n').count(), 24);
}
