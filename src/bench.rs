//! `apex bench`: times two C++ and up to three Apex versions of one simulation and compares their hot loops.

use std::collections::BTreeSet;
use std::io::{Error, Result};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use crate::source::Source;

const PARTICLES: usize = 100_000;
const STEPS: usize = 2_000;
const WARMUP_ROUNDS: usize = 1;
const ROUNDS: usize = 21;
/// Largest relative difference between two versions' energy. Vector lanes and threads add up the `f32`s in another order,
/// so the last digits differ. The particles themselves must end up in exactly the same place.
const TOLERANCE: f64 = 1e-4;

/// The others are compared with the first one. The last one only takes part if there is an NVIDIA GPU.
const NAMES: [&str; 5] = ["C++ AoS", "C++ Hand-Tuned SoA", "Apex SIMD", PARALLEL, GPU];
const PARALLEL: &str = "Apex Parallel + SIMD";
const GPU: &str = "Apex GPU";

fn source(name: &str) -> &'static str {
    match name {
        "C++ AoS" => include_str!("../benchmarks/particles_aos.cpp"),
        "C++ Hand-Tuned SoA" => include_str!("../benchmarks/particles_soa.cpp"),
        PARALLEL => include_str!("../benchmarks/particles_parallel.apx"),
        GPU => include_str!("../benchmarks/particles_gpu.apx"),
        _ => include_str!("../benchmarks/particles_simd.apx"),
    }
}

pub fn run() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("apex-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let result = compare(&dir);
    std::fs::remove_dir_all(&dir)?;
    result
}

fn compare(dir: &Path) -> Result<()> {
    // Comes with NVIDIA's driver.
    let has_gpu = Command::new("nvidia-smi").output().is_ok_and(|output| output.status.success());
    let names = if has_gpu { &NAMES[..] } else { &NAMES[..4] };
    println!("Compiling {} versions with -O3 -march=native ...", names.len());
    let mut loops = Vec::new();
    for (i, &name) in names.iter().enumerate() {
        build(name, source(name), &program(dir, i))?;
        // The CPU only waits for the GPU, so there is nothing to compare.
        if name == GPU {
            continue;
        }
        let assembly = format!("{}.s", program(dir, i));
        build(name, source(name), &assembly)?;
        let hot = hot_loop(&std::fs::read_to_string(assembly)?);
        loops.push(hot.ok_or_else(|| Error::other(format!("cannot find the loop of `step` in {name}")))?);
    }

    let empty = dir.join("empty.exe").to_string_lossy().into_owned();
    crate::clang("clang++", "c++", "int main() {}", &[], &empty, false)?;

    println!("Running {WARMUP_ROUNDS} warmup and {ROUNDS} timed rounds of {PARTICLES} particles x {STEPS} steps ...");
    println!("{PARALLEL} may use every core, {GPU} the graphics card, the others are held to one core.");
    let all_cores = processors::allowed();
    let mut times = vec![Vec::new(); names.len()];
    let mut startups = times.clone();
    let mut results = vec![Vec::new(); names.len()];
    let mut pinned = true;
    for round in 0..WARMUP_ROUNDS + ROUNDS {
        // Each round starts with another version, so none always runs in the wake of the same neighbour.
        for i in (0..names.len()).map(|i| (i + round) % names.len()) {
            // Intel numbers its fast cores first. The very first one also handles most of the interrupts.
            pinned &= processors::allow(if [PARALLEL, GPU].contains(&names[i]) { all_cores } else { 1 << 2 });
            let start = Instant::now();
            Command::new(&empty).output()?;
            let startup = start.elapsed();
            results[i] = numbers(&program(dir, i))?;
            if round >= WARMUP_ROUNDS {
                startups[i].push(startup.as_secs_f64() * 1000.0);
                times[i].push((start.elapsed() - startup).as_secs_f64() * 1000.0);
            }
        }
    }
    if !pinned {
        println!("Could not control which cores the programs run on, so expect the times to vary more.");
    }

    for (name, hot) in names.iter().zip(&loops) {
        println!("\nHot loop of {name}:");
        hot.iter().for_each(|line| println!("    {line}"));
    }
    print_instructions(&names[..loops.len()], &loops);
    print_results(names, &results)?;
    print_times(names, &mut times, &mut startups);
    Ok(())
}

/// Which processors this thread, and so the programs it starts, may use, as a bit mask. A CPU with fast and slow cores
/// otherwise gives times up to five times apart, depending on where the system puts each run.
#[cfg(windows)]
mod processors {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessAffinityMask(process: *mut std::ffi::c_void, mask: *mut usize, system: *mut usize) -> i32;
        fn SetProcessAffinityMask(process: *mut std::ffi::c_void, mask: usize) -> i32;
    }

    pub fn allowed() -> usize {
        let mut mask = 0;
        // SAFETY: both pointers are to live variables, and the handle of the current process is always valid.
        unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut mask, &mut 0) };
        mask
    }

    pub fn allow(mask: usize) -> bool {
        // SAFETY: both only take plain values, and the handle of the current process is always valid.
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) != 0 }
    }
}

#[cfg(not(windows))]
mod processors {
    unsafe extern "C" {
        fn sched_getaffinity(thread: i32, size: usize, set: *mut [usize; 16]) -> i32;
        fn sched_setaffinity(thread: i32, size: usize, set: *const [usize; 16]) -> i32;
    }

    pub fn allowed() -> usize {
        let mut set = [0; 16];
        // SAFETY: `set` is as large as the size says, and 0 is the current thread.
        unsafe { sched_getaffinity(0, size_of_val(&set), &mut set) };
        set[0]
    }

    pub fn allow(mask: usize) -> bool {
        let mut set = [0; 16];
        set[0] = mask;
        // SAFETY: `set` is as large as the size says, and 0 is the current thread.
        unsafe { sched_setaffinity(0, size_of_val(&set), &set) == 0 }
    }
}

fn program(dir: &Path, version: usize) -> String {
    dir.join(format!("version{version}.exe")).to_string_lossy().into_owned()
}

fn build(name: &str, source: &str, out: &str) -> Result<()> {
    if !name.starts_with("Apex") {
        return crate::clang("clang++", "c++", source, &[], out, out.ends_with(".s"));
    }
    let path = "benchmarks";
    let source = Source::new(path, source);
    let llvm = crate::compile("build", path, &source)
        .map_err(|errors| Error::other(errors.iter().map(|e| source.render(e)).collect::<Vec<_>>().join("\n")))?;
    let llvm = crate::embed_gpu(llvm.expect("`build` always generates code"))?;
    crate::build_native(&llvm, &[], out)
}

/// Runs a program that prints one number per line.
fn numbers(program: &str) -> Result<Vec<f64>> {
    let output = Command::new(program).output()?;
    let numbers =
        String::from_utf8_lossy(&output.stdout).lines().map(|l| l.trim().parse().ok()).collect::<Option<Vec<_>>>();
    numbers
        .filter(|n| output.status.success() && !n.is_empty())
        .ok_or_else(|| Error::other(format!("{program} failed")))
}

/// Whether two versions printed the same final state and, within `TOLERANCE`, the same energy. Never true for a NaN.
fn agree(a: &[f64], b: &[f64]) -> bool {
    matches!((a, b), ([energy, spread], [other, same]) if difference(*energy, *other) <= TOLERANCE && spread == same)
}

fn difference(a: f64, b: f64) -> f64 {
    ((a - b) / a).abs()
}

// ---- Assembly ----

/// Instructions of the innermost loop in `step` with the widest vectors, and of those the longest: the main loop, not
/// the leftovers after it. A parallel loop has a function of its own, which also has `step` in its name.
fn hot_loop(assembly: &str) -> Option<Vec<String>> {
    let is_label = |line: &str| line.ends_with(':') && !line.starts_with(char::is_whitespace);
    let mut in_step = false;
    let mut labels = Vec::new();
    let mut code: Vec<String> = Vec::new();
    let mut best: Option<Vec<String>> = None;
    // Where the last of the loops so far starts. A loop that starts before it, but ends after it, is around it.
    let mut last_start = 0;
    for line in assembly.lines().map(|l| l.split('#').next().unwrap_or("").trim_end()) {
        if is_label(line) {
            if !line.starts_with('.') {
                in_step = line.contains("step");
            }
            labels.push((line.trim_end_matches(':').to_string(), code.len()));
            continue;
        }
        let line = line.trim().replace('\t', " ");
        if !in_step || line.is_empty() || line.starts_with('.') {
            continue;
        }
        let target = line.split_once(' ').filter(|(name, _)| name.starts_with('j')).map(|(_, target)| target.trim());
        let start = labels.iter().find(|(label, _)| Some(label.as_str()) == target).map(|&(_, start)| start);
        code.push(line);
        if let Some(start) = start.filter(|&start| start >= last_start) {
            last_start = start;
            let found = &code[start..];
            if best.as_ref().is_none_or(|best| (lanes(found), found.len()) > (lanes(best), best.len())) {
                best = Some(found.to_vec());
            }
        }
    }
    best.filter(|hot| particles_per_pass(hot) > 0)
}

/// Floats handled by one instruction: 1 for the scalar `...ss` forms.
fn width(line: &str) -> usize {
    match line {
        _ if !mnemonic(line).ends_with("ps") => 1,
        _ if line.contains("%zmm") => 16,
        _ if line.contains("%ymm") => 8,
        _ => 4,
    }
}

fn square_roots(hot: &[String]) -> impl Iterator<Item = usize> {
    hot.iter().filter(|l| mnemonic(l).contains("sqrt")).map(|l| width(l))
}

fn lanes(hot: &[String]) -> usize {
    square_roots(hot).max().unwrap_or(0)
}

/// The benchmark takes exactly one square root per particle, so counting those counts the particles.
fn particles_per_pass(hot: &[String]) -> usize {
    square_roots(hot).sum()
}

/// `vfmadd231ps` and its reordered forms all count as `vfmaddps`.
fn mnemonic(line: &str) -> String {
    let name = line.split(' ').next().unwrap_or("");
    if name.starts_with("vf") { name.replace(|c: char| c.is_ascii_digit(), "") } else { name.into() }
}

// ---- Tables ----

fn print_row(label: &str, cells: impl IntoIterator<Item = String>) {
    let cells: String = cells.into_iter().map(|c| format!("{c:>22}")).collect();
    println!("{label:<26}{cells}");
}

fn print_header(title: &str, names: &[&str]) {
    println!();
    print_row(title, names.iter().map(|name| name.to_string()));
    println!("{}", "-".repeat(26 + 22 * names.len()));
}

fn print_instructions(names: &[&str], loops: &[Vec<String>]) {
    print_header("Hot loop", names);
    print_row(
        "SIMD registers",
        loops.iter().map(|hot| match lanes(hot) {
            1 => "none (scalar)".into(),
            n => format!(
                "{} ({n} floats)",
                if n == 16 {
                    "zmm"
                } else if n == 8 {
                    "ymm"
                } else {
                    "xmm"
                }
            ),
        }),
    );
    print_row("Particles per pass", loops.iter().map(|hot| particles_per_pass(hot).to_string()));
    print_row("Instructions per pass", loops.iter().map(|hot| hot.len().to_string()));
    let per_particle = |hot: &Vec<String>| format!("{:.2}", hot.len() as f64 / particles_per_pass(hot) as f64);
    print_row("Instructions per particle", loops.iter().map(per_particle));
    let names: BTreeSet<String> = loops.iter().flatten().map(|l| mnemonic(l)).collect();
    // Vector instructions first.
    for name in names.iter().filter(|n| n.starts_with('v')).chain(names.iter().filter(|n| !n.starts_with('v'))) {
        print_row(
            &format!("  {name}"),
            loops.iter().map(|hot| match hot.iter().filter(|l| mnemonic(l) == *name).count() {
                0 => "-".into(),
                n => n.to_string(),
            }),
        );
    }
}

fn print_results(names: &[&str], results: &[Vec<f64>]) -> Result<()> {
    print_header("Results", names);
    for (i, label) in ["Energy, all steps", "Final spread"].iter().enumerate() {
        print_row(label, results.iter().map(|r| r.get(i).map_or("missing".into(), |n| format!("{n:.4}"))));
    }
    let energy = |r: &[f64]| r.first().copied().unwrap_or(f64::NAN);
    let differences = results.iter().map(|r| format!("{:.1e}", difference(energy(&results[0]), energy(r))));
    print_row("Energy vs C++ AoS", differences);
    let same = |r: &Vec<f64>| if r.get(1) == results[0].get(1) { "identical" } else { "different" };
    print_row("Spread vs C++ AoS", results.iter().map(|r| same(r).into()));
    if !results.iter().all(|r| agree(&results[0], r)) {
        return Err(Error::other("the versions do not agree on the results, so the times mean nothing"));
    }
    Ok(())
}

fn print_times(names: &[&str], times: &mut [Vec<f64>], startups: &mut [Vec<f64>]) {
    times.iter_mut().chain(startups.iter_mut()).for_each(|t| t.sort_by(f64::total_cmp));
    let medians = |times: &[Vec<f64>]| times.iter().map(|t| t[t.len() / 2]).collect::<Vec<_>>();
    let throughput = |times: &[f64]| {
        let updates = (PARTICLES * STEPS) as f64 / 1e6;
        print_row("Million particles/s", times.iter().map(|t| format!("{:.0}", updates / t * 1000.0)));
    };
    let milliseconds = |label: &str, times: &[f64]| print_row(label, times.iter().map(|t| format!("{t:.1}")));
    let speedups = |times: &[f64]| {
        for (name, base) in names.iter().zip(times).take(2) {
            print_row(&format!("vs {name}"), times.iter().map(|t| format!("{:.2}x", base / t)));
        }
    };

    print_header("Whole program", names);
    let whole = medians(times);
    milliseconds("Median, ms", &whole);
    milliseconds("Fastest, ms", &times.iter().map(|t| t[0]).collect::<Vec<_>>());
    milliseconds("Slowest, ms", &times.iter().map(|t| t[t.len() - 1]).collect::<Vec<_>>());
    throughput(&whole);
    speedups(&whole);

    print_header("Without process startup", names);
    let startup = medians(startups);
    let work: Vec<_> = whole.iter().zip(&startup).map(|(whole, startup)| whole - startup).collect();
    milliseconds("Empty program, ms", &startup);
    milliseconds("Median minus that, ms", &work);
    throughput(&work);
    speedups(&work);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_agree_with_each_other_and_with_the_constants() {
        let dir = std::env::temp_dir().join(format!("apex-bench-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // One word is the whole difference between the Apex programs, apart from the first comment.
        let [simd, parallel, gpu] = ["Apex SIMD", PARALLEL, GPU].map(|name| source(name).split_once('\n').unwrap().1);
        assert_eq!(simd.replace("simd for", "parallel simd for"), parallel);
        assert_eq!(simd.replace("simd for", "gpu simd for"), gpu);
        let results: Vec<_> = NAMES
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let source = source(name);
                assert!(source.contains(&PARTICLES.to_string()), "{name}");
                assert_eq!(source.matches(&STEPS.to_string()).count(), 1, "{name}");
                build(name, &source.replace(&STEPS.to_string(), "20"), &program(&dir, i)).unwrap();
                numbers(&program(&dir, i)).unwrap()
            })
            .collect();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(results.iter().all(|r| agree(&results[0], r)), "{results:?}");
    }

    #[test]
    fn agreement() {
        assert!(agree(&[100.0, 2.0], &[100.005, 2.0]));
        for other in [&[100.1, 2.0][..], &[100.0, 2.0000001], &[f64::NAN, 2.0], &[100.0, f64::NAN], &[100.0], &[]] {
            assert!(!agree(&[100.0, 2.0], other), "{other:?}");
        }
        assert!(!agree(&[f64::NAN, f64::NAN], &[f64::NAN, f64::NAN]));
    }

    #[test]
    fn finds_the_main_loop() {
        let assembly = "\"?other@@YAXXZ\":\n.LBB0_1:\n\tvsqrtps\t%zmm0, %zmm0\n\tjne\t.LBB0_1\n\
            \"?step@@YAMM@Z\":                         # @step\n# %bb.0:\n\tcmpq\t$8, %rax\n\tjb\t.LBB1_3\n\
            .LBB1_2:                                # =>This Inner Loop\n\tvsqrtps\t(%rcx), %ymm1\n\tvsqrtps\t32(%rcx), %ymm2\n\
            \tvfmadd231ps\t%ymm1, %ymm2, %ymm3        # ymm3 = ...\n\tvfmadd213ps\t%ymm1, %ymm2, %ymm3\n\tjne\t.LBB1_2\n\
            .LBB1_3:\n\t.p2align\t4\n\tvsqrtss\t%xmm1, %xmm1, %xmm1\n\taddq\t$1, %rax\n\taddq\t$1, %rcx\n\taddq\t$1, %rdx\n\tcmpq\t%rax, %rcx\n\tjne\t.LBB1_3\n\tretq\n\
            main:\n.LBB2_1:\n\tvsqrtps\t%zmm0, %zmm0\n\tjne\t.LBB2_1\n";
        let hot = hot_loop(assembly).unwrap();
        assert_eq!((hot.len(), lanes(&hot), particles_per_pass(&hot)), (5, 8, 16), "{hot:?}");
        assert_eq!(hot.iter().filter(|l| mnemonic(l) == "vfmaddps").count(), 2);
        // A loop around the main one is longer, but does not count.
        let around = assembly
            .replace("\n.LBB1_2:", "\n.LBB1_9:\n\tincq\t%rsi\n.LBB1_2:")
            .replace("\n.LBB1_3:", "\n\tcmpq\t$9, %rsi\n\tjne\t.LBB1_9\n.LBB1_3:");
        assert_ne!(around, assembly);
        assert_eq!(hot_loop(&around), Some(hot));
        // The widest loop counts, whichever of the functions it is in.
        let parallel = format!("{assembly}apx.step.parallel.0:\n.LBB3_1:\n\tvsqrtps\t%zmm0, %zmm0\n\tjne\t.LBB3_1\n");
        assert_eq!(hot_loop(&parallel).map(|hot| lanes(&hot)), Some(16));
    }
}
