# Apex

Apex is a small systems language for loops over a lot of data. You write code that looks like Rust, one struct at a
time, and the compiler stores, vectorizes and threads it the way an expert would do by hand in C++.

```rust
struct Particle {
    x: f32,
    vx: f32,
    mass: f32,
}

fn step(particles: &mut soa[Particle], dt: f32) -> f32 {
    let mut energy: f32 = 0.0;
    parallel simd for p in particles {
        p.x += p.vx * dt;
        energy += 0.5 * p.mass * p.vx * p.vx;
    }
    return energy;
}

fn main() {
    let mut particles = soa[Particle; 100000];
    for p in particles {
        p.vx = 1.0;
        p.mass = 2.0;
    }
    print(step(&mut particles, 0.01));
}
```

- **`soa[T; N]`** stores each field in its own array, but you still write `p.x`.
- **`simd for`** uses vector instructions, **`parallel for`** uses all CPU cores, and they combine.
- **Borrow checking** proves that two mutable references never overlap. LLVM gets to know that, which is what makes the
  rest fast. It also makes data races a compile error.
- **`comptime`** runs code inside the compiler and leaves only the result in the program.

## Getting started

Apex runs on 64-bit Windows and needs:

- [Rust](https://rustup.rs), to build the compiler
- Clang: `winget install LLVM.LLVM`
- Visual Studio Build Tools with the Windows SDK, for the linker and the C library

```text
cargo build --release
target\release\apex run benchmarks\particles_simd.apx
```

| Command | What it does |
|---|---|
| `apex run file.apx` | Builds the program and runs it |
| `apex build file.apx -o out.exe` | Builds the program |
| `apex check file.apx` | Only reports errors, all of them at once |
| `apex emit-llvm file.apx` | Prints the generated LLVM IR, or writes it with `-o out.ll` |
| `apex emit-asm file.apx` | Prints the final assembly, or writes it with `-o out.s` |
| `apex tokens file.apx`, `apex parse file.apx` | Show what the first two compiler stages see |
| `apex bench` | Runs the benchmark below |

Programs are compiled with `-O3 -march=native`, so they are meant for the computer that built them.

## Benchmark

100,000 particles orbit a heavy mass for 2,000 steps: 200 million updates, each with a square root, a division, fused
multiply-adds and a share in the total energy.

| | C++ AoS | C++ hand-tuned SoA | Apex SIMD | Apex parallel + SIMD |
|---|---:|---:|---:|---:|
| Source in [`benchmarks`](benchmarks) | `particles_aos.cpp` | `particles_soa.cpp` | `particles_simd.apx` | `particles_parallel.apx` |
| Fast cores used | 1 | 1 | 1 | 8 |
| **Whole program**, median | 532.0 ms | 121.7 ms | 121.2 ms | 41.3 ms |
| Million particles/s | 376 | 1643 | 1650 | 4846 |
| Speedup over C++ AoS | 1.00x | 4.37x | 4.39x | 12.89x |
| Speedup over C++ SoA | 0.23x | 1.00x | 1.00x | 2.95x |
| **Without process startup** | 518.6 ms | 107.5 ms | 107.0 ms | 18.5 ms |
| Million particles/s | 386 | 1860 | 1869 | 10782 |
| Speedup over C++ AoS | 1.00x | 4.82x | 4.85x | 27.96x |
| Speedup over C++ SoA | 0.21x | 1.00x | 1.00x | 5.80x |

Intel Core i7-14700F, Windows 11, Clang 23.1.7, median of 21 runs.

The hot loop of each version, as `apex bench` finds it in the assembly:

| | C++ AoS | C++ hand-tuned SoA | Apex SIMD | Apex parallel + SIMD |
|---|---:|---:|---:|---:|
| Registers | scalar | `ymm`, 8 floats | `ymm`, 8 floats | `ymm`, 8 floats |
| Instructions per particle | 34.00 | 4.25 | 4.25 | 4.25 |
| `vsqrtps` / `vdivps` | - | 1 / 1 | 1 / 1 | 1 / 1 |
| `vfmadd` / `vfmsub` / `vfnmadd` (`ps`) | - | 8 / 1 / 3 | 8 / 1 / 3 | 8 / 1 / 3 |

All four versions do the same math. `apex bench` only prints times if every particle ends up in exactly the same place
in all of them. The energy may differ by up to 0.01%, because lanes and threads add up 32-bit floats in another order;
in this run it was 0.0015%.

What this does and does not show:

- **On one core, Apex matches hand-tuned C++. It does not beat it.** Both loops come down to the same instructions. The
  gain is over the C++ most people write first, a `std::vector` of structs. The tuned version needs separate aligned
  arrays, `__restrict` and a pragma; in Apex the plain loop is enough.
- **The parallel version uses 8 cores against 1.** C++ with threads would gain from them too; that was not measured.
- **Starting a process takes 13 to 23 ms on this PC**, a large part of the fastest version's time. That is why both views
  are in the table. Judged by 8,000 extra steps, the parallel loop is 7.0 times as fast as the SIMD loop.
- Single runs were up to 28% slower than the median.

## The language

### Types and variables

`i32`, `i64`, `usize`, `f32`, `f64`, `bool`, structs, `soa[T; N]`, and the borrows `&T` and `&mut T`. Variables cannot
change unless they are declared with `let mut`. Numbers never convert by themselves; use `as`.

Every operation has a defined result. Integers wrap around, float-to-integer casts stop at the nearest limit, and a bad
index or an integer division by zero ends the program with a message and exit code 101.

### `soa` and borrows

A `soa` is created in a `let` and passed around as a borrow. There can be any number of `&` borrows, or one `&mut`. A
borrow lasts until the end of its block, and borrowing one part of a variable borrows all of it.

```rust
struct Point {
    x: f32,
    y: f32,
}

fn add(to: &mut soa[Point], from: &soa[Point]) {
    simd for i in 0..to.len {
        to[i].x += from[i].x;
        to[i].y += from[i].y;
    }
}

fn main() {
    let mut a = soa[Point; 1000];
    let mut b = soa[Point; 1000];
    b[7].y = 1.5;
    add(&mut a, &b);
    print(a[7].y);
    // add(&mut a, &a) does not compile: `a` is already mutably borrowed.
}
```

Because of that rule, `to` and `from` cannot overlap. The compiler passes this on to LLVM by marking each of the four
column pointers `noalias`, like `__restrict` in C++, but checked.

### `simd for`

Runs several passes at once in vector registers. In return:

- Variables from outside the loop can only change with `+=`, `-=` or `*=`, and can only be read after the loop.
- Float sums may be added up in a different order. Ordinary loops never do that.
- There is no `break`, `continue`, `return`, `print` or inner loop.
- **Indexes are not checked.** `simd for p in particles` is always safe; with `simd for i in 0..n`, make sure that `n`
  fits.

Floats are rounded after every operation. For a fused multiply-add, which is faster and more precise, write `fma`.

### `parallel for`

Spreads the passes over the CPU cores, using threads that stay ready between loops. A thread may only write to its own
variables and to the element at the loop's own index, and nothing else may read what the loop writes:

```rust
struct Body {
    x: f32,
    mass: f32,
    pull: f32,
}

fn forces(bodies: &soa[Body], out: &mut soa[Body]) {
    parallel for i in 0..bodies.len {
        let mut pull: f32 = 0.0;
        simd for b in bodies {
            let d = b.x - bodies[i].x;
            pull += b.mass * d / (abs(d * d * d) + 0.01);
        }
        out[i].pull = pull;
    }
}
```

- Work is always cut into the same 64 pieces and added up in the same order, so results do not depend on the number of
  cores.
- Starting a loop takes about 2 microseconds, so very short loops are faster without `parallel`.
- On a CPU with fast and slow cores, the slow ones join once a loop has run for about 50 microseconds. They made long
  loops about 20% faster, but in short ones they only got in the way: with them, the benchmark above was slower than on a
  single fast core.
- A parallel loop inside a function that was itself called from one runs on a single core.

### `comptime`

- `comptime let` is a constant: a number, a struct or a whole table. It can be used as the length of a `soa`.
- `comptime { ... }` is a block that is replaced by its last value.
- `comptime fn` can be used in both. Calls with only constant arguments are always replaced by their result; other calls
  run in the program like those of any function.

```rust
struct Wave {
    sine: f32,
}

comptime let SIZE: usize = 1 << 8;
comptime let WAVE = wave();

comptime fn wave() -> soa[Wave; SIZE] {
    let mut table = soa[Wave; SIZE];
    for i in 0..SIZE {
        table[i].sine = sin(i as f32 * 6.2831855 / SIZE as f32);
    }
    return table;
}

fn main() {
    let sum = comptime {
        let mut sum = 0;
        for i in 0..101 {
            sum += i as i32;
        }
        sum
    };
    print(SIZE, WAVE[64].sine, sum);
}
```

A mistake that shows up during the calculation, such as a division by zero, is a compile error.

### Built-in functions

| Function | Works on |
|---|---|
| `sqrt` `floor` `ceil` `sin` `cos` `exp` `ln` `pow(x, y)` | floats |
| `fma(a, b, c)`: `a * b + c`, rounded once | floats |
| `abs` `min(a, b)` `max(a, b)` | all numbers |
| `print(a, b, ...)`: one line with spaces in between | numbers and `bool`s |
| `print_f32` `print_f64` `print_i64` | one value of that type |

### Errors

The compiler reports every independent mistake in one go, and leaves out the ones that only follow from another:

```text
error: another thread could be changing this: since this `parallel for` writes to `cells`, it may only use the element at the loop's own index
 --> blur.apx:5:26
  |
5 |         cells[i].value = cells[i - 1].value * 0.5;
  |                          ^^^^^^^^^^^^^^^^^^

error: expected `f32`, found `i32`; convert it with `as`
 --> blur.apx:7:22
  |
7 |     let scale: f32 = weight;
  |                      ^^^^^^
```

Syntax errors are reported first. Types and borrows are only checked once there are none.

## Current limits

- Windows only. The thread pool and the error output call Windows functions.
- No strings, modules, generics, enums or arrays other than `soa`. A `soa` has a fixed length and only holds structs of
  numbers and `bool`s.
- `parallel for` can only write at the loop's own index, so filling a matrix row by row is not possible yet.
- `sin`, `cos`, `exp`, `ln` and `pow` have no vector version, so they slow a `simd for` down.
- Compile-time code stops after 50 million steps.

## How it works

| File | Stage |
|---|---|
| `src/lexer.rs` | Text to tokens |
| `src/parser.rs`, `src/ast.rs` | Tokens to a syntax tree |
| `src/sema.rs`, `src/ir.rs` | Type and borrow checking, to a typed tree |
| `src/comptime.rs` | Interpreter for `comptime` |
| `src/codegen.rs` | Typed tree to LLVM IR, and the runtime with the thread pool |
| `src/main.rs`, `src/bench.rs` | Commands, running Clang, the benchmark |

`cargo test` runs the unit tests, and builds and runs real programs with Clang, including every example on this page. It
needs a CPU with AVX and FMA. The compiler itself has no dependencies.

## License

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Apex is free to use, change and share under the [MIT License](LICENSE).
