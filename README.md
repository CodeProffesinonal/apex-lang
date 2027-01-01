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
- **`simd for`** uses vector instructions, **`parallel for`** uses all CPU cores, and they combine. **`gpu for`** runs
  the same loop on an NVIDIA graphics card.
- **Borrow checking** proves that two mutable references never overlap. LLVM gets to know that, which is what makes the
  rest fast. It also makes data races a compile error.
- **`comptime`** runs code inside the compiler and leaves only the result in the program.
- **Everyday programs** need no C: there are lists that grow, `enum` and `match`, text, files, keyboard input and program
  arguments.
- **`extern`** calls the operating system and C libraries. That is enough for a whole
  [window with buttons and sliders](examples/playground.apx), written only in Apex.

## Getting started

Apex runs on 64-bit Windows and Linux with an x86 processor, and needs:

- [Rust](https://rustup.rs), to build the compiler
- Clang: `winget install LLVM.LLVM` on Windows, `sudo apt install clang` on Debian and Ubuntu
- On Windows also the Visual Studio Build Tools with the Windows SDK, for the linker and the C library

```text
cargo build --release
target/release/apex run examples/hello.apx
target/release/apex run examples/words.apx README.md 5
target/release/apex run benchmarks/particles_simd.apx
target/release/apex run examples/playground.apx
```

[`examples/words.apx`](examples/words.apx) prints the most common words of a file.

The playground opens a window in which 300,000 particles fly around the mouse. It only works on Windows.
[`examples/gui.apx`](examples/gui.apx) has the window, buttons and sliders, and other programs can import it too.

`gpu for` only needs NVIDIA's normal graphics driver, not CUDA. Programs that use it also run without a GPU.

| Command | What it does |
|---|---|
| `apex run file.apx` | Builds the program and runs it. Everything after the file is passed on to the program |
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

| | C++ AoS | C++ hand-tuned SoA | Apex SIMD | Apex parallel + SIMD | Apex GPU |
|---|---:|---:|---:|---:|---:|
| Source in [`benchmarks`](benchmarks) | `particles_aos.cpp` | `particles_soa.cpp` | `particles_simd.apx` | `particles_parallel.apx` | `particles_gpu.apx` |
| Runs on | 1 core | 1 core | 1 core | 20 cores (8 fast, 12 slow) | graphics card |
| **Whole program**, median | 502.3 ms | 81.6 ms | 78.6 ms | 21.0 ms | 90.4 ms |
| Million particles/s | 398 | 2450 | 2543 | 9514 | 2214 |
| Speedup over C++ AoS | 1.00x | 6.15x | 6.39x | 23.90x | 5.56x |
| Speedup over C++ SoA | 0.16x | 1.00x | 1.04x | 3.88x | 0.90x |
| **Without process startup** | 489.8 ms | 69.3 ms | 66.2 ms | 10.2 ms | 79.7 ms |
| Million particles/s | 408 | 2887 | 3020 | 19694 | 2508 |
| Speedup over C++ AoS | 1.00x | 7.07x | 7.40x | 48.23x | 6.14x |
| Speedup over C++ SoA | 0.14x | 1.00x | 1.05x | 6.82x | 0.87x |

Intel Core i7-14700F, NVIDIA GeForce RTX 5070, Windows 11, Clang 23.1.7, median of 21 runs.

Nearly all of the GPU's time here is the driver starting up, which takes about 70 ms once per program. With **200,000
steps** instead of 2,000, the picture is another one:

| 200,000 steps | C++ AoS | C++ hand-tuned SoA | Apex SIMD | Apex parallel + SIMD | Apex GPU |
|---|---:|---:|---:|---:|---:|
| Without process startup | 49.7 s | 7.0 s | 6.8 s | 0.81 s | 0.15 s |
| Speedup over C++ AoS | 1x | 7x | 7x | 61x | 333x |

The first three ran once, the other two are the median of 5 runs.

The hot loop of each version, as `apex bench` finds it in the assembly:

| | C++ AoS | C++ hand-tuned SoA | Apex SIMD | Apex parallel + SIMD |
|---|---:|---:|---:|---:|
| Registers | scalar | `ymm`, 8 floats | `ymm`, 8 floats | `ymm`, 8 floats |
| Instructions per particle | 34.00 | 4.25 | 4.25 | 4.25 |
| `vsqrtps` / `vdivps` | - | 1 / 1 | 1 / 1 | 1 / 1 |
| `vfmadd` / `vfmsub` / `vfnmadd` (`ps`) | - | 8 / 1 / 3 | 8 / 1 / 3 | 8 / 1 / 3 |

All versions do the same math. `apex bench` only prints times if every particle ends up in exactly the same place
in all of them. The energy may differ by up to 0.01%, because lanes, threads and GPUs add up 32-bit floats in another order;
in this run it was 0.0015%.

What this does and does not show:

- **On one core, Apex matches hand-tuned C++.** The hot loops have the same instructions, and the 5% between them is
  within what changes from run to run. The gain is over the C++ most people write first: a `std::vector` of structs that
  moves every particle one step at a time. The tuned version needs separate aligned arrays, `__restrict`, a pragma and
  [batches](#simd-for) cut by hand. In Apex the plain loop is enough.
- **The parallel version uses all cores against 1, and the GPU version a graphics card.** C++ with threads or CUDA would
  gain from them too; that was not measured.
- **The GPU only pays off for long work.** On the 2,000 steps it was slower than one core with SIMD. The more there is
  to compute for each element, the less its startup and the copying matter.
- **Starting a process takes 11 to 13 ms on this PC**, about half of the fastest version's time. That is why both views
  are in the first table.
- Single runs were up to 86% slower than the median, and where a hot loop happens to end up in memory can make a
  difference of about 10%.

## The language

### Types and variables

`u8`, `i32`, `i64`, `usize`, `f32`, `f64`, `bool`, `str`, structs, enums, `soa[T; N]`, and the borrows `&T` and `&mut T`.
Variables cannot change unless they are declared with `let mut`. Numbers never convert by themselves; use `as`.

An `if` can also be a value: `let size = if big { 10 } else { 5 };`. It then needs an `else`, and each branch is a single
value. Only the branch that is used gets computed.

Every operation has a defined result. Integers wrap around, float-to-integer casts stop at the nearest limit, and a bad
index or an integer division by zero ends the program with a message and exit code 101.

Every operator for numbers also has a short form, such as `x += 1`, `flags |= 4` or `n <<= 2`.

Checking indexes costs little: an ordinary `for` without another loop inside looks at the first and the last one before
it starts. If they and everything between them are in range, as with `grid[y * width + x]`, it runs without checks.

### `enum` and `match`

An `enum` is one of several names. `match` picks the first case that fits, as a statement or as a value:

```rust
enum Size {
    Small,
    Medium,
    Large,
}

fn size(liters: i32) -> Size {
    return match liters {
        0..=2 => Size.Small,
        3 | 4 | 5 => Size.Medium,
        _ => Size.Large,
    };
}

fn main() {
    match size(4) {
        Size.Small => print("fits in a pocket"),
        Size.Medium | Size.Large => {
            print(size(4), "needs a bag");
        }
    }
}
```

- It works on integers, `bool`s, enums and text. Every value must be covered: a forgotten one is a compile error, and `_`
  stands for all the rest.
- Enums can be compared, printed, converted to a number with `as`, and stored in structs and `soa`s.

### `soa` and borrows

A `soa` holds numbers, `bool`s, enums, or structs of those. It is created in a `let` and passed around as a borrow. There
can be any number of `&` borrows, or one `&mut`. A borrow lasts until the end of its block, and borrowing one part of a
variable borrows all of it.

The length can be any `usize`, such as the size of a window. `[1, 2, 3]` is a `soa` with these elements. Small `soa`s
whose length is a constant, up to 4 KB in total for each function, need no memory allocation, unless the function can
call itself.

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

`&a[2..5]` borrows only the elements 2, 3 and 4. Both numbers can be left out, as in `&mut a[1..]`. A `gpu for` cannot use
such a part.

#### Lists that grow

`soa[T; ..]` starts empty and can change its length. A function can also return one:

```rust
fn primes(limit: usize) -> soa[usize; ..] {
    let mut found = soa[usize; ..];
    for n in 2..limit {
        let mut prime = true;
        for p in found {
            if n % p == 0 {
                prime = false;
                break;
            }
        }
        if prime {
            push(&mut found, n);
        }
    }
    return found;
}

fn main() {
    let mut all = primes(100);
    print(all.len, pop(&mut all), all.len);
    for p in &all[..3] {
        print(p);
    }
}
```

- `&mut soa[T; ..]` is a borrow that can grow. Functions that only need the elements take a `&soa[T]` or `&mut soa[T]`.
- Nothing can hold on to an element while a list grows: as long as there is a borrow, `push` does not compile. The
  passes of a `parallel for` cannot make a list from outside longer either, but each can have one of its own.
- `push` is about as fast as `push_back` in C++. 200 million of them, of structs with two floats, took 1.6 seconds on the
  PC in the benchmark, and 1.9 seconds with a `std::vector`.

### Text and files

A `str` is text that is written in the program: `print("energy =", energy);`. It ends on the same line, and can contain
`\n`, `\t`, `\r`, `\\`, `\'` and `\"`. Variables, parameters, structs and `comptime let` can hold a `str`, but a `soa`
cannot, and a `gpu for` cannot use one.

Text that changes is a `soa[u8]` or `soa[u8; ..]`, in UTF-8. `'a'` is the `u8` of one ASCII character. Where a function
needs a `&soa[u8]`, it also takes a `str`:

```rust
fn count(text: &soa[u8], letter: u8) -> i32 {
    let mut count = 0;
    for c in text {
        if c == letter {
            count += 1;
        }
    }
    return count;
}

fn main() {
    let mut text = soa[u8; ..];
    append(&mut text, "one, two");
    push(&mut text, ',');
    print_to(&mut text, "", 1 + 2);
    write_file("numbers.txt", &text);
    let back = read_file("numbers.txt");
    print(back, back.len, count(&back, ','), count("three", 'e'), &back[..3] == "one");
}
```

- `.len`, `[i]`, `&text[a..b]`, `for`, `==`, `!=`, `match` and `print` work on both. Lengths and indexes count bytes, and
  a letter like `é` has two.
- Files are read and written as they are. If that fails, the program ends with a message. `file_exists` tells beforehand
  whether a file can be read.

### `simd for`

Runs several passes at once in vector registers. In return:

- Variables from outside the loop can only change with `+=`, `-=` or `*=`, and can only be read after the loop.
- Float sums may be added up in a different order. Ordinary loops never do that.
- There is no `break`, `continue`, `return`, `print` or call to an `extern` function.
- **Indexes are not checked.** `simd for p in particles` is always safe; with `simd for i in 0..n`, make sure that `n`
  fits.

Floats are rounded after every operation. For a fused multiply-add, which is faster and more precise, write `fma`.

`sin`, `cos`, `exp`, `ln` and `pow` handle several numbers at once here too. So do ordinary loops, if the compiler expects
that they can become vector code. That rules out loops with another loop, `break`, `return` or `print` inside, and those
where a pass needs what an earlier one has written. Everything else on the CPU calls the C library for each number.

The same loops also handle several numbers at once for `%` on floats and for converting `f32` and `f64` to `i32` or
`usize`. The results are the same as everywhere else.

`sin` and the others can differ from the C library in the last digit. Nanoseconds for each number, on one core of the PC in the
benchmark, with Windows (Linux has a faster C library, so the gain is smaller there):

| | `sin` | `cos` | `exp` | `ln` | `pow` |
|---|---:|---:|---:|---:|---:|
| `f32`, C library | 3.5 | 3.6 | 1.9 | 2.1 | 4.7 |
| `f32`, `simd for` | 1.0 | 1.1 | 0.7 | 1.0 | 2.8 |
| `f64`, C library | 4.5 | 4.8 | 2.8 | 2.8 | 6.7 |
| `f64`, `simd for` | 1.6 | 1.6 | 1.0 | 1.4 | 4.6 |

When every element goes through many rounds, put the rounds inside:

```rust
struct Ball {
    height: f32,
    speed: f32,
}

fn fall(balls: &mut soa[Ball], steps: usize) {
    simd for b in balls {
        for i in 0..steps {
            b.speed -= 9.81 * 0.001;
            b.height += b.speed * 0.001;
        }
    }
}

fn main() {
    let mut balls = soa[Ball; 100000];
    fall(&mut balls, 1000);
    print(balls[0].height < -4.9, balls[99999].height == balls[0].height);
}
```

Apex then takes 512 elements at a time through all rounds before it moves on, so they stay in the CPU's fastest cache.
In the benchmark above, that made one core about 1.5 times as fast. In return:

- The inner `for` must be the only thing in the `simd for`, with nothing else around it and no further loop inside.
- All elements go through the same number of rounds.
- The loop may only write to the element at its own index, and nothing else may read what it writes, as in a
  `parallel for`.

### `parallel for`

Spreads the passes over the CPU cores, using threads that stay ready between loops. A thread may only write to its own
variables and to the element at the loop's own index, or to a [row of its own](#rows). Nothing else may read what the loop
writes:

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
  cores. With another loop inside, and 256 passes or more, there are 256 pieces, because passes then often differ in
  length.
- Starting a loop takes about 2 microseconds, so very short loops are faster without `parallel`.
- After a loop, the other cores stay busy for up to 0.7 milliseconds, waiting for the next one. Waking them from sleep
  would take far longer than a short loop. Where that wait is often in vain, as in a program that draws a frame and then
  waits for the screen, they give up sooner.
- On a CPU with fast and slow cores, the slow ones join once a loop has run for about 50 microseconds. In short
  loops they only get in the way: with one parallel loop for each step, the benchmark above was slower with them than on
  a single fast core.
- A parallel loop inside a function that was itself called from one runs on a single core.

#### Rows

A `soa` can also be a matrix, with one row for each pass. The index then has to contain the loop's own index times the
length of a row, and that length must be the same for the whole loop:

```rust
struct Cell {
    heat: f32,
}

fn spread(from: &soa[Cell], to: &mut soa[Cell], width: usize) {
    parallel for y in 1..from.len / width - 1 {
        for x in 1..width - 1 {
            let at = y * width + x;
            to[at].heat = (from[at - width].heat + from[at + width].heat + from[at - 1].heat + from[at + 1].heat) * 0.25;
        }
    }
}

fn main() {
    let mut old = soa[Cell; 400 * 400];
    let mut new = soa[Cell; 400 * 400];
    old[200 * 400 + 200].heat = 8.0;
    spread(&old, &mut new, 400);
    print(new[199 * 400 + 200].heat, new[200 * 400 + 201].heat);
}
```

On the PC in the benchmark, this took 7 microseconds instead of 46 on one core. An index outside of the row ends the
program with a message, except in a `simd for`, which checks no indexes at all. The same works in a `gpu for`, but not
together with `simd` on the same loop.

### `gpu for`

Runs the loop on an NVIDIA graphics card, with up to a million threads at a time:

```rust
struct Pixel {
    re: f32,
    im: f32,
    rounds: i32,
}

fn mandelbrot(pixels: &mut soa[Pixel]) {
    gpu for p in pixels {
        let mut x: f32 = 0.0;
        let mut y: f32 = 0.0;
        while p.rounds < 10000 && x * x + y * y < 4.0 {
            let next = x * x - y * y + p.re;
            y = 2.0 * x * y + p.im;
            x = next;
            p.rounds += 1;
        }
    }
}

fn main() {
    let mut pixels = soa[Pixel; 1000000];
    for i in 0..pixels.len {
        pixels[i].re = (i % 1000) as f32 * 0.003 - 2.0;
        pixels[i].im = (i / 1000) as f32 * 0.003 - 1.5;
    }
    mandelbrot(&mut pixels);
    print(pixels[0].rounds, pixels[500600].rounds);
}
```

- The rules are those of `parallel for`, and there is no text, `print_to`, file, `extern` function, part of a `soa`, or
  new `soa` whose length is not a constant. Everything else works as usual: `print` with numbers, a `soa` for each pass,
  all other built-in functions, and functions that call themselves.
- **Data stays on the card between loops.** The compiler sees where the CPU uses a field, and it is only copied back
  there. 2,000 short loops over a million elements took 0.3 seconds that way, and 3.8 seconds with copying for every
  loop.
- **Without a usable GPU, the loop runs as a `parallel for`**, and a `gpu simd for` as a `parallel simd for`. That also
  happens inside another `parallel for`, and when a loop is too much for the card: too much data, or more than 256 KB of
  `soa`s for each pass. A function that calls itself more than several hundred levels deep crashes the card's part of
  the program, so that loop and all later ones run on the CPU.
- If the card fails while it has the only copy of some data, the program stops with a message.
- Every pass gives exactly the same result as on the CPU, down to the last bit. Only without `simd`, `sin`, `cos`,
  `exp`, `ln` and `pow` can differ in the last digit. So can sums of floats, because they are added up in another order.
- On the card, indexes are always checked, and a mistake ends the program with the usual message. When a `gpu simd for`
  runs on the CPU instead, they are not, as in every `simd for`.
- Long loops are handed to the card in parts, because Windows resets a card that is busy for about two seconds. A single
  pass should therefore stay well below that.

### `comptime`

- `comptime let` is a constant: a number, a `str`, a struct or a whole table. It can be used as the length of a `soa`.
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

### `import` and `extern`

`import "gui.apx";` adds everything in another file to the program. The path starts at the file with the `import` in it, and
each file is only added once. All of them share one set of names.

`extern` declares functions that are written in C, from the C library or from one that is named, as in
`extern "user32" { ... }`:

```rust
extern {
    fn toupper(letter: i32) -> i32;
    fn puts(text: &soa[u8]) -> i32;
}

fn main() {
    let mut line = soa[u8; 100];
    let length = print_to(&mut line, "half of", 5, "is", 2.5);
    for letter in &mut line[..length] {
        letter = toupper(letter as i32) as u8;
    }
    puts(&line);
}
```

- They can take numbers, `str`s, and borrows of numbers, structs and `soa`s with a single field. All of these but the
  numbers arrive as a pointer, and structs have the same layout as in C. They can return a number. An address that only C
  uses is a `usize`.
- **Apex believes the declaration.** If it does not match the real function, the program can crash.
- **C can call Apex functions.** `f as usize` is the address of the function `f`, for a parameter or field where C wants one:
  `qsort(&mut numbers, numbers.len, 4, compare as usize)`. Such a function can take numbers and borrows, but no `soa`, and
  return a number. C must call it on the thread that it was called from itself.
- C can print at another time than `print`, which collects its output when that goes to a file.

### Built-in functions

| Function | Works on |
|---|---|
| `sqrt` `floor` `ceil` `sin` `cos` `exp` `ln` `pow(x, y)` | floats |
| `fma(a, b, c)`: `a * b + c`, rounded once | floats |
| `abs` `min(a, b)` `max(a, b)` | all numbers |
| `print(a, b, ...)`: one line with spaces in between | numbers, `bool`s, enums, `str`s and `soa[u8]`s |
| `print_f32` `print_f64` `print_i64` | one value of that type |
| `print_to(&mut text, a, b, ...)`: the same, but written to a `soa[u8]`. Returns the length, and leaves out what does not fit. A `soa[u8; ..]` keeps what it has and grows | as `print` |
| `push(&mut list, x)` `pop(&mut list)` | `soa[T; ..]`: one element at its end |
| `append(&mut list, &other)` `resize(&mut list, n)`: adds copies, or sets the length. New elements are zero | `soa[T; ..]` |
| `read_file(path)` `write_file(path, text)` `file_exists(path)` | `str` or `soa[u8]`. Reading gives a `soa[u8; ..]` |
| `read_line(&mut line)`: replaces `line` by the next line of standard input, and is `false` at the end | `soa[u8; ..]` |
| `arg_count()` `arg(i)`: the arguments of the program, without its own name | gives a `usize`, a `str` |

A program can also use one of these names for a function of its own.

`print` writes the same text as `%.7g` for an `f32` and `%.15g` for an `f64` in C, but does not use `printf`. In a terminal,
each line shows up at once. Output to a file or another program is collected and written in blocks of 64 KB, and whatever
is left when the program ends. Writing to a file on the PC in the benchmark, without process startup:

| | `printf` | `print` |
|---|---:|---:|
| 2 million lines with an integer | 158 ms | 11 ms |
| 1 million lines with an `f64` and an `f32` | 468 ms | 41 ms |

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

- 64-bit x86 processors only. Tested on Windows 11, and on Debian 13 under WSL.
- `gpu for` needs an NVIDIA card from 2016 or later, and uses only the first one. Tested with a GeForce RTX 5070.
- No generics, no methods, no enums that carry values, and no arrays other than `soa`. A `soa` cannot hold text, another
  `soa` or a struct inside a struct, and a struct cannot hold a `soa`.
- No functions yet to sort, or to turn text into a number. [`examples/words.apx`](examples/words.apx) shows both by hand.
- What is typed in a Windows console only reaches `read_line` correctly if it is ASCII. Files and pipes have no such limit.
- `examples/gui.apx` only works on Windows.
- In a `parallel for`, a row can only be written in the loop itself, and not by a function that gets a borrow of it.
- `%` on floats has no vector version, so it slows a `simd for` down. On processors without FMA, which are mostly from
  before 2013, that also goes for `sin`, `cos`, `exp`, `ln` and `pow`.
- Compile-time code stops after 50 million steps.

## How it works

| File | Stage |
|---|---|
| `src/source.rs` | Reads a program and the files it imports |
| `src/lexer.rs` | Text to tokens |
| `src/parser.rs`, `src/ast.rs` | Tokens to a syntax tree |
| `src/sema.rs`, `src/ir.rs` | Type and borrow checking, to a typed tree |
| `src/comptime.rs` | Interpreter for `comptime` |
| `src/codegen.rs` | Typed tree to LLVM IR, and the runtime with the thread pool |
| `src/runtime/` | The parts of the runtime for Windows, Linux and GPUs |
| `src/main.rs`, `src/bench.rs` | Commands, running Clang, the benchmark |

`cargo test` runs the unit tests, and builds and runs real programs with Clang, including every example on this page. It
needs a CPU with AVX and FMA. The compiler itself has no dependencies.

## License

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Apex is free to use, change and share under the [MIT License](LICENSE).
