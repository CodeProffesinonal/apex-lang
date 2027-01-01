mod ast;
mod bench;
mod codegen;
mod comptime;
mod diagnostics;
mod ir;
mod lexer;
mod parser;
mod sema;
mod source;
mod vector;

use std::io::{Error, ErrorKind, Result, Write};
use std::process::{Command, ExitCode, Stdio};
use std::rc::Rc;

use diagnostics::{Diagnostic, Span};
use source::Source;

/// The compiler recurses once per nesting level, and Windows gives the main thread only 1 MB of stack.
// shortcut: absurdly deep nesting still overflows, add a depth limit in the parser if untrusted code is ever compiled.
fn main() -> ExitCode {
    let compiler = std::thread::Builder::new().stack_size(256 << 20).spawn(run).expect("cannot start compiler thread");
    compiler.join().unwrap_or(ExitCode::FAILURE)
}

fn run() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    // What follows the file belongs to the program.
    let own = if args.first() == Some(&"run") { args.len().min(2) } else { args.len() };
    let (args, passed) = args.split_at(own);
    let (command, path, out) = match args[..] {
        ["bench"] => return finish(bench::run()),
        [command @ ("tokens" | "parse" | "check" | "emit-llvm" | "emit-asm" | "run"), path] => (command, path, None),
        [command @ ("emit-llvm" | "emit-asm" | "build"), path, "-o", out] => (command, path, Some(out)),
        _ => {
            eprintln!("usage: apex <tokens|parse|check|emit-llvm|emit-asm> <file.apx>");
            eprintln!("       apex run <file.apx> [arguments for the program]");
            eprintln!("       apex <emit-llvm|emit-asm|build> <file.apx> -o <out>");
            eprintln!("       apex bench");
            return ExitCode::FAILURE;
        }
    };
    let (source, errors) = match Source::load(path) {
        Ok(loaded) => loaded,
        Err(e) => {
            eprintln!("error: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let compiled = if errors.is_empty() { compile(command, path, &source) } else { Err(errors) };
    let (llvm, libraries) = match compiled {
        Ok(Some(mut code)) => {
            let libraries = std::mem::take(&mut code.libraries);
            match embed_gpu(code) {
                Ok(llvm) => (llvm, libraries),
                failed => return finish(failed.map(drop)),
            }
        }
        Ok(None) => return ExitCode::SUCCESS,
        Err(errors) => {
            for e in errors {
                eprintln!("{}\n", source.render(&e));
            }
            return ExitCode::FAILURE;
        }
    };
    finish(match (command, out) {
        ("run", _) => run_native(&llvm, &libraries, passed),
        ("build", Some(out)) => build_native(&llvm, &libraries, out),
        // `-` is standard output.
        ("emit-asm", out) => clang("clang", "ir", &llvm, &[], out.unwrap_or("-"), true),
        (_, Some(out)) => std::fs::write(out, llvm),
        _ => std::io::stdout().write_all(llvm.as_bytes()),
    })
}

fn finish(result: Result<()>) -> ExitCode {
    let Err(e) = result else { return ExitCode::SUCCESS };
    eprintln!("error: {e}");
    ExitCode::FAILURE
}

/// Returns the generated code, or nothing when `command` stops at an earlier stage.
fn compile(command: &str, path: &str, source: &Source) -> std::result::Result<Option<codegen::Code>, Vec<Diagnostic>> {
    let mut program = ast::Program::default();
    let mut errors = Vec::new();
    for (text, start) in source.files() {
        let parsed = lexer::lex_from(text, start).and_then(|tokens| {
            if command != "tokens" {
                return parser::parse_into(&mut program, &tokens);
            }
            for t in tokens {
                println!("{:?}\t{:?}\t{}", t.span, t.kind, t.text);
            }
            Ok(())
        });
        errors.extend(parsed.err().into_iter().flatten());
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    if command == "tokens" {
        return Ok(None);
    }
    if command == "parse" {
        println!("{program:#?}");
        return Ok(None);
    }
    let module = sema::check(&program)?;
    if command == "check" {
        println!("{path}: ok");
        return Ok(None);
    }
    if !command.starts_with("emit-") && module.functions.iter().all(|f| f.name != "main") {
        let message = "this program has no `main` function, so it cannot be built".into();
        return Err(vec![Diagnostic { message, span: Span { start: 0, end: 0 } }]);
    }
    Ok(Some(codegen::generate(&module, path, source)))
}

fn build_native(llvm: &str, libraries: &[Rc<str>], out: &str) -> Result<()> {
    clang("clang", "ir", llvm, libraries, out, out.ends_with(".s"))
}

/// The whole program as LLVM IR. Compiles what is meant for the GPU, and puts the result into the rest.
fn embed_gpu(mut code: codegen::Code) -> Result<String> {
    let Some(gpu) = code.gpu.take() else { return Ok(code.host) };
    // The driver compiles PTX again for the card at hand. `sm_60` cards came out in 2016, and all later ones can run it.
    let target = ["--target=nvptx64-nvidia-cuda", "-march=sm_60", "-S", "-x", "ir", "-", "-o", "-"];
    let ptx = run_clang("clang", &target, &gpu)?;
    Ok(code.embed(&String::from_utf8_lossy(&ptx)))
}

/// Lets LLVM calculate what a loop adds up for several passes at once, while it still adds in the same order.
const IN_ORDER: &str = "-force-ordered-reductions=true";

/// Compiles `source` for this CPU, to a program or to assembly.
fn clang(program: &str, language: &str, source: &str, libraries: &[Rc<str>], out: &str, assembly: bool) -> Result<()> {
    let libraries: Vec<_> = libraries.iter().map(|library| format!("-l{library}")).collect();
    let mut args = vec!["-march=native", "-x", language, "-", "-o", out];
    if language == "ir" {
        args.extend(["-mllvm", IN_ORDER]);
    }
    if assembly {
        args.push("-S");
    } else {
        args.extend(libraries.iter().map(String::as_str));
        // Windows finds its libraries by itself.
        if !cfg!(windows) {
            args.extend(["-lm", "-lpthread", "-ldl"]);
        }
    }
    // Only `emit-asm` without a file prints anything.
    std::io::stdout().write_all(&run_clang(program, &args, source)?)
}

/// Returns what clang writes to standard output.
fn run_clang(program: &str, args: &[&str], source: &str) -> Result<Vec<u8>> {
    // LLVM's Windows installer does not add itself to PATH.
    for path in [program.to_string(), format!(r"C:\Program Files\LLVM\bin\{program}.exe")] {
        let mut command = Command::new(path);
        command.args(["-O3", "-Wno-override-module"]).args(args);
        let mut child = match command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            child => child?,
        };
        // Closes the pipe when done. If clang quits early, its own message says more than a broken pipe would.
        let written = child.stdin.take().expect("stdin is piped").write_all(source.as_bytes());
        let output = child.wait_with_output()?;
        let messages = String::from_utf8_lossy(&output.stderr);
        // Options for LLVM itself can disappear in any version. The program only gets slower without this one.
        if let Some(at) = args.iter().position(|arg| *arg == IN_ORDER && messages.contains(IN_ORDER)) {
            return run_clang(program, &[&args[..at - 1], &args[at + 1..]].concat(), source);
        }
        eprint!("{messages}");
        if !output.status.success() {
            return Err(Error::other(format!("{program} could not compile the generated code")));
        }
        return written.map(|()| output.stdout);
    }
    let install = if cfg!(windows) { "winget install LLVM.LLVM" } else { "sudo apt install clang" };
    Err(Error::other(format!("cannot find clang; install it with `{install}`")))
}

/// Builds to a temporary file, runs it and exits with its exit code.
fn run_native(llvm: &str, libraries: &[Rc<str>], args: &[&str]) -> Result<()> {
    let exe = std::env::temp_dir().join(format!("apex-{}.exe", std::process::id()));
    build_native(llvm, libraries, &exe.to_string_lossy())?;
    let status = Command::new(&exe).args(args).status();
    std::fs::remove_file(&exe)?;
    std::process::exit(status?.code().unwrap_or(1));
}
