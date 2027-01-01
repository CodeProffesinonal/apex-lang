//! The files of a program: the one on the command line, and everything it imports.

use std::io::Result;
use std::path::Path;

use crate::diagnostics::{Diagnostic, Span, position};
use crate::lexer::{TokenKind, lex};
use crate::parser::unescape;

/// All files one after the other, so an offset in `text` also says which file it is in.
pub struct Source {
    text: String,
    /// Path, start and end of each file.
    files: Vec<(String, usize, usize)>,
}

impl Source {
    /// A program in a single file, which has been read already.
    pub fn new(path: &str, text: &str) -> Source {
        let mut source = Source { text: String::new(), files: Vec::new() };
        source.add(path, text);
        source
    }

    /// Reads a file and everything it imports, each file once. Also returns what went wrong with the imports.
    pub fn load(path: &str) -> Result<(Source, Vec<Diagnostic>)> {
        let mut source = Source::new(path, &std::fs::read_to_string(path)?);
        let mut seen = vec![std::fs::canonicalize(path)?];
        let mut errors = Vec::new();
        let mut next = 0;
        while let Some((path, start, end)) = source.files.get(next).cloned() {
            next += 1;
            // The checks that follow report whatever else is wrong in the file.
            let tokens = lex(&source.text[start..end]).unwrap_or_default();
            let imports: Vec<_> = tokens
                .windows(2)
                .filter(|pair| (pair[0].kind, pair[1].kind) == (TokenKind::Import, TokenKind::String))
                .map(|pair| (unescape(pair[1].text), pair[1].span))
                .collect();
            for (name, span) in imports {
                // Relative to the file that has the `import` in it.
                let path = Path::new(&path).with_file_name("").join(&*name);
                let read = std::fs::canonicalize(&path).and_then(|full| {
                    if !seen.contains(&full) {
                        source.add(&path.to_string_lossy(), &std::fs::read_to_string(&path)?);
                        seen.push(full);
                    }
                    Ok(())
                });
                if let Err(e) = read {
                    let span = Span { start: start + span.start, end: start + span.end };
                    errors.push(Diagnostic { message: format!("cannot read `{}`: {e}", path.display()), span });
                }
            }
        }
        Ok((source, errors))
    }

    fn add(&mut self, path: &str, text: &str) {
        let start = self.text.len();
        // Windows editors and PowerShell often add a byte-order mark.
        self.text += text.strip_prefix('\u{feff}').unwrap_or(text);
        self.files.push((path.into(), start, self.text.len()));
        self.text.push('\n');
    }

    /// For each file, everything up to its end, and where it starts.
    pub fn files(&self) -> impl Iterator<Item = (&str, usize)> {
        self.files.iter().map(|(_, start, end)| (&self.text[..*end], *start))
    }

    /// Path, text and start of the file that `offset` is in.
    fn file(&self, offset: usize) -> (&str, &str, usize) {
        let (path, start, end) =
            self.files.iter().rev().find(|(_, start, _)| *start <= offset).expect("the first file starts at 0");
        (path, &self.text[*start..*end], *start)
    }

    /// Path, line and column.
    pub fn locate(&self, offset: usize) -> (&str, usize, usize) {
        let (path, text, file) = self.file(offset);
        let (line, column) = position(text, offset - file);
        (path, line, column)
    }

    pub fn render(&self, error: &Diagnostic) -> String {
        let (path, text, file) = self.file(error.span.start);
        let span = Span { start: error.span.start - file, end: error.span.end - file };
        Diagnostic { message: error.message.clone(), span }.render(path, text)
    }
}
