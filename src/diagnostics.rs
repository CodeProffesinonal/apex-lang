/// Byte range in the source text.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// One line per span keeps `apex parse` output readable.
impl std::fmt::Debug for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub message: String,
    pub span: Span,
}

impl Diagnostic {
    /// Line and column are computed only here, so successful compiles never pay for them.
    pub fn render(&self, path: &str, src: &str) -> String {
        let Span { start, end } = self.span;
        let line_start = src[..start].rfind('\n').map_or(0, |i| i + 1);
        let (line_no, col) = position(src, start);
        let line = src[line_start..].lines().next().unwrap_or("");
        let before = &src[line_start..start];

        // Keep tabs so the caret lines up at any tab width.
        let pad: String = before.chars().map(|c| if c == '\t' { '\t' } else { ' ' }).collect();
        let end = end.min(line_start + line.len()).max(start);
        let carets = "^".repeat(src[start..end].chars().count().max(1));

        let gutter = " ".repeat(line_no.to_string().len());
        format!(
            "error: {}\n{gutter}--> {path}:{line_no}:{col}\n{gutter} |\n{line_no} | {line}\n{gutter} | {pad}{carets}",
            self.message
        )
    }
}

/// Line and column, counted from 1.
pub fn position(src: &str, offset: usize) -> (usize, usize) {
    let before = &src[..offset];
    let line_start = before.rfind('\n').map_or(0, |i| i + 1);
    (before.matches('\n').count() + 1, before[line_start..].chars().count() + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(src: &str, start: usize, end: usize) -> String {
        Diagnostic { message: "bad".into(), span: Span { start, end } }.render("a.apx", src)
    }

    #[test]
    fn points_at_the_span() {
        assert_eq!(
            render("fn f\n\tlet é = @@;\r\nx", 15, 17),
            "error: bad\n --> a.apx:2:10\n  |\n2 | \tlet é = @@;\n  | \t        ^^"
        );
    }

    #[test]
    fn handles_edges_without_panicking() {
        assert!(render("", 0, 0).ends_with("1 | \n  | ^"));
        assert!(render("ab\r\n", 4, 4).contains("a.apx:2:1\n"));
        // Starts on the '\n' of a CRLF, past the visible end of the line.
        assert!(render("ab\r\ncd", 3, 6).contains("a.apx:1:4\n"));
        // A span over several lines underlines only the first.
        assert!(render("ab\ncd", 1, 5).ends_with("1 | ab\n  |  ^"));
    }
}
