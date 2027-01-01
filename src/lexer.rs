use crate::diagnostics::{Diagnostic, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub enum TokenKind {
    Ident, Int, Float, String, Byte,
    // Keywords
    Fn, Struct, Soa, Let, Mut, If, Else, While, For, In, Simd, Parallel, Gpu, Break, Continue, Comptime, Return, As, True, False,
    Extern, Import, Enum, Match,
    // Primitive types
    U8, I32, I64, Usize, F32, F64, Bool, Str,
    // Operators
    Plus, Minus, Star, Slash, Percent,
    Eq, PlusEq, MinusEq, StarEq, SlashEq, PercentEq, AmpEq, PipeEq, CaretEq, ShlEq, ShrEq,
    EqEq, NotEq, Lt, LtEq, Gt, GtEq,
    AndAnd, OrOr, Not, Amp, Pipe, Caret, Shl, Shr,
    // Punctuation
    LParen, RParen, LBrace, RBrace, LBracket, RBracket,
    Comma, Semi, Colon, Dot, DotDot, DotDotEq, Arrow, FatArrow,
    Eof,
}

/// `text` borrows from the source, so lexing never copies strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'src> {
    pub kind: TokenKind,
    pub text: &'src str,
    pub span: Span,
}

/// Returns the tokens, ending with `Eof`, or every lexical error in the file.
pub fn lex(src: &str) -> Result<Vec<Token<'_>>, Vec<Diagnostic>> {
    lex_from(src, 0)
}

/// The same for a file that starts at `start` and is the last one in `src`.
pub fn lex_from(src: &str, mut start: usize) -> Result<Vec<Token<'_>>, Vec<Diagnostic>> {
    let mut tokens = Vec::new();
    let mut errors = Vec::new();
    loop {
        start += trivia_len(&src[start..]);
        let rest = &src[start..];
        let Some(first) = rest.chars().next() else { break };
        let (len, result) = match first {
            'a'..='z' | 'A'..='Z' | '_' => {
                let len = word_len(rest);
                (len, Ok(word_kind(&rest[..len])))
            }
            '0'..='9' => number(rest),
            '"' => (string(rest, start, &mut errors), Ok(TokenKind::String)),
            '\'' => byte(rest),
            _ => match punctuation(rest) {
                Some((len, kind)) => (len, Ok(kind)),
                None => (first.len_utf8(), Err(format!("unexpected character `{}`", first.escape_debug()))),
            },
        };
        let span = Span { start, end: start + len };
        match result {
            Ok(kind) => tokens.push(Token { kind, text: &rest[..len], span }),
            Err(message) => errors.push(Diagnostic { message, span }),
        }
        start = span.end;
    }
    tokens.push(Token { kind: TokenKind::Eof, text: &src[start..], span: Span { start, end: start } });
    if errors.is_empty() { Ok(tokens) } else { Err(errors) }
}

/// Length of the leading whitespace and `//` comments.
fn trivia_len(src: &str) -> usize {
    let mut rest = src.trim_start();
    while rest.starts_with("//") {
        rest = rest[rest.find('\n').unwrap_or(rest.len())..].trim_start();
    }
    src.len() - rest.len()
}

fn prefix_len(s: &str, matches: impl Fn(u8) -> bool) -> usize {
    s.bytes().position(|b| !matches(b)).unwrap_or(s.len())
}

fn word_len(s: &str) -> usize {
    prefix_len(s, |b| b.is_ascii_alphanumeric() || b == b'_')
}

fn digits_len(s: &str) -> usize {
    prefix_len(s, |b| b.is_ascii_digit() || b == b'_')
}

fn word_kind(word: &str) -> TokenKind {
    use TokenKind::*;
    match word {
        "fn" => Fn,
        "struct" => Struct,
        "soa" => Soa,
        "let" => Let,
        "mut" => Mut,
        "if" => If,
        "else" => Else,
        "while" => While,
        "for" => For,
        "in" => In,
        "simd" => Simd,
        "parallel" => Parallel,
        "gpu" => Gpu,
        "break" => Break,
        "continue" => Continue,
        "comptime" => Comptime,
        "return" => Return,
        "as" => As,
        "true" => True,
        "false" => False,
        "extern" => Extern,
        "import" => Import,
        "enum" => Enum,
        "match" => Match,
        "u8" => U8,
        "i32" => I32,
        "i64" => I64,
        "usize" => Usize,
        "f32" => F32,
        "f64" => F64,
        "bool" => Bool,
        "str" => Str,
        _ => Ident,
    }
}

/// `s` starts with a digit. Accepts `42`, `1_000`, `0xFF`, `0b101`, `1.5`, `1e-9`.
fn number(s: &str) -> (usize, Result<TokenKind, String>) {
    let b = s.as_bytes();
    let radix = match b {
        [b'0', b'x', ..] => 16,
        [b'0', b'b', ..] => 2,
        _ => 10,
    };
    if radix != 10 {
        let len = word_len(s);
        let digits = s[2..len].replace('_', "");
        let valid = !digits.is_empty() && digits.chars().all(|c| c.is_digit(radix));
        let result =
            if valid { Ok(TokenKind::Int) } else { Err(format!("invalid base-{radix} number `{}`", &s[..len])) };
        return (len, result);
    }

    let digit_at = |i: usize| b.get(i).is_some_and(u8::is_ascii_digit);
    let mut len = digits_len(s);
    let mut kind = TokenKind::Int;
    // The digit after the dot is required, so `0..n` stays a range.
    if b.get(len) == Some(&b'.') && digit_at(len + 1) {
        kind = TokenKind::Float;
        len += 1 + digits_len(&s[len + 1..]);
    }
    if matches!(b.get(len), Some(b'e' | b'E')) {
        let exp = len + 1 + usize::from(matches!(b.get(len + 1), Some(b'+' | b'-')));
        if digit_at(exp) {
            kind = TokenKind::Float;
            len = exp + digits_len(&s[exp..]);
        }
    }
    match word_len(&s[len..]) {
        0 => (len, Ok(kind)),
        n => (len + n, Err(format!("invalid suffix `{}` on number", &s[len..len + n]))),
    }
}

/// `s` starts with a `'`. Accepts a single ASCII character or an escape sequence between two of them.
fn byte(s: &str) -> (usize, Result<TokenKind, String>) {
    let line = s.lines().next().unwrap_or(s);
    let mut chars = line.char_indices().skip(1);
    let (fits, end) = match (chars.next(), chars.next()) {
        (Some((_, '\\')), Some((_, c))) => (escape(c).is_some(), chars.next()),
        (Some((_, c)), end) => (c.is_ascii() && c != '\'', end),
        _ => (false, None),
    };
    match end {
        Some((end, '\'')) if fits => (end + 1, Ok(TokenKind::Byte)),
        _ => {
            let len = line[1..].find('\'').map_or(line.len(), |at| at + 2);
            (len, Err("`'` needs one ASCII character and another `'`, as in `'a'`; use `\"` for text".into()))
        }
    }
}

/// Length of the string literal at the start of `s`, which begins at `start` in the file. A string ends on the line it
/// starts on, so a forgotten quote does not swallow the rest of the file.
fn string(s: &str, start: usize, errors: &mut Vec<Diagnostic>) -> usize {
    let line = s.lines().next().unwrap_or(s);
    let mut error = |from: usize, to: usize, message: String| {
        errors.push(Diagnostic { message, span: Span { start: start + from, end: start + to } });
    };
    let mut chars = line.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return i + 1,
            // The end of a string in C, so `print` would silently leave out the rest.
            '\0' => error(i, i + 1, "a string cannot contain a zero byte".into()),
            '\\' => {
                if let Some((at, c)) = chars.next()
                    && escape(c).is_none()
                {
                    let end = at + c.len_utf8();
                    let known = r#"`\n`, `\t`, `\r`, `\\`, `\'` and `\"`"#;
                    error(i, end, format!("unknown escape sequence `{}`; there are only {known}", &line[i..end]));
                }
            }
            _ => {}
        }
    }
    error(0, line.len(), "this string has no closing `\"` on the same line".into());
    line.len()
}

/// What a backslash followed by `c` stands for.
pub fn escape(c: char) -> Option<char> {
    Some(match c {
        'n' => '\n',
        't' => '\t',
        'r' => '\r',
        '\\' | '"' | '\'' => c,
        _ => return None,
    })
}

/// Longer operators come first so the longest match wins.
fn punctuation(s: &str) -> Option<(usize, TokenKind)> {
    use TokenKind::*;
    Some(match s.as_bytes() {
        [b'<', b'<', b'=', ..] => (3, ShlEq),
        [b'>', b'>', b'=', ..] => (3, ShrEq),
        [b'-', b'>', ..] => (2, Arrow),
        [b'.', b'.', b'=', ..] => (3, DotDotEq),
        [b'=', b'>', ..] => (2, FatArrow),
        [b'.', b'.', ..] => (2, DotDot),
        [b'=', b'=', ..] => (2, EqEq),
        [b'!', b'=', ..] => (2, NotEq),
        [b'<', b'=', ..] => (2, LtEq),
        [b'>', b'=', ..] => (2, GtEq),
        [b'<', b'<', ..] => (2, Shl),
        [b'>', b'>', ..] => (2, Shr),
        [b'&', b'&', ..] => (2, AndAnd),
        [b'|', b'|', ..] => (2, OrOr),
        [b'+', b'=', ..] => (2, PlusEq),
        [b'-', b'=', ..] => (2, MinusEq),
        [b'*', b'=', ..] => (2, StarEq),
        [b'/', b'=', ..] => (2, SlashEq),
        [b'%', b'=', ..] => (2, PercentEq),
        [b'&', b'=', ..] => (2, AmpEq),
        [b'|', b'=', ..] => (2, PipeEq),
        [b'^', b'=', ..] => (2, CaretEq),
        [b'+', ..] => (1, Plus),
        [b'-', ..] => (1, Minus),
        [b'*', ..] => (1, Star),
        [b'/', ..] => (1, Slash),
        [b'%', ..] => (1, Percent),
        [b'=', ..] => (1, Eq),
        [b'<', ..] => (1, Lt),
        [b'>', ..] => (1, Gt),
        [b'!', ..] => (1, Not),
        [b'&', ..] => (1, Amp),
        [b'|', ..] => (1, Pipe),
        [b'^', ..] => (1, Caret),
        [b'(', ..] => (1, LParen),
        [b')', ..] => (1, RParen),
        [b'{', ..] => (1, LBrace),
        [b'}', ..] => (1, RBrace),
        [b'[', ..] => (1, LBracket),
        [b']', ..] => (1, RBracket),
        [b',', ..] => (1, Comma),
        [b';', ..] => (1, Semi),
        [b':', ..] => (1, Colon),
        [b'.', ..] => (1, Dot),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::TokenKind::*;
    use super::*;

    fn kinds(src: &str) -> Vec<TokenKind> {
        let mut kinds: Vec<_> = lex(src).unwrap().iter().map(|t| t.kind).collect();
        assert_eq!(kinds.pop(), Some(Eof));
        kinds
    }

    /// Source text of each error, with its message.
    fn errors(src: &str) -> Vec<(&str, std::string::String)> {
        lex(src).unwrap_err().into_iter().map(|e| (&src[e.span.start..e.span.end], e.message)).collect()
    }

    #[test]
    fn sample_program_is_zero_copy_and_loses_nothing() {
        let src = include_str!("../examples/particles.apx");
        let mut prev_end = 0;
        for t in lex(src).unwrap() {
            assert!(std::ptr::eq(t.text, &src[t.span.start..t.span.end]), "{t:?} was copied");
            let gap = &src[prev_end..t.span.start];
            assert_eq!(trivia_len(gap), gap.len(), "skipped source text {gap:?}");
            prev_end = t.span.end;
        }
        assert_eq!(prev_end, src.len());
    }

    #[test]
    fn keywords_need_a_whole_word() {
        assert_eq!(kinds("simd for soa comptime &mut f32 usize"), [Simd, For, Soa, Comptime, Amp, Mut, F32, Usize]);
        assert_eq!(kinds("simd_width form _soa f32x4 Fn"), [Ident; 5]);
        assert_eq!(kinds("extern import u8 external u80"), [Extern, Import, U8, Ident, Ident]);
    }

    #[test]
    fn numbers() {
        assert_eq!(kinds("0 42 1_000 0xFF_ff 0b1010"), [Int; 5]);
        assert_eq!(kinds("1.5 1e9 2.5E-3 1e+6"), [Float; 4]);
        assert_eq!(kinds("0..10"), [Int, DotDot, Int]);
        assert_eq!(kinds("a.b -1"), [Ident, Dot, Ident, Minus, Int]);
    }

    #[test]
    fn bad_numbers() {
        assert_eq!(errors("12abc"), [("12abc", "invalid suffix `abc` on number".into())]);
        assert_eq!(errors("1.0f32")[0].0, "1.0f32");
        assert_eq!(errors("1e")[0].0, "1e");
        assert_eq!(errors("0b102"), [("0b102", "invalid base-2 number `0b102`".into())]);
        assert_eq!(errors("0x_")[0].0, "0x_");
    }

    #[test]
    fn longest_operator_wins() {
        assert_eq!(
            kinds("-> - > -= .. . << <= < == = != !"),
            [Arrow, Minus, Gt, MinusEq, DotDot, Dot, Shl, LtEq, Lt, EqEq, Eq, NotEq, Not]
        );
        assert_eq!(
            kinds("&= |= ^= <<= >>= <<< = && &&="),
            [AmpEq, PipeEq, CaretEq, ShlEq, ShrEq, Shl, Lt, Eq, AndAnd, AndAnd, Eq]
        );
        assert_eq!(kinds("a&&b||c&d|e^f"), [Ident, AndAnd, Ident, OrOr, Ident, Amp, Ident, Pipe, Ident, Caret, Ident]);
    }

    #[test]
    fn skips_comments_and_whitespace() {
        assert_eq!(kinds(""), []);
        assert_eq!(kinds("// é only a comment"), []);
        assert_eq!(kinds("a // x\r\n\t// y\r\n/ b //"), [Ident, Slash, Ident]);
    }

    #[test]
    fn reports_every_error_and_survives_unicode() {
        let found: Vec<_> = errors("let é = @; 🚀").into_iter().map(|(text, _)| text).collect();
        assert_eq!(found, ["é", "@", "🚀"]);
    }

    #[test]
    fn strings() {
        assert_eq!(kinds(r#"print("a", "")"#), [Ident, LParen, String, Comma, String, RParen]);
        assert_eq!(kinds("str string"), [Str, Ident]);
        // Neither comments, code nor quotes with a backslash end a string.
        let src = r#""// { \" 🚀 \\" "\n\t\r""#;
        let texts: Vec<_> = lex(src).unwrap().iter().map(|t| t.text).collect();
        assert_eq!(texts, [r#""// { \" 🚀 \\""#, r#""\n\t\r""#, ""]);
    }

    #[test]
    fn bad_strings() {
        // Only the rest of the line belongs to the string, without the line break.
        let unterminated = "this string has no closing `\"` on the same line";
        for (src, at) in [
            ("a \"b c);\n\"d\"", "\"b c);"),
            ("a \"b\r\n\"d\"", "\"b"),
            ("\"", "\""),
            ("\"🚀", "\"🚀"),
            (r#""a\""#, r#""a\""#),
            ("\"a\\\nb\"\"", "\"a\\"),
        ] {
            assert_eq!(errors(src)[0], (at, unterminated.into()), "{src}");
        }
        // Every unknown escape, and only that.
        let found = errors("\"a\\qb\\é\\0\\n\" + \"\\'\" @");
        assert_eq!(found.iter().map(|(at, _)| *at).collect::<Vec<_>>(), [r"\q", r"\é", r"\0", "@"]);
        assert!(found[0].1.starts_with(r"unknown escape sequence `\q`; there are only `\n`"), "{}", found[0].1);
        assert_eq!(errors("\"a\0b\""), [("\0", "a string cannot contain a zero byte".into())]);
        assert_eq!(errors("\"\\q").len(), 2);
    }

    #[test]
    fn bytes() {
        assert_eq!(kinds(r#"'a' '\n' '\'' '\\' '\"' '"' ' '"#), [Byte; 7]);
        for (src, at) in
            [("'é'", "'é'"), ("'ab' + 1", "'ab'"), ("''", "''"), (r"'\q'", r"'\q'"), ("'a", "'a"), ("'", "'")]
        {
            let (found, message) = &errors(src)[0];
            assert!(*found == at && message.starts_with("`'` needs one ASCII character"), "{src}: {found} {message}");
        }
        assert_eq!(kinds("0..=9 => a | b"), [Int, DotDotEq, Int, FatArrow, Ident, Pipe, Ident]);
    }
}
