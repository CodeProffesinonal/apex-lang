use std::rc::Rc;

use crate::ast::*;
use crate::diagnostics::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind, escape};

type Result<T> = std::result::Result<T, Diagnostic>;

/// `tokens` must end with `Eof`, as `lex` guarantees. Reports every syntax error it can find.
#[cfg(test)]
pub fn parse<'src>(tokens: &[Token<'src>]) -> std::result::Result<Program<'src>, Vec<Diagnostic>> {
    let mut program = Program::default();
    parse_into(&mut program, tokens).map(|()| program)
}

/// Adds another file to the program.
pub fn parse_into<'src>(
    program: &mut Program<'src>,
    tokens: &[Token<'src>],
) -> std::result::Result<(), Vec<Diagnostic>> {
    let mut parser =
        Parser { tokens, pos: 0, struct_literals: true, value_block: false, arm: false, braces: 0, errors: Vec::new() };
    while parser.peek().kind != TokenKind::Eof {
        let start = parser.pos;
        parser.braces = 0;
        if let Err(e) = parser.item(program) {
            parser.errors.push(e);
            // These words only appear at the top level, so the next one starts a new item.
            while parser.pos == start || !(parser.at_item() || parser.peek().kind == TokenKind::Eof) {
                parser.pos += 1;
            }
        }
    }
    if parser.errors.is_empty() { Ok(()) } else { Err(parser.errors) }
}

struct Parser<'tok, 'src> {
    tokens: &'tok [Token<'src>],
    pos: usize,
    /// Off in `if`/`while`/`for` headers, where `name {` starts the body.
    struct_literals: bool,
    /// Directly inside a `comptime` block, which ends with a value.
    value_block: bool,
    /// In a statement behind a `=>`, which needs no `;`.
    arm: bool,
    /// How many `{` are open.
    braces: usize,
    errors: Vec<Diagnostic>,
}

impl<'src> Parser<'_, 'src> {
    fn peek(&self) -> Token<'src> {
        self.tokens[self.pos]
    }

    fn advance(&mut self) -> Token<'src> {
        let token = self.peek();
        match token.kind {
            TokenKind::LBrace => self.braces += 1,
            TokenKind::RBrace => self.braces = self.braces.saturating_sub(1),
            _ => {}
        }
        if token.kind != TokenKind::Eof {
            self.pos += 1;
        }
        token
    }

    fn eat(&mut self, kind: TokenKind) -> bool {
        let found = self.peek().kind == kind;
        if found {
            self.advance();
        }
        found
    }

    fn expect(&mut self, kind: TokenKind, expected: &str) -> Result<Token<'src>> {
        if self.peek().kind == kind { Ok(self.advance()) } else { self.unexpected(expected) }
    }

    /// In a `match`, `,` or `}` ends a statement too.
    fn at_arm_end(&self) -> bool {
        self.arm && matches!(self.peek().kind, TokenKind::Comma | TokenKind::RBrace)
    }

    /// Points just after the previous token, since the next one is often on another line.
    fn semicolon(&mut self) -> Result<()> {
        if self.at_arm_end() || self.eat(TokenKind::Semi) {
            return Ok(());
        }
        let end = self.prev_end();
        Err(Diagnostic { message: "expected `;`".into(), span: Span { start: end, end } })
    }

    fn unexpected<T>(&self, expected: &str) -> Result<T> {
        let token = self.peek();
        let found = match token.kind {
            TokenKind::Eof => "end of file".into(),
            _ => format!("`{}`", token.text),
        };
        Err(Diagnostic { message: format!("expected {expected}, found {found}"), span: token.span })
    }

    fn prev_end(&self) -> usize {
        self.pos.checked_sub(1).map_or(0, |i| self.tokens[i].span.end)
    }

    fn span_from(&self, start: usize) -> Span {
        Span { start, end: self.prev_end() }
    }

    /// Comma-separated items up to and including `close`. A trailing comma is fine.
    fn list<T>(&mut self, close: TokenKind, expected: &str, item: impl Fn(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let mut items = Vec::new();
        while self.peek().kind != close {
            items.push(item(self)?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(close, expected)?;
        Ok(items)
    }

    fn name(&mut self) -> Result<Name<'src>> {
        let token = self.expect(TokenKind::Ident, "a name")?;
        Ok(Name { text: token.text, span: token.span })
    }

    // ---- Items ----

    fn at_item(&self) -> bool {
        match self.peek().kind {
            TokenKind::Fn | TokenKind::Struct | TokenKind::Enum | TokenKind::Extern | TokenKind::Import => true,
            // `Eof` is always last, so there is a token after `comptime`.
            TokenKind::Comptime => matches!(self.tokens[self.pos + 1].kind, TokenKind::Fn | TokenKind::Let),
            _ => false,
        }
    }

    fn item(&mut self, program: &mut Program<'src>) -> Result<()> {
        match self.peek().kind {
            TokenKind::Struct => program.structs.push(self.structure()?),
            TokenKind::Enum => {
                self.advance();
                let name = self.name()?;
                self.expect(TokenKind::LBrace, "`{`")?;
                let variants = self.list(TokenKind::RBrace, "`,` or `}`", Self::name)?;
                program.enums.push(Enum { name, variants });
            }
            TokenKind::Comptime if self.tokens[self.pos + 1].kind == TokenKind::Let => {
                program.constants.push(self.constant()?);
            }
            TokenKind::Fn | TokenKind::Comptime => program.functions.push(self.function()?),
            TokenKind::Extern => self.external(program)?,
            // `Source::load` has added the file already.
            TokenKind::Import => {
                self.advance();
                self.expect(TokenKind::String, "the name of a file, as in `import \"file.apx\";`")?;
                self.semicolon()?;
            }
            _ => return self.unexpected("`fn`, `struct`, `enum`, `extern`, `import`, `comptime fn` or `comptime let`"),
        }
        Ok(())
    }

    fn constant(&mut self) -> Result<Constant<'src>> {
        self.expect(TokenKind::Comptime, "`comptime`")?;
        self.expect(TokenKind::Let, "`let`")?;
        let name = self.name()?;
        let ty = if self.eat(TokenKind::Colon) { Some(self.ty()?) } else { None };
        self.expect(TokenKind::Eq, "`=` and a value")?;
        let value = self.expr()?;
        self.semicolon()?;
        Ok(Constant { name, ty, value })
    }

    fn structure(&mut self) -> Result<Struct<'src>> {
        self.expect(TokenKind::Struct, "`struct`")?;
        let name = self.name()?;
        self.expect(TokenKind::LBrace, "`{`")?;
        let fields = self.list(TokenKind::RBrace, "`,` or `}`", Self::field)?;
        Ok(Struct { name, fields })
    }

    fn function(&mut self) -> Result<Function<'src>> {
        let comptime = self.eat(TokenKind::Comptime);
        let mut function = self.declaration()?;
        function.comptime = comptime;
        function.body = self.block()?;
        Ok(function)
    }

    /// `extern "library" { fn name(parameters) -> type; ... }`, or without a library for what is always there.
    fn external(&mut self, program: &mut Program<'src>) -> Result<()> {
        self.expect(TokenKind::Extern, "`extern`")?;
        let library = self.peek();
        if self.eat(TokenKind::String) {
            program.libraries.push(unescape(library.text));
        }
        self.expect(TokenKind::LBrace, "`{`")?;
        while !self.eat(TokenKind::RBrace) {
            if self.peek().kind != TokenKind::Fn {
                return self.unexpected("`fn` or `}`");
            }
            match self.declaration().and_then(|function| self.semicolon().map(|()| function)) {
                Ok(function) => program.functions.push(Function { external: true, ..function }),
                Err(e) => {
                    self.errors.push(e);
                    while !matches!(self.peek().kind, TokenKind::Fn | TokenKind::RBrace | TokenKind::Eof) {
                        self.advance();
                    }
                }
            }
        }
        Ok(())
    }

    /// A function up to its body.
    fn declaration(&mut self) -> Result<Function<'src>> {
        self.expect(TokenKind::Fn, "`fn`")?;
        let name = self.name()?;
        self.expect(TokenKind::LParen, "`(`")?;
        let params = self.list(TokenKind::RParen, "`,` or `)`", Self::field)?;
        let ret = if self.eat(TokenKind::Arrow) { Some(self.ty()?) } else { None };
        Ok(Function { comptime: false, external: false, name, params, ret, body: Vec::new() })
    }

    fn field(&mut self) -> Result<Field<'src>> {
        let name = self.name()?;
        self.expect(TokenKind::Colon, "`:` and a type")?;
        Ok(Field { name, ty: self.ty()? })
    }

    fn ty(&mut self) -> Result<Type<'src>> {
        let token = self.peek();
        let simple = match token.kind {
            TokenKind::U8 => TypeKind::U8,
            TokenKind::I32 => TypeKind::I32,
            TokenKind::I64 => TypeKind::I64,
            TokenKind::Usize => TypeKind::Usize,
            TokenKind::F32 => TypeKind::F32,
            TokenKind::F64 => TypeKind::F64,
            TokenKind::Bool => TypeKind::Bool,
            TokenKind::Str => TypeKind::Str,
            TokenKind::Ident => TypeKind::Struct(token.text),
            TokenKind::Soa => {
                self.advance();
                self.expect(TokenKind::LBracket, "`[`")?;
                let element = Box::new(self.ty()?);
                let (sized, grows) = (self.eat(TokenKind::Semi), self.eat(TokenKind::DotDot));
                let len = if sized && !grows { Some(Box::new(self.expr()?)) } else { None };
                self.expect(TokenKind::RBracket, if sized { "`]`" } else { "`;` or `]`" })?;
                let kind = TypeKind::Soa { element, len, grows };
                return Ok(Type { kind, span: self.span_from(token.span.start) });
            }
            TokenKind::Amp => {
                self.advance();
                let mutable = self.eat(TokenKind::Mut);
                let target = Box::new(self.ty()?);
                return Ok(Type { kind: TypeKind::Ref { mutable, target }, span: self.span_from(token.span.start) });
            }
            _ => return self.unexpected("a type"),
        };
        self.advance();
        Ok(Type { kind: simple, span: token.span })
    }

    // ---- Statements ----

    /// Statements with an error are reported and left out.
    fn block(&mut self) -> Result<Block<'src>> {
        self.block_with(false)
    }

    fn block_with(&mut self, value: bool) -> Result<Block<'src>> {
        let outer = (self.value_block, self.arm);
        (self.value_block, self.arm) = (value, false);
        let block = self.stmts();
        (self.value_block, self.arm) = outer;
        block
    }

    fn stmts(&mut self) -> Result<Block<'src>> {
        self.expect(TokenKind::LBrace, "`{`")?;
        let braces = self.braces;
        let mut stmts = Vec::new();
        while !self.eat(TokenKind::RBrace) {
            if self.at_item() || self.peek().kind == TokenKind::Eof {
                return self.unexpected("`}`");
            }
            match self.stmt() {
                Ok(s) => stmts.push(s),
                Err(e) => {
                    self.errors.push(e);
                    self.skip_stmt(braces);
                }
            }
        }
        Ok(stmts)
    }

    /// Moves to where the next statement probably starts, in the block that has `braces` open.
    fn skip_stmt(&mut self, braces: usize) {
        use TokenKind::*;
        while !self.at_item() && self.peek().kind != Eof {
            let starts = matches!(
                self.peek().kind,
                Let | Return | If | Match | While | For | Simd | Parallel | Gpu | Break | Continue
            );
            if self.braces <= braces && (starts || self.peek().kind == RBrace) {
                return;
            }
            // A `}` can also end a struct literal in the middle of a statement.
            let ends = match self.advance().kind {
                Semi => true,
                RBrace => !matches!(self.peek().kind, Semi | Comma | RParen | Else),
                _ => false,
            };
            if ends && self.braces <= braces {
                return;
            }
        }
    }

    fn stmt(&mut self) -> Result<Stmt<'src>> {
        let start = self.peek().span.start;
        let kind = match self.peek().kind {
            TokenKind::Let => self.let_stmt()?,
            TokenKind::Return => {
                self.advance();
                let ends = self.peek().kind == TokenKind::Semi || self.at_arm_end();
                let value = if ends { None } else { Some(self.expr()?) };
                self.semicolon()?;
                StmtKind::Return(value)
            }
            TokenKind::If => self.if_stmt()?,
            TokenKind::Match => {
                self.advance();
                StmtKind::Match(self.header_expr()?, self.arms(Self::arm_block)?)
            }
            TokenKind::While => {
                self.advance();
                StmtKind::While { cond: self.header_expr()?, body: self.block()? }
            }
            TokenKind::For | TokenKind::Simd | TokenKind::Parallel | TokenKind::Gpu => self.for_stmt()?,
            TokenKind::Break => {
                self.advance();
                self.semicolon()?;
                StmtKind::Break
            }
            TokenKind::Continue => {
                self.advance();
                self.semicolon()?;
                StmtKind::Continue
            }
            _ => self.expr_stmt()?,
        };
        Ok(Stmt { kind, span: self.span_from(start) })
    }

    fn let_stmt(&mut self) -> Result<StmtKind<'src>> {
        self.expect(TokenKind::Let, "`let`")?;
        let mutable = self.eat(TokenKind::Mut);
        let name = self.name()?;
        let ty = if self.eat(TokenKind::Colon) { Some(self.ty()?) } else { None };
        self.expect(TokenKind::Eq, "`=` and a starting value")?;
        let value = self.expr()?;
        self.semicolon()?;
        Ok(StmtKind::Let { mutable, name, ty, value })
    }

    fn if_stmt(&mut self) -> Result<StmtKind<'src>> {
        self.expect(TokenKind::If, "`if`")?;
        let cond = self.header_expr()?;
        let then = self.block()?;
        let otherwise = if !self.eat(TokenKind::Else) {
            Vec::new()
        } else if self.peek().kind == TokenKind::If {
            vec![self.stmt()?]
        } else {
            self.block()?
        };
        Ok(StmtKind::If { cond, then, otherwise })
    }

    /// The cases of a `match`, separated by commas. One is not needed after a `}`.
    fn arms<T>(&mut self, then: impl Fn(&mut Self) -> Result<T>) -> Result<Vec<Arm<'src, T>>> {
        self.expect(TokenKind::LBrace, "`{`")?;
        let mut arms = Vec::new();
        while !self.eat(TokenKind::RBrace) {
            let start = self.peek().span.start;
            let mut patterns = vec![self.pattern()?];
            while self.eat(TokenKind::Pipe) {
                patterns.push(self.pattern()?);
            }
            let span = self.span_from(start);
            self.expect(TokenKind::FatArrow, "`|` or `=>`")?;
            arms.push(Arm { patterns, then: then(self)?, span });
            let ended = matches!(self.tokens[self.pos - 1].kind, TokenKind::RBrace | TokenKind::Semi);
            if !self.eat(TokenKind::Comma) && !ended && self.peek().kind != TokenKind::RBrace {
                return self.unexpected("`,` or `}`");
            }
        }
        Ok(arms)
    }

    fn pattern(&mut self) -> Result<Pattern<'src>> {
        if self.peek().text == "_" {
            self.advance();
            return Ok(Pattern::Any);
        }
        // Anything that binds tighter than the `|` between two patterns.
        let first = self.binary(5)?;
        Ok(if self.eat(TokenKind::DotDotEq) { Pattern::Range(first, self.binary(5)?) } else { Pattern::Value(first) })
    }

    fn arm_block(&mut self) -> Result<Block<'src>> {
        if self.peek().kind == TokenKind::LBrace {
            return self.block();
        }
        let outer = (self.value_block, self.arm);
        (self.value_block, self.arm) = (false, true);
        let stmt = self.stmt();
        (self.value_block, self.arm) = outer;
        Ok(vec![stmt?])
    }

    fn for_stmt(&mut self) -> Result<StmtKind<'src>> {
        let gpu = self.eat(TokenKind::Gpu);
        let parallel = gpu || self.eat(TokenKind::Parallel);
        let simd = self.eat(TokenKind::Simd);
        self.expect(TokenKind::For, "`for`")?;
        let var = self.name()?;
        self.expect(TokenKind::In, "`in`")?;
        let first = self.header_expr()?;
        let iter =
            if self.eat(TokenKind::DotDot) { Iter::Range(first, self.header_expr()?) } else { Iter::Elements(first) };
        Ok(StmtKind::For { gpu, parallel, simd, var, iter, body: self.block()? })
    }

    fn expr_stmt(&mut self) -> Result<StmtKind<'src>> {
        let target = self.expr()?;
        let op = match self.peek().kind {
            TokenKind::Eq => None,
            TokenKind::PlusEq => Some(BinaryOp::Add),
            TokenKind::MinusEq => Some(BinaryOp::Sub),
            TokenKind::StarEq => Some(BinaryOp::Mul),
            TokenKind::SlashEq => Some(BinaryOp::Div),
            TokenKind::PercentEq => Some(BinaryOp::Rem),
            TokenKind::AmpEq => Some(BinaryOp::BitAnd),
            TokenKind::PipeEq => Some(BinaryOp::BitOr),
            TokenKind::CaretEq => Some(BinaryOp::BitXor),
            TokenKind::ShlEq => Some(BinaryOp::Shl),
            TokenKind::ShrEq => Some(BinaryOp::Shr),
            TokenKind::RBrace if self.value_block => return Ok(StmtKind::Value(target)),
            _ => {
                self.semicolon()?;
                return Ok(StmtKind::Expr(target));
            }
        };
        self.advance();
        let value = self.expr()?;
        self.semicolon()?;
        Ok(StmtKind::Assign { target, op, value })
    }

    // ---- Expressions, loosest binding first ----

    fn expr(&mut self) -> Result<Expr<'src>> {
        self.expr_with(true)
    }

    fn header_expr(&mut self) -> Result<Expr<'src>> {
        self.expr_with(false)
    }

    fn expr_with(&mut self, struct_literals: bool) -> Result<Expr<'src>> {
        let outer = std::mem::replace(&mut self.struct_literals, struct_literals);
        let expr = self.binary(0);
        self.struct_literals = outer;
        expr
    }

    /// Pratt loop: takes every operator that binds at least as tightly as `min`.
    fn binary(&mut self, min: u8) -> Result<Expr<'src>> {
        let mut left = self.cast()?;
        let mut prev = 0;
        while let Some((op, power)) = binary_op(self.peek().kind) {
            if power < min {
                break;
            }
            let token = self.advance();
            if power == COMPARISON && prev == COMPARISON {
                return Err(Diagnostic {
                    message: "comparisons cannot be chained; join them with `&&`".into(),
                    span: token.span,
                });
            }
            let right = self.binary(power + 1)?;
            let span = Span { start: left.span.start, end: right.span.end };
            left = Expr { kind: ExprKind::Binary(op, Box::new(left), Box::new(right)), span };
            prev = power;
        }
        Ok(left)
    }

    fn cast(&mut self) -> Result<Expr<'src>> {
        let mut expr = self.unary()?;
        while self.eat(TokenKind::As) {
            let ty = self.ty()?;
            let span = self.span_from(expr.span.start);
            expr = Expr { kind: ExprKind::Cast(Box::new(expr), ty), span };
        }
        Ok(expr)
    }

    fn unary(&mut self) -> Result<Expr<'src>> {
        let token = self.peek();
        let mut op = match token.kind {
            TokenKind::Minus => UnaryOp::Neg,
            TokenKind::Not => UnaryOp::Not,
            TokenKind::Star => UnaryOp::Deref,
            TokenKind::Amp => UnaryOp::Ref,
            _ => return self.postfix(),
        };
        self.advance();
        if op == UnaryOp::Ref && self.eat(TokenKind::Mut) {
            op = UnaryOp::RefMut;
        }
        let operand = self.unary()?;
        Ok(Expr { kind: ExprKind::Unary(op, Box::new(operand)), span: self.span_from(token.span.start) })
    }

    fn postfix(&mut self) -> Result<Expr<'src>> {
        let start = self.peek().span.start;
        let mut expr = self.primary()?;
        loop {
            let kind = if self.eat(TokenKind::Dot) {
                ExprKind::Field(Box::new(expr), self.name()?)
            } else if self.eat(TokenKind::LBracket) {
                let start = if self.peek().kind == TokenKind::DotDot { None } else { Some(Box::new(self.expr()?)) };
                if self.eat(TokenKind::DotDot) {
                    let all = self.peek().kind == TokenKind::RBracket;
                    let end = if all { None } else { Some(Box::new(self.expr()?)) };
                    self.expect(TokenKind::RBracket, "`]`")?;
                    ExprKind::Slice(Box::new(expr), [start, end])
                } else {
                    self.expect(TokenKind::RBracket, "`]`")?;
                    ExprKind::Index(Box::new(expr), start.expect("there was no `..`"))
                }
            } else {
                return Ok(expr);
            };
            expr = Expr { kind, span: self.span_from(start) };
        }
    }

    fn primary(&mut self) -> Result<Expr<'src>> {
        let token = self.peek();
        let kind = match token.kind {
            TokenKind::Int | TokenKind::Float => {
                self.advance();
                number(token)?
            }
            TokenKind::True | TokenKind::False => {
                self.advance();
                ExprKind::Bool(token.kind == TokenKind::True)
            }
            TokenKind::String => {
                self.advance();
                ExprKind::StringLiteral(unescape(token.text))
            }
            TokenKind::Byte => {
                self.advance();
                ExprKind::Byte(unescape(token.text).as_bytes()[0])
            }
            TokenKind::LBracket => {
                self.advance();
                ExprKind::List(self.list(TokenKind::RBracket, "`,` or `]`", Self::expr)?)
            }
            TokenKind::Match => {
                self.advance();
                ExprKind::Match(Box::new(self.header_expr()?), self.arms(Self::expr)?)
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.expr()?;
                self.expect(TokenKind::RParen, "`)`")?;
                inner.kind
            }
            TokenKind::Comptime => {
                self.advance();
                ExprKind::Comptime(self.block_with(true)?)
            }
            TokenKind::If => {
                self.advance();
                let cond = self.header_expr()?;
                let then = self.branch_value()?;
                self.expect(TokenKind::Else, "`else`: an `if` that is used as a value always needs one")?;
                let otherwise = if self.peek().kind == TokenKind::If { self.primary()? } else { self.branch_value()? };
                ExprKind::If(Box::new([cond, then, otherwise]))
            }
            TokenKind::Soa => {
                self.advance();
                self.expect(TokenKind::LBracket, "`[`")?;
                let element = self.ty()?;
                self.expect(TokenKind::Semi, "`;` and a length")?;
                let len = if self.eat(TokenKind::DotDot) { None } else { Some(Box::new(self.expr()?)) };
                self.expect(TokenKind::RBracket, "`]`")?;
                ExprKind::Soa { element, len }
            }
            TokenKind::Ident => {
                let name = self.name()?;
                if self.eat(TokenKind::LParen) {
                    ExprKind::Call(name, self.list(TokenKind::RParen, "`,` or `)`", Self::expr)?)
                } else if self.struct_literals && self.eat(TokenKind::LBrace) {
                    ExprKind::Struct(name, self.list(TokenKind::RBrace, "`,` or `}`", Self::field_value)?)
                } else {
                    ExprKind::Var(name.text)
                }
            }
            _ => return self.unexpected("an expression"),
        };
        Ok(Expr { kind, span: self.span_from(token.span.start) })
    }

    /// `{ value }`
    fn branch_value(&mut self) -> Result<Expr<'src>> {
        self.expect(TokenKind::LBrace, "`{`")?;
        let value = self.expr()?;
        self.expect(TokenKind::RBrace, "`}`: each branch of an `if` that is used as a value is a single value")?;
        Ok(value)
    }

    fn field_value(&mut self) -> Result<(Name<'src>, Expr<'src>)> {
        let name = self.name()?;
        self.expect(TokenKind::Colon, "`:` and a value")?;
        Ok((name, self.expr()?))
    }
}

/// The lexer has checked the digits, so the only failure left is size.
fn number<'src>(token: Token) -> Result<ExprKind<'src>> {
    let digits = token.text.replace('_', "");
    let value = if token.kind == TokenKind::Float {
        digits.parse().ok().filter(|f: &f64| f.is_finite()).map(ExprKind::Float)
    } else if let Some(hex) = digits.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok().map(ExprKind::Int)
    } else if let Some(bin) = digits.strip_prefix("0b") {
        u64::from_str_radix(bin, 2).ok().map(ExprKind::Int)
    } else {
        digits.parse().ok().map(ExprKind::Int)
    };
    value.ok_or_else(|| Diagnostic { message: "number is too large".into(), span: token.span })
}

/// `literal` still has its quotes. The lexer has checked the escape sequences.
pub fn unescape(literal: &str) -> Rc<str> {
    let mut chars = literal[1..literal.len() - 1].chars();
    let next = || match chars.next()? {
        '\\' => escape(chars.next()?),
        c => Some(c),
    };
    std::iter::from_fn(next).collect::<String>().into()
}

const COMPARISON: u8 = 3;

/// Operator and binding power, in Rust's order. Higher binds tighter.
fn binary_op(kind: TokenKind) -> Option<(BinaryOp, u8)> {
    Some(match kind {
        TokenKind::OrOr => (BinaryOp::Or, 1),
        TokenKind::AndAnd => (BinaryOp::And, 2),
        TokenKind::EqEq => (BinaryOp::Eq, COMPARISON),
        TokenKind::NotEq => (BinaryOp::Ne, COMPARISON),
        TokenKind::Lt => (BinaryOp::Lt, COMPARISON),
        TokenKind::LtEq => (BinaryOp::Le, COMPARISON),
        TokenKind::Gt => (BinaryOp::Gt, COMPARISON),
        TokenKind::GtEq => (BinaryOp::Ge, COMPARISON),
        TokenKind::Pipe => (BinaryOp::BitOr, 4),
        TokenKind::Caret => (BinaryOp::BitXor, 5),
        TokenKind::Amp => (BinaryOp::BitAnd, 6),
        TokenKind::Shl => (BinaryOp::Shl, 7),
        TokenKind::Shr => (BinaryOp::Shr, 7),
        TokenKind::Plus => (BinaryOp::Add, 8),
        TokenKind::Minus => (BinaryOp::Sub, 8),
        TokenKind::Star => (BinaryOp::Mul, 9),
        TokenKind::Slash => (BinaryOp::Div, 9),
        TokenKind::Percent => (BinaryOp::Rem, 9),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::lex;

    fn program(src: &str) -> Program<'_> {
        parse(&lex(src).unwrap()).unwrap_or_else(|e| panic!("{}", e[0].render("test", src)))
    }

    /// Statements of `fn f() { src }`, passed to `check`.
    fn with_stmts(src: &str, check: impl Fn(&[Stmt])) {
        check(&program(&format!("fn f() {{ {src} }}")).functions[0].body);
    }

    /// Fully parenthesised form, so tests can see how operators were grouped.
    fn show(e: &Expr) -> String {
        match &e.kind {
            ExprKind::Int(n) => n.to_string(),
            ExprKind::Float(n) => format!("{n:?}"),
            ExprKind::Bool(b) => b.to_string(),
            ExprKind::StringLiteral(text) => format!("{text:?}"),
            ExprKind::Var(name) => name.to_string(),
            ExprKind::Unary(op, x) => format!("({op:?} {})", show(x)),
            ExprKind::Binary(op, l, r) => format!("({} {op:?} {})", show(l), show(r)),
            ExprKind::Cast(x, ty) => format!("({} as {:?})", show(x), ty.kind),
            ExprKind::Field(x, name) => format!("{}.{}", show(x), name.text),
            ExprKind::Index(x, i) => format!("{}[{}]", show(x), show(i)),
            ExprKind::Call(f, args) => format!("{}({})", f.text, args.iter().map(show).collect::<Vec<_>>().join(", ")),
            ExprKind::Struct(name, fields) => {
                let fields: Vec<_> = fields.iter().map(|(n, v)| format!("{}: {}", n.text, show(v))).collect();
                format!("{} {{ {} }}", name.text, fields.join(", "))
            }
            ExprKind::Comptime(_) => "comptime".into(),
            ExprKind::If(parts) => {
                format!("if {} {{ {} }} else {{ {} }}", show(&parts[0]), show(&parts[1]), show(&parts[2]))
            }
            ExprKind::Soa { element, len } => {
                format!("soa[{:?}; {}]", element.kind, len.as_ref().map_or("..".into(), |len| show(len)))
            }
            ExprKind::Byte(b) => format!("{:?}", *b as char),
            ExprKind::List(items) => format!("[{}]", items.iter().map(show).collect::<Vec<_>>().join(", ")),
            ExprKind::Slice(soa, ends) => {
                let [start, end] = ends.each_ref().map(|end| end.as_ref().map_or(String::new(), |end| show(end)));
                format!("{}[{start}..{end}]", show(soa))
            }
            ExprKind::Match(value, arms) => {
                let pattern = |p: &Pattern| match p {
                    Pattern::Any => "_".into(),
                    Pattern::Value(e) => show(e),
                    Pattern::Range(a, b) => format!("{}..={}", show(a), show(b)),
                };
                let arm = |arm: &Arm<Expr>| {
                    let patterns: Vec<_> = arm.patterns.iter().map(pattern).collect();
                    format!("{} => {}", patterns.join(" | "), show(&arm.then))
                };
                format!("match {} {{ {} }}", show(value), arms.iter().map(arm).collect::<Vec<_>>().join(", "))
            }
        }
    }

    fn expr(src: &str) -> String {
        let src = format!("fn f() {{ return {src}; }}");
        match &program(&src).functions[0].body[0].kind {
            StmtKind::Return(Some(e)) => show(e),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn lists_parts_and_matches() {
        assert_eq!(expr("[1, a, 'x',]"), "[1, a, 'x']");
        assert_eq!(expr("soa[i32; ..]"), "soa[I32; ..]");
        assert_eq!(
            expr("a[..] == b[1..] + c[..n - 1] * d[1..2]"),
            "(a[..] Eq (b[1..] Add (c[..(n Sub 1)] Mul d[1..2])))"
        );
        let text = "match x { 1 | 2..=3 => a, -4 => b, Kind.Big => { 5 }, _ => c }";
        assert!(error(&format!("fn f() {{ return {text}; }}")).0.starts_with("expected an expression, found `{`"));
        let text = "match x { 1 | 2..=3 => a, -4 => b, 'c' | K.Big => c }";
        assert_eq!(expr(text), "match x { 1 | 2..=3 => a, (Neg 4) => b, 'c' | K.Big => c }");
        // As a statement: a block needs no comma behind it, and a single statement no `;`.
        let src = "fn f() { match x { 1 => { g(); } 2 => h(), 3 => return, _ => { } } match y { true => a = 1, _ => break } }";
        let program = program(src);
        let [StmtKind::Match(_, first), StmtKind::Match(_, second)] =
            [0, 1].map(|i| &program.functions[0].body[i].kind)
        else {
            panic!("{program:#?}")
        };
        assert_eq!(first.iter().map(|arm| arm.then.len()).collect::<Vec<_>>(), [1, 1, 1, 0]);
        assert!(matches!(second[0].then[0].kind, StmtKind::Assign { .. }));
        let program = self::program("enum Kind { Small, Big, } enum One { A }");
        assert_eq!(program.enums.iter().map(|e| e.variants.len()).collect::<Vec<_>>(), [2, 1]);
        for (src, message, at) in [
            ("fn f() { match x { 1 => g() 2 => h() } }", "expected `;`", ""),
            ("fn f() { match x { 1 g() } }", "expected `|` or `=>`, found `g`", "g"),
            ("fn f() { let a = [1 2]; }", "expected `,` or `]`, found `2`", "2"),
            ("enum K { A B }", "expected `,` or `}`, found `B`", "B"),
        ] {
            assert_eq!(error(src), (message.into(), at), "{src}");
        }
    }

    /// Each error message and the source text it points at.
    fn all_errors(src: &str) -> Vec<(String, &str)> {
        let errors = parse(&lex(src).unwrap()).unwrap_err();
        errors.into_iter().map(|e| (e.message, &src[e.span.start..e.span.end])).collect()
    }

    /// The only error.
    #[track_caller]
    fn error(src: &str) -> (String, &str) {
        let errors = all_errors(src);
        assert_eq!(errors.len(), 1, "{errors:?}");
        errors.into_iter().next().unwrap()
    }

    #[test]
    fn sample_program() {
        let p = program(include_str!("../examples/particles.apx"));
        let fields: Vec<_> = p.structs[0].fields.iter().map(|f| f.name.text).collect();
        assert_eq!((p.structs[0].name.text, fields), ("Particle", vec!["x", "y", "vx", "vy"]));

        let [update, main] = &p.functions[..] else { panic!() };
        assert_eq!((update.name.text, main.name.text), ("update_particles", "main"));
        let TypeKind::Ref { mutable: true, target } = &update.params[0].ty.kind else { panic!() };
        let TypeKind::Soa { element, len: None, .. } = &target.kind else { panic!() };
        assert!(matches!(element.kind, TypeKind::Struct("Particle")));
        assert!(matches!(update.ret.as_ref().unwrap().kind, TypeKind::F32));

        let StmtKind::For { parallel: false, simd: true, var, iter: Iter::Elements(items), body, .. } =
            &update.body[1].kind
        else {
            panic!()
        };
        assert_eq!((var.text, show(items).as_str(), body.len()), ("p", "particles", 3));
        let StmtKind::Assign { target, op: Some(BinaryOp::Add), value } = &body[2].kind else { panic!() };
        assert_eq!(show(target), "total_energy");
        assert_eq!(show(value), "(((p.vx Mul p.vx) Add (p.vy Mul p.vy)) Mul 0.5)");

        let StmtKind::Let { mutable: true, ty: None, value, .. } = &main.body[0].kind else { panic!() };
        assert_eq!(show(value), "soa[Struct(\"Particle\"); 100000]");
        let StmtKind::Let { mutable: false, value, .. } = &main.body[1].kind else { panic!() };
        assert_eq!(show(value), "update_particles((RefMut swarm), 0.016)");
    }

    #[test]
    fn operator_grouping() {
        assert_eq!(expr("a + b * c - d"), "((a Add (b Mul c)) Sub d)");
        assert_eq!(expr("a - b - c"), "((a Sub b) Sub c)");
        assert_eq!(expr("(a + b) * c"), "((a Add b) Mul c)");
        assert_eq!(expr("a < b && c == d || !e"), "(((a Lt b) And (c Eq d)) Or (Not e))");
        assert_eq!(expr("a | b ^ c & d << 1 + 2"), "(a BitOr (b BitXor (c BitAnd (d Shl (1 Add 2)))))");
        assert_eq!(expr("-a.b[i + 1].c * 2"), "((Neg a.b[(i Add 1)].c) Mul 2)");
        assert_eq!(expr("-1 as f32 * *p"), "(((Neg 1) as F32) Mul (Deref p))");
        assert_eq!(expr("(a < b) == c"), "((a Lt b) Eq c)");
    }

    #[test]
    fn literals_and_calls() {
        assert_eq!(expr("f(1_000, 0xFF, 0b101, 1_0.5e1, true,)"), "f(1000, 255, 5, 105.0, true)");
        assert_eq!(expr("0xFFFF_FFFF_FFFF_FFFF"), u64::MAX.to_string());
        assert_eq!(expr("P { x: 1.0, y: g() }"), "P { x: 1.0, y: g() }");
    }

    #[test]
    fn string_literals() {
        assert_eq!(expr(r#"print("energy =", e)"#), r#"print("energy =", e)"#);
        with_stmts(r#""a\tb\n\r\\n\"é"; "";"#, |s| {
            let text = |s: &Stmt| match &s.kind {
                StmtKind::Expr(Expr { kind: ExprKind::StringLiteral(text), .. }) => text.to_string(),
                other => panic!("{other:?}"),
            };
            assert_eq!((text(&s[0]), text(&s[1])), ("a\tb\n\r\\n\"é".into(), "".into()));
        });
        assert_eq!(error(r#"fn f() { print("a" "b"); }"#).0, r#"expected `,` or `)`, found `"b"`"#);
    }

    #[test]
    fn statements() {
        with_stmts("simd for i in 0..n * 2 { } for p in ps { }", |s| {
            let StmtKind::For { simd: true, iter: Iter::Range(a, b), .. } = &s[0].kind else { panic!() };
            assert_eq!((show(a), show(b)), ("0".into(), "(n Mul 2)".into()));
            assert!(matches!(s[1].kind, StmtKind::For { simd: false, iter: Iter::Elements(_), .. }));
        });
        with_stmts("if a { } else if b { x = 1; } else { g(); return; }", |s| {
            let StmtKind::If { then, otherwise, .. } = &s[0].kind else { panic!() };
            assert!(then.is_empty());
            let StmtKind::If { then, otherwise, .. } = &otherwise[0].kind else { panic!() };
            assert!(matches!(then[0].kind, StmtKind::Assign { op: None, .. }));
            assert!(matches!(
                otherwise[..],
                [Stmt { kind: StmtKind::Expr(_), .. }, Stmt { kind: StmtKind::Return(None), .. }]
            ));
        });
        with_stmts("a %= b; a &= b; a |= b; a ^= b; a <<= b; a >>= b;", |s| {
            use BinaryOp::*;
            let op = |s: &Stmt| if let StmtKind::Assign { op, .. } = s.kind { op } else { None };
            assert_eq!(s.iter().filter_map(op).collect::<Vec<_>>(), [Rem, BitAnd, BitOr, BitXor, Shl, Shr]);
        });
        with_stmts("break; continue;", |s| {
            assert!(matches!(s, [Stmt { kind: StmtKind::Break, .. }, Stmt { kind: StmtKind::Continue, .. }]));
        });
        assert!(program("comptime fn f() {}").functions[0].comptime);
    }

    #[test]
    fn if_as_a_value() {
        assert_eq!(expr("if a < b { 1 } else { 2 } + 3"), "(if (a Lt b) { 1 } else { 2 } Add 3)");
        assert_eq!(expr("if a { 1 } else if b { 2 } else { f(3) }"), "if a { 1 } else { if b { 2 } else { f(3) } }");
        // At the start of a statement it stays one.
        with_stmts("if a { f(); } -1;", |s| assert!(matches!(s[0].kind, StmtKind::If { .. }) && s.len() == 2));
        let found = error("fn f() { let x = if a { 1 }; }");
        assert_eq!(found, ("expected `else`: an `if` that is used as a value always needs one, found `;`".into(), ";"));
        assert!(error("fn f() { let x = if a { g(); 1 } else { 2 }; }").0.contains("is a single value"));
    }

    #[test]
    fn extern_and_import() {
        let p = program(
            r#"import "other.apx"; extern "m" { fn sinh(x: f64) -> f64; fn g(); } extern { fn abort(); } fn f() { }"#,
        );
        let functions: Vec<_> = p.functions.iter().map(|f| (f.name.text, f.external)).collect();
        assert_eq!(functions, [("sinh", true), ("g", true), ("abort", true), ("f", false)]);
        assert_eq!(p.libraries.iter().map(|l| &**l).collect::<Vec<_>>(), ["m"]);

        assert!(error("import other;").0.contains("the name of a file"));
        assert_eq!(error("extern { let x; } fn f() { }").0, "expected `fn` or `}`, found `let`");
        // One mistake hides neither the next declaration nor what follows the block.
        let found = all_errors("extern { fn a(x); fn b(); fn c(y); } fn f( { }");
        assert_eq!(found.iter().map(|(_, at)| *at).collect::<Vec<_>>(), [")", ")", "{"]);
    }

    #[test]
    fn types() {
        let p = program(
            "fn f(a: i32, b: i64, c: usize, d: f32, e: f64, g: bool, h: P, i: &soa[P], j: &mut soa[f32; 2 * N], k: str) {}",
        );
        let types: Vec<_> = p.functions[0].params.iter().map(|f| &f.ty.kind).collect();
        use TypeKind::*;
        assert!(matches!(types[..7], [I32, I64, Usize, F32, F64, Bool, Struct("P")]));
        assert!(matches!(types[9], Str));
        let Ref { mutable: false, target } = types[7] else { panic!() };
        assert!(matches!(target.kind, Soa { len: None, .. }));
        let Ref { mutable: true, target } = types[8] else { panic!() };
        let Soa { element, len: Some(len), .. } = &target.kind else { panic!() };
        assert!(matches!(element.kind, F32));
        assert_eq!(show(len), "(2 Mul N)");
        assert_eq!(expr("n as usize + 1"), "((n as Usize) Add 1)");
    }

    #[test]
    fn broken_programs_give_errors_not_panics() {
        let src = include_str!("../examples/particles.apx");
        for t in lex(src).unwrap() {
            let (before, token, after) = (&src[..t.span.start], t.text, &src[t.span.end..]);
            let cut_off = before.to_string();
            let missing = format!("{before}{after}");
            let doubled = format!("{before}{token} {token}{after}");
            let replaced = [";", "}", "(", "soa", "&", "1"].map(|new| format!("{before} {new} {after}"));
            for broken in [cut_off, missing, doubled].iter().chain(&replaced) {
                let parsed = parse(&lex(broken).unwrap());
                if let Err(errors) = parsed.and_then(|program| crate::sema::check(&program).map(|_| ())) {
                    errors.iter().for_each(|e| drop(e.render("test", broken)));
                }
            }
        }
    }

    #[test]
    fn struct_literals_in_headers_need_parentheses() {
        with_stmts("while ready { }", |s| assert!(matches!(s[0].kind, StmtKind::While { .. })));
        with_stmts("if same(P { x: 1 }) { } if (P { x: 1 }).x == 1 { }", |s| assert_eq!(s.len(), 2));
    }

    #[test]
    fn spans_cover_the_whole_expression() {
        let src = "fn f() { return (a + b).c * -d as f32; }";
        let p = program(src);
        let StmtKind::Return(Some(e)) = &p.functions[0].body[0].kind else { panic!() };
        assert_eq!(&src[e.span.start..e.span.end], "(a + b).c * -d as f32");
        let ExprKind::Binary(_, left, _) = &e.kind else { panic!() };
        assert_eq!(&src[left.span.start..left.span.end], "(a + b).c");
    }

    #[test]
    fn errors() {
        assert_eq!(error("fn f( { }"), ("expected a name, found `{`".into(), "{"));
        assert_eq!(error("fn f() { let in = 1; }"), ("expected a name, found `in`".into(), "in"));
        assert_eq!(error("fn f() { x = ; }"), ("expected an expression, found `;`".into(), ";"));
        assert_eq!(error("fn f() { simd while a { } }").0, "expected `for`, found `while`");
        assert_eq!(error("fn f(a: soa[P) { }"), ("expected `;` or `]`, found `)`".into(), ")"));
        assert_eq!(error("fn f(a: soa[P; 4) { }").0, "expected `]`, found `)`");
        assert_eq!(error("fn f() { soa[P]; }").0, "expected `;` and a length, found `]`");
        assert_eq!(error("fn f(a: &mut) { }").0, "expected a type, found `)`");
        assert_eq!(error("struct P { x f32 }").0, "expected `:` and a type, found `f32`");
        assert_eq!(error("fn f() {").0, "expected `}`, found end of file");
        assert_eq!(
            error("let x = 1;").0,
            "expected `fn`, `struct`, `enum`, `extern`, `import`, `comptime fn` or `comptime let`, found `let`"
        );
        assert_eq!(error("fn f() { a < b < c; }"), ("comparisons cannot be chained; join them with `&&`".into(), "<"));
        assert_eq!(error("fn f() { 18446744073709551616; }"), ("number is too large".into(), "18446744073709551616"));
        assert_eq!(error("fn f() { 1e999; }").0, "number is too large");
    }

    #[test]
    fn reports_every_independent_error() {
        let src = "fn f( { } struct P { x f32 }
            fn g() {
                let a = ;
                let b = 1
                let c = 2;
                b + ;
                if a > { b = 1; }
                while a { c = = 1; let d = ); }
                c = 3;
            }
            7 comptime let N = ; fn h() { return }";
        let found: Vec<_> = all_errors(src).into_iter().map(|(message, _)| message).collect();
        assert_eq!(
            found,
            [
                "expected a name, found `{`",
                "expected `:` and a type, found `f32`",
                "expected an expression, found `;`",
                "expected `;`",
                "expected an expression, found `;`",
                "expected an expression, found `{`",
                "expected an expression, found `=`",
                "expected an expression, found `)`",
                "expected `fn`, `struct`, `enum`, `extern`, `import`, `comptime fn` or `comptime let`, found `7`",
                "expected an expression, found `;`",
                "expected an expression, found `}`",
            ]
        );
        // A missing brace does not hide the next function.
        assert_eq!(all_errors("fn f() { if a { } fn g() { x = ; }").len(), 2);
        // Neither does a mistake in the middle of braces that belong to an expression.
        for broken in ["let p = P { x: , y: 1 };", "g(P { x 1 }, 2);", "let = P { x: 1 };", "x = comptime { 1 + };"] {
            assert_eq!(
                all_errors(&format!("fn f() {{ {broken} let a = 1; b = ; }} fn g() {{ }}")).len(),
                2,
                "{broken}"
            );
        }
    }

    #[test]
    fn constants_and_parallel_loops() {
        let p = program("comptime let N = 4; comptime let T: soa[P; N] = f(); comptime fn f() { }");
        assert_eq!((p.constants[0].name.text, show(&p.constants[0].value)), ("N", "4".into()));
        assert!(p.constants[1].ty.is_some() && p.functions[0].comptime);
        with_stmts("parallel for i in 0..n { } parallel simd for p in ps { }", |s| {
            assert!(matches!(s[0].kind, StmtKind::For { parallel: true, simd: false, .. }));
            assert!(matches!(s[1].kind, StmtKind::For { gpu: false, parallel: true, simd: true, .. }));
        });
        with_stmts("gpu for i in 0..n { } gpu simd for p in ps { }", |s| {
            assert!(matches!(s[0].kind, StmtKind::For { gpu: true, parallel: true, simd: false, .. }));
            assert!(matches!(s[1].kind, StmtKind::For { gpu: true, parallel: true, simd: true, .. }));
        });
    }

    #[test]
    fn comptime_blocks() {
        with_stmts("let x = 1 + comptime { let a = 2; if a > 1 { f(); } a * 3 };", |s| {
            let StmtKind::Let { value: Expr { kind: ExprKind::Binary(_, _, block), .. }, .. } = &s[0].kind else {
                panic!()
            };
            let ExprKind::Comptime(stmts) = &block.kind else { panic!() };
            assert!(matches!(&stmts[..], [_, _, Stmt { kind: StmtKind::Value(v), .. }] if show(v) == "(a Mul 3)"));
        });
        // Only the block itself has a value, not the blocks inside it.
        assert_eq!(error("fn f() { let x = comptime { if a { 1 } 2 }; }"), ("expected `;`".into(), ""));
        assert_eq!(all_errors("fn f() { let = comptime { 1 }; let b = ; } fn g() { let = 1; }").len(), 3);
    }

    #[test]
    fn missing_semicolon_points_at_the_line_it_belongs_to() {
        let src = "fn f() {\n    let a = 1\n    let b = 2;\n}";
        let errors = parse(&lex(src).unwrap()).unwrap_err();
        let [e] = &errors[..] else { panic!("{errors:?}") };
        assert_eq!((e.message.as_str(), e.span.start), ("expected `;`", src.find("\n    let b").unwrap()));
    }
}
