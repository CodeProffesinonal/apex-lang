use std::rc::Rc;

use crate::diagnostics::Span;

#[derive(Debug, Default)]
pub struct Program<'src> {
    pub structs: Vec<Struct<'src>>,
    pub enums: Vec<Enum<'src>>,
    pub constants: Vec<Constant<'src>>,
    pub functions: Vec<Function<'src>>,
    /// Names from `extern "name" { ... }`, for the linker.
    pub libraries: Vec<Rc<str>>,
}

/// `comptime let NAME: type = value;`
#[derive(Debug)]
pub struct Constant<'src> {
    pub name: Name<'src>,
    pub ty: Option<Type<'src>>,
    pub value: Expr<'src>,
}

#[derive(Debug, Clone, Copy)]
pub struct Name<'src> {
    pub text: &'src str,
    pub span: Span,
}

#[derive(Debug)]
pub struct Struct<'src> {
    pub name: Name<'src>,
    pub fields: Vec<Field<'src>>,
}

/// `enum Name { First, Second }`
#[derive(Debug)]
pub struct Enum<'src> {
    pub name: Name<'src>,
    pub variants: Vec<Name<'src>>,
}

/// `name: type`, for both struct fields and function parameters.
#[derive(Debug)]
pub struct Field<'src> {
    pub name: Name<'src>,
    pub ty: Type<'src>,
}

#[derive(Debug)]
pub struct Function<'src> {
    pub comptime: bool,
    /// Declared in an `extern` block, so there is no `body`.
    pub external: bool,
    pub name: Name<'src>,
    pub params: Vec<Field<'src>>,
    pub ret: Option<Type<'src>>,
    pub body: Block<'src>,
}

#[derive(Debug)]
pub struct Type<'src> {
    pub kind: TypeKind<'src>,
    pub span: Span,
}

#[derive(Debug)]
pub enum TypeKind<'src> {
    U8,
    I32,
    I64,
    Usize,
    F32,
    F64,
    Bool,
    Str,
    Struct(&'src str),
    /// `soa[T]`, or `soa[T; N]` when the length is part of the type, or `soa[T; ..]` if it `grows`
    Soa {
        element: Box<Type<'src>>,
        len: Option<Box<Expr<'src>>>,
        grows: bool,
    },
    /// `&T` or `&mut T`
    Ref {
        mutable: bool,
        target: Box<Type<'src>>,
    },
}

pub type Block<'src> = Vec<Stmt<'src>>;

#[derive(Debug)]
pub struct Stmt<'src> {
    pub kind: StmtKind<'src>,
    pub span: Span,
}

#[derive(Debug)]
pub enum StmtKind<'src> {
    Let {
        mutable: bool,
        name: Name<'src>,
        ty: Option<Type<'src>>,
        value: Expr<'src>,
    },
    /// `op` is `None` for `=`, `Some(Add)` for `+=`, and so on.
    Assign {
        target: Expr<'src>,
        op: Option<BinaryOp>,
        value: Expr<'src>,
    },
    Expr(Expr<'src>),
    /// The value of a `comptime` block. Always the last statement of one.
    Value(Expr<'src>),
    Return(Option<Expr<'src>>),
    /// `otherwise` is empty when there is no `else`; `else if` nests an `If` in it.
    If {
        cond: Expr<'src>,
        then: Block<'src>,
        otherwise: Block<'src>,
    },
    While {
        cond: Expr<'src>,
        body: Block<'src>,
    },
    Match(Expr<'src>, Vec<Arm<'src, Block<'src>>>),
    For {
        /// Then `parallel` is set as well: the same rules apply.
        gpu: bool,
        parallel: bool,
        simd: bool,
        var: Name<'src>,
        iter: Iter<'src>,
        body: Block<'src>,
    },
    Break,
    Continue,
}

/// `1 | 5..=9 => what` in a `match`, where `what` is a block or a value.
#[derive(Debug)]
pub struct Arm<'src, T> {
    pub patterns: Vec<Pattern<'src>>,
    pub then: T,
    pub span: Span,
}

#[derive(Debug)]
pub enum Pattern<'src> {
    /// `_`
    Any,
    Value(Expr<'src>),
    /// `first..=last`
    Range(Expr<'src>, Expr<'src>),
}

#[derive(Debug)]
pub enum Iter<'src> {
    /// `start..end`, end excluded
    Range(Expr<'src>, Expr<'src>),
    /// Each element of a `soa`
    Elements(Expr<'src>),
}

#[derive(Debug)]
pub struct Expr<'src> {
    pub kind: ExprKind<'src>,
    pub span: Span,
}

#[derive(Debug)]
pub enum ExprKind<'src> {
    /// Unsigned: a leading minus is a separate `Neg`.
    Int(u64),
    /// `'a'`, which is a `u8`
    Byte(u8),
    Float(f64),
    Bool(bool),
    /// Without the quotes, and with escape sequences replaced.
    StringLiteral(Rc<str>),
    Var(&'src str),
    Unary(UnaryOp, Box<Expr<'src>>),
    Binary(BinaryOp, Box<Expr<'src>>, Box<Expr<'src>>),
    Cast(Box<Expr<'src>>, Type<'src>),
    Field(Box<Expr<'src>>, Name<'src>),
    Index(Box<Expr<'src>>, Box<Expr<'src>>),
    /// `soa[start..end]`, where both ends can be left out
    Slice(Box<Expr<'src>>, [Option<Box<Expr<'src>>>; 2]),
    Call(Name<'src>, Vec<Expr<'src>>),
    /// `Particle { x: 1.0, y: 2.0 }`
    Struct(Name<'src>, Vec<(Name<'src>, Expr<'src>)>),
    /// `soa[Particle; 1000]`, or `soa[Particle; ..]` without a length
    Soa {
        element: Type<'src>,
        len: Option<Box<Expr<'src>>>,
    },
    /// `[1, 2, 3]`
    List(Vec<Expr<'src>>),
    /// `comptime { statements value }`
    Comptime(Block<'src>),
    /// `if cond { value } else { value }`
    If(Box<[Expr<'src>; 3]>),
    /// `match value { 1 => value, _ => value }`
    Match(Box<Expr<'src>>, Vec<Arm<'src, Expr<'src>>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    Deref,
    Ref,
    RefMut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub enum BinaryOp {
    Add, Sub, Mul, Div, Rem,
    Eq, Ne, Lt, Le, Gt, Ge,
    And, Or,
    BitAnd, BitOr, BitXor, Shl, Shr,
}
