//! Checked, typed program that `sema` hands to code generation. Everything here is already known to be valid.

use std::rc::Rc;

use crate::ast::{BinaryOp, UnaryOp};
use crate::comptime::Value;
use crate::diagnostics::Span;

/// Index into `TypedModule::structs`.
pub type StructId = usize;
/// Index into `TypedModule::functions`.
pub type FunctionId = usize;
/// Index into `TypedFunction::locals`.
pub type LocalId = usize;
/// Index into `TypedModule::constants`.
pub type ConstantId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    /// What a function without `->` returns.
    Nothing,
    I32,
    I64,
    Usize,
    F32,
    F64,
    Bool,
    /// Text that never changes and lives as long as the program, so copies only copy its address.
    Str,
    Struct(StructId),
    /// `len` is `None` only behind a borrow.
    Soa {
        element: StructId,
        len: Option<u64>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    Value,
    Shared,
    Mut,
}

/// A borrow of a borrow does not exist, so one `by` is enough.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ty {
    pub base: Base,
    pub by: By,
}

impl Ty {
    pub const BOOL: Ty = Ty::value(Base::Bool);
    pub const USIZE: Ty = Ty::value(Base::Usize);
    pub const STR: Ty = Ty::value(Base::Str);

    pub const fn value(base: Base) -> Ty {
        Ty { base, by: By::Value }
    }

    pub fn is_int(self) -> bool {
        self.by == By::Value && matches!(self.base, Base::I32 | Base::I64 | Base::Usize)
    }

    pub fn is_float(self) -> bool {
        self.by == By::Value && matches!(self.base, Base::F32 | Base::F64)
    }

    pub fn is_numeric(self) -> bool {
        self.is_int() || self.is_float()
    }

    pub fn is_scalar(self) -> bool {
        self.is_numeric() || self == Ty::BOOL
    }

    /// Whether this is a `str`, a struct with one somewhere inside, or a borrow of either.
    pub fn holds_str(self, structs: &[StructDef]) -> bool {
        match self.base {
            Base::Str => true,
            Base::Struct(id) => structs[id].fields.iter().any(|f| f.ty.holds_str(structs)),
            _ => false,
        }
    }
}

#[derive(Debug)]
pub struct TypedModule<'src> {
    pub structs: Vec<StructDef<'src>>,
    pub constants: Vec<Rc<Constant<'src>>>,
    pub functions: Vec<TypedFunction<'src>>,
}

/// A `comptime let`, already computed.
#[derive(Debug)]
pub struct Constant<'src> {
    pub name: &'src str,
    pub ty: Ty,
    pub value: Value,
}

#[derive(Debug)]
pub struct StructDef<'src> {
    pub name: &'src str,
    pub fields: Vec<FieldDef<'src>>,
}

#[derive(Debug)]
pub struct FieldDef<'src> {
    pub name: &'src str,
    pub ty: Ty,
}

#[derive(Debug)]
pub struct TypedFunction<'src> {
    pub name: &'src str,
    pub comptime: bool,
    /// Parameter `i` is `locals[i]`.
    pub params: Vec<Param>,
    pub ret: Ty,
    pub locals: Vec<Local<'src>>,
    pub body: Vec<TypedStmt>,
    /// A `simd for` calls this, directly or through other functions.
    pub in_simd: bool,
}

/// Pointer attributes the borrow checker has proven for every caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Param {
    /// Set for `&` as well as `&mut`: nothing can write to a value while it is borrowed with `&`.
    pub noalias: bool,
    pub readonly: bool,
}

#[derive(Debug, Clone)]
pub struct Local<'src> {
    pub name: &'src str,
    pub ty: Ty,
    pub mutable: bool,
    /// Set when this stands for a `comptime let` that the function uses.
    pub constant: Option<ConstantId>,
}

#[derive(Debug)]
pub enum TypedStmt {
    Let {
        local: LocalId,
        value: TypedExpr,
    },
    /// `value` is evaluated before `target`, including the read that `op` needs.
    Assign {
        target: Place,
        op: Option<BinaryOp>,
        value: TypedExpr,
        /// Float math may be reordered for this one operation (LLVM `reassoc`).
        reduction: bool,
    },
    Expr(TypedExpr),
    Return(Option<TypedExpr>),
    If {
        cond: TypedExpr,
        then: Vec<TypedStmt>,
        otherwise: Vec<TypedStmt>,
    },
    While {
        cond: TypedExpr,
        body: Vec<TypedStmt>,
    },
    /// `start` and `end` are evaluated once. `for p in particles` is lowered to `0..particles.len`.
    For {
        index: LocalId,
        start: TypedExpr,
        end: TypedExpr,
        body: Vec<TypedStmt>,
        simd: bool,
        /// Only for `simd` and `parallel` loops.
        reductions: Vec<Reduction>,
        /// `Some` for `parallel for`: the variables from outside that the body uses, without constants.
        parallel: Option<Vec<LocalId>>,
        /// `gpu for`, which is also `parallel` for when there is no GPU.
        gpu: bool,
    },
    Break,
    Continue,
}

impl TypedStmt {
    /// Whether this can start a `gpu for`, by itself or in one of the functions marked in `starters`.
    pub fn starts_gpu(&self, starters: &[bool]) -> bool {
        let expr = |e: &TypedExpr| e.starts_gpu(starters);
        let any = |stmts: &[TypedStmt]| stmts.iter().any(|s| s.starts_gpu(starters));
        match self {
            TypedStmt::Let { value, .. } | TypedStmt::Expr(value) => expr(value),
            TypedStmt::Assign { target, value, .. } => expr(value) || target.starts_gpu(starters),
            TypedStmt::Return(value) => value.as_ref().is_some_and(expr),
            TypedStmt::If { cond, then, otherwise } => expr(cond) || any(then) || any(otherwise),
            TypedStmt::While { cond, body } => expr(cond) || any(body),
            TypedStmt::For { start, end, body, gpu, .. } => *gpu || expr(start) || expr(end) || any(body),
            TypedStmt::Break | TypedStmt::Continue => false,
        }
    }
}

impl TypedExpr {
    fn starts_gpu(&self, starters: &[bool]) -> bool {
        let expr = |e: &TypedExpr| e.starts_gpu(starters);
        match &self.kind {
            TypedExprKind::Call(id, args) => starters[*id] || args.iter().any(expr),
            TypedExprKind::Load(place) | TypedExprKind::Borrow(place) | TypedExprKind::SoaLen(place) => {
                place.starts_gpu(starters)
            }
            TypedExprKind::Unary(_, x) | TypedExprKind::Cast(x) | TypedExprKind::FieldOf(x, _) => expr(x),
            TypedExprKind::Binary(_, l, r) => expr(l) || expr(r),
            TypedExprKind::Math(_, args) | TypedExprKind::Print(args) => args.iter().any(expr),
            TypedExprKind::Struct(fields) => fields.iter().any(|(_, value)| expr(value)),
            TypedExprKind::Int(_)
            | TypedExprKind::Float(_)
            | TypedExprKind::Bool(_)
            | TypedExprKind::Str(_)
            | TypedExprKind::Soa => false,
        }
    }
}

impl Place {
    fn starts_gpu(&self, starters: &[bool]) -> bool {
        self.path.iter().any(|step| match step {
            Step::Element(index) | Step::Column { index, .. } => index.starts_gpu(starters),
            Step::Deref | Step::Field(_) => false,
        })
    }
}

/// A scalar combined across vector lanes or threads. `op` is `Add` (also for `-=`) or `Mul`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reduction {
    pub local: LocalId,
    pub op: BinaryOp,
}

#[derive(Debug, Clone)]
pub struct TypedExpr {
    pub kind: TypedExprKind,
    pub ty: Ty,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum TypedExprKind {
    /// Already checked to fit the type.
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(Rc<str>),
    Load(Place),
    /// Address of a place. The place's own type still has the `soa` length when `ty` has dropped it.
    Borrow(Place),
    SoaLen(Place),
    /// New buffer; the type holds the element and length. Only appears directly in a `Let`.
    Soa,
    /// `Neg` or `Not`
    Unary(UnaryOp, Box<TypedExpr>),
    Binary(BinaryOp, Box<TypedExpr>, Box<TypedExpr>),
    /// Converts to the expression's own type.
    Cast(Box<TypedExpr>),
    Call(FunctionId, Vec<TypedExpr>),
    /// Arguments and result all have the same type.
    Math(Math, Vec<TypedExpr>),
    /// Built in: writes numbers, `bool`s and `str`s to stdout, on one line.
    Print(Vec<TypedExpr>),
    /// Every field once, in the order written.
    Struct(Vec<(usize, TypedExpr)>),
    /// Field of a struct value that is not stored anywhere, such as `f().x`.
    FieldOf(Box<TypedExpr>, usize),
}

/// Built-in functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Math {
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Sin,
    Cos,
    Exp,
    Ln,
    Pow,
    Min,
    Max,
    Fma,
}

impl Math {
    pub fn from_name(name: &str) -> Option<Math> {
        Some(match name {
            "sqrt" => Math::Sqrt,
            "abs" => Math::Abs,
            "floor" => Math::Floor,
            "ceil" => Math::Ceil,
            "sin" => Math::Sin,
            "cos" => Math::Cos,
            "exp" => Math::Exp,
            "ln" => Math::Ln,
            "pow" => Math::Pow,
            "min" => Math::Min,
            "max" => Math::Max,
            "fma" => Math::Fma,
            _ => return None,
        })
    }

    pub fn arguments(self) -> usize {
        match self {
            Math::Pow | Math::Min | Math::Max => 2,
            Math::Fma => 3,
            _ => 1,
        }
    }

    pub fn takes_integers(self) -> bool {
        matches!(self, Math::Abs | Math::Min | Math::Max)
    }
}

/// A location in memory: a local variable, then the steps from it.
#[derive(Debug, Clone)]
pub struct Place {
    pub root: LocalId,
    pub path: Vec<Step>,
    pub ty: Ty,
}

#[derive(Debug, Clone)]
pub enum Step {
    Deref,
    Field(usize),
    /// One value in the contiguous buffer that holds `field` of every element. Always the last step.
    Column {
        field: usize,
        index: Box<TypedExpr>,
    },
    /// A whole element, gathered from or scattered to all columns. Always the last step.
    Element(Box<TypedExpr>),
}
