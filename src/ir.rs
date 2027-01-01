//! Checked, typed program that `sema` hands to code generation. Everything here is already known to be valid.

use std::rc::Rc;

use crate::ast::{BinaryOp, UnaryOp};
use crate::comptime::Value;
use crate::diagnostics::Span;

/// Index into `TypedModule::structs`.
pub type StructId = usize;
/// Index into `TypedModule::enums`.
pub type EnumId = usize;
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
    U8,
    I32,
    I64,
    Usize,
    F32,
    F64,
    Bool,
    /// Text that never changes and lives as long as the program, so copies only copy its address.
    Str,
    Struct(StructId),
    /// Stored as the number of the variant.
    Enum(EnumId),
    Soa {
        /// For a `soa` of plain numbers, `bool`s or enums, a struct made up by the checker with a single field.
        element: StructId,
        /// `None` if it is only known while the program runs.
        len: Option<u64>,
        /// Made with `soa[T; ..]`. A borrow that only reads never has this set.
        grows: bool,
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
    pub const U8: Ty = Ty::value(Base::U8);
    pub const USIZE: Ty = Ty::value(Base::Usize);
    pub const STR: Ty = Ty::value(Base::Str);

    pub const fn value(base: Base) -> Ty {
        Ty { base, by: By::Value }
    }

    pub fn is_int(self) -> bool {
        self.by == By::Value && matches!(self.base, Base::U8 | Base::I32 | Base::I64 | Base::Usize)
    }

    pub fn is_unsigned(self) -> bool {
        self == Ty::U8 || self == Ty::USIZE
    }

    /// How many bits an integer has.
    pub fn bits(self) -> u32 {
        match self.base {
            Base::U8 => 8,
            Base::I32 | Base::Enum(_) => 32,
            _ => 64,
        }
    }

    pub fn is_float(self) -> bool {
        self.by == By::Value && matches!(self.base, Base::F32 | Base::F64)
    }

    pub fn is_numeric(self) -> bool {
        self.is_int() || self.is_float()
    }

    pub fn is_scalar(self) -> bool {
        self.is_numeric() || self == Ty::BOOL || self.is_enum()
    }

    pub fn is_enum(self) -> bool {
        self.by == By::Value && matches!(self.base, Base::Enum(_))
    }

    /// Whether this is a `soa` itself, and not a borrow of one.
    pub fn is_soa(self) -> bool {
        self.by == By::Value && matches!(self.base, Base::Soa { .. })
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
    /// The names of the variants.
    pub enums: Vec<Vec<&'src str>>,
    pub constants: Vec<Rc<Constant<'src>>>,
    pub functions: Vec<TypedFunction<'src>>,
    /// What the `extern` functions need the linker to add.
    pub libraries: Vec<Rc<str>>,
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
    /// Comes from a library and has no body.
    pub external: bool,
    /// Parameter `i` is `locals[i]`.
    pub params: Vec<Param>,
    pub ret: Ty,
    pub locals: Vec<Local<'src>>,
    pub body: Vec<TypedStmt>,
    /// A loop that becomes vector code calls this, directly or through other functions.
    pub in_simd: bool,
    /// Calls itself, or something that does.
    pub recursive: bool,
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
        /// The outer `soa`s in which each pass has a row of its own, and how long a row is. The program checks that every
        /// index is in the row of its pass.
        rows: Vec<(LocalId, TypedExpr)>,
        /// `gpu for`, which is also `parallel` for when there is no GPU.
        gpu: bool,
        /// Not `simd`, but LLVM can probably turn it into vector code, and there is math that gains from it.
        vector: bool,
    },
    Break,
    Continue,
}

impl TypedStmt {
    /// Whether this can start a `gpu for`, by itself or in one of the functions marked in `starters`.
    pub fn starts_gpu(&self, starters: &[bool]) -> bool {
        self.reaches(|s| matches!(s, TypedStmt::For { gpu: true, .. }), starters)
    }

    /// Whether this can run a loop, by itself or in one of the functions marked in `loopers`.
    pub fn has_loop(&self, loopers: &[bool]) -> bool {
        self.reaches(|s| matches!(s, TypedStmt::For { .. } | TypedStmt::While { .. }), loopers)
    }

    /// Whether this or something inside is `wanted`, or calls one of the `marked` functions.
    fn reaches(&self, wanted: fn(&TypedStmt) -> bool, marked: &[bool]) -> bool {
        self.any(&mut |s| wanted(s), &mut |e| matches!(e.kind, TypedExprKind::Call(id, _) if marked[id]))
    }

    /// Whether `stmt` or `expr` holds for something in here. Both stop at the first one that does.
    pub fn any(&self, stmt: &mut dyn FnMut(&TypedStmt) -> bool, expr: &mut dyn FnMut(&TypedExpr) -> bool) -> bool {
        if stmt(self) {
            return true;
        }
        match self {
            TypedStmt::Let { value, .. } | TypedStmt::Expr(value) => value.any(expr),
            TypedStmt::Assign { target, value, .. } => value.any(expr) || target.any(expr),
            TypedStmt::Return(value) => value.as_ref().is_some_and(|value| value.any(expr)),
            TypedStmt::If { cond, then, otherwise } => {
                cond.any(expr) || then.iter().chain(otherwise).any(|s| s.any(stmt, expr))
            }
            TypedStmt::While { cond, body } => cond.any(expr) || body.iter().any(|s| s.any(stmt, expr)),
            TypedStmt::For { start, end, body, .. } => {
                start.any(expr) || end.any(expr) || body.iter().any(|s| s.any(stmt, expr))
            }
            TypedStmt::Break | TypedStmt::Continue => false,
        }
    }
}

/// Whether x86 before AVX-512 can only do this conversion for one number at a time. Vector code needs another way.
pub fn is_slow_cast(from: Ty, to: Ty) -> bool {
    from.is_float() && (to == Ty::USIZE || to.base == Base::I32) || from == Ty::USIZE && to.base == Base::F32
}

impl TypedExpr {
    /// Whether `test` holds for this or for something inside.
    pub fn any(&self, test: &mut dyn FnMut(&TypedExpr) -> bool) -> bool {
        if test(self) {
            return true;
        }
        match &self.kind {
            TypedExprKind::Load(place) | TypedExprKind::Borrow(place) | TypedExprKind::SoaLen(place) => place.any(test),
            TypedExprKind::Unary(_, x) | TypedExprKind::Cast(x) | TypedExprKind::FieldOf(x, _) => x.any(test),
            TypedExprKind::Binary(_, l, r) => l.any(test) || r.any(test),
            TypedExprKind::Call(_, args)
            | TypedExprKind::Math(_, args)
            | TypedExprKind::Print(args)
            | TypedExprKind::Builtin(_, args) => args.iter().any(|arg| arg.any(test)),
            TypedExprKind::PrintTo(to, args) => to.any(test) || args.iter().any(|arg| arg.any(test)),
            TypedExprKind::If(parts) => parts.iter().any(|part| part.any(test)),
            TypedExprKind::With(_, parts) => parts.iter().any(|part| part.any(test)),
            TypedExprKind::Soa(len) => len.as_ref().is_some_and(|len| len.any(test)),
            TypedExprKind::Struct(fields) => fields.iter().any(|(_, value)| value.any(test)),
            TypedExprKind::Int(_)
            | TypedExprKind::Float(_)
            | TypedExprKind::Bool(_)
            | TypedExprKind::Str(_)
            | TypedExprKind::Function(_) => false,
        }
    }
}

impl Place {
    fn any(&self, test: &mut dyn FnMut(&TypedExpr) -> bool) -> bool {
        self.path.iter().any(|step| match step {
            Step::Element(index) | Step::Column { index, .. } => index.any(test),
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
    /// New buffer; the type holds the element and, unless it is only known while the program runs, the length. Only
    /// appears directly in a `Let`.
    Soa(Option<Box<TypedExpr>>),
    /// `Neg` or `Not`
    Unary(UnaryOp, Box<TypedExpr>),
    Binary(BinaryOp, Box<TypedExpr>, Box<TypedExpr>),
    /// Converts to the expression's own type.
    Cast(Box<TypedExpr>),
    Call(FunctionId, Vec<TypedExpr>),
    /// The address of a function, for C to call.
    Function(FunctionId),
    /// Arguments and result all have the same type.
    Math(Math, Vec<TypedExpr>),
    /// Built in: writes numbers, `bool`s and `str`s to stdout, on one line.
    Print(Vec<TypedExpr>),
    /// Built in: writes the same text to a borrowed `soa` of bytes instead. Returns how many bytes that took.
    PrintTo(Box<TypedExpr>, Vec<TypedExpr>),
    Builtin(Builtin, Vec<TypedExpr>),
    /// Condition, and a value for each case. Only one of them is worked out.
    If(Box<[TypedExpr; 3]>),
    /// Stores the first value in the variable, for use in the second one, which is the result.
    With(LocalId, Box<[TypedExpr; 2]>),
    /// Every field once, in the order written.
    Struct(Vec<(usize, TypedExpr)>),
    /// Field of a struct value that is not stored anywhere, such as `f().x`.
    FieldOf(Box<TypedExpr>, usize),
}

/// What works on growing `soa`s, on text and on files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    /// A `&mut soa[T; ..]`, and what the name says.
    Push,
    Pop,
    Resize,
    /// Adds all elements of another `soa`.
    Append,
    /// A borrowed `soa`, the start and maybe the end of the part to borrow.
    Slice,
    /// A `str` as a `&soa[u8]`, its length, and one byte of it.
    Bytes,
    Length,
    Byte,
    /// The name of an enum's variant.
    Name,
    ReadFile,
    WriteFile,
    FileExists,
    ReadLine,
    Argument,
    ArgumentCount,
}

impl Builtin {
    /// Those that are called like a function, and how many arguments they take.
    pub fn from_name(name: &str) -> Option<(Builtin, usize)> {
        Some(match name {
            "push" => (Builtin::Push, 2),
            "pop" => (Builtin::Pop, 1),
            "resize" => (Builtin::Resize, 2),
            "append" => (Builtin::Append, 2),
            "read_file" => (Builtin::ReadFile, 1),
            "write_file" => (Builtin::WriteFile, 2),
            "file_exists" => (Builtin::FileExists, 1),
            "read_line" => (Builtin::ReadLine, 1),
            "arg" => (Builtin::Argument, 1),
            "arg_count" => (Builtin::ArgumentCount, 0),
            _ => return None,
        })
    }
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

    /// Whether this is a call to the C library, or something from `runtime/math.ll`. LLVM has instructions for the others,
    /// also for `pow` with these exponents.
    pub fn is_slow(self, args: &[TypedExpr]) -> bool {
        let number = |e: &TypedExpr| if let TypedExprKind::Float(n) = e.kind { Some(n) } else { None };
        match (self, args) {
            (Math::Sin | Math::Cos | Math::Exp | Math::Ln, _) => true,
            (Math::Pow, [_, TypedExpr { kind: TypedExprKind::Unary(UnaryOp::Neg, x), .. }]) => number(x) != Some(1.0),
            (Math::Pow, args) => !number(&args[1]).is_some_and(|n| [2.0, 1.0, -1.0, 0.5].contains(&n)),
            _ => false,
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
