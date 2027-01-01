//! Finds the ordinary loops that LLVM can turn into vector code. There, `sin`, `exp` and so on are worth calculating with
//! `runtime/math.ll`, for several passes at once. One at a time, the C library is faster. The same goes for converting
//! floats to integers, where one at a time x86 has its own instructions.
//!
//! This is only a guess, and LLVM makes its own checks. A wrong guess costs speed, but the results are right either way.

use crate::ast::BinaryOp;
use crate::ir::*;

/// What is known about each function.
pub struct Callees {
    /// Safe to call from vector code, once inlined.
    pub vectorizable: Vec<bool>,
    /// Has math or conversions that vector code does in another way, directly or through others.
    pub uses_math: Vec<bool>,
}

impl Callees {
    /// Sets `vector` for the loops in `stmts`, and adds the functions that those loops call to `called`.
    pub fn mark(&self, stmts: &mut [TypedStmt], called: &mut Vec<FunctionId>) {
        for s in stmts {
            match s {
                TypedStmt::If { then, otherwise, .. } => {
                    self.mark(then, called);
                    self.mark(otherwise, called);
                }
                TypedStmt::While { body, .. } => self.mark(body, called),
                TypedStmt::For { index, body, simd: false, vector, .. } => {
                    let mut passes = Passes { index: *index, ..Passes::default() };
                    let calls_fit = |calls: &[FunctionId]| calls.iter().all(|&id| self.vectorizable[id]);
                    *vector = passes.stmts(body)
                        && passes.independent()
                        && calls_fit(&passes.calls)
                        && (passes.math || passes.calls.iter().any(|&id| self.uses_math[id]));
                    if *vector {
                        called.extend(&passes.calls);
                    }
                    self.mark(body, called);
                }
                _ => {}
            }
        }
    }
}

/// What the passes of a loop do. The methods return `false` once something does not fit into vector code.
#[derive(Default)]
struct Passes<'a> {
    index: LocalId,
    /// Declared inside the loop, and those of them that go up in even steps, like the index.
    inner: Vec<LocalId>,
    steady: Vec<LocalId>,
    /// Variables from outside.
    read: Vec<LocalId>,
    added_to: Vec<LocalId>,
    /// Elements that are read, or written if the flag is set.
    elements: Vec<(&'a Place, bool)>,
    calls: Vec<FunctionId>,
    math: bool,
    /// Not every pass gets here.
    skipped: bool,
}

impl<'a> Passes<'a> {
    fn stmts(&mut self, stmts: &'a [TypedStmt]) -> bool {
        stmts.iter().all(|s| self.stmt(s))
    }

    fn stmt(&mut self, s: &'a TypedStmt) -> bool {
        match s {
            TypedStmt::Let { local, value } => {
                self.inner.push(*local);
                if self.is_steady(value) {
                    self.steady.push(*local);
                }
                self.expr(value)
            }
            TypedStmt::Assign { target, op, value, .. } => {
                self.steady.retain(|&local| local != target.root);
                self.expr(value)
                    && match element_index(target) {
                        Some(_) => self.element(target, true),
                        None if self.inner.contains(&target.root) => true,
                        // Added up in order, which LLVM only does for floats if every pass takes part.
                        None => {
                            self.added_to.push(target.root);
                            let in_order = target.ty.is_int() || !self.skipped;
                            target.path.is_empty() && in_order && matches!(op, Some(BinaryOp::Add | BinaryOp::Sub))
                        }
                    }
            }
            TypedStmt::Expr(e) => self.expr(e),
            TypedStmt::If { cond, then, otherwise } => {
                let before = std::mem::replace(&mut self.skipped, true);
                let fits = self.expr(cond) && self.stmts(then) && self.stmts(otherwise);
                let continues = |stmts: &[TypedStmt]| stmts.iter().any(|s| matches!(s, TypedStmt::Continue));
                self.skipped = before || continues(then) || continues(otherwise);
                fits
            }
            TypedStmt::Continue => true,
            TypedStmt::Return(_) | TypedStmt::While { .. } | TypedStmt::For { .. } | TypedStmt::Break => false,
        }
    }

    fn expr(&mut self, e: &'a TypedExpr) -> bool {
        match &e.kind {
            TypedExprKind::Int(_) | TypedExprKind::Float(_) | TypedExprKind::Bool(_) | TypedExprKind::SoaLen(_) => true,
            TypedExprKind::Load(place) if element_index(place).is_some() => self.element(place, false),
            TypedExprKind::Load(place) => {
                if place.root != self.index && !self.inner.contains(&place.root) {
                    self.read.push(place.root);
                }
                true
            }
            TypedExprKind::Cast(x) => {
                // From `usize` gains too little: short loops are faster with the plain instruction.
                self.math |= x.ty.is_float() && is_slow_cast(x.ty, e.ty);
                self.expr(x)
            }
            TypedExprKind::Unary(_, x) | TypedExprKind::FieldOf(x, _) => self.expr(x),
            // Has to stop at a zero.
            TypedExprKind::Binary(BinaryOp::Div | BinaryOp::Rem, l, r) if e.ty.is_int() => {
                matches!(r.kind, TypedExprKind::Int(_)) && self.expr(l)
            }
            TypedExprKind::Binary(op, l, r) => {
                self.math |= *op == BinaryOp::Rem;
                self.expr(l) && self.expr(r)
            }
            TypedExprKind::Math(function, args) => {
                self.math |= function.is_slow(args);
                args.iter().all(|arg| self.expr(arg))
            }
            TypedExprKind::Call(id, args) => {
                self.calls.push(*id);
                args.iter().all(|arg| self.expr(arg))
            }
            TypedExprKind::Struct(fields) => fields.iter().all(|(_, value)| self.expr(value)),
            TypedExprKind::If(parts) => parts.iter().all(|part| self.expr(part)),
            TypedExprKind::With(local, parts) => {
                self.inner.push(*local);
                parts.iter().all(|part| self.expr(part))
            }
            TypedExprKind::Str(_)
            | TypedExprKind::Function(_)
            | TypedExprKind::Borrow(_)
            | TypedExprKind::Soa(_)
            | TypedExprKind::Print(_)
            | TypedExprKind::PrintTo(..)
            | TypedExprKind::Builtin(..) => false,
        }
    }

    /// Other indexes than steady ones need a check in every pass.
    fn element(&mut self, place: &'a Place, written: bool) -> bool {
        self.elements.push((place, written));
        element_index(place).is_some_and(|index| self.is_steady(index))
    }

    fn is_steady(&self, e: &TypedExpr) -> bool {
        match &e.kind {
            TypedExprKind::Int(_) | TypedExprKind::SoaLen(_) => true,
            TypedExprKind::Load(place) if place.path.is_empty() => {
                !self.inner.contains(&place.root) || self.steady.contains(&place.root)
            }
            TypedExprKind::Cast(x) => x.ty.is_int() && self.is_steady(x),
            TypedExprKind::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul, l, r) => {
                self.is_steady(l) && self.is_steady(r)
            }
            _ => false,
        }
    }

    /// Whether no pass needs what another one has written.
    fn independent(&self) -> bool {
        let moves = |place: &Place| element_index(place).is_some_and(|index| self.moves(index));
        self.added_to.iter().all(|local| !self.read.contains(local))
            && self.elements.iter().filter(|(_, written)| *written).all(|(to, _)| {
                let others = self.elements.iter().filter(|(other, _)| share_column(to, other));
                moves(to) && others.into_iter().all(|(other, _)| same_index(to, other))
            })
    }

    /// Whether a steady index is not the same one in every pass.
    fn moves(&self, e: &TypedExpr) -> bool {
        match &e.kind {
            TypedExprKind::Load(place) => place.root == self.index || self.inner.contains(&place.root),
            TypedExprKind::Cast(x) => self.moves(x),
            TypedExprKind::Binary(_, l, r) => self.moves(l) || self.moves(r),
            _ => false,
        }
    }
}

/// The index, if this is an element of a `soa` or a field of one.
pub fn element_index(place: &Place) -> Option<&TypedExpr> {
    match place.path.last() {
        Some(Step::Column { index, .. } | Step::Element(index)) => Some(index),
        _ => None,
    }
}

fn share_column(a: &Place, b: &Place) -> bool {
    a.root == b.root
        && match (a.path.last(), b.path.last()) {
            (Some(Step::Column { field: a, .. }), Some(Step::Column { field: b, .. })) => a == b,
            _ => true,
        }
}

fn same_index(a: &Place, b: &Place) -> bool {
    element_index(a).zip(element_index(b)).is_some_and(|(a, b)| same(a, b))
}

/// Whether two integers are worked out in the same way, from numbers that are stored in the same place.
pub fn same(a: &TypedExpr, b: &TypedExpr) -> bool {
    match (&a.kind, &b.kind) {
        (TypedExprKind::Int(a), TypedExprKind::Int(b)) => a == b,
        (TypedExprKind::Load(a), TypedExprKind::Load(b)) | (TypedExprKind::SoaLen(a), TypedExprKind::SoaLen(b)) => {
            let same_step = |steps: (&Step, &Step)| match steps {
                (Step::Deref, Step::Deref) => true,
                (Step::Field(a), Step::Field(b)) => a == b,
                _ => false,
            };
            a.root == b.root && a.path.len() == b.path.len() && a.path.iter().zip(&b.path).all(same_step)
        }
        (TypedExprKind::Cast(x), TypedExprKind::Cast(y)) => a.ty == b.ty && same(x, y),
        (TypedExprKind::Binary(p, a, b), TypedExprKind::Binary(q, c, d)) => p == q && same(a, c) && same(b, d),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the first loop in a function with these statements gets marked, and whether `wave` counts as called by it.
    fn marked(stmts: &str) -> (bool, bool) {
        let src = format!(
            "struct P {{ x: f32, y: f32, n: i32, d: f64 }} struct V {{ a: f32 }}
             fn wave(x: f32) -> f32 {{ return sin(x); }} fn half(x: f32) -> f32 {{ return x * 0.5; }}
             fn slow(x: f32) -> f32 {{ let mut y = x; while y > 1.0 {{ y -= sin(y); }} return y; }}
             fn f(p: &mut soa[P], q: &soa[P], v: &mut V, n: usize, w: usize) {{
                 let mut s: f32 = 0.0; let mut c = 0; {stmts}
             }}"
        );
        let program = crate::parser::parse(&crate::lexer::lex(&src).unwrap()).unwrap();
        let module = crate::sema::check(&program).unwrap_or_else(|e| panic!("{stmts}: {e:?}"));
        fn first(stmts: &[TypedStmt]) -> Option<bool> {
            stmts.iter().find_map(|s| match s {
                TypedStmt::For { vector, body, .. } => first(body).or(Some(*vector)),
                TypedStmt::If { then, .. } => first(then),
                _ => None,
            })
        }
        (first(&module.functions[3].body).unwrap(), module.functions[0].in_simd)
    }

    #[test]
    fn loops_with_independent_passes() {
        for body in [
            "p[i].y = sin(p[i].x);",
            "p[i].y += pow(p[i].y, 1.5) + q[i + 1].x + q[n - i].y;",
            "p[i].y = exp(p[i - 1].x) + p[i + 1].x;",
            "p[i].d = ln(p[i].d); let k = p[i].n; if k % 3 == 0 { p[i].x = 0.0; }",
            "let j = i * w + 2; let mut t = q[j].x; t = cos(t); p[j].x = p[j].x + t;",
            "let mut e = p[i]; e.x = sin(e.x); p[i] = e;",
            "s += sin(q[i].x); if q[i].x > 1.0 { c += 1; }",
            "if q[i].x > 1.0 { continue; } p[i].y = sin(q[i].x); c -= q[i].n;",
            "p[i].n = q[i].x as i32;",
            "p[i].y = q[i].x % 0.5;",
        ] {
            assert_eq!(marked(&format!("for i in 1..n {{ {body} }}")), (true, false), "{body}");
        }
        assert_eq!(marked("for e in p { e.y = wave(e.x) + half(e.y); }"), (true, true));
        assert_eq!(marked("for y in 0..n { for x in 0..w { p[y * w + x].y = sin(1.0 * x as f32); } }"), (true, false));
        assert_eq!(marked("parallel for i in 0..n { p[i].y = wave(p[i].x); }"), (true, true));
        assert_eq!(marked("if n > 3 { for i in 0..n { p[i].y = wave(p[i].x); } }"), (true, true));
    }

    #[test]
    fn loops_that_the_c_library_is_better_for() {
        for body in [
            // Needs what an earlier pass has written.
            "p[i].x = sin(p[i - 1].x);",
            "s = sin(s) + q[i].x;",
            "s += sin(q[i].x); p[i].x = s;",
            "p[0].x += sin(q[i].x);",
            "p[w].x = sin(q[i].x);",
            "v.a += sin(q[i].x);",
            // Not every pass takes part in the sum, or each needs a check of its own.
            "if q[i].x > 1.0 { s += sin(q[i].x); }",
            "if q[i].x > 1.0 { continue; } s += sin(q[i].x);",
            "p[i].y = sin(q[q[i].n as usize].x);",
            "let mut j = i; j = q[i].n as usize; p[i].y = sin(q[j].x);",
            "p[i].n = p[i].n / q[i].n; p[i].y = sin(q[i].x);",
            // Cannot be vector code at all.
            "p[i].y = sin(q[i].x); print(i);",
            "p[i].y = sin(q[i].x); if i == 7 { break; }",
            "p[i].y = sin(q[i].x); if i == 7 { return; }",
            "p[i].y = sin(q[i].x); while p[i].y > 1.0 { p[i].y -= 1.0; }",
            "p[i].y = slow(q[i].x);",
            // Gains nothing.
            "p[i].y = sqrt(q[i].x) + half(q[i].y) + pow(q[i].x, 2.0) + pow(q[i].y, -1.0);",
            "p[i].x = q[i].n as f32; p[i].d = i as f64 + q[i].x as f64; p[i].n = i as i32;",
            "p[i].y = i as f32;",
            "p[q[i].x as usize].n += 1;",
        ] {
            assert_eq!(marked(&format!("for i in 1..n {{ {body} }}")), (false, false), "{body}");
        }
        assert_eq!(marked("simd for i in 1..n { p[i].y = wave(p[i].x); }"), (false, true));
    }
}
