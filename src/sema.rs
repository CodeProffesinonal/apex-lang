//! Type checker and borrow checker. Lowers the AST to the typed IR.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use crate::ast::{self, *};
use crate::comptime::{self, Value};
use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{Constant, *};
use crate::vector::{Callees, element_index, same};

/// `Err(None)` means that the cause has been reported already.
pub type Result<T> = std::result::Result<T, Option<Diagnostic>>;

pub fn err<T>(span: Span, message: impl Into<String>) -> Result<T> {
    Err(Some(Diagnostic { message: message.into(), span }))
}

/// Finds every independent error: a statement with one is skipped, and names it would have declared are not reported
/// again.
pub fn check<'src>(program: &Program<'src>) -> std::result::Result<TypedModule<'src>, Vec<Diagnostic>> {
    let mut globals = Globals {
        program,
        struct_ids: HashMap::new(),
        structs: Vec::new(),
        enum_ids: HashMap::new(),
        function_ids: HashMap::new(),
        constant_ids: HashMap::new(),
        signatures: program.functions.iter().map(|_| RefCell::default()).collect(),
        bodies: program.functions.iter().map(|_| RefCell::default()).collect(),
        constants: program.constants.iter().map(|_| RefCell::default()).collect(),
        errors: RefCell::default(),
    };

    // Names first, so declaration order does not matter.
    globals.struct_ids = globals.ids("struct", program.structs.iter().map(|s| s.name));
    globals.enum_ids = globals.ids("enum", program.enums.iter().map(|e| e.name));
    globals.function_ids = globals.ids("function", program.functions.iter().map(|f| f.name));
    globals.constant_ids = globals.ids("constant", program.constants.iter().map(|c| c.name));
    for f in &program.functions {
        if f.name.text == PRINT_TO || printer(f.name.text).is_some() || Math::from_name(f.name.text).is_some() {
            let message = format!("`{}` is built in and cannot be redefined", f.name.text);
            globals.report(err::<()>(f.name.span, message));
        }
    }
    for e in &program.enums {
        globals.report(no_duplicates(e.variants.iter().copied(), "variant"));
        if globals.struct_ids.contains_key(e.name.text) {
            globals.report(err::<()>(e.name.span, format!("`{}` is already the name of a struct", e.name.text)));
        }
        if e.variants.is_empty() {
            globals.report(err::<()>(e.name.span, format!("enum `{}` needs at least one variant", e.name.text)));
        }
    }
    for s in &program.structs {
        if let Some(fields) = globals.report(globals.struct_fields(s)) {
            globals.structs.push(StructDef { name: s.name.text, fields });
        }
    }
    globals.stop_on_errors()?;
    let finite = settle(globals.structs.len(), |id, finite| {
        globals.structs[id].fields.iter().all(|f| !matches!(f.ty.base, Base::Struct(inner) if !finite[inner]))
    });
    for (s, finite) in program.structs.iter().zip(finite) {
        if !finite {
            globals.report(err::<()>(s.name.span, format!("struct `{}` contains itself", s.name.text)));
        }
    }
    globals.stop_on_errors()?;
    // In the order that `Globals::element` expects.
    let plain = PLAIN.iter().map(|&(name, base)| (name, Ty::value(base)));
    let enums = program.enums.iter().enumerate().map(|(id, e)| (e.name.text, Ty::value(Base::Enum(id))));
    for (name, ty) in plain.chain(enums) {
        globals.structs.push(StructDef { name, fields: vec![FieldDef { name: "value", ty }] });
    }

    let constants: Vec<_> = (0..program.constants.len()).filter_map(|id| globals.constant(id).ok()).collect();
    let bodies: Vec<_> = (0..program.functions.len()).filter_map(|id| globals.body(id).ok()).collect();
    globals.stop_on_errors()?;

    let vectorizable = settle(bodies.len(), |id, ok| {
        let Body { function, facts } = &*bodies[id];
        let borrows = function.params.iter().any(|p| p.noalias);
        !borrows && !facts.not_vectorizable && facts.calls.iter().all(|&callee| ok[callee])
    });
    for &(callee, span) in bodies.iter().flat_map(|body| &body.facts.simd_calls) {
        if !vectorizable[callee] {
            let name = bodies[callee].function.name;
            let why = "only functions without borrows, loops, `print`, `extern` calls or recursion can";
            globals.report(err::<()>(span, format!("`{name}` cannot run inside a `simd for`: {why}")));
        }
    }
    let starts_gpu = settle(bodies.len(), |id, starts| {
        let facts = &bodies[id].facts;
        facts.starts_gpu || facts.calls.iter().any(|&callee| starts[callee])
    });
    for &(callee, span) in bodies.iter().flat_map(|body| &body.facts.part_calls) {
        if starts_gpu[callee] {
            let name = bodies[callee].function.name;
            globals.report(err::<()>(span, format!("`{name}` can start a `gpu for`, {NO_PARTS_ON_GPU}")));
        }
    }
    let uses_str = settle(bodies.len(), |id, uses| {
        let facts = &bodies[id].facts;
        facts.uses_str || facts.calls.iter().any(|&callee| uses[callee])
    });
    for &(callee, span) in bodies.iter().flat_map(|body| &body.facts.gpu_calls) {
        if uses_str[callee] {
            let name = bodies[callee].function.name;
            globals.report(err::<()>(span, format!("`{name}` uses `str`, {NO_STR_ON_GPU}")));
        }
    }
    let needs_cpu = settle(bodies.len(), |id, needs| {
        let facts = &bodies[id].facts;
        facts.needs_cpu || facts.calls.iter().any(|&callee| needs[callee])
    });
    for &(callee, span) in bodies.iter().flat_map(|body| &body.facts.gpu_calls) {
        if needs_cpu[callee] && !uses_str[callee] {
            let name = bodies[callee].function.name;
            let why = "it needs files, an `extern` function, `print_to`, or a `soa` whose length is not a constant";
            globals.report(err::<()>(span, format!("`{name}` cannot run inside a `gpu for`: {why}")));
        }
    }
    globals.stop_on_errors()?;

    let structs = globals.structs;
    drop((globals.bodies, globals.constants));
    let uses_math = settle(bodies.len(), |id, uses| {
        let facts = &bodies[id].facts;
        facts.uses_math || facts.calls.iter().any(|&callee| uses[callee])
    });
    let finite = settle(bodies.len(), |id, finite| bodies[id].facts.calls.iter().all(|&callee| finite[callee]));
    let unique = |body| Rc::into_inner(body).expect("nothing else keeps it once checking is done");
    let (functions, facts): (Vec<_>, Vec<_>) =
        bodies.into_iter().map(unique).map(|body| (body.function, body.facts)).unzip();
    let mut functions: Vec<_> = functions.into_iter().map(|f| Rc::into_inner(f).expect("only in its `Body`")).collect();

    functions.iter_mut().zip(finite).for_each(|(f, finite)| f.recursive = !finite);

    let mut called: Vec<_> = facts.iter().flat_map(|facts| &facts.simd_calls).map(|&(callee, _)| callee).collect();
    let callees = Callees { vectorizable, uses_math };
    functions.iter_mut().for_each(|f| callees.mark(&mut f.body, &mut called));
    while let Some(id) = called.pop() {
        if !std::mem::replace(&mut functions[id].in_simd, true) {
            called.extend(&facts[id].calls);
        }
    }
    let enums = program.enums.iter().map(|e| e.variants.iter().map(|variant| variant.text).collect()).collect();
    Ok(TypedModule { structs, enums, constants, functions, libraries: program.libraries.clone() })
}

const NO_STR_ON_GPU: &str = "which cannot be used inside a `gpu for`; move it out of the loop, or use a `parallel for`";

/// `runtime/gpu.ll` keeps track of whole columns.
const NO_PARTS_ON_GPU: &str =
    "which cannot use a part of a `soa`; borrow all of it, and choose the indexes in the loop";

/// The types that a `soa` can hold without a struct, apart from enums.
const PLAIN: [(&str, Base); 7] = [
    ("u8", Base::U8),
    ("i32", Base::I32),
    ("i64", Base::I64),
    ("usize", Base::Usize),
    ("f32", Base::F32),
    ("f64", Base::F64),
    ("bool", Base::Bool),
];

/// Marks every item that is `ok` given the items marked so far, until there are no more. Items that are only `ok` because
/// of each other never get marked.
fn settle(count: usize, ok: impl Fn(usize, &[bool]) -> bool) -> Vec<bool> {
    let mut done = vec![false; count];
    loop {
        let next: Vec<bool> = (0..count).map(|i| ok(i, &done)).collect();
        if next == done {
            return done;
        }
        done = next;
    }
}

struct Signature {
    params: Vec<Ty>,
    ret: Ty,
}

struct Body<'src> {
    function: Rc<TypedFunction<'src>>,
    facts: Facts,
}

/// Something that is checked when first needed. Constants can need functions, and functions need constants.
#[derive(Default)]
enum Progress<T> {
    #[default]
    Waiting,
    Working,
    Done(Rc<T>),
    Failed,
}

struct Globals<'p, 'src> {
    program: &'p Program<'src>,
    struct_ids: HashMap<&'src str, StructId>,
    /// Those of the program, then one for each type in `PLAIN` and for each enum.
    structs: Vec<StructDef<'src>>,
    enum_ids: HashMap<&'src str, EnumId>,
    function_ids: HashMap<&'src str, FunctionId>,
    constant_ids: HashMap<&'src str, ConstantId>,
    signatures: Vec<RefCell<Progress<Signature>>>,
    bodies: Vec<RefCell<Progress<Body<'src>>>>,
    constants: Vec<RefCell<Progress<Constant<'src>>>>,
    errors: RefCell<Vec<Diagnostic>>,
}

impl<'src> comptime::Source<'src> for Globals<'_, 'src> {
    fn function(&self, id: FunctionId) -> Result<Rc<TypedFunction<'src>>> {
        Ok(self.body(id)?.function.clone())
    }

    fn constant(&self, id: ConstantId) -> Result<Rc<Constant<'src>>> {
        self.constant(id)
    }

    fn fields(&self, id: StructId) -> &[FieldDef<'src>] {
        &self.structs[id].fields
    }
}

impl<'src> Globals<'_, 'src> {
    fn report<T>(&self, result: Result<T>) -> Option<T> {
        match result {
            Ok(value) => return Some(value),
            Err(Some(e)) => self.errors.borrow_mut().push(e),
            Err(None) => {}
        }
        None
    }

    fn stop_on_errors(&self) -> std::result::Result<(), Vec<Diagnostic>> {
        let mut errors = self.errors.take();
        errors.sort_by_key(|e| e.span.start);
        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }

    fn ids(&self, what: &str, names: impl Iterator<Item = Name<'src>>) -> HashMap<&'src str, usize> {
        let mut ids = HashMap::new();
        for (id, name) in names.enumerate() {
            if ids.insert(name.text, id).is_some() {
                self.report(err::<()>(name.span, format!("{what} `{}` is defined twice", name.text)));
            }
        }
        ids
    }

    fn once<T>(
        &self,
        cell: &RefCell<Progress<T>>,
        name: Name<'src>,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<Rc<T>> {
        match &*cell.borrow() {
            Progress::Done(value) => return Ok(value.clone()),
            Progress::Failed => return Err(None),
            Progress::Working => return err(name.span, format!("computing `{}` needs `{0}` itself", name.text)),
            Progress::Waiting => {}
        }
        cell.replace(Progress::Working);
        let value = self.report(work()).map(Rc::new);
        cell.replace(value.clone().map_or(Progress::Failed, Progress::Done));
        value.ok_or(None)
    }

    fn body(&self, id: FunctionId) -> Result<Rc<Body<'src>>> {
        let f = &self.program.functions[id];
        self.once(&self.bodies[id], f.name, || {
            let signature = self.signature(id)?;
            let (function, facts) = Checker::new(self, f.comptime, Some(signature.ret)).function(f, &signature)?;
            Ok(Body { function: Rc::new(function), facts })
        })
    }

    fn constant(&self, id: ConstantId) -> Result<Rc<Constant<'src>>> {
        let ast::Constant { name, ty, value } = &self.program.constants[id];
        self.once(&self.constants[id], *name, || {
            let declared = ty.as_ref().map(|ty| self.resolve(ty)).transpose()?;
            let (ty, value) = self.compute(value, declared, &format!("`{}`", name.text))?;
            Ok(Constant { name: name.text, ty, value })
        })
    }

    /// Checks an expression that stands outside any function, and runs it.
    fn compute(&self, e: &Expr<'src>, want: Option<Ty>, what: &str) -> Result<(Ty, Value)> {
        let mut checker = Checker::new(self, true, None);
        let mut typed = match &e.kind {
            ExprKind::Comptime(block) => {
                let (ty, value) = self.compute_block(block, want, Vec::new(), e.span)?;
                if let Some(want) = want {
                    self.convert(TypedExpr { kind: TypedExprKind::Bool(true), ty, span: e.span }, want)?;
                }
                return Ok((ty, value));
            }
            ExprKind::Call(name, args) if self.function_ids.contains_key(name.text) => {
                checker.call(*name, args, e.span, Stored::Constant)?
            }
            ExprKind::List(items) => {
                let (mut body, local, ty) = checker.list(false, "list", want, items, e.span)?;
                let load = TypedExprKind::Load(Place { root: local, path: Vec::new(), ty });
                body.push(TypedStmt::Return(Some(TypedExpr { kind: load, ty, span: e.span })));
                let value = self.run(checker.locals, body, ty, what)?;
                return Ok((known_length(ty, &value), value));
            }
            _ => checker.expr(e, want)?,
        };
        if let Some(want) = want {
            typed = self.convert(typed, want)?;
        }
        let ty = typed.ty;
        if ty.by != By::Value || ty.base == Base::Nothing {
            return err(e.span, format!("a constant needs a value, not {}", self.show(ty)));
        }
        let value = self.run(checker.locals, vec![TypedStmt::Return(Some(typed))], ty, what)?;
        Ok((known_length(ty, &value), value))
    }

    /// `outside` has the names around the block, which it cannot use.
    fn compute_block(
        &self,
        block: &Block<'src>,
        hint: Option<Ty>,
        outside: Vec<(&'src str, Binding)>,
        span: Span,
    ) -> Result<(Ty, Value)> {
        let Some((Stmt { kind: StmtKind::Value(last), .. }, stmts)) = block.split_last() else {
            return err(span, "a `comptime` block must end with a value, without a `;` after it");
        };
        let mut checker = Checker::new(self, true, None);
        checker.scope = outside;
        let mut body = checker.stmts(stmts);
        if checker.failed {
            return Err(None);
        }
        let typed = match checker.whole_soa(last)? {
            Some(soa) => soa,
            None => checker.expr(last, hint)?,
        };
        let ty = typed.ty;
        if ty.by != By::Value || ty.base == Base::Nothing {
            return err(last.span, format!("a `comptime` block needs a value, not {}", self.show(ty)));
        }
        body.push(TypedStmt::Return(Some(typed)));
        let value = self.run(checker.locals, body, ty, "this block")?;
        Ok((known_length(ty, &value), value))
    }

    fn run(&self, locals: Vec<Local<'src>>, body: Vec<TypedStmt>, ret: Ty, what: &str) -> Result<Value> {
        let params = Vec::new();
        let function = TypedFunction {
            name: "",
            comptime: true,
            external: false,
            params,
            ret,
            locals,
            body,
            in_simd: false,
            recursive: false,
        };
        comptime::run(self, function).map_err(|e| {
            e.map(|e| Diagnostic { message: format!("cannot compute {what} at compile time: {}", e.message), ..e })
        })
    }

    /// Writes a computed value, but not a `soa`, back into the program.
    fn literal(&self, value: Value, ty: Ty, span: Span) -> TypedExpr {
        let kind = match (value, ty.base) {
            (Value::Int(n), _) => TypedExprKind::Int(n),
            (Value::Float(n), _) => TypedExprKind::Float(n),
            (Value::Bool(b), _) => TypedExprKind::Bool(b),
            (Value::Str(text), _) => TypedExprKind::Str(text),
            (Value::Struct(values), Base::Struct(id)) => {
                let fields = values.into_iter().zip(&self.structs[id].fields).enumerate();
                TypedExprKind::Struct(fields.map(|(i, (value, f))| (i, self.literal(value, f.ty, span))).collect())
            }
            _ => unreachable!("callers only pass scalars, `str`s and structs"),
        };
        TypedExpr { kind, ty, span }
    }

    fn struct_fields(&self, s: &Struct<'src>) -> Result<Vec<FieldDef<'src>>> {
        no_duplicates(s.fields.iter().map(|f| f.name), "field")?;
        s.fields
            .iter()
            .map(|f| Ok(FieldDef { name: f.name.text, ty: self.plain_type(&f.ty, "a struct field")? }))
            .collect()
    }

    fn signature(&self, id: FunctionId) -> Result<Rc<Signature>> {
        let f = &self.program.functions[id];
        self.once(&self.signatures[id], f.name, || {
            no_duplicates(f.params.iter().map(|p| p.name), "parameter")?;
            let mut params = Vec::new();
            for p in &f.params {
                let ty = self.resolve(&p.ty)?;
                if ty.is_soa() {
                    return err(p.ty.span, "a `soa` parameter must be borrowed; use `&soa[...]` or `&mut soa[...]`");
                }
                if f.external {
                    self.c_type(ty, p.ty.span)?;
                }
                params.push(ty);
            }
            let ret = match &f.ret {
                Some(ty @ Type { kind: TypeKind::Soa { grows: true, .. }, .. }) if !f.external => self.resolve(ty)?,
                // How a lookup table gets from its `comptime fn` into a `comptime let`.
                Some(ty @ Type { kind: TypeKind::Soa { len, .. }, .. }) if f.comptime => match len {
                    Some(_) => self.resolve(ty)?,
                    None => return err(ty.span, "a `soa` return value needs a length, as in `soa[T; 100]`"),
                },
                Some(ty @ Type { kind: TypeKind::Soa { .. }, .. }) if !f.external => {
                    return err(ty.span, "a function can only return a `soa` that grows, as in `soa[T; ..]`");
                }
                Some(ty) => self.plain_type(ty, "a return value")?,
                None => Ty::value(Base::Nothing),
            };
            if let Some(ty) = f.ret.as_ref().filter(|_| f.external && !ret.is_numeric()) {
                return err(ty.span, "an `extern` function can only return a number; use `usize` for an address");
            }
            if f.external && f.name.text == "main" {
                return err(f.name.span, "`main` is where the program starts, so it cannot be an `extern` function");
            }
            if f.name.text == "main" && !(params.is_empty() && matches!(ret.base, Base::I32 | Base::Nothing)) {
                return err(f.name.span, "`main` must take no parameters and return `i32` or nothing");
            }
            Ok(Signature { params, ret })
        })
    }

    /// Whether C has something like this for a parameter: a number, a text or the address of something.
    fn c_type(&self, ty: Ty, span: Span) -> Result<()> {
        match ty.base {
            Base::Soa { grows: true, .. } => {
                err(span, "C cannot make a `soa` longer; use `&mut soa[...]` without `; ..`")
            }
            Base::Soa { element, .. } if self.structs[element].fields.len() != 1 => {
                let name = self.structs[element].name;
                let why = "each field has a column of its own, and C expects a single one";
                err(span, format!("an `extern` function can only take a `soa` with one field, unlike `{name}`: {why}"))
            }
            Base::Struct(_) if ty.by == By::Value => {
                err(span, "an `extern` function can only borrow a struct; use `&`")
            }
            Base::Bool if ty.by == By::Value => err(span, "an `extern` function cannot take a `bool`; use `i32`"),
            _ => Ok(()),
        }
    }

    /// Borrows stay out of fields and return values, so they can never outlive what they point to.
    fn plain_type(&self, ty: &Type<'src>, what: &str) -> Result<Ty> {
        if matches!(ty.kind, TypeKind::Ref { .. } | TypeKind::Soa { .. }) {
            return err(ty.span, format!("{what} cannot be a borrow or a `soa`"));
        }
        self.resolve(ty)
    }

    fn resolve(&self, ty: &Type<'src>) -> Result<Ty> {
        Ok(Ty::value(match &ty.kind {
            TypeKind::U8 => Base::U8,
            TypeKind::I32 => Base::I32,
            TypeKind::I64 => Base::I64,
            TypeKind::Usize => Base::Usize,
            TypeKind::F32 => Base::F32,
            TypeKind::F64 => Base::F64,
            TypeKind::Bool => Base::Bool,
            TypeKind::Str => Base::Str,
            TypeKind::Struct(name) => match self.struct_ids.get(name) {
                Some(&id) => Base::Struct(id),
                None => match self.enum_ids.get(name) {
                    Some(&id) => Base::Enum(id),
                    None => return err(ty.span, format!("unknown type `{name}`")),
                },
            },
            TypeKind::Soa { element, len, grows } => return self.soa(element, len.as_deref(), *grows),
            TypeKind::Ref { mutable, target } => {
                let target_ty = self.resolve(target)?;
                if target_ty.by != By::Value {
                    return err(ty.span, "a borrow of a borrow is not supported");
                }
                if target_ty == Ty::STR && !mutable {
                    return err(ty.span, "write `str` without the `&`: it only points to its text already");
                }
                return Ok(borrowed(target_ty.base, *mutable));
            }
        }))
    }

    /// What a `soa` of this type has as its element.
    fn element(&self, ty: Ty, span: Span) -> Result<StructId> {
        let first = self.program.structs.len();
        let id = match ty {
            Ty { base: Base::Struct(id), by: By::Value } => id,
            Ty { base: Base::Enum(id), by: By::Value } => return Ok(first + PLAIN.len() + id),
            _ => match PLAIN.iter().position(|(_, base)| Ty::value(*base) == ty) {
                Some(i) => return Ok(first + i),
                None => {
                    let ty = self.show(ty);
                    return err(span, format!("a `soa` holds numbers, `bool`s, enums or structs of those, not {ty}"));
                }
            },
        };
        if let Some(f) = self.structs[id].fields.iter().find(|f| !f.ty.is_scalar()) {
            let (name, field, ty) = (self.structs[id].name, f.name, self.show(f.ty));
            return err(span, format!("a `soa` struct needs scalar fields, but `{name}.{field}` is {ty}"));
        }
        Ok(id)
    }

    /// The type of an element, given what `element` returned for it.
    fn element_type(&self, id: StructId) -> Ty {
        if id < self.program.structs.len() { Ty::value(Base::Struct(id)) } else { self.structs[id].fields[0].ty }
    }

    /// A `soa` of bytes, which is what text is.
    fn bytes(&self, grows: bool) -> Base {
        Base::Soa { element: self.program.structs.len(), len: None, grows }
    }

    /// Whether this is a borrowed `soa` of `u8`s, or of structs with nothing else.
    fn is_bytes(&self, ty: Ty) -> bool {
        let Ty { base: Base::Soa { element, .. }, by: By::Shared | By::Mut } = ty else { return false };
        matches!(self.structs[element].fields[..], [FieldDef { ty: Ty::U8, .. }])
    }

    fn soa(&self, element: &Type<'src>, len: Option<&Expr<'src>>, grows: bool) -> Result<Ty> {
        let id = self.element(self.resolve(element)?, element.span)?;
        let len = match len {
            None => None,
            Some(e) => match self.length(e)? {
                // Far beyond any real memory, and small enough that sizes in bytes cannot overflow.
                n if (1..=1 << 48).contains(&n) => Some(n as u64),
                n => return err(e.span, format!("the length of a `soa` must be from 1 to 2^48, not {n}")),
            },
        };
        Ok(Ty::value(Base::Soa { element: id, len, grows }))
    }

    /// Arithmetic here is exact, not limited to the size of an integer type.
    fn length(&self, e: &Expr<'src>) -> Result<i128> {
        let value = match &e.kind {
            ExprKind::Int(n) => Some(*n as i128),
            ExprKind::Unary(UnaryOp::Neg, x) => self.length(x)?.checked_neg(),
            ExprKind::Binary(op, l, r) => {
                let (l, r) = (self.length(l)?, self.length(r)?);
                match op {
                    BinaryOp::Add => l.checked_add(r),
                    BinaryOp::Sub => l.checked_sub(r),
                    BinaryOp::Mul => l.checked_mul(r),
                    BinaryOp::Div => l.checked_div(r),
                    BinaryOp::Rem => l.checked_rem(r),
                    BinaryOp::Shl => {
                        u32::try_from(r).ok().and_then(|r| 2i128.checked_pow(r)).and_then(|p| l.checked_mul(p))
                    }
                    _ => return err(e.span, "the length of a `soa` must be a constant integer"),
                }
            }
            ExprKind::Var(name) if !self.constant_ids.contains_key(name) => {
                return err(e.span, "the length of a `soa` must be a constant integer");
            }
            ExprKind::Var(_)
            | ExprKind::Field(..)
            | ExprKind::Call(..)
            | ExprKind::Cast(..)
            | ExprKind::Comptime(_) => match self.compute(e, None, "this length")? {
                (_, Value::Int(n)) => Some(n),
                _ => return err(e.span, "the length of a `soa` must be a constant integer"),
            },
            _ => return err(e.span, "the length of a `soa` must be a constant integer"),
        };
        value.map_or_else(|| err(e.span, "this constant cannot be computed"), Ok)
    }

    /// The only implicit conversions: `&mut T` to `&T`, a borrowed `soa[T; N]` or `soa[T; ..]` to `soa[T]`, and a `str` to
    /// its bytes.
    fn convert(&self, e: TypedExpr, want: Ty) -> Result<TypedExpr> {
        if e.ty == Ty::STR && want == borrowed(self.bytes(false), false) {
            let span = e.span;
            return Ok(TypedExpr { kind: TypedExprKind::Builtin(Builtin::Bytes, vec![e]), ty: want, span });
        }
        let same_base = match (e.ty.base, want.base) {
            (Base::Soa { element: a, grows, .. }, Base::Soa { element: b, len: None, grows: wanted }) => {
                a == b && (grows == wanted || grows && want.by != By::Value)
            }
            (a, b) => a == b,
        };
        if same_base && (e.ty.by == want.by || (e.ty.by, want.by) == (By::Mut, By::Shared)) {
            return Ok(TypedExpr { ty: want, ..e });
        }
        let hint = match (e.ty.by, want.by) {
            _ if e.ty.is_numeric() && want.is_numeric() => "; convert it with `as`",
            (By::Value, By::Shared) if same_base => "; borrow it with `&`",
            (_, By::Mut) if same_base => "; borrow it with `&mut`",
            (_, By::Value) if same_base => "; read it with `*`",
            _ => "",
        };
        err(e.span, format!("expected {}, found {}{hint}", self.show(want), self.show(e.ty)))
    }

    /// For error messages, with backticks.
    fn show(&self, ty: Ty) -> String {
        let base = match ty.base {
            Base::Nothing => return "nothing".into(),
            Base::U8 => "u8".into(),
            Base::I32 => "i32".into(),
            Base::I64 => "i64".into(),
            Base::Usize => "usize".into(),
            Base::F32 => "f32".into(),
            Base::F64 => "f64".into(),
            Base::Bool => "bool".into(),
            Base::Str => "str".into(),
            Base::Struct(id) => self.structs[id].name.to_string(),
            Base::Enum(id) => self.program.enums[id].name.text.to_string(),
            Base::Soa { element, grows: true, .. } => format!("soa[{}; ..]", self.structs[element].name),
            Base::Soa { element, len: None, .. } => format!("soa[{}]", self.structs[element].name),
            Base::Soa { element, len: Some(n), .. } => format!("soa[{}; {n}]", self.structs[element].name),
        };
        let by = match ty.by {
            By::Value => "",
            By::Shared => "&",
            By::Mut => "&mut ",
        };
        format!("`{by}{base}`")
    }
}

/// The type of `&` or `&mut` something. Only `&mut` can make a `soa` longer.
fn borrowed(mut base: Base, mutable: bool) -> Ty {
    if let Base::Soa { grows, .. } = &mut base {
        *grows &= mutable;
    }
    Ty { base, by: if mutable { By::Mut } else { By::Shared } }
}

/// The type of something worked out at compile time. By then, the length of a `soa` is known in any case.
fn known_length(ty: Ty, value: &Value) -> Ty {
    match (ty.base, value) {
        (Base::Soa { element, .. }, Value::Soa { len, .. }) => {
            Ty::value(Base::Soa { element, len: Some(*len as u64), grows: false })
        }
        _ => ty,
    }
}

/// Where the result of a call goes, for functions that return a `soa`.
#[derive(Clone, Copy, PartialEq)]
enum Stored {
    Nowhere,
    Let,
    Constant,
}

const PRINT_TO: &str = "print_to";

/// Whether this is a built-in function that prints, and the type it insists on, if any.
fn printer(name: &str) -> Option<Option<Ty>> {
    match name {
        "print" => Some(None),
        "print_f32" => Some(Some(Ty::value(Base::F32))),
        "print_f64" => Some(Some(Ty::value(Base::F64))),
        "print_i64" => Some(Some(Ty::value(Base::I64))),
        _ => None,
    }
}

fn no_duplicates<'src>(names: impl Iterator<Item = Name<'src>>, what: &str) -> Result<()> {
    let mut seen = Vec::new();
    for name in names {
        if seen.contains(&name.text) {
            return err(name.span, format!("{what} `{}` appears twice", name.text));
        }
        seen.push(name.text);
    }
    Ok(())
}

/// What a name in scope refers to.
#[derive(Clone)]
enum Binding {
    Local(LocalId),
    /// `p` in `for p in particles`: element `index` of `soa`.
    Element {
        soa: Place,
        index: LocalId,
        mutable: bool,
    },
    /// Its declaration had an error, so uses of it say nothing.
    Broken,
    /// A variable outside the `comptime` block being checked.
    Runtime,
}

/// Whether a place can be changed, and if not, why.
#[derive(Clone, Copy, PartialEq)]
enum Lock {
    Open,
    NotMut,
    SharedBorrow,
}

struct Target {
    place: Place,
    /// The variable whose borrows guard this place. For `p.x` that is `p`, though the memory belongs to the `soa`.
    owner: LocalId,
    lock: Lock,
}

impl Target {
    /// Follows a borrow, so `p.x` works for `p: &mut Particle`.
    fn deref(&mut self) {
        if self.place.ty.by != By::Value {
            self.lock = if self.place.ty.by == By::Mut { Lock::Open } else { Lock::SharedBorrow };
            self.place.ty.by = By::Value;
            self.place.path.push(Step::Deref);
        }
    }
}

/// An active borrow. Lasts to the end of the call, or of the block when a `let` or loop holds it.
// shortcut: block-scoped like early Rust, end borrows at their last use if the extra `{ }` gets annoying.
struct Loan<'src> {
    owner: LocalId,
    mutable: bool,
    /// `None` for a borrow passed straight to a call.
    holder: Option<&'src str>,
}

#[derive(Clone, Copy, PartialEq)]
enum Access {
    Use,
    Change,
    Borrow,
    BorrowMut,
}

/// State of a `simd for` or `parallel for` being checked. Its passes may run at the same time, so they must not get in
/// each other's way.
struct Lanes {
    /// Then `parallel` is set as well.
    gpu: bool,
    parallel: bool,
    simd: bool,
    /// A `simd for` with nothing in it but another `for`. The lanes then run in batches, each batch finishing the inner
    /// loop before the next one starts, so they must be as independent as threads.
    batched: bool,
    index: LocalId,
    /// Locals from here on belong to one pass of the loop.
    first_local: LocalId,
    /// `loop_depth` directly inside.
    depth: usize,
    reads: Vec<Read>,
    /// Outer `soa`s that are written: at the loop's own index, or in rows of this length, one for each pass.
    writes: Vec<(LocalId, Option<TypedExpr>)>,
    reductions: Vec<Reduction>,
    captures: BTreeSet<LocalId>,
}

struct Read {
    local: LocalId,
    span: Span,
    /// Set when only `soa[index]` is read, for a plain variable `index`.
    index: Option<LocalId>,
    /// Set when only something in the row of a pass is read, which has this length.
    row: Option<TypedExpr>,
}

impl Lanes {
    /// Whether each pass can have a row of its own in a `soa`, and not just one element. With `simd`, nothing would check
    /// that it stays there.
    fn has_rows(&self) -> bool {
        self.parallel && !self.simd
    }

    /// For error messages: the loop, and what its passes are spread over.
    fn names(&self) -> (&'static str, &'static str) {
        match (self.parallel, self.simd) {
            (_, true) if self.gpu => ("`gpu simd for`", "thread"),
            _ if self.gpu => ("`gpu for`", "thread"),
            (true, true) => ("`parallel simd for`", "thread"),
            (true, false) => ("`parallel for`", "thread"),
            _ => ("`simd for`", "lane"),
        }
    }
}

#[derive(Default)]
struct Facts {
    /// Has a loop, a new `soa` or a `print`.
    not_vectorizable: bool,
    /// Has something that graphics cards cannot do, apart from `str`.
    needs_cpu: bool,
    uses_str: bool,
    starts_gpu: bool,
    /// Calls that hand over a part of a `soa`.
    part_calls: Vec<(FunctionId, Span)>,
    /// Has math or conversions that vector code does in another way.
    uses_math: bool,
    calls: Vec<FunctionId>,
    simd_calls: Vec<(FunctionId, Span)>,
    gpu_calls: Vec<(FunctionId, Span)>,
}

struct Checker<'g, 'p, 'src> {
    globals: &'g Globals<'p, 'src>,
    /// Checking code that runs at compile time.
    comptime: bool,
    /// `None` outside functions, where there is nothing to return from.
    ret: Option<Ty>,
    locals: Vec<Local<'src>>,
    scope: Vec<(&'src str, Binding)>,
    loans: Vec<Loan<'src>>,
    loop_depth: usize,
    /// Enclosing `simd` and `parallel` loops, outermost first.
    lanes: Vec<Lanes>,
    /// Variables that start out as an index in the row of a pass, and the length of that row.
    in_row: HashMap<LocalId, TypedExpr>,
    /// Variables that borrow a part of a `soa`.
    parts: BTreeSet<LocalId>,
    /// What has to run before the statement being checked.
    before: Vec<TypedStmt>,
    facts: Facts,
    failed: bool,
}

impl<'g, 'p, 'src> Checker<'g, 'p, 'src> {
    fn new(globals: &'g Globals<'p, 'src>, comptime: bool, ret: Option<Ty>) -> Self {
        Checker {
            globals,
            comptime,
            ret,
            locals: Vec::new(),
            scope: Vec::new(),
            loans: Vec::new(),
            loop_depth: 0,
            lanes: Vec::new(),
            in_row: HashMap::new(),
            parts: BTreeSet::new(),
            before: Vec::new(),
            facts: Facts::default(),
            failed: false,
        }
    }

    fn function(mut self, f: &Function<'src>, signature: &Signature) -> Result<(TypedFunction<'src>, Facts)> {
        for (p, &ty) in f.params.iter().zip(&signature.params) {
            self.declare(p.name.text, ty, false);
        }
        let body = self.block(&f.body);
        if self.failed {
            return Err(None);
        }
        self.facts.not_vectorizable |= f.external;
        self.facts.needs_cpu |= f.external;
        if !f.external && signature.ret.base != Base::Nothing && !always_returns(&body) {
            let ret = self.globals.show(signature.ret);
            return err(
                f.name.span,
                format!("`{}` must return {ret}, but can reach its end without a `return`", f.name.text),
            );
        }
        let params = signature
            .params
            .iter()
            .map(|ty| Param { noalias: ty.by != By::Value, readonly: ty.by == By::Shared })
            .collect();
        let function = TypedFunction {
            name: f.name.text,
            comptime: f.comptime,
            external: f.external,
            params,
            ret: signature.ret,
            locals: self.locals,
            body,
            in_simd: false,
            recursive: false,
        };
        Ok((function, self.facts))
    }

    fn new_local(&mut self, name: &'src str, ty: Ty, mutable: bool) -> LocalId {
        self.locals.push(Local { name, ty, mutable, constant: None });
        self.locals.len() - 1
    }

    fn declare(&mut self, name: &'src str, ty: Ty, mutable: bool) -> LocalId {
        let id = self.new_local(name, ty, mutable);
        self.scope.push((name, Binding::Local(id)));
        id
    }

    // ---- Borrows ----

    /// Fails if a borrow that is still active forbids this access. `place` is what is read, if that is not everything.
    fn access(&mut self, owner: LocalId, how: Access, place: Option<&Place>, span: Span) -> Result<()> {
        self.require_free(owner, how, span)?;
        if !matches!(how, Access::Change | Access::BorrowMut) && self.locals[owner].constant.is_none() {
            let index = place.and_then(plain_index);
            let row = place.and_then(element_index).and_then(|index| self.row_length(index));
            for lanes in &mut self.lanes {
                lanes.reads.push(Read { local: owner, span, index, row: row.clone() });
            }
        }
        Ok(())
    }

    fn require_free(&self, owner: LocalId, how: Access, span: Span) -> Result<()> {
        let exclusive = matches!(how, Access::Change | Access::BorrowMut);
        if let Some(loan) = self.loans.iter().find(|l| l.owner == owner && (exclusive || l.mutable)) {
            let name = self.locals[owner].name;
            let what = match how {
                Access::Use => format!("use `{name}`"),
                Access::Change => format!("change `{name}`"),
                Access::Borrow => format!("borrow `{name}`"),
                Access::BorrowMut => format!("borrow `{name}` as mutable"),
            };
            let state = if loan.mutable { "mutably borrowed" } else { "borrowed" };
            let by = loan.holder.map_or("earlier in this call".into(), |h| format!("by `{h}`"));
            return err(span, format!("cannot {what}: it is already {state} {by}"));
        }
        Ok(())
    }

    fn lend(&mut self, target: &Target, mutable: bool, holder: Option<&'src str>, span: Span) -> Result<()> {
        let how = if mutable { Access::BorrowMut } else { Access::Borrow };
        self.access(target.owner, how, Some(&target.place), span)?;
        self.loans.push(Loan { owner: target.owner, mutable, holder });
        Ok(())
    }

    fn require_unlocked(&self, target: &Target, span: Span) -> Result<()> {
        let name = self.locals[target.owner].name;
        match target.lock {
            Lock::Open => Ok(()),
            Lock::NotMut => err(span, format!("cannot change `{name}`: only `let mut` variables can change")),
            Lock::SharedBorrow => err(span, format!("cannot change `{name}`: it is an immutable `&` borrow")),
        }
    }

    /// A mutable borrow taken inside a `simd` or `parallel` loop must be of something that belongs to one pass.
    fn require_unshared(&self, target: &Target, span: Span, hint: &str) -> Result<()> {
        let Some(lanes) = self.lanes.iter().find(|lanes| target.owner < lanes.first_local) else { return Ok(()) };
        let (name, (which, each)) = (self.locals[target.owner].name, lanes.names());
        err(span, format!("cannot borrow `{name}` as mutable inside a {which}: every {each} would share it{hint}"))
    }

    fn borrow(&mut self, e: &Expr<'src>, mutable: bool, span: Span) -> Result<TypedExpr> {
        if let ExprKind::Slice(soa, ends) = &e.kind {
            return self.slice(soa, ends, mutable, span);
        }
        if !is_place(e) {
            return err(e.span, "only a variable or a field can be borrowed");
        }
        let mut target = self.place(e)?;
        target.deref();
        if let Some(Step::Element(_)) = target.place.path.last() {
            return err(e.span, "a whole `soa` element cannot be borrowed: its fields are in separate columns");
        }
        if mutable {
            self.require_unlocked(&target, e.span)?;
            self.require_unshared(&target, span, "")?;
        }
        self.lend(&target, mutable, None, span)?;
        let ty = borrowed(target.place.ty.base, mutable);
        Ok(TypedExpr { kind: TypedExprKind::Borrow(target.place), ty, span })
    }

    fn is_part(&self, e: &TypedExpr) -> bool {
        match &e.kind {
            TypedExprKind::Builtin(builtin, _) => *builtin == Builtin::Slice,
            TypedExprKind::Borrow(place) => self.parts.contains(&place.root),
            _ => false,
        }
    }

    /// `&soa[start..end]`. That the part exists is checked by the program.
    fn slice(
        &mut self,
        soa: &Expr<'src>,
        [start, end]: &[Option<Box<Expr<'src>>>; 2],
        mutable: bool,
        span: Span,
    ) -> Result<TypedExpr> {
        if self.in_simd() || self.comptime {
            let place = if self.comptime { "at compile time" } else { "inside a `simd for`" };
            return err(span, format!("a part of a `soa` cannot be borrowed {place}"));
        }
        let start = match start {
            Some(start) => self.expr_of(start, Ty::USIZE)?,
            None => TypedExpr { kind: TypedExprKind::Int(0), ty: Ty::USIZE, span },
        };
        let end = end.as_ref().map(|end| self.expr_of(end, Ty::USIZE)).transpose()?;
        let whole = match self.text(soa)? {
            Some(text) if !mutable => self.globals.convert(text, borrowed(self.globals.bytes(false), false))?,
            Some(_) => return err(span, "the text of a `str` never changes, so it can only be borrowed with `&`"),
            None => self.borrow(soa, mutable, span)?,
        };
        let Base::Soa { element, .. } = whole.ty.base else {
            let ty = self.globals.show(whole.ty);
            return err(soa.span, format!("only a `soa` or a `str` has parts, not {ty}"));
        };
        self.facts.not_vectorizable = true;
        let ty = borrowed(Base::Soa { element, len: None, grows: false }, mutable);
        let args = [whole, start].into_iter().chain(end).collect();
        Ok(TypedExpr { kind: TypedExprKind::Builtin(Builtin::Slice, args), ty, span })
    }

    /// The value of `e` if it is a `str`.
    fn text(&mut self, e: &Expr<'src>) -> Result<Option<TypedExpr>> {
        // No `soa` holds a `str`, so there is no need to look behind an index.
        fn has_index(e: &Expr) -> bool {
            match &e.kind {
                ExprKind::Index(..) => true,
                ExprKind::Field(x, _) | ExprKind::Unary(UnaryOp::Deref, x) => has_index(x),
                _ => false,
            }
        }
        let fits = match &e.kind {
            ExprKind::StringLiteral(_) | ExprKind::Call(..) => true,
            _ if is_place(e) && !has_index(e) && self.variant(e)?.is_none() => {
                let mut target = self.place(e)?;
                target.deref();
                target.place.ty == Ty::STR
            }
            _ => false,
        };
        if !fits {
            return Ok(None);
        }
        let mut text = self.expr(e, None)?;
        // `s` is a `&mut str`.
        if let (TypedExprKind::Borrow(place), Base::Str) = (&text.kind, text.ty.base) {
            text = TypedExpr { kind: TypedExprKind::Load(place.clone()), ty: Ty::STR, span: text.span };
        }
        Ok((text.ty == Ty::STR).then_some(text))
    }

    /// `Kind.First`, for an `enum Kind`, unless there is a variable of that name.
    fn variant(&self, e: &Expr<'src>) -> Result<Option<TypedExpr>> {
        let ExprKind::Field(base, name) = &e.kind else { return Ok(None) };
        let ExprKind::Var(of) = base.kind else { return Ok(None) };
        let Some(&id) = self.globals.enum_ids.get(of).filter(|_| !self.is_variable(of)) else { return Ok(None) };
        let variants = &self.globals.program.enums[id].variants;
        let Some(n) = variants.iter().position(|variant| variant.text == name.text) else {
            return err(name.span, format!("enum `{of}` has no variant `{}`", name.text));
        };
        let kind = TypedExprKind::Int(n as i128);
        Ok(Some(TypedExpr { kind, ty: Ty::value(Base::Enum(id)), span: e.span }))
    }

    fn is_variable(&self, name: &str) -> bool {
        self.scope.iter().any(|(n, _)| *n == name) || self.globals.constant_ids.contains_key(name)
    }

    // ---- Statements ----

    fn block(&mut self, stmts: &Block<'src>) -> Vec<TypedStmt> {
        let (scope, loans) = (self.scope.len(), self.loans.len());
        let body = self.stmts(stmts);
        self.scope.truncate(scope);
        self.loans.truncate(loans);
        body
    }

    fn stmts(&mut self, stmts: &[Stmt<'src>]) -> Vec<TypedStmt> {
        let mut body = Vec::new();
        for s in stmts {
            let (scope, loans) = (self.scope.len(), self.loans.len());
            let checked = self.stmt(s);
            if checked.is_err() {
                self.failed = true;
                self.scope.truncate(scope);
                self.loans.truncate(loans);
                if let StmtKind::Let { name, .. } = &s.kind {
                    self.scope.push((name.text, Binding::Broken));
                }
            }
            body.append(&mut self.before);
            body.extend(self.globals.report(checked));
        }
        body
    }

    /// Whether the innermost enclosing loop is a `simd for`. No loop can be inside one.
    fn in_simd(&self) -> bool {
        self.lanes.last().is_some_and(|lanes| lanes.simd)
    }

    fn in_gpu(&self) -> bool {
        self.lanes.iter().any(|lanes| lanes.gpu)
    }

    fn forbidden_in_lanes(&self, kind: &StmtKind) -> Option<&'static str> {
        let lanes = self.lanes.last()?;
        match kind {
            StmtKind::Return(_) if !lanes.simd => {
                Some("`return` is not allowed inside a `parallel for` or `gpu for`: the other threads would carry on")
            }
            StmtKind::Break if !lanes.simd && lanes.depth == self.loop_depth => {
                Some("`break` is not allowed inside a `parallel for` or `gpu for`: the other threads would carry on")
            }
            StmtKind::For { parallel: true, .. } if !lanes.simd => {
                Some("a `parallel for` or `gpu for` cannot be inside another one; keep the outer one")
            }
            _ if !lanes.simd => None,
            StmtKind::Return(_) => Some("`return` is not allowed inside a `simd for`: all lanes must finish together"),
            StmtKind::Break => Some("`break` is not allowed inside a `simd for`: all lanes must finish together"),
            StmtKind::Continue => Some("`continue` is not allowed inside a `simd for`; use an `if` instead"),
            StmtKind::For { .. } if lanes.batched && lanes.depth == self.loop_depth => None,
            StmtKind::While { .. } | StmtKind::For { .. } => {
                Some("inside a `simd for`, the only loop allowed is a single plain `for` around everything else")
            }
            _ => None,
        }
    }

    fn stmt(&mut self, s: &Stmt<'src>) -> Result<TypedStmt> {
        if let Some(message) = self.forbidden_in_lanes(&s.kind) {
            return err(s.span, message);
        }
        let loans = self.loans.len();
        let stmt = match &s.kind {
            // Keeps its borrows when it stores one.
            StmtKind::Let { mutable, name, ty, value } => return self.let_stmt(*mutable, *name, ty.as_ref(), value),
            StmtKind::Assign { target, op, value } => self.assign(target, *op, value)?,
            StmtKind::Expr(e) => TypedStmt::Expr(self.expr(e, None)?),
            StmtKind::Match(value, arms) => self.match_stmt(value, arms)?,
            StmtKind::Return(value) => {
                let Some(ret) = self.ret else {
                    return err(s.span, "a `comptime` block has no `return`; end it with its value instead");
                };
                match value {
                    None if ret.base == Base::Nothing => TypedStmt::Return(None),
                    None => return err(s.span, format!("this function must return {}", self.globals.show(ret))),
                    Some(e) if ret.base == Base::Nothing => {
                        return err(e.span, "this function has no return type, so `return` cannot have a value");
                    }
                    Some(e) => TypedStmt::Return(Some(self.return_value(e, ret)?)),
                }
            }
            StmtKind::Value(_) => unreachable!("only at the end of a `comptime` block, and handled there"),
            StmtKind::If { cond, then, otherwise } => TypedStmt::If {
                cond: self.expr_of(cond, Ty::BOOL)?,
                then: self.block(then),
                otherwise: self.block(otherwise),
            },
            StmtKind::While { cond, body } => {
                TypedStmt::While { cond: self.expr_of(cond, Ty::BOOL)?, body: self.loop_body(body) }
            }
            StmtKind::For { parallel: true, .. } if self.comptime => {
                return err(s.span, "`parallel for` and `gpu for` cannot run at compile time");
            }
            StmtKind::For { gpu, parallel, simd, var, iter, body } => {
                self.for_stmt([*gpu, *parallel, *simd], *var, iter, body)?
            }
            StmtKind::Break | StmtKind::Continue if self.loop_depth == 0 => {
                return err(s.span, "`break` and `continue` only work inside a loop");
            }
            StmtKind::Break => TypedStmt::Break,
            StmtKind::Continue => TypedStmt::Continue,
        };
        self.loans.truncate(loans);
        Ok(stmt)
    }

    /// The value of a variable that holds a `soa`, for the few places where one can be handed over.
    fn whole_soa(&mut self, e: &Expr<'src>) -> Result<Option<TypedExpr>> {
        let ExprKind::Var(_) = e.kind else { return Ok(None) };
        let target = self.place(e)?;
        let ty = target.place.ty;
        if !ty.is_soa() {
            return Ok(None);
        }
        self.access(target.owner, Access::Use, None, e.span)?;
        Ok(Some(TypedExpr { kind: TypedExprKind::Load(target.place), ty, span: e.span }))
    }

    fn return_value(&mut self, e: &Expr<'src>, ret: Ty) -> Result<TypedExpr> {
        if !matches!(ret.base, Base::Soa { .. }) {
            return self.expr_of(e, ret);
        }
        let soa = match &e.kind {
            ExprKind::Call(..) => self.new_soa(e)?,
            _ => self.whole_soa(e)?,
        };
        match soa {
            Some(soa) => self.globals.convert(soa, ret),
            None => err(e.span, "return a `soa` by naming the local variable that holds it"),
        }
    }

    fn loop_body(&mut self, body: &Block<'src>) -> Vec<TypedStmt> {
        self.facts.not_vectorizable = true;
        self.loop_depth += 1;
        let body = self.block(body);
        self.loop_depth -= 1;
        body
    }

    fn let_stmt(
        &mut self,
        mutable: bool,
        name: Name<'src>,
        ty: Option<&Type<'src>>,
        value: &Expr<'src>,
    ) -> Result<TypedStmt> {
        let loans = self.loans.len();
        let declared = ty.map(|ty| self.globals.resolve(ty)).transpose()?;
        if let (Some(ty), Some(Ty { base: Base::Soa { len: None, grows: false, .. }, by: By::Value })) = (ty, declared)
        {
            return err(ty.span, "a `soa` variable needs a length, as in `soa[T; 100]`, or `soa[T; ..]` if it grows");
        }
        if let ExprKind::List(items) = &value.kind {
            let (mut stmts, ..) = self.list(mutable, name.text, declared, items, value.span)?;
            let last = stmts.pop().expect("a list is never empty");
            self.before = stmts;
            return Ok(last);
        }
        let mut typed = match self.new_soa(value)? {
            Some(soa) => soa,
            None => self.expr(value, declared)?,
        };
        if let Some(declared) = declared {
            typed = self.globals.convert(typed, declared)?;
        }
        if typed.ty.base == Base::Nothing {
            return err(value.span, "this call returns nothing, so there is no value to store");
        }
        if typed.ty.by == By::Value {
            self.loans.truncate(loans);
        }
        for loan in &mut self.loans[loans..] {
            loan.holder = Some(name.text);
        }
        let row = self.row_length(&typed);
        let part = self.is_part(&typed);
        let local = self.declare(name.text, typed.ty, mutable);
        self.parts.extend(part.then_some(local));
        self.in_row.extend(row.map(|length| (local, length)));
        Ok(TypedStmt::Let { local, value: typed })
    }

    /// The few expressions that make a `soa`, which only a `let` can store.
    fn new_soa(&mut self, e: &Expr<'src>) -> Result<Option<TypedExpr>> {
        let (len, ty) = match &e.kind {
            ExprKind::Soa { .. } if self.in_simd() => {
                return err(e.span, "a `soa` cannot be created inside a `simd for`");
            }
            ExprKind::Soa { element, len: None } if self.in_gpu() => {
                return err(element.span, "inside a `gpu for`, the length of a `soa` must be a constant");
            }
            ExprKind::Soa { element, len: None } => {
                self.facts.needs_cpu = true;
                (None, self.globals.soa(element, None, true)?)
            }
            ExprKind::Soa { element, len: Some(len) } if self.is_from_run_time(len) => {
                if self.in_gpu() {
                    return err(len.span, "inside a `gpu for`, the length of a `soa` must be a constant");
                }
                self.facts.needs_cpu = true;
                (Some(Box::new(self.expr_of(len, Ty::USIZE)?)), self.globals.soa(element, None, false)?)
            }
            ExprKind::Soa { element, len } => (None, self.globals.soa(element, len.as_deref(), false)?),
            ExprKind::Call(name, args) => {
                if let Some(&id) = self.globals.function_ids.get(name.text) {
                    let makes_soa = self.globals.signature(id)?.ret.is_soa();
                    return makes_soa.then(|| self.call(*name, args, e.span, Stored::Let)).transpose();
                }
                return Ok(match Builtin::from_name(name.text) {
                    Some((Builtin::ReadFile, count)) => {
                        Some(self.builtin(Builtin::ReadFile, count, *name, args, e.span)?)
                    }
                    _ => None,
                });
            }
            _ => return Ok(None),
        };
        self.facts.not_vectorizable = true;
        Ok(Some(TypedExpr { kind: TypedExprKind::Soa(len), ty, span: e.span }))
    }

    /// `let name = [1, 2, 3];`. Makes the `soa` first, and then stores each item.
    fn list(
        &mut self,
        mutable: bool,
        name: &'src str,
        declared: Option<Ty>,
        items: &[Expr<'src>],
        span: Span,
    ) -> Result<(Vec<TypedStmt>, LocalId, Ty)> {
        if self.in_simd() {
            return err(span, "a `soa` cannot be created inside a `simd for`");
        }
        if items.is_empty() {
            return err(span, "an empty list says nothing about its type; use `soa[T; ..]`");
        }
        self.facts.not_vectorizable = true;
        let want = match declared {
            Some(Ty { base: Base::Soa { element, .. }, .. }) => Some(self.globals.element_type(element)),
            _ => None,
        };
        let (values, want) = self.same_type(&items.iter().collect::<Vec<_>>(), want, None)?;
        let element = self.globals.element(want, items[0].span)?;
        let grows = matches!(declared, Some(Ty { base: Base::Soa { grows: true, .. }, .. }));
        if grows && self.in_gpu() {
            return err(span, "inside a `gpu for`, the length of a `soa` must be a constant");
        }
        self.facts.needs_cpu |= grows;
        let len = (!grows).then_some(values.len() as u64);
        let ty = Ty::value(Base::Soa { element, len, grows });
        let soa = TypedExpr { kind: TypedExprKind::Soa(None), ty, span };
        let soa = if let Some(declared) = declared { self.globals.convert(soa, declared)? } else { soa };
        let local = self.declare(name, ty, mutable);
        let whole = Place { root: local, path: Vec::new(), ty };
        let mut stmts = vec![TypedStmt::Let { local, value: soa }];
        for (i, value) in values.into_iter().enumerate() {
            let span = value.span;
            stmts.push(if grows {
                let list = TypedExpr { kind: TypedExprKind::Borrow(whole.clone()), ty: borrowed(ty.base, true), span };
                let push = TypedExprKind::Builtin(Builtin::Push, vec![list, value]);
                TypedStmt::Expr(TypedExpr { kind: push, ty: Ty::value(Base::Nothing), span })
            } else {
                let index = TypedExpr { kind: TypedExprKind::Int(i as i128), ty: Ty::USIZE, span };
                let target = self.element(whole.clone(), index, local, Lock::Open).place;
                TypedStmt::Assign { target, op: None, value, reduction: false }
            });
        }
        Ok((stmts, local, ty))
    }

    /// Checks values that must all have one type: `want`, or else that of the first one that is not just a literal.
    fn same_type(&mut self, all: &[&Expr<'src>], want: Option<Ty>, hint: Option<Ty>) -> Result<(Vec<TypedExpr>, Ty)> {
        let first = all.iter().position(|e| !is_literal(e)).unwrap_or(0);
        let typed = self.expr(all[first], want.or(hint))?;
        let ty = want.unwrap_or(typed.ty);
        let mut values = Vec::new();
        for (i, e) in all.iter().enumerate().filter(|(i, _)| *i != first) {
            values.push((i, self.expr_of(e, ty)?));
        }
        values.insert(first, (first, self.globals.convert(typed, ty)?));
        Ok((values.into_iter().map(|(_, value)| value).collect(), ty))
    }

    /// Looks at the value once, and then goes through the cases with one `if` after the other. LLVM makes a jump table of
    /// that where it helps.
    fn match_stmt(&mut self, value: &Expr<'src>, arms: &[Arm<'src, Block<'src>>]) -> Result<TypedStmt> {
        let loans = self.loans.len();
        let value = self.view(value)?;
        // Once an arm runs, nothing looks at the value anymore.
        self.loans.truncate(loans);
        let span = value.span;
        let cases = self.cases(value.ty, arms, span)?;
        let (local, load) = self.matched(&value);
        let bodies: Vec<_> = arms.iter().map(|arm| self.block(&arm.then)).collect();
        // Only now: the blocks would have taken it.
        self.before.push(TypedStmt::Let { local, value });
        let mut rest = Vec::new();
        for (case, body) in cases.into_iter().zip(bodies).rev() {
            rest = match case {
                Some(case) => vec![TypedStmt::If { cond: is_one_of(&load, case), then: body, otherwise: rest }],
                None => body,
            };
        }
        if let (1, Some(TypedStmt::If { .. })) = (rest.len(), rest.last()) {
            return Ok(rest.remove(0));
        }
        let always = TypedExpr { kind: TypedExprKind::Bool(true), ty: Ty::BOOL, span };
        Ok(TypedStmt::If { cond: always, then: rest, otherwise: Vec::new() })
    }

    fn match_value(
        &mut self,
        value: &Expr<'src>,
        arms: &[Arm<'src, Expr<'src>>],
        hint: Option<Ty>,
        span: Span,
    ) -> Result<TypedExpr> {
        let loans = self.loans.len();
        let value = self.view(value)?;
        self.loans.truncate(loans);
        let cases = self.cases(value.ty, arms, value.span)?;
        let (local, load) = self.matched(&value);
        let (results, ty) = self.same_type(&arms.iter().map(|arm| &arm.then).collect::<Vec<_>>(), None, hint)?;
        self.loans.truncate(loans);
        if ty.by != By::Value || ty.base == Base::Nothing {
            let ty = self.globals.show(ty);
            return err(span, format!("a `match` cannot give {ty}, only numbers, `bool`s, `str`s, enums and structs"));
        }
        let mut all: Option<TypedExpr> = None;
        for (case, then) in cases.into_iter().zip(results).rev() {
            all = Some(match (case, all) {
                (Some(case), Some(rest)) => {
                    let kind = TypedExprKind::If(Box::new([is_one_of(&load, case), then, rest]));
                    TypedExpr { kind, ty, span }
                }
                _ => then,
            });
        }
        let all = all.expect("`cases` makes sure that there is one");
        Ok(TypedExpr { kind: TypedExprKind::With(local, Box::new([value, all])), ty, span })
    }

    /// A variable for the value that a `match` looks at, and how to read it.
    fn matched(&mut self, value: &TypedExpr) -> (LocalId, TypedExpr) {
        let TypedExpr { ty, span, .. } = *value;
        let root = self.new_local("match", ty, false);
        let kind = match ty.by {
            By::Value => TypedExprKind::Load(Place { root, path: Vec::new(), ty }),
            _ => TypedExprKind::Borrow(Place { root, path: vec![Step::Deref], ty: Ty::value(ty.base) }),
        };
        (root, TypedExpr { kind, ty, span })
    }

    /// The first and last value of everything that each case stands for. `None` is for whatever is left, which is always the
    /// last case, and the only one that can be.
    fn cases<T>(&mut self, ty: Ty, arms: &[Arm<'src, T>], span: Span) -> Result<Vec<Option<Vec<[TypedExpr; 2]>>>> {
        let count: Option<i128> = match ty.base {
            _ if ty.is_int() => Some(1 << ty.bits()),
            Base::Enum(id) if ty.is_enum() => Some(self.globals.program.enums[id].variants.len() as i128),
            _ if ty == Ty::BOOL => Some(2),
            _ if ty == Ty::STR || self.globals.is_bytes(ty) => None,
            _ => {
                let ty = self.globals.show(ty);
                return err(span, format!("`match` works on integers, `bool`s, enums and text, not {ty}"));
            }
        };
        let want = if self.globals.is_bytes(ty) { Ty::STR } else { ty };
        if want != ty {
            self.compares_text(span)?;
        }
        let (mut numbers, mut texts) = (Vec::<[i128; 2]>::new(), Vec::new());
        let mut cases = Vec::new();
        for (i, arm) in arms.iter().enumerate() {
            let mut case = Some(Vec::new());
            for pattern in &arm.patterns {
                let ends = match pattern {
                    Pattern::Any if i + 1 < arms.len() => {
                        return err(arm.span, "`_` stands for everything else, so it must be the last case");
                    }
                    Pattern::Any => {
                        case = None;
                        break;
                    }
                    Pattern::Value(e) => {
                        let value = self.expr_of(e, want)?;
                        [value.clone(), value]
                    }
                    Pattern::Range(first, last) if ty.is_int() => [self.expr_of(first, ty)?, self.expr_of(last, ty)?],
                    Pattern::Range(..) => return err(arm.span, "only integers have ranges"),
                };
                let number = |e: &TypedExpr| match e.kind {
                    TypedExprKind::Int(n) => Ok(n),
                    TypedExprKind::Bool(b) => Ok(b as i128),
                    _ => err(e.span, "a case of a `match` must be a constant"),
                };
                let again = if let TypedExprKind::Str(text) = &ends[0].kind {
                    texts.push(text.clone());
                    texts[..texts.len() - 1].contains(text)
                } else {
                    let [first, last] = [number(&ends[0])?, number(&ends[1])?];
                    if first > last {
                        return err(arm.span, "this range is empty: it ends before it starts");
                    }
                    numbers.push([first, last]);
                    numbers[..numbers.len() - 1].iter().any(|&[a, b]| first <= b && a <= last)
                };
                if again {
                    return err(arm.span, "an earlier case covers this already");
                }
                let [first, last] = ends;
                let ends = [self.globals.convert(first, ty)?, self.globals.convert(last, ty)?];
                case.as_mut().expect("`_` ends the loop").push(ends);
            }
            cases.push(case);
        }
        if let Some(last @ Some(_)) = cases.last_mut()
            && count == Some(numbers.iter().map(|[first, last]| last - first + 1).sum())
        {
            *last = None;
        }
        if cases.last().is_none_or(|last| last.is_some()) {
            let missing = match ty.base {
                Base::Enum(id) => {
                    let missing = (0..).find(|n| !numbers.contains(&[*n, *n])).expect("fewer than there are numbers");
                    let Enum { name, variants } = &self.globals.program.enums[id];
                    format!("`{}.{}`", name.text, variants[missing as usize].text)
                }
                _ => "every value".into(),
            };
            return err(span, format!("this `match` does not handle {missing}; add `_ => ...` for everything else"));
        }
        Ok(cases)
    }

    /// Whether the length of a `soa` uses something that only exists while the program runs.
    fn is_from_run_time(&self, len: &Expr<'src>) -> bool {
        let of = |e: &Expr<'src>| self.is_from_run_time(e);
        match &len.kind {
            ExprKind::Var(name) => {
                let found = self.scope.iter().rev().find(|(n, _)| n == name);
                found.is_some_and(|(_, binding)| !matches!(binding, Binding::Runtime))
            }
            ExprKind::Unary(_, x) | ExprKind::Cast(x, _) | ExprKind::Field(x, _) => of(x),
            ExprKind::Match(x, arms) => of(x) || arms.iter().any(|arm| of(&arm.then)),
            ExprKind::Binary(_, l, r) | ExprKind::Index(l, r) => of(l) || of(r),
            ExprKind::If(parts) => parts.iter().any(of),
            ExprKind::Call(name, args) => {
                let function = self.globals.function_ids.get(name.text).map(|&id| &self.globals.program.functions[id]);
                let builtin = function.is_none() && Builtin::from_name(name.text).is_some();
                args.iter().any(of) || builtin || function.is_some_and(|f| !f.comptime)
            }
            _ => false,
        }
    }

    fn assign(&mut self, target: &Expr<'src>, op: Option<BinaryOp>, value: &Expr<'src>) -> Result<TypedStmt> {
        if !is_place(target) {
            return err(target.span, "cannot assign to this; the left side must be a variable, a field or an element");
        }
        let left = self.place(target)?;
        let ty = left.place.ty;
        if ty.by != By::Value {
            return err(target.span, "a borrow cannot be pointed at something else; write `*name` to change its value");
        }
        if matches!(ty.base, Base::Soa { .. }) {
            return err(target.span, "a whole `soa` cannot be assigned; assign its elements instead");
        }
        self.require_unlocked(&left, target.span)?;
        if op.is_some_and(|op| !works_on(op, ty)) {
            return err(target.span, format!("this operator does not work on {}", self.globals.show(ty)));
        }
        let value = self.expr_of(value, ty)?;
        self.access(left.owner, Access::Change, None, target.span)?;
        let reduction = self.lane_write(&left, op, target.span)?;
        Ok(TypedStmt::Assign { target: left.place, op, value, reduction })
    }

    /// Each pass of a `simd` or `parallel` loop may only write its own data or take part in a reduction. True when the
    /// operation is a reduction across vector lanes.
    fn lane_write(&mut self, target: &Target, op: Option<BinaryOp>, span: Span) -> Result<bool> {
        let name = self.locals[target.owner].name;
        let row = element_index(&target.place).and_then(|index| self.row_length(index));
        let mut across_lanes = false;
        for lanes in self.lanes.iter_mut().filter(|lanes| target.owner < lanes.first_local) {
            let (which, each) = lanes.names();
            if let Some(Step::Element(index) | Step::Column { index, .. }) = target.place.path.last() {
                if lanes.parallel || lanes.batched {
                    let own = plain_index(&target.place) == Some(lanes.index);
                    let row = row.clone().filter(|_| !own && lanes.has_rows());
                    let before = lanes.writes.iter().find(|(local, _)| *local == target.owner);
                    let problem = if !own && row.is_none() {
                        let or_row = ", or one in its own row, as in `grid[i * width + x]` if that index is `i`";
                        let or_row = if lanes.has_rows() { or_row } else { "" };
                        format!("a {each} may only write the element at the loop's own index{or_row}")
                    } else if before.is_some_and(|(_, first)| !same_row(first.as_ref(), row.as_ref())) {
                        "another line in this loop divides it up in a different way".into()
                    } else {
                        if before.is_none() {
                            lanes.writes.push((target.owner, row));
                        }
                        continue;
                    };
                    return err(span, format!("this could write to `{name}` from two {each}s at once: {problem}"));
                }
                // The index has to use something that differs per lane. Two lanes can still meet on one element
                // (`a[i / 2]`), so code generation must leave LLVM's own dependence check on.
                let inside = |s: &Span| index.span.start <= s.start && s.end <= index.span.end;
                if lanes.reads.iter().any(|r| r.local >= lanes.first_local && inside(&r.span)) {
                    continue;
                }
                let fix = "add it up in a `let mut` variable and store that after the loop";
                return err(span, format!("every {each} of this {which} writes the same element of `{name}`; {fix}"));
            }
            let op = match op {
                Some(BinaryOp::Add | BinaryOp::Sub) if target.place.path.is_empty() => BinaryOp::Add,
                Some(BinaryOp::Mul) if target.place.path.is_empty() => BinaryOp::Mul,
                _ => {
                    let rule =
                        "from outside the loop, only a number variable can change, and only with `+=`, `-=` or `*=`";
                    return err(span, format!("cannot change `{name}` like this inside a {which}: {rule}"));
                }
            };
            match lanes.reductions.iter().find(|r| r.local == target.owner) {
                Some(first) if first.op != op => {
                    return err(span, format!("`{name}` cannot mix `*=` with `+=` or `-=` in one {which}"));
                }
                Some(_) => {}
                None => lanes.reductions.push(Reduction { local: target.owner, op }),
            }
            across_lanes |= lanes.simd;
        }
        Ok(across_lanes)
    }

    fn for_stmt(
        &mut self,
        [gpu, parallel, simd]: [bool; 3],
        var: Name<'src>,
        iter: &Iter<'src>,
        body: &Block<'src>,
    ) -> Result<TypedStmt> {
        self.facts.starts_gpu |= gpu;
        let scope = self.scope.len();
        let view = match iter {
            Iter::Elements(e) => self.loop_view(e, var)?,
            Iter::Range(..) => None,
        };
        let first_local = self.locals.len();
        let (index, start, end) = match iter {
            Iter::Range(start, end) => {
                // Loop counters are mostly indexes, so plain literals become `usize`.
                let (start, end) = self.operands(start, end, Some(Ty::USIZE))?;
                if !start.ty.is_int() || start.ty != end.ty {
                    let (a, b) = (self.globals.show(start.ty), self.globals.show(end.ty));
                    let span = Span { start: start.span.start, end: end.span.end };
                    return err(span, format!("a range needs two integers of the same type, not {a} and {b}"));
                }
                if start.ty == Ty::U8 {
                    let span = Span { start: start.span.start, end: end.span.end };
                    return err(span, "a range cannot count in `u8`, which ends at 255; convert both ends with `as`");
                }
                (self.declare(var.text, start.ty, false), start, end)
            }
            Iter::Elements(e) => {
                let (source, asked) = match &e.kind {
                    ExprKind::Unary(UnaryOp::Ref, x) => (&**x, Some(false)),
                    ExprKind::Unary(UnaryOp::RefMut, x) => (&**x, Some(true)),
                    _ => (e, None),
                };
                let mut target = match &view {
                    Some((root, value)) => {
                        let lock = if value.ty.by == By::Mut { Lock::Open } else { Lock::SharedBorrow };
                        Target { place: Place { root: *root, path: Vec::new(), ty: value.ty }, owner: *root, lock }
                    }
                    None if !is_place(source) => return err(e.span, "`for` needs a range or a `soa` variable"),
                    None => self.place(source)?,
                };
                target.deref();
                let Base::Soa { .. } = target.place.ty.base else {
                    let ty = self.globals.show(target.place.ty);
                    return err(e.span, format!("`for` needs a range or a `soa`, not {ty}"));
                };
                let mutable = asked.unwrap_or(target.lock == Lock::Open);
                if mutable {
                    self.require_unlocked(&target, e.span)?;
                    self.require_unshared(&target, e.span, "; loop over a `&` borrow to only read it")?;
                }
                self.lend(&target, mutable, Some(var.text), e.span)?;
                let index = self.new_local(var.text, Ty::USIZE, false);
                self.scope.push((var.text, Binding::Element { soa: target.place.clone(), index, mutable }));
                let start = TypedExpr { kind: TypedExprKind::Int(0), ty: Ty::USIZE, span: e.span };
                let end = TypedExpr { kind: TypedExprKind::SoaLen(target.place), ty: Ty::USIZE, span: e.span };
                (index, start, end)
            }
        };
        if let Some(lanes) = self.lanes.last().filter(|lanes| lanes.simd) {
            let inside = |r: &&Read| start.span.start <= r.span.start && r.span.end <= end.span.end;
            if let Some(read) = lanes.reads.iter().filter(|r| r.local >= lanes.first_local).find(inside) {
                return err(
                    read.span,
                    "all lanes must run this loop equally often, but this differs from lane to lane",
                );
            }
        }
        if parallel || simd {
            let is_loop = |s: &Stmt| matches!(s.kind, StmtKind::For { parallel: false, simd: false, .. });
            self.lanes.push(Lanes {
                gpu,
                parallel,
                simd,
                batched: simd && body.len() == 1 && is_loop(&body[0]),
                index,
                first_local,
                depth: self.loop_depth + 1,
                reads: Vec::new(),
                writes: Vec::new(),
                reductions: Vec::new(),
                captures: BTreeSet::new(),
            });
        }
        let body = self.loop_body(body);
        self.scope.truncate(scope);
        // Only now: the body would have taken it.
        self.before.extend(view.map(|(local, value)| TypedStmt::Let { local, value }));
        if !(parallel || simd) {
            let (reductions, parallel, rows) = (Vec::new(), None, Vec::new());
            return Ok(TypedStmt::For {
                index,
                start,
                end,
                body,
                simd,
                reductions,
                parallel,
                rows,
                gpu,
                vector: false,
            });
        }

        let lanes = self.lanes.pop().expect("pushed above");
        if let Some(&part) = lanes.captures.iter().find(|local| gpu && self.parts.contains(local)) {
            let name = self.locals[part].name;
            return err(var.span, format!("this loop uses `{name}`, but it is a `gpu for`, {NO_PARTS_ON_GPU}"));
        }
        let (which, each) = lanes.names();
        if let Some(read) = lanes.reads.iter().find(|read| lanes.reductions.iter().any(|r| r.local == read.local)) {
            let name = self.locals[read.local].name;
            let message = format!("`{name}` is split across {each}s in this {which}, so it can only be read after it");
            return err(read.span, message);
        }
        let stray = lanes.reads.iter().find_map(|read| {
            let (_, row) = lanes.writes.iter().find(|(local, _)| *local == read.local)?;
            let own = if row.is_some() { same_row(read.row.as_ref(), row.as_ref()) } else { read.index == Some(index) };
            (!own).then_some((read, row.is_some()))
        });
        if let Some((read, in_rows)) = stray {
            let name = self.locals[read.local].name;
            let rule = if in_rows {
                "it may only use the row that it writes to, with an index of the same form"
            } else {
                "it may only use the element at the loop's own index"
            };
            return err(
                read.span,
                format!("another {each} could be changing this: since this {which} writes to `{name}`, {rule}"),
            );
        }
        let parallel = parallel.then(|| lanes.captures.into_iter().collect());
        let rows = lanes.writes.into_iter().filter_map(|(soa, row)| Some((soa, row?))).collect();
        let reductions = lanes.reductions;
        Ok(TypedStmt::For { index, start, end, body, simd, reductions, parallel, rows, gpu, vector: false })
    }

    /// What `for c in text` and `for x in &xs[1..]` go through, and a variable for it. `None` for anything that is stored
    /// already.
    fn loop_view(&mut self, e: &Expr<'src>, var: Name<'src>) -> Result<Option<(LocalId, TypedExpr)>> {
        let (source, mutable) = match &e.kind {
            ExprKind::Unary(op @ (UnaryOp::Ref | UnaryOp::RefMut), x) => (&**x, *op == UnaryOp::RefMut),
            _ => (e, false),
        };
        let loans = self.loans.len();
        let value = if let ExprKind::Slice(..) = source.kind {
            self.borrow(source, mutable, e.span)?
        } else if let Some(text) = self.text(source)? {
            self.globals.convert(text, borrowed(self.globals.bytes(false), mutable))?
        } else {
            return Ok(None);
        };
        for loan in &mut self.loans[loans..] {
            loan.holder = Some(var.text);
        }
        let part = self.is_part(&value);
        let local = self.new_local(var.text, value.ty, false);
        self.parts.extend(part.then_some(local));
        Ok(Some((local, value)))
    }

    /// How long a row is, if this looks like an index in the row that belongs to a pass of the `parallel for`: `i * length`,
    /// with the loop's own index `i`, and something added to it. That it really stays in there is checked by the program.
    fn row_length(&self, e: &TypedExpr) -> Option<TypedExpr> {
        let lanes = self.lanes.iter().find(|lanes| lanes.has_rows())?;
        let fixed = |e: &TypedExpr| self.is_fixed(e, lanes).then(|| e.clone());
        match &e.kind {
            TypedExprKind::Load(place) if place.path.is_empty() => self.in_row.get(&place.root).cloned(),
            TypedExprKind::Cast(x) => self.row_length(x),
            TypedExprKind::Binary(BinaryOp::Add, l, r) => self.row_length(l).or_else(|| self.row_length(r)),
            TypedExprKind::Binary(BinaryOp::Sub, l, _) => self.row_length(l),
            TypedExprKind::Binary(BinaryOp::Mul, l, r) if is_index(l, lanes.index) => fixed(r),
            TypedExprKind::Binary(BinaryOp::Mul, l, r) if is_index(r, lanes.index) => fixed(l),
            _ => None,
        }
    }

    /// Whether this is an integer that has the same value in every pass, and that can be worked out anywhere.
    fn is_fixed(&self, e: &TypedExpr, lanes: &Lanes) -> bool {
        let outside = |local: LocalId| local < lanes.first_local || self.locals[local].constant.is_some();
        e.ty.is_int()
            && match &e.kind {
                TypedExprKind::Int(_) => true,
                TypedExprKind::SoaLen(place) => outside(place.root),
                TypedExprKind::Load(place) => outside(place.root) && element_index(place).is_none(),
                TypedExprKind::Cast(x) => self.is_fixed(x, lanes),
                TypedExprKind::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul, l, r) => {
                    self.is_fixed(l, lanes) && self.is_fixed(r, lanes)
                }
                _ => false,
            }
    }

    /// A loop that becomes a function has to be handed the outer variables it uses.
    fn capture(&mut self, local: LocalId) {
        if self.locals[local].constant.is_none() {
            for lanes in self.lanes.iter_mut().filter(|lanes| local < lanes.first_local) {
                lanes.captures.insert(local);
            }
        }
    }

    /// The local that stands for a `comptime let` in this function.
    fn constant(&mut self, id: ConstantId) -> Result<LocalId> {
        if let Some(local) = self.locals.iter().position(|l| l.constant == Some(id)) {
            return Ok(local);
        }
        let constant = self.globals.constant(id)?;
        self.locals.push(Local { name: constant.name, ty: constant.ty, mutable: false, constant: Some(id) });
        Ok(self.locals.len() - 1)
    }

    // ---- Places ----

    /// `e` must pass `is_place`. Does not check borrows: the caller knows how the place is used.
    fn place(&mut self, e: &Expr<'src>) -> Result<Target> {
        match &e.kind {
            ExprKind::Var(name) => {
                let found = self.scope.iter().rev().find(|(n, _)| n == name).map(|(_, binding)| binding.clone());
                let binding = match (found, self.globals.constant_ids.get(name)) {
                    (Some(binding), _) => binding,
                    (None, Some(&id)) => Binding::Local(self.constant(id)?),
                    (None, None) => return err(e.span, format!("unknown variable `{name}`")),
                };
                Ok(match binding {
                    Binding::Broken => return Err(None),
                    Binding::Runtime => {
                        let why = "it is only known while the program runs";
                        return err(e.span, format!("a `comptime` block cannot use `{name}`: {why}"));
                    }
                    Binding::Local(id) => {
                        self.capture(id);
                        Target {
                            place: Place { root: id, path: Vec::new(), ty: self.locals[id].ty },
                            owner: id,
                            lock: if self.locals[id].mutable { Lock::Open } else { Lock::NotMut },
                        }
                    }
                    Binding::Element { soa, index, mutable } => {
                        self.capture(soa.root);
                        self.capture(index);
                        let load = TypedExprKind::Load(Place { root: index, path: Vec::new(), ty: Ty::USIZE });
                        let lock = if mutable { Lock::Open } else { Lock::SharedBorrow };
                        self.element(soa, TypedExpr { kind: load, ty: Ty::USIZE, span: e.span }, index, lock)
                    }
                })
            }
            ExprKind::Unary(UnaryOp::Deref, x) => {
                let mut target = self.place(x)?;
                if target.place.ty.by == By::Value {
                    return err(e.span, format!("`*` needs a borrow, not {}", self.globals.show(target.place.ty)));
                }
                target.deref();
                Ok(target)
            }
            ExprKind::Field(base, name) => {
                let mut target = self.place(base)?;
                target.deref();
                let (field, ty) = self.field(target.place.ty, *name)?;
                target.place.ty = ty;
                let step = match target.place.path.pop() {
                    Some(Step::Element(index)) => Step::Column { field, index },
                    other => {
                        target.place.path.extend(other);
                        Step::Field(field)
                    }
                };
                target.place.path.push(step);
                Ok(target)
            }
            ExprKind::Index(base, index) => {
                let mut target = self.place(base)?;
                target.deref();
                if !matches!(target.place.ty.base, Base::Soa { .. }) {
                    return err(
                        base.span,
                        format!("only a `soa` can be indexed, not {}", self.globals.show(target.place.ty)),
                    );
                }
                let index = self.expr_of(index, Ty::USIZE)?;
                Ok(self.element(target.place, index, target.owner, target.lock))
            }
            _ => unreachable!("callers check is_place"),
        }
    }

    /// An element of a `soa`. One that is not a struct is the only field of a struct that `check` made up.
    fn element(&self, mut soa: Place, index: TypedExpr, owner: LocalId, lock: Lock) -> Target {
        let Base::Soa { element, .. } = soa.ty.base else { unreachable!("callers check this") };
        let index = Box::new(index);
        soa.ty = self.globals.element_type(element);
        let whole = soa.ty.base == Base::Struct(element);
        soa.path.push(if whole { Step::Element(index) } else { Step::Column { field: 0, index } });
        Target { place: soa, owner, lock }
    }

    fn field(&self, ty: Ty, name: Name<'src>) -> Result<(usize, Ty)> {
        match ty.base {
            Base::Struct(id) if ty.by == By::Value => {
                let s = &self.globals.structs[id];
                match s.fields.iter().position(|f| f.name == name.text) {
                    Some(i) => Ok((i, s.fields[i].ty)),
                    None => err(name.span, format!("struct `{}` has no field `{}`", s.name, name.text)),
                }
            }
            Base::Soa { .. } if name.text == "len" => err(name.span, "the length of a `soa` can only be read"),
            Base::Soa { .. } => err(name.span, format!("pick an element first, as in `name[i].{}`", name.text)),
            _ => err(name.span, format!("{} has no fields", self.globals.show(ty))),
        }
    }

    // ---- Expressions ----

    /// An expression that must have type `ty`.
    fn expr_of(&mut self, e: &Expr<'src>, ty: Ty) -> Result<TypedExpr> {
        let typed = self.expr(e, Some(ty))?;
        self.globals.convert(typed, ty)
    }

    /// `hint` only picks the type of literals. Use `expr_of` to require a type.
    fn expr(&mut self, e: &Expr<'src>, hint: Option<Ty>) -> Result<TypedExpr> {
        let typed = self.any_expr(e, hint)?;
        // The text is in the CPU's memory. A struct may still be used for its other fields: those are not of its type.
        if typed.ty.holds_str(&self.globals.structs) {
            if self.in_gpu() {
                let has = if typed.ty.base == Base::Str { "is a `str`" } else { "has a `str` in it" };
                return err(e.span, format!("this {has}, {NO_STR_ON_GPU}"));
            }
            self.facts.uses_str = true;
        }
        Ok(typed)
    }

    fn any_expr(&mut self, e: &Expr<'src>, hint: Option<Ty>) -> Result<TypedExpr> {
        let (kind, ty) = match &e.kind {
            ExprKind::Int(n) => return self.int(*n as i128, hint, e.span),
            ExprKind::Float(n) => {
                let ty = hint.filter(|ty| ty.is_float()).unwrap_or(Ty::value(Base::F64));
                if ty.base == Base::F32 && !(*n as f32).is_finite() {
                    return err(e.span, "this number does not fit in `f32`");
                }
                (TypedExprKind::Float(*n), ty)
            }
            ExprKind::Byte(b) => (TypedExprKind::Int(*b as i128), Ty::U8),
            ExprKind::Bool(b) => (TypedExprKind::Bool(*b), Ty::BOOL),
            ExprKind::StringLiteral(text) => (TypedExprKind::Str(text.clone()), Ty::STR),
            ExprKind::Var(_) | ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::Unary(UnaryOp::Deref, _) => {
                return self.read(e, hint);
            }
            ExprKind::Unary(op @ (UnaryOp::Ref | UnaryOp::RefMut), x) => {
                return self.borrow(x, *op == UnaryOp::RefMut, e.span);
            }
            ExprKind::Unary(op, x) => {
                if let (UnaryOp::Neg, ExprKind::Int(n)) = (op, &x.kind) {
                    return self.int(-(*n as i128), hint, e.span);
                }
                let x = self.expr(x, hint)?;
                let ty = x.ty;
                let fine = match op {
                    UnaryOp::Neg => ty.is_numeric() && !ty.is_unsigned(),
                    _ => ty.is_int() || ty == Ty::BOOL,
                };
                if !fine {
                    return err(e.span, format!("this operator does not work on {}", self.globals.show(ty)));
                }
                (TypedExprKind::Unary(*op, Box::new(x)), ty)
            }
            ExprKind::Binary(op, l, r) => {
                use BinaryOp::*;
                let compares = matches!(op, Eq | Ne | Lt | Le | Gt | Ge);
                if let (Eq | Ne, Some(same)) = (op, self.same_text(*op, l, r, e.span)?) {
                    return Ok(same);
                }
                let (l, r) = self.operands(l, r, if compares { None } else { hint })?;
                let ty = l.ty;
                if ty != r.ty {
                    let (a, b) = (self.globals.show(ty), self.globals.show(r.ty));
                    return err(e.span, format!("both sides must have the same type, but they are {a} and {b}"));
                }
                if !works_on(*op, ty) {
                    return err(e.span, format!("this operator does not work on {}", self.globals.show(ty)));
                }
                self.facts.uses_math |= *op == Rem && ty.is_float();
                (TypedExprKind::Binary(*op, Box::new(l), Box::new(r)), if compares { Ty::BOOL } else { ty })
            }
            ExprKind::Cast(x, target) => {
                let to = self.globals.resolve(target)?;
                if let Some(id) = self.function_name(x) {
                    self.address_of(id, to, e.span)?;
                    return Ok(TypedExpr { kind: TypedExprKind::Function(id), ty: to, span: e.span });
                }
                let x = self.expr(x, Some(to).filter(|ty| ty.is_int()))?;
                let counts = x.ty == Ty::BOOL || x.ty.is_enum();
                if !to.is_numeric() || !(x.ty.is_numeric() || counts && to.is_int()) {
                    let (from, to) = (self.globals.show(x.ty), self.globals.show(to));
                    return err(e.span, format!("cannot convert {from} to {to}"));
                }
                self.facts.uses_math |= x.ty.is_float() && is_slow_cast(x.ty, to);
                (TypedExprKind::Cast(Box::new(x)), to)
            }
            ExprKind::Call(name, args) if let Some(want) = printer(name.text) => {
                if args.is_empty() {
                    return err(e.span, format!("`{}` needs at least one value", name.text));
                }
                if want.is_some() && args.len() > 1 {
                    return err(e.span, format!("`{}` takes 1 argument(s), not {}", name.text, args.len()));
                }
                if self.in_simd() {
                    return err(e.span, "`print` cannot run inside a `simd for`");
                }
                if self.comptime {
                    return err(e.span, "`print` cannot run at compile time");
                }
                self.facts.not_vectorizable = true;
                (TypedExprKind::Print(self.printed(args, want)?), Ty::value(Base::Nothing))
            }
            ExprKind::Call(name, args) if name.text == PRINT_TO => {
                let (to, values) = match &args[..] {
                    [to, values @ ..] if !values.is_empty() => (to, values),
                    _ => return err(e.span, "`print_to` needs a `soa[u8]` to write to, and at least one value"),
                };
                if self.in_simd() || self.in_gpu() || self.comptime {
                    let place = if self.comptime { "at compile time" } else { "inside a `simd for` or `gpu for`" };
                    return err(e.span, format!("`print_to` cannot run {place}"));
                }
                self.facts.not_vectorizable = true;
                self.facts.needs_cpu = true;
                let loans = self.loans.len();
                let to = self.expr(to, None)?;
                if to.ty.by != By::Mut || !self.globals.is_bytes(to.ty) {
                    let ty = self.globals.show(to.ty);
                    return err(to.span, format!("`print_to` needs a `&mut soa[u8]`, not {ty}"));
                }
                let values = self.printed(values, None)?;
                self.loans.truncate(loans);
                (TypedExprKind::PrintTo(Box::new(to), values), Ty::USIZE)
            }
            ExprKind::Call(name, args) => match Math::from_name(name.text) {
                Some(function) => return self.math(function, *name, args, hint, e.span),
                None => {
                    let builtin = Builtin::from_name(name.text);
                    let Some((builtin, count)) = builtin.filter(|_| !self.globals.function_ids.contains_key(name.text))
                    else {
                        return self.call(*name, args, e.span, Stored::Nowhere);
                    };
                    if builtin == Builtin::ReadFile {
                        return err(e.span, "`read_file` gives a `soa`, which only a `let` can store");
                    }
                    return self.builtin(builtin, count, *name, args, e.span);
                }
            },
            ExprKind::Struct(name, values) => {
                let Some(&id) = self.globals.struct_ids.get(name.text) else {
                    return err(name.span, format!("unknown struct `{}`", name.text));
                };
                no_duplicates(values.iter().map(|(name, _)| *name), "field")?;
                let ty = Ty::value(Base::Struct(id));
                let mut fields = Vec::new();
                for (name, value) in values {
                    let (field, ty) = self.field(ty, *name)?;
                    fields.push((field, self.expr_of(value, ty)?));
                }
                let missing = (0..self.globals.structs[id].fields.len()).find(|i| fields.iter().all(|(f, _)| f != i));
                if let Some(i) = missing {
                    let field = self.globals.structs[id].fields[i].name;
                    return err(e.span, format!("field `{field}` of `{}` is missing", name.text));
                }
                (TypedExprKind::Struct(fields), ty)
            }
            ExprKind::Comptime(block) => {
                let hide = |binding: &Binding| match binding {
                    Binding::Broken => Binding::Broken,
                    _ => Binding::Runtime,
                };
                let outside = self.scope.iter().map(|(name, binding)| (*name, hide(binding))).collect();
                let (ty, value) = self.globals.compute_block(block, hint, outside, e.span)?;
                if matches!(ty.base, Base::Soa { .. }) {
                    return err(e.span, "this block gives a `soa`, which only a `comptime let` can store");
                }
                return Ok(self.globals.literal(value, ty, e.span));
            }
            ExprKind::If(parts) => {
                let [cond, then, otherwise] = &**parts;
                let cond = self.expr_of(cond, Ty::BOOL)?;
                let (then, otherwise) = self.operands(then, otherwise, hint)?;
                let ty = then.ty;
                if ty != otherwise.ty {
                    let (a, b) = (self.globals.show(ty), self.globals.show(otherwise.ty));
                    return err(e.span, format!("both branches must have the same type, but they are {a} and {b}"));
                }
                if ty.by != By::Value || ty.base == Base::Nothing {
                    let ty = self.globals.show(ty);
                    let what = "only numbers, `bool`s, `str`s, enums and structs";
                    return err(e.span, format!("an `if` cannot give {ty}, {what}"));
                }
                (TypedExprKind::If(Box::new([cond, then, otherwise])), ty)
            }
            ExprKind::Match(value, arms) => return self.match_value(value, arms, hint, e.span),
            ExprKind::Soa { .. } | ExprKind::List(_) => {
                return err(e.span, "a new `soa` must be stored directly in a `let`");
            }
            ExprKind::Slice(..) => return err(e.span, "a part of a `soa` can only be borrowed; write `&` before it"),
        };
        Ok(TypedExpr { kind, ty, span: e.span })
    }

    /// Like `expr`, but borrows by itself if `e` is the name of a `soa` of bytes. Only for what just looks at them.
    fn view(&mut self, e: &Expr<'src>) -> Result<TypedExpr> {
        if let ExprKind::Var(name) = e.kind
            && self.is_variable(name)
        {
            let ty = self.place(e)?.place.ty;
            let shared = Ty { by: By::Shared, ..ty };
            if self.globals.is_bytes(shared) {
                return if ty.is_soa() { self.borrow(e, false, e.span) } else { self.expr(e, Some(shared)) };
            }
        }
        self.expr(e, None)
    }

    /// `l == r` or `l != r` if at least one side is a `soa` of bytes and the other one is that or a `str`.
    fn same_text(&mut self, op: BinaryOp, l: &Expr<'src>, r: &Expr<'src>, span: Span) -> Result<Option<TypedExpr>> {
        // Everything else is checked only once.
        let mut is_bytes = |e: &Expr<'src>| -> Result<bool> {
            let e = if let ExprKind::Unary(UnaryOp::Ref | UnaryOp::RefMut, x) = &e.kind { x } else { e };
            match &e.kind {
                ExprKind::Slice(..) => Ok(true),
                ExprKind::Var(name) if self.is_variable(name) => {
                    let ty = self.place(e)?.place.ty;
                    Ok(self.globals.is_bytes(Ty { by: By::Shared, ..ty }))
                }
                _ => Ok(false),
            }
        };
        if !is_bytes(l)? && !is_bytes(r)? {
            return Ok(None);
        }
        self.compares_text(span)?;
        let loans = self.loans.len();
        let (l, r) = (self.view(l)?, self.view(r)?);
        self.loans.truncate(loans);
        let want = borrowed(self.globals.bytes(false), false);
        let (l, r) = (self.globals.convert(l, want)?, self.globals.convert(r, want)?);
        let kind = TypedExprKind::Binary(op, Box::new(l), Box::new(r));
        Ok(Some(TypedExpr { kind, ty: Ty::BOOL, span }))
    }

    fn compares_text(&mut self, span: Span) -> Result<()> {
        if self.in_simd() || self.in_gpu() {
            return err(span, "text cannot be compared inside a `simd for` or `gpu for`");
        }
        self.facts.not_vectorizable = true;
        self.facts.needs_cpu = true;
        Ok(())
    }

    /// Something that the program does with text.
    fn on_text(&mut self, builtin: Builtin, args: Vec<TypedExpr>, ty: Ty, span: Span) -> Result<TypedExpr> {
        if self.in_simd() {
            return err(span, "inside a `simd for`, this needs the bytes, borrowed before the loop: `&text[..]`");
        }
        self.facts.not_vectorizable = true;
        Ok(TypedExpr { kind: TypedExprKind::Builtin(builtin, args), ty, span })
    }

    /// Calls something like `push`, which takes `count` arguments.
    fn builtin(
        &mut self,
        builtin: Builtin,
        count: usize,
        name: Name<'src>,
        args: &[Expr<'src>],
        span: Span,
    ) -> Result<TypedExpr> {
        use Builtin::*;
        let name = name.text;
        if args.len() != count {
            return err(span, format!("`{name}` takes {count} argument(s), not {}", args.len()));
        }
        let changes = matches!(builtin, Push | Pop | Resize | Append);
        if self.in_simd() || self.in_gpu() || self.comptime && !changes {
            let place = if self.comptime { "at compile time" } else { "inside a `simd for` or `gpu for`" };
            return err(span, format!("`{name}` cannot run {place}"));
        }
        self.facts.not_vectorizable = true;
        self.facts.needs_cpu = true;
        let nothing = Ty::value(Base::Nothing);
        let text = borrowed(self.globals.bytes(false), false);
        let loans = self.loans.len();
        let (args, ty) = match builtin {
            Push | Pop | Resize | Append => {
                let list = self.expr(&args[0], None)?;
                let Ty { base: Base::Soa { element, grows: true, .. }, by: By::Mut } = list.ty else {
                    let ty = self.globals.show(list.ty);
                    return err(list.span, format!("`{name}` needs a `&mut soa[...; ..]`, which can grow, not {ty}"));
                };
                let ty = self.globals.element_type(element);
                if builtin != Append {
                    // The program works out the value first, and does not touch the `soa` before that.
                    self.loans.truncate(loans);
                }
                let value = match builtin {
                    Pop => return Ok(TypedExpr { kind: TypedExprKind::Builtin(Pop, vec![list]), ty, span }),
                    Push => ty,
                    Resize => Ty::USIZE,
                    _ => borrowed(Base::Soa { element, len: None, grows: false }, false),
                };
                (vec![list, self.expr_of(&args[1], value)?], nothing)
            }
            ReadFile => (vec![self.expr_of(&args[0], text)?], Ty::value(self.globals.bytes(true))),
            WriteFile => (vec![self.expr_of(&args[0], text)?, self.expr_of(&args[1], text)?], nothing),
            FileExists => (vec![self.expr_of(&args[0], text)?], Ty::BOOL),
            ReadLine => (vec![self.expr_of(&args[0], borrowed(self.globals.bytes(true), true))?], Ty::BOOL),
            Argument => (vec![self.expr_of(&args[0], Ty::USIZE)?], Ty::STR),
            ArgumentCount => (Vec::new(), Ty::USIZE),
            Slice | Bytes | Length | Byte | Name => unreachable!("these have no name to call them by"),
        };
        self.loans.truncate(loans);
        Ok(TypedExpr { kind: TypedExprKind::Builtin(builtin, args), ty, span })
    }

    /// The function that a name stands for, unless there is a variable of that name.
    fn function_name(&self, e: &Expr<'src>) -> Option<FunctionId> {
        let ExprKind::Var(name) = e.kind else { return None };
        self.globals.function_ids.get(name).copied().filter(|_| !self.is_variable(name))
    }

    /// Whether `function as usize` works here, and C could call that function.
    fn address_of(&mut self, id: FunctionId, to: Ty, span: Span) -> Result<()> {
        let name = self.globals.program.functions[id].name.text;
        if to != Ty::USIZE {
            return err(span, format!("the address of a function is a `usize`, not {}", self.globals.show(to)));
        }
        if self.comptime || self.in_gpu() {
            let place = if self.comptime { "at compile time" } else { "inside a `gpu for`" };
            return err(span, format!("`{name}` has no address {place}"));
        }
        let signature = self.globals.signature(id)?;
        let number_or_borrow = |ty: &Ty| match ty.by {
            By::Value => ty.is_numeric(),
            _ => !matches!(ty.base, Base::Soa { .. }),
        };
        let external = self.globals.program.functions[id].external;
        let returns = signature.ret.is_numeric() || signature.ret.base == Base::Nothing;
        if !external && !(returns && signature.params.iter().all(number_or_borrow)) {
            let rule = "only functions that take numbers and borrows, but no `soa`, and return a number or nothing";
            return err(span, format!("C cannot call `{name}`: {rule}"));
        }
        self.facts.needs_cpu = true;
        self.facts.calls.push(id);
        Ok(())
    }

    /// The values for a `print`. All of them must have the type `want`, if there is one.
    fn printed(&mut self, args: &[Expr<'src>], want: Option<Ty>) -> Result<Vec<TypedExpr>> {
        let loans = self.loans.len();
        let mut values = Vec::new();
        for arg in args {
            let mut x = match want {
                Some(want) => self.expr_of(arg, want)?,
                None => self.view(arg)?,
            };
            let text = x.ty.is_enum() || self.globals.is_bytes(x.ty);
            if text && self.in_gpu() {
                return err(x.span, format!("this prints text, {NO_STR_ON_GPU}"));
            }
            if !x.ty.is_scalar() && x.ty != Ty::STR && !text {
                let ty = self.globals.show(x.ty);
                return err(x.span, format!("`print` needs numbers, `bool`s, enums or text, not {ty}"));
            }
            if x.ty.is_enum() {
                self.facts.uses_str = true;
                let span = x.span;
                x = TypedExpr { kind: TypedExprKind::Builtin(Builtin::Name, vec![x]), ty: Ty::STR, span };
            }
            values.push(x);
        }
        self.loans.truncate(loans);
        Ok(values)
    }

    fn int(&self, n: i128, hint: Option<Ty>, span: Span) -> Result<TypedExpr> {
        if let Some(ty) = hint.filter(|ty| ty.is_float()) {
            return err(span, format!("expected {}, found an integer; write `{n}.0`", self.globals.show(ty)));
        }
        let ty = hint.filter(|ty| ty.is_int()).unwrap_or(Ty::value(Base::I32));
        let fits = match ty.base {
            Base::U8 => u8::try_from(n).is_ok(),
            Base::I32 => i32::try_from(n).is_ok(),
            Base::I64 => i64::try_from(n).is_ok(),
            _ => u64::try_from(n).is_ok(),
        };
        if !fits {
            return err(span, format!("`{n}` does not fit in {}", self.globals.show(ty)));
        }
        Ok(TypedExpr { kind: TypedExprKind::Int(n), ty, span })
    }

    /// Checks both sides, letting a literal on either side take the type of the other.
    fn operands(&mut self, l: &Expr<'src>, r: &Expr<'src>, hint: Option<Ty>) -> Result<(TypedExpr, TypedExpr)> {
        if !is_literal(r) && is_literal(l) {
            let r = self.expr(r, hint)?;
            Ok((self.expr(l, Some(r.ty))?, r))
        } else {
            let l = self.expr(l, hint)?;
            let r = self.expr(r, Some(l.ty))?;
            Ok((l, r))
        }
    }

    fn read(&mut self, e: &Expr<'src>, hint: Option<Ty>) -> Result<TypedExpr> {
        if let Some(variant) = self.variant(e)? {
            return Ok(variant);
        }
        if let ExprKind::Field(base, Name { text: "len", .. }) = &e.kind
            && let Some(text) = self.text(base)?
        {
            return self.on_text(Builtin::Length, vec![text], Ty::USIZE, e.span);
        }
        if let ExprKind::Index(base, index) = &e.kind
            && let Some(text) = self.text(base)?
        {
            let index = self.expr_of(index, Ty::USIZE)?;
            return self.on_text(Builtin::Byte, vec![text, index], Ty::U8, e.span);
        }
        if !is_place(e) {
            let ExprKind::Field(base, name) = &e.kind else {
                return err(e.span, "only a variable can be indexed or dereferenced");
            };
            let base = self.expr(base, None)?;
            let (field, ty) = self.field(base.ty, *name)?;
            return Ok(TypedExpr { kind: TypedExprKind::FieldOf(Box::new(base), field), ty, span: e.span });
        }
        if let ExprKind::Field(base, name) = &e.kind
            && name.text == "len"
        {
            let mut target = self.place(base)?;
            target.deref();
            if let Base::Soa { .. } = target.place.ty.base {
                // Otherwise it never changes, so reading it is fine even during a mutable borrow.
                if let Base::Soa { grows: true, .. } = target.place.ty.base {
                    self.require_free(target.owner, Access::Use, e.span)?;
                }
                return Ok(TypedExpr { kind: TypedExprKind::SoaLen(target.place), ty: Ty::USIZE, span: e.span });
            }
        }
        let target = self.place(e)?;
        let ty = target.place.ty;
        if ty.by != By::Value {
            // Using a borrow lends it on. Copying a `&mut` would create two of them.
            let mutable = ty.by == By::Mut && hint.is_none_or(|h| h.by != By::Shared);
            return self.borrow(e, mutable, e.span);
        }
        if matches!(ty.base, Base::Soa { .. }) {
            return err(e.span, "a `soa` is never copied; borrow it with `&` or `&mut`");
        }
        self.access(target.owner, Access::Use, Some(&target.place), e.span)?;
        let whole = target.place.path.iter().all(|step| matches!(step, Step::Field(_)));
        let load = TypedExpr { kind: TypedExprKind::Load(target.place), ty, span: e.span };
        // Entries of a table stay loads, so that each one does not cost a copy of the table here.
        if whole { self.fold(load, "this constant") } else { Ok(load) }
    }

    /// Replaces an expression by its value when that is known already.
    fn fold(&self, e: TypedExpr, what: &str) -> Result<TypedExpr> {
        let known = match &e.kind {
            TypedExprKind::Call(_, args) => args.iter().all(|arg| self.is_known(arg)),
            _ => self.is_known(&e),
        };
        // Compile-time code is run as a whole later on.
        if self.comptime || !known || e.ty.base == Base::Nothing {
            return Ok(e);
        }
        let (ty, span) = (e.ty, e.span);
        let value = self.globals.run(self.locals.clone(), vec![TypedStmt::Return(Some(e))], ty, what)?;
        Ok(self.globals.literal(value, ty, span))
    }

    /// Whether the value only depends on literals and `comptime let`s.
    fn is_known(&self, e: &TypedExpr) -> bool {
        match &e.kind {
            TypedExprKind::Int(_) | TypedExprKind::Float(_) | TypedExprKind::Bool(_) | TypedExprKind::Str(_) => true,
            TypedExprKind::Load(place) | TypedExprKind::Borrow(place) | TypedExprKind::SoaLen(place) => {
                self.locals[place.root].constant.is_some()
                    && place.path.iter().all(|step| match step {
                        Step::Element(index) | Step::Column { index, .. } => self.is_known(index),
                        Step::Deref | Step::Field(_) => true,
                    })
            }
            TypedExprKind::Unary(_, x) | TypedExprKind::Cast(x) | TypedExprKind::FieldOf(x, _) => self.is_known(x),
            TypedExprKind::Binary(_, l, r) => self.is_known(l) && self.is_known(r),
            TypedExprKind::Math(_, args) => args.iter().all(|arg| self.is_known(arg)),
            TypedExprKind::Struct(fields) => fields.iter().all(|(_, value)| self.is_known(value)),
            TypedExprKind::If(parts) => parts.iter().all(|part| self.is_known(part)),
            // Calls that are known have been replaced already.
            TypedExprKind::Call(..)
            | TypedExprKind::Builtin(..)
            | TypedExprKind::With(..)
            | TypedExprKind::Function(_)
            | TypedExprKind::Print(_)
            | TypedExprKind::PrintTo(..)
            | TypedExprKind::Soa(_) => false,
        }
    }

    fn math(
        &mut self,
        function: Math,
        name: Name<'src>,
        args: &[Expr<'src>],
        hint: Option<Ty>,
        span: Span,
    ) -> Result<TypedExpr> {
        let count = function.arguments();
        if args.len() != count {
            return err(span, format!("`{}` takes {count} argument(s), not {}", name.text, args.len()));
        }
        // Literals take the type of the first argument that has one of its own.
        let first = args.iter().position(|arg| !is_literal(arg)).unwrap_or(0);
        let typed = self.expr(&args[first], hint)?;
        let ty = typed.ty;
        if !(ty.is_float() || function.takes_integers() && ty.is_int()) {
            let kind = if function.takes_integers() { "a number" } else { "`f32` or `f64`" };
            return err(args[first].span, format!("`{}` needs {kind}, not {}", name.text, self.globals.show(ty)));
        }
        let others = args.iter().enumerate().filter(|(i, _)| *i != first);
        let mut operands = others.map(|(_, arg)| self.expr_of(arg, ty)).collect::<Result<Vec<_>>>()?;
        operands.insert(first, typed);
        self.facts.uses_math |= function.is_slow(&operands);
        Ok(TypedExpr { kind: TypedExprKind::Math(function, operands), ty, span })
    }

    fn call(&mut self, name: Name<'src>, args: &[Expr<'src>], span: Span, stored: Stored) -> Result<TypedExpr> {
        let Some(&id) = self.globals.function_ids.get(name.text) else {
            return err(name.span, format!("unknown function `{}`", name.text));
        };
        let signature = self.globals.signature(id)?;
        let Signature { params, ret } = &*signature;
        if self.comptime && !self.globals.program.functions[id].comptime {
            return err(name.span, format!("`{}` is not a `comptime fn`, so it cannot run at compile time", name.text));
        }
        if let Base::Soa { grows, .. } = ret.base
            && !(stored == Stored::Constant || stored == Stored::Let && grows)
        {
            let what = if grows { "`let`" } else { "`comptime let`" };
            return err(span, format!("`{}` returns a `soa`, which only a {what} can store", name.text));
        }
        if args.len() != params.len() {
            return err(span, format!("`{}` takes {} argument(s), not {}", name.text, params.len(), args.len()));
        }
        // Borrows pile up from argument to argument, which is what catches `f(&mut a, &mut a)`.
        let loans = self.loans.len();
        let args = args.iter().zip(params).map(|(arg, &ty)| self.expr_of(arg, ty)).collect::<Result<Vec<_>>>()?;
        let parts = args.iter().filter(|arg| self.is_part(arg)).map(|arg| (id, arg.span));
        self.facts.part_calls.extend(parts.collect::<Vec<_>>());
        self.loans.truncate(loans);
        let mut call = TypedExpr { kind: TypedExprKind::Call(id, args), ty: *ret, span };
        if self.globals.program.functions[id].comptime && !ret.is_soa() {
            call = self.fold(call, &format!("`{}`", name.text))?;
        }
        if let TypedExprKind::Call(..) = call.kind {
            self.facts.calls.push(id);
            if self.in_simd() {
                self.facts.simd_calls.push((id, name.span));
            }
            if self.in_gpu() {
                self.facts.gpu_calls.push((id, name.span));
            }
        }
        Ok(call)
    }
}

/// Whether an operator can have values of this type on both sides.
fn works_on(op: BinaryOp, ty: Ty) -> bool {
    use BinaryOp::*;
    match op {
        Add | Sub | Mul | Div | Rem | Lt | Le | Gt | Ge => ty.is_numeric(),
        Eq | Ne => ty.is_scalar() || ty == Ty::STR,
        And | Or => ty == Ty::BOOL,
        BitAnd | BitOr | BitXor => ty.is_int() || ty == Ty::BOOL,
        Shl | Shr => ty.is_int(),
    }
}

/// Whether `value` is in one of the ranges, each given by its first and last value.
fn is_one_of(value: &TypedExpr, ranges: Vec<[TypedExpr; 2]>) -> TypedExpr {
    let binary = |op, l: TypedExpr, r: TypedExpr| {
        let span = r.span;
        TypedExpr { kind: TypedExprKind::Binary(op, Box::new(l), Box::new(r)), ty: Ty::BOOL, span }
    };
    let tests = ranges.into_iter().map(|[first, last]| match (&first.kind, &last.kind) {
        (TypedExprKind::Int(a), TypedExprKind::Int(b)) if a != b => {
            let above = binary(BinaryOp::Ge, value.clone(), first);
            binary(BinaryOp::And, above, binary(BinaryOp::Le, value.clone(), last))
        }
        _ => binary(BinaryOp::Eq, value.clone(), first),
    });
    tests.reduce(|a, b| binary(BinaryOp::Or, a, b)).expect("every case has a pattern")
}

/// `i` for `soa[i]` or `soa[i].x`, when `i` is just a variable.
fn plain_index(place: &Place) -> Option<LocalId> {
    match &element_index(place)?.kind {
        TypedExprKind::Load(at) if at.path.is_empty() => Some(at.root),
        _ => None,
    }
}

/// Whether this is the variable `index`, possibly converted to another type of integer.
fn is_index(e: &TypedExpr, index: LocalId) -> bool {
    match &e.kind {
        TypedExprKind::Load(place) => place.path.is_empty() && place.root == index,
        TypedExprKind::Cast(x) => is_index(x, index),
        _ => false,
    }
}

/// Whether two indexes divide a `soa` up in the same way: into rows of the same length, or not into rows.
fn same_row(a: Option<&TypedExpr>, b: Option<&TypedExpr>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => same(a, b),
        _ => a.is_none() && b.is_none(),
    }
}

/// Whether the expression names memory: a variable, or a field, element or target of one.
fn is_place(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(_) => true,
        ExprKind::Field(x, _) | ExprKind::Index(x, _) | ExprKind::Unary(UnaryOp::Deref, x) => is_place(x),
        _ => false,
    }
}

fn is_literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) | ExprKind::Float(_) => true,
        ExprKind::Unary(UnaryOp::Neg | UnaryOp::Not, x) => is_literal(x),
        // Right side first: in a long `a + b + c + ...` it is the short one.
        ExprKind::Binary(_, l, r) => is_literal(r) && is_literal(l),
        ExprKind::If(parts) => parts[1..].iter().all(is_literal),
        ExprKind::Match(_, arms) => arms.iter().all(|arm| is_literal(&arm.then)),
        _ => false,
    }
}

fn always_returns(body: &[TypedStmt]) -> bool {
    body.iter().any(|s| match s {
        TypedStmt::Return(_) => true,
        TypedStmt::If { then, otherwise, .. } => always_returns(then) && always_returns(otherwise),
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARTICLE: &str = "struct Particle { x: f32, y: f32, vx: f32, vy: f32 }\n";

    fn run<T>(src: &str, then: impl Fn(std::result::Result<TypedModule, Vec<Diagnostic>>) -> T) -> T {
        let program = crate::parser::parse(&crate::lexer::lex(src).unwrap()).unwrap_or_else(|e| panic!("{e:?}"));
        then(check(&program))
    }

    /// Error messages, each with the source text it points at.
    fn errors(src: &str) -> Vec<(String, String)> {
        run(src, |result| {
            let errors = result.err().unwrap_or_default();
            errors.into_iter().map(|e| (e.message, src[e.span.start..e.span.end].to_string())).collect()
        })
    }

    #[track_caller]
    fn accepts(src: &str) {
        assert_eq!(errors(&format!("{PARTICLE}{src}")), [], "{src}");
    }

    /// Exactly one error, containing `message` and pointing at `at`.
    #[track_caller]
    fn rejects(src: &str, message: &str, at: &str) {
        let found = errors(&format!("{PARTICLE}{src}"));
        assert!(matches!(&found[..], [(m, a)] if m.contains(message) && a == at), "{src}\n{found:#?}");
    }

    /// The same, for statements in a function with some variables to use.
    #[track_caller]
    fn body_rejects(stmts: &str, message: &str, at: &str) {
        rejects(&body(stmts), message, at);
    }

    #[track_caller]
    fn body_accepts(stmts: &str) {
        accepts(&body(stmts));
    }

    fn body(stmts: &str) -> String {
        format!(
            "fn two(a: &mut i32, b: &mut i32) {{}} fn mixed(a: &mut i32, b: &i32) {{}} fn read(a: &i32, b: &i32) {{}}
             fn value(a: &mut i32, b: i32) -> i32 {{ return b; }} fn half(x: f32) -> f32 {{ return x * 0.5; }}
             fn all(ps: &mut soa[Particle]) {{}} fn view(ps: &soa[Particle]) {{}}
             fn test(ps: &mut soa[Particle], ro: &soa[Particle], n: usize, f: f32) {{
                 let mut a = 1; let mut b = 2; let c = 3; let mut total: f32 = 0.0;
                 {stmts}
             }}"
        )
    }

    #[test]
    fn sample_program_lowers_to_columns_and_flags() {
        run(include_str!("../examples/particles.apx"), |result| {
            let module = result.unwrap();
            let [update, main] = &module.functions[..] else { panic!() };
            assert_eq!(
                update.params,
                [Param { noalias: true, readonly: false }, Param { noalias: false, readonly: false }]
            );
            assert!(!update.in_simd);

            let TypedStmt::For { index, end, body, simd: true, reductions, .. } = &update.body[1] else { panic!() };
            assert!(matches!(&end.kind, TypedExprKind::SoaLen(soa) if soa.root == 0));
            let [Reduction { local, op: BinaryOp::Add }] = reductions[..] else { panic!() };
            assert_eq!(update.locals[local].name, "total_energy");

            // p.x is column 0 of `particles`, at the loop's index.
            let TypedStmt::Assign { target, reduction: false, .. } = &body[0] else { panic!() };
            assert_eq!((target.root, target.ty), (0, Ty::value(Base::F32)));
            let [Step::Deref, Step::Column { field: 0, index: at }] = &target.path[..] else { panic!() };
            assert!(matches!(&at.kind, TypedExprKind::Load(place) if place.root == *index));
            assert!(matches!(&body[2], TypedStmt::Assign { target, reduction: true, .. } if target.root == local));

            // The borrow drops the length from its type, but the place keeps it.
            let TypedStmt::Let { value, .. } = &main.body[1] else { panic!() };
            let TypedExprKind::Call(0, args) = &value.kind else { panic!() };
            let TypedExprKind::Borrow(swarm) = &args[0].kind else { panic!() };
            assert_eq!(swarm.ty.base, Base::Soa { element: 0, len: Some(100000), grows: false });
            assert_eq!(args[0].ty, Ty { base: Base::Soa { element: 0, len: None, grows: false }, by: By::Mut });
            assert_eq!(args[1].ty, Ty::value(Base::F32));
        });
    }

    #[test]
    fn realistic_programs() {
        accepts(
            "fn main() -> i32 { let mut ps = soa[Particle; 2 * 512]; step(&mut ps, 0.01); return 0; }
             fn step(ps: &mut soa[Particle], dt: f32) {
                 for i in 0..ps.len {
                     let me = ps[i];
                     let mut ax: f32 = 0.0;
                     simd for q in &ps {
                         let dx = q.x - me.x;
                         if dx > 0.0 { ax += pull(dx); } else { ax -= pull(-dx); }
                     }
                     ps[i].vx += ax * dt;
                 }
             }
             fn pull(d: f32) -> f32 { return 1.0 / (d * d + 0.01); }",
        );
        accepts(
            "struct Cell { v: f64 }
             fn multiply(a: &soa[Cell], b: &soa[Cell], c: &mut soa[Cell], n: usize) {
                 for i in 0..n { for k in 0..n {
                     let aik = a[i * n + k].v;
                     simd for j in 0..n { c[i * n + j].v += aik * b[k * n + j].v; }
                 } }
             }",
        );
        accepts(
            "fn f(n: i32) -> i32 { if n < 2 { return n; } else { return f(n - 1) + g(); } } fn g() -> i32 { return 1; }",
        );
        accepts(
            "fn f(b: &mut Outer) { b.inner.p.x = 1.0; } struct Outer { inner: Inner } struct Inner { p: Particle }",
        );
    }

    #[test]
    fn declarations() {
        rejects("struct A { x: i32 } struct A { y: i32 }", "struct `A` is defined twice", "A");
        rejects("fn f() {} fn f() {}", "function `f` is defined twice", "f");
        rejects("struct A { x: i32, x: f32 }", "field `x` appears twice", "x");
        rejects("fn f(a: i32, a: i32) {}", "parameter `a` appears twice", "a");
        rejects("fn f(a: Nope) {}", "unknown type `Nope`", "Nope");
        rejects("struct A { p: &i32 }", "a struct field cannot be a borrow", "&i32");
        rejects("fn f(a: &i32) -> &i32 { return a; }", "a return value cannot be a borrow", "&i32");
        let cycle = errors("struct A { b: B } struct B { a: A } struct Fine { x: i32 }");
        assert_eq!(
            cycle.iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>(),
            ["struct `A` contains itself", "struct `B` contains itself"]
        );
        // One error per function, not one per file.
        assert_eq!(errors("fn f() { x; } fn g() { y; }").len(), 2);
    }

    #[test]
    fn extern_functions() {
        let with = |declaration: &str, main: &str| {
            format!("struct B {{ v: u8 }} extern {{ fn {declaration}; }} fn main() {{ {main} }}")
        };
        accepts(&with("f(a: i32, b: u8, c: f64, d: str, e: &Particle, f: &mut soa[B], g: &mut i32) -> usize", ""));
        accepts(&with("f(a: u8) -> i32", "let mut b = soa[B; 4]; parallel for x in &mut b { x.v = f(x.v) as u8; }"));
        for (declaration, message, at) in [
            ("f(p: Particle)", "can only borrow a struct", "Particle"),
            ("f(b: bool)", "use `i32`", "bool"),
            ("f(ps: &soa[Particle])", "can only take a `soa` with one field", "&soa[Particle]"),
            ("f() -> str", "can only return a number", "str"),
            ("f() -> bool", "can only return a number", "bool"),
        ] {
            rejects(&with(declaration, ""), message, at);
        }
        rejects("extern { fn main(); }", "cannot be an `extern` function", "main");
        rejects(&with("f(a: i32)", "f(1.5);"), "expected `i32`, found `f64`", "1.5");
        rejects(&with("f()", "comptime { f(); 1 };"), "cannot run at compile time", "f");
        // C only runs on the CPU, one call at a time, however deep it is hidden.
        let through = |kind: &str| {
            format!(
                "extern {{ fn c(x: i32) -> i32; }} struct N {{ n: i32 }} fn two(x: i32) -> i32 {{ return one(x); }}
                 fn one(x: i32) -> i32 {{ return c(x); }} fn f(ns: &mut soa[N]) {{ {kind} for n in ns {{ n.n = two(n.n); }} }}"
            )
        };
        accepts(&through("parallel"));
        rejects(&through("gpu"), "cannot run inside a `gpu for`: it needs files, an `extern` function", "two");
        rejects(&through("simd"), "only functions without borrows", "two");
    }

    #[test]
    fn functions_for_c() {
        let with = |declaration: &str, main: &str| {
            format!("extern {{ fn c(f: usize); }} {declaration} fn main() {{ {main} }}")
        };
        let fine = "fn f(a: &Particle, b: &mut i32, c: u8, d: f64) -> i64 { return 1; }";
        accepts(&with(
            fine,
            "c(f as usize); c(main as usize); c(c as usize); parallel for i in 0..9 { c(f as usize); }",
        ));
        accepts(&with("fn f() { }", "let f = 1; let x = f as usize;"));
        for f in
            ["fn f(a: &soa[Particle]) { }", "fn f(a: str) { }", "fn f(a: bool) { }", "fn f() -> bool { return true; }"]
        {
            rejects(&with(f, "c(f as usize);"), "C cannot call `f`: only functions that take", "f as usize");
        }
        rejects(&with("fn f() { }", "c(f as i64);"), "the address of a function is a `usize`, not `i64`", "f as i64");
        rejects(&with("fn f() { }", "gpu for i in 0..9 { let x = f as usize; }"), "inside a `gpu for`", "f as usize");
        rejects(&with("fn f() { } fn g() { c(f as usize); }", "gpu for i in 0..9 { g(); }"), "cannot run inside", "g");
        rejects("fn f() { } comptime let F: usize = f as usize;", "`f` has no address at compile time", "f as usize");
    }

    #[test]
    fn rows_in_parallel_loops() {
        let each = |stmts: &str| format!("let w = ro.len; let h: i32 = 9; {stmts}");
        for stmts in [
            "parallel for y in 0..n { for x in 0..w { ps[y * w + x].x = ps[w * y].x + ro[x].x; } }",
            "gpu for y in 0..n { let row = y * 3; let mut at = row + 1; ps[at].x = 1.0; at += 1; ps[at].x += ps[row].x; }",
            "parallel for y in 0..h { for x in y..h { ps[(y * h + x) as usize].x = 1.0; } }",
            "parallel for y in 0..n { simd for x in 0..w { ps[y * w + x] = ro[x]; } }",
            "parallel for y in 1..n { ps[y * (w + 2) - 1].x = 1.0; total += ps[y * (w + 2)].x; }",
        ] {
            body_accepts(&each(stmts));
        }
        let two = "could write to `ps` from two threads at once";
        for (stmts, message, at) in [
            ("parallel for y in 0..n { ps[y + w].x = 1.0; }", two, "ps[y + w].x"),
            ("parallel simd for y in 0..n { ps[y * w].x = 1.0; }", two, "ps[y * w].x"),
            // The length of a row must be the same for all threads, and for all lines.
            ("parallel for y in 0..n { let k = y + 1; ps[y * k].x = 1.0; }", two, "ps[y * k].x"),
            ("parallel for y in 0..n { ps[y * ro[y].x as usize].x = 1.0; }", two, "ps[y * ro[y].x as usize].x"),
            ("parallel for y in 0..n { ps[y * w].x = 1.0; ps[y * n].x = 1.0; }", "in a different way", "ps[y * n].x"),
            ("parallel for y in 0..n { ps[y].x = 1.0; ps[y * w].x = 1.0; }", "in a different way", "ps[y * w].x"),
            (
                "parallel for y in 0..n { ps[y * w].x = ps[y * n].x; }",
                "only use the row that it writes to",
                "ps[y * n].x",
            ),
            ("parallel for y in 0..n { ps[y * w].x = ps[y].x; }", "only use the row that it writes to", "ps[y].x"),
            ("parallel for y in 0..n { let p = ps[0]; ps[y * w].x = p.x; }", "only use the row", "ps[0]"),
            ("simd for y in 0..n { for x in 0..w { ps[y * w + x].x = 1.0; } }", "from two lanes", "ps[y * w + x].x"),
        ] {
            body_rejects(&each(stmts), message, at);
        }
    }

    #[test]
    fn if_as_a_value() {
        body_accepts("let x = if f > 0.5 { 1 } else if a == b { c } else { value(&mut a, 2) }; a = x;");
        body_accepts("let x: f32 = if a == 1 { 0.5 } else { f }; let p = if a == 1 { ps[0] } else { ps[1] };");
        body_accepts("simd for p in ps { p.x = if p.x < 0.0 { -p.x } else { half(p.x) }; }");
        body_rejects("let x = if a { 1 } else { 2 };", "expected `bool`", "a");
        body_rejects(
            "let x = if a == 1 { b } else { f };",
            "both branches must have the same type",
            "if a == 1 { b } else { f }",
        );
        body_rejects("let r = if a == 1 { &b } else { &c };", "cannot give", "if a == 1 { &b } else { &c }");
    }

    #[test]
    fn bytes() {
        body_accepts("let x: u8 = 255; let y = (x + 1) as i32 + 'a'; a = y;".replace("'a'", "97").as_str());
        body_rejects("let x: u8 = 256;", "256", "256");
        body_rejects("let x: u8 = 1; let y = -x;", "u8", "-x");
        body_rejects("let x: u8 = 1; let y = x + c;", "u8", "x + c");
        body_rejects("let x: u8 = 9; for i in 0..x { }", "a range cannot count in `u8`", "0..x");
    }

    #[test]
    fn print_to_memory() {
        let with = |stmts: &str| {
            format!(
                "struct B {{ v: u8 }} fn g(ps: &mut soa[Particle], ro: &soa[B]) {{ let mut t = soa[B; 9]; {stmts} }}"
            )
        };
        accepts(&with("let n = print_to(&mut t, 1, 2.5, true, \"text\"); let m: usize = n;"));
        accepts(&with("parallel for i in 0..9 { let mut own = soa[B; 9]; print_to(&mut own, i); }"));
        rejects(&with("print_to(&mut t);"), "at least one value", "print_to(&mut t)");
        rejects(&with("print_to(ps, 1);"), "needs a `&mut soa[u8]`", "ps");
        rejects(&with("print_to(ro, 1);"), "needs a `&mut soa[u8]`", "ro");
        rejects(&with("print_to(&mut t, ps[0]);"), "needs numbers", "ps[0]");
        rejects(
            &with("gpu for p in ps { let mut own = soa[B; 9]; print_to(&mut own, p.x); }"),
            "cannot run inside",
            "print_to(&mut own, p.x)",
        );
    }

    #[test]
    fn soa_types() {
        body_accepts(
            "let s = soa[Particle; n]; let t = soa[Particle; ro.len * 2 + 1]; let m = c; let u = soa[Particle; m as usize];",
        );
        body_rejects("let s = soa[Particle; c];", "`usize`", "c");
        body_rejects(
            "parallel for i in 0..n { let s = soa[Particle; i]; } gpu for p in ps { let s = soa[Particle; n]; }",
            "must be a constant",
            "n",
        );
        rejects(
            "fn f(a: &soa[&f32]) {}",
            "a `soa` holds numbers, `bool`s, enums or structs of those, not `&f32`",
            "&f32",
        );
        rejects("struct A { p: Particle } fn f(a: &soa[A]) {}", "`A.p` is `Particle`", "A");
        rejects("fn f(a: soa[Particle; 4]) {}", "must be borrowed", "soa[Particle; 4]");
        for (len, message) in [
            ("0", "from 1 to 2^48"),
            ("2 - 5", "not -3"),
            ("1 << 63", "from 1 to 2^48"),
            ("1.5", "constant integer"),
            ("1 / 0", "cannot be computed"),
        ] {
            body_rejects(&format!("let s = soa[Particle; {len}];"), message, len);
        }
        body_accepts("let s: soa[Particle; 8] = soa[Particle; (1 << 4) / 2]; view(&s);");
        body_rejects("let s: soa[Particle; 4] = soa[Particle; 5];", "found `soa[Particle; 5]`", "soa[Particle; 5]");
        body_rejects("let s: soa[Particle] = soa[Particle; 5];", "needs a length", "soa[Particle]");
        body_rejects("let s = soa[Particle; 5]; let t = s;", "never copied", "s");
        body_rejects("all(&mut soa[Particle; 5]);", "only a variable or a field can be borrowed", "soa[Particle; 5]");
        body_rejects("ps.x = 1.0;", "pick an element first", "x");
        body_rejects("ps.len = 1;", "can only be read", "len");
        body_rejects("let r = &ps[0];", "whole `soa` element cannot be borrowed", "ps[0]");
        body_rejects("ps[a].x = 1.0;", "expected `usize`, found `i32`", "a");
    }

    #[test]
    fn type_errors() {
        body_rejects("let x: f64 = f;", "expected `f64`, found `f32`; convert it with `as`", "f");
        body_rejects("let x: f32 = 1;", "write `1.0`", "1");
        body_rejects("let x = f * 2;", "write `2.0`", "2");
        body_rejects("let x: i32 = 2147483648;", "does not fit in `i32`", "2147483648");
        body_rejects("let x: usize = -1;", "`-1` does not fit in `usize`", "-1");
        body_rejects("let x: f32 = 1e300;", "does not fit in `f32`", "1e300");
        body_rejects("a + n;", "same type, but they are `i32` and `usize`", "a + n");
        body_rejects("true + false;", "does not work on `bool`", "true + false");
        body_rejects("f & f;", "does not work on `f32`", "f & f");
        body_rejects("-n;", "does not work on `usize`", "-n");
        body_rejects("if a { }", "expected `bool`, found `i32`", "a");
        body_rejects("while 1 { }", "expected `bool`, found `i32`", "1");
        body_rejects("a = true;", "expected `i32`, found `bool`", "true");
        body_rejects("a as bool;", "cannot convert `i32` to `bool`", "a as bool");
        body_rejects("true as f32;", "cannot convert `bool` to `f32`", "true as f32");
        body_rejects("half(1.0, 2.0);", "takes 1 argument(s), not 2", "half(1.0, 2.0)");
        body_rejects("half(a);", "expected `f32`, found `i32`", "a");
        body_rejects("nope();", "unknown function `nope`", "nope");
        body_rejects("sqrt(a);", "`sqrt` needs `f32` or `f64`, not `i32`", "a");
        body_rejects("sqrt(f, f);", "takes 1 argument(s), not 2", "sqrt(f, f)");
        body_accepts("let x: f32 = sqrt(2.0); let y: f64 = sqrt(2.0); simd for p in ps { p.x = sqrt(p.y); }");
        rejects("fn sqrt(x: f32) -> f32 { return x; }", "`sqrt` is built in", "sqrt");
        rejects("fn print(x: f32) { }", "`print` is built in", "print");
        rejects("fn max(x: f32) { }", "`max` is built in", "max");
        body_rejects("print(a, ps[0]);", "`print` needs numbers, `bool`s, enums or text, not `Particle`", "ps[0]");
        body_rejects("print();", "`print` needs at least one value", "print()");
        body_rejects("let x = print(a);", "returns nothing", "print(a)");
        body_accepts("print(a); print(f, n, true, 1.5); print_f32(f); print_f32(1.0); print_f64(1.5); print_i64(-3);");
        body_rejects("print_i64(n);", "expected `i64`, found `usize`; convert it with `as`", "n");
        body_rejects("print_f64(1.0, 2.0);", "takes 1 argument(s), not 2", "print_f64(1.0, 2.0)");
        rejects("fn print_f32(x: f32) { }", "`print_f32` is built in", "print_f32");
        body_accepts(
            "let x: f32 = max(0.0, f); let y = min(n, 3); let z = abs(-a) + max(1, 2); let w = fma(2.0, f, 1.0) + f;",
        );
        body_accepts("let x: f64 = pow(2.0, 0.5) + sin(1.0) * cos(1.0) - exp(ln(2.0)) + floor(1.5) - ceil(1.5);");
        body_rejects("max(f, n);", "expected `f32`, found `usize`", "n");
        body_rejects("max(f);", "takes 2 argument(s), not 1", "max(f)");
        body_rejects("max(true, false);", "`max` needs a number, not `bool`", "true");
        body_rejects("floor(a);", "`floor` needs `f32` or `f64`, not `i32`", "a");
        // Checking an argument twice per level would take until the end of time here.
        body_accepts(&format!("let x = {}f{};", "sqrt(".repeat(60), ")".repeat(60)));
        rejects("fn main(a: i32) { }", "`main` must take no parameters", "main");
        rejects("fn main() -> f32 { return 1.0; }", "return `i32` or nothing", "main");
        body_rejects("nope;", "unknown variable `nope`", "nope");
        body_rejects("if true { let q = 1; } q;", "unknown variable `q`", "q");
        body_rejects("a.x;", "`i32` has no fields", "x");
        body_rejects("ps[0].z;", "struct `Particle` has no field `z`", "z");
        body_rejects("let x = view(ro);", "returns nothing", "view(ro)");
        body_rejects("for i in 0..f { }", "write `0.0`", "0");
        body_rejects("for i in a..n { }", "two integers of the same type", "a..n");
        body_rejects("for i in a { }", "a range or a `soa`, not `i32`", "a");
        body_rejects("break;", "only work inside a loop", "break;");
        rejects("struct P { a: i32, b: i32 } fn f() { P { a: 1 }; }", "field `b` of `P` is missing", "P { a: 1 }");
        rejects("struct P { a: i32 } fn f() { P { a: 1, a: 2 }; }", "field `a` appears twice", "a");
        body_accepts(
            "let x = -2147483648; let y = 5000000000 as i64; let z = 1 + 2 * n; let w = (a as f32) * f; let m = !0;",
        );
        body_accepts("for i in 0..10 { ps[i].x = 1 as f32; if i == 3 { break; } else { continue; } }");
    }

    #[test]
    fn returns() {
        rejects("fn f() -> i32 { return 1.0; }", "expected `i32`, found `f64`", "1.0");
        rejects("fn f() -> i32 { return; }", "must return `i32`", "return;");
        rejects("fn f() { return 1; }", "no return type", "1");
        rejects("fn f(c: bool) -> i32 { if c { return 1; } }", "can reach its end without a `return`", "f");
        rejects("fn f(c: bool) -> i32 { while c { return 1; } }", "can reach its end without a `return`", "f");
    }

    #[test]
    fn invalid_left_sides() {
        body_rejects("1 = 2;", "cannot assign to this", "1");
        body_rejects("a + b = 2;", "cannot assign to this", "a + b");
        body_rejects("half(f) += 2.0;", "cannot assign to this", "half(f)");
        body_rejects("let r = &mut a; r = &mut b;", "cannot be pointed at something else", "r");
        body_rejects("*a = 2;", "`*` needs a borrow, not `i32`", "*a");
        body_rejects("*ps = *ps;", "a whole `soa` cannot be assigned", "*ps");
        body_accepts("let r = &mut a; *r = 2; *r += *r;");
    }

    #[test]
    fn mutability() {
        body_rejects("c = 4;", "cannot change `c`: only `let mut`", "c");
        body_rejects("c += 4;", "cannot change `c`: only `let mut`", "c");
        body_rejects("f = 4.0;", "cannot change `f`: only `let mut`", "f");
        body_rejects("let r = &mut c;", "cannot change `c`: only `let mut`", "c");
        body_rejects("for i in 0..4 { i = 2; }", "cannot change `i`", "i");
        body_rejects("ro[0].x = 1.0;", "cannot change `ro`: it is an immutable `&` borrow", "ro[0].x");
        body_rejects("let r = &a; *r = 2;", "cannot change `r`: it is an immutable `&` borrow", "*r");
        body_rejects("for p in ro { p.x = 1.0; }", "cannot change `p`: it is an immutable `&` borrow", "p.x");
        body_rejects("for p in &ps { p.x = 1.0; }", "cannot change `p`: it is an immutable `&` borrow", "p.x");
        body_rejects("for p in &mut ro { }", "cannot change `ro`", "&mut ro");
        body_rejects("all(ro);", "expected `&mut soa[Particle]`, found `&soa[Particle]`", "ro");
        rejects("fn f(p: &Particle) { p.x = 1.0; }", "cannot change `p`: it is an immutable `&` borrow", "p.x");
        accepts("fn f(p: &mut Particle) { p.x = 1.0; let copy = *p; *p = copy; }");
    }

    #[test]
    fn aliasing() {
        body_rejects(
            "two(&mut a, &mut a);",
            "cannot borrow `a` as mutable: it is already mutably borrowed earlier in this call",
            "&mut a",
        );
        body_rejects("mixed(&mut a, &a);", "cannot borrow `a`: it is already mutably borrowed", "&a");
        body_rejects("value(&mut a, a);", "cannot use `a`: it is already mutably borrowed", "a");
        body_rejects("let r = &mut a; two(r, r);", "cannot borrow `r` as mutable", "r");
        body_rejects(
            "let r = &mut a; two(r, &mut a);",
            "cannot borrow `a` as mutable: it is already mutably borrowed by `r`",
            "&mut a",
        );
        body_rejects("let r = &mut a; let s = &a;", "cannot borrow `a`: it is already mutably borrowed by `r`", "&a");
        body_rejects(
            "let r = &a; let s = &mut a;",
            "cannot borrow `a` as mutable: it is already borrowed by `r`",
            "&mut a",
        );
        body_rejects("let r = &a; a = 2;", "cannot change `a`: it is already borrowed by `r`", "a");
        body_rejects("let r = &mut a; let x = a;", "cannot use `a`: it is already mutably borrowed by `r`", "a");
        body_rejects(
            "let r = &mut a; let s = r; *r = 1;",
            "cannot change `r`: it is already mutably borrowed by `s`",
            "*r",
        );
        // Different columns, but the rule is per variable.
        rejects(
            "fn g(a: &mut f32, b: &mut f32) {} fn f(p: &mut Particle) { g(&mut p.x, &mut p.y); }",
            "`p` as mutable",
            "&mut p.y",
        );
        body_rejects(
            "for p in ps { ps[0].x = 1.0; }",
            "cannot change `ps`: it is already mutably borrowed by `p`",
            "ps[0].x",
        );
        body_rejects("for p in ps { all(ps); }", "cannot borrow `ps` as mutable", "ps");
        body_rejects("for p in ps { for q in ps { } }", "it is already mutably borrowed by `p`", "ps");
        body_rejects("for p in &ps { ps[0].x = 1.0; }", "cannot change `ps`: it is already borrowed by `p`", "ps[0].x");

        body_accepts("two(&mut a, &mut b); read(&a, &a); mixed(&mut a, &b); a = value(&mut a, 1); value(&mut b, a);");
        body_accepts("let r = &a; let s = &a; let x = a + *r + *s;");
        body_accepts("if true { let r = &mut a; } else { let s = &mut a; }");
        body_accepts("if true { let r = &mut a; *r = 1; } a = 2; let r = &mut a; read(r, r);");
        body_accepts(
            "for p in &ps { for q in &ps { total += p.x * q.x; } } for p in ps { p.x = ps.len as f32; } all(ps); view(ps);",
        );
    }

    #[test]
    fn simd_loops() {
        let simd = |stmts: &str| format!("simd for p in ps {{ {stmts} }}");
        body_rejects(&simd("return;"), "`return` is not allowed inside a `simd for`", "return;");
        body_rejects(&simd("if p.x > 0.0 { break; }"), "`break` is not allowed", "break;");
        body_rejects(&simd("continue;"), "`continue` is not allowed", "continue;");
        body_rejects(&simd("print(p.x);"), "`print` cannot run inside", "print(p.x)");
        let only = "the only loop allowed is a single plain `for`";
        body_rejects(&simd("p.x = 1.0; for i in 0..4 { }"), only, "for i in 0..4 { }");
        body_rejects(&simd("while true { }"), only, "while true { }");
        body_rejects(&simd("simd for i in 0..4 { }"), only, "simd for i in 0..4 { }");
        body_rejects(&simd("parallel for i in 0..4 { }"), only, "parallel for i in 0..4 { }");
        body_rejects(&simd("let s = soa[Particle; 4];"), "cannot be created inside", "soa[Particle; 4]");

        body_rejects(&simd("total = p.x;"), "only with `+=`, `-=` or `*=`", "total");
        body_rejects(&simd("total /= p.x;"), "only with `+=`, `-=` or `*=`", "total");
        body_rejects(&simd("total += p.x; total *= 2.0;"), "cannot mix", "total");
        body_rejects(&simd("total += p.x; p.y = total;"), "can only be read after it", "total");
        body_rejects(&simd("p.y = total; total += p.x;"), "can only be read after it", "total");
        body_rejects(&simd("total += total * p.x;"), "can only be read after it", "total");
        body_rejects(&simd("let r = &mut total;"), "every lane would share it", "&mut total");
        body_rejects("let r = &mut total; simd for p in ps { *r += p.x; }", "cannot change `r` like this", "*r");
        body_rejects(
            "simd for q in ro { ps[0].x += q.x; }",
            "every lane of this `simd for` writes the same element",
            "ps[0].x",
        );
        body_rejects("for p in ps { simd for q in ro { p.x += q.x; } }", "writes the same element of `p`", "p.x");

        body_accepts(&simd(
            "let mut t = p.x; t = t * f; t /= 2.0; if t > 1.0 { p.x = half(t); } total -= t; total += 1.0;",
        ));
        body_accepts("simd for i in 0..n { ps[i].x = ro[i].x; a *= 2; } total = 1.0; total += 1.0;");
        body_accepts("for p in ps { total = p.x; if total > 1.0 { return; } }");
    }

    #[test]
    fn loops_inside_simd_loops() {
        let steps = |stmts: &str| format!("simd for p in ps {{ for i in 0..n {{ {stmts} }} }}");
        body_accepts(&steps("p.x += p.y * f; total += p.x; if i > 3 { a += 1; }"));
        body_accepts(&format!("parallel {}", steps("p.x = half(p.x) + i as f32; total += p.x;")));
        body_accepts("simd for i in 0..ps.len { for q in ro { ps[i].x += q.x - ro[i].y; } }");
        body_rejects(&steps("break;"), "`break` is not allowed inside a `simd for`", "break;");
        body_rejects(&steps("return;"), "`return` is not allowed inside a `simd for`", "return;");
        body_rejects(&steps("for j in 0..4 { }"), "the only loop allowed is a single plain `for`", "for j in 0..4 { }");
        body_rejects(&steps("total += p.x; p.y = total;"), "can only be read after it", "total");

        let equally = "all lanes must run this loop equally often";
        body_rejects("simd for i in 0..n { for j in 0..i { a += 1; } }", equally, "i");
        body_rejects("simd for i in 0..n { for j in i * 2..n { a += 1; } }", equally, "i");
        body_rejects("simd for p in ro { for j in 0..p.x as usize { a += 1; } }", equally, "p.x");
        body_rejects("simd for i in 0..n { for j in 0..ro[i].x as usize { a += 1; } }", equally, "i");
        body_accepts("simd for i in 0..n { for j in b..ro[0].x as i32 { a += 1; } }");

        // Batches finish one after the other, so a lane must not see what another one writes.
        let both = |stmts: &str| format!("simd for i in 0..n {{ for j in 0..n {{ {stmts} }} }}");
        body_rejects(&both("ps[i / 2].x += 1.0;"), "from two lanes at once: a lane may only write", "ps[i / 2].x");
        body_rejects(&both("ps[j].x += 1.0;"), "from two lanes at once", "ps[j].x");
        body_rejects(&both("ps[i].x = ps[j].x;"), "another lane could be changing this", "ps[j].x");
        let bound = "simd for i in 0..n { for j in 0..ps[0].x as usize { ps[i].x += 1.0; } }";
        body_rejects(bound, "another lane could be changing this", "ps[0].x");
        body_accepts(&both("ps[i].x += ps[i].y * ro[j].x;"));
    }

    #[test]
    fn parallel_loops() {
        let each = |stmts: &str| format!("parallel for i in 0..n {{ {stmts} }}");
        body_rejects(&each("return;"), "`return` is not allowed inside a `parallel for`", "return;");
        body_rejects(&each("while a > 1 { return; }"), "`return` is not allowed inside a `parallel for`", "return;");
        body_rejects(&each("if a > 1 { break; }"), "`break` is not allowed inside a `parallel for`", "break;");
        body_rejects(&each("parallel for j in 0..4 { }"), "inside another one", "parallel for j in 0..4 { }");
        body_accepts(&each("if i == 3 { continue; } while true { break; } print(i, ps.len);"));

        // Two threads must never touch the same memory when one of them writes it.
        let two = "from two threads at once";
        body_rejects(&each("ps[0].x = 1.0;"), two, "ps[0].x");
        body_rejects(&each("ps[i + 1].x = 1.0;"), two, "ps[i + 1].x");
        body_rejects(&each("ps[i / 2] = ro[i];"), two, "ps[i / 2]");
        body_rejects(&each("let j = i; ps[j].x = 1.0;"), two, "ps[j].x");
        body_rejects(&each("for j in 0..n { ps[j].x = 1.0; }"), two, "ps[j].x");
        body_rejects(&each("simd for j in 0..n { ps[j].x = 1.0; }"), two, "ps[j].x");
        let shared = "every thread would share it";
        body_rejects(&each("for p in ps { p.x = 1.0; }"), shared, "ps");
        body_rejects(&each("simd for p in ps { p.x = 1.0; }"), shared, "ps");
        body_rejects(&each("for p in &mut ps { }"), shared, "&mut ps");
        body_rejects(&each("all(ps);"), shared, "ps");
        body_rejects(&each("let r = &mut ps[i].x;"), shared, "&mut ps[i].x");
        body_rejects(&each("a += value(&mut b, 1);"), shared, "&mut b");
        let changing = "another thread could be changing this";
        body_rejects("parallel for i in 1..n { ps[i].x = ps[i - 1].x; }", changing, "ps[i - 1].x");
        body_rejects("parallel for i in 1..n { let before = ps[i - 1]; ps[i].x = 1.0; }", changing, "ps[i - 1]");
        body_rejects(&each("ps[i].x = 1.0; view(ps);"), changing, "ps");
        body_rejects(&each("for q in &ps { } ps[i].x = 1.0;"), changing, "&ps");
        body_accepts(&each("ps[i].x = ps[i].y + ro[0].x; let me = ps[i]; view(ro); let r = &ps[i].x;"));

        body_rejects(&each("total = 1.0;"), "inside a `parallel for`: from outside the loop, only a number", "total");
        body_rejects(&each("total += f; print(total);"), "split across threads in this `parallel for`", "total");
        body_rejects(&each("total += f; total *= f;"), "cannot mix", "total");
        body_rejects(&each("simd for q in ro { total += q.x; } b = 2;"), "cannot change `b` like this", "b");
        body_rejects("let r = &mut total; parallel for i in 0..n { *r += 1.0; }", "cannot change `r` like this", "*r");
        body_rejects(
            "parallel simd for p in ps { a = 1; }",
            "cannot change `a` like this inside a `parallel simd for`",
            "a",
        );
        body_rejects("parallel simd for p in ps { print(p.x); }", "cannot run inside a `simd for`", "print(p.x)");

        body_accepts("parallel for p in ps { p.x += f; total += p.x; while p.y > 2.0 { p.y -= 1.0; break; } }");
        body_accepts("parallel simd for p in ps { p.x = half(p.x); total += p.x; a -= 1; }");
        body_accepts(&each("let mut s: f32 = 0.0; simd for q in ro { s += q.x * ps[i].x; } ps[i].y = s; total += s;"));
        body_accepts(&each("simd for q in ro { total += q.x; }"));
        body_accepts(&each(
            "let mut own = soa[Particle; 4]; for p in own { p.x = 1.0; } all(&mut own); own[0].y = 2.0; let mut c = 1; c = 2;
             value(&mut c, 1);",
        ));
        rejects(
            "fn g(ps: &soa[Particle]) { parallel for p in ps { } } fn f() { simd for i in 0..4 { g(0); } }",
            "expected `&soa[Particle]`",
            "0",
        );
    }

    #[test]
    fn gpu_loops() {
        let each = |stmts: &str| format!("gpu for i in 0..n {{ {stmts} }}");
        // The same rules as for threads on the CPU.
        body_rejects(&each("return;"), "`return` is not allowed inside a `parallel for` or `gpu for`", "return;");
        body_rejects(&each("ps[0].x = 1.0;"), "from two threads at once", "ps[0].x");
        body_rejects(&each("ps[i].x = ps[n - 1].x;"), "since this `gpu for` writes to `ps`", "ps[n - 1].x");
        body_rejects("gpu simd for p in ps { a = 1; }", "cannot change `a` like this inside a `gpu simd for`", "a");
        body_rejects(&each("gpu for j in 0..4 { }"), "inside another one", "gpu for j in 0..4 { }");
        body_rejects("parallel for i in 0..n { gpu for j in 0..4 { } }", "inside another one", "gpu for j in 0..4 { }");
        rejects("comptime fn f() { gpu for i in 0..4 { } }", "cannot run at compile time", "gpu for i in 0..4 { }");

        // Everything else works there too.
        body_accepts(&each(
            "if i > 3 { continue; } let mut s: f32 = 0.0; for q in ro { s += half(q.x); } simd for q in ro { s += q.y; }
             while s > 9.0 { s -= sqrt(s); } ps[i].x = sin(s) % 2.0; total += s; a += i as i32 % 3; print(s);
             let mut own = soa[Particle; 4]; own[i % 4].x = s; all(&mut own);",
        ));
        accepts(
            "fn down(n: i32) { parallel for i in 0..4 { print(i); } if n > 0 { down(n - 1); } }
             fn f() { gpu for i in 0..4 { down(3); } }",
        );
        body_accepts("gpu simd for p in ps { p.x = fma(p.x, f, 1.0); total += p.x; }");
    }

    #[test]
    fn plain_soas_and_lists() {
        accepts(
            "enum Kind { A, B } comptime let T: soa[u8; 3] = ['a', 'b', 'c']; comptime let U = [1.5, 2.0];
             fn sum(xs: &soa[f32]) -> f32 { let mut t: f32 = 0.0; simd for x in xs { t += x; } return t; }
             fn change(xs: &mut soa[bool], x: &mut i32) { xs[0] = !xs[0]; *x += 1; }
             fn on_card(xs: &mut soa[i32]) { for x in &xs[..1] { print(x); } gpu for x in xs { x += 1; } }
             fn f(n: usize) {
                 let mut flags = soa[bool; n]; let mut ints = [1, 2, 3]; let kinds = [Kind.A, Kind.B];
                 change(&mut flags, &mut ints[1]); for x in ints { x *= 2; } let k: Kind = kinds[0];
                 let floats: soa[f32; 2] = [1.0, 2.0]; let s = sum(&floats) + sum(&floats[1..]); let t = T[0] == 'a';
                 parallel for i in 0..n { flags[i] = i % 2 == 0; } gpu for x in ints { x += 1; }
             }",
        );
        rejects("fn f() { let a = [1, 2.5]; }", "expected `i32`, found `f64`", "2.5");
        rejects("fn f() { let a: soa[i32; 3] = [1, 2]; }", "expected `soa[i32; 3]`, found `soa[i32; 2]`", "[1, 2]");
        rejects("fn f() { let a = []; }", "an empty list says nothing about its type", "[]");
        rejects("fn f() { let a = [\"x\"]; }", "not `str`", "\"x\"");
        rejects("fn f() { let a = soa[i32; 3]; let b = a; }", "never copied", "a");
        rejects("fn f() { let a = soa[i32; 3]; a[0] = 1; }", "only `let mut` variables can change", "a[0]");
        rejects("fn f(a: &soa[i32]) { let b = a[1..]; }", "can only be borrowed", "a[1..]");
        rejects("fn f(a: &soa[i32]) { let b = &mut a[1..]; }", "immutable `&` borrow", "a");
        rejects(
            "fn g(a: &mut soa[i32], b: &soa[i32]) { } fn f(a: &mut soa[i32]) { g(&mut a[1..], &a[..1]); }",
            "mutably borrowed",
            "&a[..1]",
        );
        let why = "can start a `gpu for`, which cannot use a part of a `soa`";
        rejects(
            "fn f(a: &soa[i32]) { gpu for i in 0..9 { print(a[i]); } } fn g(a: &soa[i32]) { f(a); f(&a[1..]); }",
            why,
            "&a[1..]",
        );
        let why = "this loop uses `b`, but it is a `gpu for`";
        rejects("fn f(a: &soa[i32]) { let b = &a[1..]; let c = b; gpu for i in 0..9 { print(b[i]); } }", why, "i");
    }

    #[test]
    fn growing_soas() {
        let with = |stmts: &str| {
            format!(
                "fn more(xs: &mut soa[i32; ..]) {{ push(xs, 1); }} fn look(xs: &soa[i32]) -> usize {{ return xs.len; }}
                 fn make(n: usize) -> soa[i32; ..] {{ let mut xs = soa[i32; ..]; resize(&mut xs, n); return xs; }}
                 fn again() -> soa[i32; ..] {{ return make(2); }}
                 fn f(ps: &mut soa[Particle], ro: &mut soa[i32; ..]) {{ let mut xs = make(3); {stmts} }}"
            )
        };
        for stmts in [
            "push(&mut xs, xs[0] + xs.len as i32); push(&mut xs, pop(&mut xs)); more(&mut xs); more(ro); look(ro); look(&xs);",
            "append(&mut xs, &ro[1..]); append(&mut xs, ro); for x in xs { x += 1; } while xs.len > 0 { pop(&mut xs); }",
            "parallel for x in xs { x += 1; } parallel for i in 0..xs.len { let mut own = make(i); more(&mut own); xs[i] = 1; }",
            "let ys: soa[f64; ..] = [1.0, 2.0]; gpu for x in xs { x += ys.len as i32; } let p = &mut xs; push(p, p[0]);",
        ] {
            accepts(&with(stmts));
        }
        let borrowed = "cannot borrow `xs` as mutable: it is already";
        for (stmts, message, at) in [
            ("let r = &xs; push(&mut xs, 1);", borrowed, "&mut xs"),
            ("let r = &mut xs[0]; push(&mut xs, 1);", borrowed, "&mut xs"),
            ("for x in xs { push(&mut xs, 1); }", borrowed, "&mut xs"),
            ("for x in &xs[1..] { pop(&mut xs); }", borrowed, "&mut xs"),
            ("append(&mut xs, &xs);", "cannot borrow `xs`: it is already mutably borrowed", "&xs"),
            ("let p = &mut xs; print(xs.len);", "cannot use `xs`: it is already mutably borrowed by `p`", "xs.len"),
            ("let t = make(1)[0];", "returns a `soa`, which only a `let` can store", "make(1)"),
            ("print(make(1).len);", "returns a `soa`, which only a `let` can store", "make(1)"),
            ("make(1);", "returns a `soa`, which only a `let` can store", "make(1)"),
            ("xs = make(1);", "a whole `soa` cannot be assigned", "xs"),
            ("push(&xs, 1);", "`push` needs a `&mut soa[...; ..]`, which can grow, not `&soa[i32]`", "&xs"),
            ("push(ps, 1);", "which can grow, not `&mut soa[Particle]`", "ps"),
            ("let mut a = [1]; more(&mut a);", "expected `&mut soa[i32; ..]`, found `&mut soa[i32; 1]`", "&mut a"),
            ("push(&mut xs, 1.5);", "expected `i32`, found `f64`", "1.5"),
            ("push(&mut xs);", "`push` takes 2 argument(s), not 1", "push(&mut xs)"),
            (
                "parallel for i in 0..9 { push(&mut xs, 1); }",
                "cannot borrow `xs` as mutable inside a `parallel for`",
                "&mut xs",
            ),
            ("gpu for i in 0..9 { let mut a = soa[i32; ..]; }", "must be a constant", "i32"),
            ("simd for p in ps { let mut a = soa[i32; ..]; }", "cannot be created inside a `simd for`", "soa[i32; ..]"),
        ] {
            rejects(&with(stmts), message, at);
        }
        rejects("fn f(xs: soa[i32; ..]) { }", "must be borrowed", "soa[i32; ..]");
        rejects("fn f(xs: &soa[i32; ..]) { push(xs, 1); }", "not `&soa[i32]`", "xs");
        rejects("extern { fn c(x: &mut soa[i32; ..]); }", "C cannot make a `soa` longer", "&mut soa[i32; ..]");
        rejects(
            "fn f() -> soa[i32; ..] { let a = [1]; return a; }",
            "expected `soa[i32; ..]`, found `soa[i32; 1]`",
            "a",
        );
        // Names that a program uses itself stay its own.
        accepts("fn push(a: i32) -> i32 { return a; } fn f() { let arg = push(1); print(arg); }");
        accepts(
            "comptime fn odd(n: usize) -> soa[i32; ..] {
                 let mut all = soa[i32; ..]; for i in 0..n { push(&mut all, 2 * (i as i32) + 1); } return all;
             }
             comptime let ODD = odd(5); fn f() -> i32 { let more = odd(7); return ODD[4] + more[0]; }",
        );
    }

    #[test]
    fn enums_and_matches() {
        let with = |stmts: &str| {
            format!(
                "enum Kind {{ Small, Big, Huge }} struct Item {{ kind: Kind, n: i32 }}
                 fn size(k: Kind) -> i32 {{ match k {{ Kind.Small => return 1, Kind.Big | Kind.Huge => return 2 }} }}
                 fn f(k: Kind, n: i32, b: u8, s: str, t: &soa[u8], items: &mut soa[Item]) {{ {stmts} }}"
            )
        };
        for stmts in [
            "let a = match k { Kind.Small => 1, Kind.Big => 2, Kind.Huge => 3 }; let same = k == Kind.Big; print(k, k as i32);",
            "match n { 1 | 2 => print(1), 3..=9 => { }, -5 => return, _ => print(2) } let x: f32 = match n { 0 => 1.0, _ => 2.0 };",
            "let c = match b { 0..='/' => 1, '0'..='9' => 2, ':'..=255 => 3 }; match s { \"a\" => { }, _ => { } }",
            "match t { \"quit\" => { }, _ => { } } let y = match t[..1] { \"a\" | \"b\" => true, _ => false };",
            "for i in 0..9 { match n > 3 { true => break, false => continue } }",
            "simd for p in items { p.n = match p.kind { Kind.Small => 1, _ => p.n }; } gpu for p in items { p.kind = Kind.Big; }",
        ] {
            accepts(&with(&stmts.replace("t[..1] {", "n {").replace("\"a\" | \"b\" => true", "1 | 2 => true")));
        }
        for (stmts, message, at) in [
            ("let a = match k { Kind.Small => 1, Kind.Big => 2 };", "does not handle `Kind.Huge`", "k"),
            ("match n { 1 => { } }", "does not handle every value", "n"),
            ("match n { 1 => { } 0..=5 => { } _ => { } }", "an earlier case covers this already", "0..=5"),
            ("match n { _ => { } 1 => { } }", "must be the last case", "_"),
            ("match n { 5..=1 => { } _ => { } }", "this range is empty", "5..=1"),
            ("match n { b => { } _ => { } }", "expected `i32`, found `u8`", "b"),
            ("let m = 1; match n { m => { } _ => { } }", "must be a constant", "m"),
            ("match 1.5 { _ => { } }", "not `f64`", "1.5"),
            ("let a = match n { 1 => 1.5, _ => true };", "expected `bool`, found `f64`", "1.5"),
            ("let a = Kind.Tiny;", "enum `Kind` has no variant `Tiny`", "Tiny"),
            ("let a: i32 = Kind.Big;", "expected `i32`, found `Kind`", "Kind.Big"),
            ("let a = Kind.Big + Kind.Big;", "does not work on `Kind`", "Kind.Big + Kind.Big"),
            ("let a = 1 as Kind;", "cannot convert `i32` to `Kind`", "1 as Kind"),
            (
                "gpu for p in items { print(p.kind); }",
                "this prints text, which cannot be used inside a `gpu for`",
                "p.kind",
            ),
        ] {
            rejects(&with(stmts), message, at);
        }
        rejects("enum K { A, A }", "variant `A` appears twice", "A");
        rejects("enum K { } ", "needs at least one variant", "K");
        rejects("enum Particle { A }", "already the name of a struct", "Particle");
    }

    #[test]
    fn text_and_files() {
        let with = |stmts: &str| {
            format!("fn f(s: str, n: usize, b: &soa[u8], out: &mut soa[u8; ..], ps: &mut soa[Particle]) {{ {stmts} }}")
        };
        for stmts in [
            "let n = s.len + \"abc\".len; let c: u8 = s[0]; for c in s { print(c); } for c in &b[1..n] { } for c in &s[1..] { }",
            "parallel for i in 0..9 { if out == s { print(out, i); } match out { \"a\" => { } _ => { } } } push(out, 'b');",
            "let same = b == s || &b[1..] != \"x\" || out == b; if out == \"a\" { push(out, 'b'); } print(b, out, &s[1..]);",
            "let t = read_file(s); let u = read_file(&b[1..]); write_file(\"out.txt\", &t); let e = file_exists(s);",
            "while read_line(out) { print(out); } for i in 0..arg_count() { print(arg(i)); } let a = arg(0); append(out, a);",
            "let mut t = soa[u8; ..]; print_to(&mut t, 1, \"a\", b); append(&mut t, \"text\"); append(&mut t, &t2[..]);",
        ] {
            accepts(&with(&stmts.replace("append(&mut t, &t2[..]);", "")));
        }
        for (stmts, message, at) in [
            ("read_file(s);", "`read_file` gives a `soa`, which only a `let` can store", "read_file(s)"),
            ("let t = read_file(1);", "expected `&soa[u8]`, found `i32`", "1"),
            ("write_file(s, 5);", "expected `&soa[u8]`, found `i32`", "5"),
            ("let t = &mut s[1..];", "the text of a `str` never changes", "&mut s[1..]"),
            ("s[0] = 'a';", "only a `soa` can be indexed, not `str`", "s"),
            ("simd for p in ps { p.x = s[0] as f32; }", "inside a `simd for`, this needs the bytes", "s[0]"),
            ("simd for p in ps { if b == s { p.x = 1.0; } }", "text cannot be compared inside a `simd for`", "b == s"),
            (
                "gpu for p in ps { write_file(\"a\", b); }",
                "`write_file` cannot run inside a `simd for` or `gpu for`",
                "write_file(\"a\", b)",
            ),
            ("let same = b == 1;", "expected `&soa[u8]`, found `i32`", "1"),
            ("let x = ps == b;", "expected `&soa[u8]`, found `&mut soa[Particle]`", "ps"),
        ] {
            rejects(&with(stmts), message, at);
        }
        rejects("comptime let N = arg_count();", "`arg_count` cannot run at compile time", "arg_count()");
        accepts("comptime let N = \"abc\".len; comptime let C = \"abc\"[1]; fn f() { let a = soa[i32; N]; }");
        rejects("comptime let C = \"abc\"[3];", "index 3 is out of range for length 3", "3");
    }

    #[test]
    fn strings() {
        const UNIT: &str =
            r#"struct Unit { name: str, size: f32 } comptime let METER = Unit { name: "metre", size: 1.0 };"#;
        accepts(&format!(
            r#"{UNIT} struct Outer {{ unit: Unit }} comptime let TITLE = pick(true);
             comptime fn pick(b: bool) -> str {{ if b {{ return "yes"; }} return "no"; }}
             fn change(s: &mut str) {{ *s = "new"; }}
             fn f(name: str, u: &Unit) -> str {{
                 let mut s: str = "a"; s = name; change(&mut s); let o = Outer {{ unit: METER }};
                 print("Hello, World!"); print("result:", 42, true, s, u.name, o.unit.name, TITLE, pick(false));
                 parallel for i in 0..4 {{ print("thread", i, name); }}
                 return s;
             }}"#
        ));
        body_rejects(r#"let x: i32 = "5";"#, "expected `i32`, found `str`", r#""5""#);
        body_rejects(r#"print_f32("a");"#, "expected `f32`, found `str`", r#""a""#);
        body_accepts(
            r#"let s = "a"; let same = s == "b" || "c" != s; simd for p in ps { if s == "a" { p.x = 1.0; } }"#,
        );
        body_rejects(r#"let x = "a" == 1;"#, "both sides must have the same type", r#""a" == 1"#);
        for operation in [r#""a" + "b""#, r#""a" < "b""#, r#"-"a""#, r#""a" && "b""#] {
            body_rejects(&format!("let x = {operation};"), "this operator does not work on `str`", operation);
        }
        body_rejects(r#"let x = "5" as i32;"#, "cannot convert `str` to `i32`", r#""5" as i32"#);
        body_rejects(r#"let s = "abc"; let n = s.size;"#, "`str` has no fields", "size");
        rejects("fn f(s: &str) { }", "write `str` without the `&`", "&str");

        // A `soa` has a column for each number, and the CPU's memory is out of reach for a GPU.
        rejects(&format!("{UNIT} fn f() {{ let s = soa[Unit; 4]; }}"), "but `Unit.name` is `str`", "Unit");
        rejects(&format!("{UNIT} fn f(s: &soa[Unit]) {{ }}"), "but `Unit.name` is `str`", "Unit");
        rejects(
            "fn f(s: &soa[str]) { }",
            "a `soa` holds numbers, `bool`s, enums or structs of those, not `str`",
            "str",
        );
        let gpu = |stmts: &str| {
            format!(
                r#"{UNIT} fn look(u: &Unit) -> f32 {{ return u.size; }}
                 fn direct() {{ print("a"); }} fn deep(n: i32) {{ if n > 0 {{ deep(n - 1); }} direct(); }}
                 fn numbers(n: i32) {{ if n > 0 {{ numbers(n - 1); }} print(n); }}
                 fn f(name: str, u: Unit) {{ let mut t: f32 = 0.0; gpu for i in 0..4 {{ {stmts} }} }}"#
            )
        };
        let not_there = "cannot be used inside a `gpu for`";
        for (stmts, at) in [
            (r#"print("i =", i);"#, r#""i =""#),
            ("let n = name;", "name"),
            ("let n = u.name;", "u.name"),
            ("let v = u;", "u"),
            ("t += look(&METER);", "&METER"),
            ("t += look(&u);", "&u"),
            ("for j in 0..2 { simd for k in 0..2 { let n = METER.name; } }", "METER.name"),
            // Also when the text is in what the loop calls.
            ("direct();", "direct"),
            ("deep(3);", "deep"),
        ] {
            rejects(&gpu(stmts), not_there, at);
        }
        rejects(&gpu("let n = name;").replace("gpu for", "gpu simd for"), not_there, "name");
        let numbers = r#"t += u.size * METER.size; numbers(3); let n = comptime { let s = "only here"; 3 };"#;
        accepts(&gpu(numbers));
    }

    #[test]
    fn compile_time_constants() {
        accepts(
            "comptime let N: usize = 2 * HALF; comptime let HALF: usize = half(16);
             comptime fn half(n: usize) -> usize { return n / 2; }
             comptime let TABLE = squares(); comptime let ONE = TABLE[1]; comptime let LAST = TABLE[N - 1].x;
             comptime fn squares() -> soa[Particle; N] {
                 let mut t = soa[Particle; HALF * 2];
                 for i in 0..N { t[i].x = (i * i) as f32; }
                 return t;
             }
             fn view(ps: &soa[Particle; N]) -> f32 { return ps[N - 1].x; }
             fn main() {
                 let mut ps = soa[Particle; N]; ps[3] = ONE; view(&ps); view(&TABLE); half(3);
                 simd for i in 0..N { ps[i].x = TABLE[i].x * LAST; }
                 let N = 1.5; let x = N * 2.0;
             }",
        );
        rejects("comptime let N = N + 1;", "computing `N` needs `N` itself", "N");
        rejects("comptime let A = B; comptime let B = A;", "computing `A` needs `A` itself", "A");
        rejects("comptime let N = f(); comptime fn f() -> i32 { return N; }", "computing `N` needs `N` itself", "N");
        rejects("comptime let N = 1; comptime let N = 2;", "constant `N` is defined twice", "N");
        rejects("comptime let N: i32 = 1.5;", "expected `i32`, found `f64`", "1.5");
        rejects("comptime let N = f(); fn f() -> i32 { return 1; }", "`f` is not a `comptime fn`", "f");
        rejects(
            "comptime fn g() -> i32 { return f(); } fn f() -> i32 { return 1; }",
            "`f` is not a `comptime fn`",
            "f",
        );
        rejects("comptime fn f() { print(1); }", "`print` cannot run at compile time", "print(1)");
        rejects(
            "comptime fn f() { parallel for i in 0..4 { } }",
            "cannot run at compile time",
            "parallel for i in 0..4 { }",
        );
        rejects("comptime let N = 1; fn f() { N = 2; }", "cannot change `N`", "N");
        rejects("comptime let N = f(); comptime fn f() { }", "a constant needs a value, not nothing", "f()");
        rejects("comptime let N = &1;", "only a variable or a field can be borrowed", "1");
        rejects("comptime let R = 2; comptime let N = &R;", "a constant needs a value, not `&i32`", "&R");

        rejects("comptime let N = 1 / (2 - 2);", "cannot compute `N` at compile time: division by zero", "1 / (2 - 2)");
        rejects(
            "fn f() { let s = soa[Particle; g()]; } comptime fn g() -> f32 { return 1.0; }",
            "constant integer",
            "g()",
        );
        rejects(
            "comptime let N = f(4); comptime fn f(n: usize) -> f32 { let t = soa[Particle; 4]; return t[n].x; }",
            "cannot compute `N` at compile time: index 4 is out of range for length 4",
            "n",
        );
        rejects("comptime let N = f(); comptime fn f() -> i32 { while true { } return 1; }", "takes too long", "true");
        rejects(
            "comptime let N = f(); comptime fn f() -> f32 { let t = soa[Particle; 1 << 40]; return t[0].x; }",
            "too much memory",
            "soa[Particle; 1 << 40]",
        );

        let table = "comptime fn t() -> soa[Particle; 2] { let t = soa[Particle; 2]; return t; }";
        rejects(&format!("{table} fn f() {{ let x = t(); }}"), "only a `comptime let` can store", "t()");
        rejects("fn t() -> soa[Particle; 2] { }", "a function can only return a `soa` that grows", "soa[Particle; 2]");
        rejects("comptime fn t() -> soa[Particle] { }", "needs a length", "soa[Particle]");
        rejects(
            "comptime fn t() -> soa[Particle; 3] { let t = soa[Particle; 2]; return t; }",
            "expected `soa[Particle; 3]`, found `soa[Particle; 2]`",
            "t",
        );
        rejects(
            "comptime fn t(a: &soa[Particle; 3]) -> soa[Particle; 3] { return *a; }",
            "by naming the local variable",
            "*a",
        );
    }

    /// The expression that `fn f` returns, as it reaches the code generator.
    fn returned(src: &str) -> TypedExprKind {
        run(&format!("{PARTICLE}{src}"), |result| {
            let module = result.unwrap();
            let f = module.functions.iter().find(|f| f.name == "f").unwrap();
            let Some(TypedStmt::Return(Some(e))) = f.body.last() else { panic!() };
            e.kind.clone()
        })
    }

    #[test]
    fn known_values_leave_no_code() {
        let fib = "comptime fn fib(n: i32) -> i32 { if n < 2 { return n; } return fib(n - 1) + fib(n - 2); }
             comptime let TEN = 10; comptime let P = Particle { x: 1.5, y: 2.0, vx: 0.0, vy: 0.0 };
             comptime let T = comptime { let mut t = soa[Particle; 3]; for p in t { p.x = 2.0; } t };
             comptime fn sum(ps: &soa[Particle]) -> f32 { let mut s: f32 = 0.0; for p in ps { s += p.x; } return s; }";
        for (code, value) in [
            ("-> i32 { return fib(TEN); }", 55),
            ("-> i32 { return fib(fib(6) + 2); }", 55),
            ("-> i32 { return comptime { let mut t = 0; for i in 0..TEN { t += i; } t * 2 }; }", 90),
            ("-> i32 { return comptime { fib(TEN) }; }", 55),
            ("-> i32 { return TEN; }", 10),
        ] {
            assert!(matches!(returned(&format!("{fib} fn f() {code}")), TypedExprKind::Int(n) if n == value), "{code}");
        }
        for (code, value) in [("sum(&T)", 6.0), ("P.x", 1.5), ("comptime { let x: f32 = 0.1; x }", 0.1f32 as f64)] {
            let kind = returned(&format!("{fib} fn f() -> f32 {{ return {code}; }}"));
            assert!(matches!(kind, TypedExprKind::Float(n) if n as f32 == value as f32), "{code}: {kind:?}");
        }
        let kind = returned(
            "fn f() -> Particle { return comptime { let p = Particle { x: 1.0, y: 2.0, vx: 3.0, vy: 4.0 }; p }; }",
        );
        assert!(matches!(&kind, TypedExprKind::Struct(fields) if fields.len() == 4), "{kind:?}");
        let kind = returned(&format!("{fib} fn f(n: i32) -> i32 {{ return fib(n); }}"));
        assert!(matches!(kind, TypedExprKind::Call(..)));
        // Has a loop, so it could not run in the `simd for` itself.
        accepts(&format!("{fib} fn g(ps: &mut soa[Particle]) {{ simd for p in ps {{ p.x += sum(&T); }} }}"));
        body_accepts("let s = soa[Particle; comptime { let a: usize = 3; a * 2 }]; view(&s);");
    }

    #[test]
    fn comptime_block_errors() {
        body_rejects("let x = comptime { n };", "a `comptime` block cannot use `n`: it is only known while", "n");
        body_rejects("let x = comptime { let y = 1; };", "must end with a value", "comptime { let y = 1; }");
        body_rejects("let x = comptime { };", "must end with a value", "comptime { }");
        body_rejects("let x = comptime { return 1; 2 };", "has no `return`", "return 1;");
        body_rejects("let x = comptime { print(1); 2 };", "`print` cannot run at compile time", "print(1)");
        body_rejects("let x = comptime { half(1.0) };", "`half` is not a `comptime fn`", "half");
        body_rejects("let x: i32 = comptime { 1.5 };", "expected `i32`, found `f64`", "comptime { 1.5 }");
        body_rejects(
            "let x = comptime { let y = 0; 1 / y };",
            "cannot compute this block at compile time: division",
            "1 / y",
        );
        body_rejects(
            "let t = comptime { let t = soa[Particle; 2]; t };",
            "only a `comptime let` can store",
            "comptime { let t = soa[Particle; 2]; t }",
        );
        body_rejects("let y = nope; let x = comptime { y };", "unknown variable `nope`", "nope");
        rejects("comptime let N: f32 = comptime { 1 };", "found an integer; write `1.0`", "1");
        rejects("comptime let N: i32 = comptime { true };", "expected `i32`, found `bool`", "comptime { true }");
        rejects(
            "comptime fn f(n: i32) -> i32 { return 10 / n; } fn g() { f(0); }",
            "cannot compute `f` at compile time: division by zero",
            "10 / n",
        );
    }

    #[test]
    fn reports_every_independent_error() {
        let src = body(
            "let x = nope; let y = x + 1; y.z; a = true;
             if a { b = 1.5; } for i in 0..f { let q = i; } for p in ps { p.z = 1.0; p.x = 2; }
             let r = &mut c; *r = 2; ro[0].x = f; b = 3;",
        );
        let found: Vec<_> = errors(&format!("{PARTICLE}{src} fn g() -> i32 {{ return 1.5; }}"));
        let at: Vec<_> = found.iter().map(|(_, at)| at.as_str()).collect();
        // Nothing about `y`, `r` or `q`, which only follow from other mistakes.
        assert_eq!(at, ["nope", "true", "a", "0", "z", "2", "c", "ro[0].x", "1.5"], "{found:#?}");
    }

    #[test]
    fn calls_inside_simd_loops() {
        let call =
            |helper: &str| format!("{helper} fn f(ps: &mut soa[Particle]) {{ simd for p in ps {{ p.x = g(p.x); }} }}");
        let message = "`g` cannot run inside a `simd for`";
        rejects(&call("fn g(x: f32) -> f32 { while x > 9.0 { } return x; }"), message, "g");
        rejects(&call("fn g(x: f32) -> f32 { return g(x); }"), message, "g");
        rejects(&call("fn g(x: f32) -> f32 { print(x); return x; }"), message, "g");
        rejects(&call("fn g(x: f32) -> f32 { return h(x); } fn h(x: f32) -> f32 { return g(x); }"), message, "g");
        rejects(
            &call("fn g(x: f32) -> f32 { let mut y = x; h(&mut y); return y; } fn h(x: &mut f32) { }"),
            message,
            "g",
        );
        accepts(&call(
            "fn g(x: f32) -> f32 { if x > 1.0 { return h(x); } return x; } fn h(x: f32) -> f32 { return x * x; }",
        ));
    }
}
