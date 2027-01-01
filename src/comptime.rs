//! Runs `comptime fn` code inside the compiler, on the typed IR, with the same results as the compiled program.

use std::collections::HashMap;
use std::rc::Rc;

use crate::ast::{BinaryOp, UnaryOp};
use crate::diagnostics::Span;
use crate::ir::*;
use crate::sema::{Result, err};

/// Enough for tables with hundreds of thousands of entries, while an endless loop still ends within seconds.
const MAX_STEPS: u64 = 50_000_000;
const MAX_DEPTH: usize = 1_000;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nothing,
    Int(i128),
    /// An `f32` is kept as the `f64` with exactly the same value.
    Float(f64),
    Bool(bool),
    Str(Rc<str>),
    Struct(Vec<Value>),
    Soa {
        len: usize,
        columns: Vec<Vec<Value>>,
    },
    Borrow(Address),
}

/// A place whose indexes have been worked out.
#[derive(Debug, Clone, PartialEq)]
pub struct Address {
    owner: Owner,
    path: Vec<At>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Owner {
    Local { frame: usize, local: LocalId },
    Constant(ConstantId),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum At {
    Field(usize),
    Column { field: usize, index: usize },
    Element(usize),
}

/// Where the interpreter finds the rest of the program. Everything is checked when first asked for.
pub trait Source<'src> {
    fn function(&self, id: FunctionId) -> Result<Rc<TypedFunction<'src>>>;
    fn constant(&self, id: ConstantId) -> Result<Rc<Constant<'src>>>;
    fn fields(&self, id: StructId) -> &[FieldDef<'src>];
}

/// Calls a function without parameters.
pub fn run<'src>(source: &dyn Source<'src>, function: TypedFunction<'src>) -> Result<Value> {
    let mut machine = Machine { source, constants: HashMap::new(), frames: Vec::new(), steps: 0 };
    machine.call(Rc::new(function), Vec::new())
}

struct Frame<'src> {
    function: Rc<TypedFunction<'src>>,
    locals: Vec<Value>,
}

struct Machine<'a, 'src> {
    source: &'a dyn Source<'src>,
    constants: HashMap<ConstantId, Value>,
    frames: Vec<Frame<'src>>,
    steps: u64,
}

enum Flow {
    Next,
    Break,
    Continue,
    Return(Value),
}

impl<'src> Machine<'_, 'src> {
    fn call(&mut self, function: Rc<TypedFunction<'src>>, args: Vec<Value>) -> Result<Value> {
        let mut locals = args;
        locals.resize(function.locals.len(), Value::Nothing);
        self.frames.push(Frame { function: function.clone(), locals });
        let flow = self.block(&function.body);
        self.frames.pop();
        Ok(if let Flow::Return(value) = flow? { value } else { Value::Nothing })
    }

    fn spend(&mut self, steps: u64, span: Span) -> Result<()> {
        self.steps = self.steps.saturating_add(steps);
        if self.steps > MAX_STEPS { err(span, "it takes too long or needs too much memory") } else { Ok(()) }
    }

    fn block(&mut self, stmts: &[TypedStmt]) -> Result<Flow> {
        for s in stmts {
            match self.stmt(s)? {
                Flow::Next => {}
                flow => return Ok(flow),
            }
        }
        Ok(Flow::Next)
    }

    fn stmt(&mut self, s: &TypedStmt) -> Result<Flow> {
        match s {
            TypedStmt::Let { local, value } => {
                let value = self.eval(value)?;
                self.set_local(*local, value);
            }
            TypedStmt::Assign { target, op, value, .. } => {
                let mut new = self.eval(value)?;
                let address = self.address(target)?;
                if let Some(op) = op {
                    new = binary(*op, target.ty, self.read(&address), new, value.span)?;
                }
                self.write(&address, new);
            }
            TypedStmt::Expr(e) => drop(self.eval(e)?),
            TypedStmt::Return(None) => return Ok(Flow::Return(Value::Nothing)),
            TypedStmt::Return(Some(e)) => return Ok(Flow::Return(self.eval(e)?)),
            TypedStmt::If { cond, then, otherwise } => {
                let branch = if self.is_true(cond)? { then } else { otherwise };
                return self.block(branch);
            }
            TypedStmt::While { cond, body } => {
                while self.is_true(cond)? {
                    match self.block(body)? {
                        Flow::Break => break,
                        Flow::Return(value) => return Ok(Flow::Return(value)),
                        Flow::Next | Flow::Continue => {}
                    }
                }
            }
            TypedStmt::For { index, start, end, body, .. } => {
                let (first, last) = (self.int(start)?, self.int(end)?);
                for i in first..last {
                    self.spend(1, start.span)?;
                    self.set_local(*index, Value::Int(i));
                    match self.block(body)? {
                        Flow::Break => break,
                        Flow::Return(value) => return Ok(Flow::Return(value)),
                        Flow::Next | Flow::Continue => {}
                    }
                }
            }
            TypedStmt::Break => return Ok(Flow::Break),
            TypedStmt::Continue => return Ok(Flow::Continue),
        }
        Ok(Flow::Next)
    }

    // ---- Memory ----

    fn set_local(&mut self, local: LocalId, value: Value) {
        self.frames.last_mut().expect("inside a call").locals[local] = value;
    }

    fn address(&mut self, place: &Place) -> Result<Address> {
        let frame = self.frames.len() - 1;
        let owner = match self.frames[frame].function.locals[place.root].constant {
            None => Owner::Local { frame, local: place.root },
            Some(id) => {
                if !self.constants.contains_key(&id) {
                    let value = self.source.constant(id)?.value.clone();
                    self.constants.insert(id, value);
                }
                Owner::Constant(id)
            }
        };
        let mut address = Address { owner, path: Vec::new() };
        for step in &place.path {
            let at = match step {
                Step::Deref => {
                    let Value::Borrow(target) = self.read(&address) else { unreachable!("sema checked this") };
                    address = target;
                    continue;
                }
                Step::Field(field) => At::Field(*field),
                Step::Column { field, index } => {
                    At::Column { field: *field, index: self.checked_index(&address, index)? }
                }
                Step::Element(index) => At::Element(self.checked_index(&address, index)?),
            };
            address.path.push(at);
        }
        Ok(address)
    }

    fn checked_index(&mut self, soa: &Address, index: &TypedExpr) -> Result<usize> {
        let at = self.int(index)?;
        let len = self.len(soa);
        if at >= len as i128 {
            return err(index.span, format!("index {at} is out of range for length {len}"));
        }
        Ok(at as usize)
    }

    fn len(&mut self, soa: &Address) -> usize {
        match self.slot(soa) {
            Value::Soa { len, .. } => *len,
            _ => unreachable!("sema checked this"),
        }
    }

    /// Anything but a whole `soa` element, which is spread over its columns.
    fn slot(&mut self, address: &Address) -> &mut Value {
        let mut value = match address.owner {
            Owner::Local { frame, local } => &mut self.frames[frame].locals[local],
            Owner::Constant(id) => self.constants.get_mut(&id).expect("loaded by `address`"),
        };
        for at in &address.path {
            value = match (at, value) {
                (At::Field(field), Value::Struct(fields)) => &mut fields[*field],
                (At::Column { field, index }, Value::Soa { columns, .. }) => &mut columns[*field][*index],
                _ => unreachable!("sema checked this"),
            };
        }
        value
    }

    /// Splits off the index when the address is a whole `soa` element.
    fn as_element(address: &Address) -> Option<(Address, usize)> {
        let (At::Element(index), path) = address.path.split_last()? else { return None };
        Some((Address { owner: address.owner, path: path.to_vec() }, *index))
    }

    fn read(&mut self, address: &Address) -> Value {
        match Self::as_element(address) {
            None => self.slot(address).clone(),
            Some((soa, index)) => {
                let Value::Soa { columns, .. } = self.slot(&soa) else { unreachable!("sema checked this") };
                Value::Struct(columns.iter().map(|column| column[index].clone()).collect())
            }
        }
    }

    fn write(&mut self, address: &Address, value: Value) {
        match (Self::as_element(address), value) {
            (None, value) => *self.slot(address) = value,
            (Some((soa, index)), Value::Struct(fields)) => {
                let Value::Soa { columns, .. } = self.slot(&soa) else { unreachable!("sema checked this") };
                for (column, field) in columns.iter_mut().zip(fields) {
                    column[index] = field;
                }
            }
            _ => unreachable!("sema checked this"),
        }
    }

    // ---- Expressions ----

    fn int(&mut self, e: &TypedExpr) -> Result<i128> {
        let Value::Int(n) = self.eval(e)? else { unreachable!("sema checked this") };
        Ok(n)
    }

    fn is_true(&mut self, e: &TypedExpr) -> Result<bool> {
        Ok(self.eval(e)? == Value::Bool(true))
    }

    fn eval(&mut self, e: &TypedExpr) -> Result<Value> {
        self.spend(1, e.span)?;
        Ok(match &e.kind {
            TypedExprKind::Int(n) => Value::Int(*n),
            TypedExprKind::Float(n) => Value::Float(round(*n, e.ty)),
            TypedExprKind::Bool(b) => Value::Bool(*b),
            TypedExprKind::Str(text) => Value::Str(text.clone()),
            TypedExprKind::Load(place) => {
                let address = self.address(place)?;
                self.read(&address)
            }
            TypedExprKind::Borrow(place) => Value::Borrow(self.address(place)?),
            TypedExprKind::SoaLen(place) => {
                let address = self.address(place)?;
                Value::Int(self.len(&address) as i128)
            }
            TypedExprKind::Soa(from) => {
                let Base::Soa { element, len, .. } = e.ty.base else { unreachable!("sema checked this") };
                let len = match from {
                    Some(from) => self.int(from)? as u64,
                    // Without a length, it starts empty.
                    None => len.unwrap_or(0),
                };
                let zeros: Vec<Value> = self.source.fields(element).iter().map(|f| zero(f.ty)).collect();
                // One value takes about as much memory as 16 steps take time.
                self.spend(len.saturating_mul(16 * zeros.len().max(1) as u64), e.span)?;
                let len = len as usize;
                Value::Soa { len, columns: zeros.into_iter().map(|zero| vec![zero; len]).collect() }
            }
            TypedExprKind::Unary(op, x) => match (op, self.eval(x)?) {
                (UnaryOp::Neg, Value::Float(n)) => Value::Float(-n),
                (UnaryOp::Neg, Value::Int(n)) => Value::Int(wrap(-n, e.ty)),
                (_, Value::Bool(b)) => Value::Bool(!b),
                (_, Value::Int(n)) => Value::Int(wrap(!n, e.ty)),
                _ => unreachable!("sema checked this"),
            },
            TypedExprKind::Binary(op @ (BinaryOp::And | BinaryOp::Or), l, r) => {
                let left = self.is_true(l)?;
                Value::Bool(if left == (*op == BinaryOp::Or) { left } else { self.is_true(r)? })
            }
            TypedExprKind::Binary(op, l, r) if matches!(l.ty.base, Base::Soa { .. }) => {
                let same = self.columns(l)? == self.columns(r)?;
                Value::Bool(same == (*op == BinaryOp::Eq))
            }
            TypedExprKind::Binary(op, l, r) => {
                let (left, right) = (self.eval(l)?, self.eval(r)?);
                binary(*op, l.ty, left, right, e.span)?
            }
            TypedExprKind::If(parts) => {
                let [cond, then, otherwise] = &**parts;
                let chosen = if self.is_true(cond)? { then } else { otherwise };
                self.eval(chosen)?
            }
            TypedExprKind::With(local, parts) => {
                let value = self.eval(&parts[0])?;
                self.set_local(*local, value);
                self.eval(&parts[1])?
            }
            TypedExprKind::Builtin(builtin, args) => self.builtin(*builtin, args, e)?,
            TypedExprKind::Cast(x) => cast(self.eval(x)?, e.ty),
            TypedExprKind::Call(id, args) => {
                if self.frames.len() >= MAX_DEPTH {
                    return err(e.span, format!("calls are nested more than {MAX_DEPTH} deep"));
                }
                let args = args.iter().map(|arg| self.eval(arg)).collect::<Result<_>>()?;
                let function = self.source.function(*id)?;
                self.call(function, args)?
            }
            TypedExprKind::Math(function, args) => {
                let args = args.iter().map(|arg| self.eval(arg)).collect::<Result<Vec<_>>>()?;
                math(*function, &args, e.ty)
            }
            TypedExprKind::Print(_) | TypedExprKind::PrintTo(..) | TypedExprKind::Function(_) => {
                unreachable!("sema keeps these out of `comptime fn`")
            }
            TypedExprKind::Struct(fields) => {
                let mut values = vec![Value::Nothing; fields.len()];
                for (field, value) in fields {
                    values[*field] = self.eval(value)?;
                }
                Value::Struct(values)
            }
            TypedExprKind::FieldOf(base, field) => {
                let Value::Struct(mut fields) = self.eval(base)? else { unreachable!("sema checked this") };
                fields.swap_remove(*field)
            }
        })
    }

    fn builtin(&mut self, builtin: Builtin, args: &[TypedExpr], e: &TypedExpr) -> Result<Value> {
        if let Builtin::Length | Builtin::Byte | Builtin::Bytes = builtin {
            let Value::Str(text) = self.eval(&args[0])? else { unreachable!("sema checked this") };
            return match builtin {
                Builtin::Length => Ok(Value::Int(text.len() as i128)),
                Builtin::Byte => {
                    let (at, len) = (self.int(&args[1])?, text.len());
                    match text.as_bytes().get(at as usize) {
                        Some(&byte) => Ok(Value::Int(byte as i128)),
                        None => err(args[1].span, format!("index {at} is out of range for length {len}")),
                    }
                }
                _ => err(e.span, "a `str` cannot be borrowed as a `soa[u8]` at compile time"),
            };
        }
        // Everything that the new elements need comes first, as in the compiled program.
        let new = match builtin {
            Builtin::Push => match self.eval(&args[1])? {
                Value::Struct(fields) => fields.into_iter().map(|field| vec![field]).collect(),
                value => vec![vec![value]],
            },
            Builtin::Append => self.columns(&args[1])?,
            _ => Vec::new(),
        };
        let count = if builtin == Builtin::Resize { self.int(&args[1])? as u64 } else { 0 };
        let (Value::Borrow(list), Base::Soa { element, .. }) = (self.eval(&args[0])?, args[0].ty.base) else {
            unreachable!("sema checked this")
        };
        let zeros: Vec<Value> = self.source.fields(element).iter().map(|f| zero(f.ty)).collect();
        let more = count.saturating_add(new.first().map_or(0, Vec::len) as u64);
        self.spend(more.saturating_mul(16 * zeros.len().max(1) as u64), e.span)?;
        let Value::Soa { len, columns } = self.slot(&list) else { unreachable!("sema checked this") };
        match builtin {
            Builtin::Push | Builtin::Append => {
                *len += new.first().map_or(0, Vec::len);
                columns.iter_mut().zip(new).for_each(|(column, new)| column.extend(new));
            }
            Builtin::Resize => {
                *len = count as usize;
                columns.iter_mut().zip(zeros).for_each(|(column, zero)| column.resize(*len, zero));
            }
            Builtin::Pop if *len == 0 => return err(e.span, "there is nothing left to `pop`"),
            Builtin::Pop => {
                *len -= 1;
                let mut last: Vec<_> = columns.iter_mut().filter_map(Vec::pop).collect();
                let whole = matches!(e.ty.base, Base::Struct(_));
                return Ok(if whole { Value::Struct(last) } else { last.remove(0) });
            }
            _ => unreachable!("sema keeps these out of `comptime fn`"),
        }
        Ok(Value::Nothing)
    }

    /// A copy of all columns of a borrowed `soa`, or the bytes of a text.
    fn columns(&mut self, e: &TypedExpr) -> Result<Vec<Vec<Value>>> {
        if let TypedExprKind::Builtin(Builtin::Bytes, args) = &e.kind {
            let Value::Str(text) = self.eval(&args[0])? else { unreachable!("sema checked this") };
            return Ok(vec![text.bytes().map(|byte| Value::Int(byte as i128)).collect()]);
        }
        let Value::Borrow(soa) = self.eval(e)? else { unreachable!("sema checked this") };
        let Value::Soa { columns, .. } = self.slot(&soa) else { unreachable!("sema checked this") };
        let columns = columns.clone();
        self.spend(columns.iter().map(Vec::len).sum::<usize>() as u64, e.span)?;
        Ok(columns)
    }
}

fn zero(ty: Ty) -> Value {
    match ty {
        Ty::BOOL => Value::Bool(false),
        ty if ty.is_float() => Value::Float(0.0),
        _ => Value::Int(0),
    }
}

fn wrap(n: i128, ty: Ty) -> i128 {
    match ty.base {
        Base::U8 => n as u8 as i128,
        Base::I32 => n as i32 as i128,
        Base::I64 => n as i64 as i128,
        _ => n as u64 as i128,
    }
}

/// For `+ - * /` and square roots, rounding the exact-enough `f64` result once more gives the correct `f32`.
fn round(n: f64, ty: Ty) -> f64 {
    if ty.base == Base::F32 { n as f32 as f64 } else { n }
}

/// `ty` is the type of both sides.
fn binary(op: BinaryOp, ty: Ty, l: Value, r: Value, span: Span) -> Result<Value> {
    use BinaryOp::*;
    Ok(match (l, r) {
        (Value::Float(l), Value::Float(r)) => match op {
            Add => Value::Float(round(l + r, ty)),
            Sub => Value::Float(round(l - r, ty)),
            Mul => Value::Float(round(l * r, ty)),
            Div => Value::Float(round(l / r, ty)),
            Rem => Value::Float(round(l % r, ty)),
            Eq => Value::Bool(l == r),
            Ne => Value::Bool(l != r),
            Lt => Value::Bool(l < r),
            Le => Value::Bool(l <= r),
            Gt => Value::Bool(l > r),
            Ge => Value::Bool(l >= r),
            _ => unreachable!("sema checked this"),
        },
        (Value::Str(l), Value::Str(r)) => Value::Bool((l == r) == (op == Eq)),
        (Value::Bool(l), Value::Bool(r)) => Value::Bool(match op {
            Eq => l == r,
            Ne | BitXor => l != r,
            BitAnd => l & r,
            BitOr => l | r,
            _ => unreachable!("sema checked this"),
        }),
        (Value::Int(l), Value::Int(r)) => {
            let shift = r & (ty.bits() - 1) as i128;
            let n = match op {
                Div | Rem if r == 0 => return err(span, "division by zero"),
                Div | Rem if wrap(l / r, ty) != l / r => return err(span, "the result of this division does not fit"),
                Add => l + r,
                Sub => l - r,
                Mul => l * r,
                Div => l / r,
                Rem => l % r,
                Shl => l << shift,
                Shr => l >> shift,
                BitAnd => l & r,
                BitOr => l | r,
                BitXor => l ^ r,
                Eq => return Ok(Value::Bool(l == r)),
                Ne => return Ok(Value::Bool(l != r)),
                Lt => return Ok(Value::Bool(l < r)),
                Le => return Ok(Value::Bool(l <= r)),
                Gt => return Ok(Value::Bool(l > r)),
                Ge => return Ok(Value::Bool(l >= r)),
                And | Or => unreachable!("evaluated lazily"),
            };
            Value::Int(wrap(n, ty))
        }
        _ => unreachable!("sema checked this"),
    })
}

fn cast(value: Value, to: Ty) -> Value {
    match value {
        Value::Bool(b) => Value::Int(b as i128),
        Value::Float(n) if to.is_float() => Value::Float(round(n, to)),
        Value::Float(n) => Value::Int(match to.base {
            Base::U8 => n as u8 as i128,
            Base::I32 => n as i32 as i128,
            Base::I64 => n as i64 as i128,
            _ => n as u64 as i128,
        }),
        Value::Int(n) if to.base == Base::F32 => Value::Float(n as f32 as f64),
        Value::Int(n) if to.base == Base::F64 => Value::Float(n as f64),
        Value::Int(n) => Value::Int(wrap(n, to)),
        _ => unreachable!("sema checked this"),
    }
}

fn math(function: Math, args: &[Value], ty: Ty) -> Value {
    if let Value::Int(x) = args[0] {
        let other = if let Some(Value::Int(y)) = args.get(1) { *y } else { 0 };
        return Value::Int(match function {
            Math::Min => x.min(other),
            Math::Max => x.max(other),
            _ => wrap(x.abs(), ty),
        });
    }
    let n: Vec<f64> = args.iter().map(|v| if let Value::Float(n) = v { *n } else { 0.0 }).collect();
    Value::Float(match (function, ty.base) {
        (Math::Sqrt, _) => round(n[0].sqrt(), ty),
        (Math::Abs, _) => n[0].abs(),
        (Math::Floor, _) => n[0].floor(),
        (Math::Ceil, _) => n[0].ceil(),
        (Math::Min, _) => n[0].min(n[1]),
        (Math::Max, _) => n[0].max(n[1]),
        // These have to be worked out in `f32` from the start to round like the compiled program.
        (Math::Fma, Base::F32) => (n[0] as f32).mul_add(n[1] as f32, n[2] as f32) as f64,
        (Math::Fma, _) => n[0].mul_add(n[1], n[2]),
        (Math::Sin, Base::F32) => (n[0] as f32).sin() as f64,
        (Math::Sin, _) => n[0].sin(),
        (Math::Cos, Base::F32) => (n[0] as f32).cos() as f64,
        (Math::Cos, _) => n[0].cos(),
        (Math::Exp, Base::F32) => (n[0] as f32).exp() as f64,
        (Math::Exp, _) => n[0].exp(),
        (Math::Ln, Base::F32) => (n[0] as f32).ln() as f64,
        (Math::Ln, _) => n[0].ln(),
        (Math::Pow, Base::F32) => (n[0] as f32).powf(n[1] as f32) as f64,
        (Math::Pow, _) => n[0].powf(n[1]),
    })
}
