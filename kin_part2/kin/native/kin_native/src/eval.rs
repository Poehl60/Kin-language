// kin_native evaluator -- KIN_SPEC v2.1 semantics.
// Refusal = sticky VALUE [Val::Err]; propagates through
// every operation until it reaches a boundary
// [is_err/reason/err_code or program output].
// core_* edges: Phase-1 dispatch table returns loud
// 'not yet ported' refusals -- never silent, never wrong.

use crate::parser::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

// ---------- values ----------

#[derive(Debug, Clone)]
pub enum Val {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<String>),
    List(Rc<RefCell<Vec<Val>>>),
    Dict(Rc<RefCell<DictV>>),
    Range(i64, i64, i64), // start, stop, step -- lazy
    Fn(Rc<FnDef>),
    Builtin(String),
    Err(Rc<RefusalV>),
}

#[derive(Debug)]
pub struct RefusalV {
    pub reason: String,
    pub code: Option<String>,
}

// runtime dict key: typed scalar, python-key-equality
#[derive(Debug, Clone)]
pub enum DictKeyV {
    Null, Bool(bool), Int(i64), Float(u64), Str(String),
}

impl DictKeyV {
    fn from_lit(k: &DictKey) -> DictKeyV {
        match k {
            DictKey::Null => DictKeyV::Null,
            DictKey::Bool(b) => DictKeyV::Bool(*b),
            DictKey::Int(i) => DictKeyV::Int(*i),
            DictKey::Float(bits) => DictKeyV::Float(*bits),
            DictKey::Str(s) => DictKeyV::Str(s.clone()),
        }
    }
    fn from_val(v: &Val) -> Option<DictKeyV> {
        match v {
            Val::Null => Some(DictKeyV::Null),
            Val::Bool(b) => Some(DictKeyV::Bool(*b)),
            Val::Int(i) => Some(DictKeyV::Int(*i)),
            Val::Float(f) => Some(DictKeyV::Float(f.to_bits())),
            Val::Str(s) => Some(DictKeyV::Str((**s).clone())),
            _ => None,
        }
    }
}

// python dict-key equality: 1 == 1.0 == True
fn key_eq(a: &DictKeyV, b: &DictKeyV) -> bool {
    fn num_eq(a: &DictKeyV, b: &DictKeyV) -> Option<bool> {
        let fa = match a {
            DictKeyV::Int(i) => Some(*i as f64),
            DictKeyV::Float(bits) => Some(f64::from_bits(*bits)),
            DictKeyV::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        };
        let fb = match b {
            DictKeyV::Int(i) => Some(*i as f64),
            DictKeyV::Float(bits) => Some(f64::from_bits(*bits)),
            DictKeyV::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        };
        match (fa, fb) {
            (Some(x), Some(y)) => Some(x == y),
            _ => None,
        }
    }
    if let Some(r) = num_eq(a, b) { return r; }
    match (a, b) {
        (DictKeyV::Null, DictKeyV::Null) => true,
        (DictKeyV::Str(x), DictKeyV::Str(y)) => x == y,
        _ => false,
    }
}

// ---------- dict storage: entries Vec + hash index [engine plan #1] ----
// Val::Dict was Rc<RefCell<Vec<(key,val)>>> -- every get/has/set
// scanned linearly; estate_graph prof showed ~65% of runtime in
// dict dispatch [set 11.4M/38s, has 3.2M/10.7s]. index maps a
// canonical key-hash -> FIRST entry position; lookups verify with
// key_eq and fall back to a linear scan on collision, so the index
// is a fast-path HINT -- stale/partial index can never return a
// wrong answer, only a slower one.
//
// canonical hash merges exactly the key_eq classes: the numeric
// family [Int/Float/Bool] hashes its f64 value bits [+0.0
// normalized, matching IEEE ==]; Str hashes its bytes; Null is a
// constant. key_eq(a,b) => hash(a)==hash(b) always holds, so an
// absent hash proves absence with no scan.

fn canon_f64_bits(f: f64) -> u64 {
    let f = if f == 0.0 { 0.0 } else { f };  // -0.0 == +0.0
    f.to_bits()
}

// FNV-1a over a type tag + payload -- cheap for short dict keys,
// no SipHash overhead on the hot path.
fn key_hash(k: &DictKeyV) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    fn mix(h: &mut u64, b: u8) { *h ^= b as u64; *h = h.wrapping_mul(0x100000001b3); }
    match k {
        DictKeyV::Null => mix(&mut h, 0),
        DictKeyV::Bool(b) => {
            // Bool is in the numeric key_eq family [1 == 1.0 ==
            // True]: hash its f64 value under the numeric tag so
            // equal keys can never land in different slots.
            mix(&mut h, 2);
            for by in canon_f64_bits(if *b { 1.0 } else { 0.0 })
                .to_le_bytes() { mix(&mut h, by); }
        }
        DictKeyV::Int(i) => {
            mix(&mut h, 2);
            for b in canon_f64_bits(*i as f64).to_le_bytes() { mix(&mut h, b); }
        }
        DictKeyV::Float(bits) => {
            mix(&mut h, 2);
            for b in canon_f64_bits(f64::from_bits(*bits)).to_le_bytes() { mix(&mut h, b); }
        }
        DictKeyV::Str(s) => {
            mix(&mut h, 3);
            for &b in s.as_bytes() { mix(&mut h, b); }
        }
    }
    h
}

#[derive(Debug)]
pub struct DictV {
    pub entries: Vec<(DictKeyV, Val)>,
    // canon-hash -> position of FIRST entry carrying that hash.
    // collisions/NaN-dupes leave later entries unindexed; pos()
    // falls back to scan so semantics stay exact.
    index: std::collections::HashMap<u64, usize>,
}

impl DictV {
    pub fn from_entries(entries: Vec<(DictKeyV, Val)>) -> DictV {
        let mut d = DictV { entries, index: std::collections::HashMap::new() };
        d.reindex();
        d
    }
    pub fn empty() -> DictV { DictV::from_entries(Vec::new()) }

    // read-only views so `d.borrow().iter()/.len()/.is_empty()`
    // call sites compile unchanged. NO iter_mut/retain/push
    // passthrough -- mutations must go through set/push_raw/del
    // or the index goes stale silently.
    pub fn iter(&self) -> std::slice::Iter<'_, (DictKeyV, Val)> {
        self.entries.iter()
    }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }

    fn reindex(&mut self) {
        self.index.clear();
        for (i, (k, _)) in self.entries.iter().enumerate() {
            self.index.entry(key_hash(k)).or_insert(i);
        }
    }

    // first position whose key key_eq-matches k, or None.
    // index hit + key_eq verify = fast path; index miss = proof of
    // absence; verify-fail = rare collision -> ground-truth scan.
    pub fn pos(&self, k: &DictKeyV) -> Option<usize> {
        let h = key_hash(k);
        match self.index.get(&h) {
            None => None,
            Some(&i) => {
                if i < self.entries.len() && key_eq(&self.entries[i].0, k) {
                    Some(i)
                } else {
                    self.entries.iter()
                        .position(|(kk, _)| key_eq(kk, k))
                }
            }
        }
    }

    pub fn get(&self, k: &DictKeyV) -> Option<&Val> {
        self.pos(k).map(|i| &self.entries[i].1)
    }

    // set-semantics: update first key_eq match, else append+index.
    pub fn set(&mut self, k: DictKeyV, v: Val) {
        let h = key_hash(&k);
        if let Some(&i) = self.index.get(&h) {
            if i < self.entries.len() && key_eq(&self.entries[i].0, &k) {
                self.entries[i].1 = v;
                return;
            }
            if let Some(i) = self.entries.iter()
                .position(|(kk, _)| key_eq(kk, &k)) {
                self.entries[i].1 = v;
                return;
            }
            // hash slot held by a different key [collision/NaN-dupe]:
            // append unindexed -- lookups still resolve via fallback.
            self.entries.push((k, v));
            return;
        }
        self.index.insert(h, self.entries.len());
        self.entries.push((k, v));
    }

    // raw append preserving first-wins index [literal _ln-style
    // injections that intentionally shadow nothing].
    pub fn push_raw(&mut self, k: DictKeyV, v: Val) {
        let h = key_hash(&k);
        self.index.entry(h).or_insert(self.entries.len());
        self.entries.push((k, v));
    }

    // del-semantics: remove ALL key_eq matches [retain], then
    // rebuild -- retain shifts positions so the index cannot
    // be patched incrementally.
    pub fn del(&mut self, k: &DictKeyV) -> bool {
        let before = self.entries.len();
        self.entries.retain(|(kk, _)| !key_eq(kk, k));
        if self.entries.len() != before {
            self.reindex();
            true
        } else { false }
    }
}

fn err<T>(m: impl Into<String>) -> Result<T, String> {
    Err(m.into())
}

// ---------- evaluator ----------

pub struct Eval {
    pub fns: HashMap<String, Rc<FnDef>>,
    pub g: HashMap<String, Val>,
    depth: usize,
    // python re module caches compiled patterns
    // [512-entry LRU]; organs call re_* inside row
    // loops -- uncached compile of a giant alternation
    // per call was the estate_graph_kin hotspot.
    // unbounded map: pattern count per organ is small.
    re_cache: HashMap<String, regex::Regex>,
    // `prof` arm instrumentation [engine plan #1]:
    // per-builtin (calls, nanos) accumulated only when
    // prof_on -- run/abi/call/bench pay zero cost.
    pub prof_on: bool,
    pub prof: HashMap<String, (u64, u128)>,
}

pub const MAX_DEPTH: usize = 2000;

#[derive(Debug)]
pub enum Flow {
    Val(Val),
    Return(Val),
    Break,
    Continue,
}

impl Eval {
    pub fn new(fns: Vec<FnDef>) -> Self {
        let mut m = HashMap::new();
        for f in fns { m.insert(f.name.clone(), Rc::new(f)); }
        Eval { fns: m, g: HashMap::new(), depth: 0,
               re_cache: HashMap::new(), prof_on: false,
               prof: HashMap::new() }
    }

    // ----- helpers -----

    fn is_errv(v: &Val) -> bool { matches!(v, Val::Err(_)) }

    fn errv(msg: impl Into<String>) -> Val {
        Val::Err(Rc::new(RefusalV { reason: msg.into(), code: None }))
    }

    fn errv_code(code: &str, detail: &str) -> Val {
        Val::Err(Rc::new(RefusalV {
            reason: format!("{}: {}", code, detail),
            code: Some(code.to_string()),
        }))
    }

    fn truthy(v: &Val) -> bool {
        match v {
            Val::Null => false,
            Val::Bool(b) => *b,
            Val::Int(i) => *i != 0,
            Val::Float(f) => *f != 0.0,
            Val::Str(s) => !s.is_empty(),
            Val::List(l) => !l.borrow().is_empty(),
            Val::Dict(d) => !d.borrow().is_empty(),
            Val::Range(s, e, st) => {
                range_len(*s, *e, *st) > 0
            }
            Val::Fn(_) | Val::Builtin(_) => true,
            Val::Err(_) => false,
        }
    }

    // sticky: first Err arg wins
    fn sticky(args: &[Val]) -> Option<Val> {
        args.iter().find(|v| matches!(v, Val::Err(_))).cloned()
    }

    fn num(v: &Val, what: &str) -> Result<f64, Val> {
        match v {
            Val::Int(i) => Ok(*i as f64),
            Val::Float(f) => Ok(*f),
            Val::Bool(_) => Err(Self::errv(format!("{} expected, got bool", what))),
            Val::Err(e) => Err(Val::Err(e.clone())),
            _ => Err(Self::errv(format!("{} expected, got {}", what, type_name(v)))),
        }
    }

    fn num_finite(v: &Val) -> bool {
        match v {
            Val::Int(_) => true,
            Val::Float(f) => f.is_finite(),
            _ => false,
        }
    }

    fn as_int(v: &Val, what: &str) -> Result<i64, Val> {
        match v {
            Val::Int(i) => Ok(*i),
            Val::Bool(_) => Err(Self::errv(format!("{}: not int", what))),
            Val::Float(f) if f.fract() == 0.0 => Ok(*f as i64),
            Val::Err(e) => Err(Val::Err(e.clone())),
            _ => Err(Self::errv(format!("{}: not int", what))),
        }
    }

    fn sval(v: &Val) -> Result<String, Val> {
        match v {
            Val::Str(s) => Ok((**s).clone()),
            Val::Err(e) => Err(Val::Err(e.clone())),
            _ => {
                Err(Self::errv(format!("string expected, got {}", type_name(v))))
            }
        }
    }

    // ----- stmt exec -----

    pub fn exec_block(&mut self, body: &[Stmt], env: &mut HashMap<String, Val>)
        -> Result<Option<Flow>, Val>
    {
        for s in body {
            match self.exec_stmt(s, env)? {
                // python exec_block: a stmt evaluating to
                // Refusal aborts the block [expr/assign/
                // if-cond/for-iter all propagate]; `let`
                // binds Refusals so inspect pattern works
                Flow::Val(v) => {
                    if Self::is_errv(&v) { return Err(v); }
                }
                Flow::Return(v) => return Ok(Some(Flow::Return(v))),
                Flow::Break => return Ok(Some(Flow::Break)),
                Flow::Continue => return Ok(Some(Flow::Continue)),
            }
        }
        Ok(None)
    }

    fn exec_stmt(&mut self, s: &Stmt, env: &mut HashMap<String, Val>)
        -> Result<Flow, Val>
    {
        match s {
            Stmt::Let(name, e) => {
                let v = self.eval(e, env)?;
                env.insert(name.clone(), v);
                Ok(Flow::Val(Val::Null))
            }
            Stmt::Assign(name, e) => {
                let v = self.eval(e, env)?;
                self.assign_var(name, v, env)?;
                Ok(Flow::Val(Val::Null))
            }
            Stmt::OpAssign(name, op, e) => {
                let rhs = self.eval(e, env)?;
                let cur = self.lookup(name, env).cloned()
                    .ok_or_else(|| Self::errv(format!("assign to undefined: {}", name)))?;
                if Self::is_errv(&cur) { return Ok(Flow::Val(cur)); }
                let nv = self.binop(*op, &cur, &rhs, env)?;
                if Self::is_errv(&nv) { return Ok(Flow::Val(nv)); }
                self.assign_var(name, nv, env)?;
                Ok(Flow::Val(Val::Null))
            }
            Stmt::IndexAssign(name, idxs, kind, e) => {
                let v = self.eval(e, env)?;
                let r = self.index_assign(name, idxs, *kind, v, env)?;
                Ok(Flow::Val(r))
            }
            Stmt::Expr(e) => {
                let v = self.eval(e, env)?;
                Ok(Flow::Val(v))
            }
            Stmt::Return(e) => {
                let v = self.eval(e, env)?;
                Ok(Flow::Return(v))
            }
            Stmt::If(arms, els) => {
                for (c, b) in arms {
                    let cv = self.eval(c, env)?;
                    if Self::is_errv(&cv) { return Ok(Flow::Val(cv)); }
                    if Self::truthy(&cv) {
                        if let Some(f) = self.exec_block(b, env)? {
                            return Ok(f);
                        }
                        return Ok(Flow::Val(Val::Null));
                    }
                }
                if let Some(b) = els {
                    if let Some(f) = self.exec_block(b, env)? {
                        return Ok(f);
                    }
                }
                Ok(Flow::Val(Val::Null))
            }
            Stmt::For(var, it_e, body) => {
                let it = self.eval(it_e, env)?;
                if Self::is_errv(&it) { return Ok(Flow::Val(it)); }
                // iterate; Range stays lazy [no materialize]
                match &it {
                    Val::Range(s, e, st) => {
                        let (s, e, st) = (*s, *e, *st);
                        if st == 0 {
                            return Ok(Flow::Val(Self::errv("for: range step 0")));
                        }
                        let mut i = s;
                        loop {
                            let active = if st > 0 { i < e } else { i > e };
                            if !active { break; }
                            env.insert(var.clone(), Val::Int(i));
                            match self.exec_block(body, env)? {
                                Some(Flow::Return(v)) => return Ok(Flow::Return(v)),
                                Some(Flow::Break) => break,
                                Some(Flow::Continue) => {}
                                _ => {}
                            }
                            i += st;
                        }
                    }
                    _ => {
                        let items: Vec<Val> = match &it {
                            Val::List(l) => l.borrow().clone(),
                            Val::Dict(d) => d.borrow().iter()
                                .map(|(k, _)| keyv_to_val(k)).collect(),
                            Val::Str(s) => s.chars()
                                .map(|c| Val::Str(Rc::new(c.to_string()))).collect(),
                            Val::Err(e) => return Ok(Flow::Val(Val::Err(e.clone()))),
                            _ => return Ok(Flow::Val(Self::errv("for: not iterable"))),
                        };
                        for item in items {
                            env.insert(var.clone(), item);
                            match self.exec_block(body, env)? {
                                Some(Flow::Return(v)) => return Ok(Flow::Return(v)),
                                Some(Flow::Break) => break,
                                Some(Flow::Continue) => continue,
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Flow::Val(Val::Null))
            }
            Stmt::While(c, lim, body) => {
                let lv = self.eval(lim, env)?;
                if Self::is_errv(&lv) { return Ok(Flow::Val(lv)); }
                let maxit = match &lv {
                    Val::Int(i) => *i,
                    Val::Bool(_) => {
                        return Ok(Flow::Val(Self::errv("while: limit not int")));
                    }
                    _ => return Ok(Flow::Val(Self::errv("while: limit not int"))),
                };
                if maxit < 0 {
                    return Ok(Flow::Val(Self::errv("while: negative limit")));
                }
                let mut steps: i64 = 0;
                loop {
                    let cv = self.eval(c, env)?;
                    if Self::is_errv(&cv) { return Ok(Flow::Val(cv)); }
                    if !Self::truthy(&cv) { break; }
                    if steps >= maxit {
                        return Ok(Flow::Val(Self::errv("while-limit exceeded")));
                    }
                    steps += 1;
                    match self.exec_block(body, env)? {
                        Some(Flow::Return(v)) => return Ok(Flow::Return(v)),
                        Some(Flow::Break) => break,
                        Some(Flow::Continue) => continue,
                        _ => {}
                    }
                }
                Ok(Flow::Val(Val::Null))
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
        }
    }

    fn assign_var(&mut self, name: &str, v: Val,
                  env: &mut HashMap<String, Val>) -> Result<(), Val>
    {
        if env.contains_key(name) {
            env.insert(name.to_string(), v);
        } else if self.g.contains_key(name) {
            self.g.insert(name.to_string(), v);
        } else {
            return Err(Self::errv(format!("assign to undefined: {}", name)));
        }
        Ok(())
    }

    fn lookup<'a>(&'a self, name: &str,
                 env: &'a HashMap<String, Val>) -> Option<&'a Val>
    {
        env.get(name).or_else(|| self.g.get(name))
    }

    // ----- index assign -----

    fn index_assign(&mut self, name: &str, idxs: &[Expr],
                    kind: AssignKind, v: Val,
                    env: &mut HashMap<String, Val>) -> Result<Val, Val>
    {
        let base = match self.lookup(name, env).cloned() {
            Some(b) => b,
            None => return Ok(Self::errv(format!("assign to undefined: {}", name))),
        };
        // walk intermediate containers
        let mut cur = base;
        for ix in &idxs[..idxs.len() - 1] {
            let iv = self.eval(ix, env)?;
            if Self::is_errv(&iv) { return Ok(iv); }
            cur = match &cur {
                Val::Dict(d) => {
                    let k = match DictKeyV::from_val(&iv) {
                        Some(k) => k,
                        None => return Ok(Self::errv("dict key type not allowed")),
                    };
                    d.borrow().get(&k).cloned().unwrap_or(Val::Null)
                }
                Val::List(l) => {
                    let i = match Self::as_int(&iv, "index") {
                        Ok(i) => i,
                        Err(e) => return Ok(e),
                    };
                    l.borrow().get(i as usize).cloned().unwrap_or(Val::Null)
                }
                _ => return Ok(Self::errv("index path: not a container")),
            };
        }
        let last = self.eval(&idxs[idxs.len() - 1], env)?;
        if Self::is_errv(&last) { return Ok(last); }
        match &cur {
            Val::Dict(d) => {
                let k = match DictKeyV::from_val(&last) {
                    Some(k) => k,
                    None => return Ok(Self::errv("dict key type not allowed")),
                };
                let new = match kind {
                    AssignKind::Set => v,
                    AssignKind::Arith(op) => {
                        let old = d.borrow().get(&k).cloned().unwrap_or(Val::Null);
                        self.binop(op, &old, &v, env)?
                    }
                };
                if Self::is_errv(&new) { return Ok(new); }
                d.borrow_mut().set(k, new);
                Ok(Val::Null)
            }
            Val::List(l) => {
                let i = match Self::as_int(&last, "index") {
                    Ok(i) => i,
                    Err(e) => return Ok(e),
                };
                let idx = i as usize;
                if idx >= l.borrow().len() {
                    return Ok(Self::errv("index out of range"));
                }
                let new = match kind {
                    AssignKind::Set => v,
                    AssignKind::Arith(op) => {
                        let old = l.borrow()[idx].clone();
                        self.binop(op, &old, &v, env)?
                    }
                };
                if Self::is_errv(&new) { return Ok(new); }
                l.borrow_mut()[idx] = new;
                Ok(Val::Null)
            }
            _ => Ok(Self::errv("index assign: not a container")),
        }
    }

    // ----- expr eval -----

    pub fn eval(&mut self, e: &Expr, env: &mut HashMap<String, Val>)
        -> Result<Val, Val>
    {
        match e {
            Expr::Null => Ok(Val::Null),
            Expr::Bool(b) => Ok(Val::Bool(*b)),
            Expr::Int(i) => Ok(Val::Int(*i)),
            Expr::Float(f) => Ok(Val::Float(*f)),
            Expr::Str(s) => Ok(Val::Str(Rc::new(s.clone()))),
            Expr::FStr(parts) => {
                let mut out = String::new();
                for p in parts {
                    match p {
                        FExprPart::Lit(s) => out.push_str(s),
                        FExprPart::Expr(ex) => {
                            let v = self.eval(ex, env)?;
                            if Self::is_errv(&v) { return Ok(v); }
                            out.push_str(&str_val(&v));
                        }
                    }
                }
                Ok(Val::Str(Rc::new(out)))
            }
            Expr::Var(n) => {
                match self.lookup(n, env) {
                    Some(v) => Ok(v.clone()),
                    None => {
                        // bare fn name -> first-class value
                        if let Some(f) = self.fns.get(n) {
                            return Ok(Val::Fn(f.clone()));
                        }
                        if is_builtin_name(n) || n.starts_with("core_") {
                            return Ok(Val::Builtin(n.clone()));
                        }
                        Ok(Self::errv(format!("undefined: {}", n)))
                    }
                }
            }
            Expr::List(items) => {
                let mut out = Vec::new();
                for it in items {
                    let v = self.eval(it, env)?;
                    if Self::is_errv(&v) { return Ok(v); }
                    out.push(v);
                }
                Ok(Val::List(Rc::new(RefCell::new(out))))
            }
            Expr::Dict(items) => {
                let mut out = DictV::empty();
                for (k, ve) in items {
                    let v = self.eval(ve, env)?;
                    if Self::is_errv(&v) { return Ok(v); }
                    let kv = DictKeyV::from_lit(k);
                    // dict literal: later key wins
                    out.set(kv, v);
                }
                Ok(Val::Dict(Rc::new(RefCell::new(out))))
            }
            Expr::Unary(op, x) => {
                let v = self.eval(x, env)?;
                if Self::is_errv(&v) { return Ok(v); }
                match op {
                    UnOp::Neg => match v {
                        Val::Int(i) => Ok(Val::Int(-i)),
                        Val::Float(f) => Ok(Val::Float(-f)),
                        _ => Ok(Self::errv(format!("unary -: bad type {}", type_name(&v)))),
                    },
                    UnOp::Not => Ok(Val::Bool(!Self::truthy(&v))),
                }
            }
            Expr::Binary(l, op, r) => {
                // lazy and/or
                if *op == BinOp::And {
                    let lv = self.eval(l, env)?;
                    if Self::is_errv(&lv) { return Ok(lv); }
                    if !Self::truthy(&lv) { return Ok(Val::Bool(false)); }
                    let rv = self.eval(r, env)?;
                    if Self::is_errv(&rv) { return Ok(rv); }
                    return Ok(Val::Bool(Self::truthy(&rv)));
                }
                if *op == BinOp::Or {
                    let lv = self.eval(l, env)?;
                    if Self::is_errv(&lv) { return Ok(lv); }
                    if Self::truthy(&lv) { return Ok(Val::Bool(true)); }
                    let rv = self.eval(r, env)?;
                    if Self::is_errv(&rv) { return Ok(rv); }
                    return Ok(Val::Bool(Self::truthy(&rv)));
                }
                let lv = self.eval(l, env)?;
                if Self::is_errv(&lv) { return Ok(lv); }
                let rv = self.eval(r, env)?;
                if Self::is_errv(&rv) { return Ok(rv); }
                self.binop(*op, &lv, &rv, env)
            }
            Expr::CmpChain(ops_v, cops) => {
                // operands eval lazily left-to-right, each once;
                // short-circuit on first false [python chain]
                let mut prev = self.eval(&ops_v[0], env)?;
                if Self::is_errv(&prev) { return Ok(prev); }
                for (i, cop) in cops.iter().enumerate() {
                    let cur = self.eval(&ops_v[i + 1], env)?;
                    if Self::is_errv(&cur) { return Ok(cur); }
                    let r = self.cmp_op(*cop, &prev, &cur)?;
                    if Self::is_errv(&r) { return Ok(r); }
                    if !Self::truthy(&r) { return Ok(Val::Bool(false)); }
                    prev = cur;
                }
                Ok(Val::Bool(true))
            }
            Expr::Ternary(c, a, b) => {
                let cv = self.eval(c, env)?;
                if Self::is_errv(&cv) { return Ok(cv); }
                if Self::truthy(&cv) { self.eval(a, env) } else { self.eval(b, env) }
            }
            Expr::Call(f, args_e) => {
                let fv = self.eval(f, env)?;
                if Self::is_errv(&fv) { return Ok(fv); }
                // INSPECT builtins may receive refusal args
                let inspect = matches!(&fv, Val::Builtin(n)
                    if matches!(n.as_str(),
                        "is_err" | "reason" | "to_json" | "err_code"));
                let mut args = Vec::new();
                for a in args_e {
                    let v = self.eval(a, env)?;
                    if Self::is_errv(&v) && !inspect { return Ok(v); }
                    args.push(v);
                }
                self.call_value(&fv, args, env)
            }
            Expr::Index(base, ix) => {
                let bv = self.eval(base, env)?;
                if Self::is_errv(&bv) { return Ok(bv); }
                let iv = self.eval(ix, env)?;
                if Self::is_errv(&iv) { return Ok(iv); }
                self.index_get(&bv, &iv)
            }
            Expr::Slice(base, a, b, c) => {
                let bv = self.eval(base, env)?;
                if Self::is_errv(&bv) { return Ok(bv); }
                let av = match a { Some(x) => { let v = self.eval(x, env)?; if Self::is_errv(&v) { return Ok(v); } Some(v) } None => None };
                let bv2 = match b { Some(x) => { let v = self.eval(x, env)?; if Self::is_errv(&v) { return Ok(v); } Some(v) } None => None };
                let cv = match c { Some(x) => { let v = self.eval(x, env)?; if Self::is_errv(&v) { return Ok(v); } Some(v) } None => None };
                self.slice_get(&bv, av.as_ref(), bv2.as_ref(), cv.as_ref())
            }
            Expr::Method(base, m, args_e) => {
                let bv = self.eval(base, env)?;
                if Self::is_errv(&bv) { return Ok(bv); }
                // method-call resolves BUILTIN names only
                let inspect = matches!(m.as_str(),
                    "is_err" | "reason" | "to_json" | "err_code");
                let mut args = vec![bv];
                for a in args_e {
                    let v = self.eval(a, env)?;
                    if Self::is_errv(&v) && !inspect { return Ok(v); }
                    args.push(v);
                }
                match self.call_builtin(m, args) {
                    Some(r) => Ok(r),
                    None => Ok(Self::errv(format!("undefined fn: {}", m))),
                }
            }
        }
    }

    fn index_get(&mut self, bv: &Val, iv: &Val) -> Result<Val, Val> {
        match bv {
            Val::List(l) => {
                let i = match Self::as_int(iv, "index") {
                    Ok(i) => i, Err(e) => return Ok(e),
                };
                if i < 0 || i as usize >= l.borrow().len() {
                    return Ok(Self::errv("index out of range"));
                }
                Ok(l.borrow()[i as usize].clone())
            }
            Val::Dict(d) => {
                let k = match DictKeyV::from_val(iv) {
                    Some(k) => k,
                    None => return Ok(Self::errv("dict key type not allowed")),
                };
                Ok(d.borrow().get(&k).cloned().unwrap_or(Val::Null))
            }
            Val::Str(s) => {
                let i = match Self::as_int(iv, "index") {
                    Ok(i) => i, Err(e) => return Ok(e),
                };
                let chars: Vec<char> = s.chars().collect();
                if i < 0 || i as usize >= chars.len() {
                    return Ok(Self::errv("index out of range"));
                }
                Ok(Val::Str(Rc::new(chars[i as usize].to_string())))
            }
            Val::Err(e) => Ok(Val::Err(e.clone())),
            _ => Ok(Self::errv(format!("index: bad type {}", type_name(bv)))),
        }
    }

    fn slice_get(&mut self, bv: &Val, a: Option<&Val>,
                 b: Option<&Val>, c: Option<&Val>) -> Result<Val, Val>
    {
        // slice(x,a,b) builtin is 2-3 args; index syntax
        // x[a:b:c] supports step. negative step -> reverse.
        match bv {
            Val::List(_) | Val::Str(_) => {}
            Val::Err(e) => return Ok(Val::Err(e.clone())),
            _ => return Ok(Self::errv(format!("slice: bad type {}", type_name(bv)))),
        }
        // normalize bounds per python slice semantics
        let opt_int = |v: Option<&Val>| -> Result<Option<i64>, Val> {
            match v {
                None => Ok(None),
                Some(Val::Int(i)) => Ok(Some(*i)),
                Some(Val::Bool(_)) => Err(Self::errv("slice: index not int")),
                Some(Val::Err(e)) => Err(Val::Err(e.clone())),
                Some(_) => Err(Self::errv("slice: index not int")),
            }
        };
        let ai = opt_int(a)?;
        let bi = opt_int(b)?;
        let ci = opt_int(c)?;
        // apply
        match bv {
            Val::List(l) => {
                let v = l.borrow();
                let n = v.len() as i64;
                let (s, e2, st) = norm_slice(ai, bi, ci, n)?;
                let mut out = Vec::new();
                if st > 0 {
                    let mut i = s;
                    while i < e2 { out.push(v[i as usize].clone()); i += st; }
                } else {
                    let mut i = s;
                    while i > e2 { out.push(v[i as usize].clone()); i += st; }
                }
                Ok(Val::List(Rc::new(RefCell::new(out))))
            }
            Val::Str(s) => {
                let chars: Vec<char> = s.chars().collect();
                let n = chars.len() as i64;
                let (s0, e2, st) = norm_slice(ai, bi, ci, n)?;
                let mut out = String::new();
                if st > 0 {
                    let mut i = s0;
                    while i < e2 { out.push(chars[i as usize]); i += st; }
                } else {
                    let mut i = s0;
                    while i > e2 { out.push(chars[i as usize]); i += st; }
                }
                Ok(Val::Str(Rc::new(out)))
            }
            Val::Dict(_) => Ok(Self::errv("slice: dict has no slicing")),
            _ => unreachable!(),
        }
    }

    // ----- calls -----

    fn call_value(&mut self, fv: &Val, args: Vec<Val>,
                  env: &mut HashMap<String, Val>) -> Result<Val, Val>
    {
        match fv {
            Val::Fn(f) => self.invoke_user(f, args, env),
            Val::Builtin(n) => Ok(self.call_builtin(&n, args)
                .unwrap_or_else(|| Self::errv(format!("undefined fn: {}", n)))),
            Val::Err(e) => Ok(Val::Err(e.clone())),
            _ => {
                // builtins are resolved at Var eval? No --
                // python-kin resolves builtin names at call
                // time via name. Var('len') returns what?
                // In python impl name lookup checks BUILTINS
                // first. Mirror: Var eval should have returned
                // a builtin marker. We handle builtin names in
                // call_builtin via a sentinel -- see Var eval
                // below which returns Val::Builtin(name).
                Ok(Self::errv("not callable"))
            }
        }
    }

    pub fn invoke_user(&mut self, f: &Rc<FnDef>, args: Vec<Val>,
                       env: &mut HashMap<String, Val>) -> Result<Val, Val>
    {
        // arity: required params = those without defaults
        let required = f.params.iter().enumerate()
            .filter(|(i, _)| f.defaults.get(*i).map_or(true, |d| d.is_none()))
            .count();
        if args.len() < required {
            return Ok(Self::errv(format!("{}: arity", f.name)));
        }
        if f.vararg.is_none() && args.len() > f.params.len() {
            return Ok(Self::errv(format!("{}: arity", f.name)));
        }
        let mut inner: HashMap<String, Val> = HashMap::new();
        for (i, p) in f.params.iter().enumerate() {
            if i < args.len() {
                inner.insert(p.clone(), args[i].clone());
            } else if let Some(Some(d)) = f.defaults.get(i) {
                // defaults eval in GLOBAL env [python parity]
                let mut genv = std::mem::take(&mut self.g);
                let dv = self.eval(d, &mut genv)?;
                self.g = genv;
                inner.insert(p.clone(), dv);
            } else {
                inner.insert(p.clone(), Val::Null);
            }
        }
        if let Some(va) = &f.vararg {
            let rest: Vec<Val> = args.iter().skip(f.params.len()).cloned().collect();
            inner.insert(va.clone(), Val::List(Rc::new(RefCell::new(rest))));
        }
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Ok(Self::errv("recursion-limit"));
        }
        let r = self.exec_block(&f.body, &mut inner);
        self.depth -= 1;
        match r {
            Ok(Some(Flow::Return(v))) => Ok(v),
            Ok(Some(Flow::Break)) => Ok(Self::errv("break outside loop")),
            Ok(Some(Flow::Continue)) => Ok(Self::errv("continue outside loop")),
            Ok(_) => Ok(Val::Null),
            Err(e) => Ok(e), // Val::Err propagates as value
        }
    }

    // ----- binary ops -----

    fn binop(&mut self, op: BinOp, a: &Val, b: &Val,
             _env: &mut HashMap<String, Val>) -> Result<Val, Val>
    {
        // sticky
        if Self::is_errv(a) { return Ok(a.clone()); }
        if Self::is_errv(b) { return Ok(b.clone()); }
        match op {
            BinOp::Add => self.arith(a, b, "+"),
            BinOp::Sub => self.arith(a, b, "-"),
            BinOp::Mul => self.arith(a, b, "*"),
            BinOp::Div => self.arith_div(a, b, false),
            BinOp::FDiv => self.arith_div(a, b, true),
            BinOp::Mod => self.arith_mod(a, b),
            _ => unreachable!(),
        }
    }

    fn is_num_val(v: &Val) -> bool {
        matches!(v, Val::Int(_) | Val::Float(_))
    }

    fn arith(&mut self, a: &Val, b: &Val, sym: &str) -> Result<Val, Val> {
        // string concat on +
        if sym == "+" {
            if let (Val::Str(x), Val::Str(y)) = (a, b) {
                return Ok(Val::Str(Rc::new(format!("{}{}", x, y))));
            }
            if let (Val::List(x), Val::List(y)) = (a, b) {
                let mut out = x.borrow().clone();
                out.extend(y.borrow().iter().cloned());
                return Ok(Val::List(Rc::new(RefCell::new(out))));
            }
        }
        // python type(v).__name__ for _num refusals
        fn py_tn(v: &Val) -> &'static str {
            match v {
                Val::Null => "NoneType", Val::Bool(_) => "bool",
                Val::Int(_) => "int", Val::Float(_) => "float",
                Val::Str(_) => "str", Val::List(_) => "list",
                Val::Dict(_) => "dict", Val::Range(..) => "range",
                Val::Fn(_) | Val::Builtin(_) => "function",
                Val::Err(_) => "err",
            }
        }
        // repeat count: python int(v) -- trunc toward
        // zero; bool counts as 1/0
        fn rep_n(v: &Val) -> Option<i64> {
            match v {
                Val::Int(i) => Some(*i),
                Val::Float(f) => Some(*f as i64),
                Val::Bool(b) => Some(if *b {1} else {0}),
                _ => None,
            }
        }
        if sym == "*" {
            // str*num, num*str, list*num, num*list
            let (unit, n, is_str) = match (a, b) {
                (Val::Str(_), _) | (_, Val::Str(_)) => {
                    let (u, nv) = if matches!(a, Val::Str(_)) {
                        (a, b) } else { (b, a) };
                    (u, rep_n(nv), true)
                }
                (Val::List(_), _) | (_, Val::List(_)) => {
                    let (u, nv) = if matches!(a, Val::List(_)) {
                        (a, b) } else { (b, a) };
                    (u, rep_n(nv), false)
                }
                _ => (a, None, false),
            };
            if let Some(n) = n {
                if n <= 0 {
                    return Ok(if is_str {
                        Val::Str(Rc::new(String::new()))
                    } else {
                        Val::List(Rc::new(RefCell::new(Vec::new())))
                    });
                }
                if is_str {
                    if let Val::Str(s) = unit {
                        return Ok(Val::Str(Rc::new(s.repeat(n as usize))));
                    }
                } else if let Val::List(l) = unit {
                    let items = l.borrow().clone();
                    let mut out = Vec::with_capacity(
                        items.len().saturating_mul(n as usize));
                    for _ in 0..n { out.extend(items.iter().cloned()); }
                    return Ok(Val::List(Rc::new(RefCell::new(out))));
                }
            }
        }
        // _num gate: python checks va then vb
        for v in [a, b] {
            if Self::is_errv(v) { return Ok(v.clone()); }
            if !Self::is_num_val(v) {
                return Ok(Self::errv(format!(
                    "number expected, got {}", py_tn(v))));
            }
        }
        // int-preserving arithmetic
        match (a, b) {
            (Val::Int(x), Val::Int(y)) => {
                let r = match sym {
                    "+" => x.wrapping_add(*y),
                    "-" => x.wrapping_sub(*y),
                    "*" => x.wrapping_mul(*y),
                    _ => unreachable!(),
                };
                Ok(Val::Int(r))
            }
            _ => {
                let x = Self::num(a, "number")?;
                let y = Self::num(b, "number")?;
                let r = match sym {
                    "+" => x + y, "-" => x - y, "*" => x * y,
                    _ => unreachable!(),
                };
                if !r.is_finite() {
                    return Ok(Self::errv("non-finite result"));
                }
                Ok(num_to_val(r))
            }
        }
    }

    fn num_gate(v: &Val) -> Result<(), Val> {
        if Self::is_errv(v) { return Err(v.clone()); }
        if !Self::is_num_val(v) {
            let tn = match v {
                Val::Null => "NoneType", Val::Bool(_) => "bool",
                Val::Int(_) => "int", Val::Float(_) => "float",
                Val::Str(_) => "str", Val::List(_) => "list",
                Val::Dict(_) => "dict", Val::Range(..) => "range",
                Val::Fn(_) | Val::Builtin(_) => "function",
                Val::Err(_) => "err",
            };
            return Err(Self::errv(format!(
                "number expected, got {}", tn)));
        }
        Ok(())
    }

    fn arith_div(&mut self, a: &Val, b: &Val, floor: bool)
        -> Result<Val, Val>
    {
        Self::num_gate(a)?;
        Self::num_gate(b)?;
        if let (Val::Int(x), Val::Int(y)) = (a, b) {
            if *y == 0 {
                return Ok(Self::errv("div-zero"));
            }
            if floor {
                // oracle: int(math.floor(na/nb)) --
                // FLOAT division even for ints
                // [precision loss >2^53 is oracle
                // behavior, replicated]
                let r = (*x as f64 / *y as f64).floor();
                return Ok(Val::Int(r as i64));
            }
            let r = *x as f64 / *y as f64;
            if !r.is_finite() {
                return Ok(Self::errv("non-finite result"));
            }
            return Ok(num_to_val(r));
        }
        let x = Self::num(a, "number")?;
        let y = Self::num(b, "number")?;
        if y == 0.0 { return Ok(Self::errv("div-zero")); }
        if floor {
            // python int(math.floor(na/nb)) -> Int
            let r = (x / y).floor();
            if !r.is_finite() {
                return Ok(Self::errv("non-finite result"));
            }
            return Ok(Val::Int(r as i64));
        }
        let r = x / y;
        if !r.is_finite() {
            return Ok(Self::errv("non-finite result"));
        }
        Ok(num_to_val(r))
    }

    fn arith_mod(&mut self, a: &Val, b: &Val) -> Result<Val, Val> {
        Self::num_gate(a)?;
        Self::num_gate(b)?;
        if let (Val::Int(x), Val::Int(y)) = (a, b) {
            if *y == 0 { return Ok(Self::errv("mod-zero")); }
            // python %: sign of divisor [floor-mod],
            // rem_euclid is always >=0 -> adjust
            let mut r = x.rem_euclid(*y);
            if r != 0 && ((r < 0) != (*y < 0)) { r += *y; }
            return Ok(Val::Int(r));
        }
        let x = Self::num(a, "number")?;
        let y = Self::num(b, "number")?;
        if y == 0.0 { return Ok(Self::errv("mod-zero")); }
        // python % is floor-mod [sign of divisor],
        // not fmod; normalize -0.0 -> 0.0
        let mut r = x % y;
        if r != 0.0 && ((r < 0.0) != (y < 0.0)) {
            r += y;
        }
        if r == 0.0 { r = 0.0; }
        if !r.is_finite() {
            return Ok(Self::errv("non-finite result"));
        }
        Ok(num_to_val(r))
    }

    // ----- comparisons -----

    fn cmp_op(&mut self, op: CmpOp, a: &Val, b: &Val) -> Result<Val, Val> {
        if Self::is_errv(a) { return Ok(a.clone()); }
        if Self::is_errv(b) { return Ok(b.clone()); }
        match op {
            CmpOp::Eq => Ok(Val::Bool(val_eq(a, b))),
            CmpOp::NotEq => Ok(Val::Bool(!val_eq(a, b))),
            CmpOp::Lt | CmpOp::LtEq | CmpOp::Gt | CmpOp::GtEq => {
                self.cmp_order(op, a, b)
            }
            CmpOp::In => self.contains_op(a, b),
            CmpOp::NotIn => {
                let r = self.contains_op(a, b)?;
                if Self::is_errv(&r) { return Ok(r); }
                Ok(Val::Bool(!Self::truthy(&r)))
            }
        }
    }

    fn cmp_order(&mut self, op: CmpOp, a: &Val, b: &Val)
        -> Result<Val, Val>
    {
        // numbers compare numerically; strings lexically;
        // bool/number mix REFUSES [spec: cmpop bool/number
        // ordering refusal]; other mixes refuse
        let an = Self::is_num_val(a);
        let bn = Self::is_num_val(b);
        if an && bn {
            let x = Self::num(a, "number")?;
            let y = Self::num(b, "number")?;
            let r = match op {
                CmpOp::Lt => x < y, CmpOp::LtEq => x <= y,
                CmpOp::Gt => x > y, CmpOp::GtEq => x >= y,
                _ => unreachable!(),
            };
            return Ok(Val::Bool(r));
        }
        if let (Val::Str(x), Val::Str(y)) = (a, b) {
            let r = match op {
                CmpOp::Lt => x < y, CmpOp::LtEq => x <= y,
                CmpOp::Gt => x > y, CmpOp::GtEq => x >= y,
                _ => unreachable!(),
            };
            return Ok(Val::Bool(r));
        }
        // bool vs number ordering -> refuse
        if matches!(a, Val::Bool(_)) || matches!(b, Val::Bool(_)) {
            return Ok(Self::errv("compare: bool/number mix"));
        }
        // python: any ordering failure -> 'compare error'
        Ok(Self::errv("compare error"))
    }

    fn contains_op(&mut self, needle: &Val, hay: &Val)
        -> Result<Val, Val>
    {
        match hay {
            Val::Str(s) => {
                let n = Self::sval(needle)?;
                Ok(Val::Bool(s.contains(&n)))
            }
            Val::List(l) => {
                Ok(Val::Bool(l.borrow().iter().any(|v| val_eq(v, needle))))
            }
            Val::Dict(d) => {
                let k = match DictKeyV::from_val(needle) {
                    Some(k) => k,
                    None => return Ok(Self::errv("in: bad key type")),
                };
                Ok(Val::Bool(d.borrow().get(&k).is_some()))
            }
            Val::Range(s, e, st) => {
                let n = match needle {
                    Val::Int(i) => *i,
                    _ => return Ok(Self::errv("in range: not int")),
                };
                // python range membership: (n-start) % step == 0
                // and within bounds
                let in_range = if *st > 0 {
                    n >= *s && n < *e
                } else {
                    n <= *s && n > *e
                };
                let member = in_range && (*st != 0)
                    && (n - *s) % *st == 0;
                Ok(Val::Bool(member))
            }
            _ => Ok(Self::errv(format!("in: bad type {}", type_name(hay)))),
        }
    }

    // ----- builtin dispatch -----

    // builtin names callable as Var -> Val::Builtin handled
    // in eval Var; see below. core_* -> loud refusal.

    pub fn call_builtin(&mut self, name: &str, args: Vec<Val>)
        -> Option<Val>
    {
        if !self.prof_on {
            return Some(if name.starts_with("core_") {
                self.core_edge(name, args)
            } else {
                self.builtin(name, args)
            });
        }
        let t = Instant::now();
        let r = if name.starts_with("core_") {
            self.core_edge(name, args)
        } else {
            self.builtin(name, args)
        };
        let e = self.prof.entry(name.to_string())
            .or_insert((0, 0));
        e.0 += 1;
        e.1 += t.elapsed().as_nanos();
        Some(r)
    }

    fn builtin(&mut self, name: &str, args: Vec<Val>) -> Val {
        // sticky refusals propagate -- except the INSPECT
        // surface which exists to receive refusals
        // [python _INSPECT: is_err reason to_json err_code]
        const INSPECT: &[&str] =
            &["is_err", "reason", "to_json", "err_code"];
        if !INSPECT.contains(&name) {
            if let Some(e) = Self::sticky(&args) { return e; }
        }
        self.builtin_inner(name, args)
    }

    fn builtin_inner(&mut self, name: &str, args: Vec<Val>) -> Val {
        use Val::*;
        if let Some(e) = arity_gate(name, &args) { return e; }
        macro_rules! arity {
            ($n:expr) => {
                if args.len() != $n {
                    return Self::errv(format!("{}: arity {}", name, args.len()));
                }
            };
        }
        macro_rules! ret_err {
            ($e:expr) => { return $e };
        }
        match name {
            "len" => {
                arity!(1);
                match &args[0] {
                    Str(s) => Int(s.chars().count() as i64),
                    List(l) => Int(l.borrow().len() as i64),
                    Dict(d) => Int(d.borrow().len() as i64),
                    Range(s, e, st) => Int(range_len(*s, *e, *st)),
                    Err(e) => Err(e.clone()),
                    _ => Self::errv("len: bad type"),
                }
            }
            "str" => {
                arity!(1);
                Str(Rc::new(str_val(&args[0])))
            }
            "repr" => {
                arity!(1);
                Str(Rc::new(repr_val(&args[0])))
            }
            "num" => {
                arity!(1);
                match &args[0] {
                    Bool(_) => Self::errv("num: bool"),
                    Int(_) | Float(_) => args[0].clone(),
                    Str(s) => match s.parse::<f64>() {
                        Ok(f) if f.is_finite() => num_to_val(f),
                        _ => Self::errv("num: bad"),
                    },
                    _ => Self::errv("num: bad"),
                }
            }
            "int" => {
                arity!(1);
                match &args[0] {
                    Bool(_) => Self::errv("int: bool"),
                    Int(i) => Int(*i),
                    Float(f) => Int(*f as i64),
                    Str(s) => match s.parse::<f64>() {
                        Ok(f) => Int(f as i64),
                        Result::Err(_) => Self::errv("int: bad"),
                    },
                    _ => Self::errv("int: bad"),
                }
            }
            "float" => {
                arity!(1);
                match &args[0] {
                    Bool(_) => Self::errv("float: bool"),
                    Int(i) => Float(*i as f64),
                    Float(f) => Float(*f),
                    Str(s) => match s.parse::<f64>() {
                        Ok(f) if f.is_finite() => Float(f),
                        _ => Self::errv("float: bad"),
                    },
                    _ => Self::errv("float: bad"),
                }
            }
            "floor" => {
                arity!(1);
                match Self::num(&args[0], "floor") {
                    Ok(f) => Int(f.floor() as i64),
                    Result::Err(e) => e,
                }
            }
            "ceil" => {
                arity!(1);
                match Self::num(&args[0], "ceil") {
                    Ok(f) => Int(f.ceil() as i64),
                    Result::Err(e) => e,
                }
            }
            "abs" => {
                arity!(1);
                match &args[0] {
                    Int(i) => Int(i.abs()),
                    Float(f) => Float(f.abs()),
                    _ => match Self::num(&args[0], "abs") {
                        Ok(f) => Float(f.abs()),
                        Result::Err(e) => e,
                    },
                }
            }
            "min" | "max" => {
                // python: min(a,b,...) OR min([a,b,...]) --
                // single list arg unwraps to elements
                let elems: Vec<Val> = if args.len() == 1 {
                    match &args[0] {
                        List(l) => l.borrow().clone(),
                        v => vec![v.clone()],
                    }
                } else { args.clone() };
                if elems.is_empty() {
                    return Self::errv(format!("{}: empty", name));
                }
                let mut best = elems[0].clone();
                for a in &elems[1..] {
                    match cmp_order_val(&best, a) {
                        Some(Ordering::Less) => {
                            if name == "max" { best = a.clone(); }
                        }
                        Some(Ordering::Greater) => {
                            if name == "min" { best = a.clone(); }
                        }
                        Some(Ordering::Equal) => {}
                        None => {
                            // mixed types: python min() raises;
                            // kin refuses
                            return Self::errv(format!("{}: bad types", name));
                        }
                    }
                }
                if let Float(f) = best {
                    if !f.is_finite() {
                        return Self::errv(format!("{}: non-finite", name));
                    }
                }
                best
            }
            "sum" => {
                arity!(1);
                match &args[0] {
                    List(l) => {
                        let mut acc = 0i64;
                        let mut isf = false;
                        let mut facc = 0.0f64;
                        for v in l.borrow().iter() {
                            match v {
                                Int(i) => { if isf { facc += *i as f64; } else { acc = acc.wrapping_add(*i); } }
                                Float(f) => { if !isf { isf = true; facc = acc as f64; } facc += f; }
                                _ => return Self::errv("sum: bad element"),
                            }
                        }
                        if isf { num_to_val(facc) } else { Int(acc) }
                    }
                    _ => Self::errv("sum: not list"),
                }
            }
            "sort" => {
                arity!(1);
                match &args[0] {
                    List(l) => {
                        let mut v = l.borrow().clone();
                        // stable sort by cmp_order_val
                        let mut errv = None;
                        v.sort_by(|a, b| {
                            match cmp_order_val(a, b) {
                                Some(o) => o,
                                None => { errv = Some(()); Ordering::Equal }
                            }
                        });
                        if errv.is_some() { return Self::errv("sort: bad types"); }
                        List(Rc::new(RefCell::new(v)))
                    }
                    _ => Self::errv("sort: not list"),
                }
            }
            "range" => {
                if args.is_empty() || args.len() > 3 {
                    return Self::errv("range: arity");
                }
                let mut rargs: Vec<i64> = Vec::new();
                for a in &args {
                    match a {
                        Int(i) => rargs.push(*i),
                        _ => return Self::errv("range: not int"),
                    }
                }
                let (s, e, st) = match rargs.len() {
                    1 => (0, rargs[0], 1),
                    2 => (rargs[0], rargs[1], 1),
                    _ => {
                        if rargs[2] == 0 { return Self::errv("range: zero step"); }
                        (rargs[0], rargs[1], rargs[2])
                    }
                };
                Range(s, e, st)
            }
            "push" => {
                arity!(2);
                match &args[0] {
                    List(l) => { l.borrow_mut().push(args[1].clone()); args[0].clone() }
                    _ => Self::errv("push: not list"),
                }
            }
            "pop" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("pop: arity");
                }
                match &args[0] {
                    List(l) => {
                        let mut b = l.borrow_mut();
                        if b.is_empty() { return Self::errv("pop: empty"); }
                        if args.len() == 1 {
                            b.pop().unwrap()
                        } else {
                            let i = match Self::as_int(&args[1], "pop") {
                                Ok(i) => i, Result::Err(e) => return e,
                            };
                            let idx = if i < 0 { b.len() as i64 + i } else { i };
                            if idx < 0 || idx as usize >= b.len() {
                                return Self::errv("pop: index");
                            }
                            b.remove(idx as usize)
                        }
                    }
                    _ => Self::errv("pop: not list"),
                }
            }
            "keys" => {
                arity!(1);
                match &args[0] {
                    Dict(d) => List(Rc::new(RefCell::new(
                        d.borrow().iter().map(|(k, _)| keyv_to_val(k)).collect()))),
                    _ => Self::errv("keys: not dict"),
                }
            }
            "values" => {
                arity!(1);
                match &args[0] {
                    Dict(d) => List(Rc::new(RefCell::new(
                        d.borrow().iter().map(|(_, v)| v.clone()).collect()))),
                    _ => Self::errv("values: not dict"),
                }
            }
            "items" => {
                arity!(1);
                match &args[0] {
                    Dict(d) => List(Rc::new(RefCell::new(
                        d.borrow().iter().map(|(k, v)| {
                            List(Rc::new(RefCell::new(vec![
                                keyv_to_val(k), v.clone()])))
                        }).collect()))),
                    _ => Self::errv("items: not dict"),
                }
            }
            "has" => {
                arity!(2);
                match &args[0] {
                    Dict(d) => {
                        let k = match DictKeyV::from_val(&args[1]) {
                            Some(k) => k,
                            None => return Self::errv("has: bad key"),
                        };
                        Bool(d.borrow().get(&k).is_some())
                    }
                    _ => Bool(false), // python: has(non-dict) -> False? check
                }
            }
            "get" => {
                if args.len() < 2 || args.len() > 3 {
                    return Self::errv("get: arity");
                }
                let def = args.get(2).cloned().unwrap_or(Val::Null);
                match &args[0] {
                    Dict(d) => {
                        let k = match DictKeyV::from_val(&args[1]) {
                            Some(k) => k,
                            None => return def,
                        };
                        d.borrow().get(&k).cloned().unwrap_or(def)
                    }
                    _ => def, // dict-only gotcha: non-dict -> default
                }
            }
            "set" => {
                arity!(3);
                match &args[0] {
                    Dict(d) => {
                        let k = match DictKeyV::from_val(&args[1]) {
                            Some(k) => k,
                            None => return Self::errv("set: key type not allowed"),
                        };
                        d.borrow_mut().set(k, args[2].clone());
                        args[2].clone()
                    }
                    _ => Self::errv("set: not dict"),
                }
            }
            "del" => {
                arity!(2);
                match &args[0] {
                    Dict(d) => {
                        let k = match DictKeyV::from_val(&args[1]) {
                            Some(k) => k,
                            None => return Self::errv("del: bad key"),
                        };
                        d.borrow_mut().del(&k);
                        Bool(true)
                    }
                    _ => Self::errv("del: not dict"),
                }
            }
            "join" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("join: arity");
                }
                let sep = if args.len() == 2 {
                    match Self::sval(&args[1]) { Ok(s) => s, Result::Err(e) => return e }
                } else { String::new() };
                match &args[0] {
                    List(l) => {
                        let parts: Vec<String> = l.borrow().iter()
                            .map(str_val).collect();
                        Str(Rc::new(parts.join(&sep)))
                    }
                    _ => Self::errv("join: not list"),
                }
            }
            "split" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("split: arity");
                }
                let s = match Self::sval(&args[0]) { Ok(s) => s, Result::Err(e) => return e };
                if args.len() == 1 {
                    return List(Rc::new(RefCell::new(
                        s.split_whitespace()
                            .map(|x| Str(Rc::new(x.to_string()))).collect())));
                }
                let sep = match Self::sval(&args[1]) { Ok(s) => s, Result::Err(e) => return e };
                // python split with sep; kin returns list
                List(Rc::new(RefCell::new(
                    s.split(&sep).map(|x| Str(Rc::new(x.to_string()))).collect())))
            }
            "strip" => {
                arity!(1);
                match Self::sval(&args[0]) {
                    Ok(s) => Str(Rc::new(s.trim().to_string())),
                    Result::Err(e) => e,
                }
            }
            "lower" => {
                arity!(1);
                match Self::sval(&args[0]) {
                    Ok(s) => Str(Rc::new(s.to_lowercase())),
                    Result::Err(e) => e,
                }
            }
            "upper" => {
                arity!(1);
                match Self::sval(&args[0]) {
                    Ok(s) => Str(Rc::new(s.to_uppercase())),
                    Result::Err(e) => e,
                }
            }
            "replace" => {
                arity!(3);
                let s = match Self::sval(&args[0]) { Ok(s) => s, Result::Err(e) => return e };
                let a = match Self::sval(&args[1]) { Ok(s) => s, Result::Err(e) => return e };
                let b = match Self::sval(&args[2]) { Ok(s) => s, Result::Err(e) => return e };
                Str(Rc::new(s.replace(&a, &b)))
            }
            "starts" => {
                arity!(2);
                let s = match Self::sval(&args[0]) { Ok(s) => s, Result::Err(e) => return e };
                let p = match Self::sval(&args[1]) { Ok(s) => s, Result::Err(e) => return e };
                Bool(s.starts_with(&p))
            }
            "ends" => {
                arity!(2);
                let s = match Self::sval(&args[0]) { Ok(s) => s, Result::Err(e) => return e };
                let p = match Self::sval(&args[1]) { Ok(s) => s, Result::Err(e) => return e };
                Bool(s.ends_with(&p))
            }
            "contains" => {
                arity!(2);
                // python `in`: str->substring, list->elem,
                // dict->key membership
                match &args[0] {
                    Val::List(l) => Bool(l.borrow().iter()
                        .any(|x| val_eq(x, &args[1]))),
                    Val::Dict(d) => {
                        let k = match DictKeyV::from_val(&args[1]) {
                            Some(k) => k,
                            None => return Self::errv(
                                "unhashable type"),
                        };
                        Bool(d.borrow().get(&k).is_some())
                    }
                    _ => {
                        let s = match Self::sval(&args[0]) {
                            Ok(s) => s, Result::Err(e) => return e };
                        let sub = match Self::sval(&args[1]) {
                            Ok(s) => s, Result::Err(e) => return e };
                        Bool(s.contains(&sub))
                    }
                }
            }
            "find" => {
                if args.len() < 2 || args.len() > 3 {
                    return Self::errv("find: arity");
                }
                let s = match Self::sval(&args[0]) { Ok(s) => s, Result::Err(e) => return e };
                let sub = match Self::sval(&args[1]) { Ok(s) => s, Result::Err(e) => return e };
                let start = if args.len() == 3 {
                    match Self::as_int(&args[2], "find") { Ok(i) => i as usize, Result::Err(e) => return e }
                } else { 0 };
                {
                    let chars: Vec<char> = s.chars().collect();
                    let subc: Vec<char> = sub.chars().collect();
                    if subc.is_empty() {
                        return Int(start.min(chars.len()) as i64);
                    }
                    let mut found = -1i64;
                    let mut i = start.max(0) as usize;
                    while i + subc.len() <= chars.len() {
                        if chars[i..i + subc.len()] == subc[..] {
                            found = i as i64;
                            break;
                        }
                        i += 1;
                    }
                    Int(found)
                }
            }
            "slice" => {
                // builtin slice(x,a,b) 2-3 args [no step]
                if args.len() < 2 || args.len() > 3 {
                    return Self::errv("slice: arity");
                }
                let a = Some(args[1].clone());
                let b = if args.len() == 3 { Some(args[2].clone()) } else { None };
                match self.slice_get(&args[0], a.as_ref(), b.as_ref(), None) {
                    Ok(v) => v,
                    Result::Err(e) => e,
                }
            }
            "ord" => {
                arity!(1);
                match &args[0] {
                    Str(s) if s.chars().count() == 1 => {
                        Int(s.chars().next().unwrap() as i64)
                    }
                    _ => Self::errv("ord: bad"),
                }
            }
            "chr" => {
                arity!(1);
                match Self::as_int(&args[0], "chr") {
                    Ok(n) => match char::from_u32(n as u32) {
                        Some(c) => Str(Rc::new(c.to_string())),
                        None => Self::errv("chr: bad"),
                    },
                    Result::Err(e) => e,
                }
            }
            "utf8" => {
                arity!(1);
                match Self::sval(&args[0]) {
                    Ok(s) => List(Rc::new(RefCell::new(
                        s.bytes().map(|b| Int(b as i64)).collect()))),
                    Result::Err(e) => e,
                }
            }
            "is_num" => Bool(matches!(args[0], Int(_) | Float(_))),
            "is_str" => Bool(matches!(args[0], Str(_))),
            "is_list" => Bool(matches!(args[0], List(_))),
            "is_dict" => Bool(matches!(args[0], Dict(_))),
            "is_null" => Bool(matches!(args[0], Null)),
            "is_bool" => Bool(matches!(args[0], Bool(_))),
            "is_err" => Bool(matches!(args[0], Err(_))),
            "type" => Str(Rc::new(match &args[0] {
                Err(_) => "refusal".to_string(),
                _ => type_name(&args[0]).to_string(),
            })),
            "err" => {
                if args.is_empty() || args.len() > 2 {
                    Self::errv("err: arity")
                } else if args.len() == 2 {
                    Self::errv_code(&str_val(&args[0]), &str_val(&args[1]))
                } else {
                    Self::errv(str_val(&args[0]))
                }
            }
            "reason" => {
                arity!(1);
                match &args[0] {
                    Err(e) => Str(Rc::new(e.reason.clone())),
                    _ => Str(Rc::new(String::new())),
                }
            }
            "err_code" => {
                arity!(1);
                match &args[0] {
                    Err(e) => match &e.code {
                        Some(c) => Str(Rc::new(c.clone())),
                        None => Null,
                    },
                    _ => Null,
                }
            }
            "assert" => {
                if args.is_empty() || args.len() > 2 {
                    Self::errv("assert: arity")
                } else if Self::truthy(&args[0]) {
                    Bool(true)
                } else {
                    match args.get(1) {
                        Some(m) => Self::errv(format!("assert: {}", str_val(m))),
                        None => Self::errv("assert"),
                    }
                }
            }
            "to_json" => {
                arity!(1);
                // refusal -> {"error": reason}; non-str dict
                // key -> error json [typed-key emit boundary]
                match &args[0] {
                    Err(e) => Str(Rc::new(format!(
                        "{{\"error\": {}}}",
                        serde_json::to_string(&e.reason).unwrap()))),
                    Dict(d) => {
                        let bad = d.borrow().iter().any(|(k, _)| {
                            !matches!(k, DictKeyV::Str(_))
                        });
                        if bad {
                            Str(Rc::new("{\"error\": \"to_json: non-string dict key\"}".into()))
                        } else {
                            Str(Rc::new(to_json(&args[0])))
                        }
                    }
                    _ => Str(Rc::new(to_json(&args[0]))),
                }
            }
            "json" => {
                arity!(1);
                match Self::sval(&args[0]) {
                    Ok(s) => match serde_json::from_str::<serde_json::Value>(&s) {
                        Ok(v) if json_finite(&v) => json_v_to_val(&v),
                        _ => Self::errv("json_parse: bad"),
                    },
                    Result::Err(e) => e,
                }
            }
            "xor" | "band" | "bor" | "bnot" | "shl" | "shr" => {
                self.bitop(name, &args)
            }
            // regex edges -- need a regex engine; scaffold:
            // loud not-ported until regex crate lands
            "sqrt" | "exp" | "ln" | "log10" => {
                arity!(1);
                let v = match Self::num(&args[0], name) {
                    Ok(f) => f, Result::Err(e) => return e,
                };
                match name {
                    "sqrt" => {
                        if v < 0.0 { return Self::errv("sqrt: domain"); }
                        let r = v.sqrt();
                        if !r.is_finite() { return Self::errv("non-finite"); }
                        Float(r)
                    }
                    "exp" => {
                        let r = v.exp();
                        if !r.is_finite() { return Self::errv("non-finite"); }
                        Float(r)
                    }
                    "ln" => {
                        if v <= 0.0 { return Self::errv("ln: domain"); }
                        let r = v.ln();
                        if !r.is_finite() { return Self::errv("non-finite"); }
                        Float(r)
                    }
                    _ => {
                        if v <= 0.0 { return Self::errv("log10: domain"); }
                        let r = v.log10();
                        if !r.is_finite() { return Self::errv("non-finite"); }
                        Float(r)
                    }
                }
            }
            "pow" => {
                if args.len() != 2 { return Self::errv("pow: arity"); }
                let (a, b) = match (Self::num(&args[0], "pow"),
                                    Self::num(&args[1], "pow")) {
                    (Ok(x), Ok(y)) => (x, y),
                    (Result::Err(e), _) | (_, Result::Err(e)) => return e,
                };
                let r = a.powf(b);
                // python math.pow: ValueError/OverflowError -> domain
                if !r.is_finite() { return Self::errv("pow: domain"); }
                Float(r)
            }
            "gamma" | "lgamma" => {
                arity!(1);
                let v = match Self::num(&args[0], name) {
                    Ok(f) => f, Result::Err(e) => return e,
                };
                // libm tgamma/lgamma ~ glibc fdlibm; poles and
                // overflow -> python ValueError/OverflowError
                // -> '<name>: domain'
                let r = if name == "lgamma" {
                    libm::lgamma(v)
                } else {
                    libm::tgamma(v)
                };
                if r.is_finite() { Float(r) }
                else { Self::errv(format!("{}: domain", name)) }
            }
            "is_finite" => {
                arity!(1);
                // python isinstance(True,(int,float)) -> True
                Bool(match &args[0] {
                    Int(_) | Float(_) => Self::num_finite(&args[0]),
                    Bool(_) => true,
                    _ => false,
                })
            }
            "round" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("round: arity");
                }
                let v = match Self::num(&args[0], "round") {
                    Ok(f) => f, Result::Err(e) => return e,
                };
                let d = if args.len() == 2 {
                    // python int(d): truncates float, bool->1
                    match &args[1] {
                        Int(i) => *i,
                        Float(f) => *f as i64,
                        Bool(b) => if *b {1} else {0},
                        _ => return Self::errv("round: bad digits"),
                    }
                } else { 0 };
                if d.abs() > 323 { return Self::errv("round: bad digits"); }
                let scale = 10f64.powi(d as i32);
                let r = (v * scale).round_ties_even() / scale;
                if !r.is_finite() { return Self::errv("non-finite"); }
                Float(r)
            }
            "json_parse" => {
                arity!(1);
                match Self::sval(&args[0]) {
                    Ok(s) => match serde_json::from_str::<serde_json::Value>(&s) {
                        Ok(v) if json_finite(&v) => json_v_to_val(&v),
                        _ => Self::errv("json_parse: bad"),
                    },
                    Result::Err(e) => e,
                }
            }
            "load" | "save" => {
                let is_load = name == "load";
                let need = if is_load {1} else {2};
                if args.len() != need {
                    return Self::errv(format!("{}: arity", name));
                }
                let path = match &args[0] {
                    Str(s) => (**s).clone(),
                    _ => return Self::errv(format!("{}: path must be string", name)),
                };
                if let Result::Err(r) = path_ok(&path, name) { return r; }
                if is_load {
                    match std::fs::read_to_string(&path) {
                        Ok(t) => Str(Rc::new(t)),
                        Result::Err(e) => Self::errv(format!("load: {}", e)),
                    }
                } else {
                    let text = match &args[1] {
                        Str(s) => (**s).clone(),
                        _ => return Self::errv("save: text must be string"),
                    };
                    match std::fs::write(&path, &text) {
                        Ok(_) => Int(text.chars().count() as i64),
                        Result::Err(e) => Self::errv(format!("save: {}", e)),
                    }
                }
            }
            "print" => {
                let mut parts: Vec<String> = Vec::new();
                for a in &args {
                    match a {
                        Str(s) => parts.push((**s).clone()),
                        v => parts.push(to_json(v)),
                    }
                }
                println!("{}", parts.join(" "));
                Null
            }
            "trace" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("trace: 1 or 2 args");
                }
                let (label, v) = if args.len() == 2 {
                    (str_val(&args[0]), args[1].clone())
                } else { ("trace".to_string(), args[0].clone()) };
                let shown = match &v {
                    Str(s) => (**s).clone(),
                    Val::Err(e) => to_json(&v),
                    _ => to_json(&v),
                };
                eprintln!("[trace] {} = {}", label, shown);
                v
            }
            "ask" => {
                // spec 5g [2026-12-31, analyst "2 a" --
                // kin->ollama is the goal, rust for
                // now]: native POST /api/generate,
                // smart_call.local parity -- model
                // arg > SMART_MODEL env > default;
                // queue gauge + cost row written to
                // the SAME autogen/staging files so
                // estate metering sees kin calls
                // identically. budget gate skipped:
                // python _autogen_caller() only fires
                // on /autogen/ frames -- kin organs
                // never qualify on EITHER impl.
                // every failure collapses to the one
                // refusal text python produces.
                let prompt = match &args[0] {
                    Str(s) => (**s).clone(),
                    _ => return Self::errv(
                        "ask: prompt must be string"),
                };
                let mut model = std::env::var("SMART_MODEL")
                    .unwrap_or_default();
                if model.is_empty() {
                    model = "qwen2.5:3b-instruct".into();
                }
                if args.len() > 1 {
                    if let Str(m) = &args[1] {
                        if !m.is_empty() {
                            model = (**m).clone();
                        }
                    }
                }
                let mut n_predict: i64 = 800;
                if args.len() > 2 {
                    n_predict = match &args[2] {
                        Int(i) => *i,
                        Float(f) => *f as i64,
                        Bool(b) => *b as i64,
                        _ => 800,
                    };
                }
                match ask_ollama(&prompt, &model, n_predict) {
                    Some(v) => v,
                    None => Self::errv(
                        "ask: no response [budget/busy/fail-closed]"),
                }
            }
            "re_search" | "re_findall" | "re_replace" => {
                let need = if name == "re_replace" {3} else {2};
                if args.len() != need {
                    return Self::errv(format!("{}: arity", name));
                }
                let s = match Self::sval(&args[0]) {
                    Ok(s) => s, Result::Err(e) => {
                        if std::env::var("KIN_TRACE_SVAL").is_ok() {
                            eprintln!("re arg0 fail {} val={:.200}",
                                name, to_json(&args[0]));
                        }
                        return e;
                    }
                };
                let pat = match Self::sval(&args[1]) {
                    Ok(s) => s, Result::Err(e) => {
                        if std::env::var("KIN_TRACE_SVAL").is_ok() {
                            eprintln!("re arg1 fail {} val={:.200}",
                                name, to_json(&args[1]));
                        }
                        return e;
                    }
                };
                if !self.re_cache.contains_key(&pat) {
                    match regex::Regex::new(&pat) {
                        Ok(r) => { self.re_cache.insert(pat.clone(), r); }
                        Result::Err(e) => return Self::errv(
                            format!("{}: {}", name, e)),
                    }
                }
                let re = self.re_cache.get(&pat).unwrap();
                let ngroups = re.captures_len().saturating_sub(1);
                match name {
                    "re_search" => Int(re.find(&s).map_or(-1, |m| {
                        // python re returns CHAR offsets;
                        // regex crate gives byte offsets --
                        // convert or unicode sources slice
                        // windows at wrong positions
                        s[..m.start()].chars().count() as i64
                    })),
                    "re_findall" => {
                        // python findall: 0 groups -> full
                        // matches; 1 group -> the group
                        // STRING [not a 1-tuple]; >=2
                        // groups -> tuple per match [kin:
                        // list of group strings,
                        // nonparticipating -> ""]
                        let mut out: Vec<Val> = Vec::new();
                        for cap in re.captures_iter(&s) {
                            if ngroups == 0 {
                                out.push(Str(Rc::new(
                                    cap.get(0).map_or("", |m| m.as_str())
                                        .to_string())));
                            } else if ngroups == 1 {
                                out.push(Str(Rc::new(
                                    cap.get(1).map_or("", |m| m.as_str())
                                        .to_string())));
                            } else {
                                let mut groups = Vec::new();
                                for gi in 1..=ngroups {
                                    groups.push(Str(Rc::new(
                                        cap.get(gi).map_or("", |m| m.as_str())
                                            .to_string())));
                                }
                                out.push(List(Rc::new(RefCell::new(groups))));
                            }
                        }
                        List(Rc::new(RefCell::new(out)))
                    }
                    _ => {
                        // re_replace(s, pat, rep): python re.sub --
                        // rep supports \\1..9 group backrefs
                        let rep = match Self::sval(&args[2]) {
                            Ok(s) => s, Result::Err(e) => return e,
                        };
                        let mut out = String::new();
                        let mut last = 0usize;
                        for m in re.find_iter(&s) {
                            out.push_str(&s[last..m.start()]);
                            if let Some(cap) = re.captures(&s[m.start()..]) {
                                // expand \N backrefs in rep
                                let mut rep_out = String::new();
                                let mut it = rep.chars().peekable();
                                while let Some(c) = it.next() {
                                    if c == '\\' {
                                        match it.peek().copied() {
                                            Some(d) if d.is_ascii_digit() => {
                                                let g = (d as usize) - ('0' as usize);
                                                it.next();
                                                if g >= 1 && g <= ngroups {
                                                    rep_out.push_str(cap.get(g)
                                                        .map_or("", |x| x.as_str()));
                                                }
                                            }
                                            Some('\\') => {
                                                it.next();
                                                rep_out.push('\\');
                                            }
                                            _ => rep_out.push('\\'),
                                        }
                                    } else {
                                        rep_out.push(c);
                                    }
                                }
                                out.push_str(&rep_out);
                            }
                            last = m.end();
                        }
                        out.push_str(&s[last..]);
                        Str(Rc::new(out))
                    }
                }
            }
            _ => Self::errv(format!("undefined fn: {}", name)),
        }
    }

    fn bitop(&mut self, name: &str, args: &[Val]) -> Val {
        let bi = |v: &Val| -> Result<i64, Val> {
            match v {
                Val::Int(i) => Ok(*i),
                Val::Bool(b) => Ok(if *b {1} else {0}),
                _ => Err(Self::errv(format!("{}: not int", name))),
            }
        };
        match name {
            "bnot" => {
                if args.len() != 1 { return Self::errv("bnot: arity"); }
                match bi(&args[0]) { Ok(i) => Val::Int(!i), Err(e) => e }
            }
            _ => {
                if args.len() != 2 { return Self::errv(format!("{}: arity", name)); }
                let (x, y) = match (bi(&args[0]), bi(&args[1])) {
                    (Ok(x), Ok(y)) => (x, y),
                    (Err(e), _) | (_, Err(e)) => return e,
                };
                match name {
                    "xor" => Val::Int(x ^ y),
                    "band" => Val::Int(x & y),
                    "bor" => Val::Int(x | y),
                    "shl" => Val::Int(x.wrapping_shl(y as u32)),
                    "shr" => Val::Int(x.wrapping_shr(y as u32)),
                    _ => unreachable!(),
                }
            }
        }
    }
    // ---------- core_* edges [E1 trivial sweep] ----------
    // python kin_lang.py @B('core_*') semantics ported
    // verbatim where mechanical; engine-room math
    // edges remain loud not-yet-ported refusals.

    fn core_edge(&mut self, name: &str, args: Vec<Val>) -> Val {
        use Val::*;
        if let Some(e) = arity_gate(name, &args) { return e; }
        macro_rules! arity {
            ($n:expr) => {
                if args.len() != $n {
                    return Self::errv(format!("{}: arity", name));
                }
            };
        }
        // sticky refusal args already propagated by the
        // call gate; core edges are never INSPECT.
        match name {
            "core_now" => {
                arity!(0);
                let d = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                Float(d.as_secs_f64())
            }
            "core_epoch" => {
                arity!(1);
                epoch_val(&args[0])
            }
            "core_parse_t" => {
                arity!(1);
                Float(parse_t_val(&args[0]))
            }
            "core_mtime" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_mtime", "_cmtime") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                match std::fs::metadata(&p).and_then(|m| m.modified()) {
                    Ok(t) => Float(t.duration_since(
                        std::time::UNIX_EPOCH).unwrap_or_default()
                            .as_secs_f64()),
                    _ => Float(0.0),
                }
            }
            "core_sha256" => {
                arity!(1);
                match &args[0] {
                    Str(s) => {
                        use sha2::Digest;
                        let mut h = sha2::Sha256::new();
                        h.update(s.as_bytes());
                        Str(Rc::new(format!("{:x}", h.finalize())))
                    }
                    _ => Self::errv("core_sha256: text must be string"),
                }
            }
            "core_listdir" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_listdir", "_clistdir") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                match std::fs::read_dir(&p) {
                    Ok(rd) => {
                        let mut names: Vec<String> = rd.filter_map(|e| {
                            e.ok().map(|x| x.file_name()
                                .to_string_lossy().into_owned())
                        }).collect();
                        names.sort();
                        List(Rc::new(RefCell::new(
                            names.into_iter().map(|n| Str(Rc::new(n)))
                                .collect())))
                    }
                    Result::Err(e) => Self::errv(
                        format!("core_listdir: {}", e)),
                }
            }
            "core_glob" => {
                arity!(1);
                let pat = match &args[0] {
                    Str(s) => (**s).clone(),
                    _ => return Self::errv(
                        "core_glob: pattern must be string"),
                };
                if let Result::Err(e) = path_ok(&pat, "_cglob") {
                    return e;
                }
                match glob::glob(&pat) {
                    Ok(paths) => {
                        let mut v: Vec<String> = paths
                            .filter_map(|p| p.ok())
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect();
                        v.sort();
                        List(Rc::new(RefCell::new(
                            v.into_iter().map(|n| Str(Rc::new(n)))
                                .collect())))
                    }
                    Result::Err(e) => Self::errv(
                        format!("core_glob: {}", e)),
                }
            }
            "core_walk" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_walk", "_cwalk") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let mut out: Vec<(String, u64, f64)> = Vec::new();
                walk_collect(std::path::Path::new(&p),
                             std::path::Path::new(&p), &mut out);
                out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1))
                    .then(a.2.partial_cmp(&b.2)
                        .unwrap_or(std::cmp::Ordering::Equal)));
                List(Rc::new(RefCell::new(out.into_iter().map(|(r, s, m)| {
                    List(Rc::new(RefCell::new(vec![
                        Str(Rc::new(r)),
                        Float(s as f64),
                        Float(m),
                    ])))
                }).collect())))
            }
            "core_makedirs" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_makedirs", "_cmakedirs") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                match std::fs::create_dir_all(&p) {
                    Ok(_) => Bool(true),
                    Result::Err(e) => Self::errv(
                        format!("core_makedirs: {}", e)),
                }
            }
            "core_read_text" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_read_text", "_creadt") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                match std::fs::read(&p) {
                    Ok(b) => Str(Rc::new(
                        String::from_utf8_lossy(&b).into_owned())),
                    Result::Err(e) => Self::errv(
                        format!("core_read_text: {}", e)),
                }
            }
            "core_count_substr" => {
                if args.len() != 2 {
                    return Self::errv(
                        "core_count_substr: need (path:str, needle:str)");
                }
                let (p, needle) = match (&args[0], &args[1]) {
                    (Str(a), Str(b)) => ((**a).clone(), (**b).clone()),
                    _ => return Self::errv(
                        "core_count_substr: need (path:str, needle:str)"),
                };
                if let Result::Err(e) = path_ok(&p, "_csubstr") {
                    return e;
                }
                match std::fs::read(&p) {
                    Ok(b) => {
                        let t = String::from_utf8_lossy(&b);
                        Int(t.matches(&needle).count() as i64)
                    }
                    Result::Err(e) => Self::errv(
                        format!("core_count_substr: {}", e)),
                }
            }
            "core_tail_jsonl" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("core_tail_jsonl: arity");
                }
                let p = match cpath_str(&args[0], "core_tail_jsonl", "_ctailj") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let n = if args.len() == 2 {
                    match &args[1] {
                        Int(i) => *i,
                        Float(f) => *f as i64,
                        _ => 0,
                    }
                } else { 10 };
                // python _ctailj has NO catch -- any IO
                // error [incl missing file] is a Refusal
                let lines = match tail_lines(&p, n) {
                    Ok(l) => l,
                    Result::Err(e) => return Self::errv(
                        format!("core_tail_jsonl: {}", io_err_py(&e, &p))),
                };
                let mut rows = Vec::new();
                let mut bad = 0i64;
                for ln in lines {
                    match serde_json::from_str::<serde_json::Value>(&ln) {
                        Ok(v) if json_finite(&v) => rows.push(json_v_to_val(&v)),
                        _ => bad += 1,
                    }
                }
                let returned = rows.len() as i64;
                Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("rows".into()),
                     List(Rc::new(RefCell::new(rows)))),
                    (DictKeyV::Str("malformed".into()), Int(bad)),
                    (DictKeyV::Str("returned".into()), Int(returned)),
                ]))))
            }
            "core_verdict_counts" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_verdict_counts", "_cvc") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                match std::fs::File::open(&p) {
                    Result::Ok(f) => {
                        use std::io::BufRead;
                        let mut counts: Vec<(String, i64)> = Vec::new();
                        let mut total = 0i64;
                        let mut malformed = 0i64;
                        for ln in std::io::BufReader::new(f).lines() {
                            let ln = match ln { Ok(l) => l,
                                Result::Err(_) => break };
                            let ln = ln.trim();
                            if ln.is_empty() { continue; }
                            match serde_json::from_str::<serde_json::Value>(ln) {
                                Ok(serde_json::Value::Object(m)) => {
                                    let v = match m.get("verdict") {
                                        None => "NO-VERDICT".to_string(),
                                        Some(serde_json::Value::Null) =>
                                            "None".to_string(),
                                        Some(x) => json_scalar_str(x),
                                    };
                                    match counts.iter_mut()
                                        .find(|(k, _)| *k == v) {
                                        Some((_, c)) => *c += 1,
                                        None => counts.push((v, 1)),
                                    }
                                    total += 1;
                                }
                                Ok(_) => {}
                                Result::Err(_) => { malformed += 1; }
                            }
                        }
                        Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                            (DictKeyV::Str("counts".into()),
                             Dict(Rc::new(RefCell::new(DictV::from_entries(counts.into_iter()
                                 .map(|(k, c)| (DictKeyV::Str(k), Int(c)))
                                 .collect()))))),
                            (DictKeyV::Str("total".into()), Int(total)),
                            (DictKeyV::Str("malformed".into()), Int(malformed)),
                        ]))))
                    }
                    Result::Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound =>
                        Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                            (DictKeyV::Str("counts".into()),
                             Dict(Rc::new(RefCell::new(DictV::from_entries(vec![]))))),
                            (DictKeyV::Str("total".into()), Int(0)),
                            (DictKeyV::Str("malformed".into()), Int(0)),
                        ])))),
                    Result::Err(e) => Self::errv(
                        format!("core_verdict_counts: {}", io_err_py(&e, &p))),
                }
            }
            "core_ledger_fresh" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("core_ledger_fresh: arity");
                }
                let p = match cpath_str(&args[0],
                        "core_ledger_fresh", "_cfresh") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let max_age = if args.len() == 2 {
                    match Self::num(&args[1], "core_ledger_fresh") {
                        Ok(f) => f, Result::Err(e) => return e,
                    }
                } else { 96.0 };
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default().as_secs_f64();
                match std::fs::metadata(&p).and_then(|m| m.modified()) {
                    Ok(t) => {
                        let mt = t.duration_since(
                            std::time::UNIX_EPOCH).unwrap_or_default()
                                .as_secs_f64();
                        Bool((now - mt) / 3600.0 <= max_age)
                    }
                    _ => Bool(false),
                }
            }
            "core_read_jsonl" => {
                arity!(1);
                let p = match cpath_str(&args[0], "core_read_jsonl",
                        "_creadj") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                // python _creadj: FileNotFoundError ->
                // empty; other IO errors -> Refusal
                match std::fs::read_to_string(&p) {
                    Ok(text) => {
                        let mut rows = Vec::new();
                        let mut bad = 0i64;
                        for (idx, ln) in text.lines().enumerate() {
                            let ln = ln.trim();
                            if ln.is_empty() { continue; }
                            match serde_json::from_str::<serde_json::Value>(ln) {
                                Ok(v) if json_finite(&v) => {
                                    if let serde_json::Value::Object(_) = v {
                                        let mut vv = json_v_to_val(&v);
                                        if let Val::Dict(d) = &mut vv {
                                            d.borrow_mut().push_raw(
                                                DictKeyV::Str("_ln".into()),
                                                Int((idx + 1) as i64));
                                        }
                                        rows.push(vv);
                                    }
                                }
                                _ => { bad += 1; }
                            }
                        }
                        let returned = rows.len() as i64;
                        Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                            (DictKeyV::Str("rows".into()),
                             List(Rc::new(RefCell::new(rows)))),
                            (DictKeyV::Str("malformed".into()), Int(bad)),
                            (DictKeyV::Str("returned".into()), Int(returned)),
                        ]))))
                    }
                    Result::Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound =>
                        Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                            (DictKeyV::Str("rows".into()),
                             List(Rc::new(RefCell::new(vec![])))),
                            (DictKeyV::Str("malformed".into()), Int(0)),
                            (DictKeyV::Str("returned".into()), Int(0)),
                        ])))),
                    Result::Err(e) => Self::errv(
                        format!("core_read_jsonl: {}", io_err_py(&e, &p))),
                }
            }
            "core_tail_tagged" => {
                if args.is_empty() || args.len() > 2 {
                    return Self::errv("core_tail_tagged: arity");
                }
                let p = match cpath_str(&args[0], "core_tail_tagged",
                        "_cttag") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let n = if args.len() == 2 {
                    match &args[1] {
                        Int(i) => *i, Float(f) => *f as i64,
                        Str(s) => s.trim().parse::<i64>().unwrap_or(0),
                        _ => 0,
                    }
                } else { 10 };
                if n <= 0 {
                    return Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                        (DictKeyV::Str("rows".into()),
                         List(Rc::new(RefCell::new(vec![])))),
                        (DictKeyV::Str("malformed".into()), Int(0)),
                        (DictKeyV::Str("returned".into()), Int(0)),
                        (DictKeyV::Str("total_lines".into()), Int(0)),
                    ]))));
                }
                // python _cttag: FileNotFoundError ->
                // empty+total_lines:0; other IO -> Refusal
                let text = match std::fs::read_to_string(&p) {
                    Ok(t) => t,
                    Result::Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound =>
                        return Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                            (DictKeyV::Str("rows".into()),
                             List(Rc::new(RefCell::new(vec![])))),
                            (DictKeyV::Str("malformed".into()), Int(0)),
                            (DictKeyV::Str("returned".into()), Int(0)),
                            (DictKeyV::Str("total_lines".into()), Int(0)),
                        ])))),
                    Result::Err(e) => return Self::errv(
                        format!("core_tail_tagged: {}", io_err_py(&e, &p))),
                };
                let all: Vec<&str> = text.lines().collect();
                let total = all.len() as i64;
                let tail: Vec<String> = match tail_lines(&p, n) {
                    Ok(t) => t,
                    Result::Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound =>
                        Vec::new(),
                    Result::Err(e) => return Self::errv(
                        format!("core_tail_tagged: {}", io_err_py(&e, &p))),
                };
                let base = total - tail.len() as i64 + 1;
                let mut rows = Vec::new();
                let mut bad = 0i64;
                for (i, ln) in tail.iter().enumerate() {
                    let s = ln.trim();
                    if s.is_empty() { continue; }
                    match serde_json::from_str::<serde_json::Value>(s) {
                        Ok(v) if json_finite(&v) => {
                            if let serde_json::Value::Object(_) = v {
                                let mut vv = json_v_to_val(&v);
                                if let Val::Dict(d) = &mut vv {
                                    d.borrow_mut().push_raw(
                                        DictKeyV::Str("_ln".into()),
                                        Int(base + i as i64));
                                }
                                rows.push(vv);
                            }
                        }
                        _ => { bad += 1; }
                    }
                }
                let returned = rows.len() as i64;
                Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("rows".into()),
                     List(Rc::new(RefCell::new(rows)))),
                    (DictKeyV::Str("malformed".into()), Int(bad)),
                    (DictKeyV::Str("returned".into()), Int(returned)),
                    (DictKeyV::Str("total_lines".into()), Int(total)),
                ]))))
            }
            "core_append_jsonl" => {
                if args.len() != 2 {
                    return Self::errv(
                        "core_append_jsonl: need (path:str, obj)");
                }
                let p = match cpath_str(&args[0], "core_append_jsonl",
                        "_cappendj") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                if has_nonstr_key(&args[1], 0) {
                    return Self::errv("core_append_jsonl: non-string dict key");
                }
                use std::io::Write;
                match std::fs::OpenOptions::new()
                    .create(true).append(true).open(&p) {
                    Ok(mut f) => {
                        let _ = writeln!(f, "{}", to_json(&args[1]));
                        Bool(true)
                    }
                    Result::Err(e) => Self::errv(
                        format!("core_append_jsonl: {}", e)),
                }
            }
            "core_emit_row" => {
                if args.len() != 2 {
                    return Self::errv(
                        "core_emit_row: need (path:str, row:dict)");
                }
                let p = match cpath_str(&args[0], "core_emit_row",
                        "_cemit") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                match &args[1] {
                    Val::Dict(_) => {}
                    _ => return Self::errv(
                        "core_emit_row: need (path:str, row:dict)"),
                }
                if has_nonstr_key(&args[1], 0) {
                    return Self::errv("core_emit_row: non-string dict key in row");
                }
                match emit_row(&p, &args[1]) {
                    Ok(_) => Bool(true),
                    Result::Err(msg) => Self::errv(
                        format!("core_emit_row: {}", msg)),
                }
            }
            "core_dedupe_already" | "core_dedupe_record" => {
                let is_rec = name == "core_dedupe_record";
                if args.len() != 3 {
                    return Self::errv(format!(
                        "{}: need (key:str, code_path:str, inputs)",
                        name));
                }
                let (key, cp) = match (&args[0], &args[1]) {
                    (Str(a), Str(b)) => ((**a).clone(), (**b).clone()),
                    _ => return Self::errv(format!(
                        "{}: need (key:str, code_path:str, inputs)",
                        name)),
                };
                let inputs = args[2].clone();
                let st = dedupe_load();
                let dk = dedupe_key(&cp, &inputs);
                let mut keys = dedupe_get(&st, &key).unwrap_or_default();
                if is_rec {
                    if !keys.contains(&dk) { keys.push(dk); }
                    keys = keys.split_off(
                        keys.len().saturating_sub(30));
                    let mut nst = st.clone();
                    dedupe_put(&mut nst, key, keys);
                    dedupe_save(&nst);
                    Bool(true)
                } else {
                    Bool(keys.contains(&dk))
                }
            }
            "core_dedupe_emit" => {
                if args.len() < 4 || args.len() > 5 {
                    return Self::errv(
                        "core_dedupe_emit: need (key:str, ledger:str, row:dict, note:str?, code_path:str)");
                }
                // python arg order: (key, ledger, row, note?, code_path)
                let (key, ledger, cp) = match
                    (&args[0], &args[1], &args[4.min(args.len()-1)])
                {
                    (Str(a), Str(b), Str(c)) =>
                        ((**a).clone(), (**b).clone(), (**c).clone()),
                    _ => return Self::errv(
                        "core_dedupe_emit: need (key:str, ledger:str, row:dict, note:str?, code_path:str)"),
                };
                if !matches!(args[2], Val::Dict(_)) {
                    return Self::errv(
                        "core_dedupe_emit: need (key:str, ledger:str, row:dict, note:str?, code_path:str)");
                }
                let row = args[2].clone();
                let v = dict_get(&row, "verdict")
                    .map_or(String::new(), |x| py_str_val(&x));
                if DEDUP_FAIL.iter().any(|f| v.contains(f)) {
                    return match emit_row(&ledger, &row) {
                        Ok(_) => Str(Rc::new("emitted".into())),
                        Result::Err(m) => Self::errv(format!(
                            "core_dedupe_emit: {}", m)),
                    };
                }
                // strip volatile fields for content hash
                let dk = dict_without(&row, &DEDUP_VOL);
                let inputs = Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("row".into()), dk.clone()),
                ]))));
                let cdkey = dedupe_key(&cp, &inputs);
                let st = dedupe_load();
                let keys = dedupe_get(&st, &key).unwrap_or_default();
                if keys.contains(&cdkey) {
                    let note = if args.len() == 5 {
                        args[3].clone()
                    } else { Val::Null };
                    let note_v = if matches!(note, Val::Null) {
                        Str(Rc::new("identical measurement [pattern-16 dedupe]".into()))
                    } else { note };
                    let hb = Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                        (DictKeyV::Str("t".into()), Float(now_f64())),
                        (DictKeyV::Str("verdict".into()),
                         Str(Rc::new("heartbeat-no-change".into()))),
                        (DictKeyV::Str("note".into()), note_v),
                        (DictKeyV::Str("index".into()),
                         dict_get(&row, "index").unwrap_or(Val::Null)),
                    ]))));
                    return match emit_row(&ledger, &hb) {
                        Ok(_) => Str(Rc::new("heartbeat".into())),
                        Result::Err(m) => Self::errv(format!(
                            "core_dedupe_emit: {}", m)),
                    };
                }
                match emit_row(&ledger, &row) {
                    Ok(_) => {}
                    Result::Err(m) => return Self::errv(format!(
                        "core_dedupe_emit: {}", m)),
                }
                // record dedupe key
                let mut nst = st.clone();
                let mut nkeys = keys.clone();
                if !nkeys.contains(&cdkey) { nkeys.push(cdkey); }
                nkeys = nkeys.split_off(nkeys.len().saturating_sub(30));
                dedupe_put(&mut nst, key, nkeys);
                dedupe_save(&nst);
                Str(Rc::new("emitted".into()))
            }
            "core_window_verdicts" => {
                if args.len() != 2 {
                    return Self::errv(
                        "core_window_verdicts: need (path, cutoff)");
                }
                let p = match cpath_str(&args[0],
                        "core_window_verdicts", "_cwinver") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let cutoff = py_float_of(&args[1]).unwrap_or(0.0);
                let zero = || Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("hist".into()), Dict(Rc::new(
                        RefCell::new(DictV::from_entries(vec![]))))),
                    (DictKeyV::Str("rows".into()), Int(0)),
                    (DictKeyV::Str("saw_t".into()), Bool(false)),
                    (DictKeyV::Str("xport_fail".into()), Int(0)),
                    (DictKeyV::Str("window_lines".into()), Int(0)),
                    (DictKeyV::Str("tail200".into()), List(Rc::new(
                        RefCell::new(vec![])))),
                ]))));
                let text = match std::fs::read_to_string(&p) {
                    Ok(t) => t, _ => return zero(),
                };
                let lines: Vec<&str> = text.lines().collect();
                // backward t-scan for window start;
                // parse failure / non-dict / bad float
                // = boundary [python except -> start=i+1]
                let mut start = 0usize;
                for i in (0..lines.len()).rev() {
                    let boundary = (|| -> Option<f64> {
                        let v: serde_json::Value =
                            serde_json::from_str(lines[i]).ok()?;
                        let obj = v.as_object()?;
                        let t = obj.get("t")
                            .map_or(serde_json::Value::Null, |x| x.clone());
                        let t = if json_truthy(&t) { t } else {
                            serde_json::Value::from(0)
                        };
                        json_float(&t)
                    })();
                    match boundary {
                        Some(f) if f < cutoff => { start = i + 1; break; }
                        Some(_) => {}
                        None => { start = i + 1; break; }
                    }
                }
                let window = &lines[start.min(lines.len())..];
                let mut hist: Vec<(String, i64)> = Vec::new();
                let mut rows = 0i64;
                let mut saw_t = false;
                let mut xport = 0i64;
                let mut crashed = false;
                for ln in window {
                    let r: serde_json::Value = match
                        serde_json::from_str(ln) {
                        Ok(v) => v, _ => continue,
                    };
                    rows += 1;
                    let obj = match r.as_object() {
                        Some(o) => o, None => { crashed = true; break; }
                    };
                    if let Some(t) = obj.get("t") {
                        if json_truthy(t) { saw_t = true; }
                    }
                    let v = obj.get("verdict")
                        .map_or(String::new(), |x| {
                            if json_truthy(x) { py_str_json(x) }
                            else { String::new() }
                        });
                    if let Some(slot) = hist.iter_mut()
                        .find(|(k, _)| *k == v) {
                        slot.1 += 1;
                    } else { hist.push((v, 1)); }
                    let is_false = |k: &str| matches!(
                        obj.get(k), Some(serde_json::Value::Bool(false)));
                    if is_false("raw_ok") || is_false("saw_ok") {
                        xport += 1;
                    }
                }
                if crashed {
                    return Self::errv(
                        "core_window_verdicts: 'NoneType' object                          has no attribute 'get'");
                }
                let mut tail200: Vec<Val> = Vec::new();
                if !saw_t && !window.is_empty() {
                    let wlen = window.len();
                    for ln in &window[wlen.saturating_sub(200)..] {
                        if !ln.trim_start().starts_with('{') { continue; }
                        if let Ok(r) = serde_json::from_str::<
                            serde_json::Value>(ln) {
                            if let Some(o) = r.as_object() {
                                let v = o.get("verdict").map_or(
                                    String::new(), |x| {
                                        if json_truthy(x) {
                                            py_str_json(x)
                                        } else { String::new() }
                                    });
                                tail200.push(Str(Rc::new(v)));
                            }
                        }
                    }
                }
                let histd = Dict(Rc::new(RefCell::new(DictV::from_entries(
                    hist.into_iter().map(|(k, c)| (
                        DictKeyV::Str(k), Int(c))).collect()))));
                Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("hist".into()), histd),
                    (DictKeyV::Str("rows".into()), Int(rows)),
                    (DictKeyV::Str("saw_t".into()), Bool(saw_t)),
                    (DictKeyV::Str("xport_fail".into()), Int(xport)),
                    (DictKeyV::Str("window_lines".into()),
                     Int(window.len() as i64)),
                    (DictKeyV::Str("tail200".into()),
                     List(Rc::new(RefCell::new(tail200)))),
                ]))))
            }
            "core_ledger_cost" => {
                if args.len() != 3 {
                    return Self::errv(
                        "core_ledger_cost: need (path, tail_n, sample_n)");
                }
                let p = match cpath_str(&args[0], "core_ledger_cost",
                        "_cledgercost") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let tail_n = py_float_of(&args[1])
                    .unwrap_or(0.0) as i64;
                let sample_n = py_float_of(&args[2])
                    .unwrap_or(0.0) as i64;
                let data = match std::fs::read(&p) {
                    Ok(d) => d,
                    Result::Err(_) => return Self::errv(format!(
                        "core_ledger_cost: missing {}", p)),
                };
                let size = data.len() as i64;
                // rows = binary line count
                let mut rows = data.iter().filter(|&&b|
                    b == b'\n').count() as i64;
                if !data.is_empty() && data.last() != Some(&b'\n') {
                    rows += 1;
                }
                // tail_bytes
                let mut tb = 0i64;
                {
                    let mut lns: Vec<&[u8]> =
                        data.split(|&b| b == b'\n').collect();
                    if lns.last().map_or(false, |l| l.is_empty()) { lns.pop(); }
                    let tn = tail_n.max(0) as usize;
                    let tail = if lns.len() > tn {
                        &lns[lns.len()-tn..] } else { &lns[..] };
                    tb = tail.iter().map(|l| l.len() as i64 + 1)
                        .sum();
                }
                // parse_ms: last 4MB, last sample_n lines
                let pm: Option<f64> = (|| {
                    let t0 = std::time::Instant::now();
                    let mut slice: &[u8] = &data;
                    if size > 4_000_000 {
                        slice = &data[data.len()-4_000_000..];
                        if let Some(nl) = slice.iter()
                            .position(|&b| b == b'\n') {
                            slice = &slice[nl+1..];
                        }
                    }
                    let text = String::from_utf8_lossy(slice);
                    let lns: Vec<&str> = text.lines().collect();
                    let sn = sample_n.max(0) as usize;
                    let sample: Vec<&str> = if lns.len() > sn {
                        lns[lns.len()-sn..].to_vec() } else {
                        lns.clone() };
                    for ln in sample {
                        let _ = serde_json::from_str::<
                            serde_json::Value>(ln);
                    }
                    Some(t0.elapsed().as_secs_f64() * 1000.0)
                })();
                Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("bytes".into()), Int(size)),
                    (DictKeyV::Str("rows".into()), Int(rows)),
                    (DictKeyV::Str("tail_bytes".into()), Int(tb)),
                    (DictKeyV::Str("parse_ms".into()),
                     pm.map(Float).unwrap_or(Val::Null)),
                ]))))
            }
            "core_scan_named_verdicts" => {
                arity!(0);
                // full-estate scan: every *_rows.jsonl in cwd,
                // {name: [[register, verdict], ...]} row order
                // preserved [register_disagree excluded]
                let mut out: Vec<(String, Vec<(String, String)>)>
                    = Vec::new();
                let mut paths: Vec<_> = std::fs::read_dir(".")
                    .map(|rd| rd.filter_map(|e| e.ok())
                        .map(|e| e.file_name()
                            .to_string_lossy().into_owned())
                        .collect())
                    .unwrap_or_default();
                paths.sort();
                for fname in paths {
                    if !fname.ends_with("_rows.jsonl") { continue; }
                    let reg = &fname[..fname.len()-11];
                    if reg == "register_disagree" { continue; }
                    let text = match std::fs::read_to_string(
                        &fname) { Ok(t) => t, _ => continue };
                    for line in text.lines() {
                        let r: serde_json::Value = match
                            serde_json::from_str(line) {
                            Ok(v) => v, _ => continue };
                        let obj = match r.as_object() {
                            Some(o) => o, None => continue };
                        let n = obj.get("name");
                        let v = obj.get("verdict");
                        let (n, v) = match (n, v) {
                            (Some(a), Some(b))
                                if json_truthy(a) && json_truthy(b) =>
                                (py_str_json(a), py_str_json(b)),
                            _ => continue,
                        };
                        if let Some(slot) = out.iter_mut()
                            .find(|(k, _)| *k == n) {
                            slot.1.push((reg.to_string(), v));
                        } else {
                            out.push((n, vec![(reg.to_string(), v)]));
                        }
                    }
                }
                let items: Vec<(DictKeyV, Val)> = out.into_iter()
                    .map(|(k, pairs)| {
                        let pl: Vec<Val> = pairs.into_iter()
                            .map(|(a, b)| List(Rc::new(RefCell::new(
                                vec![Str(Rc::new(a)), Str(Rc::new(b))]))))
                            .collect();
                        (DictKeyV::Str(k),
                         List(Rc::new(RefCell::new(pl))))
                    }).collect();
                Dict(Rc::new(RefCell::new(DictV::from_entries(items))))
            }
            "core_run" => {
                if args.is_empty() || args.len() > 4 {
                    return Self::errv(
                        "core_run: need (bin, input?, timeout?, argv?)");
                }
                let bin = match &args[0] {
                    Str(s) => (**s).clone(),
                    _ => return Self::errv(
                        "core_run: bin must be string"),
                };
                if let Result::Err(e) = path_ok(&bin, "_crun") {
                    return e;
                }
                let input_text = if args.len() >= 2 {
                    py_str_val(&args[1])
                } else { String::new() };
                let timeout_s = if args.len() >= 3 {
                    py_float_of(&args[2]).unwrap_or(30.0)
                } else { 30.0 };
                let mut extra: Vec<String> = Vec::new();
                if args.len() >= 4 {
                    match &args[3] {
                        Val::Null => {}
                        Val::List(l) => {
                            for a in l.borrow().iter() {
                                extra.push(py_str_val(a));
                            }
                        }
                        _ => return Self::errv(
                            "core_run: argv must be list"),
                    }
                }
                match run_subprocess(&bin, &extra, &input_text,
                        timeout_s) {
                    Ok((rc, out, err)) => Dict(Rc::new(RefCell::new(DictV::from_entries(
                        vec![
                            (DictKeyV::Str("rc".into()), Int(rc)),
                            (DictKeyV::Str("out".into()),
                             Str(Rc::new(out))),
                            (DictKeyV::Str("err".into()),
                             Str(Rc::new(err))),
                        ])))),
                    Result::Err(true) =>
                        Self::errv("core_run: timeout"),
                    Result::Err(false) => Self::errv(
                        "core_run: spawn failed"),
                }
            }
            "core_config_null" => {
                if args.len() != 3 {
                    return Self::errv(
                        "core_config_null: need (reader_targets, led_list, reps)");
                }
                if !matches!(&args[0], Val::List(_))
                    || !matches!(&args[1], Val::List(_)) {
                    return Self::errv(
                        "core_config_null: need (reader_targets:list, led_list:list, reps:int)");
                }
                // python random.Random(20261221): MT19937
                // init_by_array + choice/randbelow -- bit-exact
                let reader_targets = match &args[0] {
                    Val::List(l) => l.borrow().clone(),
                    _ => vec![],
                };
                let led_list: Vec<String> = match &args[1] {
                    Val::List(l) => l.borrow().iter()
                        .map(|x| py_str_json_str(x)).collect(),
                    _ => vec![],
                };
                let reps = py_float_of(&args[2])
                    .unwrap_or(0.0).max(0.0) as i64;
                let mut rng = PyRandom::new(20261221u64);
                let mut stubs: Vec<()> = Vec::new();
                for item in &reader_targets {
                    let k = match item {
                        Val::List(l) if l.borrow().len() >= 2 =>
                            match &l.borrow()[1] {
                                Val::Int(i) => *i,
                                Val::Float(f) => *f as i64,
                                _ => 0,
                            },
                        _ => 0,
                    };
                    for _ in 0..k.max(0) { stubs.push(()); }
                }
                let mut zero_in: Vec<i64> = Vec::new();
                let mut max_in: Vec<i64> = Vec::new();
                for _ in 0..reps {
                    let mut deg: Vec<(String, i64)> = Vec::new();
                    for _s in &stubs {
                        let pick = if led_list.is_empty() {
                            String::new()
                        } else {
                            let idx = rng.randbelow(
                                led_list.len() as u64) as usize;
                            led_list[idx].clone()
                        };
                        if let Some(slot) = deg.iter_mut()
                            .find(|(k, _)| *k == pick) {
                            slot.1 += 1;
                        } else { deg.push((pick, 1)); }
                    }
                    let vals: Vec<i64> = led_list.iter().map(|l| {
                        deg.iter().find(|(k, _)| k == l)
                            .map_or(0, |(_, c)| *c)
                    }).collect();
                    zero_in.push(vals.iter()
                        .filter(|&&x| x == 0).count() as i64);
                    max_in.push(vals.iter().copied()
                        .max().unwrap_or(0));
                }
                Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("zero_in".into()), List(Rc::new(
                        RefCell::new(zero_in.into_iter()
                            .map(Int).collect())))),
                    (DictKeyV::Str("max_in".into()), List(Rc::new(
                        RefCell::new(max_in.into_iter()
                            .map(Int).collect())))),
                ]))))
            }
            "core_fdr_assert_pat" => {
                arity!(0);
                match engine_file_text("fdr_monitor.py")
                    .and_then(|s| extract_assert_re(&s)) {
                    Some(pat) => Str(Rc::new(pat)),
                    None => Self::errv(
                        "core_fdr_assert_pat: ASSERT_RE not                          found in fdr_monitor.py"),
                }
            }
            "core_learned_io_owners" => {
                arity!(0);
                match engine_file_text("learned_io.py")
                    .and_then(|s| extract_owners_keys(&s)) {
                    Some(keys) => List(Rc::new(RefCell::new(
                        keys.into_iter()
                            .map(|k| Str(Rc::new(k)))
                            .collect()))),
                    None => Self::errv(
                        "core_learned_io_owners: OWNERS not                          found in learned_io.py"),
                }
            }
            "core_verdict_vocab" => {
                arity!(0);
                Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
                    (DictKeyV::Str("correction".into()), List(Rc::new(
                        RefCell::new(CORRECTION_CLASSES.iter()
                            .map(|s| Str(Rc::new(s.to_string())))
                            .collect())))),
                    (DictKeyV::Str("deviation".into()), List(Rc::new(
                        RefCell::new(DEVIATION_VOCAB.iter()
                            .map(|s| Str(Rc::new(s.to_string())))
                            .collect())))),
                ]))))
            }
            "core_pinned_version" => {
                arity!(0);
                Str(Rc::new(pinned_version()))
            }
            "core_table_load" | "core_table_join"
            | "core_group_agg" | "core_rolling" => {
                return self.tbl_edge(name, args);
            }
            "core_kin_check" => {
                arity!(1);
                let p = match cpath_str(&args[0], name,
                                        "_ckin") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                return kin_check_edge(&p);
            }
            "core_tautology_scan" => {
                // spec 5f T2: published-data read of
                // tautology_scan.json [producer =
                // tautology_publish.py ~hourly]; the
                // numpy scan battery never ports.
                arity!(0);
                let doc = match decl_doc_named(
                    "core_tautology_scan",
                    "tautology_scan.json") {
                    Ok(d) => d, Result::Err(e) => return e,
                };
                let gen = doc.get("generated_t")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let sla = doc.get("sla_s")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1800.0);
                let data = doc.get("scan").cloned()
                    .unwrap_or(serde_json::Value::Null);
                decl_wrap_sla(gen, data, sla)
            }
            "core_npz_params" => {
                arity!(1);
                let p = match cpath_str(&args[0], name,
                                        "_cnpz") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                return npz_params_edge(&p);
            }
            "core_specimen_reverify" => {
                arity!(1);
                match &args[0] {
                    Val::Str(s) => {
                        let p = (**s).clone();
                        if let Result::Err(e) = path_ok(&p, "_cspec") {
                            return e;
                        }
                        return specimen_reverify(&p);
                    }
                    _ => return kern_err(name,
                        "path must be string"),
                }
            }
            _ => {
                // unregistered core_* -> python
                // "undefined fn"; registered-but-
                // undispatched -> loud not-ported
                if crate::builtin_sigs::sig(name).is_none() {
                    Self::errv(format!("undefined fn: {}", name))
                } else if DECL_EDGES.contains(&name) {
                    return self.decl_edge(name, args);
                } else if HELPER_EDGES.contains(&name) {
                    return self.helper_call(name, args);
                } else {
                    Self::errv(format!(
                        "core edge not yet ported: {}", name))
                }
            }
        }
    }

    // spec 5e PUBLISHED DECLARATIONS: data-context
    // edges read estate_declarations.json -- pure
    // data reads, zero AST kin-side. producer stays
    // python machinery [last python on ratchet].
    // staleness contract [Q2-C]: every edge returns
    // {data, age_s, stale}; stale = age_s > 1800.
    // publish failure/corrupt -> Refuse.
    fn decl_edge(&mut self, name: &str,
                 args: Vec<Val>) -> Val {
        use Val::*;
        let want = match name {
            "core_estate_modules" => 0,
            "core_imports_of" | "core_declared_ledgers"
            | "core_lane_ledgers" | "core_lane_profile"
            | "core_cache_shape" | "core_entrypoint_map" => 1,
            _ => usize::MAX,
        };
        if args.len() != want {
            return Self::errv(format!("{}: arity", name));
        }
        let doc = match decl_doc(name) {
            Ok(d) => d, Result::Err(e) => return e,
        };
        let gen = doc.get("generated_t")
            .and_then(|v| v.as_f64()).unwrap_or(0.0);
        match name {
            "core_imports_of" => {
                let m = match decl_str(&args[0], name,
                                       "mod") {
                    Ok(m) => m, Result::Err(e) => return e,
                };
                let m = m.strip_suffix(".py")
                    .unwrap_or(&m).to_string();
                let data = doc.get("modules")
                    .and_then(|ms| ms.get(&m))
                    .and_then(|mo| mo.get("imports"))
                    .cloned()
                    .unwrap_or(serde_json::Value::Array(
                        vec![]));
                decl_wrap(gen, data)
            }
            "core_declared_ledgers" => {
                let mods = match decl_strs(&args[0], name) {
                    Ok(v) => v, Result::Err(e) => return e,
                };
                let mut out: Vec<(DictKeyV, Val)> = vec![];
                for m in mods {
                    let data = doc.get("modules")
                        .and_then(|ms| ms.get(&m))
                        .and_then(|mo| mo.get("ledgers"))
                        .cloned()
                        .unwrap_or(serde_json::Value::Array(
                            vec![]));
                    out.push((DictKeyV::Str(m),
                              decl_wrap(gen, data)));
                }
                Dict(Rc::new(RefCell::new(DictV::from_entries(out))))
            }
            "core_lane_ledgers" => {
                let lanes = match decl_strs(&args[0], name) {
                    Ok(v) => v, Result::Err(e) => return e,
                };
                let mut out: Vec<(DictKeyV, Val)> = vec![];
                for l in lanes {
                    // python fallback: convention
                    // {lane}_rows.jsonl on resolution
                    // failure [spec 5e producer parity]
                    let data = doc.get("lanes")
                        .and_then(|ls| ls.get(&l))
                        .and_then(|lo| lo.get("ledger"))
                        .cloned()
                        .unwrap_or(serde_json::Value::String(
                            format!("{}_rows.jsonl", l)));
                    out.push((DictKeyV::Str(l),
                              decl_wrap(gen, data)));
                }
                Dict(Rc::new(RefCell::new(DictV::from_entries(out))))
            }
            "core_lane_profile" => {
                let l = match decl_str(&args[0], name,
                                       "lane") {
                    Ok(l) => l.strip_suffix(".py")
                        .unwrap_or(&l).to_string(),
                    Result::Err(e) => return e,
                };
                let data = doc.get("lanes")
                    .and_then(|ls| ls.get(&l))
                    .and_then(|lo| lo.get("profile"))
                    .cloned()
                    .unwrap_or(serde_json::Value::Null);
                decl_wrap(gen, data)
            }
            "core_cache_shape" => {
                let w = match cpath_str(&args[0], name,
                                        "_ccshape") {
                    Ok(w) => w, Result::Err(e) => return e,
                };
                let stem = std::path::Path::new(&w)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or(w.clone());
                let data = doc.get("modules")
                    .and_then(|ms| ms.get(&stem))
                    .and_then(|mo| mo.get("cache_shape"))
                    .cloned()
                    .unwrap_or(serde_json::Value::Object(
                        serde_json::Map::new()));
                decl_wrap(gen, data)
            }
            "core_entrypoint_map" => {
                let lanes = match decl_strs(&args[0], name) {
                    Ok(v) => v, Result::Err(e) => return e,
                };
                let mut out: Vec<(DictKeyV, Val)> = vec![];
                for l in lanes {
                    // python opens lane+'.py' verbatim --
                    // no stem resolution [spec 5e parity]
                    let data = doc.get("modules")
                        .and_then(|ms| ms.get(&l))
                        .and_then(|mo| mo.get("entrypoint"))
                        .cloned()
                        .unwrap_or(serde_json::Value::Bool(
                            false));
                    out.push((DictKeyV::Str(l),
                              decl_wrap(gen, data)));
                }
                Dict(Rc::new(RefCell::new(DictV::from_entries(out))))
            }
            "core_estate_modules" => {
                let data = doc.get("estate").cloned()
                    .unwrap_or(serde_json::Value::Null);
                decl_wrap(gen, data)
            }
            _ => Self::errv(format!(
                "core edge not yet ported: {}", name)),
        }
    }

    // dependent-engine shim call [KIN-ONLY ENDSTATE
    // role-(c)]: unported core_* edges route through
    // kin_engine_helper.py -- ONE enumerable dependency.
    // death sentence: HELPER_EDGES entries leave this
    // list as native ports land; shim is deleted last.
    fn helper_call(&mut self, name: &str, args: Vec<Val>) -> Val {
        let root = match engine_root() {
            Some(r) => r, None => return Self::errv(format!(
                "{}: helper unavailable -- no engine root",
                name)),
        };
        let helper = root.join("kin").join("kin_engine_helper.py");
        if !helper.is_file() {
            return Self::errv(format!(
                "{}: helper missing: {}", name,
                helper.display()));
        }
        let py = {
            let venv = root.join("venv").join("bin").join("python");
            if venv.is_file() { venv }
            else { std::path::PathBuf::from("python3") }
        };
        let argjson = dumps_plain(&Val::List(Rc::new(
            RefCell::new(args))));
        let (rc, out, err) = match run_subprocess(
            &py.to_string_lossy(),
            &[helper.to_string_lossy().into_owned(),
              name.to_string()], &argjson, 300.0) {
            Ok(t) => t,
            Result::Err(true) => return Self::errv(format!(
                "{}: helper timeout", name)),
            Result::Err(false) => return Self::errv(format!(
                "{}: helper spawn failed", name)),
        };
        if rc != 0 {
            return Self::errv(format!(
                "{}: helper exit {}: {}", name, rc,
                err.chars().take(200).collect::<String>()));
        }
        let j: serde_json::Value = match
            serde_json::from_str(out.trim()) {
            Ok(v) => v, Result::Err(_) => return Self::errv(
                format!("{}: helper bad json", name)),
        };
        if let Some(r) = j.get("__kin_refusal__") {
            let reason = r.as_str().unwrap_or("");
            // helper reason may already carry "<name>: " prefix
            // [kin_lang wraps builtin errors] -- never double it
            let prefix = format!("{}: ", name);
            if reason.starts_with(&prefix) {
                return Self::errv(reason.to_string());
            }
            return Self::errv(format!("{}: {}", name, reason));
        }
        json_v_to_val(&j)
    }
}

// ---------- free helpers ----------

use std::cmp::Ordering;

fn type_name(v: &Val) -> &'static str {
    match v {
        Val::Null => "null", Val::Bool(_) => "bool",
        Val::Int(_) => "int", Val::Float(_) => "float",
        Val::Str(_) => "str", Val::List(_) => "list",
        Val::Dict(_) => "dict", Val::Range(..) => "range",
        Val::Fn(_) => "fn", Val::Builtin(_) => "fn",
        Val::Err(_) => "err",
    }
}

fn num_to_val(f: f64) -> Val {
    if f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
        // python: 3.0 stays float in repr but int-valued
        // floats from arithmetic stay float; only int ops
        // produce int. keep float.
        Val::Float(f)
    } else {
        Val::Float(f)
    }
}

// python float str/repr [spec K4-B]: str(v) =
// str(int(v)) for integral v [unbounded --
// {:.0} prints the exact decimal expansion,
// matching python int(v) digit-for-digit], else
// CPython shortest-repr: fixed notation iff
// -4 < decpt <= 16 else scientific d[.ddd]e±XX.
fn py_float_str(f: f64) -> String {
    if f.is_nan() { return "nan".into(); }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if f == 0.0 { return "0".into(); } // -0.0 -> '0'
    let neg = f < 0.0;
    let a = f.abs();
    let body = if a == a.trunc() {
        // integral: python str(int(v)) -- exact digits
        format!("{:.0}", a)
    } else {
        // shortest digits + decimal exponent via {:e}
        let s = format!("{:e}", a); // "d[.ddd]e[-]X"
        let (mant, ex) = s.split_once('e').unwrap();
        let exp: i32 = ex.parse().unwrap();
        let digits: String = mant.chars().filter(|c| *c != '.').collect();
        let decpt = exp + 1; // position of decimal point
        if decpt <= -4 || decpt > 16 {
            // scientific: d[.rest]e±XX [exp >= 2 digits]
            let mut r = String::new();
            r.push_str(&digits[..1]);
            if digits.len() > 1 {
                r.push('.');
                r.push_str(&digits[1..]);
            }
            r.push('e');
            if exp < 0 { r.push('-'); } else { r.push('+'); }
            let ae = exp.abs();
            if ae < 10 { r.push('0'); }
            r.push_str(&ae.to_string());
            r
        } else if decpt <= 0 {
            format!("0.{}{}", "0".repeat((-decpt) as usize), digits)
        } else if (decpt as usize) >= digits.len() {
            // unreachable for non-integral, kept for safety
            format!("{}{}.0", digits, "0".repeat(decpt as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..decpt as usize],
                    &digits[decpt as usize..])
        }
    };
    if neg { format!("-{}", body) } else { body }
}

fn str_val(v: &Val) -> String {
    match v {
        Val::Null => "null".into(),
        Val::Bool(true) => "true".into(),
        Val::Bool(false) => "false".into(),
        Val::Int(i) => i.to_string(),
        Val::Float(f) => py_float_str(*f),
        Val::Str(s) => (**s).clone(),
        // python str(container) == repr(container)
        // [rootdata census: kin_vocab_watch
        // delta missed -- str(dict) gave JSON
        // '{"k":..}' where python gives
        // "{'k': ..}"]; elements repr'd,
        // bools True/False, floats keep .0
        Val::List(_) | Val::Dict(_) => py_repr(v),
        Val::Range(s, e, st) => format!("range({},{},{})", s, e, st),
        Val::Fn(_) => "<kin fn>".into(),
        Val::Builtin(n) => format!("<builtin {}>", n),
        Val::Err(e) => format!("err({})", e.reason),
    }
}

// python repr() for container members [str()
// on list/dict delegates here -- python
// str(c)==repr(c)]. strings single-quoted
// w/ python escape rules; dict keys repr'd
// per type [str keys quoted, int/bool/null
// bare -- python dict key repr].
fn py_str_repr(s: &str) -> String {
    let has_sq = s.contains('\'');
    let has_dq = s.contains('"');
    let quote = if has_sq && !has_dq { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\'); out.push(c);
            }
            c if (c as u32) < 0x20
                || (c as u32) == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn py_repr(v: &Val) -> String {
    match v {
        Val::Null => "None".into(),
        Val::Bool(b) => {
            if *b { "True".into() } else { "False".into() }
        }
        Val::Int(i) => i.to_string(),
        Val::Float(f) => py_float_repr(*f),
        Val::Str(s) => py_str_repr(s),
        Val::List(l) => {
            let inner = l.borrow().iter()
                .map(py_repr).collect::<Vec<_>>()
                .join(", ");
            format!("[{}]", inner)
        }
        Val::Dict(d) => {
            let inner = d.borrow().iter()
                .map(|(k, val)| {
                    let ks = match k {
                        DictKeyV::Str(s) => py_str_repr(s),
                        DictKeyV::Null => "None".into(),
                        DictKeyV::Bool(b) => {
                            if *b { "True" } else { "False" }
                                .into()
                        }
                        DictKeyV::Int(i) => i.to_string(),
                        DictKeyV::Float(bits) =>
                            py_float_repr(
                                f64::from_bits(*bits)),
                    };
                    format!("{}: {}", ks, py_repr(val))
                }).collect::<Vec<_>>().join(", ");
            format!("{{{}}}", inner)
        }
        _ => str_val(v),
    }
}

fn repr_val(v: &Val) -> String {
    match v {
        // python _repr: integral float & abs<1e15 ->
        // 'N.0'; else delegates to _str
        Val::Float(f)
            if f.is_finite() && *f == f.trunc()
                && f.abs() < 1e15 =>
        {
            format!("{}.0", *f as i64)
        }
        Val::Float(f) => py_float_str(*f),
        Val::Str(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
        _ => str_val(v),
    }
}

fn val_eq(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::Null, Val::Null) => true,
        (Val::Bool(x), Val::Bool(y)) => x == y,
        (Val::Int(x), Val::Int(y)) => x == y,
        (Val::Float(x), Val::Float(y)) => x == y,
        (Val::Int(x), Val::Float(y)) | (Val::Float(y), Val::Int(x)) => {
            (*x as f64) == *y
        }
        (Val::Bool(x), Val::Int(y)) | (Val::Int(y), Val::Bool(x)) => {
            (*x as i64) == *y
        }
        (Val::Bool(x), Val::Float(y)) | (Val::Float(y), Val::Bool(x)) => {
            (if *x {1.0} else {0.0}) == *y
        }
        (Val::Str(x), Val::Str(y)) => x == y,
        (Val::List(x), Val::List(y)) => {
            let (a, b) = (x.borrow(), y.borrow());
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(p, q)| val_eq(p, q))
        }
        (Val::Dict(x), Val::Dict(y)) => {
            let (a, b) = (x.borrow(), y.borrow());
            a.len() == b.len() && a.iter().all(|(k, v)| {
                b.pos(k).map_or(false, |i| val_eq(v, &b.entries[i].1))
            })
        }
        (Val::Range(x1, x2, x3), Val::Range(y1, y2, y3)) => {
            x1 == y1 && x2 == y2 && x3 == y3
        }
        (Val::Fn(x), Val::Fn(y)) => Rc::ptr_eq(x, y),
        (Val::Builtin(x), Val::Builtin(y)) => x == y,
        (Val::Err(x), Val::Err(y)) => x.reason == y.reason && x.code == y.code,
        _ => false,
    }
}

fn cmp_order_val(a: &Val, b: &Val) -> Option<Ordering> {
    use Val::*;
    // python ordering: bool is int; list vs list is
    // element-wise with shorter-prefix-less; dict /
    // null vs anything raises TypeError -> None.
    // [rootdata census: scan_cost/provenance_dag
    // sort [value,lane] pairs -> "sort: bad types"]
    match (a, b) {
        (Int(x), Int(y)) => Some(x.cmp(y)),
        (Float(x), Float(y)) => x.partial_cmp(y),
        (Int(x), Float(y)) => (*x as f64).partial_cmp(y),
        (Float(x), Int(y)) => x.partial_cmp(&(*y as f64)),
        (Str(x), Str(y)) => Some(x.cmp(y)),
        (Bool(p), Bool(q)) => Some(p.cmp(q)),
        (Bool(p), Int(y)) =>
            Some((*p as i64).cmp(y)),
        (Int(x), Bool(q)) =>
            Some(x.cmp(&(*q as i64))),
        (Bool(p), Float(y)) =>
            (*p as i64 as f64).partial_cmp(y),
        (Float(x), Bool(q)) =>
            x.partial_cmp(&(*q as i64 as f64)),
        (List(x), List(y)) => {
            let xb = x.borrow();
            let yb = y.borrow();
            for (u, v) in xb.iter().zip(yb.iter()) {
                match cmp_order_val(u, v) {
                    Some(Ordering::Equal) => {}
                    other => return other,
                }
            }
            Some(xb.len().cmp(&yb.len()))
        }
        _ => None,
    }
}

fn range_len(start: i64, stop: i64, step: i64) -> i64 {
    if step == 0 { return 0; }
    let d = stop - start;
    if step > 0 {
        if d <= 0 { 0 } else { (d + step - 1) / step }
    } else {
        if d >= 0 { 0 } else { (d - step - 1) / (-step) }
    }
}

fn keyv_to_val(k: &DictKeyV) -> Val {
    match k {
        DictKeyV::Null => Val::Null,
        DictKeyV::Bool(b) => Val::Bool(*b),
        DictKeyV::Int(i) => Val::Int(*i),
        DictKeyV::Float(bits) => Val::Float(f64::from_bits(*bits)),
        DictKeyV::Str(s) => Val::Str(Rc::new(s.clone())),
    }
}

fn norm_slice(a: Option<i64>, b: Option<i64>, c: Option<i64>, n: i64)
    -> Result<(i64, i64, i64), Val>
{
    // python slice.indices(n) semantics, simplified:
    // returns (start, stop, step) with stop exclusive
    let st = c.unwrap_or(1);
    if st == 0 { return Err(Eval::errv("slice: zero step")); }
    if st > 0 {
        let lo = 0i64; let hi = n;
        let s = match a {
            None => lo,
            Some(v) => {
                let mut x = if v < 0 { v + n } else { v };
                x = x.clamp(lo, hi);
                x
            }
        };
        let e = match b {
            None => hi,
            Some(v) => {
                let mut x = if v < 0 { v + n } else { v };
                x = x.clamp(lo, hi);
                x
            }
        };
        Ok((s, e, st))
    } else {
        // negative step: start defaults n-1, stop defaults -1
        // (meaning "before index 0"); bounds clamp to [-1, n-1]
        let s = match a {
            None => n - 1,
            Some(v) => {
                let mut x = if v < 0 { v + n } else { v };
                if x >= n { x = n - 1; }
                if x < -1 { x = -1; }
                x
            }
        };
        let e = match b {
            None => -1,
            Some(v) => {
                let mut x = if v < 0 { v + n } else { v };
                if x >= n { x = n - 1; }
                if x < -1 { x = -1; }
                x
            }
        };
        Ok((s, e, st))
    }
}

// builtin name table [non-core surface; core_* handled
// separately as loud not-yet-ported refusals]
pub const BUILTIN_NAMES: &[&str] = &[
    "len","str","num","int","float","floor","ceil","abs",
    "min","max","sum","sort","range","push","pop","keys",
    "items","repr","values","has","get","set","del","join",
    "split","strip","lower","upper","replace","starts","ends",
    "contains","find","slice","ord","chr","utf8","is_num",
    "is_str","is_list","is_dict","is_null","is_bool","is_err",
    "err","err_code","reason","assert","json","to_json","json_parse",
    "type","re_search","re_findall","re_replace","xor","band",
    "bor","bnot","shl","shr","sqrt","exp","ln","log10","pow",
    "lgamma","gamma","is_finite","round","load","save","print",
    "trace","ask",
];

fn is_builtin_name(n: &str) -> bool {
    BUILTIN_NAMES.contains(&n)
}

// ---------- json boundary [python to_py + json.dumps parity] ----------

fn has_nonstr_key(v: &Val, depth: usize) -> bool {
    if depth > 200 { return false; }
    match v {
        Val::Dict(d) => d.borrow().iter().any(|(k, x)| {
            !matches!(k, DictKeyV::Str(_)) || has_nonstr_key(x, depth + 1)
        }),
        Val::List(l) => l.borrow().iter().any(|x| has_nonstr_key(x, depth + 1)),
        _ => false,
    }
}

// python repr(float): shortest roundtrip, fixed notation iff
// -4 <= dec_exp < 16, else scientific 'd.ddde±XX'
fn py_float_repr(f: f64) -> String {
    if f == 0.0 { return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let neg = f < 0.0;
    let a = f.abs();
    // shortest digits via LowerExp: "d.dddde<exp>"
    let sci = format!("{:e}", a); // e.g. "1.5e300", "1e-7"
    let (mant, exp_s) = sci.split_once('e').unwrap();
    let exp: i32 = exp_s.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let nd = digits.len() as i32;
    let mut out = String::new();
    if neg { out.push('-'); }
    if (-4..16).contains(&exp) {
        // fixed notation
        if exp >= nd - 1 {
            out.push_str(&digits);
            for _ in 0..(exp - nd + 1) { out.push('0'); }
            out.push_str(".0");
        } else if exp >= 0 {
            let cut = (exp + 1) as usize;
            out.push_str(&digits[..cut]);
            out.push('.');
            out.push_str(&digits[cut..]);
        } else {
            out.push_str("0.");
            for _ in 0..(-exp - 1) { out.push('0'); }
            out.push_str(&digits);
        }
    } else {
        // scientific: d[.ddd]e±XX
        out.push_str(&digits[..1]);
        if nd > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp >= 0 { out.push('+'); } else { out.push('-'); }
        let ae = exp.abs();
        if ae < 10 { out.push('0'); }
        out.push_str(&ae.to_string());
    }
    out
}

fn json_escape_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if (c as u32) < 0x7f => out.push(c),
            c if (c as u32) <= 0xffff => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => {
                // astral -> surrogate pair [python ensure_ascii]
                let u = c as u32 - 0x10000;
                out.push_str(&format!("\\u{:04x}\\u{:04x}",
                    0xd800 + (u >> 10), 0xdc00 + (u & 0x3ff)));
            }
        }
    }
    out.push('"');
}

// python to_py leaf: integral float abs<1e15 -> int;
// Refusal -> {"error": reason}; fn -> "<fn name>"
fn write_py(v: &Val, out: &mut String) {
    match v {
        Val::Null => out.push_str("null"),
        Val::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Val::Int(i) => out.push_str(&i.to_string()),
        Val::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                out.push_str(&(*f as i64).to_string());
            } else {
                out.push_str(&py_float_repr(*f));
            }
        }
        Val::Str(s) => json_escape_str(s, out),
        Val::List(l) => {
            out.push('[');
            for (i, x) in l.borrow().iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                write_py(x, out);
            }
            out.push(']');
        }
        Val::Dict(d) => {
            out.push('{');
            for (i, (k, x)) in d.borrow().iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                match k {
                    DictKeyV::Str(s) => json_escape_str(s, out),
                    DictKeyV::Null => out.push_str("\"null\""),
                    DictKeyV::Bool(b) => json_escape_str(
                        if *b { "true" } else { "false" }, out),
                    DictKeyV::Int(n) => json_escape_str(&n.to_string(), out),
                    DictKeyV::Float(bits) => json_escape_str(
                        &py_float_repr(f64::from_bits(*bits)), out),
                }
                out.push_str(": ");
                write_py(x, out);
            }
            out.push('}');
        }
        Val::Range(s, e, st) => {
            out.push_str(&format!("\"range({},{},{})\"", s, e, st));
        }
        Val::Fn(f) => json_escape_str(&format!("<fn {}>", f.name), out),
        Val::Builtin(n) => json_escape_str(&format!("<fn {}>", n), out),
        Val::Err(e) => {
            out.push_str("{\"error\": ");
            json_escape_str(&e.reason, out);
            out.push('}');
        }
    }
}

pub fn to_json(v: &Val) -> String {
    let mut out = String::new();
    write_py(v, &mut out);
    out
}

// plain json.dumps semantics [mathcore emit_row path]:
// floats ALWAYS render as floats (3.0 not 3); used for
// ledger writes, NOT for kin to_json output [to_py rules].
fn write_plain(v: &Val, out: &mut String) {
    match v {
        Val::Null => out.push_str("null"),
        Val::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Val::Int(i) => out.push_str(&i.to_string()),
        Val::Float(f) => out.push_str(&py_float_repr(*f)),
        Val::Str(s) => json_escape_str(s, out),
        Val::List(l) => {
            out.push('[');
            for (i, x) in l.borrow().iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                write_plain(x, out);
            }
            out.push(']');
        }
        Val::Dict(d) => {
            out.push('{');
            for (i, (k, x)) in d.borrow().iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                match k {
                    DictKeyV::Str(s) => json_escape_str(s, out),
                    DictKeyV::Null => out.push_str("\"null\""),
                    DictKeyV::Bool(b) => out.push_str(
                        if *b { "\"true\"" } else { "\"false\"" }),
                    DictKeyV::Int(n) => out.push_str(
                        &format!("\"{}\"", n)),
                    DictKeyV::Float(bits) => out.push_str(&format!(
                        "\"{}\"", py_float_repr(f64::from_bits(*bits)))),
                }
                out.push_str(": ");
                write_plain(x, out);
            }
            out.push('}');
        }
        _ => write_py(v, out),
    }
}

fn dumps_plain(v: &Val) -> String {
    let mut out = String::new();
    write_plain(v, &mut out);
    out
}

pub fn to_json_pub(v: &Val) -> String { to_json(v) }

fn path_ok(path: &str, what: &str) -> Result<(), Val> {
    // MINOR-p IO-traversal guard: refuse absolute + '..'
    let p = std::path::Path::new(path);
    if p.is_absolute() {
        return Err(Eval::errv(format!(
            "{}: absolute path refused: {}", what,
            &path.chars().take(80).collect::<String>())));
    }
    if p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err(Eval::errv(format!(
            "{}: traversal refused: {}", what,
            &path.chars().take(80).collect::<String>())));
    }
    Ok(())
}

fn json_finite(j: &serde_json::Value) -> bool {
    match j {
        serde_json::Value::Number(n) => n.as_f64().map_or(true, |f| f.is_finite()),
        serde_json::Value::Array(a) => a.iter().all(json_finite),
        serde_json::Value::Object(m) => m.values().all(json_finite),
        _ => true,
    }
}

pub fn json_v_to_val(j: &serde_json::Value) -> Val {
    match j {
        serde_json::Value::Null => Val::Null,
        serde_json::Value::Bool(b) => Val::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Val::Int(i)
            } else if let Some(u) = n.as_u64() {
                if u <= i64::MAX as u64 { Val::Int(u as i64) }
                else { Val::Float(u as f64) }
            } else {
                Val::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => Val::Str(Rc::new(s.clone())),
        serde_json::Value::Array(a) => Val::List(Rc::new(RefCell::new(
            a.iter().map(json_v_to_val).collect()))),
        serde_json::Value::Object(m) => Val::Dict(Rc::new(RefCell::new(DictV::from_entries(
            m.iter().map(|(k, v)| (DictKeyV::Str(k.clone()), json_v_to_val(v)))
                .collect())))),
    }
}

// ---------- spec 5f: core_kin_check native port ----------
// python _lint parity: counts only {fns, problems,
// warnings, ok} -- messages are not part of the
// contract. scope = params+vararg+all bound names
// [kin env is shared per-fn, nested blocks count].

const LINT_FALLIBLE: &[&str] = &[
    "float","int","num","ord","chr","utf8",
    "sqrt","exp","ln","log10","pow","lgamma","gamma",
    "round","floor","ceil","abs","min","max","sum",
    "json","json_parse","load","save","ask",
    "slice","contains","find","starts","ends",
    "re_search","re_findall","re_replace",
];
const LINT_DISCARD_OK: &[&str] =
    &["print","trace","push","pop","set","del","assert"];
const LINT_INSP: &[&str] = &["is_err","reason","to_json"];

fn lint_bound(stmts: &[Stmt], acc: &mut std::collections::HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let(n, _) | Stmt::Assign(n, _)
            | Stmt::OpAssign(n, _, _)
            | Stmt::IndexAssign(n, _, _, _) => { acc.insert(n.clone()); }
            Stmt::If(arms, els) => {
                for (_, b) in arms { lint_bound(b, acc); }
                if let Some(e) = els { lint_bound(e, acc); }
            }
            Stmt::For(v, _, b) => {
                acc.insert(v.clone()); lint_bound(b, acc);
            }
            Stmt::While(_, _, b) => lint_bound(b, acc),
            _ => {}
        }
    }
}

// calls_in: names of calls in value position.
// python quirk replicated: 'callv' [non-var callee]
// contributes NOTHING -- inner calls missed.
fn lint_calls_in(e: &Expr, acc: &mut Vec<String>) {
    match e {
        Expr::Call(callee, args) => {
            if let Expr::Var(n) = &**callee {
                acc.push(n.clone());
                for a in args { lint_calls_in(a, acc); }
            }
            // callv: python calls_in has no arm -> skip
        }
        Expr::Method(b, m, args) => {
            acc.push(m.clone());
            lint_calls_in(b, acc);
            for a in args { lint_calls_in(a, acc); }
        }
        Expr::Binary(l, _, r) => {
            lint_calls_in(l, acc); lint_calls_in(r, acc);
        }
        Expr::CmpChain(ops, _) => {
            for x in ops { lint_calls_in(x, acc); }
        }
        Expr::Ternary(a, b, c) => {
            lint_calls_in(a, acc); lint_calls_in(b, acc);
            lint_calls_in(c, acc);
        }
        Expr::Unary(_, x) => lint_calls_in(x, acc),
        Expr::Index(b, i) => {
            lint_calls_in(b, acc); lint_calls_in(i, acc);
        }
        Expr::Slice(b, a, c, d) => {
            lint_calls_in(b, acc);
            for x in [a, c, d].into_iter().flatten() {
                lint_calls_in(x, acc);
            }
        }
        Expr::List(xs) => for x in xs { lint_calls_in(x, acc); },
        Expr::Dict(ps) => for (_, x) in ps { lint_calls_in(x, acc); },
        Expr::FStr(parts) => for p in parts {
            if let FExprPart::Expr(x) = p { lint_calls_in(x, acc); }
        },
        _ => {}
    }
}

fn lint_inspect_calls(stmts: &[Stmt], acc: &mut Vec<String>) {
    for s in stmts {
        match s {
            Stmt::Let(_, e) | Stmt::Assign(_, e) => {
                lint_calls_in(e, acc);
            }
            Stmt::OpAssign(_, _, e) => lint_calls_in(e, acc),
            Stmt::IndexAssign(_, idxs, _, e) => {
                for i in idxs { lint_calls_in(i, acc); }
                lint_calls_in(e, acc);
            }
            Stmt::Expr(e) | Stmt::Return(e) => {
                lint_calls_in(e, acc);
            }
            Stmt::If(arms, els) => {
                for (c, b) in arms {
                    lint_calls_in(c, acc);
                    lint_inspect_calls(b, acc);
                }
                if let Some(e) = els { lint_inspect_calls(e, acc); }
            }
            Stmt::For(_, it, b) => {
                lint_calls_in(it, acc);
                lint_inspect_calls(b, acc);
            }
            Stmt::While(c, l, b) => {
                lint_calls_in(c, acc); lint_calls_in(l, acc);
                lint_inspect_calls(b, acc);
            }
            _ => {}
        }
    }
}

struct LintCtx<'a> {
    fn_names: &'a std::collections::HashSet<String>,
    problems: usize,
    warnings: usize,
}

impl<'a> LintCtx<'a> {
    fn callable(&self, n: &str) -> bool {
        self.fn_names.contains(n)
            || crate::builtin_sigs::SIGS.iter()
                .any(|(nm, _)| *nm == n)
    }
    fn is_builtin(&self, n: &str) -> bool {
        crate::builtin_sigs::SIGS.iter()
            .any(|(nm, _)| *nm == n)
    }

    fn walk_expr(&mut self, e: &Expr,
                 scope: &std::collections::HashSet<String>) {
        match e {
            Expr::Call(callee, args) => {
                if let Expr::Var(n) = &**callee {
                    if !self.callable(n) {
                        if scope.contains(n) {
                            self.warnings += 1; // dynamic call
                        } else {
                            self.problems += 1; // undefined
                        }
                    }
                } else {
                    self.walk_expr(callee, scope); // callv
                }
                for a in args { self.walk_expr(a, scope); }
            }
            Expr::Method(b, m, args) => {
                if !self.is_builtin(m) { self.problems += 1; }
                self.walk_expr(b, scope);
                for a in args { self.walk_expr(a, scope); }
            }
            Expr::Var(n) => {
                if !scope.contains(n) && !self.is_builtin(n)
                    && !self.fn_names.contains(n) {
                    self.problems += 1;
                }
            }
            Expr::Binary(l, _, r) => {
                self.walk_expr(l, scope); self.walk_expr(r, scope);
            }
            Expr::CmpChain(ops, _) => {
                for x in ops { self.walk_expr(x, scope); }
            }
            Expr::Ternary(a, b, c) => {
                self.walk_expr(a, scope); self.walk_expr(b, scope);
                self.walk_expr(c, scope);
            }
            Expr::Unary(_, x) => self.walk_expr(x, scope),
            Expr::Index(b, i) => {
                self.walk_expr(b, scope); self.walk_expr(i, scope);
            }
            Expr::Slice(b, a, c, d) => {
                self.walk_expr(b, scope);
                for x in [a, c, d].into_iter().flatten() {
                    self.walk_expr(x, scope);
                }
            }
            Expr::List(xs) => for x in xs { self.walk_expr(x, scope); },
            Expr::Dict(ps) => for (_, x) in ps {
                self.walk_expr(x, scope);
            },
            Expr::FStr(parts) => for p in parts {
                if let FExprPart::Expr(x) = p {
                    self.walk_expr(x, scope);
                }
            },
            _ => {}
        }
    }

    fn walk_stmt(&mut self, s: &Stmt,
                 scope: &std::collections::HashSet<String>) {
        match s {
            Stmt::Let(_, e) | Stmt::Assign(_, e) => {
                self.walk_expr(e, scope);
            }
            Stmt::OpAssign(_, _, e) => self.walk_expr(e, scope),
            Stmt::IndexAssign(_, idxs, _, e) => {
                for i in idxs { self.walk_expr(i, scope); }
                self.walk_expr(e, scope);
            }
            Stmt::Expr(e) => {
                // discarded call result warning
                let mut cs = Vec::new();
                lint_calls_in(e, &mut cs);
                if !cs.is_empty() {
                    let exempt = matches!(e, Expr::Call(c, _)
                        if matches!(&**c, Expr::Var(n)
                            if LINT_DISCARD_OK.contains(&n.as_str())));
                    if !exempt {
                        self.warnings += 1;
                    }
                }
                self.walk_expr(e, scope);
            }
            Stmt::Return(e) => self.walk_expr(e, scope),
            Stmt::If(arms, els) => {
                for (c, b) in arms {
                    self.walk_expr(c, scope);
                    for x in b { self.walk_stmt(x, scope); }
                }
                if let Some(e) = els {
                    for x in e { self.walk_stmt(x, scope); }
                }
            }
            Stmt::For(_, it, b) => {
                self.walk_expr(it, scope);
                for x in b { self.walk_stmt(x, scope); }
            }
            Stmt::While(c, l, b) => {
                self.walk_expr(c, scope); self.walk_expr(l, scope);
                for x in b { self.walk_stmt(x, scope); }
            }
            _ => {}
        }
    }
}

fn kin_lint(fns: &[FnDef], top: &[Stmt])
    -> (usize, usize)
{
    let fn_names: std::collections::HashSet<String> =
        fns.iter().map(|f| f.name.clone()).collect();
    let mut ctx = LintCtx { fn_names: &fn_names,
                            problems: 0, warnings: 0 };
    for f in fns {
        let mut scope: std::collections::HashSet<String> =
            f.params.iter().cloned().collect();
        if let Some(v) = &f.vararg { scope.insert(v.clone()); }
        lint_bound(&f.body, &mut scope);
        let mut called = Vec::new();
        lint_inspect_calls(&f.body, &mut called);
        let fallible = called.iter().filter(|c| {
            LINT_FALLIBLE.contains(&c.as_str())
                || c.starts_with("core_")
        }).count();
        if fallible > 0
            && !called.iter().any(|c| LINT_INSP.contains(&c.as_str())) {
            ctx.warnings += 1;
        }
        if called.iter().any(|c| c == "ask") {
            ctx.warnings += 1;
        }
        for s in &f.body { ctx.walk_stmt(s, &scope); }
    }
    // top level: lets bind globals; fns NOT var-values
    let mut gscope: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    lint_bound(top, &mut gscope);
    for (nm, _) in crate::builtin_sigs::SIGS {
        gscope.insert(nm.to_string());
    }
    // default-arg exprs eval in GLOBAL env
    for f in fns {
        for d in &f.defaults {
            if let Some(e) = d { ctx.walk_expr(e, &gscope); }
        }
    }
    for s in top { ctx.walk_stmt(s, &gscope); }
    (ctx.problems, ctx.warnings)
}

fn kin_check_edge(path: &str) -> Val {
    let mut stack = Vec::new();
    let (fns, top) = match crate::load_program(path, &mut stack) {
        Ok(v) => v,
        // python _ckin: Refusal passthrough -- parse/lex/use
        // errors surface unprefixed, only non-Refusal wraps
        Err(e) => return Eval::errv(e),
    };
    let fcount = fns.len();
    let (problems, warnings) = kin_lint(&fns, &top);
    let mut d = Vec::new();
    d.push((DictKeyV::Str("fns".into()), Val::Int(fcount as i64)));
    d.push((DictKeyV::Str("problems".into()),
            Val::Int(problems as i64)));
    d.push((DictKeyV::Str("warnings".into()),
            Val::Int(warnings as i64)));
    d.push((DictKeyV::Str("ok".into()),
            Val::Bool(problems == 0)));
    Val::Dict(Rc::new(RefCell::new(DictV::from_entries(d))))
}

// ---------- spec 5f T3 KERNELS: npy/zip + cubic2d ----------

fn kern_err(edge: &str, msg: impl Into<String>) -> Val {
    Eval::errv(format!("{}: {}", edge, msg.into()))
}

// parsed .npy -> flat C-order + shape
struct NpyArr {
    shape: Vec<usize>,
    vals: Vec<f64>,   // numeric kinds, C-order
    svals: Vec<String>, // '<U' kind, C-order
}

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o+1], b[o+2], b[o+3]])
}

// descr '<f8' style -> (itemsize, kind)
// kind: 0=f32 1=f64 2=i64 3=u64 4=bool 5=U-str
fn npy_descr(d: &str) -> Option<(usize, u8)> {
    let ch: Vec<char> = d.chars().collect();
    if ch.len() < 2 { return None; }
    let (bo, rest) = match ch[0] {
        '<' => (true, &ch[1..]),
        '>' => (false, &ch[1..]),
        '|' | '=' => (true, &ch[1..]),
        _ => return None,
    };
    let _ = bo; // x86 host is little-endian; '>' handled below
    let t = rest[0];
    // '<U30' -> 30 UCS4 chars = 120 bytes
    if t == 'U' && rest.len() >= 2 {
        let n: usize = rest[1..].iter().collect::<String>()
            .parse().ok()?;
        return Some((4 * n, 5 | if ch[0] == '>' { 0x80 } else { 0 }));
    }
    let (sz, kind) = match t {
        'f' if rest.len() >= 2 && rest[1] == '4' => (4usize, 0u8),
        'f' if rest.len() >= 2 && rest[1] == '8' => (8, 1),
        'i' if rest.len() >= 2 => match rest[1] {
            '1' => (1, 2), '2' => (2, 2), '4' => (4, 2),
            '8' => (8, 2), _ => return None },
        'u' if rest.len() >= 2 => match rest[1] {
            '1' => (1, 3), '2' => (2, 3), '4' => (4, 3),
            '8' => (8, 3), _ => return None },
        'b' if rest.len() >= 2 && rest[1] == '1' => (1, 4),
        _ => return None,
    };
    Some((sz, kind | if ch[0] == '>' { 0x80 } else { 0 }))
}

fn npy_parse(b: &[u8]) -> Result<NpyArr, String> {
    if b.len() < 10 || &b[0..6] != b"\x93NUMPY" {
        return Err("not an npy file".into());
    }
    let major = b[6];
    let (hlen, mut off) = if major == 1 {
        (u16le(b, 8) as usize, 10usize)
    } else {
        (u32le(b, 8) as usize, 12usize)
    };
    if off + hlen > b.len() {
        return Err("npy header truncated".into());
    }
    let hdr = String::from_utf8_lossy(&b[off..off + hlen]);
    off += hlen;
    let get = |key: &str| -> Option<String> {
        let pat = format!("'{}':", key);
        let i = hdr.find(&pat)? + pat.len();
        let rest = hdr[i..].trim_start();
        if rest.starts_with('\'') {
            let e = rest[1..].find('\'')?;
            Some(rest[1..1 + e].to_string())
        } else {
            let e = rest.find(|c: char| c == ',' || c == '}')
                .unwrap_or(rest.len());
            Some(rest[..e].trim().to_string())
        }
    };
    let descr = get("descr").ok_or("npy header: no descr")?;
    let (isize, kind) = npy_descr(&descr)
        .ok_or_else(|| format!("npy descr unsupported: {}", descr))?;
    let be = kind & 0x80 != 0;
    let kind = kind & 0x7f;
    let forder = get("fortran_order")
        .map(|s| s == "True").unwrap_or(false);
    let shape_s = get("shape").ok_or("npy header: no shape")?;
    // shape is a parenthesized tuple: '(3, 4),' -- the
    // generic get() truncates at the inner comma, so
    // re-extract through the closing paren.
    let shape_s = {
        let pat = "'shape':";
        let i = hdr.find(pat).unwrap() + pat.len();
        let rest = hdr[i..].trim_start();
        if let Some(e) = rest.find(')') {
            rest[..=e].to_string()
        } else { shape_s }
    };
    let inner = shape_s.trim_start_matches('(')
        .trim_end_matches(')').trim();
    let mut shape: Vec<usize> = Vec::new();
    if !inner.is_empty() {
        for part in inner.split(',') {
            let p = part.trim();
            if p.is_empty() { continue; }
            shape.push(p.parse::<usize>()
                .map_err(|_| "npy shape unparsable".to_string())?);
        }
    }
    let count: usize = shape.iter().product();
    let need = count.checked_mul(isize)
        .ok_or("npy size overflow")?;
    if off + need > b.len() {
        return Err("npy data truncated".into());
    }
    let data = &b[off..off + need];
    let is_str = kind == 5;
    // storage offset -> element (f64 or string)
    let elem = |o: usize| -> (f64, String) {
        let d = &data[o..o + isize];
        if is_str {
            // UCS4 chars; numpy str_ strips
            // trailing NUL padding
            let nchars = isize / 4;
            let mut s = String::new();
            for i in 0..nchars {
                let u = if be {
                    u32::from_be_bytes([d[4*i],d[4*i+1],
                        d[4*i+2],d[4*i+3]])
                } else {
                    u32::from_le_bytes([d[4*i],d[4*i+1],
                        d[4*i+2],d[4*i+3]])
                };
                if u == 0 { break; }
                s.push(char::from_u32(u).unwrap_or('\u{fffd}'));
            }
            return (0.0, s);
        }
        let mut u8v = [0u8; 8];
        if be {
            for i in 0..isize { u8v[7 - i] = d[i]; }
        } else {
            u8v[..isize].copy_from_slice(d);
        }
        let v = match kind {
            0 => f32::from_le_bytes([u8v[0],u8v[1],u8v[2],u8v[3]]) as f64,
            1 => f64::from_le_bytes(u8v),
            2 => match isize {
                1 => (u8v[0] as i8) as f64,
                2 => i16::from_le_bytes([u8v[0],u8v[1]]) as f64,
                4 => i32::from_le_bytes([u8v[0],u8v[1],u8v[2],u8v[3]]) as f64,
                _ => i64::from_le_bytes(u8v) as f64 },
            3 => match isize {
                1 => u8v[0] as f64,
                2 => u16::from_le_bytes([u8v[0],u8v[1]]) as f64,
                4 => u32::from_le_bytes([u8v[0],u8v[1],u8v[2],u8v[3]]) as f64,
                _ => u64::from_le_bytes(u8v) as f64 },
            _ => if u8v[0] != 0 { 1.0 } else { 0.0 },
        };
        (v, String::new())
    };
    let mut vals = Vec::with_capacity(count);
    let mut svals = Vec::with_capacity(if is_str { count } else { 0 });
    let mut push = |o: usize, vals: &mut Vec<f64>,
                    svals: &mut Vec<String>| {
        let (v, s) = elem(o);
        vals.push(v);
        if is_str { svals.push(s); }
    };
    if !forder || shape.len() <= 1 {
        // C-order storage == logical order
        for i in 0..count { push(i * isize, &mut vals, &mut svals); }
    } else {
        // F-order storage: first dim fastest. logical
        // C-index (row-major) -> storage offset.
        let mut fstride = vec![1usize; shape.len()];
        for j in 1..shape.len() {
            fstride[j] = fstride[j - 1] * shape[j - 1];
        }
        let mut idx = vec![0usize; shape.len()];
        for _ in 0..count {
            let mut off = 0usize;
            for j in 0..shape.len() { off += idx[j] * fstride[j]; }
            push(off * isize, &mut vals, &mut svals);
            // advance C-order multi-index (last dim fastest)
            for j in (0..shape.len()).rev() {
                idx[j] += 1;
                if idx[j] < shape[j] { break; }
                idx[j] = 0;
            }
        }
    }
    Ok(NpyArr { shape, vals, svals })
}

// minimal zip reader: EOCD -> central dir -> local
// headers. STORED members only [spec 5f T3].
fn zip_members(b: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if b.len() < 22 { return Err("not a zip file".into()); }
    // find EOCD signature scanning back (max comment 64k)
    let lo = b.len().saturating_sub(22 + 65535);
    let mut eocd = None;
    for i in (lo..=b.len() - 22).rev() {
        if u32le(b, i) == 0x06054b50 { eocd = Some(i); break; }
    }
    let e = eocd.ok_or("not a zip file")?;
    let nent = u16le(b, e + 10) as usize;
    let cd_off = u32le(b, e + 16) as usize;
    if cd_off + 46 > b.len() {
        return Err("zip central directory truncated".into());
    }
    let mut out = Vec::with_capacity(nent);
    let mut p = cd_off;
    for _ in 0..nent {
        if p + 46 > b.len() || u32le(b, p) != 0x02014b50 {
            return Err("zip central directory corrupt".into());
        }
        let method = u16le(b, p + 10);
        let csize = u32le(b, p + 20) as usize;
        let nlen = u16le(b, p + 28) as usize;
        let xlen = u16le(b, p + 30) as usize;
        let clen = u16le(b, p + 32) as usize;
        let lhoff = u32le(b, p + 42) as usize;
        let name_end = p + 46 + nlen;
        if name_end > b.len() {
            return Err("zip entry name truncated".into());
        }
        let name = String::from_utf8_lossy(&b[p + 46..name_end])
            .into_owned();
        p = name_end + xlen + clen;
        // local header
        if lhoff + 30 > b.len()
            || u32le(b, lhoff) != 0x04034b50 {
            return Err("zip local header corrupt".into());
        }
        let lnlen = u16le(b, lhoff + 26) as usize;
        let lxlen = u16le(b, lhoff + 28) as usize;
        let dstart = lhoff + 30 + lnlen + lxlen;
        if dstart + csize > b.len() {
            return Err("zip member data truncated".into());
        }
        let raw = &b[dstart..dstart + csize];
        let bytes = if method == 0 {
            raw.to_vec()
        } else if method == 8 {
            // deflate [numpy zipfile parity]
            use std::io::Read;
            let mut dec = Vec::new();
            flate2::read::DeflateDecoder::new(raw)
                .read_to_end(&mut dec)
                .map_err(|e| format!(
                    "zip member {} inflate: {}", name, e))?;
            dec
        } else {
            return Err(format!(
                "zip method {} unsupported: {}", method, name));
        };
        out.push((name, bytes));
    }
    Ok(out)
}

// core_npz_params: {member: [f64...] | "oversize"}
fn npz_params_edge(path: &str) -> Val {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) => return kern_err("core_npz_params",
            io_err_py(&e, path)),
    };
    let members = match zip_members(&data) {
        Ok(m) => m,
        Err(_) => {
            // np.load dispatch parity: non-zip falls to
            // the raw-array path -> numpy error text.
            if data.is_empty() {
                return kern_err("core_npz_params",
                    "No data left in file");
            }
            if data.len() >= 6 && &data[0..6] == b"\x93NUMPY" {
                return kern_err("core_npz_params",
                    "'numpy.ndarray' object has no \
                     attribute 'files'");
            }
            return kern_err("core_npz_params",
                "This file contains pickled (object) \
                 data. If you trust the file you can \
                 load it unsafely using the \
                 `allow_pickle=` keyword argument \
                 or `pickle.load()`.");
        }
    };
    let mut out: Vec<(DictKeyV, Val)> = Vec::new();
    for (name, bytes) in members {
        // NpzFile.files parity: '.npy' suffix stripped
        // from keys; non-.npy members surface as raw
        // bytes oracle-side -> AttributeError ->
        // Refusal 'bytes object has no attribute size'
        let key = match name.strip_suffix(".npy") {
            Some(k) => k.to_string(),
            None => return kern_err("core_npz_params",
                "'bytes' object has no attribute 'size'"),
        };
        let arr = match npy_parse(&bytes) {
            Ok(a) => a,
            Err(m) => return kern_err("core_npz_params",
                format!("member {}: {}", name, m)),
        };
        let n = arr.shape.iter().product::<usize>();
        let v = if n > 64 {
            Val::Str(Rc::new("oversize".to_string()))
        } else if !arr.svals.is_empty() {
            // '<U' member: oracle does float(x)
            // per element -> ValueError -> Refusal
            let mut fv = Vec::with_capacity(arr.svals.len());
            for s in &arr.svals {
                match py_float(s) {
                    Some(f) => fv.push(Val::Float(f)),
                    None => return kern_err("core_npz_params",
                        format!("could not convert string \
                                 to float: np.str_('{}')", s)),
                }
            }
            Val::List(Rc::new(RefCell::new(fv)))
        } else {
            Val::List(Rc::new(RefCell::new(
                arr.vals.into_iter().map(Val::Float)
                    .collect())))
        };
        out.push((DictKeyV::Str(key), v));
    }
    Val::Dict(Rc::new(RefCell::new(DictV::from_entries(out))))
}

// python float(str) semantics for np.str_ cells:
// trim, inf/infinity/nan case-insensitive,
// underscores between digits, else None
fn py_float(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() { return None; }
    let mut u = t.to_string();
    if u.contains('_') {
        // python allows single underscores
        // between digits only
        let bytes = u.as_bytes();
        let mut ok = true;
        let mut out = String::new();
        for (i, &c) in bytes.iter().enumerate() {
            if c == b'_' {
                let p = i > 0 && bytes[i-1].is_ascii_digit();
                let n = i + 1 < bytes.len()
                    && bytes[i+1].is_ascii_digit();
                if !(p && n) { ok = false; break; }
            } else { out.push(c as char); }
        }
        if !ok { return None; }
        u = out;
    }
    u.parse::<f64>().ok()
}

// cubic2d genome: coeffs[:10] -> dim0, [10:] -> dim1
fn cubic2d_eval(c: &[f64], x: f64, y: f64) -> (f64, f64) {
    // numpy x**3 -> libm pow(), NOT x*x*x [chaos-amplified:
    // ulp diffs diverge over 4500 iters -- measured
    // 0.2595 vs 0.2412 on specimen_cube2d_10577_8]
    let b = [1.0, x, y, x*x, x*y, y*y,
             x.powf(3.0), x*x*y, x*y*y, y.powf(3.0)];
    let mut d0 = 0.0; let mut d1 = 0.0;
    for i in 0..10 {
        d0 += c[i] * b[i];
        d1 += c[10 + i] * b[i];
    }
    (d0, d1)
}

fn cubic2d_step(c: &[f64], xy: (f64, f64)) -> (f64, f64) {
    cubic2d_eval(c, xy.0, xy.1)
}

// orbit + lyapunov per specimen_probe verbatim
fn specimen_reverify(path: &str) -> Val {
    let data = match std::fs::read(path) {
        Ok(d) => d, Err(_) => return Val::Null,
    };
    let arr = match npy_parse(&data) {
        Ok(a) => a, Err(_) => return Val::Null,
    };
    // oracle: len(c)!=20 -> None; ndim!=1 -> cubic2d
    // throws -> None. net: shape must be [20].
    if arr.shape.len() != 1 || arr.shape[0] != 20 {
        return Val::Null;
    }
    // '<U'/'str' dtype -> cubic2d matmul throws
    // oracle-side -> None
    if !arr.svals.is_empty() { return Val::Null; }
    let c = &arr.vals[..20];
    if c.iter().any(|v| !v.is_finite()) {
        return Val::Null;
    }
    // orbit: 500 transient + 6000 recorded
    let mut xy = (0.1f64, 0.2f64);
    let mut orb_x = Vec::with_capacity(6000);
    let bail = |p: (f64, f64)| {
        !p.0.is_finite() || !p.1.is_finite()
            || p.0.abs() > 1e6 || p.1.abs() > 1e6
    };
    for _ in 0..500 {
        xy = cubic2d_step(c, xy);
        if bail(xy) { return Val::Null; }
    }
    for _ in 0..6000 {
        xy = cubic2d_step(c, xy);
        if bail(xy) { return Val::Null; }
        orb_x.push(xy.0);
    }
    // require_series admission: population std
    let n = orb_x.len() as f64;
    let mean = orb_x.iter().sum::<f64>() / n;
    let var = orb_x.iter().map(|v| (v - mean).powi(2))
        .sum::<f64>() / n;
    if var.sqrt() < 1e-12 { return Val::Null; }
    // lyapunov2d: fresh x0, 500 transient,
    // eps=1e-8, 4000 iters
    let mut x0 = (0.1f64, 0.2f64);
    for _ in 0..500 {
        x0 = cubic2d_step(c, x0);
    }
    let eps = 1e-8f64;
    let mut xy2 = (x0.0 + eps, x0.1);
    let mut tot = 0.0f64;
    for _ in 0..4000 {
        let a = cubic2d_step(c, x0);
        let b2 = cubic2d_step(c, xy2);
        let dx = b2.0 - a.0; let dy = b2.1 - a.1;
        let dist = (dx*dx + dy*dy).sqrt();
        if dist < 1e-300 || !dist.is_finite() {
            tot = f64::NAN; break;
        }
        tot += (dist / eps).ln();
        x0 = a;
        xy2 = (a.0 + dx * (eps / dist),
               a.1 + dy * (eps / dist));
    }
    let lam = if tot.is_nan() { f64::NAN } else { tot / 4000.0 };
    let mut d = Vec::new();
    d.push((DictKeyV::Str("lyapunov".to_string()),
            Val::Float(lam)));
    Val::Dict(Rc::new(RefCell::new(DictV::from_entries(d))))
}

// ---------- spec 5f T1 WIRE TABLE ----------

fn tbl_err(edge: &str, msg: impl Into<String>) -> Val {
    Eval::errv(format!("{}: {}", edge, msg.into()))
}

// wire table {cols,rows} extraction; shape errors
// Refuse with the python wrapper's message
fn tbl_cols_rows(v: &Val, edge: &str)
    -> Result<(Vec<String>, Vec<Vec<Val>>), Val>
{
    let bad = || tbl_err(edge,
        "table must be {cols, rows} dict");
    let d = match v { Val::Dict(d) => d, _ => return Err(bad()) };
    let mut cols_v: Option<Val> = None;
    let mut rows_v: Option<Val> = None;
    for (k, val) in d.borrow().iter() {
        if let DictKeyV::Str(s) = k {
            if s == "cols" { cols_v = Some(val.clone()); }
            else if s == "rows" { rows_v = Some(val.clone()); }
        }
    }
    let cols_v = cols_v.ok_or_else(bad)?;
    let rows_v = rows_v.ok_or_else(bad)?;
    let mut cols = Vec::new();
    if let Val::List(cl) = &cols_v {
        for c in cl.borrow().iter() {
            match c {
                Val::Str(s) => cols.push((**s).clone()),
                _ => return Err(bad()),
            }
        }
    } else { return Err(bad()); }
    let mut rows = Vec::new();
    if let Val::List(rl) = &rows_v {
        for r in rl.borrow().iter() {
            match r {
                Val::List(cells) => {
                    let row: Vec<Val> =
                        cells.borrow().clone();
                    if row.len() != cols.len() {
                        return Err(tbl_err(edge,
                            "ragged row"));
                    }
                    rows.push(row);
                }
                _ => return Err(bad()),
            }
        }
    } else { return Err(bad()); }
    Ok((cols, rows))
}

// cell -> f64 for numeric coercion [pandas
// to_numeric(errors='coerce') parity: numeric
// strings parse, everything else -> None]
fn cell_f64(v: &Val) -> Option<f64> {
    match v {
        Val::Int(i) => Some(*i as f64),
        Val::Float(f) => {
            if f.is_finite() { Some(*f) } else { None }
        }
        Val::Str(s) => {
            let t = s.trim();
            if t.is_empty() { return None; }
            t.parse::<f64>().ok()
                .filter(|f| f.is_finite())
        }
        _ => None,
    }
}

// canonical tag for hash-consed key lookup
fn key_tag(v: &Val) -> String {
    match v {
        Val::Null => "N".into(),
        Val::Bool(b) => format!("B{}", *b as u8),
        Val::Int(i) => format!("F{:x}",
            (*i as f64).to_bits()),
        Val::Float(f) => format!("F{:x}", f.to_bits()),
        Val::Str(s) => format!("S{}:{}", s.len(), &**s),
        _ => "X".into(),
    }
}

// total order for group keys / min / max:
// num < str < bool < other < null-last is WRONG
// for pandas [null keys dropped upstream];
// deterministic rank order chosen: num, str,
// bool, exotic
fn cell_rank(v: &Val) -> u8 {
    match v {
        Val::Int(_) | Val::Float(_) => 0,
        Val::Str(_) => 1,
        Val::Bool(_) => 2,
        Val::Null => 3,
        _ => 4,
    }
}

fn cell_cmp(a: &Val, b: &Val) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    let ra = cell_rank(a);
    let rb = cell_rank(b);
    if ra != rb { return ra.cmp(&rb); }
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => x.cmp(y),
        (Val::Float(x), Val::Float(y)) =>
            x.total_cmp(y),
        (Val::Int(x), Val::Float(y)) =>
            (*x as f64).total_cmp(y),
        (Val::Float(x), Val::Int(y)) =>
            x.total_cmp(&(*y as f64)),
        (Val::Str(x), Val::Str(y)) => (**x).cmp(&**y),
        (Val::Bool(x), Val::Bool(y)) => x.cmp(y),
        _ => Equal,
    }
}

// count Null cells in columns whose non-null
// cells are ALL numeric [pandas _clean_frame
// isna-on-numeric-dtypes parity]
fn tbl_nullified(cols: &[String],
                 rows: &[Vec<Val>]) -> i64 {
    let mut nul = 0i64;
    for (ci, _c) in cols.iter().enumerate() {
        let mut numeric = true;
        for r in rows {
            match &r[ci] {
                Val::Null | Val::Int(_) | Val::Float(_) => {}
                _ => { numeric = false; break; }
            }
        }
        if !numeric { continue; }
        for r in rows {
            if matches!(r[ci], Val::Null) { nul += 1; }
        }
    }
    nul
}

fn tbl_make(cols: Vec<String>, rows: Vec<Vec<Val>>,
            extra: Vec<(&str, Val)>) -> Val {
    let nul = tbl_nullified(&cols, &rows);
    let n = rows.len() as i64;
    let mut entries = vec![
        (DictKeyV::Str("cols".into()),
         Val::List(Rc::new(RefCell::new(
             cols.iter().map(|c| Val::Str(Rc::new(c.clone())))
                 .collect())))),
        (DictKeyV::Str("rows".into()),
         Val::List(Rc::new(RefCell::new(
             rows.into_iter().map(|r| Val::List(
                 Rc::new(RefCell::new(r)))).collect())))),
        (DictKeyV::Str("n".into()), Val::Int(n)),
        (DictKeyV::Str("nullified".into()), Val::Int(nul)),
    ];
    entries.extend(extra.into_iter().map(|(k, v)|
        (DictKeyV::Str(k.into()), v)));
    Val::Dict(Rc::new(RefCell::new(DictV::from_entries(entries))))
}

// ---------- spec 5f T1 edge impls ----------

fn tbl_load_jsonl(path: &str, max_rows: i64,
                  edge: &str) -> Result<Val, Val> {
    let txt = std::fs::read_to_string(path).map_err(|e| {
        tbl_err(edge, format!("{}", io_err_py(&e, path)))
    })?;
    let mut recs: Vec<serde_json::Value> = Vec::new();
    let mut malformed = 0i64;
    for line in txt.lines() {
        let s = line.trim();
        if s.is_empty() { continue; }
        match serde_json::from_str::<serde_json::Value>(s) {
            Ok(v) => {
                recs.push(v);
                if recs.len() as i64 >= max_rows { break; }
            }
            Err(_) => malformed += 1,
        }
    }
    // pass 1: cols = first-seen key order
    let mut cols: Vec<String> = Vec::new();
    let mut col_idx: HashMap<String, usize> =
        HashMap::new();
    let mut objs: Vec<&serde_json::Map<String,
        serde_json::Value>> = Vec::new();
    for rec in &recs {
        let obj = match rec {
            serde_json::Value::Object(m) => m,
            _ => return Err(tbl_err(edge,
                "jsonl record not object")),
        };
        objs.push(obj);
        for k in obj.keys() {
            if !col_idx.contains_key(k) {
                col_idx.insert(k.clone(), cols.len());
                cols.push(k.clone());
            }
        }
    }
    let ncols = cols.len();
    // pass 2: rows aligned to cols; explicit null
    // and missing both -> Val::Null
    let mut raw: Vec<Vec<Val>> = Vec::new();
    for obj in &objs {
        let mut row = vec![Val::Null; ncols];
        for (k, v) in obj.iter() {
            let ki = col_idx[k.as_str()];
            row[ki] = json_v_to_val(v);
        }
        raw.push(row);
    }
    // dtype inference per column [pandas
    // DataFrame-from-records rules]:
    // non-null = cells that are not Val::Null
    let mut typed: Vec<Vec<Val>> = vec![Vec::new(); ncols];
    for ci in 0..ncols {
        let nn: Vec<&Val> = raw.iter()
            .map(|r| &r[ci])
            .filter(|v| !matches!(v, Val::Null))
            .collect();
        let has_null = nn.len() != raw.len();
        let all_int = !nn.is_empty() && nn.iter()
            .all(|v| matches!(v, Val::Int(_)));
        let all_num = !nn.is_empty() && nn.iter()
            .all(|v| matches!(v, Val::Int(_)
                              | Val::Float(_)));
        let all_null = nn.is_empty();
        let as_float = all_num || all_null
            || (all_int && has_null);
        for r in &raw {
            let cell = r[ci].clone();
            typed[ci].push(match cell {
                Val::Int(i) if as_float => Val::Float(i as f64),
                other => other,
            });
        }
    }
    let n_out = raw.len() as i64;
    let rows: Vec<Vec<Val>> = (0..raw.len())
        .map(|ri| (0..ncols)
            .map(|ci| typed[ci][ri].clone()).collect())
        .collect();
    Ok(tbl_make(cols, rows, vec![
        ("truncated", Val::Bool(n_out >= max_rows)),
        ("malformed", Val::Int(malformed)),
    ]))
}

// pandas default NA strings -> null
fn csv_na(s: &str) -> bool {
    matches!(s,
        "" | "#N/A" | "#N/A N/A" | "#NA" | "-1.#IND"
        | "-1.#QNAN" | "-NaN" | "-nan" | "1.#IND"
        | "1.#QNAN" | "<NA>" | "N/A" | "NA" | "NULL"
        | "NaN" | "None" | "n/a" | "nan" | "null")
}

fn csv_int(s: &str) -> Option<i64> {
    let t = s.trim();
    if t.is_empty() { return None; }
    let (sign, rest) = if let Some(r) = t.strip_prefix('-') {
        (-1i128, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (1i128, r)
    } else { (1i128, t) };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<i128>().ok()
        .map(|v| v * sign)
        .and_then(|v| i64::try_from(v).ok())
}

fn tbl_load_csv(path: &str, max_rows: i64,
                edge: &str) -> Result<Val, Val> {
    let txt = std::fs::read_to_string(path).map_err(|e| {
        tbl_err(edge, format!("{}", io_err_py(&e, path)))
    })?;
    // RFC4180-ish parse: quoted fields, "" escape,
    // embedded newlines; \r\n tolerant
    let mut grid: Vec<Vec<String>> = Vec::new();
    let mut field = String::new();
    let mut row: Vec<String> = Vec::new();
    let mut in_q = false;
    let mut chars = txt.chars().peekable();
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else { in_q = false; }
            } else { field.push(c); }
            continue;
        }
        match c {
            '"' if field.is_empty() => in_q = true,
            ',' => { row.push(std::mem::take(&mut field)); }
            '\n' => {
                row.push(std::mem::take(&mut field));
                grid.push(std::mem::take(&mut row));
            }
            '\r' => {
                if chars.peek() == Some(&'\n') { chars.next(); }
                row.push(std::mem::take(&mut field));
                grid.push(std::mem::take(&mut row));
            }
            _ => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        grid.push(row);
    }
    if grid.is_empty() {
        return Ok(tbl_make(vec![], vec![], vec![
            ("truncated", Val::Bool(false)),
            ("malformed", Val::Int(0)),
        ]));
    }
    let cols: Vec<String> = grid.remove(0);
    let ncols = cols.len();
    let mut cells: Vec<Vec<Option<String>>> = Vec::new();
    for r in grid {
        if r.len() > ncols {
            return Err(tbl_err(edge, format!(
                "csv ragged row: expected {} fields",
                ncols)));
        }
        let mut rr = r;
        while rr.len() < ncols { rr.push(String::new()); }
        cells.push(rr.into_iter()
            .map(|s| if csv_na(&s) { None } else {
                Some(s) }).collect());
        if cells.len() as i64 >= max_rows { break; }
    }
    // per-column dtype inference [pandas C parser]:
    // all-int -> Int [nulls upcast Float]; all-float
    // -> Float; all True/False no-null -> Bool;
    // else Str
    let nrows = cells.len();
    let mut typed: Vec<Vec<Val>> = vec![Vec::new(); ncols];
    for ci in 0..ncols {
        let raw: Vec<Option<&str>> = cells.iter()
            .map(|r| r[ci].as_deref()).collect();
        let has_null = raw.iter().any(|c| c.is_none());
        let vals: Vec<&str> = raw.iter()
            .filter_map(|c| *c).collect();
        let all_int = !vals.is_empty() && vals.iter()
            .all(|s| csv_int(s).is_some());
        let all_float = !vals.is_empty() && vals.iter()
            .all(|s| s.trim().parse::<f64>().is_ok());
        let all_bool = !vals.is_empty() && !has_null
            && vals.iter().all(|s| *s == "True"
                               || *s == "False");
        let col_float = all_float
            || (all_int && has_null);
        let col_int = all_int && !has_null;
        for r in &cells {
            let cell = match &r[ci] {
                None => Val::Null,
                Some(s) => {
                    if col_int {
                        Val::Int(csv_int(s).unwrap_or(0))
                    } else if col_float {
                        match s.trim().parse::<f64>() {
                            Ok(f) if f.is_finite() =>
                                Val::Float(f),
                            _ => Val::Null, // inf/nan ->
                                // nullified below
                        }
                    } else if all_bool {
                        Val::Bool(*s == "True")
                    } else {
                        Val::Str(Rc::new(s.clone()))
                    }
                }
            };
            typed[ci].push(cell);
        }
    }
    let n_out = nrows as i64;
    let rows: Vec<Vec<Val>> = (0..nrows)
        .map(|ri| (0..ncols)
            .map(|ci| typed[ci][ri].clone()).collect())
        .collect();
    Ok(tbl_make(cols, rows, vec![
        ("truncated", Val::Bool(n_out >= max_rows)),
        ("malformed", Val::Int(0)),
    ]))
}

// ---------- spec 5f T1 dispatch ----------

impl Eval {
    fn tbl_edge(&mut self, name: &str,
                args: Vec<Val>) -> Val {
        use Val::*;
        macro_rules! need {
            ($i:expr, $n:expr) => {
                if args.len() < $n {
                    return tbl_err(name, "arity");
                }
                let _ = $i;
            };
        }
        match name {
            "core_table_load" => {
                need!(0, 1);
                if args.len() > 2 {
                    return tbl_err(name, "arity");
                }
                let p = match cpath_str(&args[0], name,
                                        "_ctload") {
                    Ok(p) => p, Result::Err(e) => return e,
                };
                let mut max_rows = 100000i64;
                if args.len() == 2 {
                    max_rows = match &args[1] {
                        Val::Int(i) => *i,
                        Val::Float(f) => *f as i64,
                        _ => return tbl_err(name,
                            "max_rows must be number"),
                    };
                }
                if p.ends_with(".jsonl") {
                    match tbl_load_jsonl(&p, max_rows, name) {
                        Ok(v) => v, Result::Err(e) => return e,
                    }
                } else {
                    match tbl_load_csv(&p, max_rows, name) {
                        Ok(v) => v, Result::Err(e) => return e,
                    }
                }
            }
            "core_table_join" => {
                need!(0, 3);
                if args.len() > 4 {
                    return tbl_err(name, "arity");
                }
                let how = if args.len() == 4 {
                    match &args[3] {
                        Val::Str(s) => (**s).clone(),
                        _ => return tbl_err(name,
                            "how must be inner|left|outer"),
                    }
                } else { "inner".to_string() };
                if !["inner", "left", "outer"]
                    .contains(&how.as_str()) {
                    return tbl_err(name,
                        "how must be inner|left|outer");
                }
                match tbl_join(&args[0], &args[1], &args[2],
                               &how, name) {
                    Ok(v) => v, Result::Err(e) => return e,
                }
            }
            "core_group_agg" => {
                need!(0, 3);
                if args.len() != 3 {
                    return tbl_err(name, "arity");
                }
                match tbl_group_agg(&args[0], &args[1],
                                    &args[2], name) {
                    Ok(v) => v, Result::Err(e) => return e,
                }
            }
            "core_rolling" => {
                need!(0, 3);
                if args.len() > 4 {
                    return tbl_err(name, "arity");
                }
                let op = if args.len() == 4 {
                    match &args[3] {
                        Val::Str(s) => (**s).clone(),
                        _ => return tbl_err(name,
                            "rolling op must be mean|sum|std|min|max"),
                    }
                } else { "mean".to_string() };
                match tbl_rolling(&args[0], &args[1], &args[2],
                                  &op, name) {
                    Ok(v) => v, Result::Err(e) => return e,
                }
            }
            _ => tbl_err(name, "not a table edge"),
        }
    }
}

fn tbl_keys_arg(v: &Val, edge: &str)
    -> Result<Vec<String>, Val>
{
    match v {
        Val::Str(s) => Ok(vec![(**s).clone()]),
        Val::List(l) => {
            let mut out = Vec::new();
            for x in l.borrow().iter() {
                match x {
                    Val::Str(s) => out.push((**s).clone()),
                    _ => return Err(tbl_err(edge,
                        "keys must be strings")),
                }
            }
            Ok(out)
        }
        _ => Err(tbl_err(edge, "keys must be str|list")),
    }
}

fn tbl_join(ta: &Val, tb: &Val, keys_v: &Val,
            how: &str, edge: &str) -> Result<Val, Val> {
    let keys = tbl_keys_arg(keys_v, edge)?;
    let (acols, arows) = tbl_cols_rows(ta, edge)?;
    let (bcols, brows) = tbl_cols_rows(tb, edge)?;
    let aidx: HashMap<&str, usize> = acols.iter()
        .enumerate().map(|(i, c)| (c.as_str(), i))
        .collect();
    let bidx: HashMap<&str, usize> = bcols.iter()
        .enumerate().map(|(i, c)| (c.as_str(), i))
        .collect();
    let mut missing = Vec::new();
    for k in &keys {
        if !aidx.contains_key(k.as_str())
            || !bidx.contains_key(k.as_str()) {
            missing.push(k.clone());
        }
    }
    if !missing.is_empty() {
        let list = missing.iter()
            .map(|m| format!("'{}'", m))
            .collect::<Vec<_>>().join(", ");
        return Err(tbl_err(edge,
            format!("join keys missing: [{}]", list)));
    }
    let ka: Vec<usize> = keys.iter()
        .map(|k| aidx[k.as_str()]).collect();
    let kb: Vec<usize> = keys.iter()
        .map(|k| bidx[k.as_str()]).collect();
    // output cols: a.cols then tb cols minus keys,
    // '_r' suffix on right-table collisions
    let mut out_cols = acols.clone();
    // map each out col -> (side, src idx); side 0=a 1=b
    let mut src: Vec<(u8, usize)> = acols.iter()
        .enumerate().map(|(i, _)| (0u8, i)).collect();
    for (bi, bc) in bcols.iter().enumerate() {
        if keys.contains(bc) { continue; }
        if aidx.contains_key(bc.as_str()) {
            out_cols.push(format!("{}_r", bc));
        } else {
            out_cols.push(bc.clone());
        }
        src.push((1u8, bi));
    }
    // index b rows by key tag
    let mut bmap_keys: HashMap<String, Vec<usize>> =
        HashMap::new();
    for (ri, row) in brows.iter().enumerate() {
        let t = kb.iter()
            .map(|&i| key_tag(&row[i]))
            .collect::<Vec<_>>().join("\u{1}");
        bmap_keys.entry(t).or_default().push(ri);
    }
    let mut matched_b: Vec<bool> = vec![false; brows.len()];
    let mut out_rows: Vec<Vec<Val>> = Vec::new();
    for arow in &arows {
        let tag = ka.iter()
            .map(|&i| key_tag(&arow[i]))
            .collect::<Vec<_>>().join("\u{1}");
        let hits = bmap_keys.get(&tag);
        match hits {
            Some(rs) if !rs.is_empty() => {
                for &ri in rs {
                    matched_b[ri] = true;
                    let brow = &brows[ri];
                    let mut orow: Vec<Val> = Vec::new();
                    for &(side, si) in &src {
                        orow.push(if side == 0 {
                            arow[si].clone()
                        } else { brow[si].clone() });
                    }
                    out_rows.push(orow);
                }
            }
            _ => {
                if how == "inner" { continue; }
                let mut orow: Vec<Val> = Vec::new();
                for &(side, si) in &src {
                    orow.push(if side == 0 {
                        arow[si].clone()
                    } else { Val::Null });
                }
                out_rows.push(orow);
            }
        }
    }
    if how == "outer" {
        for (ri, brow) in brows.iter().enumerate() {
            if matched_b[ri] { continue; }
            let mut orow: Vec<Val> = Vec::new();
            for &(side, si) in &src {
                orow.push(if side == 0 {
                    Val::Null
                } else { brow[si].clone() });
            }
            // right-only rows still carry the join
            // key [pandas outer-merge parity]
            for (ki, &ai) in ka.iter().enumerate() {
                orow[ai] = brow[kb[ki]].clone();
            }
            out_rows.push(orow);
        }
    }
    Ok(tbl_make(out_cols, out_rows, vec![]))
}

fn tbl_group_agg(t: &Val, keys_v: &Val,
                 aggs_v: &Val, edge: &str)
    -> Result<Val, Val> {
    let (cols, rows) = tbl_cols_rows(t, edge)?;
    let keys = tbl_keys_arg(keys_v, edge)?;
    let cidx: HashMap<&str, usize> = cols.iter()
        .enumerate().map(|(i, c)| (c.as_str(), i))
        .collect();
    for k in &keys {
        if !cidx.contains_key(k.as_str()) {
            return Err(tbl_err(edge,
                format!("group key missing: {}", k)));
        }
    }
    let d = match aggs_v {
        Val::Dict(d) => d, _ => return Err(tbl_err(edge,
            "aggs must be dict")),
    };
    const OPS: &[&str] = &["mean", "sum", "count",
        "min", "max", "std", "median"];
    let mut aggs: Vec<(String, String, usize)> =
        Vec::new();
    let mut bad: Vec<String> = Vec::new();
    for (k, v) in d.borrow().iter() {
        let col = match k {
            DictKeyV::Str(s) => s.clone(), _ => continue,
        };
        let op = match v {
            Val::Str(s) => (**s).clone(),
            _ => String::new(),
        };
        if !OPS.contains(&op.as_str()) {
            bad.push(format!("{}: {}", col, op));
            continue;
        }
        let ci = match cidx.get(col.as_str()) {
            Some(&i) => i,
            None => return Err(tbl_err(edge,
                format!("agg col missing: {}", col))),
        };
        aggs.push((col, op, ci));
    }
    if !bad.is_empty() {
        return Err(tbl_err(edge, format!(
            "unknown agg ops: {{{}}}",
            bad.join(", "))));
    }
    let kidx: Vec<usize> = keys.iter()
        .map(|k| cidx[k.as_str()]).collect();
    // group: BTreeMap on key-cell vec -> row idxs;
    // null key cells drop the row [pandas
    // groupby dropna parity]
    struct KVec(Vec<Val>);
    impl PartialEq for KVec {
        fn eq(&self, o: &Self) -> bool {
            self.cmp(o) == std::cmp::Ordering::Equal
        }
    }
    impl Eq for KVec {}
    impl PartialOrd for KVec {
        fn partial_cmp(&self, o: &Self)
            -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for KVec {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            for (a, b) in self.0.iter().zip(o.0.iter()) {
                let c = cell_cmp(a, b);
                if c != std::cmp::Ordering::Equal {
                    return c;
                }
            }
            self.0.len().cmp(&o.0.len())
        }
    }
    let mut groups: std::collections::BTreeMap<
        KVec, Vec<usize>> = std::collections::BTreeMap::new();
    for (ri, row) in rows.iter().enumerate() {
        let mut kv = Vec::with_capacity(kidx.len());
        let mut drop = false;
        for &ki in &kidx {
            if matches!(row[ki], Val::Null) {
                drop = true; break;
            }
            kv.push(row[ki].clone());
        }
        if drop { continue; }
        groups.entry(KVec(kv)).or_default().push(ri);
    }
    let mut out_cols = keys.clone();
    for (col, op, _) in &aggs {
        out_cols.push(format!("{}_{}", col, op));
    }
    let mut out_rows: Vec<Vec<Val>> = Vec::new();
    for (KVec(kv), idxs) in &groups {
        let mut orow: Vec<Val> = kv.clone();
        for (_col, op, ci) in &aggs {
            let cells: Vec<&Val> = idxs.iter()
                .map(|&ri| &rows[ri][*ci]).collect();
            orow.push(tbl_agg_val(op, &cells));
        }
        out_rows.push(orow);
    }
    Ok(tbl_make(out_cols, out_rows, vec![]))
}

fn tbl_agg_val(op: &str, cells: &[&Val]) -> Val {
    match op {
        "count" => Val::Int(cells.iter()
            .filter(|v| !matches!(v, Val::Null))
            .count() as i64),
        "min" | "max" => {
            let mut best: Option<&Val> = None;
            for v in cells {
                if matches!(v, Val::Null) { continue; }
                best = Some(match best {
                    None => *v,
                    Some(b) => {
                        let c = cell_cmp(v, b);
                        if (op == "min"
                            && c == std::cmp::Ordering::Less)
                            || (op == "max"
                            && c == std::cmp::Ordering::Greater)
                        { *v } else { b }
                    }
                });
            }
            best.cloned().unwrap_or(Val::Null)
        }
        _ => {
            // numeric ops: coerce each cell
            let nums: Vec<f64> = cells.iter()
                .filter_map(|v| cell_f64(v)).collect();
            match op {
                "mean" => {
                    if nums.is_empty() { Val::Null }
                    else { Val::Float(nums.iter()
                        .sum::<f64>() / nums.len() as f64) }
                }
                "sum" => {
                    // pandas: int col -> int sum;
                    // anything coerced -> float sum
                    let nn: Vec<&&Val> = cells.iter()
                        .filter(|v| !matches!(v, Val::Null))
                        .collect();
                    if !nn.is_empty() && nn.iter()
                        .all(|v| matches!(v, Val::Int(_)))
                    {
                        let isum: i128 = nn.iter()
                            .map(|v| match v {
                                Val::Int(i) => *i as i128,
                                _ => 0,
                            }).sum();
                        if isum >= i64::MIN as i128
                            && isum <= i64::MAX as i128 {
                            Val::Int(isum as i64)
                        } else {
                            Val::Float(isum as f64)
                        }
                    } else {
                        Val::Float(nums.iter().sum())
                    }
                }
                "std" => {
                    if nums.len() < 2 { return Val::Null; }
                    let m = nums.iter().sum::<f64>()
                        / nums.len() as f64;
                    let v = nums.iter()
                        .map(|x| (x - m) * (x - m)).sum::<f64>()
                        / (nums.len() - 1) as f64;
                    Val::Float(v.sqrt())
                }
                "median" => {
                    if nums.is_empty() { return Val::Null; }
                    let mut s = nums.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    let n = s.len();
                    if n % 2 == 1 {
                        Val::Float(s[n / 2])
                    } else {
                        Val::Float((s[n / 2 - 1] + s[n / 2])
                                    / 2.0)
                    }
                }
                _ => Val::Null,
            }
        }
    }
}

fn tbl_rolling(t: &Val, col_v: &Val, w_v: &Val,
               op: &str, edge: &str) -> Result<Val, Val> {
    const OPS: &[&str] = &["mean", "sum", "std",
        "min", "max"];
    if !OPS.contains(&op) {
        return Err(tbl_err(edge,
            "rolling op must be mean|sum|std|min|max"));
    }
    let col = match col_v {
        Val::Str(s) => (**s).clone(),
        _ => return Err(tbl_err(edge,
            "col must be string")),
    };
    let w = match w_v {
        Val::Int(i) => *i,
        Val::Float(f) => *f as i64,
        _ => return Err(tbl_err(edge,
            "window must be >= 1")),
    };
    if w < 1 {
        return Err(tbl_err(edge, "window must be >= 1"));
    }
    let (cols, rows) = tbl_cols_rows(t, edge)?;
    let ci = cols.iter().position(|c| *c == col)
        .ok_or_else(|| tbl_err(edge,
            format!("rolling col missing: {}", col)))?;
    let w = w as usize;
    let mut vals: Vec<Val> = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        if i + 1 < w {
            vals.push(Val::Null);
            continue;
        }
        let lo = i + 1 - w;
        let win: Vec<&Val> = rows[lo..=i]
            .iter().map(|r| &r[ci]).collect();
        // any null/non-numeric in window -> null
        // [pandas min_periods=w parity]
        let nums: Option<Vec<f64>> = win.iter()
            .map(|v| cell_f64(v))
            .collect();
        let nums = match nums {
            Some(n) if n.len() == w => n,
            _ => { vals.push(Val::Null); continue; }
        };
        let v = match op {
            "mean" => Val::Float(
                nums.iter().sum::<f64>() / w as f64),
            "sum" => Val::Float(nums.iter().sum()),
            "min" => Val::Float(nums.iter()
                .cloned().fold(f64::INFINITY,
                    f64::min)),
            "max" => Val::Float(nums.iter()
                .cloned().fold(f64::NEG_INFINITY,
                    f64::max)),
            "std" => {
                if w < 2 { Val::Null } else {
                    let m = nums.iter().sum::<f64>()
                        / w as f64;
                    let vv = nums.iter()
                        .map(|x| (x - m) * (x - m)).sum::<f64>()
                        / (w - 1) as f64;
                    Val::Float(vv.sqrt())
                }
            }
            _ => Val::Null,
        };
        vals.push(v);
    }
    Ok(Val::Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
        (DictKeyV::Str("values".into()),
         Val::List(Rc::new(RefCell::new(vals)))),
        (DictKeyV::Str("col".into()),
         Val::Str(Rc::new(col))),
        (DictKeyV::Str("w".into()), Val::Int(w as i64)),
        (DictKeyV::Str("op".into()),
         Val::Str(Rc::new(op.to_string()))),
    ])))))
}

// ---------- spec 5e PUBLISHED DECLARATIONS ----------

fn decl_doc(edge: &str) -> Result<serde_json::Value, Val> {
    decl_doc_named(edge, "estate_declarations.json")
}

fn decl_doc_named(edge: &str, fname: &str)
    -> Result<serde_json::Value, Val>
{
    let root = engine_root().ok_or_else(|| Eval::errv(
        format!("{}: declarations unavailable -- no \
                 engine root", edge)))?;
    let p = root.join(fname);
    let txt = std::fs::read_to_string(&p).map_err(|e| {
        Eval::errv(format!("{}: declarations unreadable: {}",
                           edge, io_err_py(&e,
                               &p.to_string_lossy())))
    })?;
    serde_json::from_str(&txt).map_err(|e| Eval::errv(
        format!("{}: declarations corrupt: {}", edge, e)))
}

fn decl_str(v: &Val, edge: &str, what: &str)
    -> Result<String, Val>
{
    match v {
        Val::Str(s) => Ok((**s).clone()),
        _ => Err(Eval::errv(format!(
            "{}: {} must be string", edge, what))),
    }
}

fn decl_strs(v: &Val, edge: &str) -> Result<Vec<String>, Val> {
    match v {
        Val::List(l) => {
            let mut out = Vec::new();
            for x in l.borrow().iter() {
                match x {
                    Val::Str(s) => out.push((**s).clone()),
                    _ => return Err(Eval::errv(format!(
                        "{}: list must be strings", edge))),
                }
            }
            Ok(out)
        }
        _ => Err(Eval::errv(format!(
            "{}: need list", edge))),
    }
}

fn decl_wrap(gen_t: f64, data: serde_json::Value) -> Val {
    decl_wrap_sla(gen_t, data, 1800.0)
}

fn decl_wrap_sla(gen_t: f64, data: serde_json::Value,
                 sla_s: f64) -> Val {
    let age = now_f64() - gen_t;
    Val::Dict(Rc::new(RefCell::new(DictV::from_entries(vec![
        (DictKeyV::Str("data".into()), json_v_to_val(&data)),
        (DictKeyV::Str("age_s".into()), Val::Float(age)),
        (DictKeyV::Str("stale".into()),
         Val::Bool(age > sla_s)),
    ]))))
}

// ---------- core_* edge helpers [E1] ----------

fn cpath_str(v: &Val, edge: &str, guard: &str)
    -> Result<String, Val>
{
    match v {
        Val::Str(s) => {
            let p = (**s).clone();
            match path_ok(&p, guard) { Ok(()) => Ok(p), Err(e) => Err(e) }
        }
        _ => Err(Eval::errv(format!("{}: path must be string", edge))),
    }
}

// '%Y-%m-%d %H:%M:%S' local-time -> epoch [chrono Local,
// DST-correct like python .timestamp()]
fn iso_epoch(s: &str) -> Option<f64> {
    let t: String = s.chars().take(19).collect();
    let ndt = chrono::NaiveDateTime::parse_from_str(
        &t, "%Y-%m-%d %H:%M:%S").ok()?;
    let lt = ndt.and_local_timezone(chrono::Local);
    let odt = lt.single().or_else(|| lt.earliest())?;
    Some(odt.timestamp() as f64
        + odt.timestamp_subsec_nanos() as f64 / 1e9)
}

// core_epoch: bool->0.0; num->float; str->ISO[:19]->epoch; else 0.0
fn epoch_val(v: &Val) -> Val {
    match v {
        Val::Bool(_) => Val::Float(0.0),
        Val::Int(i) => Val::Float(*i as f64),
        Val::Float(f) => Val::Float(*f),
        Val::Str(s) => Val::Float(iso_epoch(s).unwrap_or(0.0)),
        _ => Val::Float(iso_epoch(&str_val(v)).unwrap_or(0.0)),
    }
}

// ledger.parse_t: None->0; num->float; str->float() else ISO; else 0.0
fn parse_t_val(v: &Val) -> f64 {
    match v {
        Val::Null => 0.0,
        Val::Int(i) => *i as f64,
        Val::Float(f) => *f,
        Val::Bool(b) => if *b {1.0} else {0.0},
        Val::Str(s) => {
            let t = s.trim();
            if let Ok(f) = t.parse::<f64>() { return f; }
            iso_epoch(t).unwrap_or(0.0)
        }
        _ => {
            let s = str_val(v);
            let t = s.trim();
            if let Ok(f) = t.parse::<f64>() { f } else { iso_epoch(t).unwrap_or(0.0) }
        }
    }
}

// python str() of a json scalar for verdict keys
fn json_scalar_str(x: &serde_json::Value) -> String {
    match x {
        serde_json::Value::Null => "None".into(),
        serde_json::Value::Bool(b) => if *b {"True"} else {"False"}.into(),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() { i.to_string() }
            else if let Some(u) = n.as_u64() { u.to_string() }
            else { py_float_repr(n.as_f64().unwrap_or(0.0)) }
        }
        serde_json::Value::String(s) => s.clone(),
        _ => x.to_string(),
    }
}

// _tail_lines port: bounded backward 64KB-chunk read,
// last n complete lines, utf8-lossy decode
// python-parity arity gate [KILL-N13]: CPython
// TypeError text for arg-count mismatches vs
// kin_lang's BUILTINS[name](*args) -- covers BOTH
// acceptance and message shape. signatures live in
// builtin_sigs.rs [generated from inspect].
fn arity_gate(name: &str, args: &[Val]) -> Option<Val> {
    let sg = crate::builtin_sigs::sig(name)?;
    let got = args.len();
    if got < sg.req {
        let miss: Vec<&str> = sg.params.split(',')
            .skip(got).take(sg.req - got).collect();
        let quoted: Vec<String> = miss.iter()
            .map(|p| format!("'{}'", p)).collect();
        let plist = if quoted.len() == 1 {
            quoted[0].clone()
        } else if quoted.len() == 2 {
            format!("{} and {}", quoted[0], quoted[1])
        } else {
            let (last, rest) = quoted.split_last().unwrap();
            format!("{}, and {}", rest.join(", "), last)
        };
        let pl = if sg.req - got == 1 {
            "argument" } else { "arguments" };
        return Some(Eval::errv(format!(
            "{}: {}() missing {} required positional {}: {}",
            name, sg.fname, sg.req - got, pl, plist)));
    }
    if !sg.va && got > sg.tot {
        let given = if got == 1 { "was" } else { "were" };
        if sg.req < sg.tot {
            return Some(Eval::errv(format!(
                "{}: {}() takes from {} to {} positional arguments but {} {} given",
                name, sg.fname, sg.req, sg.tot, got, given)));
        }
        let pa = if sg.tot == 1 { "argument" } else { "arguments" };
        return Some(Eval::errv(format!(
            "{}: {}() takes {} positional {} but {} {} given",
            name, sg.fname, sg.tot, pa, got, given)));
    }
    None
}

// python str(OSError) shape: "[Errno N] msg: 'path'"
fn io_err_py(e: &std::io::Error, path: &str) -> String {
    let n = e.raw_os_error().unwrap_or(0);
    let msg = e.to_string();
    let msg = msg.split(" (os error").next()
        .unwrap_or(&msg).to_string();
    format!("[Errno {}] {}: '{}'", n, msg, path)
}

fn tail_lines(path: &str, n: i64)
    -> std::io::Result<Vec<String>>
{
    use std::io::{Read, Seek, SeekFrom};
    if n <= 0 { return Ok(Vec::new()); }
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len();
    // backward chunked read: last n lines need at most
    // n+1 newlines [n complete lines + boundary]. the old
    // whole-file read made every tail call O(file size) --
    // estate_graph prof: core_tail_jsonl 342 calls / 10.9s.
    const CHUNK: u64 = 64 * 1024;
    let want_nl = n as u64 + 1;
    let mut chunks: Vec<Vec<u8>> = Vec::new();
    let mut nl = 0u64;
    let mut pos = size;
    while pos > 0 && nl < want_nl {
        let start = pos.saturating_sub(CHUNK);
        let mut tmp = vec![0u8; (pos - start) as usize];
        f.seek(SeekFrom::Start(start))?;
        f.read_exact(&mut tmp)?;
        nl += tmp.iter().filter(|&&b| b == b'\n').count() as u64;
        chunks.push(tmp);
        pos = start;
    }
    let mut data: Vec<u8> = Vec::new();
    for c in chunks.iter().rev() { data.extend_from_slice(c); }
    let text = String::from_utf8_lossy(&data);
    let mut lines: Vec<&str> = text.split('\n').collect();
    if lines.last().map_or(false, |l| l.is_empty()) {
        lines.pop();
    }
    let n = n as usize;
    let start = lines.len().saturating_sub(n);
    Ok(lines[start..].iter().map(|l| l.trim_end_matches('\r')
        .to_string()).collect())
}

fn walk_collect(base: &std::path::Path, dir: &std::path::Path,
                out: &mut Vec<(String, u64, f64)>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            // python os.walk parity [rootdata census:
            // state_audit n_state_files 79->0]:
            // DirEntry::metadata is symlink_metadata
            // -- does NOT follow links, so every
            // symlinked file was skipped. os.walk
            // lists symlink-to-FILE in files and
            // follows it; symlink-to-DIR lands in
            // dirs but is NOT descended
            // [followlinks=False].
            let is_link = std::fs::symlink_metadata(&p)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_link {
                if let Ok(md) = std::fs::metadata(&p) {
                    if md.is_file() {
                        push_walk_entry(base, &p, &md, out);
                    }
                }
                continue;
            }
            if p.is_dir() {
                walk_collect(base, &p, out);
            } else if let Ok(md) = e.metadata() {
                if md.is_file() {
                    push_walk_entry(base, &p, &md, out);
                }
            }
        }
    }
}

fn push_walk_entry(base: &std::path::Path, p: &std::path::Path,
                   md: &std::fs::Metadata,
                   out: &mut Vec<(String, u64, f64)>) {
    let rel = p.strip_prefix(base).unwrap_or(p)
        .to_string_lossy().replace('\\', "/");
    let mt = md.modified().ok()
        .and_then(|t| t.duration_since(
            std::time::UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs_f64());
    out.push((rel, md.len(), mt));
}

fn pinned_version() -> String {
    // 'mc-' + sha256(kernel tree)[:12]; 'mc-unknown' fallback.
    // engine-core 2026-01-01: kernel = mathcore.py facade +
    // engine/** sections -- identical recipe to
    // ledger._core_version [all .py paths sorted, bytes
    // concatenated] so kin-stamped and python-ledger-stamped
    // rows carry the same provenance hash.
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("KIN_MATHCORE") {
        cands.push(std::path::PathBuf::from(p));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            // target/debug -> kin/native/target/debug;
            // mathcore.py sits at project root [4 up]
            cands.push(d.join("../../../../mathcore.py"));
        }
    }
    for rel in ["mathcore.py", "../mathcore.py",
                "../../mathcore.py", "../../../mathcore.py"] {
        cands.push(std::path::PathBuf::from(rel));
    }
    for c in cands {
        if std::fs::read(&c).is_err() { continue; }
        let mut paths: Vec<std::path::PathBuf> = vec![c.clone()];
        if let Some(dir) = c.parent() {
            collect_py(&dir.join("engine"), &mut paths);
        }
        paths.sort();
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        for p in &paths {
            if let Ok(bytes) = std::fs::read(p) { h.update(&bytes); }
        }
        let hex = format!("{:x}", h.finalize());
        return format!("mc-{}", &hex[..12]);
    }
    "mc-unknown".to_string()
}

fn collect_py(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let mut ents: Vec<_> = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok()).collect(),
        Err(_) => return,
    };
    ents.sort_by_key(|e| e.file_name());
    for e in ents {
        let p = e.path();
        if p.is_dir() {
            collect_py(&p, out);
        } else if p.extension().map_or(false, |x| x == "py") {
            out.push(p);
        }
    }
}

const CORRECTION_CLASSES: &[&str] = &[
    "EXCEPTION", "DISCORDANT", "STILL-SICK", "MISS",
    "BATTERY-FAIL", "KERNEL HASH MISMATCH",
];
const DEVIATION_VOCAB: &[&str] = &[
    "OUT-OF-PATTERN", "SNAPPED", "RECOVERED",
    "VERIFIED-CHAOS", "chaotic-attractor-present",
    "contracting-verified", "marginal-zero",
    "CONCORDANT", "HIT", "refused-",
];

// ---------- ledger emit_row port [core_emit_row/dedupe_emit] ----------


// dependent-engine registry [KIN-ONLY ENDSTATE
// role-(c)]: edges routed to kin_engine_helper.py.
// entries leave this list as native ports land;
// the shim itself is deleted when the list empties.
// pruned 2026-12-31 [R1 ruling]: 8 zero-consumer
// math edges removed -- spec 5c rows struck,
// kin_lang @B wrappers deleted, SIGS regenerated.
// EMPTIED 2026-12-31 [5f-T2 ruling]: last edge
// core_tautology_scan became a published-data read
// [tautology_publish.py -> tautology_scan.json] --
// kin_engine_helper.py deleted, helper_call is
// dead scaffolding kept only for list-refill.
const HELPER_EDGES: &[&str] = &[
];

// spec 5e: declaration-backed edges served from
// estate_declarations.json [native data-reads]
const DECL_EDGES: &[&str] = &[
    "core_cache_shape",
    "core_declared_ledgers",
    "core_entrypoint_map",
    "core_estate_modules",
    "core_imports_of",
    "core_lane_ledgers",
    "core_lane_profile",
];

fn now_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default().as_secs_f64()
}

fn dict_get(v: &Val, key: &str) -> Option<Val> {
    if let Val::Dict(d) = v {
        let k = DictKeyV::Str(key.to_string());
        d.borrow().iter().find(|(kk, _)| dictkey_eq(kk, &k))
            .map(|(_, v)| v.clone())
    } else { None }
}

fn dictkey_eq(a: &DictKeyV, b: &DictKeyV) -> bool {
    match (a, b) {
        (DictKeyV::Str(x), DictKeyV::Str(y)) => x == y,
        (DictKeyV::Null, DictKeyV::Null) => true,
        (DictKeyV::Bool(x), DictKeyV::Bool(y)) => x == y,
        (DictKeyV::Int(x), DictKeyV::Int(y)) => x == y,
        (DictKeyV::Float(x), DictKeyV::Float(y)) => x == y,
        _ => false,
    }
}

fn dict_set(v: &Val, key: &str, val: Val) {
    if let Val::Dict(d) = v {
        let k = DictKeyV::Str(key.to_string());
        let mut b = d.borrow_mut();
        if let Some(slot) = b.entries.iter_mut().find(|(kk, _)| dictkey_eq(kk, &k)) {
            slot.1 = val;
        } else {
            b.push_raw(k, val);
        }
    }
}

fn dict_without(v: &Val, keys: &[&str]) -> Val {
    if let Val::Dict(d) = v {
        let items: Vec<(DictKeyV, Val)> = d.borrow().iter()
            .filter(|(k, _)| !matches!(k, DictKeyV::Str(s)
                if keys.contains(&s.as_str())))
            .cloned().collect();
        Val::Dict(Rc::new(RefCell::new(DictV::from_entries(items))))
    } else { v.clone() }
}

fn truthy_val(v: &Val) -> bool {
    match v {
        Val::Null => false,
        Val::Bool(b) => *b,
        Val::Int(i) => *i != 0,
        Val::Float(f) => *f != 0.0,
        Val::Str(s) => !s.is_empty(),
        Val::List(l) => !l.borrow().is_empty(),
        Val::Dict(d) => !d.borrow().is_empty(),
        Val::Range(..) => true,
        _ => true,
    }
}

// python str() for dedupe verdict check [str(row.get('verdict',''))]
fn py_str_val(v: &Val) -> String {
    match v {
        Val::Str(s) => (**s).clone(),
        Val::Null => "None".into(),
        Val::Bool(b) => if *b {"True"} else {"False"}.into(),
        Val::Int(i) => i.to_string(),
        Val::Float(f) => py_float_repr(*f),
        _ => str_val(v),
    }
}

const DEDUP_VOL: &[&str] =
    &["t", "elapsed", "age_h", "stored_at", "persist_n", "repeat"];
const DEDUP_FAIL: &[&str] =
    &["FAIL", "EXCEPTION", "SKIP", "error", "refused"];

// ---- dedupe state [.dedupe_state.json in cwd] ----

type DedupeState = Vec<(String, Vec<String>)>;

fn dedupe_load() -> DedupeState {
    let text = match std::fs::read_to_string(".dedupe_state.json") {
        Ok(t) => t, Err(_) => return Vec::new(),
    };
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v, Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    if let serde_json::Value::Object(m) = v {
        for (k, val) in m {
            let keys = match val {
                serde_json::Value::Array(a) => a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect(),
                serde_json::Value::String(s) => vec![s.clone()],
                _ => Vec::new(),
            };
            out.push((k, keys));
        }
    }
    out
}

fn dedupe_save(st: &DedupeState) {
    // python json.dump default separators: {"k": [..], "k2": [..]}
    let mut s = String::from("{");
    for (i, (k, keys)) in st.iter().enumerate() {
        if i > 0 { s.push_str(", "); }
        s.push_str(&serde_json::to_string(k).unwrap_or_default());
        s.push_str(": [");
        for (j, h) in keys.iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            s.push_str(&serde_json::to_string(h).unwrap_or_default());
        }
        s.push(']');
    }
    s.push('}');
    let _ = std::fs::write(".dedupe_state.json", s);
}

fn dedupe_get(st: &DedupeState, key: &str) -> Option<Vec<String>> {
    st.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn dedupe_put(st: &mut DedupeState, key: String, keys: Vec<String>) {
    if let Some(slot) = st.iter_mut().find(|(k, _)| *k == key) {
        slot.1 = keys;
    } else {
        st.push((key, keys));
    }
}



// sha256(code_path bytes + canon-json(inputs, sort_keys))
fn dedupe_key(code_path: &str, inputs: &Val) -> String {
    use sha2::Digest;
    let src = std::fs::read(code_path).unwrap_or_default();
    let canon = canon_json_sorted(inputs);
    let mut h = sha2::Sha256::new();
    h.update(&src);
    h.update(canon.as_bytes());
    format!("{:x}", h.finalize())
}

// json.dumps(v, sort_keys=True, default=str): sorted dict
// keys, python separators, str() fallback for non-json vals
fn canon_json_sorted(v: &Val) -> String {
    match v {
        Val::Dict(d) => {
            let mut items: Vec<(String, Val)> = d.borrow().iter()
                .map(|(k, val)| (dictkey_py_str(k), val.clone()))
                .collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            let inner: Vec<String> = items.iter()
                .map(|(k, val)| format!("{}: {}",
                    serde_json::to_string(k).unwrap_or_default(),
                    canon_json_sorted(val)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
        Val::List(l) => {
            let inner: Vec<String> = l.borrow().iter()
                .map(canon_json_sorted).collect();
            format!("[{}]", inner.join(", "))
        }
        Val::Str(s) => serde_json::to_string(s.as_str())
            .unwrap_or_default(),
        Val::Null => "null".into(),
        Val::Bool(b) => if *b {"true"} else {"false"}.into(),
        Val::Int(i) => i.to_string(),
        Val::Float(f) => py_float_repr(*f),
        _ => format!("\"{}\"", str_val(v)
            .replace('\\', "\\\\").replace('"', "\\\"")),
    }
}

fn dictkey_py_str(k: &DictKeyV) -> String {
    match k {
        DictKeyV::Str(s) => s.clone(),
        DictKeyV::Null => "None".into(),
        DictKeyV::Bool(b) => if *b {"True"} else {"False"}.into(),
        DictKeyV::Int(i) => i.to_string(),
        DictKeyV::Float(bits) => py_float_repr(f64::from_bits(*bits)),
    }
}

// ---- ledger.emit_row port ----

fn emit_row(path: &str, row: &Val) -> Result<(), String> {
    const REQUIRED: &[&str] = &["t", "verdict", "index"];
    let mut r = match row {
        Val::Dict(d) => Val::Dict(Rc::new(RefCell::new(DictV::from_entries(
            d.borrow().entries.clone())))),
        _ => return Err("row refused -- not a dict".into()),
    };
    let missing: Vec<&str> = REQUIRED.iter()
        .filter(|k| dict_get(&r, k).is_none()).copied().collect();
    if !missing.is_empty() {
        let ml = missing.iter()
            .map(|k| format!("'{}'", k)).collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "row refused -- missing [{}] [doctrine: no result \
             ships unindexed]", ml));
    }
    let idx = dict_get(&r, "index");
    match &idx {
        Some(Val::Dict(d)) if !d.borrow().is_empty() => {}
        _ => return Err("row refused -- index must be a \
            non-empty dict [time/scale/context]".into()),
    }
    // plausibility_gate [advisory flags]
    let mut flags: Vec<String> = Vec::new();
    if let Some(v) = dict_get(&r, "value") {
        let is_num = matches!(v, Val::Int(_) | Val::Float(_));
        if is_num {
            let fv = match &v {
                Val::Int(i) => *i as f64,
                Val::Float(f) => *f, _ => 0.0,
            };
            let inv = dict_get(&r, "invariant")
                .map_or(String::new(), |x| py_str_val(&x))
                .to_lowercase();
            if inv == "lyapunov" && fv < -1.0 {
                flags.push(format!("lyapunov {} deeply negative \
                    -- contraction this strong usually means \
                    measurement corruption", fv));
            }
            if inv == "boxdim" && !(fv > 0.0 && fv < 3.5) {
                flags.push(format!("boxdim {} outside physical \
                    range for planar/3d map", fv));
            }
            if fv.abs() > 1e12 {
                flags.push(format!("value magnitude {:.2e} \
                    implausible for normalized measurement",
                    fv));
            }
        }
    }
    if truthy_val(&dict_get(&r, "convergence")
            .unwrap_or(Val::Null))
        && dict_get(&r, "ic_spread")
            .map_or(1.0, |x| match x {
                Val::Int(i) => i as f64,
                Val::Float(f) => f, _ => 1.0 }) == 0.0
        && dict_get(&r, "invariant")
            .map_or(String::new(), |x| py_str_val(&x))
            .to_lowercase() == "lyapunov" {
        flags.push("zero spread across ICs in chaotic \
            measurement -- deterministic re-measurement \
            or broken IC variation".into());
    }
    if !flags.is_empty() {
        dict_set(&r, "plausibility_flags",
            Val::List(Rc::new(RefCell::new(flags.into_iter()
                .map(|s| Val::Str(Rc::new(s))).collect()))));
    }
    // range_canonical
    if let Some(canon) = range_canonical(&r) {
        dict_set(&r, "measurement", canon);
    }
    // row_class heuristic
    if dict_get(&r, "row_class").is_none() {
        let control = truthy_val(&dict_get(&r, "control")
            .unwrap_or(Val::Null))
            || dict_get(&r, "obj").map_or(false, |x| {
                py_str_val(&x).contains("control") });
        let specimen = truthy_val(&dict_get(&r, "specimen")
            .unwrap_or(Val::Null))
            || truthy_val(&dict_get(&r, "invariant")
                .unwrap_or(Val::Null));
        let census = dict_get(&r, "verdict")
            .map_or(false, |x| py_str_val(&x) == "census");
        let rc = if control { "control" }
            else if specimen { "specimen" }
            else if census { "census" }
            else { "measurement" };
        dict_set(&r, "row_class", Val::Str(Rc::new(rc.into())));
    }
    if dict_get(&r, "exposure_grade").is_none() {
        dict_set(&r, "exposure_grade",
            Val::Str(Rc::new("immune".into())));
    }
    dict_set(&r, "core_version", Val::Str(Rc::new(pinned_version())));
    // nonfinite scrub [kin floats finite by construction;
    // kept for parity completeness]
    let nf = scrub_nonfinite(&r);
    if !nf.is_empty() {
        dict_set(&r, "nonfinite", Val::List(Rc::new(RefCell::new(
            nf.into_iter().take(50)
                .map(|s| Val::Str(Rc::new(s))).collect()))));
    }
    use std::io::Write;
    match std::fs::OpenOptions::new()
        .create(true).append(true).open(path) {
        Ok(mut f) => {
            let _ = writeln!(f, "{}", dumps_plain(&r));
            Ok(())
        }
        Result::Err(e) => Err(format!("{}", e)),
    }
}

fn range_canonical(r: &Val) -> Option<Val> {
    let v = dict_get(r, "value")?;
    let fv = match &v {
        Val::Int(i) => *i as f64,
        Val::Float(f) => *f,
        _ => return None,
    };
    if matches!(v, Val::Bool(_)) { return None; }
    let spread = {
        let a = dict_get(r, "ic_spread");
        let b = dict_get(r, "spread");
        match &a {
            Some(x) if truthy_val(x) => Some(x.clone()),
            _ => b,
        }
    };
    let mut canon: Vec<(DictKeyV, Val)> = vec![
        (DictKeyV::Str("point".into()), v.clone()),
    ];
    let sf = spread.as_ref().and_then(|x| match x {
        Val::Int(i) => Some(*i as f64),
        Val::Float(f) => Some(*f), _ => None });
    if let Some(sp) = sf {
        if sp > 0.0 {
            let half = if sp.abs() < 1.0 { fv.abs() * sp } else { sp };
            let lo = ((fv - half) * 1e6).round_ties_even() / 1e6;
            let hi = ((fv + half) * 1e6).round_ties_even() / 1e6;
            canon.push((DictKeyV::Str("range".into()), Val::List(Rc::new(
                RefCell::new(vec![Val::Float(lo), Val::Float(hi)])))));
            canon.push((DictKeyV::Str("range_basis".into()),
                Val::Str(Rc::new(format!("spread {} -- earned, not \
                    aspirational", sp)))));
        } else {
            canon.push((DictKeyV::Str("range".into()), Val::Null));
            canon.push((DictKeyV::Str("range_basis".into()),
                Val::Str(Rc::new("no spread earned -- point value \
                    only, range UNKNOWN".into()))));
        }
    } else {
        canon.push((DictKeyV::Str("range".into()), Val::Null));
        canon.push((DictKeyV::Str("range_basis".into()),
            Val::Str(Rc::new("no spread earned -- point value \
                only, range UNKNOWN".into()))));
    }
    // context subset from index
    let mut ctx_items: Vec<(DictKeyV, Val)> = Vec::new();
    if let Some(Val::Dict(idxt)) = dict_get(r, "index") {
        for k in ["context", "scale", "objective"] {
            if let Some(v) = dict_get(
                &Val::Dict(idxt.clone()), k) {
                ctx_items.push((DictKeyV::Str(k.into()), v));
            }
        }
    }
    canon.push((DictKeyV::Str("context".into()),
        Val::Dict(Rc::new(RefCell::new(DictV::from_entries(ctx_items))))));
    let survival = dict_get(r, "triage").or_else(|| {
        if truthy_val(&dict_get(r, "convergence")
                .unwrap_or(Val::Null)) {
            Some(Val::Str(Rc::new("floor-survived".into())))
        } else { None }
    }).unwrap_or_else(|| Val::Str(Rc::new("ungraded".into())));
    canon.push((DictKeyV::Str("survival".into()), survival));
    Some(Val::Dict(Rc::new(RefCell::new(DictV::from_entries(canon)))))
}

fn scrub_nonfinite(v: &Val) -> Vec<String> {
    // replace non-finite floats with null, collect paths
    fn go(v: &Val, path: &str, out: &mut Vec<String>) -> Val {
        match v {
            Val::Float(f) if !f.is_finite() => {
                out.push(if path.is_empty() {
                    "<root>".into() } else { path.into() });
                Val::Null
            }
            Val::List(l) => Val::List(Rc::new(RefCell::new(
                l.borrow().iter().enumerate()
                    .map(|(i, x)| go(x, &format!("{}[{}]", path, i), out))
                    .collect()))),
            Val::Dict(d) => Val::Dict(Rc::new(RefCell::new(DictV::from_entries(
                d.borrow().iter().map(|(k, x)| {
                    let ks = dictkey_py_str(k);
                    (k.clone(), go(x,
                        &format!("{}.{}", path, ks), out))
                }).collect())))),
            _ => v.clone(),
        }
    }
    let mut out = Vec::new();
    let _ = go(v, "", &mut out);
    out
}

// ---------- serde_json::Value helpers [window_verdicts] ----------

fn json_truthy(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64()
            .map_or(true, |f| f != 0.0),
        serde_json::Value::String(s) => !s.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    }
}

fn json_float(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => {
            s.trim().parse::<f64>().ok()
        }
        serde_json::Value::Bool(b) => Some(if *b {1.0} else {0.0}),
        _ => None,
    }
}

// python float(x): int/float passthrough, str parse, else None
fn py_float_of(v: &Val) -> Option<f64> {
    match v {
        Val::Int(i) => Some(*i as f64),
        Val::Float(f) => Some(*f),
        Val::Bool(b) => Some(if *b {1.0} else {0.0}),
        Val::Str(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

// python str() of a json value [verdict keys]
fn py_str_json(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "None".into(),
        serde_json::Value::Bool(b) =>
            if *b {"True"} else {"False"}.into(),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() { i.to_string() }
            else if let Some(u) = n.as_u64() { u.to_string() }
            else { py_float_repr(n.as_f64().unwrap_or(0.0)) }
        }
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(_) |
        serde_json::Value::Object(_) => v.to_string(),
    }
}

// ---------- engine-module file resolution ----------
// python kin_lang.py inserts mathcore root into sys.path
// [kin/ lives inside mathcore/]; native resolves the same
// root by walking up from the exe/cwd to the dir that
// contains kin/kin_lang.py, falling back to cwd.

// ---------- ask() -> ollama [spec 5g, 2026-12-31] ----------
// smart_call.local parity, python-free: POST
// {OLLAMA_HOST|http://localhost:11434}/api/generate
// {model,prompt,stream:false,options:{num_predict,
// temperature:0.2}} -- NO format field
// [_USE_FORMAT off on the smart_call path].
// side-effects write the SAME autogen/staging
// files: infer_queue.json gauge + infer_cost_
// rows.jsonl [caller="kin_native" -- honest
// attribution, python CLI path recorded
// "smart_call"]. budget gate intentionally
// absent: _autogen_caller() only fires on
// /autogen/ python frames; kin organs never
// qualify on either impl.

fn ask_staging() -> Option<std::path::PathBuf> {
    let root = engine_root()?;
    let p = root.parent()?.join("autogen").join("staging");
    let _ = std::fs::create_dir_all(&p);
    Some(p)
}

fn ask_ollama(prompt: &str, model: &str,
              n_predict: i64) -> Option<Val> {
    let staging = ask_staging();
    if let Some(sg) = &staging {
        queue_delta(&sg.join("infer_queue.json"), 1);
    }
    let t0 = std::time::Instant::now();
    let out = ollama_generate(prompt, model, n_predict);
    if let Some(sg) = &staging {
        queue_delta(&sg.join("infer_queue.json"), -1);
        ask_cost_row(&sg.join("infer_cost_rows.jsonl"),
                     model, t0.elapsed().as_secs_f64(),
                     out.is_some());
    }
    out
}

fn queue_delta(path: &std::path::Path, d: i64) {
    // python flock RMW; native uses a sibling
    // lockfile spin -- gauge telemetry, best-
    // effort under contention [documented].
    use std::io::{Read, Seek, Write};
    let lock = std::path::PathBuf::from(
        format!("{}.lock", path.display()));
    let mut got = false;
    for _ in 0..500 {
        match std::fs::OpenOptions::new()
            .write(true).create_new(true).open(&lock) {
            Ok(_) => { got = true; break; }
            Result::Err(_) => {
                std::thread::sleep(
                    std::time::Duration::from_millis(10));
            }
        }
    }
    if !got { return; }
    let r = (|| -> Option<()> {
        let mut f = std::fs::OpenOptions::new()
            .read(true).write(true).create(true)
            .open(path).ok()?;
        let mut txt = String::new();
        f.read_to_string(&mut txt).ok()?;
        let mut st: serde_json::Value =
            serde_json::from_str(&txt).unwrap_or(
                serde_json::json!({}));
        let hour = (now_f64() / 3600.0) as i64;
        if st.get("hour").and_then(|v| v.as_i64())
            != Some(hour) {
            st = serde_json::json!({"hour": hour,
                "in_flight": 0, "max": 0, "calls": 0});
        }
        let g = |st: &serde_json::Value, k: &str| st.get(k)
            .and_then(|v| v.as_i64()).unwrap_or(0);
        let inflight = g(&st, "in_flight") + d;
        let calls = g(&st, "calls");
        let max = g(&st, "max");
        st["in_flight"] = serde_json::json!(inflight);
        if d > 0 {
            st["calls"] = serde_json::json!(calls + 1);
        }
        if inflight > max {
            st["max"] = serde_json::json!(inflight);
        }
        f.set_len(0).ok()?;
        f.seek(std::io::SeekFrom::Start(0)).ok()?;
        write!(f, "{}", st).ok()?;
        Some(())
    })();
    let _ = r;
    let _ = std::fs::remove_file(&lock);
}

fn ask_cost_row(path: &std::path::Path, model: &str,
                dur_s: f64, ok: bool) {
    use std::io::Write;
    let row = serde_json::json!({
        "t": now_f64(), "caller": "kin_native",
        "model": model,
        "dur_s": (dur_s * 100.0).round() / 100.0,
        "ok": ok});
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true).append(true).open(path) {
        let _ = writeln!(f, "{}", row);
    }
}

fn dechunk_http(body: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = body;
    loop {
        let (sz, r) = rest.split_once("\r\n")?;
        let n = usize::from_str_radix(
            sz.trim(), 16).ok()?;
        if n == 0 { break; }
        if r.len() < n + 2 { return None; }
        out.push_str(&r[..n]);
        rest = &r[n + 2..];
    }
    Some(out)
}

fn ollama_generate(prompt: &str, model: &str,
                   n_predict: i64) -> Option<Val> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let host = std::env::var("OLLAMA_HOST")
        .unwrap_or_else(|_| "http://localhost:11434".into());
    if host.starts_with("https") { return None; }
    let hp = host.trim_start_matches("http://");
    let (h, port) = match hp.rsplit_once(':') {
        Some((a, b)) => (a.to_string(),
                         b.parse::<u16>().unwrap_or(11434)),
        None => (hp.to_string(), 11434),
    };
    use std::net::ToSocketAddrs;
    // try every resolved addr [localhost -> ::1
    // AND 127.0.0.1; ollama binds v4 only]
    let socks: Vec<std::net::SocketAddr> =
        (h.as_str(), port).to_socket_addrs()
            .map(|it| it.collect()).unwrap_or_default();
    if socks.is_empty() { return None; }
    let body = serde_json::json!({
        "model": model, "prompt": prompt,
        "stream": false,
        "options": {"num_predict": n_predict,
                    "temperature": 0.2}
    }).to_string();
    let req = format!(
        "POST /api/generate HTTP/1.1\r\nHost: {}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        format!("{}:{}", h, port),
        body.len(), body);
    let mut s = None;
    for sock in &socks {
        if let Ok(st) = TcpStream::connect_timeout(
            sock, Duration::from_secs(10)) {
            s = Some(st);
            break;
        }
    }
    let mut s = s?;
    s.set_read_timeout(Some(Duration::from_secs(600)))
        .ok()?;
    s.set_write_timeout(Some(Duration::from_secs(30)))
        .ok()?;
    s.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    let txt = String::from_utf8_lossy(&raw);
    let (head, body0) = txt.split_once("\r\n\r\n")?;
    let status_ok = head.lines().next()
        .map(|l| l.contains(" 200")).unwrap_or(false);
    if !status_ok { return None; }
    let body_owned;
    let body: &str = if head.to_lowercase()
        .contains("transfer-encoding: chunked") {
        body_owned = dechunk_http(body0)?;
        &body_owned
    } else { body0 };
    let j: serde_json::Value =
        serde_json::from_str(body.trim()).ok()?;
    if !j.is_object() { return None; }
    match j.get("response") {
        // python .get('response',''): absent -> ''
        None => Some(Val::Str(Rc::new(String::new()))),
        Some(serde_json::Value::String(s)) =>
            Some(Val::Str(Rc::new(s.clone()))),
        // explicit null -> python returns None ->
        // refusal; other scalars pass through as
        // kin values [python returns them raw]
        Some(serde_json::Value::Null) => None,
        Some(v) => Some(json_v_to_val(v)),
    }
}

fn engine_root() -> Option<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    // cwd FIRST [oracle parity]: the python oracle resolves
    // file edges os.getcwd()-relative, so a frozen rig
    // [golden_check legs run cwd=/home/deck/kin_frozen] must
    // see frozen declarations, not the live tree the exe
    // happens to live under. exe ancestors remain the
    // fallback for runs outside any estate root.
    if let Ok(cwd) = std::env::current_dir() {
        dirs.extend(cwd.ancestors().map(|p| p.to_path_buf()));
    }
    if let Ok(exe) = std::env::current_exe() {
        dirs.extend(exe.ancestors().map(|p| p.to_path_buf()));
    }
    for d in dirs {
        // v2.1: kin_lang.py deleted [oracle retired] -- KIN_SPEC.txt
        // is the permanent kin-tree marker. accept either so old
        // checkouts/frozen rigs still resolve.
        if d.join("kin").join("KIN_SPEC.txt").is_file()
            || d.join("kin").join("kin_lang.py").is_file() {
            return Some(d);
        }
    }
    std::env::current_dir().ok()
}

fn engine_file_text(name: &str) -> Option<String> {
    let root = engine_root()?;
    let p = root.join(name);
    if p.is_file() {
        return std::fs::read_to_string(&p).ok();
    }
    // fallback: cwd-relative [organs run with cwd=mathcore]
    let p2 = std::path::Path::new(name);
    if p2.is_file() {
        return std::fs::read_to_string(p2).ok();
    }
    None
}

// extract ASSERT_RE pattern from fdr_monitor.py source:
// re.compile( r'...' r'...' , re.I ) -> concat literals,
// prefix (?i) when re.I / re.IGNORECASE present
fn extract_assert_re(src: &str) -> Option<String> {
    let pos = src.find("ASSERT_RE")?;
    let rest = &src[pos..];
    let cend = rest.find("re.compile(")? + "re.compile(".len();
    // span = until the compile call's closing ')' at
    // paren depth 0 -- bounded scan, strings may contain
    // parens so track r'..' literals crudely: take until
    // first ')' that follows a flag/name token
    let body = &rest[cend..];
    // collect r'...' / r"..." literal contents in order
    let mut lits: Vec<String> = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'r' && (bytes[i+1] == b'\'' ||
                bytes[i+1] == b'"') {
            let q = bytes[i+1] as char;
            let start = i + 2;
            if let Some(off) = body[start..].find(q) {
                lits.push(body[start..start+off].to_string());
                i = start + off + 1;
                continue;
            }
        }
        // stop after we've seen a literal and hit ')' 
        // following flag-ish tokens
        if bytes[i] == b')' && !lits.is_empty() {
            break;
        }
        i += 1;
    }
    if lits.is_empty() { return None; }
    let pat = lits.concat();
    // flag check within the compile args span
    let argspan: String = body.chars().take(4000).collect();
    let ci = argspan.find(')');
    let args = ci.map_or(&argspan[..], |e| &argspan[..e]);
    if args.contains("re.I") || args.contains("re.IGNORECASE")
        || args.contains("IGNORECASE") {
        Some(format!("(?i){}", pat))
    } else {
        Some(pat)
    }
}

// OWNERS = { 'key': 'val', ... } -> sorted key list
fn extract_owners_keys(src: &str) -> Option<Vec<String>> {
    let pos = src.find("OWNERS")?;
    let rest = &src[pos..];
    let bstart = rest.find('{')?;
    // dict ends at first line starting with '}'
    let bend_rel = rest[bstart..].find("\n}")?;
    let body = &rest[bstart..bstart+bend_rel];
    let mut keys: Vec<String> = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if let Some(off) = body[i+1..].find('\'') {
                let key = &body[i+1..i+1+off];
                // key must be followed by optional ws + ':'
                let after = &body[i+1+off+1..];
                let trimmed = after.trim_start();
                if trimmed.starts_with(':') {
                    keys.push(key.to_string());
                }
                i += off + 2;
                continue;
            }
        }
        i += 1;
    }
    if keys.is_empty() { return None; }
    keys.sort();
    Some(keys)
}

// ---------- subprocess [core_run] ----------

// returns Ok((rc, stdout, stderr_last500_chars));
// Err(true)=timeout, Err(false)=spawn/io error
fn run_subprocess(bin: &str, argv: &[String], input: &str,
        timeout_s: f64) -> Result<(i64, String, String), bool> {
    use std::io::Write;
    let mut cmd = std::process::Command::new(bin);
    cmd.args(argv)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = match cmd.spawn() { Ok(c) => c,
        Err(_) => return Err(false) };
    if let Some(mut si) = child.stdin.take() {
        let _ = si.write_all(input.as_bytes());
    }
    let deadline = std::time::Instant::now()
        + std::time::Duration::from_secs_f64(timeout_s.max(0.0));
    let status: std::io::Result<std::process::ExitStatus> = loop {
        match child.try_wait() {
            Ok(Some(s)) => break std::result::Result::Ok(s),
            Ok(None) => {
                if std::time::Instant::now() > deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(true);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(_) => return Err(false),
        }
    };
    let mut out = String::new();
    let mut err = String::new();
    if let Some(mut so) = child.stdout.take() {
        use std::io::Read;
        let _ = so.read_to_string(&mut out);
    }
    if let Some(mut se) = child.stderr.take() {
        use std::io::Read;
        let _ = se.read_to_string(&mut err);
    }
    // python text=True decode + [-500:] char slice
    let err_tail: String = err.chars().rev().take(500)
        .collect::<String>().chars().rev().collect();
    match status {
        Ok(s) => Ok((s.code().unwrap_or(-1) as i64, out, err_tail)),
        Err(_) => Err(false),
    }
}

// ---------- python-compatible MT19937 [core_config_null] ----------
// CPython random.Random(int seed): abs(n) -> little-endian
// 32-bit key words -> init_by_array. random()/_randbelow/
// choice replicated bit-exact.

struct PyRandom {
    mt: [u32; 624],
    idx: usize,
}

impl PyRandom {
    fn new(seed: u64) -> Self {
        // CPython int seed: key = 32-bit LE chunks of abs(n)
        let mut key: Vec<u32> = Vec::new();
        let mut a = seed;
        while a > 0 {
            key.push((a & 0xffffffff) as u32);
            a >>= 32;
        }
        if key.is_empty() { key.push(0); }
        let mut r = PyRandom { mt: [0u32; 624], idx: 624 };
        r.init_genrand(19650218);
        r.init_by_array(&key);
        r
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..624 {
            self.mt[i] = 1812433253u32
                .wrapping_mul(self.mt[i-1] ^ (self.mt[i-1] >> 30))
                .wrapping_add(i as u32);
        }
        self.idx = 624;
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19650218);
        let mut i = 1usize;
        let mut j = 0usize;
        for _ in 0..624.max(key.len()) {
            self.mt[i] = (self.mt[i]
                ^ ((self.mt[i-1] ^ (self.mt[i-1] >> 30))
                    .wrapping_mul(1664525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1; j += 1;
            if i >= 624 { self.mt[0] = self.mt[623]; i = 1; }
            if j >= key.len() { j = 0; }
        }
        for _ in 0..623 {
            self.mt[i] = (self.mt[i]
                ^ ((self.mt[i-1] ^ (self.mt[i-1] >> 30))
                    .wrapping_mul(1566083941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 { self.mt[0] = self.mt[623]; i = 1; }
        }
        self.mt[0] = 0x80000000;
        self.idx = 624;
    }

    fn genrand(&mut self) -> u32 {
        if self.idx >= 624 {
            // twist
            for kk in 0..624 {
                let y = (self.mt[kk] & 0x80000000)
                    | (self.mt[(kk+1)%624] & 0x7fffffff);
                let mut x = self.mt[(kk+397)%624] ^ (y >> 1);
                if y & 1 != 0 { x ^= 0x9908b0df; }
                self.mt[kk] = x;
            }
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18);
        y
    }

    fn getrandbits(&mut self, k: u32) -> u64 {
        // CPython getrandbits: 32-bit words little-endian,
        // top word right-shifted
        if k <= 32 {
            (self.genrand() >> (32 - k)) as u64
        } else {
            let mut v: u64 = 0;
            let mut bits = 0u32;
            while bits < k {
                let w = self.genrand() as u64;
                let take = (k - bits).min(32);
                if bits == 0 {
                    v = w >> (32 - take);
                } else {
                    v |= (w >> (32 - take)) << bits;
                }
                bits += take;
            }
            v
        }
    }

    fn randbelow(&mut self, n: u64) -> u64 {
        // CPython _randbelow_with_getrandbits
        if n == 0 { return 0; }
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n { return r; }
        }
    }
}

fn py_str_json_str(v: &Val) -> String { py_str_val(v) }
