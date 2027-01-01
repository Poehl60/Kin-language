// kin_native parser -- KIN_SPEC v2.0 Appendix A EBNF.
// where prose and EBNF disagree the INTERPRETER is
// truth; this parser targets python-kin semantics.

use crate::lexer::{FSPart, Tok};

#[derive(Debug, Clone)]
pub enum Expr {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    FStr(Vec<FExprPart>),
    Var(String),
    List(Vec<Expr>),
    Dict(Vec<(DictKey, Expr)>),
    Unary(UnOp, Box<Expr>),
    Binary(Box<Expr>, BinOp, Box<Expr>),
    CmpChain(Vec<Expr>, Vec<CmpOp>), // operands len = ops+1
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(Box<Expr>, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    Method(Box<Expr>, String, Vec<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum DictKey {
    Null, Bool(bool), Int(i64), Float(u64), Str(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnOp { Neg, Not }

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add, Sub, Mul, Div, FDiv, Mod,
    And, Or,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CmpOp {
    Eq, NotEq, Lt, LtEq, Gt, GtEq, In, NotIn,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    OpAssign(String, BinOp, Expr), // arithmetic assign ops
    IndexAssign(String, Vec<Expr>, AssignKind, Expr),
    Expr(Expr),
    Return(Expr),
    If(Vec<(Expr, Vec<Stmt>)>, Option<Vec<Stmt>>),
    For(String, Expr, Vec<Stmt>),
    While(Expr, Expr, Vec<Stmt>),
    Break,
    Continue,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AssignKind { Set, Arith(BinOp) }

#[derive(Debug)]
pub struct FnDef {
    pub name: String,
    pub params: Vec<String>,
    pub defaults: Vec<Option<Expr>>, // parallel to params
    pub vararg: Option<String>,
    pub body: Vec<Stmt>,
}

pub struct Program {
    pub fns: Vec<FnDef>,
    pub top: Vec<Stmt>,
    pub uses: Vec<String>,
}

pub struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

#[derive(Debug)]
pub struct ParseError(pub String, pub usize);

impl Parser {
    pub fn new(toks: Vec<Tok>) -> Self {
        Parser { toks, pos: 0 }
    }

    fn peek(&self) -> &Tok { self.toks.get(self.pos).unwrap_or(&Tok::Eof) }
    fn bump(&mut self) -> Tok {
        let t = self.toks.get(self.pos).cloned().unwrap_or(Tok::Eof);
        if self.pos < self.toks.len() { self.pos += 1; }
        t
    }
    fn at_ident(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Ident(x) if x == s)
    }
    fn eat_ident(&mut self, s: &str) -> bool {
        if self.at_ident(s) { self.bump(); true } else { false }
    }
    fn expect_ident(&mut self, s: &str) -> Result<(), ParseError> {
        if self.eat_ident(s) { Ok(()) }
        else { Err(ParseError(format!("expected '{}' got {:?}", s, self.peek()), self.pos)) }
    }
    fn expect(&mut self, t: Tok) -> Result<(), ParseError> {
        if *self.peek() == t { self.bump(); Ok(()) }
        else { Err(ParseError(format!("expected {:?} got {:?}", t, self.peek()), self.pos)) }
    }
    fn eat(&mut self, t: Tok) -> bool {
        if *self.peek() == t { self.bump(); true } else { false }
    }

    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut fns = Vec::new();
        let mut top = Vec::new();
        let mut uses = Vec::new();
        let mut seen_code = false;
        loop {
            // skip stray semicolons
            while self.eat(Tok::Semi) {}
            if *self.peek() == Tok::Eof { break; }
            if self.at_ident("use") && !seen_code {
                self.bump();
                match self.bump() {
                    Tok::Str(s) => uses.push(s),
                    t => return Err(ParseError(format!("use needs string, got {:?}", t), self.pos)),
                }
                self.expect(Tok::Semi)?;
                continue;
            }
            if self.at_ident("fn") {
                fns.push(self.fn_def()?);
                seen_code = true;
                continue;
            }
            top.push(self.stmt()?);
            seen_code = true;
        }
        Ok(Program { fns, top, uses })
    }

    fn fn_def(&mut self) -> Result<FnDef, ParseError> {
        self.expect_ident("fn")?;
        let name = match self.bump() {
            Tok::Ident(s) => s,
            t => return Err(ParseError(format!("fn name expected, got {:?}", t), self.pos)),
        };
        self.expect(Tok::LParen)?;
        let mut params = Vec::new();
        let mut defaults: Vec<Option<Expr>> = Vec::new();
        let mut vararg = None;
        if !self.eat(Tok::RParen) {
            loop {
                if self.eat(Tok::Star) {
                    match self.bump() {
                        Tok::Ident(s) => { vararg = Some(s); }
                        t => return Err(ParseError(format!("vararg name expected, got {:?}", t), self.pos)),
                    }
                    break;
                }
                let p = match self.bump() {
                    Tok::Ident(s) => s,
                    t => return Err(ParseError(format!("param name expected, got {:?}", t), self.pos)),
                };
                let d = if self.eat(Tok::Eq) { Some(self.expr()?) } else { None };
                params.push(p);
                defaults.push(d);
                if self.eat(Tok::Comma) {
                    if matches!(self.peek(), Tok::RParen) { break; }
                    continue;
                }
                break;
            }
            self.expect(Tok::RParen)?;
        }
        let body = self.block()?;
        Ok(FnDef { name, params, defaults, vararg, body })
    }

    fn block(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.expect(Tok::LBrace)?;
        let mut out = Vec::new();
        loop {
            while self.eat(Tok::Semi) {}
            if self.eat(Tok::RBrace) { return Ok(out); }
            if *self.peek() == Tok::Eof {
                return Err(ParseError("unterminated block".into(), self.pos));
            }
            out.push(self.stmt()?);
        }
    }

    fn stmt(&mut self) -> Result<Stmt, ParseError> {
        if self.eat_ident("let") {
            let name = match self.bump() {
                Tok::Ident(s) => s,
                t => return Err(ParseError(format!("let name expected, got {:?}", t), self.pos)),
            };
            self.expect(Tok::Eq)?;
            let e = self.expr()?;
            self.expect(Tok::Semi)?;
            return Ok(Stmt::Let(name, e));
        }
        if self.eat_ident("return") {
            let e = self.expr()?;
            self.expect(Tok::Semi)?;
            return Ok(Stmt::Return(e));
        }
        if self.eat_ident("if") {
            return self.if_stmt();
        }
        if self.eat_ident("for") {
            self.expect(Tok::LParen)?;
            let v = match self.bump() {
                Tok::Ident(s) => s,
                t => return Err(ParseError(format!("for var expected, got {:?}", t), self.pos)),
            };
            self.expect_ident("in")?;
            let it = self.expr()?;
            self.expect(Tok::RParen)?;
            let body = self.block()?;
            return Ok(Stmt::For(v, it, body));
        }
        if self.eat_ident("while") {
            self.expect(Tok::LParen)?;
            let c = self.expr()?;
            self.expect(Tok::Comma)?;
            let lim = self.expr()?;
            self.expect(Tok::RParen)?;
            let body = self.block()?;
            return Ok(Stmt::While(c, lim, body));
        }
        if self.eat_ident("break") {
            self.expect(Tok::Semi)?;
            return Ok(Stmt::Break);
        }
        if self.eat_ident("continue") {
            self.expect(Tok::Semi)?;
            return Ok(Stmt::Continue);
        }
        // assignment forms need lookahead: IDENT (=|op=|[idx]...=)
        if let Tok::Ident(name) = self.peek().clone() {
            // scan ahead for '=' / opassign / index-assign at depth 0
            if self.is_assign_stmt() {
                self.bump(); // ident
                // index chain?
                let mut idxs = Vec::new();
                while self.eat(Tok::LBracket) {
                    // could be slice in assign target? grammar: index only
                    idxs.push(self.expr()?);
                    self.expect(Tok::RBracket)?;
                }
                let kind = match self.bump() {
                    Tok::Eq => AssignKind::Set,
                    Tok::PlusEq => AssignKind::Arith(BinOp::Add),
                    Tok::MinusEq => AssignKind::Arith(BinOp::Sub),
                    Tok::StarEq => AssignKind::Arith(BinOp::Mul),
                    Tok::SlashEq => AssignKind::Arith(BinOp::Div),
                    Tok::DSlashEq => AssignKind::Arith(BinOp::FDiv),
                    Tok::PercentEq => AssignKind::Arith(BinOp::Mod),
                    t => return Err(ParseError(format!("expected assign op, got {:?}", t), self.pos)),
                };
                let e = self.expr()?;
                self.expect(Tok::Semi)?;
                if idxs.is_empty() {
                    return match kind {
                        AssignKind::Set => Ok(Stmt::Assign(name, e)),
                        AssignKind::Arith(op) => Ok(Stmt::OpAssign(name, op, e)),
                    };
                }
                return Ok(Stmt::IndexAssign(name, idxs, kind, e));
            }
        }
        // expr statement
        let e = self.expr()?;
        self.expect(Tok::Semi)?;
        Ok(Stmt::Expr(e))
    }

    // does the upcoming tokens form `IDENT ... = expr` at stmt level?
    // ident already peeked; scan: optional [expr] chain then assign op
    fn is_assign_stmt(&self) -> bool {
        let mut i = self.pos + 1;
        let mut depth = 0i32;
        while i < self.toks.len() {
            match &self.toks[i] {
                Tok::LBracket | Tok::LParen | Tok::LBrace => depth += 1,
                Tok::RBracket | Tok::RParen | Tok::RBrace => depth -= 1,
                Tok::Semi if depth == 0 => return false,
                Tok::Eq | Tok::PlusEq | Tok::MinusEq | Tok::StarEq
                | Tok::SlashEq | Tok::DSlashEq | Tok::PercentEq
                    if depth == 0 => return true,
                Tok::Eof => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn if_stmt(&mut self) -> Result<Stmt, ParseError> {
        let mut arms = Vec::new();
        self.expect(Tok::LParen)?;
        let c = self.expr()?;
        self.expect(Tok::RParen)?;
        let b = self.block()?;
        arms.push((c, b));
        let mut els = None;
        loop {
            if self.eat_ident("elif") {
                self.expect(Tok::LParen)?;
                let c2 = self.expr()?;
                self.expect(Tok::RParen)?;
                let b2 = self.block()?;
                arms.push((c2, b2));
                continue;
            }
            if self.eat_ident("else") {
                // python: `else if` desugars to else{if...}
                // -- a single nested if-stmt, not a block
                if self.at_ident("if") {
                    self.bump();  // consume 'if'
                    let nested = self.if_stmt()?;
                    els = Some(vec![nested]);
                } else {
                    els = Some(self.block()?);
                }
            }
            break;
        }
        Ok(Stmt::If(arms, els))
    }

    // expr ::= orx ('?' expr ':' expr)?
    pub fn expr(&mut self) -> Result<Expr, ParseError> {
        let c = self.orx()?;
        if self.eat(Tok::Question) {
            let a = self.expr()?;
            self.expect(Tok::Colon)?;
            let b = self.expr()?;
            return Ok(Expr::Ternary(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(c)
    }

    fn orx(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.andx()?;
        while self.eat_ident("or") {
            let r = self.andx()?;
            e = Expr::Binary(Box::new(e), BinOp::Or, Box::new(r));
        }
        Ok(e)
    }

    fn andx(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.cmpx()?;
        while self.eat_ident("and") {
            let r = self.cmpx()?;
            e = Expr::Binary(Box::new(e), BinOp::And, Box::new(r));
        }
        Ok(e)
    }

    // cmpx ::= unary (('not')? cmprel unary)* [chain]
    fn cmpx(&mut self) -> Result<Expr, ParseError> {
        let first = self.addx()?;
        // lookahead: is next a cmprel?
        let mut operands = vec![first];
        let mut ops = Vec::new();
        loop {
            let op = self.peek_cmpop()?;
            match op {
                None => break,
                Some(CmpOp::NotIn) | Some(CmpOp::In) => {}
                Some(_) => {}
            }
            let o = op.unwrap();
            ops.push(o);
            operands.push(self.addx()?);
        }
        if ops.is_empty() { return Ok(operands.pop().unwrap()); }
        Ok(Expr::CmpChain(operands, ops))
    }

    fn peek_cmpop(&mut self) -> Result<Option<CmpOp>, ParseError> {
        match self.peek() {
            Tok::EqEq => { self.bump(); Ok(Some(CmpOp::Eq)) }
            Tok::NotEq => { self.bump(); Ok(Some(CmpOp::NotEq)) }
            Tok::Lt => { self.bump(); Ok(Some(CmpOp::Lt)) }
            Tok::LtEq => { self.bump(); Ok(Some(CmpOp::LtEq)) }
            Tok::Gt => { self.bump(); Ok(Some(CmpOp::Gt)) }
            Tok::GtEq => { self.bump(); Ok(Some(CmpOp::GtEq)) }
            Tok::Ident(s) if s == "in" => { self.bump(); Ok(Some(CmpOp::In)) }
            Tok::Ident(s) if s == "not" => {
                // 'not in' single op; 'not' alone is unary --
                // only consume if followed by 'in'
                if self.toks.get(self.pos + 1)
                    .map_or(false, |t| matches!(t, Tok::Ident(x) if x == "in")) {
                    self.bump(); self.bump();
                    Ok(Some(CmpOp::NotIn))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    // arith precedence: + - bind looser than * / // %
    fn addx(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.mulx()?;
        loop {
            if self.eat(Tok::Plus) {
                let r = self.mulx()?;
                e = Expr::Binary(Box::new(e), BinOp::Add, Box::new(r));
            } else if self.eat(Tok::Minus) {
                let r = self.mulx()?;
                e = Expr::Binary(Box::new(e), BinOp::Sub, Box::new(r));
            } else { break; }
        }
        Ok(e)
    }

    fn mulx(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.unary()?;
        loop {
            if self.eat(Tok::Star) {
                let r = self.unary()?;
                e = Expr::Binary(Box::new(e), BinOp::Mul, Box::new(r));
            } else if self.eat(Tok::Slash) {
                let r = self.unary()?;
                e = Expr::Binary(Box::new(e), BinOp::Div, Box::new(r));
            } else if self.eat(Tok::DSlash) {
                let r = self.unary()?;
                e = Expr::Binary(Box::new(e), BinOp::FDiv, Box::new(r));
            } else if self.eat(Tok::Percent) {
                let r = self.unary()?;
                e = Expr::Binary(Box::new(e), BinOp::Mod, Box::new(r));
            } else { break; }
        }
        Ok(e)
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        match self.peek().clone() {
            Tok::Minus => { self.bump(); Ok(Expr::Unary(UnOp::Neg, Box::new(self.unary()?))) }
            Tok::Ident(s) if s == "not" => {
                // 'not' binds TIGHTER than comparisons? spec:
                // left operand binds tighter than 'not'
                // 'not x < y' parses as not (x<y)? python:
                // 'not' lower than comparisons. grammar:
                // cmpx ::= unary (('not')? cmprel unary)*
                // -> 'not' before cmprel is PART of chain.
                // handled in cmpx via NotIn lookahead; a bare
                // 'not expr' here is unary-not on unary.
                self.bump();
                Ok(Expr::Unary(UnOp::Not, Box::new(self.unary()?)))
            }
            _ => self.postfix(),
        }
    }

    fn postfix(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.primary()?;
        loop {
            match self.peek().clone() {
                Tok::LParen => {
                    // call -- but only if e is callable-ish;
                    // grammar allows call on any expr
                    self.bump();
                    let args = self.args()?;
                    e = Expr::Call(Box::new(e), args);
                }
                Tok::LBracket => {
                    self.bump();
                    // slice or index
                    if self.eat(Tok::Colon) {
                        // [:b] or [:b:c] or [a? no--first was empty]
                        let b = if matches!(self.peek(), Tok::Colon | Tok::RBracket) {
                            None
                        } else { Some(Box::new(self.expr()?)) };
                        let c = if self.eat(Tok::Colon) {
                            if matches!(self.peek(), Tok::RBracket) { None }
                            else { Some(Box::new(self.expr()?)) }
                        } else { None };
                        self.expect(Tok::RBracket)?;
                        e = Expr::Slice(Box::new(e), None, b, c);
                    } else {
                        let a = self.expr()?;
                        if self.eat(Tok::Colon) {
                            // [a:b] or [a:b:c]
                            let b = if matches!(self.peek(), Tok::Colon | Tok::RBracket) {
                                None
                            } else { Some(Box::new(self.expr()?)) };
                            let c = if self.eat(Tok::Colon) {
                                if matches!(self.peek(), Tok::RBracket) { None }
                                else { Some(Box::new(self.expr()?)) }
                            } else { None };
                            self.expect(Tok::RBracket)?;
                            e = Expr::Slice(Box::new(e), Some(Box::new(a)), b, c);
                        } else {
                            self.expect(Tok::RBracket)?;
                            e = Expr::Index(Box::new(e), Box::new(a));
                        }
                    }
                }
                Tok::Dot => {
                    self.bump();
                    let m = match self.bump() {
                        Tok::Ident(s) => s,
                        t => return Err(ParseError(format!("method name expected, got {:?}", t), self.pos)),
                    };
                    self.expect(Tok::LParen)?;
                    let args = self.args()?;
                    e = Expr::Method(Box::new(e), m, args);
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn args(&mut self) -> Result<Vec<Expr>, ParseError> {
        let mut out = Vec::new();
        if self.eat(Tok::RParen) { return Ok(out); }
        loop {
            out.push(self.expr()?);
            if self.eat(Tok::Comma) {
                if self.eat(Tok::RParen) { break; }
                continue;
            }
            self.expect(Tok::RParen)?;
            break;
        }
        Ok(out)
    }

    fn primary(&mut self) -> Result<Expr, ParseError> {
        match self.bump() {
            Tok::Num(f, _) => Ok(Expr::Float(f)),
            Tok::Int(i) => Ok(Expr::Int(i)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::FStr(parts) => {
                let mut out = Vec::new();
                for p in parts {
                    match p {
                        FSPart::Lit(s) => out.push(FExprPart::Lit(s)),
                        FSPart::Expr(toks) => {
                            let mut p = Parser::new(toks);
                            let e = p.expr()?;
                            if *p.peek() != Tok::Eof {
                                return Err(ParseError(
                                    "f-string expr: trailing tokens"
                                        .into(), 0));
                            }
                            out.push(FExprPart::Expr(Box::new(e)));
                        }
                    }
                }
                Ok(Expr::FStr(out))
            }
            Tok::Ident(s) => match s.as_str() {
                "true" => Ok(Expr::Bool(true)),
                "false" => Ok(Expr::Bool(false)),
                "null" => Ok(Expr::Null),
                _ => Ok(Expr::Var(s)),
            },
            Tok::LParen => {
                let e = self.expr()?;
                self.expect(Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                // list literal (empty or expr list)
                let mut items = Vec::new();
                if self.eat(Tok::RBracket) { return Ok(Expr::List(items)); }
                loop {
                    items.push(self.expr()?);
                    if self.eat(Tok::Comma) { continue; }
                    self.expect(Tok::RBracket)?;
                    break;
                }
                Ok(Expr::List(items))
            }
            Tok::LBrace => self.dict_literal(),
            t => Err(ParseError(format!("unexpected {:?}", t), self.pos)),
        }
    }

    fn dict_literal(&mut self) -> Result<Expr, ParseError> {
        let mut items = Vec::new();
        if self.eat(Tok::RBrace) { return Ok(Expr::Dict(items)); }
        loop {
            let k = self.literal_key()?;
            self.expect(Tok::Colon)?;
            let v = self.expr()?;
            items.push((k, v));
            if self.eat(Tok::Comma) { continue; }
            // python kin: no trailing comma in dict literal
            self.expect(Tok::RBrace)?;
            break;
        }
        Ok(Expr::Dict(items))
    }

    fn literal_key(&mut self) -> Result<DictKey, ParseError> {
        match self.bump() {
            Tok::Str(s) => Ok(DictKey::Str(s)),
            Tok::Int(i) => Ok(DictKey::Int(i)),
            Tok::Num(f, _) => Ok(DictKey::Float(f.to_bits())),
            Tok::Ident(s) if s == "true" => Ok(DictKey::Bool(true)),
            Tok::Ident(s) if s == "false" => Ok(DictKey::Bool(false)),
            Tok::Ident(s) if s == "null" => Ok(DictKey::Null),
            t => Err(ParseError(format!("bad dict key {:?}", t), self.pos)),
        }
    }
}

#[derive(Debug, Clone)]
pub enum FExprPart {
    Lit(String),
    Expr(Box<Expr>),
}
