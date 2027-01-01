// kin_native lexer -- KIN_SPEC v2.0 Appendix A tokens.
// numbers | strings | f-strings | idents | keywords | ops | punct

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Num(f64, bool),          // (value, is_float)
    Int(i64),
    Str(String),
    FStr(Vec<FSPart>),
    Ident(String),
    // punctuation
    LParen, RParen, LBrace, RBrace, LBracket, RBracket,
    Comma, Semi, Colon, Question, Dot,
    // operators
    Plus, Minus, Star, Slash, DSlash, Percent,
    Eq, EqEq, NotEq, Lt, LtEq, Gt, GtEq,
    PlusEq, MinusEq, StarEq, SlashEq, DSlashEq, PercentEq,
    // keywords lexed as Ident; parser distinguishes
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FSPart {
    Lit(String),
    Expr(Vec<Tok>),
}

pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
}

#[derive(Debug)]
pub struct LexError(pub String, pub usize);

const KEYWORDS: &[&str] = &[
    "fn", "let", "return", "if", "elif", "else", "for",
    "in", "while", "break", "continue", "true", "false",
    "null", "and", "or", "not", "use",
];

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Lexer { src: src.as_bytes(), pos: 0 }
    }

    fn peek(&self) -> Option<u8> { self.src.get(self.pos).copied() }
    fn peek2(&self) -> Option<u8> { self.src.get(self.pos + 1).copied() }
    fn bump(&mut self) -> Option<u8> {
        let c = self.peek();
        if c.is_some() { self.pos += 1; }
        c
    }
    fn err<T>(&self, m: &str) -> Result<T, LexError> {
        Err(LexError(m.to_string(), self.pos))
    }

    pub fn tokenize(mut self) -> Result<Vec<Tok>, LexError> {
        let mut out = Vec::new();
        loop {
            self.skip_ws_comments();
            let t = self.next_tok()?;
            let end = t == Tok::Eof;
            out.push(t);
            if end { return Ok(out); }
        }
    }

    fn skip_ws_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ') | Some(b'\t') | Some(b'\r') | Some(b'\n') => {
                    self.pos += 1;
                }
                Some(b'#') => {
                    while let Some(c) = self.peek() {
                        if c == b'\n' { break; }
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn next_tok(&mut self) -> Result<Tok, LexError> {
        let c = match self.peek() {
            None => return Ok(Tok::Eof),
            Some(c) => c,
        };
        // f-string: f"..." or f'...'
        if c == b'f' && matches!(self.peek2(), Some(b'"') | Some(b'\'')) {
            return self.lex_fstring();
        }
        match c {
            b'0'..=b'9' => self.lex_number(),
            b'"' | b'\'' => self.lex_string(),
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => self.lex_ident(),
            _ => self.lex_punct(),
        }
    }

    fn lex_ident(&mut self) -> Result<Tok, LexError> {
        let start = self.pos;
        while matches!(self.peek(),
            Some(b'a'..=b'z') | Some(b'A'..=b'Z')
            | Some(b'0'..=b'9') | Some(b'_')) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .unwrap().to_string();
        if KEYWORDS.contains(&s.as_str()) {
            // keywords ride as Ident; parser checks text
        }
        Ok(Tok::Ident(s))
    }

    fn lex_number(&mut self) -> Result<Tok, LexError> {
        let start = self.pos;
        let mut is_float = false;
        while matches!(self.peek(), Some(b'0'..=b'9')) { self.pos += 1; }
        if self.peek() == Some(b'.')
            && matches!(self.peek2(), Some(b'0'..=b'9')) {
            is_float = true;
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) { self.pos += 1; }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            let save = self.pos;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) { self.pos += 1; }
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                is_float = true;
                while matches!(self.peek(), Some(b'0'..=b'9')) { self.pos += 1; }
            } else {
                self.pos = save;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .unwrap();
        if !is_float {
            if let Ok(i) = s.parse::<i64>() {
                // kin ints are unbounded in python; i64 covers
                // scaffold range, larger falls back to float
                return Ok(Tok::Int(i));
            }
        }
        let f: f64 = s.parse().map_err(|_| LexError(
            format!("bad number {:?}", s), self.pos))?;
        Ok(Tok::Num(f, true))
    }

    fn lex_escape(&mut self) -> Result<u8, LexError> {
        // after backslash; returns byte (utf8 handled by caller)
        match self.bump() {
            Some(b'n') => Ok(b'\n'),
            Some(b't') => Ok(b'\t'),
            Some(b'r') => Ok(b'\r'),
            Some(b'\\') => Ok(b'\\'),
            Some(b'"') => Ok(b'"'),
            Some(b'\'') => Ok(b'\''),
            Some(b'0') => Ok(0),
            Some(other) => Ok(other), // unknown escape -> literal
            None => self.err("unterminated escape"),
        }
    }

    fn lex_string_body(&mut self, quote: u8) -> Result<String, LexError> {
        // opening quote already consumed by caller? no:
        // caller bumps quote first. read until matching quote.
        let mut out = String::new();
        loop {
            match self.bump() {
                None => return self.err("unterminated string"),
                Some(b'\\') => {
                    let e = self.lex_escape()?;
                    // build utf8 char from byte(s)
                    out.push(e as char);
                }
                Some(c) if c == quote => return Ok(out),
                Some(c) if c < 0x80 => out.push(c as char),
                Some(c) => {
                    // utf8 multibyte: collect continuation bytes
                    let mut bytes = vec![c];
                    let need = if c >= 0xF0 { 3 } else if c >= 0xE0 { 2 } else { 1 };
                    for _ in 0..need {
                        if let Some(b) = self.bump() { bytes.push(b); }
                    }
                    match std::str::from_utf8(&bytes) {
                        Ok(s) => out.push_str(s),
                        Err(_) => return self.err("bad utf8 in string"),
                    }
                }
            }
        }
    }

    fn lex_string(&mut self) -> Result<Tok, LexError> {
        let q = self.bump().unwrap(); // quote
        Ok(Tok::Str(self.lex_string_body(q)?))
    }

    fn lex_fstring(&mut self) -> Result<Tok, LexError> {
        // at 'f'; consume f + quote
        self.pos += 1;
        let q = self.bump().unwrap();
        let mut parts = Vec::new();
        let mut lit = String::new();
        loop {
            match self.bump() {
                None => return self.err("unterminated f-string"),
                Some(b'\\') => {
                    let e = self.lex_escape()?;
                    lit.push(e as char);
                }
                Some(c) if c == q => {
                    if !lit.is_empty() { parts.push(FSPart::Lit(std::mem::take(&mut lit))); }
                    break;
                }
                Some(b'{') => {
                    if self.peek() == Some(b'{') {
                        self.pos += 1;
                        lit.push('{');
                        continue;
                    }
                    // capture balanced expr until matching '}'
                    let inner = self.capture_braced()?;
                    let lex = Lexer::new(std::str::from_utf8(&inner)
                        .map_err(|_| LexError("bad utf8 in f-expr".into(), self.pos))?)
                        .tokenize()?;
                    if !lit.is_empty() { parts.push(FSPart::Lit(std::mem::take(&mut lit))); }
                    parts.push(FSPart::Expr(lex));
                }
                Some(b'}') => {
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        lit.push('}');
                    } else {
                        return self.err("unmatched } in f-string");
                    }
                }
                Some(c) if c < 0x80 => lit.push(c as char),
                Some(c) => {
                    let mut bytes = vec![c];
                    let need = if c >= 0xF0 { 3 } else if c >= 0xE0 { 2 } else { 1 };
                    for _ in 0..need {
                        if let Some(b) = self.bump() { bytes.push(b); }
                    }
                    match std::str::from_utf8(&bytes) {
                        Ok(s) => lit.push_str(s),
                        Err(_) => return self.err("bad utf8 in f-string"),
                    }
                }
            }
        }
        Ok(Tok::FStr(parts))
    }

    // capture bytes from after '{' to matching '}' honoring
    // nested braces, strings, f-strings, comments? [no
    // comments inside expr -- keep it simple]
    fn capture_braced(&mut self) -> Result<Vec<u8>, LexError> {
        let mut depth = 1i32;
        let start = self.pos;
        let mut i = self.pos;
        while i < self.src.len() {
            let c = self.src[i];
            match c {
                b'{' => { depth += 1; i += 1; }
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let inner = self.src[start..i].to_vec();
                        self.pos = i + 1;
                        return Ok(inner);
                    }
                    i += 1;
                }
                b'"' | b'\'' => {
                    // skip string literal
                    let q = c;
                    i += 1;
                    while i < self.src.len() && self.src[i] != q {
                        if self.src[i] == b'\\' { i += 1; }
                        i += 1;
                    }
                    i += 1; // past quote
                }
                _ => i += 1,
            }
        }
        self.err("unterminated { in f-string")
    }

    fn eq_op(&mut self, eqv: Tok, plain: Tok) -> Tok {
        if self.peek() == Some(b'=') { self.pos += 1; eqv } else { plain }
    }

    fn lex_punct(&mut self) -> Result<Tok, LexError> {
        let c = self.bump().unwrap();
        match c {
            b'(' => Ok(Tok::LParen), b')' => Ok(Tok::RParen),
            b'{' => Ok(Tok::LBrace), b'}' => Ok(Tok::RBrace),
            b'[' => Ok(Tok::LBracket), b']' => Ok(Tok::RBracket),
            b',' => Ok(Tok::Comma), b';' => Ok(Tok::Semi),
            b':' => Ok(Tok::Colon), b'?' => Ok(Tok::Question),
            b'.' => Ok(Tok::Dot),
            b'+' => Ok(self.eq_op(Tok::PlusEq, Tok::Plus)),
            b'-' => Ok(self.eq_op(Tok::MinusEq, Tok::Minus)),
            b'*' => Ok(self.eq_op(Tok::StarEq, Tok::Star)),
            b'/' => {
                if self.peek() == Some(b'/') {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        return Ok(Tok::DSlashEq);
                    }
                    return Ok(Tok::DSlash);
                }
                Ok(self.eq_op(Tok::SlashEq, Tok::Slash))
            }
            b'%' => Ok(self.eq_op(Tok::PercentEq, Tok::Percent)),
            b'=' => {
                if self.peek() == Some(b'=') { self.pos += 1; return Ok(Tok::EqEq); }
                Ok(Tok::Eq)
            }
            b'!' => {
                if self.peek() == Some(b'=') { self.pos += 1; return Ok(Tok::NotEq); }
                self.err("'!' only valid as '!='")
            }
            b'<' => {
                if self.peek() == Some(b'=') { self.pos += 1; return Ok(Tok::LtEq); }
                Ok(Tok::Lt)
            }
            b'>' => {
                if self.peek() == Some(b'=') { self.pos += 1; return Ok(Tok::GtEq); }
                Ok(Tok::Gt)
            }
            _ => self.err(&format!("unexpected char {:?}", c as char)),
        }
    }
}
