#!/usr/bin/env python3
"""kin -- Kernel Instrument Notation [estate organ language v0].

A complete small language for organ-shaped computation:
pure functions over JSON-native values. NOT touchstone
[rungs govern that ladder]; kin is the organ-contract
language made executable -- the 'own language' the
multi-language work was converging toward.

  values   : int, float, string, bool, null, list, dict
             [lists/dicts are PYTHON objects -- push/set/del
             mutate in place and args ALIAS the caller's value;
             'pure' is procedural, not referential: copy
             before mutating shared structures]
  program  : fn defs + top-level stmts; entries:
             fn kernel(text) = organ ABI; fn main(args) = CLI
  errors   : Refusal value [err(s) / runtime faults] --
             failure is data, rhymes touchstone
  ABI      : `kin run file.kin [args]`  -> program mode
             `kin abi file.kin < input` -> kernel(input)->JSON
             `kin bench impl.kin casedir`-> lang_ab protocol
             `kin check file.kin`       -> parse+lint, no exec

syntax sketch:
  fn kernel(text) {
    let lines = split(text, "\\n")
    let d = {}
    for (ln in lines) {
      if (len(ln) > 0) { set(d, ln, 1) }
    }
    return d
  }
  exprs: + - * / % // == != < <= > >= and or not unary-
         index a[i]  call f(x)  literals  [list]  {"k":v}
  stmts: let x = e;  return e;  if (c) {} else {}
         for (x in list) {}  break;  continue;  e;

builtins (~60): len str num int float floor ceil abs min max sum
  range push pop keys values has get set del join split strip
  lower upper replace starts ends contains find slice ord chr
  utf8 is_* json to_json json_parse type print trace
  re_search re_findall re_replace xor band bor bnot shl shr
  sqrt exp ln log10 pow lgamma gamma is_finite err reason is_err
  ask [model call via smart_call.local -- slow, metred,
       fail-closed; ask(prompt[,model[,n_predict]]) -> text]
"""
import itertools
import json
import math
import os
import re
import subprocess
import sys

# kin/ lives inside mathcore/ -- math_engine modules
# [mathcore, share_core, smart_call, ledger] sit one
# level up. script-dir sys.path[0] would hide them.
sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))


class Refusal(Exception):
    """failure-as-value AND raisable -- value semantics for
    kernels, exception mechanics for the interpreter.
    code [2026-12-26, structured refusal kinds]: optional
    typed tag set by err(code, detail); reason stays the
    human string so contains()-matching keeps working."""
    __slots__ = ('reason', 'code')

    def __init__(self, reason, code=None):
        super().__init__(reason)
        self.reason = str(reason)
        self.code = code

    def __repr__(self):
        return 'REFUSE[%s]' % self.reason


def _is_refusal(v):
    return isinstance(v, Refusal)


# ------------------------------------------------------------------
# lexer
# ------------------------------------------------------------------

KEYWORDS = {'fn', 'let', 'return', 'if', 'elif', 'else',
            'for', 'in', 'while', 'break', 'continue',
            'true', 'false', 'null', 'and', 'or', 'not'}

TOKEN_SPEC = [
    ('NUM',   r'\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?'),
    # f"..." interpolation [MINOR-h] -- MUST precede
    # IDENT or 'f' lexes bare; plain "..." stays literal
    ('FSTR',  r'f"(?:[^"\\]|\\.)*"'),
    ('STR',   r'"(?:[^"\\]|\\.)*"'),
    ('IDENT', r'[A-Za-z_][A-Za-z0-9_]*'),
    ('OP',    r'==|!=|<=|>=|//|[+\-*/%<>=!&|]'),
    ('PUNCT', r'[()\[\]{},;:.?]'),
    ('SKIP',  r'[ \t\n]+'),
    ('COMMENT', r'#[^\n]*'),
]
TOKEN_RE = re.compile('|'.join('(?P<%s>%s)' % (n, p)
                               for n, p in TOKEN_SPEC))


class Token:
    __slots__ = ('kind', 'val', 'pos')

    def __init__(self, kind, val, pos):
        self.kind, self.val, self.pos = kind, val, pos

    def __repr__(self):
        return 'Tok(%s,%r)' % (self.kind, self.val)


def lex(src):
    toks = []
    i = 0
    while i < len(src):
        m = TOKEN_RE.match(src, i)
        if not m:
            raise Refusal('lex-error at %d: %r' % (i, src[i:i + 20]))
        kind = m.lastgroup
        if kind not in ('SKIP', 'COMMENT'):
            toks.append(Token(kind, m.group(), m.start()))
        i = m.end()
    toks.append(Token('EOF', '', len(src)))
    return toks


# ------------------------------------------------------------------
# parser -> AST tuples
# ------------------------------------------------------------------

class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def peek(self, k=0):
        j = min(self.i + k, len(self.toks) - 1)
        return self.toks[j]

    def next(self):
        t = self.toks[self.i]
        if t.kind != 'EOF':
            self.i += 1
        return t

    def expect(self, val):
        t = self.next()
        if t.val != val:
            raise Refusal('parse: expected %r got %r at %d'
                          % (val, t.val, t.pos))
        return t

    def at_kw(self, kw):
        t = self.peek()
        return t.kind == 'IDENT' and t.val == kw

    # -- grammar --
    def program(self):
        fns = []
        top = []
        while self.peek().kind != 'EOF':
            if self.at_kw('fn'):
                fns.append(self.funcdef())
            else:
                top.append(self.stmt())
        return fns, top

    def funcdef(self):
        self.expect('fn')
        name = self.next()
        if name.kind != 'IDENT':
            raise Refusal('parse: fn name expected')
        self.expect('(')
        params = []
        defaults = {}
        vararg = None
        seen_default = False
        if self.peek().val != ')':
            while True:
                # variadic: '*' IDENT -- must be last
                if self.peek().val == '*':
                    self.next()
                    p = self.next()
                    if p.kind != 'IDENT':
                        raise Refusal('parse: *param '
                                      'expected')
                    vararg = p.val
                    break
                p = self.next()
                if p.kind != 'IDENT':
                    raise Refusal('parse: param expected')
                params.append(p.val)
                # default arg: IDENT '=' expr
                # [MINOR-h] -- expr AST stored, eval'd
                # in global env at call time when arg
                # missing
                if self.peek().val == '=':
                    self.next()
                    defaults[p.val] = self.expr()
                    seen_default = True
                elif seen_default:
                    raise Refusal('parse: non-default '
                                  'param after default')
                if self.peek().val == ',':
                    self.next()
                    continue
                break
        self.expect(')')
        if vararg is not None and self.peek().val == ',':
            raise Refusal('parse: *param must be last')
        body = self.block()
        return {'name': name.val, 'params': params,
                'defaults': defaults, 'vararg': vararg,
                'body': body}

    def block(self):
        self.expect('{')
        stmts = []
        while self.peek().val != '}':
            if self.peek().kind == 'EOF':
                raise Refusal('parse: unclosed block')
            stmts.append(self.stmt())
        self.expect('}')
        return stmts

    def stmt(self):
        if self.at_kw('let'):
            return self.letstmt()
        # assignment: IDENT '=' expr ';'  [peek(1) disambiguates
        # from '==' which lexes as one OP token]
        if self.peek().kind == 'IDENT':
            if self.peek(1).val == '=':
                v = self.next()
                self.next()
                e = self.expr()
                self.expect(';')
                return ('assign', v.val, e)
            # compound assign: IDENT ('+'|'-'|'*'|'/'|'%'|'//') '='
            # expr ';'  [peek(2) disambiguates from binary op]
            if (self.peek(1).val in ('+', '-', '*', '/', '%', '//')
                    and self.peek(2).val == '='):
                v = self.next()
                op = self.next().val
                self.next()
                e = self.expr()
                self.expect(';')
                return ('cassign', v.val, op, e)
            # index-target assign: IDENT ('[' expr ']')+
            # ('=' | op '=') expr ';'  [MINOR-g 2026-12-27]
            at = self._assign_target()
            if at is not None:
                name, ngroups, op = at
                self.next()  # IDENT
                idxs = []
                for _ in range(ngroups):
                    self.expect('[')
                    idxs.append(self.expr())
                    self.expect(']')
                if op == '=':
                    self.next()  # '='
                    e = self.expr()
                    self.expect(';')
                    return ('iassign', name, idxs, e)
                self.next()  # op token
                self.next()  # '='
                e = self.expr()
                self.expect(';')
                return ('icassign', name, idxs, op, e)
        if self.at_kw('return'):
            self.next()
            e = self.expr()
            self.expect(';')
            return ('return', e)
        if self.at_kw('if'):
            self.next()
            self.expect('(')
            c = self.expr()
            self.expect(')')
            th = self.block()
            el = None
            if self.at_kw('elif'):
                el = [self._elifstmt()]
            elif self.at_kw('else'):
                self.next()
                if self.at_kw('if'):
                    el = [self.stmt()]
                else:
                    el = self.block()
            return ('if', c, th, el)
        if self.at_kw('while'):
            # bounded loop [MINOR-h]: while (cond, limit)
            # block -- the bound is MANDATORY so every
            # loop is provably terminating; exceeding it
            # is a Refusal, not a hang.
            self.next()
            self.expect('(')
            c = self.expr()
            self.expect(',')
            lim = self.expr()
            self.expect(')')
            return ('while', c, lim, self.block())
        if self.at_kw('for'):
            self.next()
            self.expect('(')
            v = self.next()
            if v.kind != 'IDENT':
                raise Refusal('parse: for var expected')
            if not self.at_kw('in'):
                raise Refusal('parse: for .. in expected')
            self.next()
            it = self.expr()
            self.expect(')')
            return ('for', v.val, it, self.block())
        if self.at_kw('break'):
            self.next()
            self.expect(';')
            return ('break',)
        if self.at_kw('continue'):
            self.next()
            self.expect(';')
            return ('continue',)
        e = self.expr()
        self.expect(';')
        return ('expr', e)

    def _assign_target(self):
        """pure lookahead: at IDENT, scan bracket groups then
        check for '=' or op '='. returns
        (name, n_groups, op) or None. bracket contents are
        balanced-scanned at token level -- strings/comments
        already lexed away."""
        t = self.toks[self.i]
        if t.kind != 'IDENT':
            return None
        j = self.i + 1
        groups = 0
        while j < len(self.toks) and \
                self.toks[j].val == '[':
            depth = 0
            k = j
            while k < len(self.toks):
                v = self.toks[k].val
                if v in ('[', '{', '('):
                    depth += 1
                elif v in (']', '}', ')'):
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            if k >= len(self.toks) or \
                    self.toks[k].val != ']':
                return None
            j = k + 1
            groups += 1
        if groups == 0 or j >= len(self.toks):
            return None
        nt = self.toks[j]
        if nt.val == '=':
            return (t.val, groups, '=')
        if nt.val in ('+', '-', '*', '/', '%', '//') and \
                j + 1 < len(self.toks) and \
                self.toks[j + 1].val == '=':
            return (t.val, groups, nt.val)
        return None

    def _elifstmt(self):
        """'elif' (c) block [elif|else tail] -> if-node.
        desugars to else{if...} without a new stmt kind."""
        self.next()  # elif
        self.expect('(')
        c = self.expr()
        self.expect(')')
        th = self.block()
        el = None
        if self.at_kw('elif'):
            el = [self._elifstmt()]
        elif self.at_kw('else'):
            self.next()
            if self.at_kw('if'):
                el = [self.stmt()]
            else:
                el = self.block()
        return ('if', c, th, el)

    def letstmt(self):
        self.expect('let')
        v = self.next()
        if v.kind != 'IDENT':
            raise Refusal('parse: let var expected')
        self.expect('=')
        e = self.expr()
        self.expect(';')
        return ('let', v.val, e)

    # -- expressions (precedence climbing) --
    def expr(self):
        # ternary: cond ? a : b  [MINOR-g 2026-12-27]
        # right-assoc via recursive expr on branches
        c = self.orx()
        if self.peek().val == '?':
            self.next()
            a = self.expr()
            self.expect(':')
            b = self.expr()
            return ('tern', c, a, b)
        return c

    def orx(self):
        e = self.andx()
        while self.at_kw('or'):
            self.next()
            e = ('bin', 'or', e, self.andx())
        return e

    def andx(self):
        e = self.cmp()
        while self.at_kw('and'):
            self.next()
            e = ('bin', 'and', e, self.cmp())
        return e

    def cmp(self):
        e = self.add()
        while True:
            if self.peek().val in ('==', '!=', '<', '<=',
                                   '>', '>='):
                op = self.next().val
                e = ('bin', op, e, self.add())
                continue
            # membership: v in coll / v not in coll
            # [MINOR-g 2026-12-27]
            if self.at_kw('in'):
                self.next()
                e = ('bin', 'in', e, self.add())
                continue
            if self.at_kw('not') and \
                    self.peek(1).kind == 'IDENT' and \
                    self.peek(1).val == 'in':
                self.next()
                self.next()
                e = ('bin', 'notin', e, self.add())
                continue
            break
        return e

    def add(self):
        e = self.mul()
        while self.peek().val in ('+', '-'):
            op = self.next().val
            e = ('bin', op, e, self.mul())
        return e

    def mul(self):
        e = self.unary()
        while self.peek().val in ('*', '/', '%', '//'):
            op = self.next().val
            e = ('bin', op, e, self.unary())
        return e

    def unary(self):
        if self.peek().val == '-':
            self.next()
            return ('neg', self.unary())
        if self.at_kw('not'):
            self.next()
            return ('not', self.unary())
        return self.postfix()

    def postfix(self):
        e = self.primary()
        while True:
            if self.peek().val == '[':
                self.next()
                # slice syntax: x[a:b[:c]] / x[a:] /
                # x[:b] / x[:] on str/list; single expr
                # stays plain index. optional step [:c]
                # [MINOR-g]
                if self.peek().val == ':':
                    self.next()
                    b = (None if self.peek().val in (']', ':')
                         else self.expr())
                    st = None
                    if self.peek().val == ':':
                        self.next()
                        st = (None
                              if self.peek().val == ']'
                              else self.expr())
                    self.expect(']')
                    e = ('slice', e, None, b, st)
                    continue
                i = self.expr()
                if self.peek().val == ':':
                    self.next()
                    b = (None if self.peek().val in (']', ':')
                         else self.expr())
                    st = None
                    if self.peek().val == ':':
                        self.next()
                        st = (None
                              if self.peek().val == ']'
                              else self.expr())
                    self.expect(']')
                    e = ('slice', e, i, b, st)
                    continue
                self.expect(']')
                e = ('idx', e, i)
                continue
            if self.peek().val == '(':
                # call-on-expression: d["cb"](x), (f)(x)
                self.next()
                args = []
                if self.peek().val != ')':
                    while True:
                        args.append(self.expr())
                        if self.peek().val == ',':
                            self.next()
                            continue
                        break
                self.expect(')')
                e = ('callv', e, args)
                continue
            if self.peek().val == '.':
                # method-call sugar [MINOR-h]:
                # x.name(args) -> name(x, args).
                # builtin names ONLY -- user fns stay
                # named-call so lint arity stays
                # unambiguous. bare x.name [no parens]
                # is a parse error, loudly.
                self.next()
                m = self.next()
                if m.kind != 'IDENT':
                    raise Refusal('parse: method name '
                                  'expected')
                self.expect('(')
                args = []
                if self.peek().val != ')':
                    while True:
                        args.append(self.expr())
                        if self.peek().val == ',':
                            self.next()
                            continue
                        break
                self.expect(')')
                e = ('mcall', e, m.val, args)
                continue
            return e

    def primary(self):
        t = self.next()
        if t.kind == 'NUM':
            v = t.val
            if '.' in v or 'e' in v or 'E' in v:
                return ('num', float(v))
            return ('num', int(v))
        if t.kind == 'STR':
            return ('str', self._unescape(t.val[1:-1]))
        if t.kind == 'FSTR':
            # f"{expr}" interpolation [MINOR-h] --
            # literal text + embedded exprs eval'd in
            # current env; Refusal inside propagates.
            # {{ }} are literal braces. expr segments
            # cannot contain unescaped '"' at top level
            # [lexer boundary]; \" inside works.
            return ('interp',
                    self._interp_parts(t.val[2:-1]))
        if t.val in ('true', 'false'):
            return ('bool', t.val == 'true')
        if t.val == 'null':
            return ('null',)
        if t.val == '(':
            e = self.expr()
            self.expect(')')
            return e
        if t.val == '[':
            items = []
            if self.peek().val != ']':
                while True:
                    items.append(self.expr())
                    if self.peek().val == ',':
                        self.next()
                        continue
                    break
            self.expect(']')
            return ('list', items)
        if t.val == '{':
            # [MINOR-h] literal keys may be str/num/bool/
            # null -- typed keys, never coerced; ALL
            # serialization boundaries (to_json, emit_row,
            # append_jsonl) REFUSE non-str keys loudly.
            pairs = []
            if self.peek().val != '}':
                while True:
                    k = self.next()
                    if k.kind == 'STR':
                        key = self._unescape(k.val[1:-1])
                    elif k.kind == 'NUM':
                        key = (float(k.val) if
                               ('.' in k.val or 'e' in k.val
                                or 'E' in k.val)
                               else int(k.val))
                    elif k.val in ('true', 'false'):
                        key = k.val == 'true'
                    elif k.val == 'null':
                        key = None
                    else:
                        raise Refusal('parse: dict key '
                                      'must be str/num/'
                                      'bool/null literal')
                    self.expect(':')
                    pairs.append((key, self.expr()))
                    if self.peek().val == ',':
                        self.next()
                        continue
                    break
            self.expect('}')
            return ('dict', pairs)
        if t.kind == 'IDENT':
            if self.peek().val == '(':
                self.next()
                args = []
                if self.peek().val != ')':
                    while True:
                        args.append(self.expr())
                        if self.peek().val == ',':
                            self.next()
                            continue
                        break
                self.expect(')')
                return ('call', t.val, args)
            return ('var', t.val)
        raise Refusal('parse: unexpected %r at %d' % (t.val, t.pos))

    @staticmethod
    def _unescape(s):
        # escape parser [MINOR-g 2026-12-27]:
        # \\n \\t \\r \\0 \\b \\f \\" \\' \\\\ \\uXXXX.
        # unknown escapes keep the backslash --
        # pre-MINOR-g replace-chain left them
        # literal, same observable behavior.
        out = []
        i = 0
        simple = {'n': '\n', 't': '\t', 'r': '\r',
                  '0': '\0', 'b': '\b', 'f': '\f',
                  '"': '"', "'": "'", '\\': '\\'}
        while i < len(s):
            c = s[i]
            if c == '\\' and i + 1 < len(s):
                n = s[i + 1]
                if n in simple:
                    out.append(simple[n])
                    i += 2
                    continue
                if n == 'u' and i + 6 <= len(s):
                    try:
                        out.append(chr(int(s[i + 2:i + 6],
                                         16)))
                        i += 6
                        continue
                    except Exception:
                        pass
                out.append('\\')
                out.append(n)
                i += 2
                continue
            out.append(c)
            i += 1
        return ''.join(out)

    def _interp_parts(self, raw):
        # [MINOR-h] split raw STR inner into
        # ('lit', unescaped) | ('expr', ast) parts.
        # {{ }} -> literal braces. expr segment ends at
        # the '}' matching its '{' [nested {}[]() depth
        # counted; backslash pairs skipped]. expr source
        # is re-lexed+parsed as a sub-expression; \\\n        # inside the segment is un-escaped to '"' so
        # string literals work inside interpolation.
        parts = []
        lit = []
        i = 0
        n = len(raw)

        def flush():
            if lit:
                parts.append(('lit',
                              self._unescape(''.join(lit))))
                del lit[:]

        while i < n:
            c = raw[i]
            if c == '\\' and i + 1 < n:
                # escape pair: keep both chars verbatim in
                # the literal buffer -- _unescape handles
                # them at flush; inside expr segments the
                # pair is preserved too (see below)
                lit.append(raw[i:i + 2])
                i += 2
                continue
            if c == '{':
                if i + 1 < n and raw[i + 1] == '{':
                    lit.append('{')
                    i += 2
                    continue
                j = i + 1
                depth = 1
                ok = False
                while j < n:
                    ch = raw[j]
                    if ch == '\\' and j + 1 < n:
                        j += 2
                        continue
                    if ch in '{[(':
                        depth += 1
                    elif ch in '}])':
                        depth -= 1
                        if depth == 0:
                            ok = True
                            break
                    j += 1
                if not ok:
                    raise Refusal('parse: interp '
                                  'unclosed {')
                flush()
                src = raw[i + 1:j].replace('\\"', '"')
                if not src.strip():
                    raise Refusal('parse: interp '
                                  'empty {}')
                p = Parser(lex(src))
                ast = p.expr()
                if p.peek().kind != 'EOF':
                    raise Refusal('parse: interp '
                                  'trailing tokens')
                parts.append(('expr', ast))
                i = j + 1
                continue
            if c == '}' and i + 1 < n \
                    and raw[i + 1] == '}':
                lit.append('}')
                i += 2
                continue
            lit.append(c)
            i += 1
        flush()
        return parts


def parse(src):
    return Parser(lex(src)).program()


# ------------------------------------------------------------------
# evaluator
# ------------------------------------------------------------------

class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, v):
        self.v = v


def _has_nonstr_key(v, depth=0):
    # [MINOR-h] emit-boundary scan: True if any nested
    # dict carries a non-str key. kin allows typed keys
    # in memory [literals/set/index-assign] but JSON has
    # no typed keys -- serialization REFUSES rather than
    # silently stringifying [hyper-specific both ends].
    if depth > 200:
        return False
    if isinstance(v, dict):
        for k, x in v.items():
            if not isinstance(k, str):
                return True
            if _has_nonstr_key(x, depth + 1):
                return True
    elif isinstance(v, (list, tuple)):
        for x in v:
            if _has_nonstr_key(x, depth + 1):
                return True
    return False


def _truthy(v):
    if isinstance(v, Refusal):
        return False
    if v is None:
        return False
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return len(v) > 0
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True


def _num(v, what='number'):
    if isinstance(v, Refusal):
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return Refusal('%s expected, got %s' % (what, type(v).__name__))
    return v


def _str(v):
    if isinstance(v, Refusal):
        return v
    if v is None:
        return 'null'
    if v is True:
        return 'true'
    if v is False:
        return 'false'
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


class _KinFn:
    """first-class kin function value [kin v1 2026-12-26]:
    resolved from self.fns on bare-name eval, passable as
    arg/return/dict member, callable by name or by value.
    holds the Eval ref so __call__ re-enters the same
    depth-guarded invoke path as a named call."""
    __slots__ = ('name', 'fdef', 'ev')

    def __init__(self, name, fdef, ev):
        self.name = name
        self.fdef = fdef
        self.ev = ev

    def __call__(self, *args):
        return self.ev._invoke_user(
            self.name, self.fdef, list(args))

    def __repr__(self):
        return '<kin fn %s>' % self.name


class Eval:
    MAX_DEPTH = 2000

    def __init__(self, fns):
        self.fns = {f['name']: f for f in fns}
        self.g = {}
        self.depth = 0
        # branch coverage [2026-12-26, kin_cov]: id(stmt)->
        # {arms taken}; meta maps site->source-ish label.
        # read-only recording -- cannot alter semantics.
        self.cov = {}
        self.cov_meta = {}

    # -- values -> python json --
    @staticmethod
    def to_py(v):
        if isinstance(v, Refusal):
            return {'error': v.reason}
        if isinstance(v, _KinFn):
            return '<fn %s>' % v.name
        if isinstance(v, dict):
            return {str(k): Eval.to_py(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [Eval.to_py(x) for x in v]
        if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
            return int(v)
        return v

    def _cov_hit(self, site, arm):
        base = id(site)
        self.cov.setdefault(base, set()).add(arm)
        if base not in self.cov_meta:
            expr = site[1] if site[0] == 'if' else site[2]
            self.cov_meta[base] = '%s(%s)' % (
                site[0], repr(expr)[:70])

    # -- statements --
    def exec_block(self, stmts, env):
        for s in stmts:
            r = self.exec_stmt(s, env)
            if r is not None:
                return r
        return None

    def exec_stmt(self, s, env):
        k = s[0]
        if k == 'let':
            env[s[1]] = self.eval(s[2], env)
            return None
        if k == 'assign':
            v = self.eval(s[2], env)
            if isinstance(v, Refusal):
                return v
            if s[1] in env:
                env[s[1]] = v
            elif s[1] in self.g:
                self.g[s[1]] = v
            else:
                return Refusal('assign to undefined: %s' % s[1])
            return None
        if k == 'cassign':
            v = self.eval(s[3], env)
            if isinstance(v, Refusal):
                return v
            if s[1] in env:
                cur = env[s[1]]
            elif s[1] in self.g:
                cur = self.g[s[1]]
            else:
                return Refusal('assign to undefined: %s' % s[1])
            r = self._binvals(s[2], cur, v)
            if isinstance(r, Refusal):
                return r
            if s[1] in env:
                env[s[1]] = r
            else:
                self.g[s[1]] = r
            return None
        if k == 'iassign' or k == 'icassign':
            return self._idx_assign(s, env)
        if k == 'expr':
            v = self.eval(s[1], env)
            # [2026-12-26: last silent hole closed -- a
            # discarded Refusal used to vanish; expr stmts
            # now propagate it like every other stmt]
            if isinstance(v, Refusal):
                return v
            return None
        if k == 'return':
            raise _Return(self.eval(s[1], env))
        if k == 'if':
            if _truthy(self.eval(s[1], env)):
                self._cov_hit(s, 'then')
                return self.exec_block(s[2], env)
            self._cov_hit(s, 'else' if s[3] is not None
                          else 'none')
            if s[3] is not None:
                return self.exec_block(s[3], env)
            return None
        if k == 'for':
            it = self.eval(s[2], env)
            if isinstance(it, Refusal):
                return it
            if not isinstance(it, (list, tuple, range, str, dict)):
                return Refusal('for: not iterable')
            items = (it.items() if isinstance(it, dict)
                     else enumerate(it) if isinstance(it, str)
                     else ((None, x) for x in it))
            # peek first element -- iterators are single-use,
            # ranges can be huge; chain preserves laziness
            it_iter = iter(items)
            try:
                first = next(it_iter)
                self._cov_hit(s, 'nonzero')
                items = itertools.chain((first,), it_iter)
            except StopIteration:
                self._cov_hit(s, 'zero')
                items = ()
            # loop body shares env -- assignments must persist
            # across iterations [2026-12-26: dict(env) copy made
            # every counter silently reset -- fnv_hash returned
            # offset basis for all inputs, classic scope bug]
            for kv in items:
                if isinstance(it, dict):
                    env[s[1]] = kv[0]
                elif isinstance(it, str):
                    env[s[1]] = kv[1]
                else:
                    env[s[1]] = kv[1]
                try:
                    r = self.exec_block(s[3], env)
                    if r is not None:
                        return r
                except _Break:
                    break
                except _Continue:
                    continue
            return None
        if k == 'while':
            # while (cond, limit) -- limit evaluated ONCE;
            # exceeding -> Refusal 'while-limit' [bounded
            # by construction, no unbounded spin]
            lim = self.eval(s[2], env)
            if isinstance(lim, Refusal):
                return lim
            try:
                maxit = int(lim)
            except Exception:
                return Refusal('while: limit not int')
            if maxit < 0:
                return Refusal('while: negative limit')
            steps = 0
            while True:
                cv = self.eval(s[1], env)
                if isinstance(cv, Refusal):
                    return cv
                if not _truthy(cv):
                    break
                if steps >= maxit:
                    return Refusal('while-limit exceeded')
                steps = steps + 1
                try:
                    r = self.exec_block(s[3], env)
                    if r is not None:
                        return r
                except _Break:
                    break
                except _Continue:
                    continue
            return None
        if k == 'break':
            raise _Break()
        if k == 'continue':
            raise _Continue()
        return Refusal('bad stmt %r' % (s,))

    # -- index-target assign [MINOR-g] --
    def _idx_container_get(self, c, i):
        """read c[i] for the assign path walk.
        dict -> .get (None on miss, same as idx
        read); list -> int index; else Refusal."""
        if isinstance(c, dict):
            return c.get(i)
        if isinstance(c, (list, tuple)):
            try:
                return c[int(i)]
            except Exception:
                return Refusal('index error')
        return Refusal('index path: not a container')

    def _idx_assign(self, s, env):
        """x[i][j]... = v / op= v -- in-place mutation of
        the container reached through the index chain.
        intermediate containers must already exist
        [no path creation -- python would TypeError]."""
        name, idxs = s[1], s[2]
        if name in env:
            c = env[name]
        elif name in self.g:
            c = self.g[name]
        else:
            return Refusal('assign to undefined: %s' % name)
        for j in range(len(idxs) - 1):
            i = self.eval(idxs[j], env)
            if isinstance(i, Refusal):
                return i
            c = self._idx_container_get(c, i)
            if isinstance(c, Refusal):
                return c
            if not isinstance(c, (dict, list)):
                return Refusal('index path: not a '
                               'container')
        i = self.eval(idxs[-1], env)
        if isinstance(i, Refusal):
            return i
        if s[0] == 'iassign':
            v = self.eval(s[3], env)
        else:
            v = self.eval(s[4], env)
        if isinstance(v, Refusal):
            return v
        if isinstance(c, dict):
            # [MINOR-h] typed keys allowed in memory;
            # str/int/float/bool/None only -- the same
            # domain as dict literals
            if not (isinstance(i, str) or
                    isinstance(i, (int, float)) or
                    i is None or isinstance(i, bool)):
                return Refusal('dict key type not allowed')
            new = v if s[0] == 'iassign' else \
                self._binvals(s[3], c.get(i), v)
            if isinstance(new, Refusal):
                return new
            c[i] = new
            return None
        if isinstance(c, list):
            try:
                ii = int(i)
            except Exception:
                return Refusal('index: bad index')
            try:
                old = c[ii]
            except IndexError:
                return Refusal('index out of range')
            except Exception:
                return Refusal('index error')
            new = v if s[0] == 'iassign' else \
                self._binvals(s[3], old, v)
            if isinstance(new, Refusal):
                return new
            try:
                c[ii] = new
            except IndexError:
                return Refusal('index out of range')
            return None
        return Refusal('index assign: not a container')

    # -- expressions --
    def eval(self, e, env):
        k = e[0]
        if k == 'num':
            return e[1]
        if k == 'str':
            return e[1]
        if k == 'interp':
            # "{expr}" parts [MINOR-h] -- literal text +
            # embedded exprs eval'd in current env;
            # Refusal inside propagates out
            out = []
            for p in e[1]:
                if p[0] == 'lit':
                    out.append(p[1])
                    continue
                v = self.eval(p[1], env)
                if isinstance(v, Refusal):
                    return v
                out.append(_str(v))
            return ''.join(out)
        if k == 'bool':
            return e[1]
        if k == 'null':
            return None
        if k == 'list':
            out = []
            for x in e[1]:
                v = self.eval(x, env)
                if isinstance(v, Refusal):
                    return v
                out.append(v)
            return out
        if k == 'dict':
            out = {}
            for key, x in e[1]:
                v = self.eval(x, env)
                if isinstance(v, Refusal):
                    return v
                out[key] = v
            return out
        if k == 'var':
            n = e[1]
            if n in env:
                return env[n]
            if n in self.g:
                return self.g[n]
            if n in self.fns:
                return _KinFn(n, self.fns[n], self)
            if n in BUILTINS:
                return BUILTINS[n]
            return Refusal('undefined: %s' % n)
        if k == 'neg':
            v = _num(self.eval(e[1], env))
            return v if isinstance(v, Refusal) else -v
        if k == 'not':
            return not _truthy(self.eval(e[1], env))
        if k == 'idx':
            c = self.eval(e[1], env)
            i = self.eval(e[2], env)
            if isinstance(c, Refusal):
                return c
            if isinstance(i, Refusal):
                return i
            try:
                if isinstance(c, dict):
                    return c.get(i)
                return c[int(i)]
            except Exception:
                return Refusal('index error')
        if k == 'slice':
            c = self.eval(e[1], env)
            if isinstance(c, Refusal):
                return c
            va = (None if e[2] is None
                  else self.eval(e[2], env))
            vb = (None if e[3] is None
                  else self.eval(e[3], env))
            vc = (None if len(e) < 5 or e[4] is None
                  else self.eval(e[4], env))
            for v in (va, vb, vc):
                if isinstance(v, Refusal):
                    return v
            if not isinstance(c, (str, list, tuple)):
                return Refusal('slice: not sliceable')
            try:
                ai = None if va is None else int(va)
                bi = None if vb is None else int(vb)
                ci = None if vc is None else int(vc)
                return c[ai:bi:ci]
            except Exception:
                return Refusal('slice error')
        if k == 'tern':
            # lazy branches: cond Refusal propagates,
            # only the taken arm evaluates
            vc = self.eval(e[1], env)
            if isinstance(vc, Refusal):
                return vc
            if _truthy(vc):
                return self.eval(e[2], env)
            return self.eval(e[3], env)
        if k == 'bin':
            return self.binop(e[1], e[2], e[3], env)
        if k == 'call':
            return self.call(e[1], e[2], env)
        if k == 'callv':
            fnv = self.eval(e[1], env)
            if isinstance(fnv, Refusal):
                return fnv
            args = []
            for a in e[2]:
                v = self.eval(a, env)
                if isinstance(v, Refusal):
                    return v
                args.append(v)
            if isinstance(fnv, _KinFn):
                return fnv(*args)
            if callable(fnv):
                try:
                    return fnv(*args)
                except Refusal as r:
                    return r
                except Exception as ex:
                    return Refusal('callv: %s' % ex)
            return Refusal('not callable')
        if k == 'mcall':
            # x.name(args) -> BUILTIN name(x, args)
            # [MINOR-h] -- builtins only; unknown method
            # is a Refusal, same as an unknown call
            ov = self.eval(e[1], env)
            if isinstance(ov, Refusal):
                return ov
            mname = e[2]
            if mname not in BUILTINS:
                return Refusal('unknown method: %s'
                               % mname)
            args = []
            for a in e[3]:
                v = self.eval(a, env)
                if isinstance(v, Refusal) and \
                        mname not in self._INSPECT:
                    return v
                args.append(v)
            try:
                return BUILTINS[mname](ov, *args)
            except Refusal as r:
                return r
            except Exception as ex:
                return Refusal('%s: %s' % (mname, ex))
        return Refusal('bad expr %r' % (e,))

    def binop(self, op, a, b, env):
        if op == 'and':
            va = self.eval(a, env)
            return va if not _truthy(va) else self.eval(b, env)
        if op == 'or':
            va = self.eval(a, env)
            return va if _truthy(va) else self.eval(b, env)
        va = self.eval(a, env)
        vb = self.eval(b, env)
        return self._binvals(op, va, vb)

    def _binvals(self, op, va, vb):
        # sticky refusal: ANY operand refused -> refused result.
        # comparisons included -- 'err == x' must not silently
        # answer False [correctness-hardening 2026-12-26]
        for v in (va, vb):
            if isinstance(v, Refusal):
                return v
        if op in ('in', 'notin'):
            # membership: va in vb -- dict->keys,
            # str->substring, list->element equality
            # [MINOR-g]
            try:
                r = va in vb
            except Exception:
                return Refusal('in: not a container')
            return (not r) if op == 'notin' else r
        if op in ('==', '!='):
            eq = va == vb
            return eq if op == '==' else not eq
        if op in ('<', '<=', '>', '>='):
            try:
                return {'<': va < vb, '<=': va <= vb,
                        '>': va > vb, '>=': va >= vb}[op]
            except Exception:
                return Refusal('compare error')
        # non-numeric dispatch BEFORE _num coercion -- str/list
        # operands are not numbers; _num would refuse them first
        # [bug found by kin_core port 2026-12-26: 'a'+'b' refused]
        if op == '+':
            if isinstance(va, str) or isinstance(vb, str):
                return _str(va) + _str(vb)
            if isinstance(va, list) and isinstance(vb, list):
                return va + vb
        if op == '*':
            if isinstance(va, str) and isinstance(vb, (int, float)):
                return va * int(vb)
            if isinstance(vb, str) and isinstance(va, (int, float)):
                return vb * int(va)
            if isinstance(va, list) and isinstance(vb, (int, float)):
                return va * int(vb)
            if isinstance(vb, list) and isinstance(va, (int, float)):
                return vb * int(va)
        na = _num(va)
        nb = _num(vb)
        if isinstance(na, Refusal):
            return na
        if isinstance(nb, Refusal):
            return nb
        def _fin(r):
            if isinstance(r, float) and not math.isfinite(r):
                return Refusal('non-finite result')
            return r
        try:
            if op == '+':
                return _fin(na + nb)
            if op == '-':
                return _fin(na - nb)
            if op == '*':
                return _fin(na * nb)
            if op == '/':
                if nb == 0:
                    return Refusal('div-zero')
                return _fin(na / nb)
            if op == '%':
                if nb == 0:
                    return Refusal('mod-zero')
                return _fin(na % nb)
            if op == '//':
                if nb == 0:
                    return Refusal('div-zero')
                return int(math.floor(na / nb))
        except Exception as ex:
            return Refusal('arith: %s' % ex)
        return Refusal('bad op %s' % op)

    # membrane builtins are the ONLY calls allowed to see a
    # Refusal argument -- everywhere else a refused value
    # propagates (sticky). without this, is_err/reason could
    # never return True: the arg gate swallowed the Refusal
    # before dispatch [found 2026-12-26 via core_run probe].
    _INSPECT = ('is_err', 'reason', 'to_json', 'err_code')

    def _invoke_user(self, name, fdef, args):
        # [MINOR-h] params may carry defaults
        # {name: expr-ast} eval'd in GLOBAL env at
        # call time, and a trailing vararg name
        # collecting extra args into a list.
        params = fdef['params']
        defaults = fdef.get('defaults') or {}
        vararg = fdef.get('vararg')
        req = [p for p in params if p not in defaults]
        if len(args) < len(req) or \
                (vararg is None and
                 len(args) > len(params)):
            return Refusal('%s: arity %d bad for %d'
                           ' param(s)%s'
                           % (name, len(args), len(params),
                              ' + *' + vararg
                              if vararg else ''))
        inner = {}
        for i, p in enumerate(params):
            if i < len(args):
                inner[p] = args[i]
            else:
                inner[p] = self.eval(defaults[p],
                                     self.g)
        if vararg is not None:
            inner[vararg] = (args[len(params):]
                             if len(args) > len(params)
                             else [])
        self.depth += 1
        if self.depth > self.MAX_DEPTH:
            self.depth -= 1
            return Refusal('recursion-limit')
        try:
            try:
                r = self.exec_block(fdef['body'], inner)
            except RecursionError:
                self.depth -= 1
                return Refusal('recursion-limit')
        except _Return as ret:
            self.depth -= 1
            return ret.v
        self.depth -= 1
        return r if r is not None else None

    def call(self, name, argexprs, env):
        args = []
        for a in argexprs:
            v = self.eval(a, env)
            if isinstance(v, Refusal) and name not in self._INSPECT:
                return v
            args.append(v)
        if name in self.fns:
            f = self.fns[name]
            return self._invoke_user(name, f, args)
        if name in BUILTINS:
            try:
                return BUILTINS[name](*args)
            except Refusal as r:
                return r
            except Exception as ex:
                return Refusal('%s: %s' % (name, ex))
        # first-class fn values [kin v1]: a let-bound or
        # dict-held _KinFn / raw builtin callable invoked
        # through the value path
        v = env.get(name)
        if v is None:
            v = self.g.get(name)
        if isinstance(v, _KinFn):
            return v(*args)
        if callable(v):
            try:
                return v(*args)
            except Refusal as r:
                return r
            except Exception as ex:
                return Refusal('%s: %s' % (name, ex))
        return Refusal('undefined fn: %s' % name)

    def run_top(self, stmts):
        # top-level program statements run in global env;
        # 'return' at top level halts the program
        for s in stmts:
            if s[0] == 'let':
                v = self.eval(s[2], self.g)
                if isinstance(v, Refusal):
                    return v
                self.g[s[1]] = v
                continue
            try:
                r = self.exec_stmt(s, self.g)
            except _Return:
                return None
            except _Break:
                return Refusal('break outside loop')
            except _Continue:
                return Refusal('continue outside loop')
            if isinstance(r, Refusal):
                return r
        return None


# ------------------------------------------------------------------
# builtins
# ------------------------------------------------------------------

def B(name):
    def deco(fn):
        BUILTINS[name] = fn
        return fn
    return deco


BUILTINS = {}


@B('len')
def _len(x):
    if isinstance(x, Refusal):
        return x
    if isinstance(x, (str, list, dict, range)):
        return len(x)
    raise Refusal('len: bad type')


@B('str')
def _strb(x):
    return _str(x)


@B('num')
def _numf(x):
    try:
        v = float(x)
    except Exception:
        raise Refusal('num: bad')
    if not math.isfinite(v):
        raise Refusal('num: non-finite')
    return v


@B('int')
def _intb(x):
    try:
        return int(float(x))
    except Exception:
        raise Refusal('int: bad')


@B('float')
def _floatb(x):
    return _numf(x)


@B('floor')
def _floor(x):
    return math.floor(_num(x, 'floor'))


@B('ceil')
def _ceil(x):
    return math.ceil(_num(x, 'ceil'))


@B('abs')
def _abs(x):
    return abs(_num(x, 'abs'))


@B('min')
def _min(*a):
    return min(a) if a else Refusal('min: empty')


@B('max')
def _max(*a):
    return max(a) if a else Refusal('max: empty')


@B('sum')
def _sum(x):
    if not isinstance(x, (list, tuple)):
        raise Refusal('sum: not list')
    return sum(x)


@B('sort')
def _sort(x):
    if not isinstance(x, list):
        raise Refusal('sort: not list')
    return sorted(x)


@B('range')
def _range(a, b=None, c=None):
    if b is None:
        return list(range(int(a)))
    if c is None:
        return list(range(int(a), int(b)))
    return list(range(int(a), int(b), int(c)))


@B('push')
def _push(l, v):
    if not isinstance(l, list):
        raise Refusal('push: not list')
    l.append(v)
    return l


@B('pop')
def _pop(l, i=None):
    if not isinstance(l, list) or not l:
        raise Refusal('pop: empty/not list')
    if i is None:
        return l.pop()
    return l.pop(int(i))


@B('keys')
def _keys(d):
    return list(d.keys()) if isinstance(d, dict) else Refusal('keys: not dict')


@B('items')
def _items(d):
    # dict -> [[k, v], ...] insertion-ordered pairs
    # [MINOR-g]: kills the 'for k in d' + get(d,k)
    # dance for pair iteration.
    if not isinstance(d, dict):
        raise Refusal('items: not dict')
    return [[k, v] for k, v in d.items()]


@B('repr')
def _repr(x):
    # float-faithful label [MINOR-g]: like str()
    # but integral floats keep '.0' --
    # repr(0.0)='0.0' where str(0.0)='0'. for
    # emitted keys/labels that must match
    # python str() output. strings return raw
    # [NOT python repr -- no added quotes].
    if isinstance(x, float) and x == int(x) and \
            abs(x) < 1e15:
        return str(int(x)) + '.0'
    return _str(x)


@B('values')
def _values(d):
    return list(d.values()) if isinstance(d, dict) else Refusal('values: not dict')


@B('has')
def _has(d, k):
    return isinstance(d, dict) and k in d


@B('get')
def _get(d, k, default=None):
    if not isinstance(d, dict):
        return default
    return d.get(k, default)


@B('set')
def _set(d, k, v):
    if not isinstance(d, dict):
        raise Refusal('set: not dict')
    if not isinstance(k, (str, int, float, bool)) \
            and k is not None:
        # [MINOR-h] typed non-str keys allowed; still no
        # coercion -- the key keeps its kin type, and
        # serialization boundaries refuse them loudly
        raise Refusal('set: key type not allowed')
    d[k] = v
    return v


@B('del')
def _del(d, k):
    if isinstance(d, dict):
        d.pop(k, None)
        return True
    return Refusal('del: not dict')


@B('join')
def _join(l, sep=''):
    if not isinstance(l, (list, tuple)):
        raise Refusal('join: not list')
    return sep.join(_str(x) for x in l)


@B('split')
def _split(s, sep=None):
    if sep is None:
        return s.split()
    return s.split(sep)


@B('strip')
def _strip(s):
    return s.strip()


@B('lower')
def _lower(s):
    return s.lower()


@B('upper')
def _upper(s):
    return s.upper()


@B('replace')
def _replace(s, a, b):
    return s.replace(a, b)


@B('starts')
def _starts(s, p):
    return s.startswith(p)


@B('ends')
def _ends(s, p):
    return s.endswith(p)


@B('contains')
def _contains(s, sub):
    return sub in s


@B('find')
def _find(s, sub, start=0):
    return s.find(sub, int(start))


@B('slice')
def _slice(x, a, b=None):
    return x[a:] if b is None else x[a:b]


@B('ord')
def _ord(c):
    return ord(c) if isinstance(c, str) and len(c) == 1 else Refusal('ord: bad')


@B('chr')
def _chr(n):
    try:
        return chr(int(n))
    except Exception:
        raise Refusal('chr: bad')


@B('utf8')
def _utf8(s):
    """list of UTF-8 byte values [fnv_hash needs bytes]."""
    return list(s.encode('utf-8'))


@B('is_num')
def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@B('is_str')
def _isstr(x):
    return isinstance(x, str)


@B('is_list')
def _islist(x):
    return isinstance(x, list)


@B('is_dict')
def _isdict(x):
    return isinstance(x, dict)


@B('is_null')
def _isnull(x):
    return x is None


@B('is_bool')
def _isbool(x):
    return isinstance(x, bool)


@B('is_err')
def _iserr(x):
    return isinstance(x, Refusal)


@B('err')
def _err(s, d=None):
    # err("msg")            -> reason only [unchanged]
    # err("code","detail")  -> typed: code tag + reason
    #                        "code: detail" [prefix keeps
    #                        contains()-matching working]
    if d is None:
        return Refusal(s)
    return Refusal('%s: %s' % (s, d), code=str(s))


@B('err_code')
def _errcode(x):
    # typed-code inspection: null for untyped Refusals
    # and non-Refusals alike
    if isinstance(x, Refusal):
        return x.code
    return None


@B('reason')
def _reason(x):
    return x.reason if isinstance(x, Refusal) else ''


@B('assert')
def _assert(cond, msg=None):
    if _truthy(cond):
        return True
    return Refusal('assert' + (': %s' % msg
                             if msg is not None else ''))


@B('json')
def _json(s):
    try:
        return json.loads(s)
    except Exception:
        return Refusal('bad-json')


@B('to_json')
def _tojson(x):
    if isinstance(x, Refusal):
        return json.dumps({'error': x.reason})
    if _has_nonstr_key(x):
        return json.dumps(
            {'error': 'to_json: non-string dict key'})
    return json.dumps(Eval.to_py(x))


@B('type')
def _type(x):
    if isinstance(x, Refusal):
        return 'refusal'
    if x is None:
        return 'null'
    if isinstance(x, bool):
        return 'bool'
    if isinstance(x, int):
        return 'int'
    if isinstance(x, float):
        return 'float'
    if isinstance(x, str):
        return 'str'
    if isinstance(x, list):
        return 'list'
    if isinstance(x, dict):
        return 'dict'
    return 'unknown'


@B('re_search')
def _res(s, pat):
    m = re.search(pat, s)
    return m.start() if m else -1


@B('re_findall')
def _refa(s, pat):
    return re.findall(pat, s)


@B('re_replace')
def _rere(s, pat, rep):
    return re.sub(pat, rep, s)


@B('xor')
def _xor(a, b):
    return int(a) ^ int(b)


@B('band')
def _band(a, b):
    return int(a) & int(b)


@B('bor')
def _bor(a, b):
    return int(a) | int(b)


@B('bnot')
def _bnot(a):
    return ~int(a)


@B('shl')
def _shl(a, b):
    return int(a) << int(b)


@B('shr')
def _shr(a, b):
    return int(a) >> int(b)


# -- program io + json -------------------------------------------------

@B('print')
def _print(*a):
    parts = []
    for v in a:
        if isinstance(v, Refusal):
            return v
        parts.append(v if isinstance(v, str)
                     else json.dumps(Eval.to_py(v), allow_nan=False))
    sys.stdout.write(' '.join(parts) + '\n')
    return None


@B('trace')
def _trace(*args):
    # pass-through probe [organ dev 2026-12-26]:
    # trace(x) or trace(label, x) -> stderr, returns x
    # UNCHANGED. a Refusal arg hits the call gate before
    # dispatch -- cannot trace a refusal; use reason() first.
    if len(args) == 1:
        label, v = 'trace', args[0]
    elif len(args) == 2:
        label, v = args
    else:
        raise Refusal('trace: 1 or 2 args')
    try:
        shown = v if isinstance(v, str) else json.dumps(
            Eval.to_py(v), allow_nan=False, default=str)
    except Exception:
        shown = repr(v)
    sys.stderr.write('[trace] %s = %s\n' % (label, shown))
    return v


@B('json_parse')
def _json_parse(s):
    try:
        return json.loads(_str(s),
                          parse_constant=lambda x: (_ for _ in ()).throw(
                              ValueError('non-finite')))
    except Refusal:
        raise
    except Exception:
        raise Refusal('json_parse: bad')


# -- math [finite-only: every result checked, non-finite -> Refusal] ---

def _finf(x):
    v = float(x)
    if not math.isfinite(v):
        raise Refusal('non-finite')
    return v


def _farg(v, what):
    n = _num(v, what)
    if isinstance(n, Refusal):
        raise n
    return float(n)


@B('sqrt')
def _sqrt(x):
    try:
        return _finf(math.sqrt(_farg(x, 'sqrt')))
    except ValueError:
        raise Refusal('sqrt: domain')


@B('exp')
def _exp(x):
    return _finf(math.exp(_farg(x, 'exp')))


@B('ln')
def _ln(x):
    v = _farg(x, 'ln')
    if v <= 0:
        raise Refusal('ln: domain')
    return _finf(math.log(v))


@B('log10')
def _log10(x):
    v = _farg(x, 'log10')
    if v <= 0:
        raise Refusal('log10: domain')
    return _finf(math.log10(v))


@B('pow')
def _pow(a, b):
    try:
        return _finf(math.pow(_farg(a, 'pow'), _farg(b, 'pow')))
    except (ValueError, OverflowError):
        raise Refusal('pow: domain')


@B('lgamma')
def _lgamma(x):
    try:
        return _finf(math.lgamma(_farg(x, 'lgamma')))
    except (ValueError, OverflowError):
        raise Refusal('lgamma: domain')


@B('gamma')
def _gamma(x):
    try:
        return _finf(math.gamma(_farg(x, 'gamma')))
    except (ValueError, OverflowError):
        raise Refusal('gamma: domain')


@B('is_finite')
def _is_finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


@B('round')
def _roundb(x, d=0):
    try:
        return _finf(round(_farg(x, 'round'), int(d)))
    except (ValueError, OverflowError):
        raise Refusal('round: bad digits')


@B('load')
def _load(path):
    # file -> string. kin programs are local-trust like
    # python -- same power, same responsibility.
    if not isinstance(path, str):
        raise Refusal('load: path must be string')
    try:
        return open(path).read()
    except Exception as ex:
        raise Refusal('load: %s' % ex)


@B('save')
def _save(path, text):
    # string -> file [returns bytes written]. completes the
    # IO pair -- kin organs can now author other kin files.
    if not isinstance(path, str):
        raise Refusal('save: path must be string')
    if not isinstance(text, str):
        raise Refusal('save: text must be string')
    try:
        with open(path, 'w') as f:
            f.write(text)
        return len(text)
    except Exception as ex:
        raise Refusal('save: %s' % ex)


@B('ask')
def _ask(prompt, model=None, n_predict=800):
    # model-call builtin: routes through smart_call.local --
    # the estate's ONE smart-tier hook [budget-guarded,
    # fail-closed, never raises]. kin organs can query the
    # local model; the call is slow+metred, honest cost.
    if not isinstance(prompt, str):
        raise Refusal('ask: prompt must be string')
    try:
        import smart_call
    except Exception:
        raise Refusal('ask: smart_call unavailable')
    kw = {}
    if isinstance(model, str):
        kw['model'] = model
    if isinstance(n_predict, (int, float)):
        kw['n_predict'] = int(n_predict)
    out = smart_call.local(prompt, **kw)
    if out is None:
        raise Refusal('ask: no response [budget/busy/fail-closed]')
    return out


# -- math_engine bridge [2026-12-26, analyst architecture
# ruling: kin = THE organ language; math_engine = its
# engine room/stdlib. all useful non-kin capabilities live
# in math_engine and kin reaches them through core_*
# builtins. kin values ARE python objects, so the bridge
# is nearly free.] ----------------------------------------

_CORE = None


def _core():
    global _CORE
    if _CORE is None:
        import mathcore, share_core
        _CORE = (mathcore, share_core)
    return _CORE


def _kinify(v):
    # numpy/python engine output -> kin-native values:
    # arrays->lists, numpy scalars->python, non-finite->None
    # [kin cannot represent NaN/Inf -- honest mapping]
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return [_kinify(x) for x in v.tolist()]
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
    except Exception:
        pass
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (list, tuple)):
        return [_kinify(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _kinify(x) for k, x in v.items()}
    return v


@B('core_sharpe')
def _csharpe(r, periods=252.0):
    mc, _sc = _core()
    return _kinify(mc.sharpe(list(r), float(periods)))


@B('core_causal_ma')
def _ccma(x, k):
    mc, _sc = _core()
    return _kinify(mc.causal_ma(list(x), int(k)))


@B('core_causal_std')
def _ccstd(x, w=252, min_periods=20):
    mc, _sc = _core()
    return _kinify(mc.causal_std(list(x), int(w), int(min_periods)))


@B('core_zeta_unfold')
def _czeta(gammas):
    mc, _sc = _core()
    return _kinify(mc.zeta_unfold(list(gammas)))


@B('core_gini')
def _cgini(counts):
    _mc, sc = _core()
    return _kinify(sc.gini(dict(counts)))


@B('core_topk_share')
def _ctopk(counts, k):
    _mc, sc = _core()
    return _kinify(sc.topk_share(dict(counts), int(k)))


@B('core_min_k_share')
def _cmink(counts, frac=0.5):
    _mc, sc = _core()
    return _kinify(sc.min_k_for_share(dict(counts), float(frac)))


@B('core_chi2')
def _cchi2(counts, expected=None):
    _mc, sc = _core()
    exp = dict(expected) if isinstance(expected, dict) else None
    return _kinify(list(sc.chi2_uniform_pvalue(dict(counts), exp)))


# -- tier-1 estate absorption [2026-12-26]: pin, ledger IO,
# enumeration, subprocess -- kin organs become ledger
# citizens and can call compiled organs as black boxes. -----

@B('core_sha256')
def _csha(text):
    import hashlib
    if not isinstance(text, str):
        raise Refusal('core_sha256: text must be string')
    return hashlib.sha256(text.encode()).hexdigest()


def _tail_lines(path, n):
    """bounded backward read: last n complete lines of a file,
    seeking from EOF in 64KB chunks -- does NOT slurp the file."""
    lines = []
    n = int(n)
    if n <= 0:
        return []
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        data = b''
        while pos > 0 and len(lines) <= n:
            step = min(65536, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
            parts = data.split(b'\n')
            data = parts[0]
            lines = parts[1:] + lines
        if pos == 0 and data:
            lines = [data] + lines
    if lines and lines[-1] == b'':
        lines = lines[:-1]
    return [l.decode('utf-8', 'replace') for l in lines[-n:]]


@B('core_tail_jsonl')
def _ctailj(path, n):
    if not isinstance(path, str):
        raise Refusal('core_tail_jsonl: path must be string')
    rows, bad = [], 0
    for ln in _tail_lines(path, int(n)):
        try:
            rows.append(json.loads(ln))
        except Exception:
            bad += 1
    return {'rows': rows, 'malformed': bad,
            'returned': len(rows)}


@B('core_read_jsonl')
def _creadj(path):
    # FULL-file jsonl read [verdict_noticer split port
    # 2026-12-27]: scan-class organs need whole
    # history, not a bounded tail. tolerant parse --
    # unparseable lines counted, skipped [mirrors
    # py json.loads-in-try idiom]. dict rows carry
    # _ln = 1-based FILE line number [py scan()
    # parity: enumerate over all lines incl.
    # unparseable; non-dict rows skipped].
    if not isinstance(path, str):
        raise Refusal('core_read_jsonl: path must be string')
    rows, bad = [], 0
    try:
        with open(path, 'r', errors='ignore') as f:
            for idx, ln in enumerate(f, 1):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    bad += 1
                    continue
                if isinstance(r, dict):
                    r['_ln'] = idx
                    rows.append(r)
    except FileNotFoundError:
        return {'rows': [], 'malformed': 0,
                'returned': 0}
    except Exception as ex:
        raise Refusal('core_read_jsonl: %s' % ex)
    return {'rows': rows, 'malformed': bad,
            'returned': len(rows)}


@B('core_read_text')
def _creadt(path):
    # raw text read [verdict_noticer split port]:
    # approved_lanes.txt and other line-config
    # surfaces organs must see. missing -> Refusal
    # [absence of a declared config IS a defect].
    if not isinstance(path, str):
        raise Refusal('core_read_text: path must be string')
    try:
        with open(path, 'r', errors='ignore') as f:
            return f.read()
    except Exception as ex:
        raise Refusal('core_read_text: %s' % ex)


def _count_lines(path):
    """total line count via streamed chunks --
    engine-side, no retention. lines = '\\n'
    count +1 when file lacks trailing newline."""
    n = 0
    tail = b''
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 23)
            if not chunk:
                break
            n += chunk.count(b'\n')
            tail = (tail + chunk)[-1:]
    if tail and tail != b'\n':
        n += 1
    return n


@B('core_tail_tagged')
def _cttag(path, n):
    # bounded backward read WITH absolute line
    # numbers [verdict_noticer bounded-memory
    # port 2026-12-27]: last n lines parsed
    # tolerant, dict rows carry _ln = 1-based
    # FILE line [py scan() src-pointer parity].
    # total_lines counted engine-side streamed.
    if not isinstance(path, str):
        raise Refusal('core_tail_tagged: path must be string')
    n = int(n)
    if n <= 0:
        return {'rows': [], 'malformed': 0,
                'returned': 0, 'total_lines': 0}
    try:
        total = _count_lines(path)
        lines = _tail_lines(path, n)
    except FileNotFoundError:
        return {'rows': [], 'malformed': 0,
                'returned': 0, 'total_lines': 0}
    except Exception as ex:
        raise Refusal('core_tail_tagged: %s' % ex)
    # _tail_lines returns last n lines; when the
    # file's tail had a trailing empty it strips
    # it, so align: first returned line number =
    # total - len(lines) + 1.
    base = total - len(lines) + 1
    rows, bad = [], 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        try:
            r = json.loads(s)
        except Exception:
            bad += 1
            continue
        if isinstance(r, dict):
            r['_ln'] = base + i
            rows.append(r)
    return {'rows': rows, 'malformed': bad,
            'returned': len(rows),
            'total_lines': total}


@B('core_verdict_counts')
def _cvc(path):
    # verdict histogram WITHOUT row retention
    # [verdict_noticer bounded-memory repair
    # 2026-12-27]: scan-class organs need the
    # full-history verdict distribution as a
    # PRIOR, not the rows. engine-side Counter,
    # tolerant parse. keys mirror py
    # str(r.get('verdict','NO-VERDICT')) --
    # missing -> 'NO-VERDICT', null -> 'None'.
    if not isinstance(path, str):
        raise Refusal('core_verdict_counts: path must be string')
    counts = {}
    total = malformed = 0
    try:
        with open(path, 'r', errors='ignore') as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    malformed += 1
                    continue
                if not isinstance(r, dict):
                    continue
                v = r.get('verdict', 'NO-VERDICT')
                if v is None:
                    v = 'None'
                else:
                    v = str(v)
                counts[v] = counts.get(v, 0) + 1
                total += 1
    except FileNotFoundError:
        return {'counts': {}, 'total': 0,
                'malformed': 0}
    except Exception as ex:
        raise Refusal('core_verdict_counts: %s' % ex)
    return {'counts': counts, 'total': total,
            'malformed': malformed}


@B('core_now')
def _cnow():
    # wall clock for ledger rows -- kin organs emitting via
    # core_emit_row need t [REQUIRED_ROW_KEYS]; no bare
    # clock builtin exists by design, the core_ prefix keeps
    # the edge inspectable.
    import time as _t
    return _t.time()


@B('core_emit_row')
def _cemit(path, row):
    if not isinstance(path, str) or not isinstance(row, dict):
        raise Refusal('core_emit_row: need (path:str, row:dict)')
    if _has_nonstr_key(row):
        raise Refusal('core_emit_row: non-string '
                      'dict key in row')
    _mc, _sc = _core()
    try:
        _mc.emit_row(path, dict(row))
    except Exception as ex:
        raise Refusal('core_emit_row: %s' % ex)
    return True


@B('core_append_jsonl')
def _cappendj(path, obj):
    # raw JSONL append WITHOUT the emit_row schema gate
    # -- for organs whose ledger contract predates
    # REQUIRED_ROW_KEYS [plan_forge kin port 2026-12-27].
    # named edge; same power as open(path,'a').write.
    if not isinstance(path, str):
        raise Refusal('core_append_jsonl: path must be string')
    if _has_nonstr_key(obj):
        raise Refusal('core_append_jsonl: non-string '
                      'dict key')
    try:
        with open(path, 'a') as f:
            f.write(json.dumps(Eval.to_py(obj)) + '\n')
        return True
    except Exception as ex:
        raise Refusal('core_append_jsonl: %s' % ex)


# -- dedupe bridges [pattern-16, 2026-12-27] -------------------
# mirrors dedupe.py / dedupe_emit.py with two honest deltas:
#   1. explicit code_path -- kin organs hash their .kin
#      source, not a .py stub [a shim edit must not
#      invalidate; an organ edit must]
#   2. explicit state key -- shadow lanes dedupe under
#      their own *_kin name, never sharing namespace or
#      code-hash basis with the python primary.
# state file .dedupe_state.json is SHARED with python --
# keys are disjoint by construction.

def _dedupe_key(key, code_path, inputs):
    import hashlib as _hl
    try:
        src = open(code_path, 'rb').read()
    except Exception:
        src = b''
    canon = json.dumps(inputs, sort_keys=True, default=str)
    return _hl.sha256(src + canon.encode()).hexdigest()


def _dedupe_keys_of(ent):
    if ent is None:
        return []
    return ent if isinstance(ent, list) else [ent]


def _dedupe_load():
    try:
        return json.load(open('.dedupe_state.json'))
    except Exception:
        return {}


_DEDUP_VOL = ('t', 'elapsed', 'age_h', 'stored_at',
             'persist_n', 'repeat')
_DEDUP_FAIL = ('FAIL', 'EXCEPTION', 'SKIP', 'error',
              'refused')


@B('core_dedupe_already')
def _cdedup(key, code_path, inputs):
    if not isinstance(key, str) or \
            not isinstance(code_path, str):
        raise Refusal('core_dedupe_already: need '
                      '(key:str, code_path:str, inputs)')
    st = _dedupe_load()
    return _dedupe_key(key, code_path, inputs) in \
        _dedupe_keys_of(st.get(key))


@B('core_dedupe_record')
def _cdeduprec(key, code_path, inputs):
    if not isinstance(key, str) or \
            not isinstance(code_path, str):
        raise Refusal('core_dedupe_record: need '
                      '(key:str, code_path:str, inputs)')
    st = _dedupe_load()
    keys = _dedupe_keys_of(st.get(key))
    k = _dedupe_key(key, code_path, inputs)
    if k not in keys:
        keys.append(k)
    st[key] = keys[-30:]
    json.dump(st, open('.dedupe_state.json', 'w'))
    return True


@B('core_dedupe_emit')
def _cdedupemit(key, ledger, row, note, code_path):
    # emit_or_heartbeat with explicit key + code path.
    # returns 'heartbeat' | 'emitted'. failure-class
    # verdicts never collapse [P25]; volatile fields
    # stripped before the content hash.
    if not isinstance(key, str) or \
            not isinstance(ledger, str) or \
            not isinstance(code_path, str) or \
            not isinstance(row, dict):
        raise Refusal('core_dedupe_emit: need '
                      '(key:str, ledger:str, row:dict,'
                      ' note:str?, code_path:str)')
    import time as _t
    _mc, _sc = _core()
    v = str(row.get('verdict', ''))
    if any(f in v for f in _DEDUP_FAIL):
        _mc.emit_row(ledger, dict(row))
        return 'emitted'
    dk = {k: val for k, val in row.items()
          if k not in _DEDUP_VOL}
    if _cdedup(key, code_path, {'row': dk}):
        _mc.emit_row(ledger, dict(
            t=_t.time(), verdict='heartbeat-no-change',
            note=note if note is not None else
                 'identical measurement '
                 '[pattern-16 dedupe]',
            index=row.get('index')))
        return 'heartbeat'
    _mc.emit_row(ledger, row)
    _cdeduprec(key, code_path, {'row': dk})
    return 'emitted'


@B('core_ledger_cost')
def _cledgercost(path, tail_n, sample_n):
    # per-ledger consumer-cost measurement [scan_cost
    # edge, 2026-12-27]: raw file facts kin cannot
    # compute -- {bytes, rows, tail_bytes, parse_ms}.
    # tail_bytes = bytes occupied by last tail_n lines
    # [what a bounded consumer pays per pass];
    # parse_ms = ms to json.loads the last sample_n
    # lines [sampled]. measurement is engine-room
    # data; thresholds/flags stay in kin.
    if not isinstance(path, str):
        raise Refusal('core_ledger_cost: path must be '
                      'string')
    import os as _os, time as _t
    try:
        size = _os.path.getsize(path)
    except OSError:
        raise Refusal('core_ledger_cost: missing %s'
                      % path)
    rows = 0
    try:
        with open(path, 'rb') as f:
            rows = sum(1 for _ in f)
    except Exception:
        pass
    tb = 0
    try:
        with open(path, 'rb') as f:
            data = f.read()
        lines = data.split(b'\n')
        if lines and lines[-1] == b'':
            lines = lines[:-1]
        tail = lines[-int(tail_n):] \
            if len(lines) > int(tail_n) else lines
        tb = sum(len(x) + 1 for x in tail)
    except Exception:
        pass
    pm = None
    try:
        with open(path, 'rb') as f:
            if size > 4_000_000:
                f.seek(size - 4_000_000)
                f.readline()
            lines = f.read().decode('utf-8',
                                    'replace').splitlines()
        sample = lines[-int(sample_n):]
        t0 = _t.time()
        for ln in sample:
            try:
                json.loads(ln)
            except Exception:
                pass
        pm = (_t.time() - t0) * 1000.0
    except Exception:
        pm = None
    return {'bytes': size, 'rows': rows,
            'tail_bytes': tb, 'parse_ms': pm}


@B('core_count_substr')
def _csubstr(path, needle):
    # literal occurrence count of needle in a text
    # file [goal_deck law-yield metric edge,
    # 2026-12-27]. engine-room data reduction;
    # missing file -> Refusal.
    if not isinstance(path, str) or \
            not isinstance(needle, str):
        raise Refusal('core_count_substr: need '
                      '(path:str, needle:str)')
    try:
        return open(path, errors='replace').read()\
            .count(needle)
    except Exception as ex:
        raise Refusal('core_count_substr: %s' % ex)


@B('core_ledger_fresh')
def _cfresh(path, max_age_h=96.0):
    # mtime-freshness gate identical to
    # lane_registry.ledger_fresh [goal_deck
    # trap-load edge]: True iff file exists and
    # age <= max_age_h hours; missing -> False
    # [stale data is cannot-measure, not
    # evidence].
    if not isinstance(path, str):
        raise Refusal('core_ledger_fresh: path must '
                      'be string')
    import os as _os, time as _t
    try:
        age = (_t.time() - _os.path.getmtime(path))\
            / 3600.0
    except OSError:
        return False
    return age <= float(max_age_h)


@B('core_pinned_version')
def _cpin():
    # currently pinned kernel stamp -- identical
    # formula to ledger._core_version: 'mc-' +
    # sha256(mathcore.py bytes)[:12]; 'mc-unknown'
    # fallback [provenance_dag kin port 2026-12-27]
    try:
        mc, _sc = _core()
        src = open(mc.__file__, 'rb').read()
        import hashlib as _hl
        return 'mc-' + _hl.sha256(src).hexdigest()[:12]
    except Exception:
        return 'mc-unknown'


@B('core_scan_named_verdicts')
def _cnamed():
    # engine-room data reduction for the register_disagree
    # kin port [Wave A conversion 2026-12-26]: IO + json
    # parse + name/verdict field extraction ONLY -- no
    # classification or conflict logic (kin owns _cls +
    # disjointness). full-file scan is engine work; the
    # 943MB estate tail-read pattern does not fit a
    # tree-walker. returns {name: [[register, verdict]]}
    # preserving per-ledger row order.
    import glob as _g
    out = {}
    for path in sorted(_g.glob('*_rows.jsonl')):
        reg = path[:-len('_rows.jsonl')]
        if reg == 'register_disagree':
            continue
        try:
            with open(path, encoding='utf-8',
                      errors='replace') as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    n = r.get('name')
                    v = r.get('verdict')
                    if n and v:
                        out.setdefault(str(n), []).append(
                            [reg, str(v)])
        except OSError:
            continue
    return out


@B('core_window_verdicts')
def _cwinver(path, cutoff):
    # engine-room data reduction for the yield_monitor kin
    # port [Wave A conversion 2026-12-26]: IO + json parse +
    # window slice + verdict HISTOGRAM -- mechanical only.
    # kin owns _housekeeping classification and all counts;
    # the histogram preserves per-tag multiplicity so kin
    # can re-derive yield/call/housekeeping exactly.
    # mirrors yield_monitor._ledger_stats window semantics:
    # backward t-scan for window start, parse-failure =
    # boundary, saw_t flag, tail200 verdict strings for
    # the no-t approximation path.
    if not isinstance(path, str):
        raise Refusal('core_window_verdicts: path must be string')
    try:
        with open(path, encoding='utf-8',
                  errors='ignore') as fh:
            lines = fh.readlines()
    except Exception:
        return {'hist': {}, 'rows': 0, 'saw_t': False,
                'xport_fail': 0, 'window_lines': 0,
                'tail200': []}
    start = 0
    for i in range(len(lines) - 1, -1, -1):
        try:
            if float(json.loads(lines[i]).get('t') or 0) \
                    < float(cutoff):
                start = i + 1
                break
        except Exception:
            start = i + 1
            break
    window = lines[start:]
    hist = {}
    rows = 0
    saw_t = False
    xport = 0
    for ln in window:
        try:
            r = json.loads(ln)
        except Exception:
            continue
        rows += 1
        if r.get('t'):
            saw_t = True
        v = str(r.get('verdict') or '')
        hist[v] = hist.get(v, 0) + 1
        if r.get('raw_ok') is False or r.get('saw_ok') is False:
            xport += 1
    tail200 = []
    if not saw_t and window:
        for ln in window[-200:]:
            if not ln.strip().startswith('{'):
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            tail200.append(str(r.get('verdict') or ''))
    return {'hist': hist, 'rows': rows, 'saw_t': saw_t,
            'xport_fail': xport, 'window_lines': len(window),
            'tail200': tail200}


@B('core_entrypoint_map')
def _centry(lanes):
    # engine-room AST analysis for the yield_monitor kin
    # port: does lane.py execute when run as a script?
    # mirrors _has_entrypoint -- any top-level node that is
    # not import/def/class/assign/docstring counts.
    # returns {lane: bool}; unparseable/missing -> False.
    if not isinstance(lanes, list):
        raise Refusal('core_entrypoint_map: need list')
    import ast as _ast
    out = {}
    for lane in lanes:
        lane = str(lane)
        try:
            src = open(os.path.join(os.getcwd(),
                                    lane + '.py'),
                       errors='ignore').read()
            tree = _ast.parse(src)
        except Exception:
            out[lane] = False
            continue
        ok = False
        for node in tree.body:
            if isinstance(node, (_ast.Import, _ast.ImportFrom,
                                 _ast.FunctionDef,
                                 _ast.AsyncFunctionDef,
                                 _ast.ClassDef, _ast.Assign,
                                 _ast.AnnAssign, _ast.AugAssign)):
                continue
            if isinstance(node, _ast.Expr) and isinstance(
                    node.value, _ast.Constant) and isinstance(
                    node.value.value, str):
                continue
            ok = True
            break
        out[lane] = ok
    return out


@B('core_lane_ledgers')
def _clanedgers(lanes):
    # engine-room registry resolution for the
    # yield_monitor kin port: lane_registry.ledger_for
    # per lane [AST-declared primary ledger else
    # {lane}_rows.jsonl convention]. returns
    # {lane: ledger_filename}; resolution failure falls
    # back to the convention, same as python.
    if not isinstance(lanes, list):
        raise Refusal('core_lane_ledgers: need list')
    try:
        import lane_registry as _lr
    except Exception:
        _lr = None
    out = {}
    for lane in lanes:
        lane = str(lane)
        led = None
        if _lr is not None:
            try:
                led = _lr.ledger_for(lane, os.getcwd())
            except Exception:
                led = None
        out[lane] = led if isinstance(led, str) and led \
            else lane + '_rows.jsonl'
    return out


@B('core_listdir')
def _clistdir(path):
    if not isinstance(path, str):
        raise Refusal('core_listdir: path must be string')
    try:
        return sorted(os.listdir(path))
    except Exception as ex:
        raise Refusal('core_listdir: %s' % ex)


@B('core_npz_params')
def _cnpz(path):
    # specimen .npz -> plain params {drv:[gam,F,w], gv:[...]}
    # DATA ONLY per bridge rule [kin x physics P2 2026-12-26]:
    # the organ judges regimes; numpy stays engine room.
    if not isinstance(path, str):
        raise Refusal('core_npz_params: path must be string')
    try:
        import numpy as _np
        z = _np.load(path)
        out = {}
        for k in z.files:
            a = z[k]
            out[k] = ([float(x) for x in a.flat]
                      if a.size <= 64 else 'oversize')
        return out
    except Exception as ex:
        raise Refusal('core_npz_params: %s' % ex)


@B('core_glob')
def _cglob(pattern):
    if not isinstance(pattern, str):
        raise Refusal('core_glob: pattern must be string')
    try:
        import glob as _g
        return sorted(_g.glob(pattern))
    except Exception as ex:
        raise Refusal('core_glob: %s' % ex)


@B('core_walk')
def _cwalk(path):
    # recursive file census with sizes+mtimes -- engine-room
    # data reduction for organs that measure directory trees
    # [tool_census kin port 2026-12-27; mtime appended
    # 2026-12-27 for dark_scan_kin staging-age axis --
    # f[2] additive, f[0]/f[1] unchanged].
    # returns [[relpath, size_bytes, mtime_epoch], ...]
    # sorted; missing dir -> [] not Refusal [absence is
    # data, not fault].
    if not isinstance(path, str):
        raise Refusal('core_walk: path must be string')
    import os as _os
    out = []
    try:
        for root, _dirs, files in _os.walk(path):
            for fn in files:
                fp = _os.path.join(root, fn)
                try:
                    out.append(
                        [_os.path.relpath(fp, path),
                         _os.path.getsize(fp),
                         _os.path.getmtime(fp)])
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(out)


@B('core_imports_of')
def _cimports(src):
    # python-source -> sorted top-level module names via
    # ast.parse [dark_scan_kin 2026-12-27 -- faithful port
    # of dark_scan._imports_of; unparseable source -> []
    # matching python's silent-set() on SyntaxError].
    if not isinstance(src, str):
        raise Refusal('core_imports_of: src must be string')
    import ast as _ast
    try:
        tree = _ast.parse(src)
    except SyntaxError:
        return []
    except Exception:
        return []
    mods = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for a in node.names:
                mods.add(a.name.split('.')[0])
        elif isinstance(node, _ast.ImportFrom) and node.module:
            mods.add(node.module.split('.')[0])
    return sorted(mods)


@B('core_makedirs')
def _cmakedirs(path):
    # directory creation for organs that stage proposal
    # bundles [plan_forge kin port 2026-12-27]. save()
    # cannot mkdir by design; this is the named edge.
    if not isinstance(path, str):
        raise Refusal('core_makedirs: path must be string')
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as ex:
        raise Refusal('core_makedirs: %s' % ex)


@B('core_run')
def _crun(binpath, input_text='', timeout=30, argv=None):
    # subprocess black-box call: compiled organs [rust etc]
    # reachable from kin via math_engine. list-form argv -- no
    # shell. local-trust language, same power as python.
    # argv [2026-12-26]: optional extra args -- lets organs
    # drive `kin abi impl.kin` for self-testing [kin_stupid].
    if not isinstance(binpath, str):
        raise Refusal('core_run: bin must be string')
    extra = []
    if argv is not None:
        if not isinstance(argv, list):
            raise Refusal('core_run: argv must be list')
        extra = [str(a) for a in argv]
    try:
        cp = subprocess.run(
            [binpath] + extra, input=str(input_text),
            capture_output=True, text=True,
            timeout=float(timeout))
        return {'rc': cp.returncode, 'out': cp.stdout,
                'err': cp.stderr[-500:]}
    except subprocess.TimeoutExpired:
        raise Refusal('core_run: timeout')
    except Exception as ex:
        raise Refusal('core_run: %s' % ex)


@B('core_kin_check')
def _ckin(path):
    # in-process parse+lint of a .kin file -- engine-room bridge
    # for organs that gate kin candidates [kin_mutagen 2026-12-26].
    # NO exec: zero hang surface, safe to call per-mutant.
    # returns {fns, problems, warnings, ok} or Refusal.
    if not isinstance(path, str):
        raise Refusal('core_kin_check: path must be string')
    try:
        problems, warnings = _lint(path)
        fns = len(load_program(path)[0])
    except Refusal as r:
        return r
    except Exception as ex:
        raise Refusal('core_kin_check: %s' % ex)
    return {'fns': fns, 'problems': len(problems),
            'warnings': len(warnings),
            'ok': len(problems) == 0}


@B('core_estate_modules')
def _cestate():
    # engine-room estate module census for organ ports
    # [vitals_lane kin conversion 2026-12-27]: resolves the
    # MECHANICAL layer -- approved lane names, retired names,
    # suite MEMBERS expansion, lane_registry source files,
    # declared ledgers, and the *.py -> _rows.jsonl writer
    # map. DATA ONLY: organs own all set-logic/judgment.
    out = {'approved': [], 'retired': [], 'suite_members': {},
           'sources': {}, 'declared': {}, 'writers': {}}
    try:
        out['approved'] = [l.strip()
                           for l in open('approved_lanes.txt')
                           if l.strip() and not l.startswith('#')]
    except Exception:
        pass
    try:
        for l in open('retired_lanes.txt'):
            t = l.split('#')[0].strip()
            if t:
                out['retired'].append(t.split()[0])
    except Exception:
        pass
    import re as _re
    for n in out['approved']:
        if not n.startswith('suite_'):
            continue
        try:
            m = _re.search(r'MEMBERS\s*=\s*\[([^\]]*)\]',
                           open(n + '.py').read())
            if m:
                out['suite_members'][n] = _re.findall(
                    r"['\"]([\w.]+)['\"]", m.group(1))
        except Exception:
            pass
    try:
        import lane_registry as _lr
    except Exception:
        _lr = None
    if _lr is not None:
        for lane in out['approved']:
            try:
                srcs = _lr.source_for(lane, os.getcwd()) or []
                out['sources'][lane] = list(srcs)
                for s in srcs:
                    stem = s[:-3] if s.endswith('.py') else s
                    try:
                        led = _lr.declared_ledgers(
                            stem, os.getcwd()) or []
                    except Exception:
                        led = []
                    if led:
                        out['declared'][stem] = list(led)
            except Exception:
                pass
    wm = {}
    try:
        # os.listdir order == glob.glob('*.py') order --
        # vitals_lane parity needs UNSORTED iteration
        # [sorted() changed writers[:3] truncation]
        for p in os.listdir('.'):
            if not p.endswith('.py'):
                continue
            try:
                src = open(p, errors='ignore').read()
            except Exception:
                continue
            for m in _re.finditer(
                    r"['\"]([a-zA-Z0-9_]+)_rows\.jsonl['\"]",
                    src):
                wm.setdefault(m.group(1), []).append(p)
    except Exception:
        pass
    out['writers'] = wm
    return out


@B('core_lane_profile')
def _claneprof(lane):
    # AST lane profile for overlap_census_kin
    # [2026-12-27]: delegates to overlap_census.
    # lane_profile VERBATIM [one module owns the
    # AST walk -- never re-AST kin-side], sets ->
    # sorted lists for kin. returns prof dict or
    # {'unmapped': reason}; lane_registry +
    # declared_ledgers stay engine-room.
    if not isinstance(lane, str):
        raise Refusal('core_lane_profile: lane must '
                      'be string')
    try:
        import overlap_census as _oc
        p = _oc.lane_profile(lane)
    except Refusal as r:
        return r
    except Exception as ex:
        raise Refusal('core_lane_profile: %s' % ex)
    if p is None:
        return None
    out = {'lane': p.get('lane'), 'path': p.get('path')}
    if p.get('unmapped'):
        out['unmapped'] = p['unmapped']
        return out
    for k in ('ledgers', 'reads', 'kernel_calls',
              'inputs', 'defs', 'imports'):
        out[k] = sorted(p.get(k) or [])
    return out


@B('core_specimen_reverify')
def _cspec(path):
    # antipattern_audit_kin port [2026-12-27]:
    # re-measure one specimen's lyapunov via
    # specimen_probe [engine-room: numpy .npy
    # load + cubic2d dynamics stay python; kin
    # owns the divergence judgment]. returns
    # {'lyapunov': v} or None [wrong shape /
    # uncomputable / probe failure all -> None,
    # matching the py audit's silent-skip].
    if not isinstance(path, str):
        raise Refusal('core_specimen_reverify: '
                      'path must be string')
    try:
        import numpy as np
        from specimen_probe import (cubic2d,
                                    specimen_invariants)
        c = np.load(path)
        if len(c) != 20:
            return None
        f = cubic2d(c)
        r = specimen_invariants(f, 0)
        if r is None:
            return None
        return {'lyapunov': r.get('lyapunov')}
    except Exception:
        return None


@B('core_tautology_scan')
def _ctaut():
    # tautology_screen_kin port [2026-12-27]: the whole
    # per-dataset lstsq/corrcoef/span battery stays
    # engine-room [numpy on up to 100k-row panels --
    # pure kin cannot carry it]; kin owns the verdict
    # ladder, row contract, and emit. returns
    # {ds: {laws, redundancy, increments}} with pred
    # vectors and verdicts stripped engine-side.
    try:
        import tautology_screen as _ts
        return _kinify(_ts.scan_all())
    except Exception as ex:
        raise Refusal('core_tautology_scan: %s' % ex)


@B('core_learned_io_owners')
def _clio():
    # learned_io.OWNERS keys -> sorted state-file
    # list [state_audit_kin port 2026-12-27]:
    # single-writer contract membership is
    # engine-room data; the atomic-ok judgment
    # stays in kin.
    try:
        import learned_io as _lio
        return sorted(_lio.OWNERS.keys())
    except Exception as ex:
        raise Refusal('core_learned_io_owners: %s'
                      % ex)


@B('core_cache_shape')
def _ccshape(writer):
    # playbook_stucklane.cache_shape bridge: AST cache-vs-
    # recompute evidence for a writer file. returns the
    # evidence dict or {} on any failure [vitals_lane port].
    if not isinstance(writer, str):
        raise Refusal('core_cache_shape: writer must be string')
    try:
        import playbook_stucklane as _ps
        r = _ps.cache_shape(writer)
        return r if isinstance(r, dict) else {}
    except Exception:
        return {}


@B('core_declared_ledgers')
def _cdledgers(mods):
    # estate_graph_kin port [2026-12-27]: batch
    # lane_registry.declared_ledgers per module --
    # every .jsonl write target declared in
    # {mod}.py [AST walk stays engine-room].
    # returns {mod: [ledgers]}; [] on
    # missing/parse-fail, same as python.
    if not isinstance(mods, list):
        raise Refusal('core_declared_ledgers: '
                      'need list of module names')
    try:
        import lane_registry as _lr
    except Exception as ex:
        raise Refusal('core_declared_ledgers: %s' % ex)
    out = {}
    for m in mods:
        m = str(m)
        try:
            out[m] = [str(x) for x in
                      _lr.declared_ledgers(m)]
        except Exception:
            out[m] = []
    return out


@B('core_fdr_assert_pat')
def _cfdrpat():
    # fdr_monitor.ASSERT_RE -> pattern string with
    # inline (?i) when the compiled flag is set
    # [estate_graph_kin: reachability judgment
    # stays kin-side via re_search; the pattern
    # itself is engine-room data].
    try:
        import fdr_monitor as _f
        import re as _re
        p = _f.ASSERT_RE.pattern
        if _f.ASSERT_RE.flags & _re.I:
            p = '(?i)' + p
        return p
    except Exception as ex:
        raise Refusal('core_fdr_assert_pat: %s' % ex)


@B('core_verdict_vocab')
def _cvv():
    # verdict_noticer.CORRECTION_CLASSES +
    # DEVIATION_VOCAB -> lists [estate_graph_kin:
    # consumer-reachability vocab is engine-room
    # data; the reachability judgment stays kin].
    try:
        import verdict_noticer as _vn
        return {'correction':
                [str(x) for x in _vn.CORRECTION_CLASSES],
                'deviation':
                [str(x) for x in _vn.DEVIATION_VOCAB]}
    except Exception as ex:
        raise Refusal('core_verdict_vocab: %s' % ex)


@B('core_parse_t')
def _cparset(v):
    # ledger.parse_t verbatim -- tolerant row-time
    # parser [epoch float | ISO string | 0.0].
    try:
        import ledger as _lg
        return _lg.parse_t(v)
    except Exception as ex:
        raise Refusal('core_parse_t: %s' % ex)


@B('core_config_null')
def _ccnull(reader_targets, led_list, reps):
    # estate_graph config-model null verbatim:
    # stubs = sum of targeted-reader counts;
    # each rep every stub picks a target
    # uniformly [rng seeded 20261221 like py];
    # returns raw per-rep {zero_in, max_in}
    # value lists -- mean/sd/z stay kin-side.
    if not isinstance(reader_targets, list) or \
            not isinstance(led_list, list):
        raise Refusal('core_config_null: need '
                      '(reader_targets:list, '
                      'led_list:list, reps:int)')
    try:
        import random as _r
        from collections import Counter as _C
        rng = _r.Random(20261221)
        stubs = []
        for item in reader_targets:
            k = item[1] if isinstance(item, (list, tuple)) \
                else 0
            stubs.extend([None] * int(k))
        zero_in, max_in = [], []
        for _ in range(int(reps)):
            deg = _C(rng.choice(led_list) for _ in stubs)
            vals = [deg[l] for l in led_list]
            zero_in.append(sum(1 for x in vals if x == 0))
            max_in.append(max(vals) if vals else 0)
        return {'zero_in': zero_in, 'max_in': max_in}
    except Exception as ex:
        raise Refusal('core_config_null: %s' % ex)


@B('core_mtime')
def _cmtime(path):
    # os.path.getmtime -> epoch float; missing -> 0.0
    # [estate_graph_kin freshness fallback].
    if not isinstance(path, str):
        raise Refusal('core_mtime: path must be string')
    try:
        return float(os.path.getmtime(path))
    except Exception:
        return 0.0


@B('core_epoch')
def _cep(x):
    # ledger timestamp -> epoch float. numeric passthrough;
    # ISO '%Y-%m-%d %H:%M:%S' strings parsed; anything else
    # -> 0.0 [mirrors vitals_lane._epoch fallback].
    if isinstance(x, bool):
        return 0.0
    if isinstance(x, (int, float)):
        return float(x)
    try:
        import datetime as _dt
        return _dt.datetime.strptime(
            str(x)[:19], '%Y-%m-%d %H:%M:%S').timestamp()
    except Exception:
        return 0.0


# ------------------------------------------------------------------
# runner
# ------------------------------------------------------------------

_USE_RE = re.compile(r'^\s*use\s+"([^"]+)"\s*;?\s*$')


def load_program(path, _stack=None):
    """load a .kin program. `use "lib.kin";` directives at the
    top of file [before any code] import fn libraries:
    resolved file-dir-relative then cwd-relative, merged
    FLAT into the namespace, collisions Refuse loudly.
    imported top-level stmts do NOT execute [fn libs are
    pure definitions]. circular imports Refuse."""
    src = open(path).read()
    lines = src.split('\n')
    base = os.path.dirname(os.path.abspath(path))
    if _stack is None:
        _stack = []
    stack = _stack + [os.path.abspath(path)]

    fns, i = [], 0
    # leading directive block: blanks, comments, use-lines
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s == '' or s.startswith('#'):
            i += 1
            continue
        m = _USE_RE.match(ln)
        if not m:
            break
        rel = m.group(1)
        cands = [os.path.join(base, rel), rel]
        tgt = next((c for c in cands if os.path.exists(c)),
                   cands[0])
        atgt = os.path.abspath(tgt)
        if atgt in stack:
            raise Refusal('use: circular import %s' % rel)
        if not os.path.exists(tgt):
            raise Refusal('use: not found %s' % rel)
        sub_fns, _sub_lets = load_program(tgt, stack)
        have = {f['name'] for f in fns}
        for f in sub_fns:
            if f['name'] in have:
                raise Refusal('use: name collision %s'
                              % f['name'])
            fns.append(f)
            have.add(f['name'])
        i += 1
    local_fns, lets = parse('\n'.join(lines[i:]))
    have = {f['name'] for f in fns}
    for f in local_fns:
        if f['name'] in have:
            raise Refusal('name collision: %s' % f['name'])
        fns.append(f)
    return fns, lets


def run_file(path, text):
    fns, lets = load_program(path)
    ev = Eval(fns)
    top = ev.run_top(lets)
    if isinstance(top, Refusal):
        return top
    f = ev.fns.get('kernel')
    if f is None:
        return Refusal('no kernel() defined')
    try:
        return ev.call('kernel', [('str', text)], ev.g)
    except _Return as r:
        return r.v


def _emit_out(name, value):
    print('OUT %s %s' % (name, json.dumps(Eval.to_py(value), allow_nan=False)))


# builtins that can return Refusal on plausible bad DATA
# (not just programmer type errors) -- the P1/P3 shape:
# unguarded use means refusals propagate uninspected.
FALLIBLE = frozenset('''
float int num ord chr utf8
sqrt exp ln log10 pow lgamma gamma round floor ceil abs
min max sum json json_parse load save ask
slice contains find starts ends
re_search re_findall re_replace
'''.split())

# statement-idiomatic calls whose result is MEANT to be
# discarded [mutations + output] -- exempt from the
# discarded-result warning. push/pop/set/del refuse only
# on programmer type-errors, which batteries catch.
DISCARD_OK = frozenset(
    {'print', 'trace', 'push', 'pop', 'set', 'del', 'assert'})


def _lint(path):
    """parse + static checks. returns (problems, warnings).
    problems = errors [undefined call/var]; warnings =
    soft flags [discarded call results, fallible calls
    never inspected -- the corruption-laundering shape]."""
    fns, top = load_program(path)
    fn_names = {f['name'] for f in fns}
    callables = fn_names | set(BUILTINS)
    problems, warnings = [], []

    def bound_names(stmts, acc):
        """all names a stmt list can bind: let targets, for vars.
        kin env is shared per-fn so nested blocks count."""
        for s in stmts:
            if s[0] == 'let':
                acc.add(s[1])
            elif s[0] == 'assign':
                acc.add(s[1])
            elif s[0] in ('cassign', 'iassign',
                          'icassign'):
                acc.add(s[1])
            elif s[0] == 'if':
                bound_names(s[2], acc)
                bound_names(s[3] or [], acc)
            elif s[0] == 'for':
                acc.add(s[1])
                bound_names(s[3], acc)
            elif s[0] == 'while':
                bound_names(s[3], acc)
        return acc

    def calls_in(e, acc):
        k = e[0]
        if k == 'call':
            acc.append(e[1])
            for a in e[2]:
                calls_in(a, acc)
        elif k == 'bin':
            calls_in(e[2], acc); calls_in(e[3], acc)
        elif k == 'tern':
            for ch in e[1:]:
                calls_in(ch, acc)
        elif k in ('neg', 'not', 'idx'):
            for ch in e[1:]:
                calls_in(ch, acc)
        elif k == 'slice':
            for ch in e[1:]:
                if isinstance(ch, tuple):
                    calls_in(ch, acc)
        elif k == 'list':
            for x in e[1]:
                calls_in(x, acc)
        elif k == 'dict':
            for _, x in e[1]:
                calls_in(x, acc)
        elif k == 'interp':
            for p in e[1]:
                if p[0] == 'expr':
                    calls_in(p[1], acc)
        elif k == 'mcall':
            acc.append(e[2])
            calls_in(e[1], acc)
            for a in e[3]:
                calls_in(a, acc)
        return acc

    def inspect_calls(stmts):
        acc = []
        def rec(s):
            if s[0] in ('let', 'assign'):
                acc.extend(calls_in(s[2], []))
            elif s[0] == 'cassign':
                acc.extend(calls_in(s[3], []))
            elif s[0] == 'iassign':
                for x in s[2]:
                    acc.extend(calls_in(x, []))
                acc.extend(calls_in(s[3], []))
            elif s[0] == 'icassign':
                for x in s[2]:
                    acc.extend(calls_in(x, []))
                acc.extend(calls_in(s[4], []))
            elif s[0] == 'expr':
                acc.extend(calls_in(s[1], []))
            elif s[0] == 'return':
                acc.extend(calls_in(s[1], []))
            elif s[0] == 'if':
                acc.extend(calls_in(s[1], []))
                for x in s[2] + (s[3] or []):
                    rec(x)
            elif s[0] == 'for':
                acc.extend(calls_in(s[2], []))
                for x in s[3]:
                    rec(x)
            elif s[0] == 'while':
                acc.extend(calls_in(s[1], []))
                acc.extend(calls_in(s[2], []))
                for x in s[3]:
                    rec(x)
        for s in stmts:
            rec(s)
        return acc

    def walk_expr(e, scope):
        k = e[0]
        if k == 'call':
            if e[1] not in callables:
                if e[1] in scope:
                    # first-class fn value call [kin v1]:
                    # let-bound var holding a _KinFn or
                    # builtin callable -- legal, but flag
                    # it: the callee isn't statically
                    # known to be a fn
                    warnings.append(
                        'dynamic call via value: %s' % e[1])
                else:
                    problems.append(
                        'call to undefined: %s' % e[1])
            for a in e[2]:
                walk_expr(a, scope)
        elif k == 'callv':
            walk_expr(e[1], scope)
            for a in e[2]:
                walk_expr(a, scope)
        elif k == 'var':
            if e[1] not in scope and e[1] not in BUILTINS \
                    and e[1] not in fn_names:
                problems.append('read of undefined: %s' % e[1])
        elif k == 'bin':
            walk_expr(e[2], scope); walk_expr(e[3], scope)
        elif k == 'tern':
            walk_expr(e[1], scope); walk_expr(e[2], scope)
            walk_expr(e[3], scope)
        elif k in ('neg', 'not'):
            walk_expr(e[1], scope)
        elif k == 'idx':
            walk_expr(e[1], scope); walk_expr(e[2], scope)
        elif k == 'slice':
            for ch in e[1:]:
                if isinstance(ch, tuple):
                    walk_expr(ch, scope)
        elif k == 'list':
            for x in e[1]:
                walk_expr(x, scope)
        elif k == 'dict':
            for _, x in e[1]:
                walk_expr(x, scope)
        elif k == 'interp':
            for p in e[1]:
                if p[0] == 'expr':
                    walk_expr(p[1], scope)
        elif k == 'mcall':
            if e[2] not in BUILTINS:
                problems.append(
                    'unknown method: %s' % e[2])
            walk_expr(e[1], scope)
            for a in e[3]:
                walk_expr(a, scope)

    def walk_stmt(s, scope):
        k = s[0]
        if k in ('let', 'assign'):
            walk_expr(s[2], scope)
        elif k == 'cassign':
            walk_expr(s[3], scope)
        elif k == 'iassign':
            for x in s[2]:
                walk_expr(x, scope)
            walk_expr(s[3], scope)
        elif k == 'icassign':
            for x in s[2]:
                walk_expr(x, scope)
            walk_expr(s[4], scope)
        elif k == 'expr':
            # discarded result: a Refusal here vanishes silently
            # [P1/P2 shape -- the ONLY silent hole left in kin]
            if calls_in(s[1], []) and not (
                    s[1][0] == 'call' and
                    s[1][1] in DISCARD_OK):
                nm = (s[1][1] if s[1][0] == 'call'
                      else s[1][2] if s[1][0] == 'mcall'
                      else '?')
                warnings.append('discarded call result: %s' % nm)
            walk_expr(s[1], scope)
        elif k == 'return':
            walk_expr(s[1], scope)
        elif k == 'if':
            walk_expr(s[1], scope)
            for x in s[2] + (s[3] or []):
                walk_stmt(x, scope)
        elif k == 'for':
            walk_expr(s[2], scope)
            for x in s[3]:
                walk_stmt(x, scope)
        elif k == 'while':
            walk_expr(s[1], scope)
            walk_expr(s[2], scope)
            for x in s[3]:
                walk_stmt(x, scope)

    # per-fn scope: params [+ vararg] + everything the
    # body can bind
    for f in fns:
        scope = set(f['params']) | bound_names(f['body'], set())
        if f.get('vararg'):
            scope.add(f['vararg'])
        called = inspect_calls(f['body'])
        fallible = [c for c in called
                    if c in FALLIBLE or c.startswith('core_')]
        if fallible and not any(c in ('is_err', 'reason', 'to_json')
                                for c in called):
            warnings.append('%s: %d fallible call(s) [%s], no '
                            'is_err/reason inspection -- refusals '
                            'propagate uninspected'
                            % (f['name'], len(fallible),
                               ','.join(sorted(set(fallible))[:4])))
        # [ask-organ determinism scope 2026-12-26]: ask() calls a
        # model -- output is non-deterministic, so the organ's
        # determinism guarantee does NOT extend to it. flagged so
        # the scope is machine-checkable, not prose.
        if 'ask' in called:
            warnings.append('%s: ask() call -- determinism '
                            'scope limited to ask-free organs'
                            % f['name'])
        for s in f['body']:
            walk_stmt(s, scope)

    # top level: lets bind globals; fns are NOT var-values
    gscope = bound_names(top, set()) | set(BUILTINS)
    # default-arg exprs eval in GLOBAL env at call time
    # [MINOR-h] -- lint them against gscope, not fn scope
    for f in fns:
        for d in (f.get('defaults') or {}).values():
            walk_expr(d, gscope)
    for s in top:
        walk_stmt(s, gscope)
    return problems, warnings


def main(argv):
    if len(argv) >= 2 and argv[1] == 'run':
        # program mode: top-level stmts, then fn main() if present.
        # main( args ) gets argv[3:] as a list when it declares 1 param.
        path = argv[2]
        rest = argv[3:]
        fns, top = load_program(path)
        ev = Eval(fns)
        topv = ev.run_top(top)
        if isinstance(topv, Refusal):
            print(json.dumps({'error': topv.reason}))
            return 1
        f = ev.fns.get('main')
        if f is None:
            return 0
        argexprs = [('list', [('str', a) for a in rest])] \
            if len(f['params']) == 1 else []
        try:
            v = ev.call('main', argexprs, ev.g)
        except _Return as r:
            v = r.v
        print(json.dumps(Eval.to_py(v), allow_nan=False))
        return 0
    if len(argv) >= 2 and argv[1] == 'abi':
        # organ ABI: kernel(stdin) -> JSON [what lang_ab bench wraps]
        path = argv[2]
        text = sys.stdin.read()
        v = run_file(path, text)
        print(json.dumps(Eval.to_py(v), allow_nan=False))
        return 0
    if len(argv) >= 2 and argv[1] == 'check':
        path = argv[2]
        try:
            problems, warnings = _lint(path)
        except Exception as ex:
            print('PARSE-FAIL %s' % ex)
            return 1
        for p in problems:
            print('LINT %s' % p)
        for w in warnings:
            print('WARN %s' % w)
        print('OK %d fn(s), %d problem(s), %d warning(s)' % (
            len(load_program(path)[0]), len(problems),
            len(warnings)))
        return 1 if problems else 0
    if len(argv) >= 2 and argv[1] == 'bench':
        # bench mode: impl.kin case-dir -- same OUT/BENCH protocol
        # as lang_ab drivers so _parse_outs works unchanged
        path, d = argv[2], argv[3]
        import os
        fns, lets = load_program(path)
        ev = Eval(fns)
        top = ev.run_top(lets)
        if isinstance(top, Refusal):
            print('OUT __top__ %s' % json.dumps({'error': top.reason}))
            return 1
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.in') and fn != 'bench.in':
                inp = open(os.path.join(d, fn)).read()
                try:
                    out = ev.call('kernel', [('str', inp)], ev.g)
                except _Return as r:
                    out = r.v
                except Exception as ex:
                    out = Refusal(str(ex))
                _emit_out(fn, out)
        bench = open(os.path.join(d, 'bench.in')).read()
        n = int(os.environ.get('BENCH_N', '1000'))
        import time
        t0 = time.time()
        for _ in range(n):
            try:
                ev.call('kernel', [('str', bench)], ev.g)
            except _Return:
                pass
        print('BENCH %.6f' % (time.time() - t0))
        try:
            for ln in open('/proc/self/status'):
                if ln.startswith('VmHWM'):
                    print('MEM %s' % ln.split()[1])
                    break
        except Exception:
            pass
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
