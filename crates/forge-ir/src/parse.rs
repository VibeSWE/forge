//! Parser for the textual IR printed by [`crate::print`]. Used by tests and
//! the `forge` command-line tool.

use rustc_hash::FxHashMap;

use crate::entity::*;
use crate::function::*;
use crate::inst::*;
use crate::module::*;
use crate::types::*;

#[derive(Debug, Clone, PartialEq)]
pub struct ParseError {
    pub line: u32,
    pub msg: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}
impl std::error::Error for ParseError {}

/// Store word offsets beside a short length so a token takes two machine
/// words on 64-bit targets. Only diagnostics and word consumers slice the
/// source; punctuation and literal-table indices have no string payload.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Tok {
    Ident(usize, u32),
    Sym(usize, u32),
    Int(usize),
    Str(usize),
    Punct(char),
    /// Token position after the matching close, when present.
    OpenBrace(Option<std::num::NonZeroUsize>),
    Arrow,
    Ellipsis,
    Newline,
}

struct Lexed<'a> {
    toks: Vec<Tok>,
    src: &'a str,
    // Only names larger than 4 GiB need a full-width length.
    long_names: FxHashMap<usize, usize>,
    // Keep the large / owning payloads off the common token path.
    integers: Vec<i128>,
    strings: Vec<Vec<u8>>,
    /// Preceding chunks are counted only when a diagnostic needs an absolute line.
    prefix: &'a str,
    /// Raw newlines inside byte strings have no Newline token of their own.
    string_newlines: Vec<usize>,
    lines: std::sync::OnceLock<(u32, Vec<usize>)>,
}

impl<'a> Lexed<'a> {
    fn word(&self, at: usize, len: u32) -> &'a str {
        let len = if len == u32::MAX { self.long_names.get(&at).copied().unwrap_or(len as usize) } else { len as usize };
        &self.src[at..at + len]
    }

    /// Keep diagnostics in terms of source literals, including their values.
    fn describe(&self, tok: Tok) -> String {
        match tok {
            Tok::OpenBrace(_) => "Punct('{')".into(),
            Tok::Ident(at, len) => format!("Ident({:?})", self.word(at, len)),
            Tok::Sym(at, len) => format!("Sym({:?})", self.word(at, len)),
            Tok::Int(i) => format!("Int({})", self.integers[i]),
            Tok::Str(i) => format!("Str({:?})", self.strings[i]),
            other => format!("{other:?}"),
        }
    }
}

/// Lexes `src` in pieces cut before top-level `func` lines, in parallel
/// when it is large (a whole crate's module).
fn lex_chunks(src: &str, piece: usize, threads: usize) -> Result<Vec<Lexed<'_>>, ParseError> {
    if src.len() < 2 * piece || threads < 2 {
        return Ok(vec![lex(src, "")?]);
    }
    let want = (src.len() / piece).clamp(2, 4 * threads);
    let mut cuts = vec![0];
    for k in 1..want {
        let at = src.ceil_char_boundary(src.len() * k / want);
        let last = *cuts.last().unwrap();
        if at <= last {
            continue;
        }
        if let Some(o) = src[at..].find("\nfunc @") {
            cuts.push(at + o + 1);
        }
    }
    cuts.push(src.len());
    cuts.dedup();
    let pieces: Vec<&str> = cuts.windows(2).map(|w| &src[w[0]..w[1]]).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<Option<Result<Lexed<'_>, ParseError>>>> = std::sync::Mutex::new((0..pieces.len()).map(|_| None).collect());
    crate::threads::run(threads.min(pieces.len()), || {
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= pieces.len() {
                break;
            }
            let r = lex(pieces[k], &src[..cuts[k]]);
            out.lock().unwrap()[k] = Some(r);
        }
    });
    let chunks: Result<Vec<_>, _> = out.into_inner().unwrap().into_iter().map(|r| r.expect("piece not lexed")).collect();
    // A multiline byte string can itself contain a line starting with
    // `func @`. The preceding piece ends inside that string. Only retry
    // that unusual case, keeping ordinary sidecars on the parallel path.
    if pieces.len() > 1 && chunks.as_ref().is_err_and(|e| e.msg == UNTERMINATED_STRING) {
        return Ok(vec![lex(src, "")?]);
    }
    chunks
}

const UNTERMINATED_STRING: &str = "unterminated string";

#[test]
fn parallel_lexer_keeps_multiline_data_and_utf8_intact() {
    // Force a two-piece split even on a single-core host. The byte
    // midpoint is inside the UTF-8 character, just before a false header.
    let left = ";padding before the data declaration\ndata @s local rodata align 1 = \"";
    let right = "\nfunc @literal\"\nfunc @real() export {\nblock0:\n  return\n}\n;";
    let padding = "x".repeat(left.len() - right.len());
    for middle in ["é", "ab"] {
        let src = format!("{left}{middle}{right}{padding}");
        let chunks = lex_chunks(&src, src.len() / 2, 2).unwrap();
        let strings: Vec<_> = chunks.into_iter().flat_map(|c| c.strings).collect();
        assert_eq!(strings, [format!("{middle}\nfunc @literal").into_bytes()]);
    }
}

#[test]
fn diagnostic_lines_include_previous_chunks_and_multiline_strings() {
    let chunk = lex("\"one\ntwo\nthree\"\nunknown", "previous\n").unwrap();
    let lines: Vec<_> = (0..chunk.toks.len()).map(|pos| P { lexed: &chunk, pos }.line()).collect();
    assert_eq!(lines, [2, 4, 5, 5]);
    assert_eq!(lex("\"one\ntwo\\f", "previous\n").err().unwrap().line, 3);
}

#[test]
fn lexer_accepts_signed_integer_boundaries() {
    let cases = [
        (i128::MIN.to_string(), i128::MIN),
        (i128::MAX.to_string(), i128::MAX),
        ("-0x80000000000000000000000000000000".into(), i128::MIN),
        ("0x7fffffffffffffffffffffffffffffff".into(), i128::MAX),
    ];
    for (src, expected) in cases {
        let lexed = lex(&src, "").unwrap_or_else(|e| panic!("{src}: {e}"));
        assert_eq!(lexed.integers, [expected], "{src}");
    }
    for src in [
        "170141183460469231731687303715884105728",
        "-170141183460469231731687303715884105729",
        "0x80000000000000000000000000000000",
        "-0x80000000000000000000000000000001",
    ] {
        assert!(lex(src, "").is_err(), "{src}");
    }
}

// A serialized module contains many mangled symbols. Classify each byte
// of a word with one lookup, including the non-ASCII bytes allowed in symbols.
const IDENT: u8 = 1;
const SYMBOL: u8 = 2;
const WORD_BYTES: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        let b = i as u8;
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' {
            table[i] |= IDENT;
        }
        if !matches!(b, b' ' | b'\t' | b'\n' | b'(' | b')' | b',' | b'+' | b'-' | b'\r') {
            table[i] |= SYMBOL;
        }
        i += 1;
    }
    table
};

fn lex<'a>(src: &'a str, prefix: &'a str) -> Result<Lexed<'a>, ParseError> {
    let b = src.as_bytes();
    let mut i = 0;
    // About one token per 5.6 bytes of a crate's module (loro_internal):
    // sized ahead, the tokens are not copied again and
    // again as the vector grows.
    let mut toks = Vec::with_capacity(src.len() / 5 + 16);
    let mut integers = Vec::new();
    let mut strings = Vec::new();
    let mut string_newlines = Vec::new();
    let mut opens = Vec::new();
    let mut long_names = FxHashMap::default();
    let mut name_len = |at, end| u32::try_from(end - at).unwrap_or_else(|_| {
        long_names.insert(at, end - at);
        u32::MAX
    });
    let err = |at: usize, msg| ParseError {
        line: 1 + prefix.as_bytes().iter().chain(&b[..at.min(b.len())]).filter(|&&b| b == b'\n').count() as u32,
        msg,
    };
    while i < b.len() {
        let c = b[i];
        match c {
            b'\n' => {
                toks.push(Tok::Newline);
                i += 1;
            }
            b' ' | b'\t' | b'\r' => i += 1,
            b';' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1
                }
            }
            b'"' => {
                i += 1;
                let mut s = Vec::new();
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' {
                        let n = *b.get(i + 1).ok_or_else(|| err(i, "bad escape".into()))?;
                        if n == b'"' || n == b'\\' {
                            s.push(n);
                            i += 2;
                        } else {
                            let hex = std::str::from_utf8(&b[i + 1..(i + 3).min(b.len())]).unwrap_or("");
                            let v = u8::from_str_radix(hex, 16).map_err(|_| err(i, format!("bad escape \\{hex}")))?;
                            s.push(v);
                            i += 3;
                        }
                    } else {
                        if b[i] == b'\n' {
                            string_newlines.push(toks.len() + 1);
                        }
                        s.push(b[i]);
                        i += 1;
                    }
                }
                if i >= b.len() {
                    return Err(err(i, UNTERMINATED_STRING.into()));
                }
                i += 1;
                toks.push(Tok::Str(strings.len()));
                strings.push(s);
            }
            b'@' => {
                i += 1;
                let st = i;
                while i < b.len() && WORD_BYTES[b[i] as usize] & SYMBOL != 0 {
                    i += 1
                }
                toks.push(Tok::Sym(st, name_len(st, i)));
            }
            b'-' if b.get(i + 1) == Some(&b'>') => {
                toks.push(Tok::Arrow);
                i += 2;
            }
            b'.' if b.get(i + 1) == Some(&b'.') && b.get(i + 2) == Some(&b'.') => {
                toks.push(Tok::Ellipsis);
                i += 3;
            }
            b'0'..=b'9' | b'-' | b'+' if c != b'+' || b.get(i + 1).is_some_and(|d| d.is_ascii_digit()) => {
                let start = i;
                let neg = c == b'-';
                if c == b'-' || c == b'+' {
                    i += 1;
                }
                let st = i;
                let v: i128 = if b.get(i) == Some(&b'0') && b.get(i + 1) == Some(&b'x') {
                    i += 2;
                    let hs = i;
                    while i < b.len() && b[i].is_ascii_hexdigit() {
                        i += 1
                    }
                    let magnitude = u128::from_str_radix(&src[hs..i], 16).map_err(|e| err(i, e.to_string()))?;
                    let limit = if neg { i128::MIN.unsigned_abs() } else { i128::MAX as u128 };
                    if magnitude > limit {
                        return Err(err(i, "number too large to fit in target type".into()));
                    }
                    if neg {
                        if magnitude == limit { i128::MIN } else { -(magnitude as i128) }
                    } else {
                        magnitude as i128
                    }
                } else {
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1
                    }
                    if st == i {
                        return Err(err(i, "expected number".into()));
                    }
                    src[start..i].parse::<i128>().map_err(|e| err(i, e.to_string()))?
                };
                toks.push(Tok::Int(integers.len()));
                integers.push(v);
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let st = i;
                while i < b.len() && WORD_BYTES[b[i] as usize] & IDENT != 0 {
                    i += 1
                }
                toks.push(Tok::Ident(st, name_len(st, i)));
            }
            b'(' | b')' | b',' | b':' | b'=' | b'[' | b']' | b'+' => {
                toks.push(Tok::Punct(c as char));
                i += 1;
            }
            b'{' => {
                opens.push(toks.len());
                toks.push(Tok::OpenBrace(None));
                i += 1;
            }
            b'}' => {
                if let Some(open) = opens.pop() {
                    toks[open] = Tok::OpenBrace(std::num::NonZeroUsize::new(toks.len() + 1));
                }
                toks.push(Tok::Punct('}'));
                i += 1;
            }
            _ => return Err(err(i, format!("unexpected character {:?}", c as char))),
        }
    }
    toks.push(Tok::Newline);
    Ok(Lexed { toks, src, long_names, integers, strings, prefix, string_newlines, lines: Default::default() })
}

struct P<'a> {
    lexed: &'a Lexed<'a>,
    pos: usize,
}

type R<T> = Result<T, ParseError>;

impl<'a> P<'a> {
    fn line(&self) -> u32 {
        if self.pos >= self.lexed.toks.len() {
            return 0;
        }
        let (first, newlines) = self.lexed.lines.get_or_init(|| {
            let first = 1 + self.lexed.prefix.bytes().filter(|&b| b == b'\n').count() as u32;
            let newlines = self.lexed.toks.iter().enumerate()
                .filter_map(|(pos, tok)| (*tok == Tok::Newline).then_some(pos + 1))
                .collect();
            (first, newlines)
        });
        first + (newlines.partition_point(|&start| start <= self.pos)
            + self.lexed.string_newlines.partition_point(|&start| start <= self.pos)) as u32
    }
    fn err<T>(&self, msg: impl Into<String>) -> R<T> {
        Err(ParseError { line: self.line(), msg: msg.into() })
    }
    fn peek(&self) -> Option<&'a Tok> {
        self.lexed.toks.get(self.pos)
    }
    fn describe(&self, tok: Option<&Tok>) -> String {
        tok.map_or_else(|| "None".into(), |t| format!("Some({})", self.lexed.describe(*t)))
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.lexed.toks.get(self.pos).copied();
        self.pos += 1;
        t
    }
    fn skip_nl(&mut self) {
        while self.peek() == Some(&Tok::Newline) {
            self.pos += 1
        }
    }
    fn open_body(&mut self) -> R<Option<usize>> {
        if let Some(&Tok::OpenBrace(end)) = self.peek() {
            self.pos += 1;
            Ok(end.map(|n| n.get()))
        } else {
            self.err(format!("expected '{{', found {}", self.describe(self.peek())))
        }
    }
    fn eat_punct(&mut self, c: char) -> bool {
        if self.peek() == Some(&Tok::Punct(c)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect_punct(&mut self, c: char) -> R<()> {
        if self.eat_punct(c) { Ok(()) } else { self.err(format!("expected '{c}', found {}", self.describe(self.peek()))) }
    }
    fn ident(&mut self) -> R<&'a str> {
        match self.next() {
            Some(Tok::Ident(at, len)) => Ok(self.lexed.word(at, len)),
            t => {
                self.pos -= 1;
                self.err(format!("expected identifier, found {}", self.describe(t.as_ref())))
            }
        }
    }
    fn eat_ident(&mut self, s: &str) -> bool {
        if matches!(self.peek(), Some(&Tok::Ident(at, len)) if self.lexed.word(at, len) == s) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect_ident(&mut self, s: &str) -> R<()> {
        if self.eat_ident(s) { Ok(()) } else { self.err(format!("expected '{s}', found {}", self.describe(self.peek()))) }
    }
    fn int(&mut self) -> R<i128> {
        match self.next() {
            Some(Tok::Int(i)) => Ok(self.lexed.integers[i]),
            t => {
                self.pos -= 1;
                self.err(format!("expected integer, found {}", self.describe(t.as_ref())))
            }
        }
    }
    fn integer<T: TryFrom<i128>>(&mut self, field: &str) -> R<T> {
        let value = self.int()?;
        T::try_from(value).map_or_else(|_| self.err(format!("{field} out of range")), Ok)
    }

    fn alignment(&mut self) -> R<u32> {
        let n: u32 = self.integer("alignment")?;
        if !n.is_power_of_two() { return self.err("alignment must be a power of two"); }
        Ok(n)
    }

    fn string(&mut self) -> R<String> {
        match self.next() {
            Some(Tok::Str(i)) => Ok(String::from_utf8_lossy(&self.lexed.strings[i]).into_owned()),
            t => self.err(format!("expected a string, found {}", self.describe(t.as_ref()))),
        }
    }
    fn sym(&mut self) -> R<&'a str> {
        match self.next() {
            Some(Tok::Sym(at, len)) => Ok(self.lexed.word(at, len)),
            t => {
                self.pos -= 1;
                self.err(format!("expected @symbol, found {}", self.describe(t.as_ref())))
            }
        }
    }
    fn at_eol(&self) -> bool {
        matches!(self.peek(), None | Some(Tok::Newline))
    }
    /// Optional `+N` / `-N` offset (lexed as a signed Int, or `+` then Int).
    fn offset<T: TryFrom<i128> + Default>(&mut self) -> R<T> {
        if self.eat_punct('+') || matches!(self.peek(), Some(Tok::Int(_))) {
            self.integer("offset")
        } else {
            Ok(T::default())
        }
    }
    fn ty(&mut self) -> R<Type> {
        let s = self.ident()?;
        Type::from_name(s).map_or_else(|| self.err(format!("unknown type {s}")), Ok)
    }
    fn sig(&mut self) -> R<Signature> {
        self.expect_punct('(')?;
        let mut sig = Signature::default();
        if !self.eat_punct(')') {
            loop {
                if matches!(self.peek(), Some(Tok::Ellipsis)) {
                    self.pos += 1;
                    if sig.variadic_from.is_some() { return self.err("duplicate variadic marker"); }
                    let Ok(n) = sig.params.len().try_into() else { return self.err("too many fixed parameters"); };
                    sig.variadic_from = Some(n);
                    if self.eat_punct(')') {
                        break;
                    }
                }
                sig.params.push(self.abi_param()?);
                if self.eat_punct(')') {
                    break;
                }
                self.expect_punct(',')?;
            }
        }
        if matches!(self.peek(), Some(Tok::Arrow)) {
            self.pos += 1;
            loop {
                sig.returns.push(self.abi_param()?);
                if !self.eat_punct(',') {
                    break;
                }
            }
        }
        if self.eat_ident("fastcc") {
            sig.call_conv = CallConv::Fast;
        } else if self.eat_ident("coldcc") {
            sig.call_conv = CallConv::Cold;
        } else if self.eat_ident("sysv64") {
            sig.call_conv = CallConv::SysV64;
        } else if self.eat_ident("win64cc") {
            sig.call_conv = CallConv::Win64;
        }
        Ok(sig)
    }
    fn abi_param(&mut self) -> R<AbiParam> {
        let mut p = AbiParam::new(self.ty()?);
        loop {
            if self.eat_ident("zext") {
                p.ext = ArgExt::Zext
            } else if self.eat_ident("sext") {
                p.ext = ArgExt::Sext
            } else if self.eat_ident("sret") {
                p.purpose = ArgPurpose::StructReturn
            } else if self.eat_ident("aggregate") {
                let members = self.int()?;
                let stride = self.int()?;
                if !(1..=4).contains(&members) || !matches!(stride, 2 | 4 | 8 | 16) {
                    return self.err("invalid aggregate parameter layout");
                }
                p.purpose = ArgPurpose::Aggregate { members: members as u8, stride: stride as u8 };
            } else if self.eat_ident("byval") {
                let size = u32::try_from(self.int()?).ok();
                let align = u32::try_from(self.int()?).ok();
                let (Some(size), Some(align)) = (size, align) else { return self.err("invalid byval size or alignment") };
                if !matches!(p.ty, Type::I32 | Type::I64) || size == 0 || !align.is_power_of_two() {
                    return self.err("invalid byval parameter layout");
                }
                p.purpose = ArgPurpose::ByVal { size, align };
            } else if self.eat_ident("byref") {
                p.purpose = ArgPurpose::ByRef
            } else {
                break;
            }
        }
        Ok(p)
    }
    fn func_attrs(&mut self, d: &mut FuncDecl) -> R<()> {
        loop {
            if self.eat_ident("inlinehint") {
                d.inline = InlineHint::Hint
            } else if self.eat_ident("alwaysinline") {
                d.inline = InlineHint::Always
            } else if self.eat_ident("noinline") {
                d.inline = InlineHint::Never
            } else if self.eat_ident("cold") {
                d.cold = true
            } else if self.eat_ident("noreturn") {
                d.noreturn = true
            } else if self.eat_ident("nounwind") {
                d.nounwind = true
            } else if self.eat_ident("dropglue") {
                d.drop_glue = true
            } else if self.eat_ident("target_features") {
                let raw = self.string()?;
                let feats: Vec<String> = raw
                    .split(',')
                    .map(|f| f.trim())
                    .filter(|f| !f.is_empty())
                    .map(str::to_string)
                    .collect();
                if feats.is_empty() {
                    return self.err("target_features requires at least one feature name");
                }
                if feats.iter().any(|f| !crate::TargetFeatures::is_valid_name(f)) {
                    return self.err("invalid target feature name");
                }
                d.target_features = crate::TargetFeatures::new(feats);
            } else if self.eat_ident("explicit_target_features") {
                d.explicit_target_features = true;
            } else if self.eat_ident("align") {
                let align = self.alignment()?;
                if align > (1 << 29) {
                    return self.err("function alignment exceeds 2^29");
                }
                d.align = align;
            } else if self.eat_ident("wasmimport") {
                d.wasm_import = Some(Box::new(crate::WasmImport { module: self.string()?, name: self.string()? }));
            } else {
                break;
            }
        }
        if d.explicit_target_features && d.target_features.is_none() {
            return self.err("explicit_target_features requires target_features");
        }
        Ok(())
    }
}

/// Parses the text of one function, as `print::write_function` prints it,
/// whose symbols `decls` declares (the function itself among them).
pub fn parse_function(src: &str, decls: &ModuleDecls) -> Result<Function, ParseError> {
    let lexed = lex(src, "")?;
    let mut p = P { lexed: &lexed, pos: 0 };
    p.skip_nl();
    p.expect_ident("func")?;
    let name = p.sym()?;
    p.sig()?;
    p.ident()?;
    let id = decls.func_by_name(name).map_or_else(|| p.err(format!("unknown function @{name}")), Ok)?;
    let mut attrs = decls.funcs[id.index()].clone();
    p.func_attrs(&mut attrs)?;
    p.open_body()?;
    parse_body(&mut p, decls, &decls.funcs[id.index()])
}

/// Parses a module.
pub fn parse_module(src: &str) -> Result<Module, ParseError> {
    let threads = crate::threads::limit().min(8);
    let chunks = lex_chunks(src, 1 << 20, threads)?;
    let mut m = Module::new();
    // Pass 1: declare all symbols, remember function body positions.
    let mut bodies: Vec<(FuncId, usize, usize)> = Vec::new();
    let mut datas: Vec<(DataId, usize, usize)> = Vec::new();
    let mut data_aliases: Vec<(String, Linkage, String)> = Vec::new();
    let mut personality: Option<String> = None;
    let mut dfuncs: Vec<(String, DebugFunc)> = Vec::new();
    for (ci, chunk) in chunks.iter().enumerate() {
        let mut p = P { lexed: chunk, pos: 0 };
        loop {
            p.skip_nl();
            let Some(&tok) = p.peek() else { break };
            let Tok::Ident(at, len) = tok else {
                return p.err(format!("expected decl/data/func, found {}", chunk.describe(tok)));
            };
            p.pos += 1;
            let kw = chunk.word(at, len);
            match kw {
                "ptr32" => m.decls.ptr_32 = true,
                "unwind" => m.decls.unwind = true,
                "no_trap_after_noreturn" => m.decls.no_trap_after_noreturn = true,
                "unreachable_traps" => m.decls.unreachable_traps = true,
                "no_builtins" => m.decls.no_builtins = true,
                "commute_float_nans" => m.decls.commute_float_nans = true,
                "unordered_float_zeros" => m.decls.unordered_float_zeros = true,
                "home" => {
                    while !p.at_eol() {
                        m.decls.home.push(p.integer("home module")?);
                    }
                }
                "whole_program" => m.decls.whole_program = true,
                "personality" => personality = Some(p.sym()?.to_string()),
                "debug" => {
                    let (producer, name, comp_dir) = (p.string()?, p.string()?, p.string()?);
                    let level = if p.at_eol() {
                        crate::DebugLevel::default()
                    } else {
                        match p.ident()? {
                            "line_tables_only" => crate::DebugLevel::LineTablesOnly,
                            "limited" => crate::DebugLevel::Limited,
                            "full" => crate::DebugLevel::Full,
                            other => return p.err(format!("unknown debug level `{other}`")),
                        }
                    };
                    m.decls.debug = Some(Box::new(DebugInfo { producer, name, comp_dir, level, ..Default::default() }));
                }
                "dfile" | "dfunc" => {
                    let Some(dbg) = m.decls.debug.as_mut() else { return p.err(format!("{kw} without debug")) };
                    if kw == "dfile" {
                        dbg.files.push(p.string()?);
                    } else {
                        let sym = p.sym()?.to_string();
                        let name = p.string()?;
                        let (file, line) = (p.integer("debug file")?, p.integer("debug line")?);
                        let linkage_name = if p.at_eol() { sym.clone() } else { p.string()? };
                        dfuncs.push((sym, DebugFunc { func: FuncId::new(0), name, linkage_name, file, line }));
                    }
                }
                "decl" | "func" => {
                    let name = p.sym()?;
                    let sig = p.sig()?;
                    let linkage_s = p.ident()?;
                    let linkage = Linkage::from_name(linkage_s).map_or_else(|| p.err("bad linkage"), Ok)?;
                    let id = m.declare_func(name, sig, linkage);
                    p.func_attrs(&mut m.decls.funcs[id.index()])?;
                    if kw == "func" {
                        let end = p.open_body()?;
                        bodies.push((id, ci, p.pos));
                        p.pos = end.ok_or_else(|| ParseError { line: 0, msg: "unterminated function".into() })?;
                    }
                }
                "data" => {
                    let name = p.sym()?;
                    let linkage_s = p.ident()?;
                    let linkage = Linkage::from_name(linkage_s).map_or_else(|| p.err("bad linkage"), Ok)?;
                    let kind_s = p.ident()?;
                    let kind = DataKind::from_name(kind_s).map_or_else(|| p.err("bad data kind"), Ok)?;
                    let id = m.declare_data(name, linkage, kind);
                    datas.push((id, ci, p.pos));
                    while !p.at_eol() {
                        p.pos += 1
                    }
                }
                "data_alias" => {
                    let name = p.sym()?.to_string();
                    let linkage_s = p.ident()?;
                    let linkage = Linkage::from_name(linkage_s).map_or_else(|| p.err("bad linkage"), Ok)?;
                    let target = p.sym()?.to_string();
                    if !p.at_eol() {
                        return p.err("unexpected token after data_alias");
                    }
                    data_aliases.push((name, linkage, target));
                }
                // `wasm_simd` and the other wasm feature keywords.
                _ if let Some(feature) = crate::WasmFeatures::from_keyword(kw) => m.decls.wasm_features.insert(feature),
                _ => return p.err(format!("unknown top-level item {kw}")),
            }
        }
    }
    if let Some(name) = personality {
        let id = m.decls.func_by_name(&name).ok_or_else(|| ParseError { line: 0, msg: format!("unknown personality @{name}") })?;
        m.decls.personality = Some(id);
    }
    if let Some(mut dbg) = m.decls.debug.take() {
        for (sym, mut f) in dfuncs {
            f.func = m.decls.func_by_name(&sym).ok_or_else(|| ParseError { line: 0, msg: format!("unknown function @{sym}") })?;
            dbg.funcs.push(f);
        }
        m.decls.debug = Some(dbg);
    }
    // Pass 2: data contents.
    // A `zero` initializer is the one length the text claims without
    // carrying its bytes: bound what the module can allocate for it, as the
    // wire decoder bounds its own allocations.
    let mut zero_fill_budget = crate::wire::MAX_DECODE_BYTES;
    for (id, ci, pos) in datas {
        let mut p = P { lexed: &chunks[ci], pos };
        p.expect_ident("align")?;
        let align = p.alignment()?;
        let zeroed = m.decls.data(id).kind == DataKind::Zeroed;
        let (bytes, mut relocs) = if p.eat_ident("zero") {
            let size: usize = p.integer("zero-fill size")?;
            if size > zero_fill_budget {
                return p.err(format!(
                    "zero-filled data exceeds the {}-byte module decode budget",
                    crate::wire::MAX_DECODE_BYTES
                ));
            }
            zero_fill_budget -= size;
            let mut bytes = Vec::new();
            if bytes.try_reserve_exact(size).is_err() { return p.err("zero-fill size too large"); }
            bytes.resize(size, 0);
            (bytes, Vec::new())
        } else {
            p.expect_punct('=')?;
            let bytes = match p.next() {
                Some(Tok::Str(i)) => p.lexed.strings[i].clone(),
                _ => return p.err("expected string"),
            };
            if zeroed && bytes.iter().any(|&b| b != 0) {
                return p.err("nonzero initializer for bss");
            }
            (bytes, Vec::new())
        };
        while p.eat_ident("reloc") {
            let offset: u32 = p.integer("relocation offset")?;
            if zeroed || bytes.len().saturating_sub(offset as usize) < m.decls.ptr_bytes() as usize {
                return p.err("relocation has no initialized pointer-sized slot");
            }
            let target = symbol_ref(&mut p, &m.decls)?;
            let addend = p.offset()?;
            relocs.push(DataReloc { offset, target, addend });
        }
        if p.eat_ident("used") {
            m.decls.datas[id.index()].used = true;
        }
        if p.eat_ident("compiler_used") {
            m.decls.datas[id.index()].compiler_used = true;
        }
        if p.eat_ident("section") {
            let s = p.string()?;
            m.decls.datas[id.index()].section = Some(s);
        }
        if !p.at_eol() {
            return p.err("unexpected token after data contents");
        }
        m.decls.define_data(id, align, bytes, relocs);
    }
    for (name, linkage, target) in data_aliases {
        let Some(target_id) = m.decls.data_by_name(&target) else {
            return Err(ParseError { line: 0, msg: format!("unknown data alias target @{target}") });
        };
        m.decls.add_data_alias(&name, target_id, linkage);
    }
    // Pass 3: function bodies.
    let parse_one = |&(id, ci, pos): &(FuncId, usize, usize)| {
        let mut p = P { lexed: &chunks[ci], pos };
        parse_body(&mut p, &m.decls, m.decls.func(id))
    };
    let parsed: Vec<R<Function>> = if bodies.len() < 256 || threads < 2 {
        bodies.iter().map(parse_one).collect()
    } else {
        let per = bodies.len().div_ceil(threads * 4);
        let pieces: Vec<_> = bodies.chunks(per).map(|c| (c, std::sync::OnceLock::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        crate::threads::run(threads, || {
            while let Some((c, out)) = pieces.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let _ = out.set(c.iter().map(parse_one).collect::<Vec<_>>());
            }
        });
        pieces.into_iter().flat_map(|(_, out)| out.into_inner().expect("a piece was not parsed")).collect()
    };
    for (&(id, _, _), f) in bodies.iter().zip(parsed) {
        m.define_func(id, f?);
    }
    Ok(m)
}

/// Parses a symbol reference: `@name`, or `data @name` / `func @name` when
/// a function and a data object share the name. Functions and data have
/// separate name spaces (a merged whole program can hold both), so the bare
/// form keeps meaning the function, and the printer writes the kind when
/// that would be wrong.
fn symbol_ref(p: &mut P<'_>, decls: &ModuleDecls) -> R<Symbol> {
    enum Kind {
        Func,
        Data,
    }
    let kind = if p.eat_ident("data") {
        Some(Kind::Data)
    } else if p.eat_ident("func") {
        Some(Kind::Func)
    } else {
        None
    };
    let name = p.sym()?;
    let found = match kind {
        Some(Kind::Data) => decls.data_by_name(name).map(Symbol::Data),
        Some(Kind::Func) => decls.func_by_name(name).map(Symbol::Func),
        None => lookup_sym(decls, name),
    };
    found.map_or_else(|| p.err(format!("unknown symbol @{name}")), Ok)
}

fn lookup_sym(decls: &ModuleDecls, name: &str) -> Option<Symbol> {
    if let Some(f) = decls.func_by_name(name) {
        return Some(Symbol::Func(f));
    }
    decls.data_by_name(name).map(Symbol::Data)
}

/// The names of a body (slices of the source).
struct FnCtx<'a> {
    // The printer names SSA values v0, v1, ... . Sparse or hand-written
    // names use the map so a single large suffix cannot size an allocation.
    numbered: Vec<Value>,
    number_limit: usize,
    vals: FxHashMap<&'a str, Value>,
    /// Placeholders created by forward references.
    pending: FxHashMap<&'a str, Value>,
    blocks: FxHashMap<&'a str, NamedBlock>,
    forward_values: bool,
}

struct NamedBlock {
    block: Block,
    defined: bool,
}

impl<'a> FnCtx<'a> {
    fn block(&mut self, f: &mut Function, name: &'a str) -> &mut NamedBlock {
        self.blocks.entry(name).or_insert_with(|| NamedBlock { block: f.create_block(), defined: false })
    }
    fn number(&self, name: &str) -> Option<usize> {
        let digits = name.strip_prefix('v')?;
        if digits.starts_with('0') && digits.len() != 1 {
            return None;
        }
        digits.parse::<usize>().ok().filter(|&i| i < self.number_limit)
    }

    fn use_val(&mut self, f: &mut Function, name: &'a str) -> Value {
        let defined = match self.number(name) {
            Some(i) => self.numbered.get(i).copied().filter(|v| v.is_valid()),
            None => self.vals.get(name).copied(),
        };
        if let Some(v) = defined {
            return v;
        }
        self.forward_values = true;
        *self.pending.entry(name).or_insert_with(|| f.make_value(Type::I64, ValueDef::Alias(Value::INVALID)))
    }
    fn define(&mut self, f: &mut Function, name: &'a str, v: Value) -> Result<(), String> {
        let entry = match self.number(name) {
            Some(i) => {
                if i >= self.numbered.len() {
                    self.numbered.resize(i + 1, Value::INVALID);
                }
                &mut self.numbered[i]
            }
            None => self.vals.entry(name).or_insert(Value::INVALID),
        };
        if entry.is_valid() {
            return Err(format!("value {name} defined twice"));
        }
        *entry = v;
        if let Some(ph) = self.pending.remove(name) {
            f.values[ph.index()].ty = f.value_type(v);
            f.values[ph.index()].def = ValueDef::Alias(v);
        }
        Ok(())
    }
}

fn parse_body(p: &mut P<'_>, decls: &ModuleDecls, decl: &FuncDecl) -> R<Function> {
    let mut f = Function::new_with_ptr(decl.name.clone(), decl.sig.clone(), decls.ptr_32);
    let number_limit = match p.lexed.toks[p.pos - 1] {
        Tok::OpenBrace(Some(end)) => end.get() - p.pos,
        _ => 0,
    };
    let mut cx = FnCtx { numbered: Vec::new(), number_limit, vals: FxHashMap::default(), pending: FxHashMap::default(), blocks: FxHashMap::default(), forward_values: false };
    let mut cur: Option<Block> = None;
    let mut loc = 0u64;
    let mut results = Vec::new();
    loop {
        p.skip_nl();
        if p.eat_punct('}') {
            break;
        }
        let first = p.ident()?;
        if first == "loc" && matches!(p.peek(), Some(Tok::Int(_))) {
            // `loc <file> <line> <column>`; one number is a location of
            // before columns (file and line in 32 bits; 0: none).
            let first: u32 = p.integer("source location")?;
            loc = if matches!(p.peek(), Some(Tok::Int(_))) {
                let line: u32 = p.integer("source line")?;
                let col: u32 = p.integer("source column")?;
                let l = crate::pack_loc(first, line, col);
                if crate::unpack_loc(l) != (first, line, col) {
                    return p.err("source location out of range");
                }
                l
            } else {
                crate::legacy_loc(first)
            };
            continue;
        }
        // slot / sig decls
        if first.starts_with("ss") && p.peek() == Some(&Tok::Punct('=')) {
            p.pos += 1;
            p.expect_ident("slot")?;
            let size = p.integer("stack slot size")?;
            p.expect_ident("align")?;
            let align = p.alignment()?;
            if first.strip_prefix("ss").and_then(|n| n.parse().ok()) != Some(f.slots.len()) {
                return p.err("stack slot declarations must be numbered in order");
            }
            f.create_stack_slot(size, align);
            continue;
        }
        if first == "aarch64_fp16" && cur.is_none() {
            let enabled: u8 = p.integer("FP16 capability")?;
            if enabled > 1 { return p.err("invalid FP16 capability"); }
            f.aarch64_fp16 = Some(enabled != 0);
            continue;
        }
        if first == "stack_protector" && cur.is_none() {
            let mode = p.ident()?;
            let Some(mode) = crate::StackProtector::from_name(mode) else {
                return p.err(format!("unknown stack protector mode `{mode}` (none, basic, strong, all)"));
            };
            f.stack_protector = mode;
            continue;
        }
        if first == "opt_cap" && cur.is_none() {
            f.opt_cap = p.integer("optimization level")?;
            if f.opt_cap > 3 { return p.err("invalid optimization level"); }
            continue;
        }
        if first == "opt_size" && cur.is_none() {
            let mode = p.ident()?;
            let Some(mode) = crate::OptSize::from_name(mode) else {
                return p.err(format!("unknown size optimization mode `{mode}` (none, s, z)"));
            };
            f.opt_size = mode;
            continue;
        }
        if first == "pre_opt" && cur.is_none() {
            f.pre_opt = true;
            f.heap_promoted = p.integer("promoted size")?;
            continue;
        }
        if first == "heap_promoted" && cur.is_none() {
            f.heap_promoted = p.integer("promoted size")?;
            continue;
        }
        if matches!(first, "ro_args" | "deref_args" | "noalias_args" | "ro_slices") && cur.is_none() {
            let mut l = Vec::new();
            while !p.at_eol() {
                l.push(p.integer("argument attribute")?);
            }
            if matches!(first, "ro_args" | "deref_args") && l.len() % 2 != 0 {
                return p.err(format!("{first} requires index and byte-count pairs"));
            }
            if first == "ro_slices" && l.len() % 3 != 0 {
                return p.err("ro_slices requires (ptr, len, elem_bytes) triples");
            }
            match first {
                "ro_args" => f.ro_args = l.chunks(2).map(|c| (c[0], c[1])).collect(),
                "deref_args" => f.deref_args = l.chunks(2).map(|c| (c[0], c[1])).collect(),
                "ro_slices" => f.ro_slices = l.chunks(3).map(|c| (c[0], c[1], c[2])).collect(),
                _ => f.noalias_args = l,
            }
            continue;
        }
        if first.starts_with("sig") && p.peek() == Some(&Tok::Punct('=')) {
            p.pos += 1;
            let s = p.sig()?;
            if first.strip_prefix("sig").and_then(|n| n.parse().ok()) != Some(f.sigs.len()) {
                return p.err("signature declarations must be numbered in order");
            }
            f.sigs.push(s);
            continue;
        }
        if first.starts_with("block") && matches!(p.peek(), Some(Tok::Punct('(')) | Some(Tok::Punct(':'))) {
            let named = cx.block(&mut f, first);
            if named.defined {
                return p.err(format!("block {first} defined twice"));
            }
            named.defined = true;
            let b = named.block;
            f.layout.push(b);
            if p.eat_punct('(') {
                loop {
                    let vn = p.ident()?;
                    p.expect_punct(':')?;
                    let ty = p.ty()?;
                    // A block parameter's index is a u16: `append_block_param`
                    // panics past it, and text is untrusted input.
                    if f.block_params(b).len() > u16::MAX as usize {
                        return p.err("block has more parameters than the u16 index range");
                    }
                    let v = f.append_block_param(b, ty);
                    cx.define(&mut f, vn, v).or_else(|e| p.err(e))?;
                    if p.eat_punct(')') {
                        break;
                    }
                    p.expect_punct(',')?;
                }
            }
            p.expect_punct(':')?;
            if p.eat_ident("cold") {
                f.blocks[b.index()].cold = true;
            }
            if p.eat_ident("aside") {
                f.blocks[b.index()].aside = true;
            }
            cur = Some(b);
            continue;
        }
        if first == "ro_slice_loads" && cur.is_some() {
            while !p.at_eol() {
                let pn = p.ident()?;
                let ln = p.ident()?;
                let elem: u32 = p.integer("ro_slice_loads element size")?;
                let pv = cx.use_val(&mut f, pn);
                let lv = cx.use_val(&mut f, ln);
                f.ro_slice_loads.push((pv, lv, elem));
            }
            continue;
        }
        let Some(b) = cur else { return p.err("instruction outside of a block") };
        // results
        results.clear();
        let opname = if p.peek() == Some(&Tok::Punct('=')) || p.peek() == Some(&Tok::Punct(',')) {
            results.push(first);
            while p.eat_punct(',') {
                results.push(p.ident()?);
            }
            p.expect_punct('=')?;
            p.ident()?
        } else {
            first
        };
        let inst = parse_inst(p, &mut f, &mut cx, decls, opname)?;
        if f.num_results(inst) != results.len() {
            return p.err(format!("{opname}: expected {} results, got {}", f.num_results(inst), results.len()));
        }
        for (i, &name) in results.iter().enumerate() {
            let v = f.result(inst, i);
            cx.define(&mut f, name, v).or_else(|e| p.err(e))?;
        }
        f.append_inst(b, inst);
        if loc != 0 {
            if f.locs.len() <= inst.index() {
                f.locs.resize(inst.index() + 1, 0);
            }
            f.locs[inst.index()] = loc;
        }
        if !p.at_eol() {
            return p.err(format!("trailing tokens after {opname}: {}", p.describe(p.peek())));
        }
    }
    if let Some(name) = cx.pending.keys().next() {
        return p.err(format!("use of undefined value {name}"));
    }
    for (name, block) in &cx.blocks {
        if !block.defined {
            return p.err(format!("reference to undefined block {name}"));
        }
    }
    // Only forward references introduce aliases or provisional operand types.
    if cx.forward_values {
        f.resolve_all_aliases();
        fix_inferred_types(&mut f);
    }
    Ok(f)
}

/// Result types of `binary`/`overflow`/`select` are inferred from operands.
/// Operands that were forward references had placeholder types while parsing,
/// so recompute the inferred types until they are stable.
fn fix_inferred_types(f: &mut Function) {
    loop {
        let mut changed = false;
        for i in 0..f.insts.len() {
            let inst = Inst::new(i);
            if f.num_results(inst) == 0 {
                continue;
            }
            let want = match f.insts[i] {
                InstData::Binary { args, .. } | InstData::Overflow { args, .. } => f.value_type(args[0]),
                InstData::Select { args, .. } => f.value_type(args[0]),
                InstData::VSelect { args } => f.value_type(args[0]),
                _ => continue,
            };
            let r = f.first_result(inst);
            if f.values[r.index()].ty != want {
                f.values[r.index()].ty = want;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn parse_inst<'a>(p: &mut P<'a>, f: &mut Function, cx: &mut FnCtx<'a>, decls: &ModuleDecls, opname: &str) -> R<Inst> {
    let (base, suffix) = match opname.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (opname, None),
    };
    let suffix_ty = |p: &P<'_>| -> R<Type> {
        match suffix.and_then(Type::from_name) {
            Some(t) => Ok(t),
            None => p.err(format!("{opname}: missing or bad type suffix")),
        }
    };
    macro_rules! val {
        () => {{
            let n = p.ident()?;
            cx.use_val(f, &n)
        }};
    }
    macro_rules! comma {
        () => {
            p.expect_punct(',')?
        };
    }
    let flags = |p: &mut P<'_>| {
        let mut fl = MemFlags::default();
        'outer: loop {
            for &(n, v) in MemFlags::NAMES {
                if p.eat_ident(n) {
                    fl = fl.with(v);
                    continue 'outer;
                }
            }
            break;
        }
        fl
    };
    let order = |p: &mut P<'_>| -> R<AtomicOrdering> {
        let s = p.ident()?;
        AtomicOrdering::ALL.iter().copied().find(|o| o.name() == s).map_or_else(|| p.err("bad ordering"), Ok)
    };
    let symref = |p: &mut P<'_>| -> R<Symbol> { symbol_ref(p, decls) };

    if let Some(shape) = suffix.and_then(VecShape::from_name) {
        let lane_u8 = |p: &mut P<'_>| -> R<u8> {
            let l = p.int()?;
            if !(0..i128::from(shape.lanes())).contains(&l) { p.err("lane index out of range") } else { Ok(l as u8) }
        };
        let vty = shape.vec_type();
        let inst = match base {
            "splat" => {
                let arg = val!();
                f.make_inst(InstData::Splat { shape, arg }, &[vty])
            }
            "vbitmask" => {
                let arg = val!();
                f.make_inst(InstData::VBitmask { shape, arg }, &[shape.bitmask_ty()])
            }
            "extractlane" => {
                let arg = val!();
                comma!();
                let lane = lane_u8(p)?;
                f.make_inst(InstData::ExtractLane { shape, lane, arg }, &[shape.lane_ty()])
            }
            "insertlane" => {
                let a = val!();
                comma!();
                let b = val!();
                comma!();
                let lane = lane_u8(p)?;
                f.make_inst(InstData::InsertLane { shape, lane, args: [a, b] }, &[vty])
            }
            "vicmp" | "vfcmp" => {
                let s = p.ident()?;
                let a = val!();
                comma!();
                let b = val!();
                let data = if base == "vicmp" {
                    let cc = IntCC::ALL.iter().copied().find(|c| c.name() == s).map_or_else(|| p.err("bad intcc"), Ok)?;
                    InstData::VIcmp { cc, shape, args: [a, b] }
                } else {
                    let cc = FloatCC::ALL.iter().copied().find(|c| c.name() == s).map_or_else(|| p.err("bad floatcc"), Ok)?;
                    InstData::VFcmp { cc, shape, args: [a, b] }
                };
                f.make_inst(data, &[vty])
            }
            _ => {
                if let Some(&op) = base.strip_prefix("vreduce_").and_then(|n| BinaryOp::ALL.iter().find(|o| o.name() == n)) {
                    let arg = val!();
                    f.make_inst(InstData::VReduce { op, shape, arg }, &[shape.lane_ty()])
                } else if let Some(&op) = base.strip_prefix('v').and_then(|n| UnaryOp::ALL.iter().find(|o| o.name() == n)) {
                    let arg = val!();
                    f.make_inst(InstData::VUnary { op, shape, arg }, &[vty])
                } else if let Some(&op) = base.strip_prefix('v').and_then(|n| BinaryOp::ALL.iter().find(|o| o.name() == n)) {
                    let a = val!();
                    comma!();
                    let b = val!();
                    f.make_inst(InstData::VBinary { op, shape, args: [a, b] }, &[vty])
                } else {
                    return p.err(format!("unknown vector instruction {opname}"));
                }
            }
        };
        return Ok(inst);
    }
    match base {
        "vconst" => {
            let lo = p.int()? as u64;
            comma!();
            let hi = p.int()? as u64;
            return Ok(f.make_inst(InstData::Vconst { bits: [lo, hi] }, &[Type::V128]));
        }
        "vselect" => {
            let m = val!();
            comma!();
            let a = val!();
            comma!();
            let b = val!();
            let ty = f.value_type(m);
            return Ok(f.make_inst(InstData::VSelect { args: [m, a, b] }, &[ty]));
        }
        "vconcat" => {
            let lo = val!();
            comma!();
            let hi = val!();
            // A badly typed operand is left to the verifier.
            let ty = f.value_type(lo).double_vector().unwrap_or(Type::V256);
            return Ok(f.make_inst(InstData::VConcat { args: [lo, hi] }, &[ty]));
        }
        "vhalf" => {
            let hi = match suffix {
                Some("lo") => false,
                Some("hi") => true,
                _ => return p.err(format!("{opname}: expected vhalf.lo or vhalf.hi")),
            };
            let arg = val!();
            let ty = f.value_type(arg).half_vector().unwrap_or(Type::V128);
            return Ok(f.make_inst(InstData::VHalf { hi, arg }, &[ty]));
        }
        "shuffle" => {
            let a = val!();
            comma!();
            let b = val!();
            comma!();
            p.expect_punct('[')?;
            let mut idx = [0u8; 16];
            for (i, slot) in idx.iter_mut().enumerate() {
                if i > 0 {
                    comma!();
                }
                let v = p.int()?;
                if !(0..32).contains(&v) {
                    return p.err("shuffle index out of range");
                }
                *slot = v as u8;
            }
            p.expect_punct(']')?;
            return Ok(f.make_inst(InstData::Shuffle { args: [a, b], idx }, &[Type::V128]));
        }
        _ => {}
    }
    let inst = match base {
        "iconst" => {
            let ty = suffix_ty(p)?;
            let v = p.int()?;
            // Wider than 64 bits the immediate is sign-extended, so it must fit an i64.
            if i64::try_from(v).is_err() && (ty.bits() > 64 || u64::try_from(v).is_err()) {
                return p.err("iconst immediate out of range");
            }
            let v = v as i64;
            let imm = if ty.bits() < 64 { (v as u64 & ty.mask()) as i64 } else { v };
            f.make_inst(InstData::Iconst { ty, imm }, &[ty])
        }
        "fconst" => {
            let ty = suffix_ty(p)?;
            let bits = p.int()? as u64;
            f.make_inst(InstData::Fconst { ty, bits }, &[ty])
        }
        "icmp" => {
            let s = p.ident()?;
            let cc = IntCC::ALL.iter().copied().find(|c| c.name() == s).map_or_else(|| p.err("bad intcc"), Ok)?;
            let a = val!();
            comma!();
            let b = val!();
            f.make_inst(InstData::Icmp { cc, args: [a, b] }, &[Type::I8])
        }
        "fcmp" => {
            let s = p.ident()?;
            let cc = FloatCC::ALL.iter().copied().find(|c| c.name() == s).map_or_else(|| p.err("bad floatcc"), Ok)?;
            let a = val!();
            comma!();
            let b = val!();
            f.make_inst(InstData::Fcmp { cc, args: [a, b] }, &[Type::I8])
        }
        "select" => {
            let c = val!();
            comma!();
            let a = val!();
            comma!();
            let b = val!();
            let ty = f.value_type(a);
            f.make_inst(InstData::Select { cond: c, args: [a, b] }, &[ty])
        }
        "load" => {
            let ty = suffix_ty(p)?;
            let fl = flags(p);
            let addr = val!();
            let offset = p.offset()?;
            f.make_inst(InstData::Load { ty, flags: fl, addr, offset }, &[ty])
        }
        "store" => {
            let fl = flags(p);
            let value = val!();
            comma!();
            let addr = val!();
            let offset = p.offset()?;
            f.make_inst(InstData::Store { flags: fl, value, addr, offset }, &[])
        }
        "variadic_start" => f.make_inst(InstData::VariadicStart, &[f.ptr_ty()]),
        "stack_addr" => {
            let s = p.ident()?;
            let slot = s.strip_prefix("ss").and_then(|n| n.parse::<usize>().ok()).map_or_else(|| p.err("bad stack slot"), Ok)?;
            if slot >= f.slots.len() {
                return p.err("undefined stack slot");
            }
            let offset = p.offset()?;
            f.make_inst(InstData::StackAddr { slot: StackSlot::new(slot), offset }, &[f.ptr_ty()])
        }
        "lifetime_start" | "lifetime_end" => {
            let s = p.ident()?;
            let slot = s.strip_prefix("ss").and_then(|n| n.parse::<usize>().ok()).map_or_else(|| p.err("bad stack slot"), Ok)?;
            if slot >= f.slots.len() {
                return p.err("undefined stack slot");
            }
            let kind = if opname == "lifetime_start" { LifetimeKind::Start } else { LifetimeKind::End };
            f.make_inst(InstData::Lifetime { kind, slot: StackSlot::new(slot) }, &[])
        }
        "symbol_addr" => {
            let sym = symref(p)?;
            let offset = p.offset()?;
            f.make_inst(InstData::SymbolAddr { sym, offset }, &[f.ptr_ty()])
        }
        "tls_addr" => match symref(p)? {
            Symbol::Data(data) => f.make_inst(InstData::TlsAddr { data }, &[f.ptr_ty()]),
            _ => return p.err("tls_addr needs a data symbol"),
        },
        "call" => {
            let Symbol::Func(callee) = symref(p)? else { return p.err("call needs a function") };
            let args = parse_args(p, f, cx)?;
            let rets: Vec<Type> = decls.func(callee).sig.returns.iter().map(|r| r.ty).collect();
            let args = f.make_list(&args);
            f.make_inst(InstData::Call { callee, args }, &rets)
        }
        "call_indirect" => {
            let s = p.ident()?;
            let sig = s
                .strip_prefix("sig")
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|&n| n < f.sigs.len())
                .map_or_else(|| p.err("bad sig ref"), Ok)?;
            comma!();
            let callee = val!();
            let args = parse_args(p, f, cx)?;
            let rets: Vec<Type> = f.sigs[sig].returns.iter().map(|r| r.ty).collect();
            let args = f.make_list(&args);
            f.make_inst(InstData::CallIndirect { sig: SigRef::new(sig), callee, args }, &rets)
        }
        "memcpy" | "memmove" | "memset" => {
            let kind = match base {
                "memcpy" => MemOpKind::Copy,
                "memmove" => MemOpKind::Move,
                _ => MemOpKind::Set,
            };
            let a = val!();
            comma!();
            let b = val!();
            comma!();
            let c = val!();
            f.make_inst(InstData::MemOp { kind, args: [a, b, c] }, &[])
        }
        "atomic_load" => {
            let ty = suffix_ty(p)?;
            let order = order(p)?;
            let addr = val!();
            f.make_inst(InstData::AtomicLoad { ty, order, addr }, &[ty])
        }
        "atomic_store" => {
            let order = order(p)?;
            let value = val!();
            comma!();
            let addr = val!();
            f.make_inst(InstData::AtomicStore { order, value, addr }, &[])
        }
        "atomic_rmw" => {
            let ty = suffix_ty(p)?;
            let s = p.ident()?;
            let op = AtomicRmwOp::ALL.iter().copied().find(|o| o.name() == s).map_or_else(|| p.err("bad rmw op"), Ok)?;
            let order = order(p)?;
            let addr = val!();
            comma!();
            let value = val!();
            f.make_inst(InstData::AtomicRmw { op, ty, order, addr, value }, &[ty])
        }
        "atomic_cas" => {
            let ty = suffix_ty(p)?;
            let order = order(p)?;
            let addr = val!();
            comma!();
            let expected = val!();
            comma!();
            let replacement = val!();
            f.make_inst(InstData::AtomicCas { ty, order, addr, expected, replacement }, &[ty])
        }
        "fence" => {
            let order = order(p)?;
            f.make_inst(InstData::Fence { order }, &[])
        }
        "jump" => {
            let dest = parse_bc(p, f, cx)?;
            f.make_inst(InstData::Jump { dest }, &[])
        }
        "brif" => {
            let cond = val!();
            comma!();
            let then_dest = parse_bc(p, f, cx)?;
            comma!();
            let else_dest = parse_bc(p, f, cx)?;
            f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[])
        }
        "switch" => {
            let arg = val!();
            comma!();
            let default = parse_bc(p, f, cx)?;
            p.expect_punct('[')?;
            let mut cases = Vec::new();
            if !p.eat_punct(']') {
                loop {
                    let v = p.int()? as u64;
                    p.expect_punct(':')?;
                    cases.push((v, parse_bc(p, f, cx)?));
                    if p.eat_punct(']') {
                        break;
                    }
                    comma!();
                }
            }
            let table = f.create_switch(SwitchData { cases, default });
            f.make_inst(InstData::Switch { arg, table }, &[])
        }
        "return" => {
            let mut vals = Vec::new();
            if !p.at_eol() {
                loop {
                    vals.push(val!());
                    if !p.eat_punct(',') {
                        break;
                    }
                }
            }
            let args = f.make_list(&vals);
            f.make_inst(InstData::Return { args }, &[])
        }
        "landingpad" => f.make_inst(InstData::LandingPad, &[f.ptr_ty()]),
        "invoke" => {
            let normal = parse_bc(p, f, cx)?;
            comma!();
            let kind = p.ident()?;
            let catch = match kind {
                "catch" => true,
                "unwind" => false,
                _ => return p.err(format!("expected `unwind` or `catch`, found {kind}")),
            };
            let unwind = parse_bc(p, f, cx)?;
            f.make_inst(InstData::Invoke { normal, unwind, catch }, &[])
        }
        "trap" => {
            let code = if p.at_eol() { 0 } else { p.integer("trap code")? };
            f.make_inst(InstData::Trap { code: TrapCode(code) }, &[])
        }
        _ => {
            if let Some(&op) = UnaryOp::ALL.iter().find(|o| o.name() == base) {
                let ty = suffix_ty(p)?;
                let arg = val!();
                return Ok(f.make_inst(InstData::Unary { op, ty, arg }, &[ty]));
            }
            if let Some(&op) = BinaryOp::ALL.iter().find(|o| o.name() == base) {
                let a = val!();
                comma!();
                let b = val!();
                let ty = f.value_type(a);
                return Ok(f.make_inst(InstData::Binary { op, args: [a, b] }, &[ty]));
            }
            if let Some(&op) = OverflowOp::ALL.iter().find(|o| o.name() == base) {
                let a = val!();
                comma!();
                let b = val!();
                let ty = f.value_type(a);
                return Ok(f.make_inst(InstData::Overflow { op, args: [a, b] }, &[ty, Type::I8]));
            }
            return p.err(format!("unknown opcode {opname}"));
        }
    };
    Ok(inst)
}

fn parse_args<'a>(p: &mut P<'a>, f: &mut Function, cx: &mut FnCtx<'a>) -> R<Vec<Value>> {
    p.expect_punct('(')?;
    let mut v = Vec::new();
    if p.eat_punct(')') {
        return Ok(v);
    }
    loop {
        let n = p.ident()?;
        v.push(cx.use_val(f, n));
        if p.eat_punct(')') {
            return Ok(v);
        }
        p.expect_punct(',')?;
    }
}

fn parse_bc<'a>(p: &mut P<'a>, f: &mut Function, cx: &mut FnCtx<'a>) -> R<BlockCall> {
    let name = p.ident()?;
    let block = cx.block(f, name).block;
    let args = if p.peek() == Some(&Tok::Punct('(')) { parse_args(p, f, cx)? } else { Vec::new() };
    Ok(f.block_call(block, &args))
}

#[cfg(test)]
mod metadata_tests {
    use super::parse_module;

    #[test]
    fn data_relocations_require_a_complete_initialized_pointer_slot() {
        for data in ["rodata align 1 zero 8 reloc 1 @x", "data align 8 zero 8 reloc 4294967295 @x",
            "bss align 8 zero 8 reloc 0 @x", "bss align 1 = \"a\"", "rodata align 1 zero 8 junk"] {
            assert!(parse_module(&format!("data @x local {data}")).is_err(), "{data}");
        }
        let m = parse_module("data @x local rodata align 1 zero 9 reloc 1 @x-4").unwrap();
        assert_eq!(m.decls.datas[0].relocs[0].offset, 1);
        assert_eq!(m.decls.datas[0].relocs[0].addend, -4);
    }

    #[test]
    fn malformed_layout_and_argument_metadata_are_parse_errors() {
        for decl in ["data @x local bss align 1 zero -1", "data @x local bss align 1 zero 18446744073709551616",
            "data @x local bss align 3 zero 1", "decl @f(i64, ... i64, ...) import"] {
            assert!(parse_module(decl).is_err(), "{decl}");
        }
        for item in ["ro_args 0", "deref_args 0 8 1", "noalias_args -1", "pre_opt 4294967296", "opt_cap 256", "opt_size bogus",
            "ss0 = slot -1 align 8", "ss3 = slot 8 align 8", "sig2 = (i64)", "loc -1", "trap 65536",
            "v1 = load.i8 v0+4294967296", "v1 = extractlane.i8x16 v0, 4294967296"] {
            let src = format!("func @f(i64) export {{\n{item}\nblock0(v0: i64):\n  return\n}}\n");
            let src = if item.starts_with("v1") || item.starts_with("trap") {
                format!("func @f(i64) export {{\nblock0(v0: i64):\n  {item}\n  return\n}}\n")
            } else { src };
            assert!(parse_module(&src).is_err(), "{item}");
        }
    }

    #[test]
    fn iconst_immediates_must_fit_their_type() {
        let parse = |c: &str| parse_module(&format!("func @f() export {{\nblock0:\n  v0 = {c}\n  return\n}}\n"));
        for c in ["iconst.i128 18446744073709551615", "iconst.i128 0x10000000000000000", "iconst.i64 18446744073709551616"] {
            assert!(parse(c).is_err(), "{c}");
        }
        for c in ["iconst.i128 -1", "iconst.i64 0x8000000000000000", "iconst.i64 -9223372036854775808"] {
            assert!(parse(c).is_ok(), "{c}");
        }
    }

    #[test]
    fn zero_filled_data_is_bounded_by_the_module_decode_budget() {
        // A tiny text module must not allocate a multi-gigabyte buffer from
        // the length a `zero` initializer claims.
        let over = crate::wire::MAX_DECODE_BYTES + 1;
        let err = parse_module(&format!("data @x local bss align 1 zero {over}")).unwrap_err();
        assert!(err.msg.contains("decode budget"), "{err}");
        // The budget is per module, shared by all its zero-filled data.
        let half = crate::wire::MAX_DECODE_BYTES / 2 + 1;
        let src = format!("data @a local bss align 1 zero {half}\ndata @b local bss align 1 zero {half}\n");
        assert!(parse_module(&src).is_err());
    }

    #[test]
    fn a_block_with_more_parameters_than_u16_indices_is_a_parse_error() {
        // `append_block_param` panics past the u16 parameter index range: a
        // text module must fail with a parse error before it gets there.
        let params = |n: usize| (0..n).map(|i| format!("v{i}: i64, ")).collect::<String>();
        let parse = |n: usize| {
            parse_module(&format!("func @f() export {{\nblock0({}last: i64):\n  return\n}}\n", params(n)))
        };
        // The last representable parameter index is u16::MAX.
        assert!(parse(u16::MAX as usize).is_ok());
        let err = parse(u16::MAX as usize + 1).unwrap_err();
        assert_eq!(err.msg, "block has more parameters than the u16 index range");
    }
}

#[cfg(test)]
mod half_roundtrip_tests {
    #[test]
    fn half_constants_and_target_capability_roundtrip() {
        let src = "func @half() -> f16 export {\n aarch64_fp16 0\n block0:\n v0 = fconst.f16 0x3555\n return v0\n}\n";
        let m = super::parse_module(src).unwrap();
        let text = crate::print::module_to_string(&m);
        let again = super::parse_module(&text).unwrap();
        let (_, f) = again.defined_funcs().next().unwrap();
        assert_eq!(f.aarch64_fp16, Some(false));
        assert!(text.contains("fconst.f16 0x3555"));
    }
}
