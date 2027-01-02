use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use smallvec::SmallVec;

use crate::entity::*;
use crate::function::Function;
use crate::types::*;
use crate::wasm_features::WasmFeatures;

/// Compact open-addressed string -> index map backed by the names already
/// stored in `ModuleDecls::{funcs, datas}`, avoiding duplicate `String` clones.
#[derive(Clone, Debug, Default)]
struct NameIndex {
    /// `(hash, id)` pairs; `id == u32::MAX` denotes an empty slot.
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn hash_name(name: &str) -> u64 {
    let mut h = FxHasher::default();
    name.hash(&mut h);
    h.finish()
}

impl NameIndex {
    fn clear(&mut self) {
        if self.len != 0 {
            self.slots.fill((0, u32::MAX));
            self.len = 0;
        }
    }

    fn reserve(&mut self, additional: usize) {
        let needed = self.len.saturating_add(additional);
        if needed == 0 {
            return;
        }
        let target = ((needed.saturating_mul(10)) / 7 + 1).next_power_of_two().max(16);
        if target > self.slots.len() {
            self.rehash(target);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        debug_assert!(new_cap.is_power_of_two());
        let mask = new_cap - 1;
        let mut next = vec![(0u64, u32::MAX); new_cap];
        for &(hash, id) in &self.slots {
            if id != u32::MAX {
                let mut pos = (hash as usize) & mask;
                while next[pos].1 != u32::MAX {
                    pos = (pos + 1) & mask;
                }
                next[pos] = (hash, id);
            }
        }
        self.slots = next;
    }

    #[inline]
    fn get<'a>(&self, name: &str, name_of: impl Fn(usize) -> &'a str) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        self.get_with_hash(name, hash_name(name), name_of)
    }

    #[inline]
    fn get_with_hash<'a>(&self, name: &str, hash: u64, name_of: impl Fn(usize) -> &'a str) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let (h, id) = self.slots[pos];
            if id == u32::MAX {
                return None;
            }
            if h == hash && name_of(id as usize) == name {
                return Some(id);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn contains<'a>(&self, name: &str, name_of: impl Fn(usize) -> &'a str) -> bool {
        self.get(name, name_of).is_some()
    }

    /// Inserts `(name, id)` assuming `name` is not already present (or replaces
    /// an existing entry with the same `name`).
    fn insert<'a>(&mut self, name: &str, id: u32, name_of: impl Fn(usize) -> &'a str) {
        debug_assert_ne!(id, u32::MAX);
        if self.slots.is_empty() || (self.len + 1) * 10 > self.slots.len() * 7 {
            let next_cap = (self.slots.len() * 2).max(16);
            self.rehash(next_cap);
        }
        let hash = hash_name(name);
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let (h, existing) = self.slots[pos];
            if existing == u32::MAX {
                self.slots[pos] = (hash, id);
                self.len += 1;
                return;
            }
            if h == hash && name_of(existing as usize) == name {
                self.slots[pos] = (hash, id);
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    /// Inserts `(hash, id)` when the caller guarantees `name` is unique (e.g.
    /// after a failed lookup or compaction).
    #[inline]
    fn insert_unique_with_hash(&mut self, hash: u64, id: u32) {
        debug_assert_ne!(id, u32::MAX);
        if self.slots.is_empty() || (self.len + 1) * 10 > self.slots.len() * 7 {
            let next_cap = (self.slots.len() * 2).max(16);
            self.rehash(next_cap);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        while self.slots[pos].1 != u32::MAX {
            pos = (pos + 1) & mask;
        }
        self.slots[pos] = (hash, id);
        self.len += 1;
    }

    /// Removes the entry with `old_name` and `id` using backward-shift deletion.
    fn remove(&mut self, old_name: &str, id: u32) {
        if self.len == 0 {
            return;
        }
        let hash = hash_name(old_name);
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let (_, existing) = self.slots[pos];
            if existing == u32::MAX {
                return;
            }
            if existing == id {
                break;
            }
            pos = (pos + 1) & mask;
        }
        let mut hole = pos;
        let mut cur = (pos + 1) & mask;
        while self.slots[cur].1 != u32::MAX {
            let ideal = (self.slots[cur].0 as usize) & mask;
            if (hole.wrapping_sub(ideal) & mask) < (cur.wrapping_sub(ideal) & mask) {
                self.slots[hole] = self.slots[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.slots[hole] = (0, u32::MAX);
        self.len -= 1;
    }
}

/// Symbol linkage and visibility.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Linkage {
    /// Defined elsewhere.
    Import,
    /// An ELF undefined symbol whose address is zero when unresolved.
    WeakImport,
    /// Defined here, visible to other objects and dynamic linking.
    Export,
    /// Defined here, visible to other objects in the same link unit only.
    Hidden,
    /// Defined here, private to this object file.
    Local,
    /// Defined here, may be defined in other objects too; one copy is kept.
    Weak,
    /// [`Weak`](Self::Weak), visible in the same link unit only.
    WeakHidden,
    /// One of several equivalent copies (C++'s one-definition rule), such as
    /// an explicit template instantiation: the object keeps it even unused,
    /// since another one may rely on it.
    WeakOdr,
    /// [`WeakOdr`](Self::WeakOdr), visible in the same link unit only.
    WeakOdrHidden,
    /// One of several equivalent copies, such as an inline function: each
    /// object that uses it has its own, so an unused one goes.
    OnceOdr,
    /// [`OnceOdr`](Self::OnceOdr), visible in the same link unit only.
    OnceOdrHidden,
    /// A copy of a function that another object defines (C++'s `extern
    /// template`, such as `std::basic_string<char>`, or C's `extern inline`):
    /// the optimizer may read its body, inline it and learn from it, but the
    /// object never defines the symbol. Calls that stay, and the address of
    /// the function, name the other object's definition. The body goes before
    /// code generation ([`drop_available_externally`]), and the function is an
    /// [`Import`](Self::Import) from then on. Functions only.
    AvailableExternally,
}

impl Linkage {
    /// Every linkage, in the order of their definitions.
    pub const ALL: [Linkage; 12] = [
        Self::Import,
        Self::WeakImport,
        Self::Export,
        Self::Hidden,
        Self::Local,
        Self::Weak,
        Self::WeakHidden,
        Self::WeakOdr,
        Self::WeakOdrHidden,
        Self::OnceOdr,
        Self::OnceOdrHidden,
        Self::AvailableExternally,
    ];

    /// Does the object define the symbol? Not for
    /// [`AvailableExternally`](Self::AvailableExternally), whose body is only
    /// there for the optimizer to read.
    pub fn is_definition(self) -> bool {
        !matches!(self, Self::Import | Self::WeakImport | Self::AvailableExternally)
    }
    /// A copy of another object's definition, for the optimizer only.
    pub fn is_available_externally(self) -> bool {
        self == Self::AvailableExternally
    }
    /// A definition other objects may have too: the linker picks one copy.
    /// What is *inferred* from this one (an attribute, a range of results)
    /// must not be applied to a call that stays, whatever
    /// [`is_odr`](Self::is_odr) says: the copy the program runs may be
    /// another compiler's.
    pub fn is_weak(self) -> bool {
        matches!(
            self,
            Self::Weak | Self::WeakHidden | Self::WeakOdr | Self::WeakOdrHidden | Self::OnceOdr | Self::OnceOdrHidden
        )
    }
    /// A body that may not be the one the program runs: a weak definition,
    /// or a copy of another object's ([`AvailableExternally`](Self::AvailableExternally)),
    /// which another compiler may have optimized otherwise. It may be inlined
    /// when it is not [`interposable`](Self::is_interposable), but what is
    /// inferred from it (`nounwind`, what it reads and captures) must not be
    /// applied to a call that stays.
    pub fn may_be_derefined(self) -> bool {
        self.is_weak() || self.is_available_externally()
    }
    /// A weak definition whose copies all mean the same.
    pub fn is_odr(self) -> bool {
        matches!(self, Self::WeakOdr | Self::WeakOdrHidden | Self::OnceOdr | Self::OnceOdrHidden)
    }
    /// A definition the object leaves out when nothing in it uses it.
    pub fn is_discardable(self) -> bool {
        matches!(self, Self::OnceOdr | Self::OnceOdrHidden)
    }
    /// A definition no other link unit sees.
    pub fn is_hidden(self) -> bool {
        matches!(self, Self::Hidden | Self::WeakHidden | Self::WeakOdrHidden | Self::OnceOdrHidden)
    }
    /// A definition the linker may replace with one that means something
    /// else.
    pub fn is_interposable(self) -> bool {
        self.is_weak() && !self.is_odr()
    }
    /// Does every use in this link unit reach a definition in it? Such a
    /// symbol needs no GOT.
    pub fn binds_locally(self) -> bool {
        self == Self::Local || self.is_hidden()
    }
    /// A definition whose contents are what every use of the symbol sees,
    /// even one in another link unit.
    pub fn has_final_contents(self) -> bool {
        matches!(self, Self::Local | Self::Hidden) || self.is_odr()
    }
    /// A definition whose body, or contents, may stand for a use of the
    /// symbol: inlined, or read when it is a constant. So may the body of an
    /// [`AvailableExternally`](Self::AvailableExternally) copy, which means
    /// what the definition elsewhere does.
    pub fn has_known_body(self) -> bool {
        (self.is_definition() && !self.is_interposable()) || self.is_available_externally()
    }
    /// A definition the linker never replaces with another one, so what it
    /// says about its body holds for every call of the symbol.
    pub fn is_strong_definition(self) -> bool {
        self.is_definition() && !self.is_weak()
    }
    /// Linker precedence for declarations with the same external name. Two
    /// weak definitions do not supersede each other ([`Self::merge_weak`]).
    /// A copy of a body from elsewhere ([`AvailableExternally`](Self::AvailableExternally))
    /// supersedes a reference, and any definition supersedes it.
    fn supersedes(self, old: Self) -> bool {
        match old {
            Self::WeakImport => self != Self::WeakImport,
            Self::Import => self.is_definition() || self.is_available_externally(),
            Self::AvailableExternally => self.is_definition(),
            old if old.is_weak() => self.is_strong_definition(),
            _ => false,
        }
    }
    /// The linkage of the one copy that stands for two weak definitions of a
    /// symbol. It keeps every promise either of them made to other objects:
    /// to be there, and to be visible. It is only ODR if both are.
    pub fn merge_weak(self, other: Self) -> Self {
        debug_assert!(self.is_weak() && other.is_weak());
        let hidden = self.is_hidden() && other.is_hidden();
        let odr = self.is_odr() && other.is_odr();
        let discardable = self.is_discardable() && other.is_discardable();
        match (odr, discardable, hidden) {
            (false, _, false) => Self::Weak,
            (false, _, true) => Self::WeakHidden,
            (true, false, false) => Self::WeakOdr,
            (true, false, true) => Self::WeakOdrHidden,
            (true, true, false) => Self::OnceOdr,
            (true, true, true) => Self::OnceOdrHidden,
        }
    }
    /// What a discardable definition becomes when something the object
    /// cannot see needs it.
    pub fn kept(self) -> Self {
        match self {
            Self::OnceOdr => Self::WeakOdr,
            Self::OnceOdrHidden => Self::WeakOdrHidden,
            other => other,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Linkage::Import => "import",
            Linkage::WeakImport => "weak_import",
            Linkage::Export => "export",
            Linkage::Hidden => "hidden",
            Linkage::Local => "local",
            Linkage::Weak => "weak",
            Linkage::WeakHidden => "weak_hidden",
            Linkage::WeakOdr => "weak_odr",
            Linkage::WeakOdrHidden => "weak_odr_hidden",
            Linkage::OnceOdr => "once_odr",
            Linkage::OnceOdrHidden => "once_odr_hidden",
            Linkage::AvailableExternally => "available_externally",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.name() == s)
    }
}

/// Whether `name` is one rustc's mangler made: v0 (`_R...`), or legacy
/// (`_ZN...17h<16 hexadecimal digits>E`), with what LLVM or Forge appends
/// (`.llvm.123`, `.m1`). C++ names also start with `_ZN`, but do not end
/// with a hash.
pub fn is_rust_mangled(name: &str) -> bool {
    if name.starts_with("_R") {
        return true;
    }
    // What follows the hash is a suffix; the path itself may have dots (`..`)
    // and dollars (`$LT$`).
    name.starts_with("_ZN")
        && name.rmatch_indices("17h").any(|(at, _)| {
            let hash = &name.as_bytes()[at + 3..];
            hash.len() >= 17
                && hash[..16].iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                && hash[16] == b'E'
                && matches!(hash.get(17), None | Some(b'.' | b'$'))
        })
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum InlineHint {
    #[default]
    None,
    Hint,
    Always,
    Never,
}

/// Number of leading parameters tracked by [`FuncDecl::nocapture`] bitmasks.
pub const NOCAPTURE_MAX_ARGS: usize = 30;

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct FuncDecl {
    pub name: String,
    pub sig: Signature,
    pub linkage: Linkage,
    pub inline: InlineHint,
    pub cold: bool,
    /// The function never returns (e.g. panics); calls to it end a path.
    pub noreturn: bool,
    /// Calls of the function never unwind (see [`ModuleDecls::unwind`]).
    pub nounwind: bool,
    /// Drop glue (`drop_in_place::<T>`): it destroys the value its
    /// argument points to, and is called wherever such a value dies.
    pub drop_glue: bool,
    /// Bitmask of parameters (`0..NOCAPTURE_MAX_ARGS`) proven not to capture their pointer
    /// argument (populated by `forge-opt::fnattr` alongside ABI `nocapture`).
    #[serde(skip)]
    pub nocapture: u32,
    /// Explicit host import, independent of the linker symbol name.
    #[serde(skip)]
    pub wasm_import: Option<Box<WasmImport>>,
    /// Per-function target features enabled beyond the compilation baseline
    /// (`#[target_feature(enable = "...")]`), sorted and deduplicated.
    /// A callee may be inlined into a caller only when every feature required
    /// by the callee is also enabled on the caller.
    #[serde(skip)]
    pub target_features: Option<Box<TargetFeatures>>,
    /// True when the function has explicit per-function `#[target_feature]`
    /// attributes (as opposed to session-wide features such as
    /// `-C target-cpu=x86-64-v3` copied onto every function).
    #[serde(skip)]
    pub explicit_target_features: bool,
    /// Explicit minimum function code alignment in bytes (`#[align(N)]`), or
    /// `0` when unspecified (use the backend default).
    #[serde(default)]
    pub align: u32,
    /// The program may compare the function's address: no other function may
    /// share it, so identical code folding leaves the function alone and a
    /// merge keeps an entry point of its own for it. Off for Rust, whose
    /// function addresses are not unique (LLVM's `unnamed_addr`); on for the
    /// languages that promise distinct addresses, such as C.
    #[serde(skip)]
    pub addr_significant: bool,
    /// The object file has to ask the linker to keep the function, whoever
    /// uses it (`llvm.used` on Mach-O: a function Swift code exports). Only
    /// the Mach-O writer does.
    #[serde(skip)]
    pub used: bool,
    /// The key of the COMDAT group the function is in, when it is not the
    /// function's own name: `C5` and `D5` stand for a constructor or a
    /// destructor with its aliases. An ODR definition without one is in a
    /// group of its own, any other one in none ([`FuncDecl::group`]). The
    /// members of a group with a key stay, or go, together. Only ELF has such
    /// groups.
    #[serde(skip)]
    pub comdat: Option<Box<str>>,
}

impl FuncDecl {
    /// Target features required by this function beyond the baseline.
    #[inline]
    pub fn target_features(&self) -> &[String] {
        self.target_features.as_deref().map_or(&[], TargetFeatures::as_slice)
    }

    /// True when every target feature required by `self` (as a callee) is also
    /// enabled on `caller` (directly or via target-feature implication),
    /// allowing `self` to be inlined into `caller`.
    #[inline]
    pub fn target_features_compatible_with(&self, caller: &FuncDecl) -> bool {
        self.target_features_compatible_with_arch(caller, None)
    }

    /// Like [`Self::target_features_compatible_with`], taking an optional
    /// target architecture to resolve shared feature names such as `"aes"`
    /// (`sse2` on x86-64, `neon` on aarch64) and `"sm4"` (`avx2` on x86-64,
    /// `neon` on aarch64).
    #[inline]
    pub fn target_features_compatible_with_arch(&self, caller: &FuncDecl, arch: Option<TargetArch>) -> bool {
        match (&self.target_features, &caller.target_features) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(callee), Some(caller)) => callee.is_subset_of_arch(caller, arch),
        }
    }
}

/// Target architecture for target-feature implication checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TargetArch {
    X86_64,
    AArch64,
}

/// Direct target features implied by `feature` on the given architecture.
/// `arch` is `Some(TargetArch::X86_64)` on x86-64, `Some(TargetArch::AArch64)`
/// on aarch64, or `None` on wasm32/architecture-agnostic checks (only
/// unambiguous arch-specific features imply).
pub fn direct_implied_target_features(
    feature: &str,
    arch: Option<TargetArch>,
) -> &'static [&'static str] {
    match feature {
        // Unambiguous x86-64 feature implications (matching rustc / LLVM X86).
        "sse2" => &["sse"],
        "sse3" => &["sse2"],
        "ssse3" => &["sse3"],
        "sse4.1" => &["ssse3"],
        "sse4.2" => &["sse4.1"],
        "sse4a" => &["sse3"],
        "pclmulqdq" => &["sse2"],
        "gfni" => &["sse2"],
        "avx" => &["sse4.2"],
        "avx2" => &["avx"],
        "avxvnni" => &["avx2"],
        "fma" => &["avx"],
        "f16c" => &["avx"],
        "vaes" => &["avx2", "aes"],
        "vpclmulqdq" => &["avx", "pclmulqdq"],
        "avx512f" => &["avx2", "fma", "f16c"],
        "avx512bw" | "avx512cd" | "avx512dq" | "avx512vl" | "avx512ifma" | "avx512vnni" | "avx512vpopcntdq" => {
            &["avx512f"]
        }
        "avx512vbmi" | "avx512vbmi2" | "avx512bitalg" | "avx512bf16" | "avx512fp16" => &["avx512bw"],

        // Unambiguous aarch64 feature implications (matching rustc / LLVM AArch64).
        "sha2" | "dotprod" | "rdm" | "fp16" | "fcma" | "jsconv" => &["neon"],
        "sha3" => &["sha2"],
        "fhm" => &["fp16"],
        "sve" => &["fp16"],
        "sve2" => &["sve"],
        "rcpc2" => &["rcpc"],

        // Shared feature names across x86-64 and aarch64:
        // - "aes": AES-NI -> sse2 on x86-64, AES -> neon on aarch64.
        // - "sm4": SM4 -> avx2 on x86-64, SM4 -> neon on aarch64.
        "aes" => match arch {
            Some(TargetArch::X86_64) => &["sse2"],
            Some(TargetArch::AArch64) => &["neon"],
            None => &[],
        },
        "sm4" => match arch {
            Some(TargetArch::X86_64) => &["avx2"],
            Some(TargetArch::AArch64) => &["neon"],
            None => &[],
        },

        _ => &[],
    }
}

/// Sorted, deduplicated set of per-function target features enabled beyond the
/// module baseline (e.g. from `#[target_feature(enable = "...")]`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetFeatures(Box<[String]>);

impl TargetFeatures {
    /// True for valid ASCII target-feature names (alphanumeric, `_`, `-`, `.`, `+`).
    #[inline]
    pub fn is_valid_name(name: &str) -> bool {
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+'))
    }

    /// Builds a canonical (sorted, deduplicated) feature set. Returns `None` if
    /// no non-empty features remain.
    pub fn new(mut features: Vec<String>) -> Option<Box<Self>> {
        features.retain(|f| !f.is_empty());
        if features.is_empty() {
            return None;
        }
        features.sort_unstable();
        features.dedup();
        Some(Box::new(Self(features.into_boxed_slice())))
    }

    pub(crate) fn from_sorted_unique(features: Vec<String>) -> Box<Self> {
        debug_assert!(!features.is_empty());
        debug_assert!(features.windows(2).all(|w| w[0] < w[1]));
        Box::new(Self(features.into_boxed_slice()))
    }

    #[inline]
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    #[inline]
    fn contains_literal(&self, feature: &str) -> bool {
        self.0.binary_search_by(|f| f.as_str().cmp(feature)).is_ok()
    }

    /// True if `other` satisfies `req` either literally or through transitive
    /// feature implications. Negative features (`-foo`) never imply or get
    /// implied, and if `other` contains any negative feature, implication
    /// expansion is disabled conservatively.
    fn satisfied_by(&self, req: &str, arch: Option<TargetArch>, allow_implied: bool) -> bool {
        if self.contains_literal(req) {
            return true;
        }
        if !allow_implied || req.starts_with('-') {
            return false;
        }
        let mut stack: SmallVec<[&str; 16]> = self
            .0
            .iter()
            .map(String::as_str)
            .filter(|f| !f.starts_with('-'))
            .collect();
        let mut seen: SmallVec<[&str; 16]> = stack.clone();
        while let Some(feat) = stack.pop() {
            for &imp in direct_implied_target_features(feat, arch) {
                if imp == req {
                    return true;
                }
                if !seen.contains(&imp) {
                    seen.push(imp);
                    stack.push(imp);
                }
            }
        }
        false
    }

    /// True if every feature in `self` is enabled by `other` (directly or via
    /// unambiguous target-feature implications).
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.is_subset_of_arch(other, None)
    }

    /// Like [`Self::is_subset_of`], using `arch` to disambiguate shared
    /// feature names (`"aes"`, `"sm4"`).
    pub fn is_subset_of_arch(&self, other: &Self, arch: Option<TargetArch>) -> bool {
        let has_negative = other.0.iter().any(|f| f.starts_with('-'));
        let allow_implied = !has_negative;
        for f in &self.0 {
            let req = f.as_str();
            if has_negative && other.0.iter().any(|o| o.strip_prefix('-') == Some(req)) {
                return false;
            }
            if !other.satisfied_by(req, arch, allow_implied) {
                return false;
            }
        }
        true
    }
}

/// AArch64 ISA extensions that affect instruction selection and late
/// optimization passes (`lse`, `crc`, `dotprod`, `fp16`), resolved from a
/// function's declared `target_features` including rustc/LLVM implications.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Aarch64Features {
    /// LSE atomic instructions (Armv8.1-A).
    pub lse: bool,
    /// Hardware CRC32 / CRC32C instructions.
    pub crc: bool,
    /// Dot product instructions (`udot`/`sdot`, FEAT_DotProd).
    pub dotprod: bool,
    /// Half-precision floating-point data processing (FEAT_FP16).
    pub fp16: bool,
}

impl Aarch64Features {
    /// Baseline features for a target: Apple Silicon guarantees ARMv8.4+
    /// (`lse`, `crc`, `dotprod`, `fp16`); Linux, Windows, and iOS/tvOS/watchOS
    /// device targets default to the ARMv8.0 baseline (`false`).
    #[inline]
    pub const fn baseline(apple_silicon: bool) -> Self {
        Self { lse: apple_silicon, crc: apple_silicon, dotprod: apple_silicon, fp16: apple_silicon }
    }

    /// The features a list of Rust AArch64 target feature names enables.
    pub fn from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        Self::resolve(Self::default(), names)
    }

    /// Resolves effective features starting from `base` with `names` from a
    /// function's `target_features` declaration.
    ///
    /// The list is not assumed to be closed under implication: architecture
    /// tiers (`v8.1a`..`v9.5a`) and implying extensions (`lse128`, `fhm`,
    /// `sve`, `sve2*`) enable the features they imply. Order-independent, as
    /// `TargetFeatures` is a sorted set: explicit negative entries (`-lse`,
    /// `-crc`, `-dotprod`, `-fp16`) always override `base` and positive
    /// entries to keep codegen fail-safe.
    pub fn resolve<'a>(base: Self, names: impl IntoIterator<Item = &'a str>) -> Self {
        let (mut on, mut off) = (base, Self::default());
        for raw in names {
            if let Some(neg) = raw.strip_prefix('-') {
                match neg {
                    "lse" => off.lse = true,
                    "crc" => off.crc = true,
                    "dotprod" => off.dotprod = true,
                    "fp16" => off.fp16 = true,
                    _ => {}
                }
                continue;
            }
            match raw.strip_prefix('+').unwrap_or(raw) {
                "lse" | "lse128" => on.lse = true,
                "crc" => on.crc = true,
                "dotprod" => on.dotprod = true,
                "fp16" | "fhm" | "sve" => on.fp16 = true,
                n if n.starts_with("sve2") => on.fp16 = true,
                // ARMv8.1-A .. ARMv8.3-A mandate FEAT_LSE and FEAT_CRC32.
                "v8.1a" | "v8.2a" | "v8.3a" => {
                    on.lse = true;
                    on.crc = true;
                }
                // ARMv8.4-A+ and ARMv9-A+ mandate FEAT_LSE, FEAT_CRC32, and FEAT_DotProd.
                "v8.4a" | "v8.5a" | "v8.6a" | "v8.7a" | "v8.8a" | "v8.9a" | "v9a" | "v9.1a" | "v9.2a" | "v9.3a"
                | "v9.4a" | "v9.5a" => {
                    on.lse = true;
                    on.crc = true;
                    on.dotprod = true;
                }
                _ => {}
            }
        }
        Self {
            lse: on.lse && !off.lse,
            crc: on.crc && !off.crc,
            dotprod: on.dotprod && !off.dotprod,
            fp16: on.fp16 && !off.fp16,
        }
    }

    /// The features `decl`'s `target_features` enable.
    #[inline]
    pub fn of_decl(decl: &FuncDecl) -> Self {
        Self::from_names(decl.target_features().iter().map(String::as_str))
    }

    /// The features `func`'s declaration enables (none if it is not declared).
    #[inline]
    pub fn of(decls: &ModuleDecls, func: &Function) -> Self {
        decls
            .func_by_name(&func.name)
            .map(|id| Self::of_decl(decls.func(id)))
            .unwrap_or_default()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmImport {
    pub module: String,
    pub name: String,
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum DataKind {
    /// Read-only constant data.
    ReadOnly,
    /// Writable initialized data.
    Writable,
    /// Zero-initialized writable data (contents bytes are ignored except length).
    Zeroed,
    /// A pointer table consumed by the Mach-O loader before main.
    MachOInitFuncs,
    /// An initializer table placed in __DATA_CONST.
    MachOConstInitFuncs,
    /// Thread-local data (initialized from contents).
    ThreadLocal,
    /// Tentative C storage. The linker takes the largest size and alignment
    /// requested by any object unless a definition provides the storage.
    Common,
}

impl DataDecl {
    /// Common storage cannot provide initial values or relocation slots.
    pub fn is_valid_common(&self) -> bool {
        self.kind == DataKind::Common
            && self.linkage == Linkage::Export
            && self.section.is_none()
            && self.align.is_power_of_two()
            && !self.bytes.is_empty()
            && self.bytes.iter().all(|&b| b == 0)
            && self.relocs.is_empty()
    }
}

impl DataKind {
    pub const fn is_macho_initializer(self) -> bool {
        matches!(self, Self::MachOInitFuncs | Self::MachOConstInitFuncs)
    }

    pub fn name(self) -> &'static str {
        match self {
            DataKind::ReadOnly => "rodata",
            DataKind::Writable => "data",
            DataKind::Zeroed => "bss",
            DataKind::Common => "common",
            DataKind::MachOInitFuncs => "macho_init_funcs",
            DataKind::MachOConstInitFuncs => "macho_const_init_funcs",
            DataKind::ThreadLocal => "tls",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "rodata" => DataKind::ReadOnly,
            "data" => DataKind::Writable,
            "bss" => DataKind::Zeroed,
            "common" => DataKind::Common,
            "macho_init_funcs" => DataKind::MachOInitFuncs,
            "macho_const_init_funcs" => DataKind::MachOConstInitFuncs,
            "tls" => DataKind::ThreadLocal,
            _ => return None,
        })
    }
}

/// The section name of a data object that is a load command instead: an
/// `LC_LINKER_OPTION` of a Mach-O object, with the arguments it gives the
/// linker (`-lswiftCore`, or `-framework` and `Foundation`) as its contents,
/// each ended by a NUL. Not the name of a section: those have a segment.
pub const LINKER_OPTION_SECTION: &str = "LC_LINKER_OPTION";

/// The pseudo-call that notes which asynchronous function a Swift frame runs
/// for (`llvm.swift.async.context.addr`): `(context: ptr)`. The code
/// generators write the context below the saved frame pointer, where
/// debuggers and crash reports look for it. Only a function with an
/// [`ArgPurpose::SwiftAsync`](crate::ArgPurpose::SwiftAsync) parameter has that place.
pub const SWIFT_ASYNC_CONTEXT: &str = "__forge_swift_async_context";
/// The absolute symbol of the Swift runtime whose address is what a frame with
/// an asynchronous context adds to the frame pointer it saves, for programs
/// that also run on systems that do not know such frames.
pub const SWIFT_ASYNC_FRAME_FLAG: &str = "swift_async_extendedFramePointerFlags";

/// A relocation inside a data object: an absolute pointer, or a 32-bit
/// distance.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct DataReloc {
    pub offset: u32,
    pub target: Symbol,
    pub addend: i64,
    /// The four bytes at `offset` hold `target + addend` minus the address of
    /// these bytes, as Swift's metadata does, instead of the address
    /// `target + addend` in a pointer-sized slot.
    #[serde(skip)]
    pub rel32: bool,
}

impl DataReloc {
    /// How many bytes it fills, with pointers of `ptr` bytes.
    pub fn size(&self, ptr: u32) -> u32 {
        if self.rel32 { 4 } else { ptr }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct DataDecl {
    pub name: String,
    pub linkage: Linkage,
    pub kind: DataKind,
    pub align: u32,
    /// Initial contents (pointer slots covered by `relocs` should be zero).
    #[serde(with = "serde_bytes")]
    pub bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
    /// Keep this definition in the object file and ask the linker to retain it
    /// (`#[used(linker)]` / ELF `SHF_GNU_RETAIN`).
    #[serde(skip)]
    pub used: bool,
    /// Keep this definition through IR optimization into the object file, while
    /// allowing the linker to garbage-collect it (`#[used(compiler)]`).
    #[serde(skip)]
    pub compiler_used: bool,
    /// A declaration requires hidden ELF visibility, even if another
    /// module supplies its definition when the modules are merged.
    #[serde(skip)]
    pub elf_hidden: bool,
    /// The frontend permits ELF string merging for this named constant.
    /// The writer checks the contents and the other members of the section.
    #[serde(skip)]
    pub mergeable_string: bool,
    /// Object section from `#[link_section]`, in the target's own syntax.
    #[serde(skip)]
    pub section: Option<String>,
    /// The key of the COMDAT group, as [`FuncDecl::comdat`]: the guard of an
    /// inline variable is in the group of the variable.
    #[serde(skip)]
    pub comdat: Option<Box<str>>,
}

/// An alternate symbol name pointing to the same storage as `target` (used for
/// externally implementable statics, where the foreign symbol must share the
/// exact address of the implementing static).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct DataAlias {
    pub name: String,
    pub target: DataId,
    pub linkage: Linkage,
    /// Where the symbol is inside `target`, in bytes (the address point of
    /// Swift's type metadata).
    #[serde(skip)]
    pub offset: u32,
}

/// Another symbol at the address of a function: the complete constructor of a
/// C++ class without virtual bases is often the base one (`C1` and `C2`).
///
/// The target is a definition other objects see and the object keeps: neither
/// `local` nor discardable. Its name never moves elsewhere, and no pass that
/// wants to know all its callers looks at it. Uses of the alias inside the
/// module name the target. A declaration with the name of the alias is an
/// import; the object writers give it the alias's symbol.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct FuncAlias {
    pub name: String,
    pub target: FuncId,
    pub linkage: Linkage,
}

impl FuncDecl {
    /// The key of the COMDAT group the definition is in, if any.
    pub fn group(&self) -> Option<&str> {
        group(&self.name, self.linkage, &self.comdat)
    }
    /// Does something outside the IR use this function? Not the copy of
    /// another object's ([`Linkage::AvailableExternally`]): that object has
    /// the definition, and the copy goes when nothing here calls it.
    pub fn is_root(&self) -> bool {
        self.used || (self.linkage != Linkage::Local && !self.linkage.is_discardable() && !self.linkage.is_available_externally())
    }
}

/// The key of the COMDAT group a definition is in: the one it has, or the name
/// of an ODR symbol.
fn group<'a>(name: &'a str, linkage: Linkage, comdat: &'a Option<Box<str>>) -> Option<&'a str> {
    if !linkage.is_definition() {
        return None;
    }
    comdat.as_deref().or(linkage.is_odr().then_some(name))
}

impl DataDecl {
    /// The key of the COMDAT group the definition is in, if any.
    pub fn group(&self) -> Option<&str> {
        group(&self.name, self.linkage, &self.comdat)
    }
    /// Does something outside the IR use this object (an exported symbol, a
    /// loader table, a section a linker or runtime walks)?
    pub fn is_root(&self) -> bool {
        (self.linkage != Linkage::Local && !self.linkage.is_discardable())
            || self.used
            || self.compiler_used
            || self.kind.is_macho_initializer()
            || self.section.is_some()
    }
}

/// Debug info verbosity level, mirroring rustc's `-C debuginfo=...`.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DebugLevel {
    /// Line tables and minimal subprogram DIEs (no linkage name, decl file/line, or variables).
    LineTablesOnly = 0,
    /// Subprogram metadata with linkage name and declaration location, without variable DIEs.
    Limited = 1,
    /// Full debug info including local variables, parameters, and type DIEs.
    #[default]
    Full = 2,
}

impl DebugLevel {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::LineTablesOnly),
            1 => Some(Self::Limited),
            2 => Some(Self::Full),
            _ => None,
        }
    }
}

/// Source-level debug information of a module: what the object writer
/// turns into DWARF line tables, variable DIEs, or CodeView symbols.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct DebugInfo {
    pub producer: String,
    /// Name of the compile unit.
    pub name: String,
    /// Directory the file names are relative to.
    pub comp_dir: String,
    pub files: Vec<String>,
    /// Sorted by function.
    pub funcs: Vec<DebugFunc>,
    /// Arguments and local variables, sorted by function.
    #[serde(default)]
    pub vars: Vec<DebugVar>,
    /// Requested debug info verbosity level.
    #[serde(default)]
    pub level: DebugLevel,
}

impl DebugInfo {
    /// Returns whether `vars` contains any entry for `func`.
    pub fn has_vars_for(&self, func: FuncId) -> bool {
        if self.vars.is_empty() {
            return false;
        }
        if self.vars.len() <= 32 {
            return self.vars.iter().any(|v| v.func == func);
        }
        let i = self.vars.partition_point(|v| v.func < func);
        self.vars.get(i).is_some_and(|v| v.func == func)
    }

    /// Invokes `f` for every debug variable belonging to `func`.
    pub fn for_each_var(&self, func: FuncId, mut f: impl FnMut(&DebugVar)) {
        if self.vars.is_empty() {
            return;
        }
        if self.vars.len() <= 32 {
            for v in &self.vars {
                if v.func == func {
                    f(v);
                }
            }
            return;
        }
        let start = self.vars.partition_point(|v| v.func < func);
        for v in &self.vars[start..] {
            if v.func != func {
                break;
            }
            f(v);
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct DebugFunc {
    pub func: FuncId,
    /// Source-level name.
    pub name: String,
    pub linkage_name: String,
    /// Index into [`DebugInfo::files`].
    pub file: u32,
    /// Line of the definition (1-based; 0: unknown).
    pub line: u32,
}

/// Source-level type category for debug variable emission across DWARF and
/// CodeView.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DebugTypeKind {
    /// Signed integer (`i8`..`i128`, `isize`).
    Signed = 0,
    /// Unsigned integer (`u8`..`u128`, `usize`).
    Unsigned = 1,
    /// IEEE floating-point (`f16`, `f32`, `f64`, `f128`).
    Float = 2,
    /// Boolean (`bool`).
    Bool = 3,
    /// Unicode scalar value (`char`).
    Char = 4,
    /// Thin pointer, reference, or function pointer.
    Pointer = 5,
    /// Zero-sized unit or empty type.
    Unit = 6,
    /// Composite aggregate (struct, enum, tuple, array, wide pointer).
    Composite = 7,
}

impl DebugTypeKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Signed),
            1 => Some(Self::Unsigned),
            2 => Some(Self::Float),
            3 => Some(Self::Bool),
            4 => Some(Self::Char),
            5 => Some(Self::Pointer),
            6 => Some(Self::Unit),
            7 => Some(Self::Composite),
            _ => None,
        }
    }
}

/// An argument or local variable of a function: its source name and type,
/// and the stack slot it lives in (the backend turns the slot into a
/// frame offset when the object is written).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct DebugVar {
    pub func: FuncId,
    /// Source-level name.
    pub name: String,
    /// Source-level type name.
    pub type_name: String,
    /// Size of the type in bytes.
    pub type_size: u32,
    /// Source-level type category.
    pub type_kind: DebugTypeKind,
    /// Index into [`DebugInfo::files`].
    pub file: u32,
    /// Line of the declaration (1-based; 0: unknown).
    pub line: u32,
    /// `true` for a function argument.
    pub arg: bool,
    /// Index of the stack slot holding the variable (none: no location).
    pub slot: Option<u32>,
    /// Byte offset of the variable in that slot.
    pub offset: i64,
}

/// Splits the name of a fragment that hot/cold splitting moved out of a
/// function, `<function>.cold.<N>`, into the function's name and `<N>`.
pub fn cold_fragment_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.trim_end_matches(|c: char| c.is_ascii_digit());
    let function = rest.strip_suffix(".cold.")?;
    (rest.len() < name.len() && !function.is_empty()).then_some((function, &name[rest.len()..]))
}

/// A source location in 64 bits: file index (28 bits: a whole program has
/// the files of all its crates), line (24 bits) and column (12 bits, in
/// bytes). Lines and columns are 1-based; zero means no location. An
/// oversized file index makes the whole location unknown, an oversized
/// line saturates at the largest 24-bit value, and an oversized column
/// becomes unknown.
#[inline]
pub fn pack_loc(file: u32, line: u32, col: u32) -> u64 {
    if file >= 1 << FILE_BITS {
        return 0;
    }
    let line = line.min((1 << LINE_BITS) - 1);
    let col = if col >= 1 << COL_BITS { 0 } else { col };
    u64::from(file) << (LINE_BITS + COL_BITS) | u64::from(line) << COL_BITS | u64::from(col)
}

const FILE_BITS: u32 = 28;
const LINE_BITS: u32 = 24;
const COL_BITS: u32 = 12;

/// A location of the format before columns (32 bits: file index in 14
/// bits, line in 18) as a [`pack_loc`] location, without a column. The
/// sidecars and the text written then are still read.
#[inline]
pub fn legacy_loc(old: u32) -> u64 {
    if old == 0 { 0 } else { pack_loc(old >> 18, old & ((1 << 18) - 1), 0) }
}

/// File index, line and column of a [`pack_loc`] location.
#[inline]
pub fn unpack_loc(loc: u64) -> (u32, u32, u32) {
    ((loc >> (LINE_BITS + COL_BITS)) as u32, (loc >> COL_BITS) as u32 & ((1 << LINE_BITS) - 1), loc as u32 & ((1 << COL_BITS) - 1))
}

/// Declarations of everything a module can reference. Shared read-only by
/// all function compilations, so codegen can run on many threads at once.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct ModuleDecls {
    pub funcs: Vec<FuncDecl>,
    pub datas: Vec<DataDecl>,
    /// Alternate symbols aliasing an existing data definition.
    #[serde(skip)]
    pub data_aliases: Vec<DataAlias>,
    /// Alternate symbols of functions, by increasing name after a merge.
    #[serde(skip)]
    pub func_aliases: Vec<FuncAlias>,
    /// Symbols the object names although nothing in it uses them, so that the
    /// linker loads what defines them (`.globl` in a module's assembly).
    #[serde(skip)]
    pub undefined: Vec<String>,
    /// Panics unwind (`panic=unwind`): a call may leave its caller through
    /// an unwind edge ([`InstData::Invoke`](crate::InstData::Invoke)) or,
    /// without one, straight out of the function, unless the callee is
    /// `nounwind`. When false (the default) no call unwinds.
    pub unwind: bool,
    /// A `trap` right after the call of a `noreturn` function takes no
    /// code (what LLVM does for Rust: `NoTrapAfterNoreturn`). When false
    /// (the default) a callee that returns anyway runs into the trap.
    pub no_trap_after_noreturn: bool,
    /// `trap 1` marks a point the program never reaches (Rust's
    /// `unreachable`): a `switch` whose default only is that trap need not
    /// test for it. When false (the default) the trap is reached.
    pub unreachable_traps: bool,
    /// The crate may not call the C memory routines it did not call itself
    /// (`#![no_builtins]`, and `compiler_builtins`, which defines them): no
    /// pass turns a loop or stores into a `memcpy`, `memmove` or `memset`
    /// ([`InstData::MemOp`](crate::InstData::MemOp)), where the routine may
    /// be the function being optimized or call into it. When false (the
    /// default) they may.
    ///
    /// Also set for a module of an ordinary crate that holds code of such a
    /// crate (a generic it instantiates, a function rustc inlined). A
    /// `no_builtins` library never enters LTO, but such a module does, and so
    /// does a `no_builtins` executable: a merged module has the flag when any
    /// of its parts has it.
    #[serde(skip)]
    pub no_builtins: bool,
    /// Probe large stack frames at most 4 KiB apart even on targets whose
    /// guard page is larger. Kept for the whole module across inlining.
    #[serde(skip)]
    pub probe_stack_4k: bool,
    /// Floating-point `fadd` and `fmul` may commute their operands even when
    /// both could be NaN (Rust RFC 3514 leaves arithmetic NaN sign and
    /// payload unspecified). When false (the default), strict IEEE-754
    /// destination-NaN ordering is preserved unless an operand is known
    /// non-NaN.
    #[serde(skip)]
    pub commute_float_nans: bool,
    /// `fmin` and `fmax` of two zeros of opposite signs may give either one
    /// (Rust's `f32::min` and `f32::max`). When false (the default), -0 is
    /// less than +0. Only x86-64 reads it: the instructions of the other
    /// targets order the zeros.
    #[serde(skip)]
    pub unordered_float_zeros: bool,
    /// The integers that the code assembles from narrower loads side by side
    /// may be read at once, as GCC and Clang do in C. When false (the
    /// default), a store may just have written one of the parts, and most of
    /// them stay apart: the wide load would wait for that store. Says nothing
    /// about floating point, unlike `commute_float_nans`.
    #[serde(skip)]
    pub join_loads: bool,
    /// The personality routine of functions with landing pads
    /// (`rust_eh_personality` when not set).
    pub personality: Option<FuncId>,
    /// The module is a whole program (the whole-program mode linked every
    /// Rust crate into it): interprocedural passes that only pay off with
    /// most functions local run.
    pub whole_program: bool,
    /// After [`merge_modules`], by function: the number (in the merge) of
    /// the module its body comes from; [`HOME_SHARED`] when several modules
    /// had a body for it (copies of an `#[inline]` function, weak
    /// duplicates); `u32::MAX` without a body. Empty otherwise. See
    /// [`ModuleDecls::from_another_module`].
    pub home: Vec<u32>,
    /// Whether pointers in this module are 32-bit (`Type::I32`) instead of 64-bit (`Type::I64`).
    #[serde(skip)]
    pub ptr_32: bool,
    /// wasm32: the optional WebAssembly features the module may use, the
    /// enabled target features among [`WasmFeatures::ALL`]. They agree with
    /// `cfg(target_feature)`. See [`ModuleDecls::wasm_simd`] for
    /// [`WasmFeatures::SIMD128`].
    #[serde(skip)]
    pub wasm_features: WasmFeatures,
    /// Enables x86-64-specific cost decisions in the optimizer.
    #[serde(skip)]
    pub x86_64: bool,
    /// Marks an AArch64 target (used for arch-specific target-feature
    /// implications such as `aes -> neon` and `sm4 -> neon`).
    #[serde(skip)]
    pub aarch64: bool,
    /// The backend sums bytes into 32-bit lanes in one instruction (AArch64
    /// DotProd). Set from the target by the driver, off otherwise.
    #[serde(skip)]
    pub dot_product: bool,
    /// Unwinding goes through MSVC C++ EH funclets (`*-windows-msvc`): the
    /// backend runs handler and cleanup code as separate funclets
    /// (`forge_codegen::wineh`), and the optimizer keeps to the shapes they
    /// can express.
    #[serde(skip)]
    pub msvc_eh: bool,
    /// Source-level debug information (`-Cdebuginfo`); `None` without it.
    pub debug: Option<Box<DebugInfo>>,
    #[serde(skip)]
    func_names: NameIndex,
    #[serde(skip)]
    data_names: NameIndex,
}

/// [`ModuleDecls::home`] of a function several modules defined.
pub const HOME_SHARED: u32 = u32::MAX - 1;

/// The functions that return the address of `errno` in the C libraries forge
/// targets.
pub const ERRNO_ACCESSORS: [&str; 5] = ["__errno_location", "__error", "_errno", "___errno", "__errno"];
const _: () = assert!(ERRNO_ACCESSORS.len() <= u8::BITS as usize);

impl ModuleDecls {
    #[inline]
    pub fn ptr_ty(&self) -> Type {
        if self.ptr_32 { Type::I32 } else { Type::I64 }
    }

    /// Target architecture for target-feature implication checks.
    /// Returns `Some(TargetArch::X86_64)` on x86-64, `Some(TargetArch::AArch64)`
    /// on aarch64, and `None` on wasm32 or unknown targets.
    #[inline]
    pub fn target_arch(&self) -> Option<TargetArch> {
        if self.x86_64 {
            Some(TargetArch::X86_64)
        } else if self.aarch64 {
            Some(TargetArch::AArch64)
        } else {
            None
        }
    }

    /// wasm32: the module may use SIMD128 beyond what its source asked for
    /// (the vectorizers run). True when `simd128` is an enabled target
    /// feature ([`WasmFeatures::SIMD128`] of
    /// [`wasm_features`](Self::wasm_features)), so it agrees with
    /// `cfg(target_feature = "simd128")`.
    #[inline]
    pub fn wasm_simd(&self) -> bool {
        self.wasm_features.contains(WasmFeatures::SIMD128)
    }

    #[inline]
    pub fn ptr_bytes(&self) -> u32 {
        if self.ptr_32 { 4 } else { 8 }
    }

    /// In a merged module: the module that defined `caller` only had a
    /// declaration of `callee`, whose body another module brought. Nothing
    /// could inline that call before the merge.
    pub fn from_another_module(&self, caller: FuncId, callee: FuncId) -> bool {
        match (self.home.get(caller.index()), self.home.get(callee.index())) {
            (Some(&a), Some(&b)) => a != b && a < HOME_SHARED && b < HOME_SHARED,
            _ => false,
        }
    }

    /// Declares a function, or returns the existing declaration with this name.
    /// A definition linkage upgrades an existing `Import`.
    pub fn declare_func(&mut self, name: &str, sig: Signature, linkage: Linkage) -> FuncId {
        let hash = hash_name(name);
        let funcs = &self.funcs;
        if let Some(id) = self.func_names.get_with_hash(name, hash, |i| funcs[i].name.as_str()).map(FuncId) {
            let d = &mut self.funcs[id.index()];
            if linkage.supersedes(d.linkage) {
                d.linkage = linkage;
                d.sig = sig;
            } else if linkage.is_weak() && d.linkage.is_weak() {
                d.linkage = d.linkage.merge_weak(linkage);
            }
            return id;
        }
        let id = FuncId::new(self.funcs.len());
        self.funcs.push(FuncDecl {
            name: name.to_string(),
            sig,
            linkage,
            inline: InlineHint::None,
            cold: false,
            noreturn: false,
            nounwind: false,
            drop_glue: false,
            nocapture: 0,
            wasm_import: None,
            target_features: None,
            explicit_target_features: false,
            align: 0,
            addr_significant: false,
            used: false,
            comdat: None,
        });
        self.func_names.insert_unique_with_hash(hash, id.0);
        id
    }

    pub fn declare_data(&mut self, name: &str, linkage: Linkage, kind: DataKind) -> DataId {
        let hash = hash_name(name);
        let datas = &self.datas;
        if let Some(id) = self.data_names.get_with_hash(name, hash, |i| datas[i].name.as_str()).map(DataId) {
            let d = &mut self.datas[id.index()];
            if linkage.supersedes(d.linkage) {
                d.linkage = linkage;
                d.kind = kind;
            } else if linkage.is_weak() && d.linkage.is_weak() {
                d.linkage = d.linkage.merge_weak(linkage);
            }
            return id;
        }
        let id = DataId::new(self.datas.len());
        self.datas.push(DataDecl {
            name: name.to_string(),
            linkage,
            kind,
            align: 1,
            bytes: Vec::new(),
            relocs: Vec::new(),
            used: false,
            compiler_used: false,
            elf_hidden: false,
            mergeable_string: false,
            section: None,
            comdat: None,
        });
        self.data_names.insert_unique_with_hash(hash, id.0);
        id
    }

    /// Adds a symbol alias targeting `target`, or upgrades an existing alias
    /// with the same name when `linkage` has higher linker precedence. The
    /// object keeps the target.
    pub fn add_data_alias(&mut self, name: &str, target: DataId, linkage: Linkage) {
        self.add_data_alias_at(name, target, 0, linkage);
    }

    /// [`Self::add_data_alias`] for a symbol `offset` bytes inside `target`.
    pub fn add_data_alias_at(&mut self, name: &str, target: DataId, offset: u32, linkage: Linkage) {
        let d = &mut self.datas[target.index()];
        d.linkage = d.linkage.kept();
        if let Some(existing) = self.data_aliases.iter_mut().find(|a| a.name == name) {
            if linkage.supersedes(existing.linkage) {
                existing.target = target;
                existing.linkage = linkage;
                existing.offset = offset;
            }
            return;
        }
        self.data_aliases.push(DataAlias { name: name.to_string(), target, linkage, offset });
    }

    /// Adds the symbol `name` at the address of `target`, which the object
    /// then keeps. A symbol that is there already keeps its target (two
    /// objects with the same aliases have the same functions), and the
    /// linkage that promises more.
    pub fn add_func_alias(&mut self, name: &str, target: FuncId, linkage: Linkage) {
        let d = &mut self.funcs[target.index()];
        debug_assert!(d.linkage != Linkage::Local && linkage != Linkage::Local, "{name}: an alias, or its target, is local");
        d.linkage = d.linkage.kept();
        match self.func_aliases.iter_mut().find(|a| a.name == name) {
            Some(a) if linkage.supersedes(a.linkage) => (a.target, a.linkage) = (target, linkage),
            Some(a) if linkage.is_weak() && a.linkage.is_weak() => a.linkage = a.linkage.merge_weak(linkage),
            Some(_) => {}
            None => self.func_aliases.push(FuncAlias { name: name.to_string(), target, linkage }),
        }
    }

    /// Gives a function of this module another name and linkage. False when
    /// the name is taken.
    pub fn redeclare_func(&mut self, id: FuncId, name: &str, linkage: Linkage) -> bool {
        if self.func_by_name(name).is_some() || self.data_by_name(name).is_some() {
            return false;
        }
        self.rename_func(id, name.to_string());
        self.funcs[id.index()].linkage = linkage;
        true
    }

    /// Gives a data object of this module another name and linkage. False when
    /// the name is taken.
    pub fn redeclare_data(&mut self, id: DataId, name: &str, linkage: Linkage) -> bool {
        if self.func_by_name(name).is_some() || self.data_by_name(name).is_some() {
            return false;
        }
        self.rename_data(id, name.to_string());
        self.datas[id.index()].linkage = linkage;
        true
    }

    /// Whether only the wire format since `forge-lto 9` can say what is in
    /// this module. A module that does not need it is written as it always
    /// was: the bytes of Rust's sidecars, and the cache keys made of them, do
    /// not change.
    pub fn needs_wire_9(&self) -> bool {
        let new = |l: Linkage| l.is_odr() || l == Linkage::WeakHidden || l.is_available_externally();
        !self.func_aliases.is_empty()
            || !self.undefined.is_empty()
            || self.join_loads
            || self.no_builtins
            || self.funcs.iter().any(|f| new(f.linkage) || f.comdat.is_some())
            || self.datas.iter().any(|d| new(d.linkage) || d.comdat.is_some())
            || self.data_aliases.iter().any(|a| new(a.linkage))
    }

    /// Defines (or redefines) the contents of a data object.
    pub fn define_data(&mut self, id: DataId, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) {
        let d = &mut self.datas[id.index()];
        d.align = align.max(1);
        d.bytes = bytes;
        d.relocs = relocs;
    }

    /// The frame-address pseudo-op, if declared in this module.
    pub fn frame_address(&self) -> Option<FuncId> {
        self.func_by_name(crate::x86_intrinsic::FRAME_ADDRESS)
    }

    pub fn func_by_name(&self, name: &str) -> Option<FuncId> {
        let funcs = &self.funcs;
        let found = self.func_names.get(name, |i| funcs[i].name.as_str()).map(FuncId);
        crate::body_cache::note_lookup(name, found.map(Symbol::Func));
        found
    }
    /// Which of libc's `errno` accessors this module defines itself, one bit
    /// for each [`ERRNO_ACCESSORS`] entry. A module that defines one may keep
    /// `errno` in a data or TLS object of its own, so alias analysis asks this
    /// about the module, not about a symbol a body names, and the function
    /// cache has it in every key.
    pub fn errno_accessors_defined(&self) -> u8 {
        // Not `func_by_name`: every cache key has the answer, so this must
        // not count as a lookup of the body being compiled.
        let funcs = &self.funcs;
        let defined = |name: &str| {
            self.func_names.get(name, |i| funcs[i].name.as_str()).is_some_and(|id| funcs[id as usize].linkage.is_definition())
        };
        ERRNO_ACCESSORS.iter().enumerate().fold(0, |bits, (i, name)| bits | (defined(name) as u8) << i)
    }
    pub fn data_by_name(&self, name: &str) -> Option<DataId> {
        let datas = &self.datas;
        let found = self.data_names.get(name, |i| datas[i].name.as_str()).map(DataId);
        crate::body_cache::note_lookup(name, found.map(Symbol::Data));
        found
    }
    /// Rebuilds the name-lookup maps from `funcs` and `datas` (e.g. after deserialization).
    pub fn rebuild_indices(&mut self) {
        self.func_names.clear();
        self.func_names.reserve(self.funcs.len());
        let funcs = &self.funcs;
        for (i, f) in funcs.iter().enumerate() {
            self.func_names.insert(&f.name, i as u32, |j| funcs[j].name.as_str());
        }
        self.data_names.clear();
        self.data_names.reserve(self.datas.len());
        let datas = &self.datas;
        for (i, d) in datas.iter().enumerate() {
            self.data_names.insert(&d.name, i as u32, |j| datas[j].name.as_str());
        }
    }
    /// Can a call of `id` unwind?
    #[inline]
    pub fn may_unwind(&self, id: FuncId) -> bool {
        self.unwind && !self.funcs[id.index()].nounwind
    }
    #[inline]
    pub fn func(&self, id: FuncId) -> &FuncDecl {
        &self.funcs[id.index()]
    }
    #[inline]
    pub fn data(&self, id: DataId) -> &DataDecl {
        &self.datas[id.index()]
    }
    pub fn symbol_name(&self, s: Symbol) -> &str {
        match s {
            Symbol::Func(f) => &self.funcs[f.index()].name,
            Symbol::Data(d) => &self.datas[d.index()].name,
        }
    }
    /// Anonymous private data object with a unique name.
    pub fn anon_data(&mut self, kind: DataKind, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) -> DataId {
        self.numbered_data("__forge_anon.", kind, align, bytes, relocs)
    }
    /// Anonymous read-only constant whose address identifies nothing (a C
    /// string literal): equal ones may become one object, and objects have no
    /// symbol for it.
    pub fn anon_const(&mut self, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) -> DataId {
        self.numbered_data("__forge_alloc.", DataKind::ReadOnly, align, bytes, relocs)
    }
    fn numbered_data(&mut self, prefix: &str, kind: DataKind, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) -> DataId {
        // Merged modules may already hold any number.
        let name = (self.datas.len()..)
            .map(|n| format!("{prefix}{n}"))
            .find(|n| self.data_by_name(n).is_none())
            .unwrap();
        let id = self.declare_data(&name, Linkage::Local, kind);
        self.define_data(id, align, bytes, relocs);
        id
    }
}

/// A compilation unit: declarations plus function bodies.
#[derive(serde::Serialize, Clone, Debug, Default)]
pub struct Module {
    pub decls: ModuleDecls,
    /// Indexed by `FuncId`; `None` for imports and not-yet-defined functions.
    /// Boxed so `None` slots cost 8 bytes (null-pointer optimization) instead of
    /// `size_of::<Function>()` (~592 bytes) on sparse whole-program modules.
    pub bodies: Vec<Option<Box<Function>>>,
}

impl Module {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn declare_func(&mut self, name: &str, sig: Signature, linkage: Linkage) -> FuncId {
        let id = self.decls.declare_func(name, sig, linkage);
        if self.bodies.len() <= id.index() {
            self.bodies.resize_with(id.index() + 1, || None);
        }
        id
    }

    pub fn declare_data(&mut self, name: &str, linkage: Linkage, kind: DataKind) -> DataId {
        self.decls.declare_data(name, linkage, kind)
    }

    pub fn define_func(&mut self, id: FuncId, body: Function) {
        if self.bodies.len() <= id.index() {
            self.bodies.resize_with(id.index() + 1, || None);
        }
        self.bodies[id.index()] = Some(Box::new(body));
    }

    pub fn body(&self, id: FuncId) -> Option<&Function> {
        self.bodies.get(id.index()).and_then(|b| b.as_deref())
    }

    pub fn body_mut(&mut self, id: FuncId) -> Option<&mut Function> {
        self.bodies.get_mut(id.index()).and_then(|b| b.as_deref_mut())
    }

    /// Iterates defined functions.
    pub fn defined_funcs(&self) -> impl Iterator<Item = (FuncId, &Function)> {
        self.bodies.iter().enumerate().filter_map(|(i, b)| b.as_deref().map(|b| (FuncId::new(i), b)))
    }
}

impl ModuleDecls {
    /// Makes the imported function `from` name the symbol `to` instead
    /// (a wrapper known to only forward to `to`). Nothing happens when
    /// `from` is not an import of this module or `to` is already declared.
    pub fn redirect_import(&mut self, from: &str, to: &str) -> bool {
        let Some(id) = self.func_by_name(from) else { return false };
        if self.funcs[id.index()].linkage != Linkage::Import || self.func_by_name(to).is_some() {
            return false;
        }
        self.rename_func(id, to.to_string());
        true
    }
    /// Renames a declaration (references are by id, so they stay valid).
    fn rename_func(&mut self, id: FuncId, name: String) {
        let old = std::mem::replace(&mut self.funcs[id.index()].name, name);
        self.func_names.remove(&old, id.0);
        let funcs = &self.funcs;
        self.func_names.insert(&funcs[id.index()].name, id.0, |i| funcs[i].name.as_str());
    }
    fn rename_data(&mut self, id: DataId, name: String) {
        let old = std::mem::replace(&mut self.datas[id.index()].name, name);
        self.data_names.remove(&old, id.0);
        let datas = &self.datas;
        self.data_names.insert(&datas[id.index()].name, id.0, |i| datas[i].name.as_str());
    }
    fn push_func_unique(&mut self, d: FuncDecl) -> FuncId {
        let hash = hash_name(&d.name);
        self.push_func_unique_hash(d, hash)
    }
    fn push_func_unique_hash(&mut self, d: FuncDecl, hash: u64) -> FuncId {
        let id = FuncId::new(self.funcs.len());
        self.funcs.push(d);
        self.func_names.insert_unique_with_hash(hash, id.0);
        id
    }
    fn push_data_unique(&mut self, d: DataDecl) -> DataId {
        let hash = hash_name(&d.name);
        self.push_data_unique_hash(d, hash)
    }
    fn push_data_unique_hash(&mut self, d: DataDecl, hash: u64) -> DataId {
        let id = DataId::new(self.datas.len());
        self.datas.push(d);
        self.data_names.insert_unique_with_hash(hash, id.0);
        id
    }
}

/// During a merge, names stay occupied: renaming a local is immediately
/// followed by installing the new symbol at its former name. Resume suffix
/// searches where the previous collision with this base stopped.
fn fresh_name<'a>(
    occupied: &NameIndex,
    name_of: impl Fn(usize) -> &'a str,
    next: &mut FxHashMap<String, usize>,
    base: &str,
) -> String {
    let suffix = match next.get_mut(base) {
        Some(k) => k,
        None => next.entry(base.to_owned()).or_insert(1),
    };
    loop {
        let name = format!("{base}.m{suffix}");
        *suffix += 1;
        if !occupied.contains(&name, &name_of) {
            return name;
        }
    }
}

/// Rewrites live direct `Call`s whose callee's original signature differs from
/// the merged declaration's signature into `symbol_addr` + `call_indirect`
/// carrying the original call-site signature, preserving instruction indices
/// (results, uses, and `invoke` adjacency).
fn indirect_mismatched_calls(
    body: &mut Function,
    mut target_and_sig: impl FnMut(FuncId) -> Option<(FuncId, Signature)>,
) {
    let ptr_ty = body.ptr_ty();
    for bi in 0..body.layout.len() {
        let b = body.layout[bi];
        let mut k = 0;
        while k < body.blocks[b.index()].insts.len() {
            let inst = body.blocks[b.index()].insts[k];
            if let crate::InstData::Call { callee, args } = *body.inst(inst)
                && let Some((target, sig)) = target_and_sig(callee)
            {
                let sig_ref = body.import_signature(sig);
                let addr_inst = body.make_inst(
                    crate::InstData::SymbolAddr { sym: Symbol::Func(target), offset: 0 },
                    &[ptr_ty],
                );
                body.copy_loc(inst, addr_inst);
                let addr = body.first_result(addr_inst);
                *body.inst_mut(inst) = crate::InstData::CallIndirect { sig: sig_ref, callee: addr, args };
                body.blocks[b.index()].insts.insert(k, addr_inst);
                k += 2;
                continue;
            }
            k += 1;
        }
    }
}

fn remap_body(
    body: &mut Function,
    target_name: &str,
    fmap: &[FuncId],
    dmap: &[DataId],
    identity_map: bool,
    mismatched_in: &FxHashMap<FuncId, Signature>,
    placed: &mut BitSet,
) {
    let orig_insts_len = body.insts.len();
    let live_insts: usize = body.layout.iter().map(|b| body.blocks[b.index()].insts.len()).sum();
    if !mismatched_in.is_empty() {
        indirect_mismatched_calls(body, |callee| {
            mismatched_in.get(&callee).map(|sig| (fmap[callee.index()], sig.clone()))
        });
    }
    let map_sym = |s: Symbol| match s {
        Symbol::Func(f) => Symbol::Func(fmap[f.index()]),
        Symbol::Data(d) => Symbol::Data(dmap[d.index()]),
    };
    if live_insts == orig_insts_len {
        if !identity_map {
            for inst in &mut body.insts[..orig_insts_len] {
                match inst {
                    crate::InstData::Call { callee, .. } => *callee = fmap[callee.index()],
                    crate::InstData::SymbolAddr { sym, .. } => *sym = map_sym(*sym),
                    crate::InstData::TlsAddr { data } => *data = dmap[data.index()],
                    _ => {}
                }
            }
        }
    } else {
        // DCE leaves instruction slots behind. Their symbols may already
        // have been removed from the declaration tables.
        placed.reset(orig_insts_len);
        for &b in &body.layout {
            for &inst in &body.blocks[b.index()].insts {
                if inst.index() < orig_insts_len {
                    placed.insert(inst.index());
                }
            }
        }
        for (slot, inst) in body.insts[..orig_insts_len].iter_mut().enumerate() {
            if !placed.contains(slot) {
                if matches!(
                    inst,
                    crate::InstData::Call { .. }
                        | crate::InstData::SymbolAddr { .. }
                        | crate::InstData::TlsAddr { .. }
                ) {
                    *inst = crate::InstData::Trap { code: crate::TrapCode(0) };
                }
                continue;
            }
            if !identity_map {
                match inst {
                    crate::InstData::Call { callee, .. } => *callee = fmap[callee.index()],
                    crate::InstData::SymbolAddr { sym, .. } => *sym = map_sym(*sym),
                    crate::InstData::TlsAddr { data } => *data = dmap[data.index()],
                    _ => {}
                }
            }
        }
    }
    if !identity_map && let Some(eh) = &mut body.eh {
        for t in &mut eh.types {
            *t = dmap[t.index()];
        }
    }
    if body.name != target_name {
        body.name.clear();
        body.name.push_str(target_name);
    }
}

/// Whether the calls of a symbol that two modules declare never unwind.
/// `kept` is the declaration that stays; each one comes with whether calls
/// unwind in its module ([`ModuleDecls::unwind`]).
///
/// A strong definition knows its body and settles it. Any other declaration
/// only speaks for the calls of its own module: one crate may call an
/// `extern "C-unwind"` function that another one declares `extern "C"`, and
/// the landing pads of the first must stay. One declaration that may unwind
/// is therefore enough. A weak definition is no better than an import here:
/// the linker may pick another one that unwinds. A module where calls do not
/// unwind leaves `nounwind` unset, which says nothing.
fn merged_nounwind((kept, kept_unwinds): (&FuncDecl, bool), (other, other_unwinds): (&FuncDecl, bool)) -> bool {
    if kept.linkage.is_strong_definition() {
        return kept.nounwind;
    }
    let may_unwind = (kept_unwinds && !kept.nounwind) || (other_unwinds && !other.nounwind);
    !may_unwind && (kept.nounwind || other.nounwind)
}

/// Like [`merged_nounwind`], for `noreturn`: a crate that only calls the
/// symbol where it diverges may declare it `-> !`, and another one read what
/// the call wrote. Left unset, it always means that calls may return.
fn merged_noreturn(kept: &FuncDecl, other: &FuncDecl) -> bool {
    kept.noreturn && (other.noreturn || kept.linkage.is_strong_definition())
}

/// Links several modules into one, as the static linker would, so the
/// optimizer sees every body of a crate at once.
///
/// * Symbols with the same name are unified: an import resolves to the
///   definition from another module; duplicate `weak` definitions keep one.
/// * `local` symbols never clash: copies of the same mangled function are
///   deduplicated, anything else is renamed.
///
/// With debug info, the result has one table of files (the ones a kept
/// function names, by their full path) and the kept functions' entries.
pub fn merge_modules(mods: Vec<Module>) -> Module {
    try_merge_modules(mods).unwrap_or_else(|err| panic!("{err}"))
}

/// Like [`merge_modules`], reporting incompatible inputs as an error.
pub fn try_merge_modules(mods: Vec<Module>) -> Result<Module, String> {
    let mut out = Module::new();
    out.decls.ptr_32 = mods.first().is_some_and(|m| m.decls.ptr_32);
    // The union: code that needs a feature keeps it wherever it ends up.
    // An `atomics` module in particular reaches its thread-locals through
    // `__tls_base` and its atomic operations must stay atomic, so the
    // merged module must not lose the feature to the order of its inputs.
    out.decls.wasm_features = mods.iter().fold(WasmFeatures::empty(), |all, m| all | m.decls.wasm_features);
    // Conservative AND: only allow commuting NaN payloads when every input
    // module opts in, so a strict module cannot lose NaN operand ordering.
    out.decls.commute_float_nans = !mods.is_empty() && mods.iter().all(|m| m.decls.commute_float_nans);
    // The same for the order of zeros in `fmin` and `fmax`.
    out.decls.unordered_float_zeros = !mods.is_empty() && mods.iter().all(|m| m.decls.unordered_float_zeros);
    // And for wide loads: what is linked with Rust follows the rule of Rust.
    out.decls.join_loads = !mods.is_empty() && mods.iter().all(|m| m.decls.join_loads);
    if mods.iter().any(|m| {
        m.decls.ptr_32 != out.decls.ptr_32
            || m.bodies.iter().flatten().any(|body| body.ptr_32 != out.decls.ptr_32)
    }) {
        return Err("cannot merge Forge modules with different pointer widths".into());
    }
    let mut files: FxHashMap<String, u32> = FxHashMap::default();
    let mut func_aliases: Vec<FuncAlias> = Vec::new();
    let mut home: Vec<u32> = Vec::new();
    let mut func_suffix = FxHashMap::default();
    let mut data_suffix = FxHashMap::default();
    let mut placed = BitSet::default();
    let functions = mods.iter().map(|m| m.defined_funcs().count()).sum();
    let data = mods.iter().map(|m| m.decls.datas.iter().filter(|d| d.linkage == Linkage::Local).count()).sum();
    out.decls.funcs.reserve(functions);
    out.decls.func_names.reserve(functions);
    out.bodies.reserve(functions);
    out.decls.datas.reserve(data);
    out.decls.data_names.reserve(data);
    for (number, m) in mods.into_iter().enumerate() {
        let Module { mut decls, mut bodies } = m;
        let debug = decls.debug.take();
        if let Some(d) = &debug {
            match &mut out.decls.debug {
                None => {
                    out.decls.debug = Some(Box::new(DebugInfo {
                        producer: d.producer.clone(),
                        name: d.name.clone(),
                        comp_dir: d.comp_dir.clone(),
                        level: d.level,
                        ..Default::default()
                    }));
                }
                Some(od) => {
                    od.level = od.level.max(d.level);
                }
            }
        }
        // This module's file numbers in the result (`u32::MAX`: not seen yet).
        let mut file_map: Vec<u32> = vec![u32::MAX; debug.as_ref().map_or(0, |d| d.files.len())];
        let (out_unwinds, unwinds) = (out.decls.unwind, decls.unwind);
        out.decls.unwind |= unwinds;
        out.decls.no_trap_after_noreturn |= decls.no_trap_after_noreturn;
        out.decls.unreachable_traps |= decls.unreachable_traps;
        out.decls.no_builtins |= decls.no_builtins;
        out.decls.probe_stack_4k |= decls.probe_stack_4k;
        // Function declarations: moved into the result, not copied (a
        // whole program is half a million of them, most seen first here).
        let funcs = std::mem::take(&mut decls.funcs);
        // A producer can leave trailing imports out of the body table.
        // Never allocate a Function-sized slot just to discover it is empty.
        bodies.truncate(funcs.len());
        let mut fmap = Vec::with_capacity(funcs.len());
        let mut fmap_is_identity = true;
        let mut keep = vec![false; funcs.len()];
        // Clashing declarations of the same external symbol with different
        // signatures (e.g. multiple `extern "C"` blocks sharing a `#[link_name]`
        // across CGUs): keep each call site's original signature via
        // `symbol_addr` + `call_indirect`.
        let mut mismatched_in: FxHashMap<FuncId, Signature> = FxHashMap::default();
        let mut superseded: FxHashMap<FuncId, Signature> = FxHashMap::default();
        let mut superseded_debug: FxHashSet<FuncId> = FxHashSet::default();
        // The functions this module has aliases of: their group is the one
        // the aliases are in.
        let aliased: FxHashSet<usize> = decls.func_aliases.iter().map(|a| a.target.index()).collect();
        for (i, d) in funcs.into_iter().enumerate() {
            let defined = bodies.get(i).is_some_and(Option::is_some);
            let hash = hash_name(&d.name);
            let existing = out.decls.func_names.get_with_hash(&d.name, hash, |idx| out.decls.funcs[idx].name.as_str()).map(FuncId);
            let sig_diff = existing.and_then(|e| {
                let prev = &out.decls.funcs[e.index()].sig;
                (prev != &d.sig).then(|| (e, prev.clone(), d.sig.clone()))
            });
            // Whichever copy stays, every module's claim on the address holds.
            let addr_significant = d.addr_significant || existing.is_some_and(|e| out.decls.funcs[e.index()].addr_significant);
            let used = d.used || existing.is_some_and(|e| out.decls.funcs[e.index()].used);
            let id = match existing {
                None => {
                    keep[i] = defined;
                    out.decls.push_func_unique_hash(d, hash)
                }
                Some(e) => {
                    let ed = &out.decls.funcs[e.index()];
                    let (el, edef) = (ed.linkage, out.bodies.get(e.index()).is_some_and(|b| b.is_some()));
                    if d.linkage == Linkage::Local && el == Linkage::Local && is_rust_mangled(&d.name) {
                        // Copies of one instance (an `#[inline]` function that
                        // several codegen units have, and not two C++ functions
                        // of unnamed namespaces): one symbol, so every reference
                        // stays together. The first body stays; a copy that only
                        // declared the symbol takes the other copy's only body
                        // instead of being renamed apart from it.
                        if defined && edef {
                            home[e.index()] = HOME_SHARED;
                        } else if defined {
                            let ed = &mut out.decls.funcs[e.index()];
                            let mut replacement = d;
                            replacement.noreturn = merged_noreturn(&replacement, ed);
                            replacement.nounwind = merged_nounwind((&replacement, unwinds), (ed, out_unwinds));
                            replacement.cold |= ed.cold;
                            replacement.drop_glue |= ed.drop_glue;
                            replacement.align = replacement.align.max(ed.align);
                            *ed = replacement;
                            keep[i] = true;
                        }
                        e
                    } else if d.linkage == Linkage::Local {
                        let name = fresh_name(
                            &out.decls.func_names,
                            |idx| out.decls.funcs[idx].name.as_str(),
                            &mut func_suffix,
                            &d.name,
                        );
                        let mut nd = d;
                        nd.name = name;
                        keep[i] = defined;
                        out.decls.push_func_unique(nd)
                    } else if el == Linkage::Local {
                        // Move the earlier private symbol out of the way.
                        let n = fresh_name(
                            &out.decls.func_names,
                            |idx| out.decls.funcs[idx].name.as_str(),
                            &mut func_suffix,
                            &d.name,
                        );
                        out.decls.rename_func(e, n);
                        if let Some(body) = out.bodies.get_mut(e.index()).and_then(Option::as_mut) {
                            body.name.clone_from(&out.decls.funcs[e.index()].name);
                        }
                        keep[i] = defined;
                        out.decls.push_func_unique_hash(d, hash)
                    } else if d.linkage.is_available_externally() {
                        // A copy of a body that another object defines: it
                        // stands in for a reference, never for a definition.
                        // The first body stays; a definition from any module
                        // wins over it.
                        let ed = &mut out.decls.funcs[e.index()];
                        if defined && !edef && !el.is_definition() {
                            let mut replacement = d;
                            replacement.noreturn = merged_noreturn(&replacement, ed);
                            replacement.nounwind = merged_nounwind((&replacement, unwinds), (ed, out_unwinds));
                            replacement.cold |= ed.cold;
                            replacement.drop_glue |= ed.drop_glue;
                            replacement.align = replacement.align.max(ed.align);
                            *ed = replacement;
                            keep[i] = true;
                        } else {
                            ed.noreturn = merged_noreturn(ed, &d);
                            ed.nounwind = merged_nounwind((ed, out_unwinds), (&d, unwinds));
                            ed.cold |= d.cold;
                            ed.drop_glue |= d.drop_glue;
                            if !el.is_definition() && !edef {
                                ed.linkage = Linkage::AvailableExternally;
                            }
                        }
                        e
                    } else if !d.linkage.is_definition() {
                        // A regular import makes an unresolved reference strong.
                        let ed = &mut out.decls.funcs[e.index()];
                        ed.noreturn = merged_noreturn(ed, &d);
                        ed.nounwind = merged_nounwind((ed, out_unwinds), (&d, unwinds));
                        if d.linkage.supersedes(el) {
                            ed.linkage = d.linkage;
                            ed.sig = d.sig;
                        }
                        ed.cold |= d.cold;
                        ed.drop_glue |= d.drop_glue;
                        ed.align = ed.align.max(d.align);
                        // (The features of a body that stays are its own.)
                        if !ed.linkage.is_definition() && !edef {
                            if ed.target_features.is_none() {
                                ed.target_features = d.target_features;
                                ed.explicit_target_features = d.explicit_target_features;
                            } else if d.target_features.is_some() {
                                ed.explicit_target_features |= d.explicit_target_features;
                            }
                            if let Some(import) = d.wasm_import {
                                if ed.wasm_import.as_ref().is_some_and(|old| *old != import) {
                                    return Err(format!("conflicting Wasm host imports for `{}`", ed.name));
                                }
                                ed.wasm_import = Some(import);
                            }
                        }
                        e
                    } else if d.linkage.supersedes(el) {
                        if el.is_available_externally() && edef {
                            // The definition replaces the copy of its body,
                            // with or without a body of its own here.
                            out.bodies[e.index()] = None;
                            home[e.index()] = u32::MAX;
                            if let Some(debug) = out.decls.debug.as_deref_mut() {
                                debug.funcs.retain(|df| df.func != e);
                                debug.vars.retain(|v| v.func != e);
                            }
                        }
                        let ed = &mut out.decls.funcs[e.index()];
                        if !el.is_definition() {
                            let mut replacement = d;
                            replacement.noreturn = merged_noreturn(&replacement, ed);
                            replacement.nounwind = merged_nounwind((&replacement, unwinds), (ed, out_unwinds));
                            replacement.cold |= ed.cold;
                            replacement.drop_glue |= ed.drop_glue;
                            replacement.align = replacement.align.max(ed.align);
                            *ed = replacement;
                        } else if !defined && edef {
                            // The earlier body stays: this copy is a declaration
                            // without one (a strong reference next to a weak
                            // definition), so only the symbol's linkage changes.
                            // The signature, target features and other attributes
                            // describe the kept body, and the inliner gates on them.
                            ed.noreturn = merged_noreturn(ed, &d);
                            ed.nounwind = merged_nounwind((ed, out_unwinds), (&d, unwinds));
                            ed.linkage = d.linkage;
                        } else {
                            if defined && out.decls.debug.is_some() {
                                // The debug entry must describe the prevailing
                                // body: this module brings one. A
                                // declaration-only duplicate leaves the earlier
                                // body (and its entry) in place.
                                superseded_debug.insert(e);
                            }
                            *ed = d;
                        }
                        keep[i] = defined;
                        e
                    } else {
                        // A duplicate definition: one body stays, the first
                        // one - unless only this module brought a body. The
                        // linkages need not match: a declaration of one
                        // linkage and the body under another name one symbol.
                        let weak = (d.linkage.is_weak() && el.is_weak()).then(|| el.merge_weak(d.linkage));
                        if defined && !edef {
                            let ed = &mut out.decls.funcs[e.index()];
                            let mut replacement = d;
                            replacement.noreturn = merged_noreturn(&replacement, ed);
                            replacement.nounwind = merged_nounwind((&replacement, unwinds), (ed, out_unwinds));
                            replacement.cold |= ed.cold;
                            replacement.drop_glue |= ed.drop_glue;
                            replacement.align = replacement.align.max(ed.align);
                            if el.supersedes(replacement.linkage) {
                                replacement.linkage = el;
                            }
                            replacement.linkage = weak.unwrap_or(replacement.linkage);
                            *ed = replacement;
                            keep[i] = true;
                        } else {
                            let ed = &mut out.decls.funcs[e.index()];
                            ed.noreturn = merged_noreturn(ed, &d);
                            ed.nounwind = merged_nounwind((ed, out_unwinds), (&d, unwinds));
                            if defined && (el == d.linkage || weak.is_some()) {
                                home[e.index()] = HOME_SHARED;
                            }
                            ed.linkage = weak.unwrap_or(el);
                            // The body stays in the group of the copy every
                            // object keeps (an explicit instantiation, not an
                            // inline copy), or of the one with aliases (`C5`,
                            // with `C1` and `C2`): an alias left in another
                            // group is missing when another object's copy of
                            // that group wins.
                            let aliases = aliased.contains(&i) && !func_aliases.iter().any(|a| a.target == e);
                            if defined && (aliases || el.is_discardable() && !d.linkage.is_discardable()) {
                                ed.comdat = d.comdat;
                            }
                        }
                        e
                    }
                }
            };
            if existing == Some(id) {
                out.decls.funcs[id.index()].addr_significant = addr_significant;
                out.decls.funcs[id.index()].used = used;
            }
            if let Some((e, old_sig, in_sig)) = sig_diff
                && id == e
            {
                let final_sig = &out.decls.funcs[e.index()].sig;
                if *final_sig != old_sig {
                    superseded.insert(e, old_sig);
                }
                if *final_sig != in_sig {
                    mismatched_in.insert(FuncId::new(i), in_sig);
                }
            }
            home.resize(out.decls.funcs.len(), u32::MAX);
            if keep[i] {
                home[id.index()] = number as u32;
            }
            if id.index() != i {
                fmap_is_identity = false;
            }
            fmap.push(id);
        }
        if !superseded_debug.is_empty()
            && let Some(debug) = out.decls.debug.as_deref_mut()
        {
            debug.funcs.retain(|df| !superseded_debug.contains(&df.func));
        }
        if let Some(p) = decls.personality {
            out.decls.personality = Some(fmap[p.index()]);
        }
        // Move declarations now; remap the kept definitions once every ID is known.
        let mut dmap = Vec::with_capacity(decls.datas.len());
        let mut dmap_is_identity = true;
        let mut definitions = Vec::new();
        for (di, mut d) in decls.datas.into_iter().enumerate() {
            let align = d.align;
            let bytes = std::mem::take(&mut d.bytes);
            let relocs = std::mem::take(&mut d.relocs);
            let mut keep = d.linkage.is_definition();
            let hash = hash_name(&d.name);
            let existing = out.decls.data_names.get_with_hash(&d.name, hash, |idx| out.decls.datas[idx].name.as_str()).map(DataId);
            let id = match existing {
                None => out.decls.push_data_unique_hash(d, hash),
                Some(e) => {
                    let el = out.decls.datas[e.index()].linkage;
                    if d.linkage == Linkage::Local {
                        d.name = fresh_name(
                            &out.decls.data_names,
                            |idx| out.decls.datas[idx].name.as_str(),
                            &mut data_suffix,
                            &d.name,
                        );
                        out.decls.push_data_unique(d)
                    } else if el == Linkage::Local {
                        let n = fresh_name(
                            &out.decls.data_names,
                            |idx| out.decls.datas[idx].name.as_str(),
                            &mut data_suffix,
                            &d.name,
                        );
                        out.decls.rename_data(e, n);
                        out.decls.push_data_unique_hash(d, hash)
                    } else {
                        let ed = &mut out.decls.datas[e.index()];
                        ed.used |= d.used;
                        ed.compiler_used |= d.compiler_used;
                        ed.elf_hidden |= d.elf_hidden;
                        if d.linkage.supersedes(el) {
                            ed.linkage = d.linkage;
                            ed.kind = d.kind;
                            ed.section = d.section.take();
                            ed.mergeable_string = d.mergeable_string;
                            ed.comdat = d.comdat.take();
                        } else {
                            if d.linkage.is_weak() && el.is_weak() {
                                ed.linkage = el.merge_weak(d.linkage);
                            }
                            // As for functions: the group of the copy every
                            // object keeps.
                            if el.is_discardable() && d.linkage.is_definition() && !d.linkage.is_discardable() {
                                ed.comdat = d.comdat.take();
                            }
                            keep = false;
                        }
                        e
                    }
                }
            };
            if keep { definitions.push((id, align, bytes, relocs)); }
            if id.index() != di {
                dmap_is_identity = false;
            }
            dmap.push(id);
        }
        let identity_map = fmap_is_identity && dmap_is_identity;
        let map_sym = |s: Symbol| match s {
            Symbol::Func(f) => Symbol::Func(fmap[f.index()]),
            Symbol::Data(d) => Symbol::Data(dmap[d.index()]),
        };
        for (id, align, bytes, mut relocs) in definitions {
            if !identity_map {
                for r in &mut relocs { r.target = map_sym(r.target); }
            }
            out.decls.define_data(id, align, bytes, relocs);
        }
        for a in decls.data_aliases {
            out.decls.add_data_alias_at(&a.name, dmap[a.target.index()], a.offset, a.linkage);
        }
        for a in decls.func_aliases {
            func_aliases.push(FuncAlias { target: fmap[a.target.index()], ..a });
        }
        out.decls.undefined.append(&mut decls.undefined);
        if out.bodies.len() < out.decls.funcs.len() {
            out.bodies.resize_with(out.decls.funcs.len(), || None);
        }
        // Remap in place, moving the bodies only once into their final
        // slots after superseded signatures have been fixed up.
        let mut kept: Vec<_> = bodies
            .iter_mut()
            .enumerate()
            .filter_map(|(i, b)| if keep[i] { b.as_mut().map(|body| (fmap[i], body)) } else { None })
            .collect();
        let remap_debug_locs = match (&debug, out.decls.debug.as_deref_mut()) {
            (Some(d), Some(od)) => {
                // Pre-populate `file_map` in deterministic body order so the
                // parallel remap pass only reads `file_map`.
                for (_, body) in &kept {
                    for &l in &body.locs {
                        if l != 0 {
                            let (file, ..) = unpack_loc(l);
                            if file_map.get(file as usize).copied() == Some(u32::MAX) {
                                merged_file(od, &mut files, &mut file_map, d, file);
                            }
                        }
                    }
                }
                true
            }
            _ => false,
        };
        if kept.len() >= 128 && crate::threads::limit() > 1 {
            let funcs = &out.decls.funcs;
            let file_map_ref = &file_map;
            let mismatched_ref = &mismatched_in;
            let num_chunks = kept.len().div_ceil(32);
            let chunks = Mutex::new(kept.chunks_mut(32));
            crate::threads::run(num_chunks, || {
                let mut local_placed = BitSet::default();
                loop {
                    let Some(chunk) = chunks.lock().unwrap().next() else { break };
                    for (id, body) in chunk {
                        remap_body(body, &funcs[id.index()].name, &fmap, &dmap, identity_map, mismatched_ref, &mut local_placed);
                        if remap_debug_locs {
                            for l in body.locs.iter_mut().filter(|l| **l != 0) {
                                let (file, line, col) = unpack_loc(*l);
                                let mapped = file_map_ref.get(file as usize).copied().unwrap_or(u32::MAX);
                                *l = pack_loc(mapped, line, col);
                            }
                        } else if !body.locs.is_empty() {
                            body.locs = Vec::new();
                        }
                    }
                }
            });
        } else {
            for (id, body) in &mut kept {
                remap_body(body, &out.decls.funcs[id.index()].name, &fmap, &dmap, identity_map, &mismatched_in, &mut placed);
                if remap_debug_locs {
                    for l in body.locs.iter_mut().filter(|l| **l != 0) {
                        let (file, line, col) = unpack_loc(*l);
                        let mapped = file_map.get(file as usize).copied().unwrap_or(u32::MAX);
                        *l = pack_loc(mapped, line, col);
                    }
                } else if !body.locs.is_empty() {
                    body.locs = Vec::new();
                }
            }
        }
        if !superseded.is_empty() {
            for body in out.bodies.iter_mut().flatten() {
                indirect_mismatched_calls(body, |callee| {
                    superseded.get(&callee).map(|sig| (callee, sig.clone()))
                });
            }
        }
        drop(kept);
        for (i, body) in bodies.into_iter().enumerate() {
            if keep[i] && body.is_some() {
                out.bodies[fmap[i].index()] = body;
            }
        }
        if let (Some(mut d), Some(od)) = (debug, out.decls.debug.as_deref_mut()) {
            // The input is consumed. Keep its file table available while
            // moving the owned names and types into the merged records.
            for df in std::mem::take(&mut d.funcs) {
                let idx = df.func.index();
                if idx >= keep.len() {
                    return Err(format!("debug function {} out of range", df.func));
                }
                if keep[idx] {
                    let file = merged_file(od, &mut files, &mut file_map, &d, df.file);
                    od.funcs.push(DebugFunc { func: fmap[idx], file, ..df });
                }
            }
            for dv in std::mem::take(&mut d.vars) {
                let idx = dv.func.index();
                if idx >= keep.len() {
                    return Err(format!("debug variable `{}` references out-of-range function {}", dv.name, dv.func));
                }
                if keep[idx] {
                    let file = merged_file(od, &mut files, &mut file_map, &d, dv.file);
                    od.vars.push(DebugVar { func: fmap[idx], file, ..dv });
                }
            }
        }
    }
    if let Some(od) = out.decls.debug.as_deref_mut() {
        od.funcs.sort_by_key(|f| f.func);
        od.vars.sort_by_key(|v| v.func);
    }
    let n = out.decls.funcs.len();
    out.bodies.resize_with(n, || None);
    home.resize(n, u32::MAX);
    out.decls.home = home;
    merge_func_aliases(&mut out, func_aliases);
    out.decls.undefined.sort_unstable();
    out.decls.undefined.dedup();
    Ok(out)
}

/// Puts the function aliases of the merged modules, whose targets are ids of
/// `out`, in `out`: one per name, next to at most one function of that name,
/// and calls of the name go to the target.
fn merge_func_aliases(out: &mut Module, mut aliases: Vec<FuncAlias>) {
    if aliases.is_empty() {
        return;
    }
    // (Stable: the first module's copy comes first.)
    aliases.sort_by(|a, b| a.name.cmp(&b.name));
    let mut target: FxHashMap<FuncId, FuncId> = FxHashMap::default();
    for mut a in aliases {
        let same = out.decls.func_names.get(&a.name, |i| out.decls.funcs[i].name.as_str()).map(FuncId);
        if let Some(f) = same {
            // One module has the symbol as an alias and another one as a
            // function or a declaration: C++ has the two constructors of a
            // template as two functions where it is used, and as one where it
            // is instantiated.
            let d = &mut out.decls.funcs[f.index()];
            if d.linkage.is_available_externally() {
                // The alias is a definition: the copy of the body goes.
                d.linkage = Linkage::Import;
                out.bodies[f.index()] = None;
                out.decls.home[f.index()] = u32::MAX;
                if let Some(debug) = out.decls.debug.as_deref_mut() {
                    debug.funcs.retain(|df| df.func != f);
                    debug.vars.retain(|v| v.func != f);
                }
            } else if d.linkage.is_definition() {
                if f == a.target || a.linkage.is_weak() && !d.linkage.is_weak() {
                    continue;
                }
                if a.linkage.is_weak() && d.linkage.is_weak() {
                    a.linkage = a.linkage.merge_weak(d.linkage);
                }
                (d.linkage, d.comdat) = (Linkage::Import, None);
                out.bodies[f.index()] = None;
                out.decls.home[f.index()] = u32::MAX;
                if let Some(debug) = out.decls.debug.as_deref_mut() {
                    debug.funcs.retain(|df| df.func != f);
                    debug.vars.retain(|v| v.func != f);
                }
            }
        }
        out.decls.add_func_alias(&a.name, a.target, a.linkage);
        let to = out.decls.func_aliases.iter().rfind(|kept| kept.name == a.name).expect("just added");
        // A call of another signature keeps the name, and so does one the
        // linker may bind to something else than this target.
        if let Some(f) = same
            && to.linkage.has_known_body()
            && out.decls.funcs[to.target.index()].linkage.has_known_body()
            && out.decls.funcs[f.index()].sig == out.decls.funcs[to.target.index()].sig
        {
            target.insert(f, to.target);
        }
    }
    // An alias of what is itself an alias now.
    let resolve = |mut f: FuncId| {
        for _ in 0..4 {
            match target.get(&f) {
                Some(&to) => f = to,
                None => break,
            }
        }
        f
    };
    for a in &mut out.decls.func_aliases {
        a.target = resolve(a.target);
    }
    if target.is_empty() {
        return;
    }
    let map = |s: &mut Symbol| {
        if let Symbol::Func(f) = s {
            *f = resolve(*f);
        }
    };
    for body in out.bodies.iter_mut().flatten() {
        for inst in &mut body.insts {
            match inst {
                crate::InstData::Call { callee, .. } => *callee = resolve(*callee),
                crate::InstData::SymbolAddr { sym, .. } => map(sym),
                _ => {}
            }
        }
    }
    for r in out.decls.datas.iter_mut().flat_map(|d| &mut d.relocs) {
        map(&mut r.target);
    }
}

/// The number, in the merged module's debug info `od`, of file `file` of a
/// module whose debug info is `d` (`merge_modules`).
fn merged_file(od: &mut DebugInfo, files: &mut FxHashMap<String, u32>, file_map: &mut [u32], d: &DebugInfo, file: u32) -> u32 {
    let Some(slot) = file_map.get_mut(file as usize) else { return u32::MAX };
    if *slot == u32::MAX {
        let name = &d.files[file as usize];
        // A name relative to another directory than the result's.
        let full = if d.comp_dir == od.comp_dir || name.starts_with('/') || std::path::Path::new(name).is_absolute() {
            name.clone()
        } else {
            format!("{}/{name}", d.comp_dir)
        };
        *slot = *files.entry(full).or_insert_with_key(|full| {
            od.files.push(full.clone());
            od.files.len() as u32 - 1
        });
    }
    *slot
}

/// Turns every [`Linkage::AvailableExternally`] function of `m` into an
/// import, without its body: once the optimizer is done with them, the calls
/// left and the addresses taken name the definition in another object (the
/// C++ library, another unit). Returns how many bodies went. What only they
/// used (local helpers, constants) is for dead code elimination to remove.
pub fn drop_available_externally(m: &mut Module) -> usize {
    let mut dropped = Vec::new();
    for (i, d) in m.decls.funcs.iter_mut().enumerate() {
        if !d.linkage.is_available_externally() {
            continue;
        }
        (d.linkage, d.comdat) = (Linkage::Import, None);
        if let Some(home) = m.decls.home.get_mut(i) {
            *home = u32::MAX;
        }
        if m.bodies.get_mut(i).and_then(Option::take).is_some() {
            dropped.push(FuncId::new(i));
        }
    }
    if !dropped.is_empty()
        && let Some(debug) = m.decls.debug.as_deref_mut()
    {
        debug.funcs.retain(|df| dropped.binary_search(&df.func).is_err());
        debug.vars.retain(|v| dropped.binary_search(&v.func).is_err());
    }
    dropped.len()
}

/// Removes the data objects of `dead` from the module and renumbers the
/// others. Nothing that stays may reference them: no body in its layout,
/// no relocation of a data object that is kept.
pub fn remove_datas(m: &mut Module, dead: &BitSet) -> usize {
    let n = m.decls.datas.len();
    let mut dmap: Vec<DataId> = Vec::with_capacity(n);
    let mut next = 0;
    for i in 0..n {
        // (An instruction outside the layouts may still name a removed
        // object: it gets a number that exists.)
        dmap.push(DataId::new(next));
        if !dead.contains(i) {
            next += 1;
        }
    }
    if next == n {
        return 0;
    }
    let old = std::mem::take(&mut m.decls.datas);
    m.decls.datas.reserve(next);
    m.decls.data_names.clear();
    m.decls.data_names.reserve(next);
    for (i, mut d) in old.into_iter().enumerate() {
        if dead.contains(i) {
            continue;
        }
        for r in d.relocs.iter_mut() {
            if let Symbol::Data(t) = r.target {
                r.target = Symbol::Data(dmap[t.index()]);
            }
        }
        m.decls.push_data_unique(d);
    }
    m.decls.data_aliases.retain_mut(|a| {
        if dead.contains(a.target.index()) {
            return false;
        }
        a.target = dmap[a.target.index()];
        true
    });
    let last = next.saturating_sub(1);
    crate::threads::par_map_mut(&mut m.bodies, 64, |_, body| {
        let Some(body) = body else { return };
        for inst in body.insts.iter_mut() {
            match inst {
                crate::InstData::SymbolAddr { sym: Symbol::Data(d), .. } => *d = DataId::new(dmap[d.index()].index().min(last)),
                crate::InstData::TlsAddr { data } => *data = DataId::new(dmap[data.index()].index().min(last)),
                _ => {}
            }
        }
        // (A catch type is a reference: the caller keeps what one names.)
        for t in body.eh.iter_mut().flat_map(|eh| &mut eh.types) {
            debug_assert!(!dead.contains(t.index()), "a catch type was removed");
            *t = DataId::new(dmap[t.index()].index().min(last));
        }
    });
    n - next
}

/// Compacts `m.decls.funcs` and `m.bodies`, dropping declarations with no body
/// where `keep_hint[i]` is false and nothing in `m` references `FuncId(i)`.
///
/// Any `FuncId` that has a body, is marked in `keep_hint`, has `used` or a
/// `comdat` group, is `m.decls.personality`, is a `func_aliases` target, or is
/// referenced by any kept body or data relocation is always kept so no
/// dangling `FuncId` can be produced. Remaining `FuncId`s are remapped in
/// monotone order across bodies, data relocations, aliases, personality,
/// `home`, and debug info.
pub fn compact_dead_func_decls(m: &mut Module, keep_hint: &[bool], rebuild_indices: bool) -> usize {
    let n = m.decls.funcs.len();
    if n == 0 {
        return 0;
    }
    debug_assert_eq!(keep_hint.len(), n);
    let mut keep = vec![false; n];
    for i in 0..n {
        if keep_hint[i]
            || m.bodies.get(i).is_some_and(Option::is_some)
            || m.decls.funcs[i].used
            || m.decls.funcs[i].comdat.is_some()
        {
            keep[i] = true;
        }
    }
    if let Some(p) = m.decls.personality
        && p.index() < n
    {
        keep[p.index()] = true;
    }
    for a in &m.decls.func_aliases {
        if a.target.index() < n {
            keep[a.target.index()] = true;
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(f) = r.target
                && f.index() < n
            {
                keep[f.index()] = true;
            }
        }
    }
    for body in m.bodies.iter().flatten() {
        for inst in &body.insts {
            match *inst {
                crate::InstData::Call { callee, .. } if callee.index() < n => {
                    keep[callee.index()] = true;
                }
                crate::InstData::SymbolAddr { sym: Symbol::Func(f), .. } if f.index() < n => {
                    keep[f.index()] = true;
                }
                _ => {}
            }
        }
    }
    let mut fmap: Vec<FuncId> = Vec::with_capacity(n);
    let mut next = 0usize;
    for &k in &keep {
        fmap.push(FuncId::new(next));
        if k {
            next += 1;
        }
    }
    if next == n {
        return 0;
    }
    let old_funcs = std::mem::take(&mut m.decls.funcs);
    m.decls.funcs.reserve_exact(next);
    m.decls.func_names.clear();
    if rebuild_indices {
        m.decls.func_names.reserve(next);
    }
    for (i, d) in old_funcs.into_iter().enumerate() {
        if keep[i] {
            if rebuild_indices {
                m.decls.push_func_unique(d);
            } else {
                m.decls.funcs.push(d);
            }
        }
    }
    let old_bodies = std::mem::take(&mut m.bodies);
    m.bodies.reserve_exact(next);
    for (i, b) in old_bodies.into_iter().enumerate() {
        if keep[i] {
            m.bodies.push(b);
        }
    }
    if !m.decls.home.is_empty() {
        let old_home = std::mem::take(&mut m.decls.home);
        m.decls.home.reserve_exact(next);
        for (i, h) in old_home.into_iter().enumerate() {
            if keep.get(i).copied().unwrap_or(false) {
                m.decls.home.push(h);
            }
        }
    }
    if let Some(p) = &mut m.decls.personality {
        *p = fmap[p.index()];
    }
    for a in &mut m.decls.func_aliases {
        a.target = fmap[a.target.index()];
    }
    for d in &mut m.decls.datas {
        for r in &mut d.relocs {
            if let Symbol::Func(f) = &mut r.target {
                *f = fmap[f.index()];
            }
        }
    }
    for body in m.bodies.iter_mut().flatten() {
        for inst in &mut body.insts {
            match inst {
                crate::InstData::Call { callee, .. } => *callee = fmap[callee.index()],
                crate::InstData::SymbolAddr { sym: Symbol::Func(f), .. } => *f = fmap[f.index()],
                _ => {}
            }
        }
    }
    if let Some(debug) = m.decls.debug.as_deref_mut() {
        debug.funcs.retain_mut(|df| {
            if keep.get(df.func.index()).copied().unwrap_or(false) {
                df.func = fmap[df.func.index()];
                true
            } else {
                false
            }
        });
        debug.vars.retain_mut(|dv| {
            if keep.get(dv.func.index()).copied().unwrap_or(false) {
                dv.func = fmap[dv.func.index()];
                true
            } else {
                false
            }
        });
    }
    n - next
}

/// True for the anonymous constants of the frontend (`__forge_alloc.N`,
/// possibly renamed `.mK` by [`merge_modules`]): promoted constants, string
/// literals, vtables. Their address identifies nothing, so two with the same
/// contents can be one object.
fn is_anon_const(d: &DataDecl) -> bool {
    d.linkage == Linkage::Local && d.kind == DataKind::ReadOnly && d.section.is_none() && d.name.starts_with("__forge_alloc.")
}

/// True for a named, non-interposable immutable static defined in this module
/// that an anonymous read-only constant with identical contents can redirect to
/// (matching LLVM's `ConstantMerge` at `-O`).
fn is_merge_target_static(d: &DataDecl) -> bool {
    !is_anon_const(d)
        && matches!(d.linkage, Linkage::Local | Linkage::Hidden)
        && d.kind == DataKind::ReadOnly
        && d.section.is_none()
}

/// Merges anonymous read-only constants with identical contents (bytes,
/// alignment and relocations), as LLVM's `ConstantMerge` does for
/// `unnamed_addr` constants. Every codegen unit of a crate holds its own copy
/// of each constant it mentions, so a merged module has duplicates: one copy
/// stays, the others are removed and their references redirected. Constants
/// that point to merged constants become identical in turn (a table of
/// slices). Returns the number of objects removed.
///
/// Besides the size, each pointer in such a table is a rebase the dynamic
/// loader applies at startup, on a page it has to copy.
pub fn merge_identical_consts(m: &mut Module) -> usize {
    merge_identical_consts_inner(m, false)
}

/// Like [`merge_identical_consts`], and also redirects anonymous read-only
/// constants to matching non-interposable immutable statics defined in the
/// module. Named statics themselves are never removed.
pub fn merge_identical_consts_with_statics(m: &mut Module) -> usize {
    merge_identical_consts_inner(m, true)
}

fn merge_identical_consts_inner(m: &mut Module, merge_into_statics: bool) -> usize {
    let n = m.decls.datas.len();
    // `rep[i]`: the object `i` is merged into (itself when it stays).
    let mut rep: Vec<u32> = (0..n as u32).collect();
    let mut removed = 0;

    // Split candidates into zero-reloc (deduplicated once, zero allocations)
    // and with-relocs (iterated to fixpoint via zero-alloc hash buckets).
    let mut with_relocs: Vec<usize> = Vec::new();
    let mut static_with_relocs: Vec<usize> = Vec::new();
    {
        let datas = &m.decls.datas;
        let mut zero_seen: FxHashMap<(u32, &[u8]), u32> = FxHashMap::default();
        if merge_into_statics {
            for (i, d) in datas.iter().enumerate() {
                if !is_merge_target_static(d) {
                    continue;
                }
                if d.relocs.is_empty() {
                    zero_seen.entry((d.align, &d.bytes[..])).or_insert(i as u32);
                } else {
                    static_with_relocs.push(i);
                }
            }
        }
        for (i, d) in datas.iter().enumerate() {
            if !is_anon_const(d) {
                continue;
            }
            if d.relocs.is_empty() {
                match zero_seen.entry((d.align, &d.bytes[..])) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        rep[i] = *e.get();
                        removed += 1;
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(i as u32);
                    }
                }
            } else {
                with_relocs.push(i);
            }
        }
    }

    if !with_relocs.is_empty() {
        let mut by_hash: FxHashMap<u64, SmallVec<[u32; 1]>> =
            FxHashMap::with_capacity_and_hasher(with_relocs.len() + static_with_relocs.len(), Default::default());
        let map_target = |target: Symbol, rep: &[u32]| match target {
            Symbol::Data(t) => Symbol::Data(DataId::new(rep[t.index()] as usize)),
            s => s,
        };
        let hash_reloc_data = |d: &DataDecl, rep: &[u32]| -> u64 {
            let mut h = FxHasher::default();
            d.align.hash(&mut h);
            d.bytes.hash(&mut h);
            d.relocs.len().hash(&mut h);
            for r in &d.relocs {
                r.offset.hash(&mut h);
                map_target(r.target, rep).hash(&mut h);
                r.addend.hash(&mut h);
                r.rel32.hash(&mut h);
            }
            h.finish()
        };
        let same_reloc_data = |a: &DataDecl, b: &DataDecl, rep: &[u32]| -> bool {
            a.align == b.align
                && a.bytes == b.bytes
                && a.relocs.len() == b.relocs.len()
                && a.relocs.iter().zip(&b.relocs).all(|(ra, rb)| {
                    ra.offset == rb.offset
                        && ra.addend == rb.addend
                        && ra.rel32 == rb.rel32
                        && map_target(ra.target, rep) == map_target(rb.target, rep)
                })
        };

        let datas = &m.decls.datas;
        loop {
            let mut changed = false;
            by_hash.clear();
            for &s in &static_with_relocs {
                let h = hash_reloc_data(&datas[s], &rep);
                by_hash.entry(h).or_default().push(s as u32);
            }
            for &i in &with_relocs {
                if rep[i] != i as u32 {
                    continue;
                }
                let d = &datas[i];
                let h = hash_reloc_data(d, &rep);
                let bucket = by_hash.entry(h).or_default();
                if let Some(&prev) = bucket.iter().find(|&&j| same_reloc_data(d, &datas[j as usize], &rep)) {
                    rep[i] = prev;
                    removed += 1;
                    changed = true;
                } else {
                    bucket.push(i as u32);
                }
            }
            if !changed {
                break;
            }
            // What an object was merged into this round stays for the rest of
            // the round, so one step resolves the chains of earlier rounds.
            for &i in &with_relocs {
                rep[i] = rep[rep[i] as usize];
            }
        }
    }

    if removed == 0 {
        return 0;
    }
    // `used` is not part of the identity: if any copy is a root, the
    // representative that remains must be one too.
    for i in 0..n {
        let root = rep[i] as usize;
        if root != i {
            let used = m.decls.datas[i].used;
            let compiler_used = m.decls.datas[i].compiler_used;
            m.decls.datas[root].used |= used;
            m.decls.datas[root].compiler_used |= compiler_used;
        }
    }
    // Compact the table and renumber the references (two passes so a constant
    // can redirect to a named static declared later in `datas`).
    let mut dmap: Vec<DataId> = vec![DataId::new(0); n];
    let mut next = 0;
    for i in 0..n {
        if rep[i] == i as u32 {
            dmap[i] = DataId::new(next);
            next += 1;
        }
    }
    for i in 0..n {
        if rep[i] != i as u32 {
            dmap[i] = dmap[rep[i] as usize];
        }
    }
    let old = std::mem::take(&mut m.decls.datas);
    m.decls.datas.reserve(next);
    m.decls.data_names.clear();
    m.decls.data_names.reserve(next);
    for (i, mut d) in old.into_iter().enumerate() {
        if rep[i] != i as u32 {
            continue;
        }
        for r in d.relocs.iter_mut() {
            if let Symbol::Data(t) = r.target {
                r.target = Symbol::Data(dmap[t.index()]);
            }
        }
        m.decls.push_data_unique(d);
    }
    for a in &mut m.decls.data_aliases {
        a.target = dmap[a.target.index()];
    }
    let rewrite_body = |body: &mut Function| {
        for inst in body.insts.iter_mut() {
            match inst {
                crate::InstData::SymbolAddr { sym: Symbol::Data(d), .. } => *d = dmap[d.index()],
                crate::InstData::TlsAddr { data } => *data = dmap[data.index()],
                _ => {}
            }
        }
        for t in body.eh.iter_mut().flat_map(|eh| &mut eh.types) {
            *t = dmap[t.index()];
        }
    };
    if m.bodies.len() >= 128 && crate::threads::limit() > 1 {
        let num_chunks = m.bodies.len().div_ceil(32);
        let chunks = Mutex::new(m.bodies.chunks_mut(32));
        crate::threads::run(num_chunks, || loop {
            let Some(chunk) = chunks.lock().unwrap().next() else { break };
            for body in chunk.iter_mut().flatten() {
                rewrite_body(body);
            }
        });
    } else {
        for body in m.bodies.iter_mut().flatten() {
            rewrite_body(body);
        }
    }
    removed
}

#[cfg(test)]
mod name_index_tests {
    use super::*;

    #[test]
    fn name_index_handles_insert_remove_rehash_and_rename() {
        let mut decls = ModuleDecls::default();
        let ids: Vec<FuncId> = (0..500)
            .map(|i| decls.declare_func(&format!("sym_{i}"), Signature::default(), Linkage::Local))
            .collect();
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(decls.func_by_name(&format!("sym_{i}")), Some(id));
        }
        // Rename every even symbol, exercising backward-shift deletion across clusters.
        for i in (0..500).step_by(2) {
            decls.rename_func(ids[i], format!("renamed_{i}"));
        }
        for (i, &id) in ids.iter().enumerate() {
            if i % 2 == 0 {
                assert_eq!(decls.func_by_name(&format!("sym_{i}")), None);
                assert_eq!(decls.func_by_name(&format!("renamed_{i}")), Some(id));
            } else {
                assert_eq!(decls.func_by_name(&format!("sym_{i}")), Some(id));
            }
        }
        decls.rebuild_indices();
        for (i, &id) in ids.iter().enumerate() {
            let expected = if i % 2 == 0 { format!("renamed_{i}") } else { format!("sym_{i}") };
            assert_eq!(decls.func_by_name(&expected), Some(id));
        }
    }

    #[test]
    fn compact_dead_func_decls_preserves_refs_and_remaps_monotonically() {
        let mut m = Module::new();
        let dead0 = m.declare_func("dead0", Signature::default(), Linkage::Import);
        let live_callee = m.declare_func("live_callee", Signature::default(), Linkage::Import);
        let dead1 = m.declare_func("dead1", Signature::default(), Linkage::Import);
        let reloc_target = m.declare_func("reloc_target", Signature::default(), Linkage::Import);
        let pers = m.declare_func("pers", Signature::default(), Linkage::Import);
        let dead2 = m.declare_func("dead2", Signature::default(), Linkage::Import);
        let caller = m.declare_func("caller", Signature::default(), Linkage::Export);

        // Caller calls `live_callee` and has a body.
        let mut f = Function::new("caller", Signature::default());
        let b0 = f.append_block();
        let args = f.make_list(&[]);
        let call = f.make_inst(crate::InstData::Call { callee: live_callee, args }, &[]);
        f.append_inst(b0, call);
        let ret = f.make_inst(crate::InstData::Return { args }, &[]);
        f.append_inst(b0, ret);
        m.define_func(caller, f);

        // Data relocation references `reloc_target`.
        let d = m.declare_data("tbl", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(d, 8, vec![0; 8], vec![DataReloc { offset: 0, target: Symbol::Func(reloc_target), addend: 0, rel32: false }]);
        m.decls.personality = Some(pers);
        m.decls.debug = Some(Box::new(DebugInfo {
            funcs: vec![
                DebugFunc { func: dead0, name: "dead0".into(), linkage_name: "dead0".into(), file: 0, line: 1 },
                DebugFunc { func: caller, name: "caller".into(), linkage_name: "caller".into(), file: 0, line: 2 },
            ],
            vars: vec![
                DebugVar { func: dead1, name: "v0".into(), type_name: "i64".into(), type_size: 8, type_kind: DebugTypeKind::Signed, file: 0, line: 1, arg: false, slot: Some(0), offset: 0 },
                DebugVar { func: caller, name: "v1".into(), type_name: "i64".into(), type_size: 8, type_kind: DebugTypeKind::Signed, file: 0, line: 2, arg: false, slot: Some(0), offset: 0 },
            ],
            ..DebugInfo::default()
        }));

        // Hint says drop everything; defensive closure must keep `live_callee`,
        // `reloc_target`, `pers`, and `caller` (dropping `dead0`, `dead1`, `dead2`).
        let _ = (dead0, dead1, dead2);
        let hint = vec![false; m.decls.funcs.len()];
        let removed = compact_dead_func_decls(&mut m, &hint, true);
        assert_eq!(removed, 3);
        let names: Vec<&str> = m.decls.funcs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, vec!["live_callee", "reloc_target", "pers", "caller"]);

        let new_live = m.decls.func_by_name("live_callee").unwrap();
        let new_reloc = m.decls.func_by_name("reloc_target").unwrap();
        let new_pers = m.decls.func_by_name("pers").unwrap();
        let new_caller = m.decls.func_by_name("caller").unwrap();
        assert_eq!(m.decls.personality, Some(new_pers));
        assert_eq!(m.decls.datas[d.index()].relocs[0].target, Symbol::Func(new_reloc));
        let body = m.body(new_caller).unwrap();
        assert!(body.insts.iter().any(|i| matches!(i, crate::InstData::Call { callee, .. } if *callee == new_live)));
        let dbg = m.decls.debug.as_ref().unwrap();
        assert_eq!(dbg.funcs.len(), 1);
        assert_eq!(dbg.funcs[0].func, new_caller);
        assert_eq!(dbg.vars.len(), 1);
        assert_eq!(dbg.vars[0].func, new_caller);
    }
}
