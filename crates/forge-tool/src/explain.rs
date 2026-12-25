//! Why a unit was compiled instead of taken from the store.
//!
//! A unit's key is a hash: when two builds that could share a unit do not,
//! the key says nothing about which of its inputs differed. So a build with
//! `--explain-misses` (or `FORGE_EXPLAIN_MISSES=1`) keeps, with every unit
//! it stores or reuses, what went into its key, item by item (a flag, a
//! dependency, an environment variable), each as a digest of what was
//! hashed. Only settings show their value (`-C opt-level`, `--target`, a
//! feature); paths, linker arguments and environment variables never do.
//! rustc's own item also carries a digest of its `rustc -vV` output, which
//! is not a key input, and whether the key holds the contents of rustc's
//! installation or its path: this tells other files or a new path from a new
//! version.
//! Without the option, no key is hashed again and no record is written.
//!
//! Such a build also compares each unit it compiles with the stored units
//! of the same package version and target, and ends with the dimensions
//! the closest one differed in, most common first. `forge store explain
//! <package>` compares the stored variants of a package.
//!
//! Records come from a store other users may write to: everything taken
//! from one is [`printable`] before it reaches a terminal.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::SystemTime;

use crate::store::{esc, unesc};
use crate::wrapper::{BACKEND_REUSE_EVENT, IMPURE_EVENT, PACK_EVENT, PACK_RESTORED, PACK_SKIPPED, PACK_STORED};

/// At most this many records of one package are compared: the newest.
pub(crate) const MAX_RECORDS: usize = 256;

/// What `forge store explain` does, for its usage lines.
pub(crate) const STORE_EXPLAIN_HELP: &str = "how the stored variants of a package differ (units recorded by --explain-misses builds)";

/// Where key records come from, for when there are none to compare with.
const NO_RECORD_HINT: &str = "key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store";

/// `s` safe to print on a terminal: control characters (C0, DEL, C1, and
/// so the escape sequences they start, CSI and OSC) are shown escaped, as
/// `\u{1b}`, and so are line breaks, tabs, and the Unicode characters
/// that reorder or break the text around them (bidi overrides, isolates
/// and marks, line and paragraph separators).
pub(crate) fn printable(s: &str) -> Cow<'_, str> {
    fn hidden(c: char) -> bool {
        c.is_control()
            || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{200e}' | '\u{200f}' | '\u{061c}' | '\u{2028}' | '\u{2029}')
    }
    if !s.chars().any(hidden) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        if hidden(c) {
            let _ = write!(out, "{}", c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

/// Dimensions that follow from other units: the dependencies' ids, and
/// cargo's hash of the dependency graph (`-C metadata`). One crate compiled
/// differently makes every crate above it miss with these alone.
const DERIVED: &[&str] = &["dependencies", "metadata"];

/// One input of a key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub dim: &'static str,
    /// What it is (`-C opt-level`, a dependency's name, a variable's name).
    pub key: String,
    /// What was hashed for it.
    pub digest: String,
    /// The value, for settings only. For rustc, a digest of its `rustc -vV`
    /// output and the kind of its identity ([`rustc_change`]), empty when not
    /// known.
    pub shown: String,
}

/// What went into the key of one stored unit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeyRecord {
    pub package: String,
    pub version: String,
    pub crate_name: String,
    /// Crate types, and `test` for a test harness.
    pub kind: String,
    /// The root source file, as it goes into the key: a build script's
    /// probes are compiled under the name of their crate too.
    pub source: String,
    /// (dimension, key, digest, shown) of each [`Item`].
    pub items: Vec<(String, String, String, String)>,
}

impl KeyRecord {
    pub(crate) fn new(package: &str, version: &str, crate_name: &str, kind: &str, source: &str, items: Vec<Item>) -> KeyRecord {
        let items = items.into_iter().map(|i| (i.dim.to_owned(), i.key, i.digest, i.shown)).collect();
        KeyRecord { package: package.into(), version: version.into(), crate_name: crate_name.into(), kind: kind.into(), source: source.into(), items }
    }

    pub(crate) fn to_text(&self) -> String {
        let mut s = String::from("forge-key\t1\n");
        let (package, version, crate_name, kind, source) = (esc(&self.package), esc(&self.version), esc(&self.crate_name), esc(&self.kind), esc(&self.source));
        let _ = writeln!(s, "unit\t{package}\t{version}\t{crate_name}\t{kind}\t{source}");
        for (dim, key, digest, shown) in &self.items {
            let _ = writeln!(s, "item\t{}\t{}\t{digest}\t{}", esc(dim), esc(key), esc(shown));
        }
        s.push_str("end\n");
        s
    }

    /// `None` for anything that is not a complete record.
    pub(crate) fn parse(text: &str) -> Option<KeyRecord> {
        let mut lines = text.lines();
        if lines.next()? != "forge-key\t1" {
            return None;
        }
        let mut r = KeyRecord::default();
        let mut ended = false;
        for line in lines {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["unit", package, version, crate_name, kind, source] => {
                    let items = std::mem::take(&mut r.items);
                    r = KeyRecord { package: unesc(package), version: unesc(version), crate_name: unesc(crate_name), kind: unesc(kind), source: unesc(source), items };
                }
                ["item", dim, key, digest, shown] => r.items.push((unesc(dim), unesc(key), digest.to_string(), unesc(shown))),
                ["end"] => ended = true,
                _ => return None,
            }
        }
        ended.then_some(r)
    }

    /// The same target of the same package version (what could have been
    /// reused).
    pub(crate) fn same_target(&self, other: &KeyRecord) -> bool {
        (&self.package, &self.version, &self.crate_name, &self.kind, &self.source)
            == (&other.package, &other.version, &other.crate_name, &other.kind, &other.source)
    }
}

/// A dimension two keys differ in, with what changed there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    pub dim: String,
    pub what: Vec<String>,
}

/// The dimension and name of rustc's item.
pub(crate) const RUSTC: (&str, &str) = ("toolchain", "rustc");

/// Ends what is shown of a rustc whose identity is what its installation
/// contains (`toolchain_id`), not its path.
const BY_CONTENTS: &str = " contents";

/// What to show of such a rustc, given the digest of its `rustc -vV` output.
pub(crate) fn by_contents(version_digest: &str) -> String {
    if version_digest.is_empty() { String::new() } else { format!("{version_digest}{BY_CONTENTS}") }
}

/// What to say of two rustcs with different identities, given digests of what
/// `rustc -vV` printed. Each identity is that output with either the contents
/// of the installation or rustc's path (and whether it is a toolchain's own
/// binary or a launcher). Equal digests leave that second part, but do not
/// prove that the compilers are the same. One of each kind can be the same
/// rustc: with a component more, or another library loaded into it. A record
/// from before these digests has none.
fn rustc_change(now: &[&str], stored: &[&str]) -> &'static str {
    let (&[now], &[stored]) = (now, stored) else { return "rustc changed" };
    match (now.strip_suffix(BY_CONTENTS), stored.strip_suffix(BY_CONTENTS)) {
        (a, b) if a.unwrap_or(now) != b.unwrap_or(stored) => "rustc changed",
        (Some(_), Some(_)) => "files of rustc's installation changed (`rustc -vV` output is the same)",
        (None, None) => "rustc path or launcher changed (`rustc -vV` output is the same)",
        _ => "rustc's installation, path or environment may have changed (`rustc -vV` output is the same)",
    }
}

/// How `now` differs from `stored`, by dimension, in the order of `now`'s
/// key. Items with the same key (`-C link-arg`s, `--crate-type`s) count
/// as one.
pub(crate) fn diff(now: &KeyRecord, stored: &KeyRecord) -> Vec<Change> {
    /// (dimension, key) -> (digests, values shown).
    type Groups<'a> = Vec<((&'a str, &'a str), (Vec<&'a str>, Vec<&'a str>))>;
    fn groups(r: &KeyRecord) -> Groups<'_> {
        let mut out: Groups = Vec::new();
        for (dim, key, digest, shown) in &r.items {
            let id = (dim.as_str(), key.as_str());
            let at = match out.iter().position(|(k, _)| *k == id) {
                Some(at) => at,
                None => {
                    out.push((id, (Vec::new(), Vec::new())));
                    out.len() - 1
                }
            };
            out[at].1.0.push(digest);
            if !shown.is_empty() {
                out[at].1.1.push(shown);
            }
        }
        out
    }
    let (a, b) = (groups(now), groups(stored));
    let label = |key: &str, shown: &[&str]| if shown.is_empty() { key.to_owned() } else { format!("{key}={}", shown.join(",")) };
    let mut changes: Vec<Change> = Vec::new();
    let mut add = |dim: &str, what: String| match changes.iter_mut().find(|c| c.dim == dim) {
        Some(c) => c.what.push(what),
        None => changes.push(Change { dim: dim.to_owned(), what: vec![what] }),
    };
    for ((dim, key), (digests, shown)) in &a {
        match b.iter().find(|(id, _)| id == &(*dim, *key)) {
            None => add(dim, format!("added {}", label(key, shown))),
            Some((_, (old, _))) if old == digests => {}
            Some((_, (_, old_shown))) if (*dim, *key) == RUSTC => add(dim, rustc_change(shown, old_shown).to_owned()),
            Some((_, (_, old_shown))) if !shown.is_empty() && !old_shown.is_empty() && old_shown != shown => {
                add(dim, format!("{key}: {} → {}", old_shown.join(","), shown.join(",")));
            }
            Some(_) => add(dim, format!("{key} changed")),
        }
    }
    for ((dim, key), (_, shown)) in &b {
        if !a.iter().any(|(id, _)| id == &(*dim, *key)) {
            add(dim, format!("removed {}", label(key, shown)));
        }
    }
    changes
}

/// The stored unit closest to `now`: the fewest dimensions, then the
/// fewest items, that differ (the newest first among equals).
pub(crate) fn closest(now: &KeyRecord, stored: &[KeyRecord]) -> Option<Vec<Change>> {
    stored
        .iter()
        .filter(|r| r.same_target(now))
        .map(|r| diff(now, r))
        .min_by_key(|c| (c.len(), c.iter().map(|c| c.what.len()).sum::<usize>()))
}

/// Between the dimensions of an explanation in a session log line.
const NEXT: char = '\x1e';
/// Between a dimension and what changed in it.
const WHAT: char = '\x1f';
/// Between the changes in a dimension.
const AND: char = '\x1d';

/// One session log line's worth: `changes`, at most eight in a dimension,
/// [`printable`] (which also keeps the separators out of the parts).
pub(crate) fn encode(changes: &[Change]) -> String {
    let mut out = String::new();
    for c in changes {
        if !out.is_empty() {
            out.push(NEXT);
        }
        let what: Vec<Cow<'_, str>> = c.what.iter().take(8).map(|w| printable(w)).collect();
        let _ = write!(out, "{}{WHAT}{}", printable(&c.dim), what.join(&AND.to_string()));
    }
    out
}

/// A unit with nothing of its package version and target in the store
/// (or only units stored without a record).
pub(crate) fn new_unit(package: &str, version: &str) -> String {
    encode(&[Change { dim: "new".into(), what: vec![format!("{package} {version}").trim().to_owned()] }])
}

/// A unit whose key is in the store, with other sources or `env!` values.
pub(crate) fn sources(what: &str) -> String {
    encode(&[Change { dim: "sources".into(), what: vec![what.to_owned()] }])
}

/// An explanation of a session log line, for people (`FORGE_VERBOSE`).
pub(crate) fn readable(detail: &str) -> String {
    detail.split('\t').map(|field| printable(&field.replace(NEXT, "; ").replace(WHAT, ": ").replace(AND, ", ")).into_owned()).collect::<Vec<_>>().join("\t")
}

/// Dimension -> (units, change -> units).
type Tally = BTreeMap<String, (usize, BTreeMap<String, usize>)>;

/// The lines that end a build run with `--explain-misses`, from its
/// session log: how many units were compiled, and why, most common first.
pub(crate) fn summary(log: &str) -> Option<String> {
    let mut compiled = 0;
    let mut dims = Tally::new();
    // (crate, provider and chain, what the dylib guard saw), and the
    // compiled crates that reused optimized backend code (local records).
    let mut impure: Vec<(&str, &str, &str)> = Vec::new();
    let mut reused: BTreeMap<&str, bool> = BTreeMap::new();
    let mut note = |dim: &str, what: &str| {
        let entry = dims.entry(dim.to_owned()).or_default();
        entry.0 += 1;
        for change in what.split(AND).filter(|c| !c.is_empty()) {
            *entry.1.entry(change.to_owned()).or_default() += 1;
        }
    };
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let &[kind, _, _, _, detail] = f.as_slice() else { continue };
        match kind {
            "miss" => {
                compiled += 1;
                if !detail.starts_with("stored") {
                    note("not stored", detail);
                }
            }
            IMPURE_EVENT => {
                let (who, outcome) = detail.split_once(WHAT).unwrap_or((detail, ""));
                impure.push((f[1], who, outcome));
            }
            BACKEND_REUSE_EVENT => {
                *reused.entry(f[1]).or_default() |= detail.starts_with("local ");
            }
            "explain" => {
                let parts: Vec<(&str, &str)> = detail.split(NEXT).filter_map(|p| p.split_once(WHAT)).collect();
                if parts.iter().all(|(dim, _)| DERIVED.contains(dim)) {
                    let deps = parts.iter().find(|(dim, _)| *dim == "dependencies").map_or("", |p| p.1);
                    note("dependencies only", deps);
                    continue;
                }
                for (dim, what) in parts.iter().filter(|(dim, _)| !DERIVED.contains(dim)) {
                    note(dim, what);
                }
            }
            _ => {}
        }
    }
    if compiled == 0 {
        return None;
    }
    let mut rows: Vec<_> = dims.iter().collect();
    rows.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    let mut s = format!("forge: why {compiled} {} compiled (--explain-misses):", if compiled == 1 { "unit was" } else { "units were" });
    if rows.is_empty() {
        s += "\nforge:   (nothing recorded: no unit could be compared)";
    }
    for (dim, (units, whats)) in rows.iter().take(8) {
        let mut whats: Vec<(&String, &usize)> = whats.iter().collect();
        whats.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let label = match dim.as_str() {
            "new" => "nothing stored to compare with".to_owned(),
            "dependencies only" => "only dependencies differ".to_owned(),
            "sources" => "sources or env!() values".to_owned(),
            other => printable(other).into_owned(),
        };
        let _ = write!(s, "\nforge: {units:>6}  {label}");
        // The two most common changes, with how many units have each when
        // not all of them do.
        for (i, (what, n)) in whats.iter().take(2).enumerate() {
            let _ = write!(s, "{}{}", if i == 0 { ": " } else { ", " }, printable(what));
            if *n != units && dim.as_str() != "new" {
                let _ = write!(s, " ({n})");
            }
        }
        if whats.len() > 2 {
            let _ = write!(s, ", +{} other", whats.len() - 2);
        }
    }
    if rows.len() > 8 {
        let _ = write!(s, "\nforge:         {} more dimensions", rows.len() - 8);
    }
    if !impure.is_empty() {
        let _ = write!(s, "\nforge: impure proc-macros the compiled units can see (provider, dependency chain, matched symbols):");
        for (krate, who, outcome) in impure.iter().take(8) {
            let _ = write!(s, "\nforge:   {}: {}: {}", printable(krate), printable(who), printable(outcome));
        }
        if impure.len() > 8 {
            let _ = write!(s, "\nforge:   +{} other", impure.len() - 8);
        }
    }
    if !reused.is_empty() {
        let local = reused.values().filter(|l| **l).count();
        let _ = write!(
            s,
            "\nforge: {} of them reused optimized backend code ({local} from local records): rustc ran, the optimizer and code generator did not; not counted as store hits",
            reused.len(),
        );
    }
    if dims.contains_key("new") {
        let _ = write!(s, "\nforge: hint: {NO_RECORD_HINT}: build once with it where the other units were stored");
    }
    Some(s)
}

/// What became of the build's incremental packs, from its session log: how
/// many crates have one stored or restored, and why the others have none, most
/// common reason first.
pub(crate) fn pack_summary(log: &str) -> Option<String> {
    let (mut stored, mut bytes, mut restored) = (0usize, 0u64, 0usize);
    let mut skipped: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let &[PACK_EVENT, krate, size, _, detail] = f.as_slice() else { continue };
        if let Some(why) = detail.strip_prefix(PACK_SKIPPED) {
            skipped.entry(why).or_default().push(krate);
        } else if detail == PACK_STORED {
            stored += 1;
            bytes += size.parse::<u64>().unwrap_or(0);
        } else if detail == PACK_RESTORED {
            restored += 1;
        }
    }
    let count: usize = skipped.values().map(Vec::len).sum();
    if stored + restored + count == 0 {
        return None;
    }
    let mut s = format!("forge: incremental packs: {stored} stored ({}), {restored} restored, {count} skipped", crate::size::human(bytes));
    let mut rows: Vec<_> = skipped.into_iter().collect();
    rows.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
    for (why, crates) in rows {
        let _ = write!(s, "\nforge: {:>6}  {}: {}", crates.len(), printable(why), printable(&crates[..crates.len().min(3)].join(", ")));
        if crates.len() > 3 {
            let _ = write!(s, ", +{} other", crates.len() - 3);
        }
    }
    Some(s)
}

/// `forge store explain`: the stored variants of `package` (`records`,
/// with their times), grouped by version and target, each compared with
/// the newest of its group. Everything taken from a record is
/// [`printable`].
pub(crate) fn report(package: &str, version: Option<&str>, records: &[(SystemTime, KeyRecord)]) -> String {
    let mut groups: Vec<(&KeyRecord, Vec<(SystemTime, &KeyRecord)>)> = Vec::new();
    let mut sorted: Vec<&(SystemTime, KeyRecord)> = records.iter().filter(|(_, r)| version.is_none_or(|v| r.version == v)).collect();
    sorted.sort_by_key(|(time, _)| std::cmp::Reverse(*time));
    for (time, r) in sorted {
        match groups.iter_mut().find(|(first, _)| first.same_target(r)) {
            Some((_, list)) => list.push((*time, r)),
            None => groups.push((r, vec![(*time, r)])),
        }
    }
    if groups.is_empty() {
        let which = version.map_or(String::new(), |v| format!(" {v}"));
        let spec = printable(package).into_owned() + &printable(&which);
        return format!("no stored unit of {spec} has a key record\nhint: {NO_RECORD_HINT}: build with it, then run `forge store explain` again\n");
    }
    let ago = |t: SystemTime| {
        let secs = SystemTime::now().duration_since(t).map_or(0, |d| d.as_secs());
        match secs {
            0..120 => format!("{secs} s ago"),
            120..7200 => format!("{} min ago", secs / 60),
            7200..172800 => format!("{} h ago", secs / 3600),
            _ => format!("{} days ago", secs / 86400),
        }
    };
    let mut s = String::new();
    for (newest, list) in &groups {
        let source = newest.source.rsplit(['/', '\\']).take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("/");
        let kind = [newest.kind.as_str(), &source].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(", ");
        let kind = if kind.is_empty() { kind } else { format!(" ({kind})") };
        let (name, version, crate_name, kind) = (printable(&newest.package), printable(&newest.version), printable(&newest.crate_name), printable(&kind));
        let _ = writeln!(s, "{name} {version} `{crate_name}`{kind}: {} stored variant{}", list.len(), if list.len() == 1 { "" } else { "s" });
        for (i, (time, r)) in list.iter().enumerate() {
            if i == 0 {
                let _ = writeln!(s, "  newest, {}", ago(*time));
                continue;
            }
            let changes = diff(newest, r);
            let what: Vec<String> = changes
                .iter()
                .map(|c| {
                    let more = if c.what.len() > 4 { format!(", {} more", c.what.len() - 4) } else { String::new() };
                    format!("{}: {}{more}", printable(&c.dim), printable(&c.what[..c.what.len().min(4)].join(", ")))
                })
                .collect();
            let what = if what.is_empty() { "same key inputs".to_owned() } else { what.join("; ") };
            let _ = writeln!(s, "  {}: the newest differs in {what}", ago(*time));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(dim: &'static str, key: &str, digest: &str, shown: &str) -> Item {
        Item { dim, key: key.into(), digest: digest.into(), shown: shown.into() }
    }

    fn record(items: Vec<Item>) -> KeyRecord {
        KeyRecord::new("serde", "1.0.0", "serde", "lib", "src/lib.rs", items)
    }

    fn base() -> Vec<Item> {
        vec![
            item("toolchain", "rustc", "t1", ""),
            item("profile", "-C opt-level", "o3", "3"),
            item("features", "feature=\"std\"", "f", ""),
            item("dependencies", "serde_derive", "d1", ""),
            item("linker", "-C link-arg", "a", ""),
            item("linker", "-C link-arg", "b", ""),
        ]
    }

    #[test]
    fn pack_summaries_count_each_reason_once() {
        let line = |krate: &str, size: u64, detail: &str| format!("{PACK_EVENT}\t{krate}\t{size}\t0\t{detail}\n");
        assert_eq!(pack_summary("miss\tapp\t10\t5\tstored\n"), None);
        let mut log = format!("miss\tapp\t10\t5\tstored\n{}{}", line("a", 1024, PACK_STORED), line("b", 2048, PACK_STORED));
        log += &line("c", 0, PACK_RESTORED);
        log += &line("late", 0, &format!("{PACK_SKIPPED}names /x"));
        for krate in ["d", "e", "f", "g", "h"] {
            log += &line(krate, 0, &format!("{PACK_SKIPPED}has a build script"));
        }
        let expected = "forge: incremental packs: 2 stored (3.0 KiB), 1 restored, 6 skipped\n\
                        forge:      5  has a build script: d, e, f, +2 other\n\
                        forge:      1  names /x: late";
        assert_eq!(pack_summary(&log).as_deref(), Some(expected));
    }

    #[test]
    fn records_round_trip_and_reject_anything_else() {
        let r = KeyRecord::new("we\tird", "1.0.0", "c", "lib,test", "src/lib.rs", vec![item("env", "A\nB", "d", "x\ty")]);
        assert_eq!(KeyRecord::parse(&r.to_text()), Some(r.clone()));
        assert_eq!(KeyRecord::parse(r.to_text().trim_end_matches("end\n")), None);
        assert_eq!(KeyRecord::parse(&r.to_text().replace("item\t", "what\t")), None);
        assert_eq!(KeyRecord::parse("forge-manifest\t1\nend\n"), None);
    }

    #[test]
    fn differences_are_grouped_by_dimension_with_values_only_for_settings() {
        let now = record(base());
        assert_eq!(diff(&now, &record(base())), vec![]);
        let mut other = base();
        other[0].digest = "t2".into();
        other[1] = item("profile", "-C opt-level", "o0", "0");
        other[2] = item("features", "feature=\"alloc\"", "f", "");
        other[5].digest = "c".into();
        other.push(item("codegen flags", "-C target-cpu", "n", "native"));
        assert_eq!(
            diff(&now, &record(other)),
            vec![
                Change { dim: "toolchain".into(), what: vec!["rustc changed".into()] },
                Change { dim: "profile".into(), what: vec!["-C opt-level: 0 → 3".into()] },
                Change { dim: "features".into(), what: vec!["added feature=\"std\"".into(), "removed feature=\"alloc\"".into()] },
                Change { dim: "linker".into(), what: vec!["-C link-arg changed".into()] },
                Change { dim: "codegen flags".into(), what: vec!["removed -C target-cpu=native".into()] },
            ]
        );
    }

    /// Only two equal digests of `rustc -vV` say that the path or launcher
    /// changed. Records without one, in either position, still read as before.
    #[test]
    fn another_rustc_path_is_told_apart_from_another_rustc_version() {
        let rustc = |id: &str, version: &str| {
            let mut items = base();
            items[0] = item("toolchain", "rustc", id, version);
            // As read back from the store.
            KeyRecord::parse(&record(items).to_text()).unwrap()
        };
        let changed = |now: &KeyRecord, stored: &KeyRecord| diff(now, stored).into_iter().map(|c| (c.dim, c.what)).collect::<Vec<_>>();
        let says = |what: &str| vec![("toolchain".to_owned(), vec![what.to_owned()])];
        let now = rustc("t1", "v1");
        assert_eq!(changed(&now, &rustc("t2", "v1")), says("rustc path or launcher changed (`rustc -vV` output is the same)"));
        assert_eq!(changed(&now, &rustc("t2", "v2")), says("rustc changed"));
        assert_eq!(changed(&now, &rustc("t2", "")), says("rustc changed"));
        assert_eq!(changed(&rustc("t2", ""), &now), says("rustc changed"));
        assert_eq!(changed(&rustc("t2", ""), &rustc("t1", "")), says("rustc changed"));
        // The contents of the installation in the key, not its path.
        let contents = |id: &str, version: &str| rustc(id, &by_contents(version));
        let files = contents("t1", "v1");
        assert_eq!(changed(&files, &contents("t2", "v1")), says("files of rustc's installation changed (`rustc -vV` output is the same)"));
        for (a, b) in [(&files, &rustc("t2", "v1")), (&rustc("t2", "v1"), &files)] {
            assert_eq!(changed(a, b), says("rustc's installation, path or environment may have changed (`rustc -vV` output is the same)"));
        }
        for other in [contents("t2", "v2"), rustc("t2", "v2"), contents("t2", ""), rustc("t2", "")] {
            assert_eq!(changed(&files, &other), says("rustc changed"));
            assert_eq!(changed(&other, &files), says("rustc changed"));
        }
        // The digest alone is no difference: it is not in the key.
        assert_eq!(changed(&now, &rustc("t1", "")), vec![]);
    }

    #[test]
    fn the_closest_stored_unit_of_the_same_target_explains_a_miss() {
        let now = record(base());
        let mut far = base();
        far[0].digest = "t2".into();
        far[1].digest = "o0".into();
        let mut near = base();
        near[3].digest = "d2".into();
        let mut test = record(base());
        test.kind = "test".into();
        // A build script's probe, compiled as `--crate-name serde`.
        let mut probe = record(base());
        probe.source = "$TARGET/release/build/serde-0123/out/probe.rs".into();
        let stored = [record(far), test, probe, record(near)];
        assert_eq!(closest(&now, &stored), Some(vec![Change { dim: "dependencies".into(), what: vec!["serde_derive changed".into()] }]));
        assert_eq!(closest(&now, &stored[1..3]), None);
    }

    #[test]
    fn summaries_count_root_causes_apart_from_what_follows_from_them() {
        let flags = encode(&[
            Change { dim: "codegen flags".into(), what: vec!["added -C target-cpu=native".into()] },
            Change { dim: "dependencies".into(), what: vec!["a changed".into()] },
        ]);
        let deps = encode(&[Change { dim: "dependencies".into(), what: vec!["a changed".into(), "b".into(), "c".into(), "d".into()] }]);
        let profile = |what: &[&str]| encode(&[Change { dim: "profile".into(), what: what.iter().map(|w| w.to_string()).collect() }]);
        let line = |kind: &str, detail: &str| format!("{kind}\tx\t0\t0\t{detail}\n");
        let log = [
            line("miss", "stored"),
            line("explain", &flags),
            line("miss", "stored"),
            line("explain", &deps),
            line("miss", "stored"),
            line("explain", &new_unit("serde", "1.0.0")),
            line("miss", "stored"),
            line("explain", &new_unit("syn", "2.0.0")),
            line("miss", "stored"),
            line("explain", &profile(&["-C opt-level: 3 → 0", "removed -C strip=debuginfo"])),
            line("miss", "stored"),
            line("explain", &profile(&["removed -C strip=debuginfo"])),
            line("miss", "incremental"),
            line("hit", "clone"),
        ]
        .concat();
        let s = summary(&log).unwrap();
        assert_eq!(
            s,
            "forge: why 7 units were compiled (--explain-misses):\n\
             forge:      2  nothing stored to compare with: serde 1.0.0, syn 2.0.0\n\
             forge:      2  profile: removed -C strip=debuginfo, -C opt-level: 3 → 0 (1)\n\
             forge:      1  codegen flags: added -C target-cpu=native\n\
             forge:      1  only dependencies differ: a changed, b, +2 other\n\
             forge:      1  not stored: incremental\n\
             forge: hint: key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store: build once with it where the other units were stored"
        );
        assert_eq!(summary(&line("hit", "clone")), None);
        assert_eq!(readable(&flags), "codegen flags: added -C target-cpu=native; dependencies: a changed");
        // No hint when every unit had something to be compared with.
        assert!(!summary(&[line("miss", "stored"), line("explain", &flags)].concat()).unwrap().contains("hint"));
    }

    /// What a record holds is printed with its control characters escaped:
    /// no escape sequence (CSI, OSC, C1) reaches the terminal, no line break
    /// starts a line of its own, and no separator splits an explanation.
    #[test]
    fn control_characters_from_records_are_printed_escaped() {
        assert!(matches!(printable("-C opt-level: 3 → 0"), Cow::Borrowed(_)));
        assert_eq!(printable("a\x1b[2Jb\x1b]0;title\x07c\u{9b}31md\x7fe\nf\tg\u{1e}h"), "a\\u{1b}[2Jb\\u{1b}]0;title\\u{7}c\\u{9b}31md\\u{7f}e\\u{a}f\\u{9}g\\u{1e}h");
        // Text that reads otherwise than it is ("Trojan Source"), or breaks a line.
        let reordering = ['\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}', '\u{202e}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}', '\u{200e}', '\u{200f}', '\u{061c}', '\u{2028}', '\u{2029}'];
        for c in reordering {
            assert_eq!(printable(&format!("cfg{c}x")), format!("cfg{}x", c.escape_unicode()));
        }
        // Other text outside ASCII is left as it is.
        assert!(matches!(printable("café שלום ‍"), Cow::Borrowed(_)));
        let safe = |s: &str| !s.chars().any(|c| c.is_control() && c != '\n');

        let evil = "x\x1b]8;;https://evil.example\x07click\n\u{9b}2J";
        let crafted = |extra: bool| {
            let mut items = vec![item("cfg", evil, "d1", evil)];
            if extra {
                items.push(item("env", evil, "d2", ""));
            }
            KeyRecord::new(evil, evil, evil, evil, evil, items)
        };
        let (older, newest) = (crafted(false), crafted(true));
        assert_eq!(KeyRecord::parse(&newest.to_text()).as_ref(), Some(&newest));
        let now = SystemTime::now();
        let shown = report(evil, Some(evil), &[(now, newest.clone()), (now - std::time::Duration::from_secs(60), older.clone())]);
        assert!(safe(&shown), "{shown:?}");
        assert_eq!(shown.lines().count(), 3, "{shown}");
        assert!(shown.contains("the newest differs in env: added x\\u{1b}]8;;https://evil.example\\u{7}click\\u{a}\\u{9b}2J\n"), "{shown}");
        let missing = report(evil, None, &[]);
        assert!(safe(&missing) && missing.lines().count() == 2, "{missing}");

        // A build's explanation of a miss: in the session log, and printed.
        let detail = encode(&diff(&newest, &older));
        assert!(!detail.contains(['\t', '\n', '\x1b', '\u{9b}']), "{detail:?}");
        let explained = format!("miss\tx\t0\t0\tstored\nexplain\tx\t0\t0\t{detail}\nmiss\tx\t0\t0\tstored\nexplain\tx\t0\t0\t{}\n", new_unit(evil, evil));
        let s = summary(&explained).unwrap();
        assert!(safe(&s), "{s:?}");
        assert_eq!(s.lines().count(), 4, "{s}");
        assert!(safe(&readable(&detail)) && safe(&readable(&new_unit(evil, evil))));
    }
}
