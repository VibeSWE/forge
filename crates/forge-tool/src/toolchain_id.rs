//! What is in a rustup installation, so that two of them with the same
//! contents share the units of the store.
//!
//! A unit's key holds an identity of rustc. It used to be the output of
//! `rustc -vV` and rustc's path: the same release installed twice (`stable`
//! and `1.100.1`), or on two machines under other names, had two. Neither
//! that output, nor a name, nor rustup's manifests prove that two compilers
//! are the same, so [`identify`] hashes the files themselves:
//!
//! * `bin/rustc` and the libraries it loads (`lib`, or `bin/*.dll`);
//! * everything rustc reads for host code: `lib/rustlib/<host>` (the
//!   standard library, `rust-lld`, `rust-objcopy`) and `lib/rustlib/etc`.
//!
//! `forge setup` adds the `llvm-tools` component, which a plain rustup
//! installation does not have. It counts for the units that are linked: rustc
//! puts the directory of these tools first in the linker's `PATH`, and its own
//! `rust-objcopy` can load the component's libLLVM. For a library rustc starts
//! no program of that directory, so the component does not count
//! ([`Installation::id`]).
//!
//! The front-end does it once per installation. `$FORGE_HOME/cache` keeps
//! the digest of each file with its identity (inode, size, times), and later
//! builds only look at those. A unit is stored under the shared identity when
//! no file changed while it was compiled ([`Installation::unchanged`]).
//!
//! Same compilers, same outputs, except for the installation's own path. A
//! linked image can hold it (the debug map of a Mach-O image names the
//! objects of the standard library): a unit whose outputs or messages name
//! it stays with its installation (see `wrapper::Unit::put`). With the
//! sources of the standard library installed (`rust-src`), rustc writes
//! their path in most of what it compiles, sometimes where no search finds
//! it (bitcode): such an installation shares nothing.
//!
//! In doubt, there is no shared identity and the path stays in the key: not
//! a rustup installation, a launcher or a proxy, a linked toolchain, a
//! symbolic link anywhere in it, a file that cannot be read, a name that is
//! not spelled as on disk.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use crate::hash::Hasher;
use crate::store::{self, FileIdentity};
use crate::wrapper::parallel_map;

const HEADER: &str = "forge toolchain contents 1";
/// More files than any installation has: not one.
const MAX_FILES: usize = 10_000;

/// The programs of the `llvm-tools` component, in `lib/rustlib/<host>/bin`.
/// rustc runs none of them by name, unlike `rust-lld`, `gcc-ld`,
/// `rust-objcopy`, `wasm-component-ld` and `llvm-bitcode-linker`. A program
/// that is not listed only keeps installations apart.
const LLVM_TOOLS: [&str; 15] = [
    "llc", "llubi", "llvm-ar", "llvm-as", "llvm-cov", "llvm-dis", "llvm-link", "llvm-nm", "llvm-objcopy", "llvm-objdump", "llvm-profdata",
    "llvm-readobj", "llvm-size", "llvm-strip", "opt",
];

struct File {
    /// Below the root, with `/`.
    rel: String,
    /// [`FileIdentity::stamp_string`] when it was hashed.
    stamp: String,
    /// It had stopped changing by then: the same stamp means the same bytes.
    settled: bool,
    sha: String,
}

pub(crate) struct Installation {
    root: PathBuf,
    host: String,
    version: String,
    /// By name.
    files: Vec<File>,
}

/// The file and link types of a directory's entries, by name.
fn entries(dir: &Path) -> Option<Vec<(String, fs::FileType)>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name().into_string().ok().filter(|n| !n.contains(['\t', '\n', '\r']))?;
        let kind = entry.file_type().ok()?;
        // Its target may be anywhere.
        if kind.is_symlink() {
            return None;
        }
        out.push((name, kind));
    }
    Some(out)
}

fn walk(root: &Path, rel: &str, skip: &str, out: &mut Vec<String>) -> Option<()> {
    for (name, kind) in entries(&root.join(rel))? {
        let rel = format!("{rel}/{name}");
        if kind.is_dir() {
            if rel != skip {
                walk(root, &rel, skip, out)?;
            }
        } else if kind.is_file() {
            out.push(rel);
        } else {
            return None;
        }
        if out.len() > MAX_FILES {
            return None;
        }
    }
    Some(())
}

/// The files of the installation at `root` that decide what it compiles for
/// `host`, by name, and their identities. The other targets are left out
/// (only host code is shared), and so are tools rustc does not run.
fn scan(root: &Path, host: &str) -> Option<Vec<(String, FileIdentity)>> {
    if host.is_empty() || host.contains(['/', '\\', '.']) {
        return None;
    }
    let rustc = format!("bin/rustc{}", std::env::consts::EXE_SUFFIX);
    let rustlib = format!("lib/rustlib/{host}");
    // `rust-src` and `rustc-dev`: sources whose path rustc writes in its
    // outputs.
    if ["src", "rustc-src"].iter().any(|dir| fs::symlink_metadata(root.join("lib/rustlib").join(dir)).is_ok()) {
        return None;
    }
    // Where case does not matter, `STABLE` opens `stable`, and rustc writes
    // the name on disk in its outputs: `named_in` would look for another one.
    let name = root.file_name()?;
    if !fs::read_dir(root.parent()?).ok()?.flatten().any(|entry| entry.file_name() == name) {
        return None;
    }
    // The parents of the root may be links; what is in it may not.
    for dir in ["", "bin", "lib", "lib/rustlib", &rustc, &rustlib] {
        let path = if dir.is_empty() { root.to_owned() } else { root.join(dir) };
        if fs::symlink_metadata(path).ok()?.is_symlink() {
            return None;
        }
    }
    let mut names = Vec::new();
    // Windows loads the libraries of `bin/rustc.exe` from there.
    for (name, kind) in entries(&root.join("bin"))? {
        if kind.is_file() && Path::new(&name).extension().is_some_and(|e| e.eq_ignore_ascii_case("dll")) {
            names.push(format!("bin/{name}"));
        }
    }
    walk(root, "lib", "lib/rustlib", &mut names)?;
    walk(root, &rustlib, "", &mut names)?;
    if root.join("lib/rustlib/etc").exists() {
        walk(root, "lib/rustlib/etc", "", &mut names)?;
    }
    if !names.iter().any(|n| n.contains("rustc_driver-")) {
        return None;
    }
    names.push(rustc);
    names.sort();
    names.into_iter().map(|name| FileIdentity::from_path(&root.join(&name)).map(|id| (name, id))).collect()
}

fn record_path(root: &Path) -> PathBuf {
    let mut h = Hasher::derive_key("forge toolchain contents record");
    h.field(root.as_os_str().as_encoded_bytes());
    store::forge_home().join("cache").join(format!("toolchain-{}", &h.hex()[..24]))
}

/// The digest of a file that has the identity `id` before and after.
fn digest(path: &Path, id: &FileIdentity) -> Option<String> {
    let file = fs::File::open(path).ok()?;
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&file).ok()?;
    (FileIdentity::from_file(&file)? == *id && FileIdentity::from_path(path)? == *id).then(|| hasher.finalize().to_hex().to_string())
}

/// Does the `rustc` of this installation run the compiler that is in it?
/// rustc finds its sysroot from the `rustc_driver` library it has loaded, so
/// a program that starts another rustc gives another answer.
fn runs_its_own_driver(rustc: &Path, root: &Path) -> bool {
    let out = crate::child::output(Command::new(rustc).args(["--print", "sysroot"]));
    let Some(out) = out.ok().filter(|o| o.status.success()) else { return false };
    let Ok(sysroot) = String::from_utf8(out.stdout) else { return false };
    matches!((Path::new(sysroot.trim_end()).canonicalize(), root.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Hashes the installation `rustc` is in, unless it was already, and returns
/// the record for [`Installation::read`]. The caller has checked that `rustc`
/// is a toolchain's own binary, in a directory of rustup's.
pub(crate) fn identify(rustc: &Path, version: &str, host: &str) -> Option<PathBuf> {
    let root = rustc.parent()?.parent()?;
    let started = SystemTime::now();
    let mut found = scan(root, host)?;
    let record = record_path(root);
    let known = Installation::read(&record).filter(|i| i.root == root);
    if let Some(i) = &known
        && (i.version.as_str(), i.host.as_str()) == (version, host)
        && i.files.iter().all(|f| f.settled)
        && i.lists(&found)
    {
        return Some(record);
    }
    if !runs_its_own_driver(rustc, root) {
        return None;
    }
    let known: HashMap<&str, &File> = known.iter().flat_map(|i| &i.files).filter(|f| f.settled).map(|f| (f.rel.as_str(), f)).collect();
    // The two large libraries first: they take as long as all the others.
    found.sort_by_key(|(_, id)| std::cmp::Reverse(id.len));
    let hash = |(rel, id): (String, FileIdentity)| {
        let stamp = id.stamp_string();
        let sha = match known.get(rel.as_str()) {
            Some(f) if f.stamp == stamp => f.sha.clone(),
            _ => digest(&root.join(&rel), &id)?,
        };
        Some(File { rel, stamp, settled: id.settled(started), sha })
    };
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let mut files = parallel_map(found, workers, hash, Option::is_none).into_iter().map(Option::flatten).collect::<Option<Vec<_>>>()?;
    files.sort_by(|a, b| a.rel.cmp(&b.rel));
    let now = Installation { root: root.to_owned(), host: host.into(), version: version.into(), files };
    crate::front::write_cache_atomic(&record, &now.to_text()?).ok()?;
    Some(record)
}

impl Installation {
    fn to_text(&self) -> Option<String> {
        let root = self.root.to_str().filter(|r| !r.contains(['\n', '\r']))?;
        let version = self.version.trim_end().replace('\n', "\t");
        let mut out = format!("{HEADER}\n{root}\n{}\n{version}\n", self.host);
        for f in &self.files {
            out.push_str(&format!("{}\t{}\t{}\t{}\n", f.sha, u8::from(f.settled), f.stamp, f.rel));
        }
        // A file cut short is not a record.
        out.push_str("end\n");
        Some(out)
    }

    pub(crate) fn read(record: &Path) -> Option<Installation> {
        let text = fs::read_to_string(record).ok()?;
        let mut lines = text.strip_suffix("end\n")?.lines();
        if lines.next()? != HEADER {
            return None;
        }
        let root = PathBuf::from(lines.next()?);
        let host = lines.next()?.to_owned();
        let version = lines.next()?.replace('\t', "\n") + "\n";
        let files = lines
            .map(|line| {
                let mut parts = line.splitn(4, '\t');
                let (sha, settled, stamp, rel) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
                Some(File { rel: rel.into(), stamp: stamp.into(), settled: settled == "1", sha: sha.into() })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Installation { root, host, version, files })
    }

    fn lists(&self, found: &[(String, FileIdentity)]) -> bool {
        self.files.len() == found.len() && self.files.iter().zip(found).all(|(f, (rel, id))| f.rel == *rel && f.stamp == id.stamp_string())
    }

    /// The identity all installations with these contents have, for a unit
    /// that is linked or for a library.
    pub(crate) fn id(&self, link: bool) -> String {
        // 2: a program stored under the first could name the target directory
        // of another installation's build.
        let mut h = Hasher::derive_key("forge store v2 rustc contents id 2");
        h.field(&self.version);
        h.field(&self.host);
        for f in self.files.iter().filter(|f| link || !self.of_llvm_tools(f)) {
            h.field(&f.rel);
            h.field(&f.sha);
        }
        h.hex()
    }

    /// Is this file of the `llvm-tools` component? By its name: rustup's
    /// manifests prove nothing. The component's libLLVM is a copy of rustc's.
    fn of_llvm_tools(&self, file: &File) -> bool {
        let Some(rel) = file.rel.strip_prefix("lib/rustlib/").and_then(|rel| rel.strip_prefix(self.host.as_str())) else { return false };
        if let Some(name) = rel.strip_prefix("/bin/") {
            return LLVM_TOOLS.contains(&name.strip_suffix(std::env::consts::EXE_SUFFIX).unwrap_or(name));
        }
        rel.strip_prefix("/lib/").is_some_and(|name| {
            name.starts_with("libLLVM") && self.files.iter().any(|own| own.rel.strip_prefix("lib/") == Some(name) && own.sha == file.sha)
        })
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn rustc(&self) -> PathBuf {
        self.root.join("bin").join(format!("rustc{}", std::env::consts::EXE_SUFFIX))
    }

    /// Is every file still the one that was hashed? No file is read.
    pub(crate) fn unchanged(&self) -> bool {
        scan(&self.root, &self.host).is_some_and(|found| self.lists(&found))
    }

    /// Does the environment make the loader add a library to rustc, or take
    /// one of rustc's own from another directory?
    pub(crate) fn loader_overridden(&self, var: impl Fn(&str) -> Option<OsString>) -> bool {
        let set = |name: &str| var(name).filter(|v| !v.is_empty());
        if ["LD_PRELOAD", "LD_AUDIT", "DYLD_INSERT_LIBRARIES"].iter().any(|v| set(v).is_some()) {
            return true;
        }
        let own: Vec<&str> = self.files.iter().filter_map(|f| f.rel.strip_prefix("lib/")).filter(|n| !n.contains('/')).collect();
        ["LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"].iter().filter_map(|v| set(v)).any(|dirs| {
            std::env::split_paths(&dirs).any(|dir| {
                own.iter().any(|name| {
                    let there = FileIdentity::from_path(&dir.join(name));
                    there.is_some_and(|there| FileIdentity::from_path(&self.root.join("lib").join(name)).is_none_or(|own| !own.same_file(&there)))
                })
            })
        })
    }

    /// Does `data` name this installation? The name of its directory is in
    /// every spelling of its path, and is what `RUSTUP_TOOLCHAIN` holds.
    pub(crate) fn named_in(&self, data: &[u8]) -> bool {
        let Some(name) = self.root.file_name().and_then(OsStr::to_str) else { return true };
        let found = |needle: &[u8]| memchr::memmem::find(data, needle).is_some();
        // PDBs and resources.
        found(name.as_bytes()) || (cfg!(windows) && found(&name.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOST: &str = "aarch64-apple-darwin";

    fn installation(dir: &Path, name: &str) -> PathBuf {
        let root = dir.join("toolchains").join(name);
        for (rel, text) in [
            (format!("bin/rustc{}", std::env::consts::EXE_SUFFIX), "launcher"),
            ("bin/cargo".into(), "not hashed"),
            ("lib/librustc_driver-1.dylib".into(), "driver"),
            ("lib/libLLVM.dylib".into(), "llvm"),
            (format!("lib/rustlib/{HOST}/lib/libstd-1.rlib"), "std"),
            ("lib/rustlib/etc/gdb_load_rust_pretty_printers.py".into(), "gdb"),
            ("lib/rustlib/wasm32-unknown-unknown/lib/libstd-2.rlib".into(), "not hashed"),
            ("lib/rustlib/components".into(), "not hashed"),
        ] {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        root
    }

    /// [`identify`] without running the fake rustc.
    fn read(root: &Path) -> Option<Installation> {
        let found = scan(root, HOST)?;
        let files = found
            .into_iter()
            .map(|(rel, id)| File { stamp: id.stamp_string(), settled: true, sha: digest(&root.join(&rel), &id).unwrap(), rel })
            .collect();
        Some(Installation { root: root.into(), host: HOST.into(), version: "rustc 1\nhost: x\n".into(), files })
    }

    #[test]
    fn the_identity_is_what_the_files_contain_not_where_they_are() {
        let dir = store::test_dir("toolchain-id");
        let (a, b) = (installation(&dir, "stable"), installation(&dir, "1.100.1"));
        let id = read(&a).unwrap().id(true);
        assert_eq!(id, read(&b).unwrap().id(true));
        // Neither cargo, nor another target, nor rustup's own files.
        for rel in ["bin/cargo", "lib/rustlib/wasm32-unknown-unknown/lib/libstd-2.rlib", "lib/rustlib/components"] {
            fs::write(b.join(rel), "other").unwrap();
        }
        assert_eq!(id, read(&b).unwrap().id(true));
        // Any file rustc can read, whatever `rustc -vV` prints.
        let rustc = format!("bin/rustc{}", std::env::consts::EXE_SUFFIX);
        let std = format!("lib/rustlib/{HOST}/lib/libstd-1.rlib");
        for rel in [rustc.as_str(), "lib/librustc_driver-1.dylib", "lib/libLLVM.dylib", &std, "lib/rustlib/etc/gdb_load_rust_pretty_printers.py"] {
            let old = fs::read(b.join(rel)).unwrap();
            fs::write(b.join(rel), "modified").unwrap();
            assert_ne!(id, read(&b).unwrap().id(true), "{rel}");
            fs::write(b.join(rel), old).unwrap();
            assert_eq!(id, read(&b).unwrap().id(true), "{rel}");
        }
        // Added.
        let extra = b.join(format!("lib/rustlib/{HOST}/lib/libextra.rlib"));
        fs::write(&extra, "").unwrap();
        assert_ne!(id, read(&b).unwrap().id(true));
        fs::remove_file(&extra).unwrap();
        assert_eq!(id, read(&b).unwrap().id(true));
        // With the sources of the standard library, none.
        let known = read(&b).unwrap();
        fs::create_dir_all(b.join("lib/rustlib/src/rust")).unwrap();
        assert!(read(&b).is_none());
        assert!(!known.unchanged());
        let _ = fs::remove_dir_all(dir);
    }

    /// `llvm-tools` on one side only: the same identity for libraries, not
    /// for what is linked.
    #[test]
    fn llvm_tools_only_count_for_links() {
        let dir = store::test_dir("toolchain-llvm-tools");
        let (plain, setup) = (installation(&dir, "stable"), installation(&dir, "1.100.1"));
        let ids = |root: &Path| read(root).map(|i| (i.id(false), i.id(true))).unwrap();
        let (library, linked) = ids(&plain);
        assert_eq!(library, linked);
        let host = setup.join(format!("lib/rustlib/{HOST}"));
        fs::create_dir_all(host.join("bin/gcc-ld")).unwrap();
        for tool in LLVM_TOOLS {
            fs::write(host.join(format!("bin/{tool}{}", std::env::consts::EXE_SUFFIX)), tool).unwrap();
        }
        let llvm = host.join("lib/libLLVM.dylib");
        fs::copy(setup.join("lib/libLLVM.dylib"), &llvm).unwrap();
        assert_eq!(ids(&setup).0, library);
        assert_ne!(ids(&setup).1, linked);
        // A libLLVM that is not rustc's.
        fs::write(&llvm, "other").unwrap();
        assert_ne!(ids(&setup).0, library);
        fs::remove_file(&llvm).unwrap();
        // What rustc runs or has not, and programs that are not known.
        for file in ["lib/libLLVM-2.dylib", "bin/rust-lld", "bin/rust-objcopy", "bin/llvm-bitcode-linker", "bin/gcc-ld/llc", "bin/llvm-new"] {
            assert_eq!(ids(&setup).0, library);
            fs::write(host.join(file), "").unwrap();
            assert_ne!(ids(&setup).0, library, "{file}");
            fs::remove_file(host.join(file)).unwrap();
        }
        let _ = fs::remove_dir_all(dir);
    }

    /// Where case does not matter, an installation only has an identity under
    /// its name on disk: the one rustc writes in what it links.
    #[test]
    fn another_spelling_of_the_name_has_no_identity() {
        let dir = store::test_dir("toolchain-case");
        let root = installation(&dir, "stable");
        assert!(read(&root).is_some());
        assert!(read(&root.with_file_name("STABLE")).is_none());
        // The names above it are not looked for in outputs.
        let above = dir.join("TOOLCHAINS/stable");
        assert_eq!(read(&above).is_some(), above.exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_change_is_seen_without_reading_the_files() {
        let dir = store::test_dir("toolchain-unchanged");
        let root = installation(&dir, "stable");
        let known = read(&root).unwrap();
        assert!(known.unchanged());
        // The same length and modification time.
        let std = root.join(format!("lib/rustlib/{HOST}/lib/libstd-1.rlib"));
        let time = fs::metadata(&std).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        fs::write(&std, "STD").unwrap();
        fs::File::options().write(true).open(&std).unwrap().set_modified(time).unwrap();
        assert!(!known.unchanged());
        let known = read(&root).unwrap();
        fs::write(root.join("lib/libother.dylib"), "").unwrap();
        assert!(!known.unchanged());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    #[cfg(unix)]
    fn links_have_no_identity() {
        use std::os::unix::fs::symlink;
        let dir = store::test_dir("toolchain-links");
        let root = installation(&dir, "stable");
        // A linked toolchain (`rustup toolchain link`).
        symlink(&root, dir.join("toolchains/linked")).unwrap();
        assert!(read(&dir.join("toolchains/linked")).is_none());
        // Its parents may be links.
        symlink(dir.join("toolchains"), dir.join("elsewhere")).unwrap();
        assert_eq!(read(&dir.join("elsewhere/stable")).unwrap().id(true), read(&root).unwrap().id(true));
        symlink(dir.join("nowhere"), root.join("lib/libz.dylib")).unwrap();
        assert!(read(&root).is_none());
        fs::remove_file(root.join("lib/libz.dylib")).unwrap();
        assert!(read(&root).is_some());
        // Not an installation of rustc.
        fs::remove_file(root.join("lib/librustc_driver-1.dylib")).unwrap();
        assert!(read(&root).is_none());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_record_reads_back_whole_or_not_at_all() {
        let dir = store::test_dir("toolchain-record");
        let known = read(&installation(&dir, "stable")).unwrap();
        let text = known.to_text().unwrap();
        let record = dir.join("record");
        fs::write(&record, &text).unwrap();
        let back = Installation::read(&record).unwrap();
        assert_eq!((back.id(true), back.id(false)), (known.id(true), known.id(false)));
        assert_eq!((back.root(), &back.version), (known.root(), &known.version));
        assert!(back.unchanged());
        for cut in [0, 10, text.len() / 2, text.len() - 1] {
            fs::write(&record, &text[..cut]).unwrap();
            assert!(Installation::read(&record).is_none(), "{cut}");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn libraries_of_rustc_from_elsewhere_are_noticed() {
        let dir = store::test_dir("toolchain-loader");
        let root = installation(&dir, "stable");
        let known = read(&root).unwrap();
        let with = |name: &str, value: &Path| {
            let (name, value) = (name.to_owned(), value.as_os_str().to_owned());
            known.loader_overridden(move |v| (v == name).then(|| value.clone()))
        };
        let other = dir.join("other");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("libz.so"), "").unwrap();
        assert!(!known.loader_overridden(|_| None));
        assert!(!with("LD_LIBRARY_PATH", &other));
        assert!(!with("LD_LIBRARY_PATH", &root.join("lib")));
        assert!(with("LD_PRELOAD", &other.join("libz.so")));
        fs::write(other.join("libLLVM.dylib"), "llvm").unwrap();
        assert!(with("LD_LIBRARY_PATH", &other));
        assert!(with("DYLD_LIBRARY_PATH", &other));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn the_installation_is_recognized_in_any_spelling_of_its_path() {
        let dir = store::test_dir("toolchain-named");
        let known = read(&installation(&dir, "stable-aarch64-apple-darwin")).unwrap();
        for text in [
            "/home/me/.rustup/toolchains/stable-aarch64-apple-darwin/lib/rustlib/src/rust/library/core/src/x.rs",
            r"C:\Users\me\.rustup\toolchains\stable-aarch64-apple-darwin\lib",
            r"C:\\Users\\me\\.rustup\\toolchains\\stable-aarch64-apple-darwin\\lib",
            "../toolchains/stable-aarch64-apple-darwin/bin/rustc",
        ] {
            assert!(known.named_in(text.as_bytes()), "{text}");
        }
        assert!(!known.named_in(b"/rustc/20ddd0171/library/core/src/x.rs for aarch64-apple-darwin"));
        let _ = fs::remove_dir_all(dir);
    }
}
