//! One release of Rust installed twice (`stable` and `1.100.1`): the units
//! of one installation serve the other when their files are the same, and
//! only then. What `rustc -vV` prints, names and manifests prove nothing
//! (issue #1771).
//!
//! Compiles with LLVM, with copies of the toolchain the tests run with.

#[path = "common/installation.rs"]
mod installation;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use installation::{install, libstd, tool};

/// `math` has no code of the standard library, `text` instantiates some, and
/// `both` is built on them.
const FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"math\", \"text\", \"both\"]\nresolver = \"2\"\n"),
    ("math/Cargo.toml", "[package]\nname = \"math\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("math/src/lib.rs", "pub fn other(x: u32) -> u32 { x ^ 1 }\n"),
    ("text/Cargo.toml", "[package]\nname = \"text\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("text/src/lib.rs", "pub fn sorted(mut v: Vec<String>) -> Vec<String> { v.sort(); v.insert(0, String::new()); v }\n"),
    ("both/Cargo.toml", "[package]\nname = \"both\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmath = { path = \"../math\" }\ntext = { path = \"../text\" }\n"),
    ("both/src/lib.rs", "pub fn run() -> usize { text::sorted(vec![]).len() + math::other(1) as usize }\n"),
];

struct Sandbox(PathBuf);

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-identical-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for (file, text) in FILES {
            let path = dir.join("project").join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        // The temporary directory of macOS is behind a link (`/var`): see
        // `a_program_that_names_the_target_directory_is_not_stored`.
        #[cfg(unix)]
        let dir = dir.canonicalize().unwrap();
        Sandbox(dir)
    }

    /// Builds the project from nothing with the toolchain at `root`: how
    /// many units came from `store`, and how many were compiled.
    fn build(&self, root: &Path, store: &str, env: &[(&str, &str)]) -> (usize, usize) {
        self.cargo(&["build"], root, store, env)
    }

    fn cargo(&self, args: &[&str], root: &Path, store: &str, env: &[(&str, &str)]) -> (usize, usize) {
        let _ = fs::remove_dir_all(self.0.join("target"));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_", "SOURCE_DATE_EPOCH", "LD_", "DYLD_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.args(args).arg("--llvm").current_dir(self.0.join("project"));
        cmd.env("FORGE_CARGO", tool(root, "cargo")).env("FORGE_RUSTC", tool(root, "rustc"));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_STORE", self.0.join(store)).env("CARGO_TARGET_DIR", self.0.join("target"));
        cmd.env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true").env("RUSTFLAGS", "");
        // Incremental libraries have random names of objects in them.
        cmd.env("CARGO_INCREMENTAL", "0").env("FORGE_VERBOSE", "1");
        for (name, value) in env {
            // Not set, for an empty value.
            if value.is_empty() { cmd.env_remove(name) } else { cmd.env(name, value) };
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        fs::write(self.0.join("log"), &*stderr).unwrap();
        assert!(out.status.success(), "{stderr}");
        let line = stderr.lines().find(|l| l.contains("from the store")).unwrap_or_else(|| panic!("{stderr}"));
        let before = |what: &str| line[..line.find(what).unwrap()].split_whitespace().next_back().unwrap().parse().unwrap();
        (before(" unit"), before(" compiled"))
    }

    /// Adds two programs, `both` and one without the standard library, `bare`:
    /// five units in all.
    #[cfg(target_os = "macos")]
    fn add_programs(&self) {
        for (file, text) in [
            ("Cargo.toml", "[workspace]\nmembers = [\"math\", \"text\", \"both\", \"bare\"]\nresolver = \"2\"\n[profile.dev]\npanic = \"abort\"\n[profile.release]\npanic = \"abort\"\n"),
            ("math/src/lib.rs", "#![no_std]\n#[inline(never)]\npub fn other(x: u32) -> u32 { x ^ 1 }\n"),
            ("both/src/main.rs", "fn main() { println!(\"{}\", both::run()); }\n"),
            ("bare/Cargo.toml", "[package]\nname = \"bare\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmath = { path = \"../math\" }\n"),
            (
                "bare/src/main.rs",
                "#![no_std]\n#![no_main]\n#[panic_handler]\nfn panic(_: &core::panic::PanicInfo) -> ! { loop {} }\n\
                 #[link(name = \"System\")]\nextern \"C\" {}\n#[no_mangle]\npub extern \"C\" fn main() -> i32 { math::other(1) as i32 }\n",
            ),
        ] {
            let path = self.0.join("project").join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
    }

    /// Does the last build say `what` of a unit, on one line?
    fn says(&self, what: &[&str]) -> bool {
        fs::read_to_string(self.0.join("log")).unwrap().lines().any(|line| what.iter().all(|w| line.contains(w)))
    }

    /// What the last build wrote for the libraries, by name.
    fn libraries(&self) -> Vec<(String, Vec<u8>)> {
        // Where they are depends on the version of Cargo; `.forge-ids` has
        // records of the same names.
        let mut out = Vec::new();
        let mut dirs = vec![self.0.join("target/debug")];
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(dir).unwrap().flatten() {
                let name = entry.file_name().into_string().unwrap();
                if entry.file_type().unwrap().is_dir() {
                    dirs.extend((name != ".forge-ids").then(|| entry.path()));
                } else if name.contains('-') && (name.ends_with(".rlib") || name.ends_with(".rmeta")) {
                    out.push((name, fs::read(entry.path()).unwrap()));
                }
            }
        }
        out.sort();
        assert_eq!(out.len(), 6, "{:?}", out.iter().map(|(name, _)| name).collect::<Vec<_>>());
        out
    }
}

fn contains(data: &[u8], needle: &str) -> bool {
    memchr::memmem::find(data, needle.as_bytes()).is_some()
}

/// Replaces `old` by `new` (of the same length) in the file, whose size and
/// modification time stay the same.
fn patch(path: &Path, old: &str, new: &str) {
    assert_eq!(old.len(), new.len());
    let time = fs::metadata(path).unwrap().modified().unwrap();
    let mut data = fs::read(path).unwrap();
    let at = memchr::memmem::find(&data, old.as_bytes()).unwrap_or_else(|| panic!("no {old:?} in {}", path.display()));
    data[at..at + old.len()].copy_from_slice(new.as_bytes());
    // A new file: the old one may be a link to another installation's.
    fs::remove_file(path).unwrap();
    fs::write(path, data).unwrap();
    fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
}

#[test]
fn installations_with_the_same_files_share_units_and_modified_ones_do_not() {
    let s = Sandbox::new("same");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], false) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };

    // What each installation writes on its own is the same.
    assert_eq!(s.build(stable, "store", &[]), (0, 3));
    let expected = s.libraries();
    assert_eq!(s.build(numeric, "other-store", &[]), (0, 3));
    assert!(s.libraries() == expected, "the outputs depend on the installation");
    // So one takes the units of the other, in both directions.
    assert_eq!(s.build(numeric, "store", &[]), (3, 0));
    assert!(s.libraries() == expected);
    assert_eq!(s.build(stable, "other-store", &[]), (3, 0));

    // Incremental units too, as `forge build` makes them by default.
    let incremental = ("CARGO_INCREMENTAL", "");
    assert_eq!(s.build(stable, "incremental-store", &[incremental]), (0, 3));
    assert_eq!(s.build(numeric, "incremental-store", &[incremental]), (3, 0));

    // Another standard library in the same release, of the same size and
    // time: nothing is shared, and the modified installation has its own.
    let std = libstd(numeric);
    patch(&std, "/rustc/", "/RUSTC/");
    assert_eq!(s.build(numeric, "store", &[]), (0, 3));
    assert_eq!(s.build(numeric, "store", &[]), (3, 0));
    assert_eq!(s.build(stable, "store", &[]), (3, 0));
    patch(&std, "/RUSTC/", "/rustc/");
    assert_eq!(s.build(numeric, "store", &[]), (3, 0));
    // A component more.
    let extra = std.with_file_name("libextra-0.rlib");
    fs::write(&extra, "").unwrap();
    assert_eq!(s.build(numeric, "other-store", &[]), (0, 3));
    fs::remove_file(&extra).unwrap();

    // `--sysroot` names other files than those of the installation.
    let flags = format!("--sysroot={}", stable.display());
    assert_eq!(s.build(stable, "sysroot-store", &[("RUSTFLAGS", &flags)]), (0, 3));
    assert_eq!(s.build(numeric, "sysroot-store", &[("RUSTFLAGS", &flags)]), (0, 3));

    #[cfg(unix)]
    {
        // A script that starts the same rustc, where rustc should be.
        let rustc = tool(numeric, "rustc");
        let moved = numeric.join("bin/rustc-moved");
        fs::rename(&rustc, &moved).unwrap();
        for (target, store) in [(&moved, "own-script-store"), (&tool(stable, "rustc"), "script-store")] {
            fs::write(&rustc, format!("#!/bin/sh\nexec '{}' \"$@\"\n", target.display())).unwrap();
            fs::set_permissions(&rustc, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            assert_eq!(s.build(stable, store, &[]), (0, 3));
            assert_eq!(s.build(numeric, store, &[]), (0, 3));
        }
        fs::rename(&moved, &rustc).unwrap();
        assert_eq!(s.build(numeric, "store", &[]), (3, 0));
        // A link to an installation (`rustup toolchain link`).
        let linked = s.0.join("toolchains/linked-test");
        std::os::unix::fs::symlink(numeric, &linked).unwrap();
        assert_eq!(s.build(&linked, "store", &[]), (0, 3));
    }
}

/// `--explain-misses` does not say that rustc moved when it is the files at
/// the same path that changed. Whether its path is in the key can change too.
#[test]
fn a_modified_installation_is_not_said_to_have_moved() {
    let s = Sandbox::new("explain");
    let Some(roots) = install(&s.0, &["stable-test"], false) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let build = || s.build(&roots[0], "store", &[("FORGE_EXPLAIN_MISSES", "1")]);
    let says = |what: &str| {
        let line = format!(" 3  toolchain: {what} (`rustc -vV` output is the same)");
        assert!(s.says(&[&line]), "{line}: {}", fs::read_to_string(s.0.join("log")).unwrap());
    };
    assert_eq!(build(), (0, 3));
    let std = libstd(&roots[0]);
    patch(&std, "/rustc/", "/RUSTC/");
    assert_eq!(build(), (0, 3));
    says("files of rustc's installation changed");
    assert!(!s.says(&["rustc path"]));
    patch(&std, "/RUSTC/", "/rustc/");
    assert_eq!(build(), (3, 0));
    let extra = std.with_file_name("libextra-0.rlib");
    fs::write(&extra, "").unwrap();
    assert_eq!(build(), (0, 3));
    says("files of rustc's installation changed");
    fs::remove_file(&extra).unwrap();
    // With `rust-src`, the path is in the key again: all that is known is
    // that the two keys do not identify rustc the same way.
    let src = std.ancestors().nth(3).unwrap().join("src/rust/library/std/src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("lib.rs"), "").unwrap();
    assert_eq!(build(), (0, 3));
    says("rustc's installation, path or environment may have changed");
}

/// With the sources of the standard library installed, rustc writes their
/// path into the code it instantiates (panic locations): nothing is shared,
/// as before.
#[test]
fn installations_with_sources_keep_their_units() {
    let s = Sandbox::new("sources");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], true) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };
    assert_eq!(s.build(stable, "store", &[]), (0, 3));
    for (root, name) in [(stable, "stable-test"), (numeric, "1.0.0-test")] {
        let src = root.join("lib/rustlib/src/rust/library/std/src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("lib.rs"), "").unwrap();
        assert_eq!(s.build(root, "store", &[]), (0, 3));
        assert!(s.libraries().iter().any(|(_, data)| contains(data, name)));
    }
    assert_eq!(s.build(stable, "store", &[]), (3, 0));
    assert_eq!(s.build(numeric, "store", &[]), (3, 0));
}

/// The debug information of a program says where the standard library is: the
/// program is for its installation. Without, it can be for both.
#[test]
fn a_program_that_names_its_installation_stays_with_it() {
    let s = Sandbox::new("program");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], true) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };
    fs::write(s.0.join("project/both/src/main.rs"), "fn main() { println!(\"{}\", both::run()); }\n").unwrap();
    let program = s.0.join("target/debug").join(format!("both{}", std::env::consts::EXE_SUFFIX));
    assert_eq!(s.build(stable, "store", &[]), (0, 4));
    assert_eq!(s.build(numeric, "store", &[]), (3, 1));
    assert!(!contains(&fs::read(&program).unwrap(), "stable-test"));
    // Each finds its own. Not on Windows, where a program with debug
    // information is never stored: its PDB names the linked files in the
    // target directory. The path of rustc has no part in it (see the end).
    let own = |units: (usize, usize)| {
        assert_eq!(units, if cfg!(windows) { (3, 1) } else { (4, 0) }, "{}", fs::read_to_string(s.0.join("log")).unwrap());
        assert_eq!(s.says(&["miss both ", "output embeds the target directory"]), cfg!(windows));
    };
    own(s.build(numeric, "store", &[]));
    assert!(!contains(&fs::read(&program).unwrap(), "stable-test"));
    own(s.build(stable, "store", &[]));

    let stripped = [("CARGO_PROFILE_DEV_DEBUG", "0"), ("CARGO_PROFILE_DEV_STRIP", "debuginfo")];
    assert_eq!(s.build(stable, "store", &stripped), (0, 4));
    assert!(!contains(&fs::read(&program).unwrap(), "stable-test"));
    let (reused, compiled) = s.build(numeric, "store", &stripped);
    assert!(reused >= 3 && reused + compiled == 4, "{reused} reused, {compiled} compiled");
    // Elsewhere the link can name the installation: a PDB, or the bundled
    // linker as an argument.
    assert!(reused == 4 || !cfg!(target_os = "macos"));
    assert_eq!(Command::new(&program).output().unwrap().stdout, b"1\n");

    // The same with the path of rustc in the keys, as for every installation
    // before units were shared.
    let src = libstd(numeric).ancestors().nth(3).unwrap().join("src/rust/library/std/src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("lib.rs"), "").unwrap();
    assert_eq!(s.build(numeric, "store", &[]), (0, 4));
    own(s.build(numeric, "store", &[]));
}

/// `/var` and `/tmp` are links on macOS. Given a target directory spelled
/// that way, rustc names the objects of the program as spelled, and those of
/// its libraries by the real path. ld removes one prefix from the debug map:
/// the program still names the directory, and is not stored. By its real
/// path it does not, and is.
#[test]
#[cfg(target_os = "macos")]
fn a_program_that_names_the_target_directory_is_not_stored() {
    let s = Sandbox::new("target-link");
    let Some(roots) = install(&s.0, &["stable-test"], false) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    fs::write(s.0.join("project/both/src/main.rs"), "fn main() { println!(\"{}\", both::run()); }\n").unwrap();
    let real = s.0.join("target");
    let real = real.to_str().unwrap();
    let Some(spelled) = real.strip_prefix("/private").filter(|dir| Path::new(dir).parent().unwrap().exists()) else {
        eprintln!("skipped: the temporary directory is not behind a link");
        return;
    };
    for (target, store, again) in [(spelled, "spelled-store", (3, 1)), (real, "real-store", (4, 0))] {
        let build = || s.build(&roots[0], store, &[("CARGO_TARGET_DIR", target)]);
        assert_eq!(build(), (0, 4));
        let named = contains(&fs::read(s.0.join("target/debug/both")).unwrap(), real);
        assert_eq!(named, target == spelled, "{target}");
        assert_eq!(s.says(&["miss both ", "output embeds the target directory"]), named, "{target}");
        assert_eq!(build(), again, "{target}");
    }
}

/// The same through links of any other name. A `no_std` program does not name
/// its installation, so an identical one could take it, and with it a debug
/// map for the target directory of the first.
#[test]
#[cfg(target_os = "macos")]
fn a_program_built_through_a_target_link_does_not_serve_another_directory() {
    let s = Sandbox::new("renamed-link");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], false) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };
    s.add_programs();
    for name in ["one", "two"] {
        fs::create_dir(s.0.join(format!("real-{name}"))).unwrap();
        std::os::unix::fs::symlink(s.0.join(format!("real-{name}")), s.0.join(format!("link-{name}"))).unwrap();
    }
    // The build starts from nothing.
    let build = |root: &Path, target: &str, store: &str| {
        let dir = s.0.join(target).canonicalize().unwrap();
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            if entry.path().is_dir() { fs::remove_dir_all(entry.path()) } else { fs::remove_file(entry.path()) }.unwrap();
        }
        let units = s.build(root, store, &[("CARGO_TARGET_DIR", s.0.join(target).to_str().unwrap())]);
        assert!(Command::new(dir.join("debug/bare")).status().unwrap().success());
        assert_eq!(Command::new(dir.join("debug/both")).output().unwrap().stdout, b"1\n");
        units
    };
    // The target directories the programs name, by either path.
    let named = |target: &str| {
        let programs = ["bare", "both"].map(|name| fs::read(s.0.join(target).join("debug").join(name)).unwrap());
        ["real-one", "link-one", "real-two", "link-two"]
            .into_iter()
            .filter(|dir| programs.iter().any(|data| contains(data, s.0.join(dir).to_str().unwrap())))
            .collect::<Vec<_>>()
    };

    assert_eq!(build(stable, "link-one", "store"), (0, 5));
    assert_eq!(named("link-one"), ["real-one"]);
    // The other installation, and the same one, through another link. The
    // libraries are shared all the same.
    for root in [numeric, stable] {
        let units = build(root, "link-two", "store");
        assert_eq!(named("link-two"), ["real-two"], "{units:?}");
        assert_eq!(units, (3, 2));
        for name in ["bare", "both"] {
            assert!(s.says(&[&format!("miss {name} "), "output embeds the target directory"]), "{name}");
        }
    }

    // The link can be below the target directory.
    for (root, name, units) in [(stable, "one", (0, 5)), (numeric, "two", (3, 2))] {
        let (target, debug) = (s.0.join(format!("below-{name}")), s.0.join(format!("real-{name}/debug")));
        let _ = fs::remove_dir_all(&debug);
        fs::create_dir_all(&debug).unwrap();
        fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&debug, target.join("debug")).unwrap();
        assert_eq!(s.build(root, "below-store", &[("CARGO_TARGET_DIR", target.to_str().unwrap())]), units);
        assert_eq!(named(&format!("below-{name}")), [format!("real-{name}")]);
    }

    // By the real paths the programs name neither, and are stored: `bare`
    // for both installations, also for one that builds through a link.
    assert_eq!(build(stable, "real-one", "real-store"), (0, 5));
    assert!(named("real-one").is_empty());
    assert_eq!(build(numeric, "real-two", "real-store"), (4, 1));
    assert!(named("real-two").is_empty());
    assert_eq!(build(numeric, "real-two", "real-store"), (5, 0));
    assert_eq!(build(numeric, "link-two", "real-store"), (5, 0));
    assert!(named("link-two").is_empty());
}

/// Where a link below the target directory leads into the workspace (or into
/// the target directory, outside of it), ld makes the names of the libraries
/// relative as well: `out-one/...`. No absolute path tells that the program
/// is for that directory only. Its debug map has to name the objects of its
/// own build, whichever installation compiled it: dsymutil reads them.
#[test]
#[cfg(target_os = "macos")]
fn dsymutil_finds_the_objects_of_a_program_built_through_a_link_below_the_target_directory() {
    use std::os::unix::fs::symlink;
    let s = Sandbox::new("relative-link");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], false) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };
    s.add_programs();
    let project = s.0.join("project");
    // The relative names are from `dir`.
    let check_programs = |dir: &Path, built: &Path, debug: bool, what: &str| {
        assert!(Command::new(built.join("bare")).status().unwrap().success());
        assert_eq!(Command::new(built.join("both")).output().unwrap().stdout, b"1\n");
        for name in ["bare", "both"] {
            let symbols = s.0.join("symbols");
            let _ = fs::remove_dir_all(&symbols);
            let out = Command::new("dsymutil").arg(built.join(name)).arg("-o").arg(&symbols).current_dir(dir).output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{what}: {stderr}");
            if debug {
                assert!(!stderr.contains("warning:"), "{what}: {stderr}");
                // The library's line table comes from its object.
                let data = fs::read(symbols.join("Contents/Resources/DWARF").join(name)).unwrap();
                assert!(contains(&data, "math/src/lib.rs"), "{what}: {name}");
            }
        }
    };

    let debug1 = ("CARGO_PROFILE_RELEASE_DEBUG", "1");
    let outside = s.0.join("outside");
    for (target, dir) in [(project.join("target"), &project), (outside.clone(), &outside)] {
        for (profile, env) in [("debug", &[][..]), ("release", &[debug1]), ("release", &[])] {
            let store = format!("{}-{profile}-{}", target.file_name().unwrap().to_str().unwrap(), env.len());
            let args = if profile == "release" { &["build", "--release"][..] } else { &["build"] };
            let debug = profile == "debug" || !env.is_empty();
            let env = [env, &[("CARGO_TARGET_DIR", target.to_str().unwrap())]].concat();
            // Nothing is left of the build before, not even its directory.
            let build = |root: &Path, to: Option<&str>| {
                for old in [&target, &dir.join("out-one"), &dir.join("out-two")] {
                    let _ = fs::remove_dir_all(old);
                }
                let built = target.join(profile);
                fs::create_dir_all(&target).unwrap();
                fs::write(target.join("CACHEDIR.TAG"), "Signature: 8a477f597d28d172789f06886806bc55").unwrap();
                if let Some(to) = to {
                    fs::create_dir_all(dir.join(to)).unwrap();
                    symlink(dir.join(to), &built).unwrap();
                }
                let units = s.cargo(args, root, &store, &env);
                check_programs(dir, &built, debug, &format!("{} -> {to:?}, {units:?}", built.display()));
                units
            };
            if !debug {
                // No debug map: all is for any directory and installation.
                assert_eq!(build(stable, Some("out-one")), (0, 5));
                for (root, to) in [(numeric, Some("out-two")), (stable, Some("out-two")), (numeric, None)] {
                    assert_eq!(build(root, to), (5, 0), "{store}: {to:?}");
                }
                continue;
            }
            // The libraries are, and the programs are for the directory they
            // name; `both` for its installation too.
            for (root, to, units) in [
                (stable, Some("out-one"), (0, 5)),
                (numeric, Some("out-two"), (3, 2)),
                (stable, Some("out-two"), (4, 1)),
                (stable, Some("out-one"), (5, 0)),
                (numeric, Some("out-one"), (4, 1)),
                (stable, None, (3, 2)),
                (numeric, None, (4, 1)),
                (numeric, Some("out-two"), (5, 0)),
            ] {
                assert_eq!(build(root, to), units, "{store}: {to:?}");
            }
        }
    }

    // The target directory itself, through links in the workspace: the own
    // objects of the program are named by the link.
    let real = project.join("real");
    for (root, name, units) in [(stable, "link-one", (0, 5)), (stable, "link-two", (3, 2)), (numeric, "link-one", (4, 1))] {
        for old in ["link-one", "link-two"] {
            let _ = fs::remove_file(project.join(old));
        }
        let _ = fs::remove_dir_all(&real);
        fs::create_dir(&real).unwrap();
        let target = project.join(name);
        symlink(&real, &target).unwrap();
        let built = s.build(root, "link-store", &[("CARGO_TARGET_DIR", target.to_str().unwrap())]);
        check_programs(&project, &target.join("debug"), true, &format!("{name}, {built:?}"));
        assert_eq!(built, units, "{name}");
    }
}

/// `STABLE` opens the directory `stable` where case does not matter, and
/// rustc writes the name on disk in what it links, not the one it was started
/// under.
#[test]
#[cfg(target_os = "macos")]
fn a_program_built_under_another_case_of_the_name_stays_with_its_installation() {
    let s = Sandbox::new("case");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], false) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };
    let upper = stable.with_file_name("STABLE-test");
    if !upper.exists() {
        eprintln!("skipped: a case-sensitive file system");
        return;
    }
    fs::write(s.0.join("project/both/src/main.rs"), "fn main() { println!(\"{}\", both::run()); }\n").unwrap();
    let program = || fs::read(s.0.join("target/debug/both")).unwrap();
    // The debug map only names the objects of the standard library.
    let profile = [("CARGO_PROFILE_DEV_DEBUG", "0"), ("CARGO_PROFILE_DEV_STRIP", "none")];
    assert_eq!(s.build(&upper, "store", &profile), (0, 4));
    assert!(contains(&program(), "stable-test") && !contains(&program(), "STABLE-test"));
    let units = s.build(numeric, "store", &profile);
    assert!(!contains(&program(), "stable-test"), "the program of another installation");
    // Nothing is shared under that name: its path is in the keys.
    assert_eq!(units, (0, 4));
    assert_eq!(s.build(&upper, "store", &profile), (4, 0));
    // Under the name on disk, the libraries are.
    assert_eq!(s.build(stable, "store", &profile), (3, 1));
}

/// `forge setup` installs `llvm-tools`, a plain rustup installation does not
/// have it. rustc runs none of it for a library, which is shared. A link can
/// find it (rustc puts it in the linker's `PATH`), and is not.
#[test]
fn llvm_tools_on_one_side_keep_only_links_apart() {
    let s = Sandbox::new("llvm-tools");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], true) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [plain, setup] = &roots[..] else { unreachable!() };
    let used = s.0.join("used");
    let host_lib = libstd(setup).parent().unwrap().to_owned();
    let bin = host_lib.with_file_name("bin");
    fs::create_dir_all(&bin).unwrap();
    for name in ["llc", "llvm-ar", "llvm-nm", "llvm-objcopy", "llvm-strip", "opt"] {
        let tool = bin.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        fs::write(&tool, format!("#!/bin/sh\necho {name} >> '{}'\nexit 1\n", used.display())).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&tool, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    }
    for file in fs::read_dir(setup.join("lib")).unwrap().flatten().filter(|f| f.file_name().to_str().unwrap().starts_with("libLLVM")) {
        fs::copy(file.path(), host_lib.join(file.file_name())).unwrap();
    }
    fs::write(s.0.join("project/both/src/main.rs"), "fn main() { println!(\"{}\", both::run()); }\n").unwrap();

    // Without debug information, two identical installations would share the
    // program too (on macOS).
    let stripped = [("CARGO_PROFILE_DEV_DEBUG", "0"), ("CARGO_PROFILE_DEV_STRIP", "debuginfo")];
    for profile in [&[][..], &stripped] {
        let _ = fs::remove_dir_all(s.0.join("store"));
        assert_eq!(s.build(setup, "alone", profile), (0, 4));
        let expected = s.libraries();
        assert_eq!(s.build(plain, "store", profile), (0, 4));
        assert_eq!(s.build(setup, "store", profile), (3, 1));
        assert!(s.libraries() == expected);
        assert_eq!(s.build(plain, "alone", profile), (3, 1));
        assert!(s.libraries() == expected);
    }
    assert!(!used.exists(), "rustc ran {}", fs::read_to_string(&used).unwrap());
}

/// An installation updated while a build runs: what is compiled from then on
/// is not stored.
#[test]
fn an_installation_that_changes_during_a_build_stores_nothing_more() {
    let s = Sandbox::new("update");
    let Some(roots) = install(&s.0, &["stable-test"], true) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let extra = libstd(&roots[0]).with_file_name("libextra-0.rlib");
    fs::write(s.0.join("project/both/build.rs"), "fn main() { if let Some(file) = std::env::var_os(\"UPDATED\") { std::fs::write(file, \"\").unwrap(); } }\n").unwrap();
    assert_eq!(s.build(&roots[0], "store", &[("UPDATED", extra.to_str().unwrap())]), (0, 4));
    // `both` is compiled after its build script has run.
    assert!(s.says(&["miss both ", "the toolchain changed during the build"]));
    fs::remove_file(&extra).unwrap();
    s.build(&roots[0], "store", &[]);
    assert!(s.says(&["miss both ", "stored"]));
    s.build(&roots[0], "store", &[]);
    assert!(s.says(&["hit both "]));
}

/// A unit stored under the path of an installation (by an earlier Forge, or
/// while something else was loaded into rustc) still serves it, and no other.
#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn units_stored_under_the_path_of_an_installation_only_serve_it() {
    let s = Sandbox::new("path");
    let Some(roots) = install(&s.0, &["stable-test", "1.0.0-test"], true) else {
        eprintln!("skipped: not a toolchain of rustup's");
        return;
    };
    let [stable, numeric] = &roots[..] else { unreachable!() };
    let preload = if cfg!(target_os = "macos") { ("DYLD_INSERT_LIBRARIES", "/usr/lib/libSystem.B.dylib") } else { ("LD_PRELOAD", "libc.so.6") };
    assert_eq!(s.build(stable, "store", &[preload]), (0, 3));
    let expected = s.libraries();
    assert_eq!(s.build(numeric, "store", &[]), (0, 3));
    // Its own units are found first, and then those under its path.
    assert_eq!(s.build(stable, "store", &[]), (3, 0));
    let _ = fs::remove_dir_all(s.0.join("store"));
    assert_eq!(s.build(stable, "store", &[preload]), (0, 3));
    assert_eq!(s.build(stable, "store", &[]), (3, 0));
    assert!(s.libraries() == expected);
    assert_eq!(s.build(numeric, "store", &[]), (0, 3));
}
