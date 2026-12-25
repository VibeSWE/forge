//! Installations of the rustc the tests run with, under other names.

use std::fs;
use std::path::{Path, PathBuf};

/// The files of the installed toolchain that compile host code (`rustc`,
/// `rust-std` and `cargo`, by rustup's manifests), without the components a
/// machine may have besides (`rustc-dev`, `rust-src`). None where the tests
/// do not run with a toolchain of rustup's.
fn installed() -> Option<(PathBuf, Vec<String>)> {
    let cargo = PathBuf::from(std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
    let root = cargo.parent()?.parent()?.to_owned();
    let mut files = vec![format!("bin/cargo{}", std::env::consts::EXE_SUFFIX)];
    for component in ["rustc", "rust-std"] {
        let manifest = root.join("lib/rustlib").join(format!("manifest-{component}-{}", host(&root)?));
        let text = fs::read_to_string(manifest).ok()?.replace('\\', "/");
        let needed = |f: &str| f.starts_with("lib/") || f.starts_with("bin/rustc") || f.ends_with(".dll");
        files.extend(text.lines().filter_map(|l| l.strip_prefix("file:")).filter(|f| needed(f)).map(str::to_owned));
    }
    Some((root, files))
}

/// The host of the toolchain, from the name of `manifest-rustc-<host>`
/// (and not `manifest-rustc-dev-<host>`, or a preview's).
fn host(root: &Path) -> Option<String> {
    fs::read_dir(root.join("lib/rustlib")).ok()?.flatten().find_map(|entry| {
        let host = entry.file_name().to_str()?.strip_prefix("manifest-rustc-")?.to_owned();
        root.join("lib/rustlib").join(&host).is_dir().then_some(host)
    })
}

/// `DIR/toolchains/NAME` for each name: the first a copy of the installed
/// toolchain, the others copies of it, or hard links with `link` on Linux.
/// (The loader of macOS can name a library by another of its links, so that
/// rustc finds the wrong sysroot; and a copy costs nothing on APFS.)
pub fn install(dir: &Path, names: &[&str], link: bool) -> Option<Vec<PathBuf>> {
    let (mut from, files) = installed()?;
    let mut roots = Vec::new();
    for name in names {
        let root = dir.join("toolchains").join(name);
        for file in &files {
            let to = root.join(file);
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            if link && cfg!(target_os = "linux") && !roots.is_empty() {
                fs::hard_link(from.join(file), &to).unwrap();
            } else {
                fs::copy(from.join(file), &to).unwrap();
            }
        }
        from = root.clone();
        roots.push(root);
    }
    Some(roots)
}

/// The standard library of the host, for a program to link.
pub fn libstd(root: &Path) -> PathBuf {
    let targets = fs::read_dir(root.join("lib/rustlib")).unwrap().flatten();
    let files = targets.filter_map(|target| fs::read_dir(target.path().join("lib")).ok()).flat_map(|dir| dir.flatten());
    let is_std = |name: &str| name.starts_with("libstd-") && name.ends_with(".rlib");
    files.map(|file| file.path()).find(|path| path.file_name().unwrap().to_str().is_some_and(is_std)).unwrap()
}

pub fn tool(root: &Path, name: &str) -> PathBuf {
    root.join("bin").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}
