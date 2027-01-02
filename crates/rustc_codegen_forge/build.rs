#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
#[path = "build/elf_std_evidence.rs"]
mod elf_std_evidence;
#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
#[path = "build/elf_std.rs"]
mod elf_std;

#[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
#[path = "build/windows_std.rs"]
mod windows_std;

fn rustc_minor_version() -> Option<(u32, u32)> {
    let rustc = std::env::var_os("RUSTC")?;
    let out = std::process::Command::new(rustc).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let version = text.split_whitespace().nth(1)?;
    let mut parts = version.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
    Some((major, minor))
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(forge_elf_std)");
    println!("cargo::rerun-if-changed=build/elf_std.rs");
    println!("cargo::rerun-if-changed=build/elf_std_evidence.rs");
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    if std::env::var("TARGET").as_deref() == Ok("x86_64-unknown-linux-gnu") && elf_std::prepare().is_some() {
        println!("cargo::rustc-cfg=forge_elf_std");
    }
    println!("cargo::rustc-check-cfg=cfg(forge_sectioned_std)");
    println!("cargo::rustc-check-cfg=cfg(forge_rustc_1_100)");
    println!("cargo::rustc-check-cfg=cfg(forge_rustc_1_101)");
    println!("cargo::rustc-check-cfg=cfg(forge_rustc_1_102)");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=build/windows_std.rs");
    match rustc_minor_version() {
        Some(v) => {
            if v >= (1, 100) {
                println!("cargo::rustc-cfg=forge_rustc_1_100");
            }
            if v >= (1, 101) {
                println!("cargo::rustc-cfg=forge_rustc_1_101");
            }
            if v >= (1, 102) {
                println!("cargo::rustc-cfg=forge_rustc_1_102");
            }
        }
        None => println!(
            "cargo::warning=could not parse RUSTC version; falling back to Rust 1.99.x compatibility cfg"
        ),
    }
    #[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
    if std::env::var("TARGET").as_deref() == Ok("x86_64-pc-windows-gnu") {
        match windows_std::prepare() {
            Ok(()) => println!("cargo::rustc-cfg=forge_sectioned_std"),
            Err(e) => println!("cargo::warning=using the original Windows standard library ({e})"),
        }
    }
}
