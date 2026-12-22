//! Times reading and writing a whole-program module (`lib*.forge-lto`).
//! `cargo run --release --example ltoio -- libfoo.forge-lto [reps [out]]`
//! Prints, for parsing and for printing, the minimum wall time and the
//! minimum CPU time (user + system, all threads) over the repetitions;
//! writes the printed module to `out`.
use std::time::Instant;

#[path = "common/cputime.rs"]
mod cputime;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (bytes, body_start) = std::fs::read(&args[1])
        .and_then(forge_ir::sidecar::decode_split)
        .expect("cannot read the module");
    let reps: usize = args.get(2).and_then(|r| r.parse().ok()).unwrap_or(5);
    let header = bytes.split(|&b| b == b'\n').next().unwrap();
    let mut fields = std::str::from_utf8(header).expect("invalid sidecar header").split_ascii_whitespace();
    assert_eq!(fields.next(), Some("forge-lto"), "invalid sidecar header");
    let (body_len, parse): (usize, Box<dyn Fn() -> forge_ir::Module>) = match fields.next() {
        // `forge-lto 4` was the first wire codec; 9 is the current one.
        Some("4" | "7" | "8" | "9") => {
            let payload = &bytes[body_start..];
            (payload.len(), Box::new(move || forge_ir::sidecar::decode_wire_module(payload).expect("invalid wire module")))
        }
        Some("3") => {
            let payload = &bytes[body_start..];
            (payload.len(), Box::new(move || forge_ir::sidecar::decode_binary_module(payload).expect("invalid binary module")))
        }
        Some("1" | "2") => {
            let mut count = || fields.next().and_then(|field| field.parse::<usize>().ok()).expect("invalid name count");
            let names = count().checked_add(count()).expect("invalid name count");
            let text = std::str::from_utf8(&bytes).expect("invalid module text");
            let rest = text.splitn(names.checked_add(2).expect("invalid name count"), '\n').nth(names + 1)
                .expect("missing symbol names");
            (rest.len(), Box::new(move || forge_ir::parse::parse_module(rest).expect("parse error")))
        }
        _ => panic!("unsupported Forge LTO version"),
    };
    let mut best = [f64::MAX; 4];
    let mut printed = String::new();
    for _ in 0..reps {
        let (t, c) = (Instant::now(), cputime::user_cpu());
        let m = parse();
        best[0] = best[0].min(t.elapsed().as_secs_f64());
        best[1] = best[1].min(cputime::user_cpu() - c);
        let (t, c) = (Instant::now(), cputime::user_cpu());
        printed = forge_ir::print::module_to_string(&m);
        best[2] = best[2].min(t.elapsed().as_secs_f64());
        best[3] = best[3].min(cputime::user_cpu() - c);
    }
    if let Some(out) = args.get(3) {
        std::fs::write(out, &printed).expect("cannot write the printed module");
    }
    println!(
        "{} MB: parse wall {:.1} ms cpu {:.1} ms; print wall {:.1} ms cpu {:.1} ms",
        body_len / 1_000_000,
        best[0] * 1e3,
        best[1] * 1e3,
        best[2] * 1e3,
        best[3] * 1e3
    );
}
