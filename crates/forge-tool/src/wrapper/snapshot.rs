//! Worktree seeds name immutable store packs. The checkout contributes only
//! a small reference, never a path to a live incremental directory.
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use super::{FreshIncrementalDir, Unit, level2_key, rendered_key};
use crate::store::{self, IncrementalSession, Store};
use crate::{front, hash};

const DIR: &str = ".forge-snapshots";
// Two hex digests, each followed by a newline. Read one extra byte to
// reject trailing data without buffering an unbounded file.
const REFERENCE_LEN: u64 = 2 * (64 + 1);

fn directory(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_dir())
}

// Bind the exact session (including the pack digest and rustc's directory
// names) to both keys. A concurrent replacement under the same keys, even
// by another successful build, invalidates the hint.
fn reference(k1: &str, k2: &str, session: &IncrementalSession) -> String {
    let digest =
        hash::hex_of(format!("forge-snapshot-v1\n{k1}\n{k2}\n{}", session.to_text()).as_bytes());
    format!("{k2}\n{digest}\n")
}

fn read(store: &Store, dir: &Path, key: &str) -> Option<(String, IncrementalSession)> {
    if !store::valid_blob_id(key) || !directory(dir) {
        return None;
    }
    let mut text = String::new();
    store::open_regular(&dir.join(key))
        .ok()?
        .take(REFERENCE_LEN + 1)
        .read_to_string(&mut text)
        .ok()?;
    if text.len() != REFERENCE_LEN as usize {
        return None;
    }
    let k2 = text.lines().next()?;
    let session = store.read_incremental(key, k2)?;
    (text == reference(key, k2, &session)).then(|| (k2.to_owned(), session))
}

fn publish(profile: &Path, key: &str, text: &str) -> io::Result<()> {
    let dir = profile.join(DIR);
    if !directory(&dir) {
        match fs::create_dir(&dir) {
            Err(e) if !directory(&dir) => return Err(e),
            _ => {}
        }
    }
    super::write_artifact_record(&dir.join(key), text)
}

/// Called on a successful portable put or exact hit. Per-profile and per-K1
/// so variants never replace one another. GC owns the only payload.
pub(super) fn record(store: &Store, incr: &Path, key: &str, k2: &str) {
    if let Some(profile) = incr.parent()
        && let Some(session) = store.read_incremental(key, k2)
    {
        let _ = publish(profile, key, &reference(key, k2, &session));
    }
}

/// Under the seed command's Cargo locks. Only write reconstructed, bounded
/// references into staging. No decompression, no links and no LRU touches.
pub(crate) fn seed(store: &Store, from: &Path, to: &Path) -> usize {
    let dir = from.join(DIR);
    if !directory(&dir) {
        return 0;
    }
    let mut count = 0;
    for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
        let Ok(key) = entry.file_name().into_string() else {
            continue;
        };
        if let Some((k2, session)) = read(store, &dir, &key)
            && fs::create_dir_all(to).is_ok()
            && publish(to, &key, &reference(&key, &k2, &session)).is_ok()
        {
            count += 1;
        }
    }
    count
}

/// Only a seeded cold miss reaches here, after the normal artifact lookup.
/// K1 covers compiler, backend, arguments, dependency contents and build
/// scripts. Keep the environment and paths from K2, but allow edits to
/// workspace sources. rustc will check its graph against the new sources.
///
/// So an edited crate restores, but not its dependents once it was rebuilt
/// with other contents: their K1 is new and names no snapshot. Returns the
/// reference used and the session in `fresh`. The seed marker stays until a
/// build succeeds, so the caller drops the reference if rustc crashes: the next
/// build starts cold. The session is not what rustc makes of it, and rustc may
/// leave it there: the caller drops it before it looks for the new one.
pub(super) fn restore(unit: &Unit<'_>, fresh: &FreshIncrementalDir) -> Option<(PathBuf, PathBuf)> {
    let profile = fresh.real_incr_dir.parent()?;
    if !unit.complete
        || unit.guarded
        || !fs::symlink_metadata(profile.join(front::SEEDED_MARKER)).is_ok_and(|m| m.is_file())
    {
        return None;
    }
    let ws = unit.paths.workspace.as_ref()?;
    let dir = profile.join(DIR);
    for key in [&unit.k1, &rendered_key(&unit.k1, unit.inv)] {
        let Some((k2, session)) = read(unit.store, &dir, key) else {
            continue;
        };
        let Some((_, manifest)) = unit
            .store
            .manifests(key)
            .find(|(path, _)| path.file_name() == Some(k2.as_ref()))
        else {
            continue;
        };
        if manifest.crate_name != unit.inv.crate_name
            || level2_key(&unit.k1, &manifest.inputs, &manifest.env) != k2
            || manifest.inputs.is_empty()
            || !manifest.inputs.iter().all(|(name, _)| {
                unit.paths
                    .resolve_input(name)
                    .and_then(|path| path.canonicalize().ok())
                    .is_some_and(|p| {
                        p.starts_with(&ws.real)
                            && !p.starts_with(&unit.paths.target_dir)
                            && p.is_file()
                    })
            })
            || !manifest.env.iter().all(|(name, expected)| {
                !crate::s3::is_s3_env(name)
                    && match std::env::var(name) {
                        Ok(value) => Some(unit.paths.norm(&value).as_ref()) == expected.as_deref(),
                        Err(std::env::VarError::NotPresent) => expected.is_none(),
                        Err(std::env::VarError::NotUnicode(_)) => false,
                    }
            })
            || unit.revalidate_watches(None).is_err()
        {
            return None;
        }
        // The store verifies the stream in staging before publishing into
        // this invocation's fresh private directory. No local writer sees it.
        if unit
            .store
            .restore_incremental_session(&session, &fresh.tmp)
            .unwrap_or(false)
        {
            unit.store.touch(&unit.store.incr_path(key, &k2));
            let restored = fresh.tmp.join(&session.crate_dir).join(&session.session_dir);
            return Some((dir.join(key), restored));
        }
        return None;
    }
    None
}
