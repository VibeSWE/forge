//! Which owners and groups of a file leave it in this user's hands alone
//! (Unix). Root and this user may own what Forge trusts, and root's group
//! may write to it (on every Unix, macOS included). On Linux, so may this
//! user's private group: the primary group of this user that no other
//! account is in. Ubuntu and Fedora give every user one, and their
//! `umask 002` makes new files and directories writable by it. Every account
//! database that could add a member to that group must be a local file Forge
//! reads; anything else (LDAP, SSSD, NIS, a group password, a userdb service
//! such as systemd-homed's, a file that cannot be read, an `nsswitch.conf`
//! line Forge does not read the way glibc does) and it is just another group.
//! SSSD counts only once it is set up: Ubuntu Desktop installs it and names
//! it in `nsswitch.conf` on every machine, where it never starts.
//!
//! Inside a user namespace (bubblewrap, Flatpak, toolbox, rootless
//! containers) there is no private group: `/etc/passwd` and `/etc/group` may
//! be the sandbox's own, listing only this user, while the group id is a
//! shared group outside. Nor need the group numbered 0 be root's there:
//! `unshare -Ur` maps it from this user's own group, and `gid_map` only says
//! which group of the parent namespace it is, never which of the host's. So
//! on Linux no group may write, root's included, unless `/proc/self/gid_map`
//! reads as the initial user namespace's identity map. Every owner the
//! namespace does not map shows as `overflowuid`, root included. Directories
//! above this user's home directory may be owned by it: whoever owns one of
//! those controls the home directory, and everything this user runs from
//! it, already. Anything else owned by `overflowuid` could be another user's.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Whose files, and which groups' writes, leave a file to this user alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Writers {
    pub(crate) euid: u32,
    /// Groups no other user is in: root's, and this user's private group.
    /// None in a Linux user namespace (see the module's documentation).
    pub(crate) groups: Vec<u32>,
    pub(crate) unmapped: Option<Unmapped>,
}

/// The owner unmapped files show as in a user namespace, where it may own
/// directories.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Unmapped {
    /// `/proc/sys/kernel/overflowuid`, mapped to no one in the namespace.
    pub(crate) uid: u32,
    /// The directories above this user's home directory, as written in the
    /// account database and resolved.
    pub(crate) above_home: Vec<PathBuf>,
}

impl Writers {
    /// Only root and `euid` own trusted files, and only root's group writes.
    pub(crate) fn strict(euid: u32) -> Writers {
        Writers { euid, groups: vec![0], unmapped: None }
    }

    /// The rules for this process, worked out once.
    pub(crate) fn current() -> &'static Writers {
        static CURRENT: OnceLock<Writers> = OnceLock::new();
        CURRENT.get_or_init(|| {
            // SAFETY: `geteuid` has no preconditions and cannot fail.
            let euid = unsafe { libc::geteuid() };
            #[cfg(target_os = "linux")]
            return linux::writers(euid);
            #[cfg(not(target_os = "linux"))]
            Writers::strict(euid)
        })
    }

    /// May the entry at `path` (absolute, as walked) belong to `uid`?
    pub(crate) fn owner(&self, path: &Path, uid: u32) -> bool {
        uid == self.euid
            || uid == 0
            || self.unmapped.as_ref().is_some_and(|u| uid == u.uid && u.above_home.iter().any(|dir| dir == path))
    }

    /// May the group `gid` write?
    pub(crate) fn group(&self, gid: u32) -> bool {
        self.groups.contains(&gid)
    }

    /// Can a user other than the owner write to an entry with these mode
    /// bits and group?
    pub(crate) fn others_can_write(&self, mode: u32, gid: u32) -> bool {
        mode & 0o002 != 0 || (mode & 0o020 != 0 && !self.group(gid))
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::{Unmapped, Writers};

    /// Where systemd-userdb reads records from files (`nss-systemd`).
    const USERDB_DIRS: &[&str] = &["/etc/userdb", "/run/userdb", "/run/host/userdb", "/usr/local/lib/userdb", "/usr/lib/userdb"];
    /// Where the services that answer userdb queries listen (Varlink).
    const USERDB_SERVICES: &str = "/run/systemd/userdb";
    /// The services Forge knows what they can answer: the multiplexer, the
    /// NSS bridge and the drop-in service (`systemd-userdbd`) only pass on
    /// what other sources have (the ones read here); systemd's dynamic users
    /// and `systemd-machined`'s container users have their own ranges of
    /// ids, with no memberships.
    const KNOWN_SERVICES: &[&str] =
        &["io.systemd.Multiplexer", "io.systemd.NameServiceSwitch", "io.systemd.DropIn", "io.systemd.DynamicUser", "io.systemd.Machine"];
    /// The ids systemd gives its dynamic users and their groups.
    const DYNAMIC_IDS: std::ops::RangeInclusive<u32> = 61184..=65519;
    /// The ids `systemd-machined` answers for (the containers' users and
    /// groups); below them is the host's range.
    const MACHINE_IDS: std::ops::RangeInclusive<u32> = 0x10000..=0xffff_fffe;

    /// What systemd-userdb knows besides the files: its record files (the
    /// name, and the text of user and group records), and the services
    /// that answer its queries.
    #[derive(Debug, Default)]
    pub(super) struct Userdb {
        pub(super) records: Vec<(String, String)>,
        pub(super) services: Vec<String>,
    }

    /// The absolute path `path` under `root`.
    fn under(root: &Path, path: impl AsRef<Path>) -> PathBuf {
        let path = path.as_ref();
        root.join(path.strip_prefix("/").unwrap_or(path))
    }

    /// Is nothing at `path`, not even a symbolic link to nowhere? No if that
    /// cannot be told.
    fn absent(path: &Path) -> bool {
        fs::symlink_metadata(path).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    }

    /// The names in `dir`, none if it is not there. `None` if they cannot
    /// all be read, or if `dir` is a symbolic link to nowhere (what it names
    /// may only be missing for now).
    fn list(dir: &Path) -> Option<Vec<String>> {
        match fs::read_dir(dir) {
            Ok(entries) => entries.map(|e| e.ok()?.file_name().into_string().ok()).collect(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && absent(dir) => Some(Vec::new()),
            Err(_) => None,
        }
    }

    /// Is SSSD installed but not set up, as on every Ubuntu Desktop, so that
    /// the `sss` source names no account or member? Its service starts only
    /// with a configuration: there must be none, nor anything `libnss_sss`
    /// reads, which is the service's socket and its cache files (they outlive
    /// it). The directories of those two must be there, or SSSD keeps them
    /// somewhere else. None of these directories may be a symbolic link:
    /// nothing is found under one to nowhere, whatever SSSD finds there
    /// later. Anything that cannot be inspected may be in use.
    pub(super) fn sssd_unused(root: &Path) -> bool {
        let absent = |path: &str| absent(&under(root, path));
        let empty = |path: &str| list(&under(root, path)).is_some_and(|names| names.is_empty());
        // Not through a symbolic link.
        let is_dir = |path: &str| fs::symlink_metadata(under(root, path)).is_ok_and(|md| md.is_dir());
        ["/etc/sssd", "/etc/sssd/conf.d"].iter().all(|dir| is_dir(dir) || absent(dir))
            && absent("/etc/sssd/sssd.conf")
            && empty("/etc/sssd/conf.d")
            && ["/var/lib/sss", "/var/lib/sss/pipes", "/var/lib/sss/mc"].iter().all(|dir| is_dir(dir))
            && absent("/var/lib/sss/pipes/nss")
            && empty("/var/lib/sss/mc")
    }

    /// [`Userdb`], `None` if anything there cannot be read.
    fn read_userdb(root: &Path) -> Option<Userdb> {
        let mut db = Userdb { records: Vec::new(), services: list(&under(root, USERDB_SERVICES))? };
        for dir in USERDB_DIRS.iter().map(|dir| under(root, dir)) {
            for name in list(&dir)? {
                let record = name.ends_with(".user") || name.ends_with(".group");
                let text = if record { fs::read_to_string(dir.join(&name)).ok()? } else { String::new() };
                db.records.push((name, text));
            }
        }
        Some(db)
    }

    pub(super) fn writers(euid: u32) -> Writers {
        writers_in(Path::new("/"), euid)
    }

    /// [`writers`] by the system files under `root`: `/`, but in tests.
    pub(super) fn writers_in(root: &Path, euid: u32) -> Writers {
        let read = |path: &str| fs::read_to_string(under(root, path));
        // Read first: every return below, the early ones included, must
        // trust no group outside the initial user namespace.
        let gid_map = read("/proc/self/gid_map").ok();
        let mut writers = strict_in(euid, gid_map.as_deref());
        // Without the file glibc reads the files; a file it cannot read here
        // may name any source.
        let nsswitch = match read("/etc/nsswitch.conf") {
            Ok(text) => Some(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => return writers,
        };
        let sssd_unused = sssd_unused(root);
        let (Some((passwd_files, passwd_userdb)), Some((group_files, group_userdb))) =
            (sources(nsswitch.as_deref(), "passwd", sssd_unused), group_sources(nsswitch.as_deref(), sssd_unused))
        else {
            return writers;
        };
        // Every file of the database must be read: one missing could hold
        // the account that makes the group shared.
        let read_all = |files: &[PathBuf]| files.iter().map(|file| fs::read_to_string(under(root, file))).collect::<Result<Vec<_>, _>>().ok();
        let (Some(passwd), Some(group)) = (read_all(&passwd_files), read_all(&group_files)) else { return writers };
        let (Some(accounts), Some(groups)) = (
            passwd.iter().map(|t| accounts(t)).collect::<Option<Vec<_>>>().map(|v| v.into_iter().flatten().collect::<Vec<_>>()),
            group.iter().map(|t| groups(t)).collect::<Option<Vec<_>>>().map(|v| v.into_iter().flatten().collect::<Vec<_>>()),
        ) else {
            return writers;
        };
        let uid_map = read("/proc/self/uid_map").ok();
        // In a user namespace the account files may be the sandbox's own
        // while the group is shared outside it: no private group there.
        if identity(uid_map.as_deref()) && identity(gid_map.as_deref()) {
            let userdb = if passwd_userdb || group_userdb {
                let Some(userdb) = read_userdb(root) else { return writers };
                userdb
            } else {
                Userdb::default()
            };
            writers.groups.extend(private_group(euid, &accounts, &groups, &userdb));
        } else if let Some(home) = accounts.iter().find(|a| a.uid == euid).map(|a| PathBuf::from(a.home)) {
            let mut homes = vec![home.clone()];
            homes.extend(home.canonicalize().ok());
            let overflow = read("/proc/sys/kernel/overflowuid").ok();
            writers.unmapped = unmapped(uid_map.as_deref(), overflow.as_deref(), &homes);
        }
        writers
    }

    /// [`sources`] of group members: `group`, and `initgroups` (the
    /// supplementary groups given at login) when `nsswitch.conf` names it.
    pub(super) fn group_sources(nsswitch: Option<&str>, sssd_unused: bool) -> Option<(Vec<PathBuf>, bool)> {
        let (mut files, userdb) = sources(nsswitch, "group", sssd_unused)?;
        let (initgroups_files, initgroups_userdb) = sources(nsswitch, "initgroups", sssd_unused)?;
        for file in initgroups_files {
            if !files.contains(&file) {
                files.push(file);
            }
        }
        Some((files, userdb || initgroups_userdb))
    }

    /// The files that hold the database `db` by `nsswitch.conf` (`passwd`,
    /// `group`, or `initgroups`, whose files are the group files), and
    /// whether systemd-userdb is a source too. `None` when another source
    /// (LDAP, NIS, SSSD unless [`sssd_unused`], ...) could add accounts or
    /// members, or when [`nsswitch_line`] cannot tell which sources glibc
    /// reads.
    pub(super) fn sources(nsswitch: Option<&str>, db: &str, sssd_unused: bool) -> Option<(Vec<PathBuf>, bool)> {
        let file = if db == "initgroups" { "group" } else { db };
        let line = match nsswitch {
            Some(text) => nsswitch_line(text, db)?,
            None => None,
        };
        // glibc's default without a line (or a file): the files, and for
        // `initgroups` the sources of `group`, read anyway.
        let Some(services) = line else {
            return Some((if db == "initgroups" { Vec::new() } else { vec![Path::new("/etc").join(file)] }, false));
        };
        // `[NOTFOUND=return]` and the like say what to do, not where to
        // look: out, wherever they start and end. One left open, or a `]`
        // without its `[`, is not understood.
        let mut sources = String::new();
        let mut in_action = false;
        for c in services.chars() {
            match (c, in_action) {
                ('[', false) => in_action = true,
                (']', true) => {
                    in_action = false;
                    sources.push(' ');
                }
                ('[' | ']', _) => return None,
                (_, true) => {}
                (c, false) => sources.push(c),
            }
        }
        if in_action {
            return None;
        }
        let (mut files, mut userdb) = (Vec::new(), false);
        for word in sources.split_whitespace() {
            match word {
                "files" | "compat" => files.push(Path::new("/etc").join(file)),
                "altfiles" => files.push(Path::new("/usr/lib").join(file)),
                "systemd" => userdb = true,
                "sss" if sssd_unused => {}
                _ => return None,
            }
        }
        Some((files, userdb))
    }

    /// What follows `db:` on its line of `nsswitch.conf`, `Some(None)`
    /// without one. `None` when glibc may read other sources than that: the
    /// database has more than one line (glibc reads the last, older versions
    /// the first), or one not written `db: sources` (glibc reads
    /// `db sources` too).
    fn nsswitch_line<'a>(nsswitch: &'a str, db: &str) -> Option<Option<&'a str>> {
        // glibc's `isspace`.
        let space = |c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r');
        let mut found = None;
        for line in nsswitch.lines() {
            // glibc has no comment syntax: a line is skipped only when its
            // first word is not a database name, and a trailing `#` and what
            // follows it are sources like any other (`# systemd` still reads
            // systemd-userdb). Stripping them would trust sources glibc reads.
            let line = line.trim_start_matches(space);
            // The name as glibc reads it: up to a space or a colon. glibc
            // matches it exactly; any spelling of `db` counts here.
            let name = &line[..line.find(|c| space(c) || c == ':').unwrap_or(line.len())];
            if !name.eq_ignore_ascii_case(db) {
                continue;
            }
            let services = line[name.len()..].trim_start_matches(space).strip_prefix(':')?;
            if found.replace(services).is_some() {
                return None;
            }
        }
        Some(found)
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct Account<'a> {
        pub(super) name: &'a str,
        pub(super) uid: u32,
        pub(super) gid: u32,
        pub(super) home: &'a str,
    }

    /// The accounts of a `passwd` file. `None` for a line it cannot read or
    /// one that brings in NIS (`+`, `-`).
    pub(super) fn accounts(text: &str) -> Option<Vec<Account<'_>>> {
        let mut out = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split(':').collect();
            if f.len() != 7 || line.starts_with(['+', '-']) {
                return None;
            }
            out.push(Account { name: f[0], uid: f[2].parse().ok()?, gid: f[3].parse().ok()?, home: f[5] });
        }
        Some(out)
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct Group<'a> {
        pub(super) name: &'a str,
        pub(super) password: &'a str,
        pub(super) gid: u32,
        pub(super) members: Vec<&'a str>,
    }

    /// The groups of a `group` file, `None` as in [`accounts`].
    pub(super) fn groups(text: &str) -> Option<Vec<Group<'_>>> {
        let mut out = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split(':').collect();
            if f.len() != 4 || line.starts_with(['+', '-']) {
                return None;
            }
            let members = f[3].split(',').map(str::trim).filter(|m| !m.is_empty()).collect();
            out.push(Group { name: f[0], password: f[1], gid: f[2].parse().ok()?, members });
        }
        Some(out)
    }

    /// The private group of `euid`: its primary group, if no other account
    /// has it as primary group or is a member, by the local files and
    /// systemd-userdb (`userdb`). Anyone who knows a group password can
    /// `newgrp` into the group: a password in `/etc/group` must be empty or
    /// locked. `x` says it is in `/etc/gshadow`, which only root can read:
    /// Forge assumes that holds no password either (`!` or `*`, what
    /// `groupadd` writes), and cannot check it.
    pub(super) fn private_group(euid: u32, accounts: &[Account], groups: &[Group], userdb: &Userdb) -> Option<u32> {
        let mine: Vec<&Account> = accounts.iter().filter(|a| a.uid == euid).collect();
        let gid = mine.first()?.gid;
        // Root's group is trusted anyway.
        if gid == 0 || mine.iter().any(|a| a.gid != gid) {
            return None;
        }
        let names: Vec<&str> = mine.iter().map(|a| a.name).collect();
        if accounts.iter().any(|a| a.gid == gid && a.uid != euid) {
            return None;
        }
        let entries: Vec<&Group> = groups.iter().filter(|g| g.gid == gid).collect();
        let password_ok = |p: &str| matches!(p, "" | "x" | "*") || p.starts_with('!');
        if entries.is_empty() || entries.iter().any(|g| !password_ok(g.password) || g.members.iter().any(|m| !names.contains(m))) {
            return None;
        }
        // A userdb record defining the group again, or making another
        // user a member: by its name, or by what it says (a record that
        // cannot be read says anything).
        let group_names: Vec<&str> = entries.iter().map(|g| g.name).collect();
        let named = |field: Option<&serde_json::Value>, names: &[&str]| field.and_then(|n| n.as_str()).is_some_and(|n| names.contains(&n));
        let other_record = |(file, text): &(String, String)| {
            let by_name = group_names.iter().any(|g| {
                *file == format!("{g}.group") || file.strip_suffix(&format!(":{g}.membership")).is_some_and(|user| !names.contains(&user))
            }) || *file == format!("{gid}.group");
            let (group, user) = (file.ends_with(".group"), file.ends_with(".user"));
            if by_name || !(group || user) {
                return by_name;
            }
            let Ok(record) = serde_json::from_str::<serde_json::Value>(text) else { return true };
            let Some(views) = record_views(&record) else { return true };
            // The ids the record gives `key`, wherever it applies; `None` for
            // a value that is not a number (it may be any).
            let ids = |key: &str| views.iter().filter_map(|view| view.get(key)).map(serde_json::Value::as_u64).collect::<Vec<_>>();
            let mut gids = ids("gid");
            if user && record.get("gid").is_none() {
                // A user's primary group defaults to the number of its uid.
                gids.extend(ids("uid"));
            }
            let this_gid = gids.iter().any(|g| g.is_none_or(|g| g == u64::from(gid)));
            if group {
                return this_gid || !record.get("groupName").is_some_and(serde_json::Value::is_string) || named(record.get("groupName"), &group_names);
            }
            let other_gid = gids.iter().any(|&g| g != Some(u64::from(gid)));
            let member = views.iter().filter_map(|view| view.get("memberOf")).any(|m| {
                m.as_array().is_none_or(|m| m.iter().any(|g| g.as_str().is_none_or(|g| group_names.contains(&g))))
            });
            let uids = ids("uid");
            // This user, by a name of its own or by its uid.
            let me = named(record.get("userName"), &names) || uids.contains(&Some(u64::from(euid)));
            // Another user: another uid, or no uid and another name (or none).
            let other = uids.iter().any(|&u| u != Some(u64::from(euid))) || (uids.is_empty() && !named(record.get("userName"), &names));
            // This user with another primary group than the files say, or
            // another user in the group.
            (me && other_gid) || (other && (this_gid || member))
        };
        if userdb.records.iter().any(other_record) {
            return None;
        }
        // A service that could answer with anything, or for this group's id.
        let unknown = |service: &String| !KNOWN_SERVICES.contains(&service.as_str());
        let serves = |name: &str, ids: &std::ops::RangeInclusive<u32>| userdb.services.iter().any(|s| s == name) && ids.contains(&gid);
        if userdb.services.iter().any(unknown) || serves("io.systemd.DynamicUser", &DYNAMIC_IDS) || serves("io.systemd.Machine", &MACHINE_IDS) {
            return None;
        }
        Some(gid)
    }

    /// The parts of a userdb record that can set `uid`, `gid` or
    /// `memberOf`: the record itself, each `perMachine` entry and each
    /// `binding` (whichever machine it names: any may be this one). `None`
    /// for a record or section of another shape.
    fn record_views(record: &serde_json::Value) -> Option<Vec<&serde_json::Value>> {
        let mut views = vec![record.is_object().then_some(record)?];
        match record.get("perMachine") {
            None => {}
            Some(serde_json::Value::Array(entries)) => views.extend(entries.iter().map(|e| e.is_object().then_some(e)).collect::<Option<Vec<_>>>()?),
            Some(_) => return None,
        }
        match record.get("binding") {
            None => {}
            Some(serde_json::Value::Object(machines)) => views.extend(machines.values().map(|b| b.is_object().then_some(b)).collect::<Option<Vec<_>>>()?),
            Some(_) => return None,
        }
        Some(views)
    }

    /// The ranges of a `uid_map` or `gid_map`: inside, outside, count.
    fn id_ranges(map: &str) -> Option<Vec<[u64; 3]>> {
        map.lines().map(|line| line.split_whitespace().map(|f| f.parse().ok()).collect::<Option<Vec<u64>>>()?.try_into().ok()).collect()
    }

    /// Is `map` (`/proc/self/uid_map` or `gid_map`) the initial user
    /// namespace's, every id itself? Not if it cannot be read.
    pub(super) fn identity(map: Option<&str>) -> bool {
        map.and_then(id_ranges).is_some_and(|ranges| ranges == [[0, 0, u64::from(u32::MAX)]])
    }

    /// [`Writers::strict`] in the user namespace whose `gid_map` is
    /// `gid_map`: root's group may write only in the initial namespace, the
    /// one whose map is the identity. In any other the id numbered 0 is the
    /// group the map takes from the parent namespace: this user's own group
    /// under `unshare -Ur` (`0 1000 1`), and the parent's id 0, no longer
    /// root's, under `unshare -Ur unshare -Ur` (`0 0 1`) or Podman's
    /// `keep-id` (`1001 0 1`). Other users may be in that group. So no group
    /// may write there, nor when the map cannot be read.
    pub(super) fn strict_in(euid: u32, gid_map: Option<&str>) -> Writers {
        let mut writers = Writers::strict(euid);
        if !identity(gid_map) {
            writers.groups.clear();
        }
        writers
    }

    /// [`Unmapped`] in a user namespace (`uid_map` is not the identity) that
    /// maps no one to `overflowuid`, for the home directory spelled
    /// `homes`. `None` outside of one, or if anything is unclear.
    pub(super) fn unmapped(uid_map: Option<&str>, overflow: Option<&str>, homes: &[PathBuf]) -> Option<Unmapped> {
        let ranges = id_ranges(uid_map?)?;
        if ranges.is_empty() || identity(uid_map) {
            return None;
        }
        let uid: u32 = overflow?.trim().parse().ok()?;
        if ranges.iter().any(|&[inside, _, count]| (inside..inside.saturating_add(count)).contains(&u64::from(uid))) {
            return None;
        }
        let mut above_home: Vec<PathBuf> = Vec::new();
        for home in homes.iter().filter(|h| h.is_absolute()) {
            for dir in home.ancestors().skip(1) {
                if !above_home.iter().any(|d| d == dir) {
                    above_home.push(dir.to_path_buf());
                }
            }
        }
        (!above_home.is_empty()).then_some(Unmapped { uid, above_home })
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::path::{Path, PathBuf};

    use super::linux::*;
    use super::*;

    const PASSWD: &str = "root:x:0:0:root:/root:/bin/bash\n\
        daemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin\n\
        alice:x:1000:1000:Alice:/home/alice:/bin/bash\n\
        bob:x:1001:1001:Bob:/home/bob:/bin/bash\n";
    const GROUP: &str = "root:x:0:\nadm:x:4:syslog,alice\nalice:x:1000:\nbob:x:1001:\nstaff:x:50:alice,bob\n";

    /// With SSSD in use: [`sssd_unused`] has its own tests.
    fn sources(nsswitch: Option<&str>, db: &str) -> Option<(Vec<PathBuf>, bool)> {
        super::linux::sources(nsswitch, db, false)
    }

    fn group_sources(nsswitch: Option<&str>) -> Option<(Vec<PathBuf>, bool)> {
        super::linux::group_sources(nsswitch, false)
    }

    /// With the userdb record files `userdb` (name, text).
    fn private_with(passwd: &str, group: &str, userdb: &[(&str, &str)], services: &[&str]) -> Option<u32> {
        let userdb = Userdb {
            records: userdb.iter().map(|(name, text)| (name.to_string(), text.to_string())).collect(),
            services: services.iter().map(|s| s.to_string()).collect(),
        };
        private_group(1000, &accounts(passwd).unwrap(), &groups(group).unwrap(), &userdb)
    }

    fn private(passwd: &str, group: &str, userdb: &[&str]) -> Option<u32> {
        let records: Vec<(&str, &str)> = userdb.iter().map(|name| (*name, "")).collect();
        private_with(passwd, group, &records, &[])
    }

    #[test]
    fn a_primary_group_no_one_else_is_in_is_private() {
        assert_eq!(private(PASSWD, GROUP, &[]), Some(1000));
        // Listing the user as a member of its own group changes nothing.
        assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", "alice:x:1000:alice"), &[]), Some(1000));
        // A locked or empty password: no `newgrp` into it.
        for password in ["!", "!!", "*", ""] {
            assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", &format!("alice:{password}:1000:")), &[]), Some(1000), "{password}");
        }
        // Records of other groups and of this user's own membership.
        let records = [("bob.group", r#"{"groupName":"bob","gid":1001}"#), ("alice:alice.membership", ""), ("bob:staff.membership", "")];
        assert_eq!(private_with(PASSWD, GROUP, &records, &[]), Some(1000));
    }

    #[test]
    fn a_group_anyone_else_can_be_in_is_not_private() {
        // Another member.
        assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", "alice:x:1000:bob"), &[]), None);
        assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", "alice:x:1000:alice,bob"), &[]), None);
        // Another account whose primary group it is.
        assert_eq!(private(&format!("{PASSWD}carol:x:1002:1000::/home/carol:/bin/sh\n"), GROUP, &[]), None);
        // The group defined twice, once with a member.
        assert_eq!(private(PASSWD, &format!("{GROUP}shared:x:1000:bob\n"), &[]), None);
        // A group password.
        assert_eq!(private(PASSWD, &GROUP.replace("alice:x:1000:", "alice:$6$salt$hash:1000:"), &[]), None);
        // No such group in the files, or no such user.
        assert_eq!(private(PASSWD, "root:x:0:\n", &[]), None);
        assert_eq!(private("root:x:0:0:root:/root:/bin/bash\n", GROUP, &[]), None);
        // A shared primary group (macOS's `staff`, or `users`).
        assert_eq!(private(&PASSWD.replace(":1000:1000:", ":1000:50:"), GROUP, &[]), None);
        // systemd-userdb records that redefine the group or add a member.
        for record in ["alice.group", "1000.group", "bob:alice.membership"] {
            assert_eq!(private(PASSWD, GROUP, &[record]), None, "{record}");
        }
        // Root's group is trusted anyway, not as a private group.
        assert_eq!(private_group(0, &accounts(PASSWD).unwrap(), &groups(GROUP).unwrap(), &Userdb::default()), None);
    }

    #[test]
    fn userdb_records_and_services_can_make_the_group_shared() {
        let check = |records: &[(&str, &str)], services: &[&str]| private_with(PASSWD, GROUP, records, services);
        // Drop-ins of other users and groups, and this user's own record.
        let fine = [
            ("carol.user", r#"{"userName":"carol","uid":1002,"gid":1002,"memberOf":["staff"]}"#),
            ("1002.user", r#"{"userName":"carol","uid":1002}"#),
            ("alice.user", r#"{"userName":"alice","uid":1000,"gid":1000,"memberOf":["alice"]}"#),
            ("carol.group", r#"{"groupName":"carol","gid":1002}"#),
            // This user by its uid alone, its primary group by default.
            ("1000.user", r#"{"userName":"alias","uid":1000}"#),
            // Sections of other users and groups that leave this group alone.
            ("carol.user", r#"{"userName":"carol","gid":1002,"perMachine":[{"matchHostname":"x","memberOf":["staff"]}],"binding":{"6b18704270e94aa896b003b4340978f1":{"gid":1002}}}"#),
            ("alice.user", r#"{"userName":"alice","binding":{"6b18704270e94aa896b003b4340978f1":{"gid":1000}}}"#),
            ("carol.group", r#"{"groupName":"carol","perMachine":[{"matchHostname":"x","gid":1002}]}"#),
        ];
        let services = ["io.systemd.Multiplexer", "io.systemd.NameServiceSwitch", "io.systemd.DropIn", "io.systemd.DynamicUser", "io.systemd.Machine"];
        assert_eq!(check(&fine, &services), Some(1000));
        // A `*.user` drop-in that puts another user in the group, by its
        // primary group or by `memberOf`; this user (by name or uid) with
        // another primary group; a group record with this group's id; or
        // anything that cannot be read as a record.
        for record in [
            ("carol.user", r#"{"userName":"carol","uid":1002,"gid":1000}"#),
            ("carol.user", r#"{"userName":"carol","uid":1002,"memberOf":["staff","alice"]}"#),
            ("carol.user", r#"{"userName":"carol","memberOf":"alice"}"#),
            ("1002.user", r#"{"uid":1002,"gid":1000}"#),
            ("alice.user", r#"{"userName":"alice","gid":50}"#),
            ("1000.user", r#"{"userName":"alias","uid":1000,"gid":50}"#),
            // This user's name with another uid: that user's primary group
            // is its uid, or this group.
            ("alice.user", r#"{"userName":"alice","uid":1001}"#),
            ("alice.user", r#"{"userName":"alice","uid":1001,"gid":1000}"#),
            ("shared.group", r#"{"groupName":"shared","gid":1000}"#),
            ("other.group", r#"{"gid":1003}"#),
            ("carol.user", "not json"),
            // What a `perMachine` entry or a `binding` says applies on its
            // machine, which may be this one.
            ("carol.user", r#"{"userName":"carol","perMachine":[{"matchHostname":"x","gid":1000}]}"#),
            ("carol.user", r#"{"userName":"carol","perMachine":[{"matchHostname":"x","memberOf":["alice"]}]}"#),
            ("carol.user", r#"{"userName":"carol","binding":{"6b18704270e94aa896b003b4340978f1":{"gid":1000}}}"#),
            ("carol.user", r#"{"userName":"carol","uid":1002,"perMachine":[{"matchHostname":"x","uid":1000}]}"#),
            ("alice.user", r#"{"userName":"alice","gid":1000,"binding":{"6b18704270e94aa896b003b4340978f1":{"gid":50}}}"#),
            ("other.group", r#"{"groupName":"other","gid":1003,"perMachine":[{"matchHostname":"x","gid":1000}]}"#),
            ("other.group", r#"{"groupName":"other","binding":{"6b18704270e94aa896b003b4340978f1":{"gid":1000}}}"#),
            // An id that is not a number, or sections of another shape.
            ("carol.user", r#"{"userName":"carol","gid":"1000"}"#),
            ("carol.user", r#"{"userName":"carol","uid":"1002"}"#),
            ("carol.user", r#"{"userName":"carol","perMachine":{"gid":1000}}"#),
            ("carol.user", r#"{"userName":"carol","binding":[{"gid":1000}]}"#),
            ("carol.user", r#"{"userName":"carol","perMachine":[1000]}"#),
            ("carol.user", r#"[{"userName":"carol","gid":1000}]"#),
        ] {
            assert_eq!(check(&[record], &[]), None, "{record:?}");
        }
        // Without a `gid`, a user's primary group is its uid's number: here
        // that of this user's group, whose id is not this user's uid.
        let passwd = PASSWD.replace("alice:x:1000:1000:", "alice:x:1000:1005:");
        let group = GROUP.replace("alice:x:1000:", "alice:x:1005:");
        assert_eq!(private_with(&passwd, &group, &[("erin.user", r#"{"userName":"erin","uid":1006}"#)], &[]), Some(1005));
        assert_eq!(private_with(&passwd, &group, &[("erin.user", r#"{"userName":"erin","uid":1005}"#)], &[]), None);
        assert_eq!(private_with(&passwd, &group, &[("erin.user", r#"{"userName":"erin","uid":1005,"gid":1006}"#)], &[]), Some(1005));
        // A service Forge does not know (systemd-homed's), or dynamic users
        // and containers' users when the group's id is one of theirs.
        assert_eq!(check(&[], &["io.systemd.Home"]), None);
        let with_gid = |gid: u32, service: &str| {
            let passwd = PASSWD.replace("alice:x:1000:1000:", &format!("alice:x:1000:{gid}:"));
            let group = GROUP.replace("alice:x:1000:", &format!("alice:x:{gid}:"));
            let userdb = Userdb { records: Vec::new(), services: vec![service.into()] };
            private_group(1000, &accounts(&passwd).unwrap(), &groups(&group).unwrap(), &userdb)
        };
        let dynamic = |gid| with_gid(gid, "io.systemd.DynamicUser");
        assert_eq!((dynamic(61183), dynamic(61184), dynamic(65519)), (Some(61183), None, None));
        let machine = |gid| with_gid(gid, "io.systemd.Machine");
        assert_eq!((machine(65535), machine(65536), machine(1 << 30)), (Some(65535), None, None));
    }

    #[test]
    fn unreadable_or_remote_account_databases_are_not_trusted() {
        // NIS entries in `compat` files, and malformed lines.
        assert_eq!(accounts(&format!("{PASSWD}+::::::\n")), None);
        assert_eq!(groups(&format!("{GROUP}+:::\n")), None);
        assert_eq!(accounts("alice:x:1000\n"), None);
        assert_eq!(groups("alice:x:not-a-number:\n"), None);
        let etc = |db: &str| PathBuf::from("/etc").join(db);
        assert_eq!(sources(Some("passwd: files systemd\ngroup: files systemd\n"), "group"), Some((vec![etc("group")], true)));
        assert_eq!(sources(Some("# local\npasswd:\tcompat\n"), "passwd"), Some((vec![etc("passwd")], false)));
        assert_eq!(
            sources(Some("group: files [SUCCESS=merge] altfiles systemd\n"), "group"),
            Some((vec![etc("group"), PathBuf::from("/usr/lib/group")], true))
        );
        assert_eq!(sources(Some("group: files [SUCCESS=merge] altfiles systemd # ostree\n"), "group"), None);
        assert_eq!(sources(Some("group: files [ NOTFOUND=return ] systemd\n"), "group"), Some((vec![etc("group")], true)));
        assert_eq!(sources(Some("group: files[NOTFOUND=return]systemd\n"), "group"), Some((vec![etc("group")], true)));
        // glibc does not treat `#` as a comment: it reads what follows as
        // more sources (`#` is a module that does not exist, `systemd` is
        // systemd-userdb). A line whose sources Forge cannot read in full
        // must not make this user's group private.
        assert_eq!(sources(Some("group: files # systemd\n"), "group"), None);
        assert_eq!(sources(Some("group: files # ostree\n"), "group"), None);
        // An action stuck to a remote source still names it; one left open,
        // or a stray `]`, is not understood.
        for line in ["files [NOTFOUND=return]sss", "files [NOTFOUND=return", "files [NOTFOUND=return sss", "files ] systemd", "files [[x]] systemd"] {
            assert_eq!(sources(Some(&format!("group: {line}\n")), "group"), None, "{line}");
        }
        // No file, or no line: glibc reads the files.
        assert_eq!(sources(None, "passwd"), Some((vec![etc("passwd")], false)));
        assert_eq!(sources(Some("hosts: files dns\n"), "passwd"), Some((vec![etc("passwd")], false)));
        for remote in ["sss files systemd", "files ldap", "files winbind", "nis files"] {
            assert_eq!(sources(Some(&format!("passwd: files\ngroup: {remote}\n")), "group"), None, "{remote}");
        }
        // A database on two lines (glibc reads the last, older versions the
        // first), or a line glibc reads differently: another source may be
        // the one read.
        for nsswitch in [
            "group: files\ngroup: sss\n",
            "group: sss\ngroup: files\n",
            "group: files\ngroup: files\n",
            "group: files\n  group : files systemd\n",
            "group: files\nGroup: sss\n",
            // Without the colon.
            "group files sss\n",
            "group files\n",
            "group: files\ngroup\tsss\n",
            "group\n",
            // Two colons, or one in a source.
            "group:: files\n",
            "group: files:sss\n",
        ] {
            assert_eq!(sources(Some(nsswitch), "group"), None, "{nsswitch:?}");
        }
        // Lines of other databases, and other names starting the same, may
        // be written any way.
        assert_eq!(sources(Some("groups files sss\nhosts files\n\tgroup :files\n"), "group"), Some((vec![etc("group")], false)));
        // `initgroups` gives members too: its sources (the group files) are
        // the group's, and a remote one, or one of its lines that does not
        // parse, is not trusted.
        let group = |nsswitch: &str| group_sources(Some(nsswitch));
        assert_eq!(group("group: files\n"), Some((vec![etc("group")], false)));
        assert_eq!(group("group: files\ninitgroups: files systemd\n"), Some((vec![etc("group")], true)));
        assert_eq!(group("group: files\ninitgroups: altfiles\n"), Some((vec![etc("group"), PathBuf::from("/usr/lib/group")], false)));
        for remote in ["files sss", "ldap", "files [NOTFOUND=return] winbind", "files\ninitgroups: files", "files\ninitgroups sss"] {
            assert_eq!(group(&format!("group: files\ninitgroups: {remote}\n")), None, "{remote}");
        }
        assert_eq!(group("group: files\ninitgroups files\n"), None);
        assert_eq!(group_sources(None), Some((vec![etc("group")], false)));
    }

    /// The system files of a stock Ubuntu Desktop (24.04 and 26.04), with
    /// one user, alice, whose private group is 1000.
    struct Ubuntu(crate::private_tmp::PrivateDir);

    impl Ubuntu {
        fn new() -> Ubuntu {
            let ubuntu = Ubuntu(crate::private_tmp::PrivateDir::new("trust-ubuntu").unwrap());
            for dir in ["etc/sssd/conf.d", "var/lib/sss/mc", "var/lib/sss/pipes/private"] {
                std::fs::create_dir_all(ubuntu.path(dir)).unwrap();
            }
            ubuntu.write("proc/self/uid_map", "         0          0 4294967295\n");
            ubuntu.write("proc/self/gid_map", "         0          0 4294967295\n");
            ubuntu.write("run/systemd/userdb/io.systemd.DynamicUser", "");
            ubuntu.nsswitch("files systemd sss");
            ubuntu.write("etc/passwd", "root:x:0:0:root:/root:/bin/bash\nalice:x:1000:1000:Alice,,,:/home/alice:/bin/bash\n");
            ubuntu.write("etc/group", "root:x:0:\nadm:x:4:syslog,alice\nusers:x:100:alice\nalice:x:1000:\n");
            ubuntu
        }

        fn path(&self, path: &str) -> PathBuf {
            self.0.path().join(path)
        }

        fn write(&self, path: &str, text: &str) {
            let path = self.path(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn append(&self, path: &str, text: &str) {
            let before = std::fs::read_to_string(self.path(path)).unwrap();
            self.write(path, &(before + text));
        }

        fn nsswitch(&self, sources: &str) {
            let text = format!("passwd:         {sources}\ngroup:          {sources}\nshadow:         {sources}\nhosts: files dns\n");
            self.write("etc/nsswitch.conf", &text);
        }

        /// Can others write to a directory of alice's with this mode and
        /// group?
        fn others_can_write(&self, mode: u32, gid: u32) -> bool {
            writers_in(self.0.path(), 1000).others_can_write(mode, gid)
        }
    }

    #[test]
    fn umask_002_directories_are_trusted_on_a_stock_ubuntu_desktop() {
        let ubuntu = Ubuntu::new();
        assert_eq!(writers_in(ubuntu.0.path(), 1000), Writers { euid: 1000, groups: vec![0, 1000], unmapped: None });
        assert!(!ubuntu.others_can_write(0o775, 1000) && !ubuntu.others_can_write(0o664, 1000));
        // Everyone, or a group that is not alice's own, though alice is in it.
        assert!(ubuntu.others_can_write(0o777, 1000) && ubuntu.others_can_write(0o757, 1000));
        assert!(ubuntu.others_can_write(0o775, 100) && ubuntu.others_can_write(0o775, 4) && ubuntu.others_can_write(0o775, 1001));
        // Ubuntu Server, without SSSD.
        ubuntu.nsswitch("files systemd");
        std::fs::remove_dir_all(ubuntu.path("etc/sssd")).unwrap();
        std::fs::remove_dir_all(ubuntu.path("var/lib/sss")).unwrap();
        assert!(!ubuntu.others_can_write(0o775, 1000));
    }

    #[test]
    fn umask_002_directories_are_untrusted_when_anyone_else_is_in_the_group() {
        let refused = |what: &str, change: &dyn Fn(&Ubuntu)| {
            let ubuntu = Ubuntu::new();
            change(&ubuntu);
            assert!(ubuntu.others_can_write(0o775, 1000), "{what}");
            assert!(!ubuntu.others_can_write(0o755, 1000), "{what}");
        };
        refused("a supplementary member", &|u| u.write("etc/group", "root:x:0:\nalice:x:1000:other\n"));
        refused("a member next to alice", &|u| u.write("etc/group", "root:x:0:\nalice:x:1000:alice,other\n"));
        refused("a second user with the primary group", &|u| u.append("etc/passwd", "bob:x:1001:1000::/home/bob:/bin/sh\n"));
        refused("another primary group", &|u| u.write("etc/passwd", "alice:x:1000:100::/home/alice:/bin/sh\n"));
        refused("another user", &|u| u.write("etc/passwd", "bob:x:1001:1000::/home/bob:/bin/sh\n"));
        for file in ["etc/passwd", "etc/group"] {
            refused(file, &|u| std::fs::remove_file(u.path(file)).unwrap());
            refused(file, &|u| u.append(file, "+::::::\n"));
        }
        refused("a file that is not text", &|u| std::fs::write(u.path("etc/group"), b"alice:x:1000:\n\xff").unwrap());
        refused("an nsswitch.conf that cannot be read", &|u| {
            std::fs::remove_file(u.path("etc/nsswitch.conf")).unwrap();
            std::fs::create_dir(u.path("etc/nsswitch.conf")).unwrap();
        });
        refused("another remote source", &|u| u.nsswitch("files systemd sss ldap"));
        refused("a user namespace", &|u| u.write("proc/self/gid_map", "0 1000 1\n"));
        refused("a userdb service", &|u| u.write("run/systemd/userdb/io.systemd.Home", ""));
    }

    /// Anything that lets SSSD answer, now or at its next start, may put
    /// other users in the group.
    #[test]
    fn sssd_names_no_one_only_until_it_is_set_up() {
        let ubuntu = Ubuntu::new();
        assert!(sssd_unused(ubuntu.0.path()));
        std::fs::remove_dir(ubuntu.path("etc/sssd/conf.d")).unwrap();
        assert!(sssd_unused(ubuntu.0.path()));
        std::fs::remove_dir(ubuntu.path("etc/sssd")).unwrap();
        assert!(sssd_unused(ubuntu.0.path()));

        let remove = |ubuntu: &Ubuntu, dir: &str| std::fs::remove_dir_all(ubuntu.path(dir)).unwrap();
        let link = |ubuntu: &Ubuntu, to: &str, path: &str| std::os::unix::fs::symlink(to, ubuntu.path(path)).unwrap();
        let in_use = |what: &str, change: &dyn Fn(&Ubuntu)| {
            let ubuntu = Ubuntu::new();
            change(&ubuntu);
            assert!(!sssd_unused(ubuntu.0.path()), "{what}");
            assert!(ubuntu.others_can_write(0o775, 1000), "{what}");
            // It does not matter when `nsswitch.conf` does not name it.
            ubuntu.nsswitch("files systemd");
            assert!(!ubuntu.others_can_write(0o775, 1000), "{what}");
        };
        in_use("its configuration", &|u| u.write("etc/sssd/sssd.conf", "[sssd]\n"));
        in_use("a configuration that is a broken link", &|u| link(u, "gone", "etc/sssd/sssd.conf"));
        in_use("a drop-in", &|u| u.write("etc/sssd/conf.d/example.conf", "[domain/example]\n"));
        in_use("a configuration that cannot be inspected", &|u| {
            remove(u, "etc/sssd");
            u.write("etc/sssd", "");
        });
        in_use("its socket", &|u| u.write("var/lib/sss/pipes/nss", ""));
        in_use("its cache", &|u| u.write("var/lib/sss/mc/initgroups", ""));
        in_use("no directory for the socket", &|u| remove(u, "var/lib/sss/pipes"));
        in_use("no directory for the cache", &|u| remove(u, "var/lib/sss/mc"));
        in_use("a cache that cannot be listed", &|u| {
            remove(u, "var/lib/sss/mc");
            u.write("var/lib/sss/mc", "");
        });
        for dir in ["etc/sssd", "etc/sssd/conf.d", "var/lib/sss", "var/lib/sss/pipes", "var/lib/sss/mc"] {
            in_use(&format!("{dir} is a broken link"), &|u| {
                remove(u, dir);
                link(u, "gone", dir);
            });
            in_use(&format!("{dir} is a link to a directory"), &|u| {
                std::fs::rename(u.path(dir), u.path("moved")).unwrap();
                link(u, u.path("moved").to_str().unwrap(), dir);
            });
        }

        // Every database must do without it: `initgroups` gives members too.
        ubuntu.write("etc/nsswitch.conf", "passwd: files\ngroup: files\ninitgroups: files sss\n");
        assert!(!ubuntu.others_can_write(0o775, 1000));
        ubuntu.write("etc/sssd/sssd.conf", "[sssd]\n");
        assert!(ubuntu.others_can_write(0o775, 1000));
    }

    /// What this user may not look into may hold a configuration, a socket
    /// or a cache.
    #[test]
    fn sssd_is_in_use_where_permission_is_denied() {
        use std::os::unix::fs::PermissionsExt;

        // SAFETY: `geteuid` has no preconditions and cannot fail.
        if unsafe { libc::geteuid() } == 0 {
            // Permissions do not stop root.
            return;
        }
        for dir in ["etc/sssd", "etc/sssd/conf.d", "var/lib/sss", "var/lib/sss/pipes", "var/lib/sss/mc"] {
            let ubuntu = Ubuntu::new();
            let chmod = |mode| std::fs::set_permissions(ubuntu.path(dir), std::fs::Permissions::from_mode(mode)).unwrap();
            chmod(0o000);
            let denied = std::fs::read_dir(ubuntu.path(dir)).is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied);
            let in_use = !sssd_unused(ubuntu.0.path());
            let refused = ubuntu.others_can_write(0o775, 1000);
            // Before any assertion, so that the directory can be removed.
            chmod(0o755);
            assert!(denied && in_use && refused, "{dir}: denied {denied}, in use {in_use}, refused {refused}");
            assert!(sssd_unused(ubuntu.0.path()), "{dir}");
        }
    }

    /// A userdb directory that is a broken link is not one without records.
    #[test]
    fn a_userdb_directory_that_is_a_broken_link_is_not_an_empty_one() {
        for dir in ["etc/userdb", "run/systemd/userdb"] {
            let ubuntu = Ubuntu::new();
            let _ = std::fs::remove_dir_all(ubuntu.path(dir));
            assert!(!ubuntu.others_can_write(0o775, 1000), "{dir}");
            std::os::unix::fs::symlink("gone", ubuntu.path(dir)).unwrap();
            assert!(ubuntu.others_can_write(0o775, 1000), "{dir}");
        }
    }

    #[test]
    fn only_the_initial_user_namespace_maps_every_id_to_itself() {
        assert!(identity(Some("         0          0 4294967295\n")));
        // bubblewrap, a rootless container, a map cut short, or no map.
        for map in ["      1000       1000          1\n", "0 1000 1\n1 100000 65536\n", "0 0 4294967294\n", "0 0\n", ""] {
            assert!(!identity(Some(map)), "{map:?}");
        }
        assert!(!identity(None));
    }

    #[test]
    fn only_the_initial_user_namespace_trusts_root_s_group() {
        // The initial user namespace maps every id to itself.
        assert_eq!(strict_in(1000, Some("         0          0 4294967295\n")).groups, [0]);
        // `unshare -Ur`; `unshare -Ur unshare -Ur`, whose id 0 is the first
        // namespace's, this user's group again; Podman's `keep-id`; a range
        // that starts at the parent's id 0; a rootless container; a map cut
        // short; one that is not a map; and none.
        for map in [
            Some("         0       1000          1\n"),
            Some("         0          0          1\n"),
            Some("      1001          0          1\n"),
            Some("0 0 65536\n"),
            Some("0 1000 1\n1 100000 65536\n"),
            Some("0 0 4294967294\n"),
            Some("0 0\n"),
            Some(""),
            None,
        ] {
            let writers = strict_in(1000, map);
            assert!(writers.groups.is_empty() && !writers.group(0), "{map:?}");
            assert!(writers.others_can_write(0o775, 0) && writers.others_can_write(0o664, 0), "{map:?}");
        }
    }

    /// Set to the `nsswitch.conf` to bind-mount over `/etc/nsswitch.conf`
    /// in the namespace, if any; [`in_a_user_namespace`] sets it.
    const NSSWITCH: &str = "FORGE_TRUST_TEST_NSSWITCH";
    /// Set to the `gid_map` the test expects in the namespace, whitespace
    /// collapsed; [`in_a_user_namespace`] sets it.
    const GID_MAP: &str = "FORGE_TRUST_TEST_GID_MAP";

    /// Runs the test `name` of this binary again in the user namespace that
    /// `unshare` (a command line ending in `--`) makes, with `gid_map`
    /// expected there, and `nsswitch` (if any) bind-mounted over
    /// `/etc/nsswitch.conf`. Skipped (with a note) where this machine makes
    /// no such namespace, as in a container that forbids nested ones.
    fn in_a_user_namespace(name: &str, unshare: &[&str], gid_map: &str, nsswitch: Option<&str>) {
        use std::process::{Command, Stdio};
        let made = Command::new(unshare[0]).args(&unshare[1..]).arg("true").stdout(Stdio::null()).stderr(Stdio::null()).status();
        if !made.is_ok_and(|s| s.success()) {
            return eprintln!("skipped: `{}` cannot make a user namespace here", unshare.join(" "));
        }
        let dir = crate::private_tmp::PrivateDir::new("trust-nsswitch").unwrap();
        let mut child = Command::new(unshare[0]);
        child.args(&unshare[1..]).arg(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture", "--test-threads=1"]);
        child.env(GID_MAP, gid_map).env_remove(NSSWITCH);
        if let Some(text) = nsswitch {
            let fake = dir.path().join("nsswitch.conf");
            std::fs::write(&fake, text).unwrap();
            child.env(NSSWITCH, &fake);
        }
        let out = child.output().unwrap();
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        for note in stderr.lines().filter(|line| line.starts_with("skipped:")) {
            eprintln!("in `{}`: {note}", unshare.join(" "));
        }
        // A filter that matched no test passes too: make sure it ran.
        assert!(out.status.success() && stdout.contains("1 passed"), "in `{}`: {stdout}{stderr}", unshare.join(" "));
    }

    /// In the namespace [`in_a_user_namespace`] made: the map is the one
    /// expected, and no group may write, whatever `nsswitch.conf` names.
    fn no_group_writes_in_this_namespace() {
        let gid_map = std::fs::read_to_string("/proc/self/gid_map").unwrap();
        let collapsed = gid_map.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(collapsed, std::env::var(GID_MAP).unwrap(), "{gid_map:?}");
        if let Some(fake) = std::env::var_os(NSSWITCH) {
            let source = std::ffi::CString::new(fake.into_encoded_bytes()).unwrap();
            let target = c"/etc/nsswitch.conf";
            // SAFETY: both are NUL-terminated paths that outlive the call; a
            // bind mount takes no file system type or data.
            let mounted = unsafe { libc::mount(source.as_ptr(), target.as_ptr(), std::ptr::null(), libc::MS_BIND, std::ptr::null()) };
            if mounted == 0 {
                // The early return for a source Forge does not read.
                let names = std::fs::read_to_string("/etc/nsswitch.conf").unwrap();
                assert_eq!(sources(Some(&names), "group"), None, "{names:?}");
            } else {
                eprintln!("skipped: cannot bind-mount over /etc/nsswitch.conf: {}", std::io::Error::last_os_error());
            }
        }
        let writers = Writers::current();
        assert!(writers.groups.is_empty() && !writers.group(0), "{gid_map:?}: {writers:?}");
    }

    /// `unshare -Ur` maps the id numbered 0 from this user's group, and
    /// `unshare -Ur unshare -Ur` (`0 0 1`) from the first namespace's 0,
    /// this user's group again: neither is root's, and neither may write.
    /// With `unshare -m`, an `nsswitch.conf` that names SSSD takes the early
    /// return, which trusts no group either.
    #[test]
    fn a_user_namespace_trusts_no_group_not_even_the_one_numbered_zero() {
        const NAME: &str = "trust::tests::a_user_namespace_trusts_no_group_not_even_the_one_numbered_zero";
        if std::env::var_os(GID_MAP).is_some() {
            return no_group_writes_in_this_namespace();
        }
        // SAFETY: `getegid` has no preconditions and cannot fail.
        let first = format!("0 {} 1", unsafe { libc::getegid() });
        let sss = Some("passwd: files sss\ngroup: files sss\n");
        for (unshare, gid_map, nsswitch) in [
            (&["unshare", "-Ur", "--"][..], first.as_str(), None),
            (&["unshare", "-Ur", "--", "unshare", "-Ur", "--"][..], "0 0 1", None),
            (&["unshare", "-Ur", "-m", "--"][..], first.as_str(), sss),
            (&["unshare", "-Ur", "--", "unshare", "-Ur", "-m", "--"][..], "0 0 1", sss),
        ] {
            in_a_user_namespace(NAME, unshare, gid_map, nsswitch);
        }
    }

    #[test]
    fn only_unmapped_owners_in_a_user_namespace_may_own_the_directories_above_home() {
        let homes = [PathBuf::from("/home/alice"), PathBuf::from("/var/home/alice")];
        let above = |dirs: &[&str]| dirs.iter().map(PathBuf::from).collect::<Vec<_>>();
        // bubblewrap's `--unshare-user`: only this user is mapped.
        let sandbox = unmapped(Some("      1000       1000          1\n"), Some("65534\n"), &homes).unwrap();
        assert_eq!(sandbox, Unmapped { uid: 65534, above_home: above(&["/home", "/", "/var/home", "/var"]) });
        // The initial namespace: `overflowuid` is a real owner there.
        assert_eq!(unmapped(Some("         0          0 4294967295\n"), Some("65534\n"), &homes), None);
        // A namespace that maps `overflowuid` (a rootless container's range).
        assert_eq!(unmapped(Some("0 1000 1\n1 100000 65536\n"), Some("65534\n"), &homes), None);
        // Anything unclear.
        assert_eq!(unmapped(None, Some("65534\n"), &homes), None);
        assert_eq!(unmapped(Some("1000 1000 1\n"), None, &homes), None);
        assert_eq!(unmapped(Some("1000 1000\n"), Some("65534"), &homes), None);
        assert_eq!(unmapped(Some("1000 1000 1\n"), Some("65534"), &[PathBuf::from("relative")]), None);

        let writers = Writers { euid: 1000, groups: vec![0, 1000], unmapped: Some(sandbox) };
        for dir in ["/", "/home", "/var", "/var/home"] {
            assert!(writers.owner(Path::new(dir), 65534), "{dir}");
        }
        // Not the home directory itself, what is in it, or anything else.
        for path in ["/home/alice", "/home/alice/.forge", "/home/bob", "/usr", "/tmp"] {
            assert!(!writers.owner(Path::new(path), 65534), "{path}");
        }
        // Other unknown owners stay unknown.
        assert!(!writers.owner(Path::new("/home"), 1001));
        assert!(writers.owner(Path::new("/anywhere"), 0) && writers.owner(Path::new("/anywhere"), 1000));
    }
}

#[cfg(test)]
mod writers_tests {
    use super::*;

    #[test]
    fn only_trusted_groups_may_write() {
        let writers = Writers { euid: 1000, groups: vec![0, 1000], unmapped: None };
        assert!(!writers.others_can_write(0o755, 50) && !writers.others_can_write(0o2775, 1000) && !writers.others_can_write(0o664, 0));
        assert!(writers.others_can_write(0o775, 50) && writers.others_can_write(0o620, 4));
        // Everyone: whatever the group.
        assert!(writers.others_can_write(0o777, 1000) && writers.others_can_write(0o702, 0));
        // Root's group may write on every Unix (macOS too), as the plugin
        // check has always allowed; no other group without a private one.
        assert!(!Writers::strict(1000).others_can_write(0o775, 0) && !Writers::strict(1000).others_can_write(0o664, 0));
        assert!(Writers::strict(1000).others_can_write(0o775, 1000) && Writers::strict(1000).others_can_write(0o775, 20));
    }
}
