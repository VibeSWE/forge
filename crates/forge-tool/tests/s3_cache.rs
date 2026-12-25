//! End-to-end integration tests for the native S3-compatible remote build cache (L2 store).

#[cfg(unix)]
mod common;
#[cfg(unix)]
#[path = "common/installation.rs"]
mod installation;

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const TEST_BUCKET: &str = "forge-e2e-cache";
const TEST_PREFIX: &str = "ci/e2e";
const TEST_AKID: &str = "AKIAFORGETEST1234567";
const TEST_SECRET: &str = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYFORGESECRET";
const TEST_TOKEN: &str = "FwoGZXIvYXdzEBYaDForgeSessionToken";

#[derive(Clone, Debug)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum ServerBehavior {
    Normal,
    /// Tamper with the decompressed bytes of every blob GET (preserving exact
    /// size & valid zstd framing) so only BLAKE3 verification catches it.
    TamperBlobs,
    /// Return a fixed HTTP status (e.g. 503 or 403) for every request.
    ForceStatus(u16),
    /// Return 200 on bucket root HEAD, but 403 on missing object keys (simulates
    /// an IAM policy missing `s3:ListBucket`).
    ForbiddenOnMissingKey,
}

struct MockS3State {
    objects: HashMap<String, Vec<u8>>,
    requests: Vec<RecordedRequest>,
    behavior: ServerBehavior,
    require_auth: bool,
}

struct MockS3Server {
    addr: String,
    state: Arc<Mutex<MockS3State>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockS3Server {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock S3 listener");
        let addr = listener.local_addr().unwrap().to_string();
        listener.set_nonblocking(true).unwrap();

        let state = Arc::new(Mutex::new(MockS3State {
            objects: HashMap::new(),
            requests: Vec::new(),
            behavior: ServerBehavior::Normal,
            require_auth: true,
        }));
        let shutdown = Arc::new(AtomicBool::new(false));

        let st = Arc::clone(&state);
        let sd = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            while !sd.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = handle_http_connection(stream, &st);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            addr,
            state,
            shutdown,
            handle: Some(handle),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn set_behavior(&self, b: ServerBehavior) {
        self.state.lock().unwrap().behavior = b;
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn clear_requests(&self) {
        self.state.lock().unwrap().requests.clear();
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.state.lock().unwrap().requests.clone()
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn object_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.state.lock().unwrap().objects.keys().cloned().collect();
        keys.sort();
        keys
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn delete_blobs(&self) {
        self.state.lock().unwrap().objects.retain(|k, _| !k.contains("/v2/blobs/"));
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn clear_objects(&self) {
        self.state.lock().unwrap().objects.clear();
    }

    fn seed_object(&self, key: &str, data: &[u8]) {
        self.state.lock().unwrap().objects.insert(key.to_string(), data.to_vec());
    }
}

impl Drop for MockS3Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(&self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_http_connection(mut stream: TcpStream, state: &Arc<Mutex<MockS3State>>) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        raw.extend_from_slice(&chunk[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if raw.len() > 1 << 20 {
            return Ok(());
        }
    };

    let head_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let mut lines = head_text.split("\r\n");
    let req_line = lines.next().unwrap_or_default();
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = raw[header_end..].to_vec();
    if body.len() < content_len {
        let missing = content_len - body.len();
        let start = body.len();
        body.resize(content_len, 0);
        stream.read_exact(&mut body[start..start + missing])?;
    } else if body.len() > content_len {
        body.truncate(content_len);
    }

    let (status, reason, resp_body, head_content_len, extra_headers) = {
        let mut st = state.lock().unwrap();
        st.requests.push(RecordedRequest {
            method: method.clone(),
            path: path.clone(),
            headers: headers.clone(),
        });

        let (req_path, query) = match path.split_once('?') {
            Some((p, q)) => (p, q),
            None => (path.as_str(), ""),
        };

        match st.behavior {
            ServerBehavior::ForceStatus(code) => (code, status_reason(code), Vec::new(), None, String::new()),
            ServerBehavior::Normal | ServerBehavior::TamperBlobs | ServerBehavior::ForbiddenOnMissingKey => {
                let auth_ok = !st.require_auth
                    || headers.get("authorization").is_some_and(|a| {
                        a.starts_with(&format!("AWS4-HMAC-SHA256 Credential={TEST_AKID}/"))
                            && a.contains("SignedHeaders=")
                            && a.contains("Signature=")
                    });
                let amz_headers_ok = headers.contains_key("x-amz-date")
                    && headers.get("x-amz-content-sha256").is_some_and(|h| {
                        h.len() == 64
                            && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                            && (method == "PUT"
                                || h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
                    });

                if !auth_ok || !amz_headers_ok {
                    (
                        403,
                        "Forbidden",
                        b"<Error><Code>AccessDenied</Code></Error>".to_vec(),
                        None,
                        String::new(),
                    )
                } else {
                    let bucket_root = format!("/{TEST_BUCKET}");
                    if req_path == bucket_root || req_path == format!("{bucket_root}/") {
                        if method == "HEAD" {
                            (200, "OK", Vec::new(), None, String::new())
                        } else if method == "GET" && query.contains("list-type=2") {
                            let xml = format!(
                                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
                                 <ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\">\
                                 <Name>{TEST_BUCKET}</Name><KeyCount>0</KeyCount><MaxKeys>1000</MaxKeys>\
                                 <IsTruncated>false</IsTruncated></ListBucketResult>"
                            );
                            (200, "OK", xml.into_bytes(), None, "Content-Type: application/xml\r\n".to_string())
                        } else {
                            (405, "Method Not Allowed", Vec::new(), None, String::new())
                        }
                    } else if let Some(key) = req_path.strip_prefix(&format!("{bucket_root}/")) {
                        match method.as_str() {
                            "PUT" => {
                                st.objects.insert(key.to_string(), body);
                                (200, "OK", Vec::new(), None, "ETag: \"mock-etag\"\r\n".to_string())
                            }
                            "HEAD" => {
                                if let Some(data) = st.objects.get(key) {
                                    (200, "OK", Vec::new(), Some(data.len()), "ETag: \"mock-etag\"\r\n".to_string())
                                } else if st.behavior == ServerBehavior::ForbiddenOnMissingKey {
                                    (403, "Forbidden", Vec::new(), None, String::new())
                                } else {
                                    (404, "Not Found", Vec::new(), None, String::new())
                                }
                            }
                            "GET" => match st.objects.get(key) {
                                Some(data) => {
                                    if st.behavior == ServerBehavior::TamperBlobs
                                        && key.contains("/v2/blobs/")
                                    {
                                        // Decompress, flip 1 bit while keeping identical length, and re-compress.
                                        let mut plain = zstd::stream::decode_all(data.as_slice())
                                            .expect("valid zstd blob in mock S3");
                                        if let Some(first) = plain.first_mut() {
                                            *first ^= 0xff;
                                        } else {
                                            plain.push(0x42);
                                        }
                                        let tampered = zstd::bulk::compress(&plain, 3)
                                            .expect("re-compress tampered blob");
                                        (200, "OK", tampered, None, "ETag: \"mock-etag\"\r\n".to_string())
                                    } else {
                                        (200, "OK", data.clone(), None, "ETag: \"mock-etag\"\r\n".to_string())
                                    }
                                }
                                None => (
                                    404,
                                    "Not Found",
                                    b"<Error><Code>NoSuchKey</Code></Error>".to_vec(),
                                    None,
                                    String::new(),
                                ),
                            },
                            _ => (405, "Method Not Allowed", Vec::new(), None, String::new()),
                        }
                    } else {
                        (
                            404,
                            "Not Found",
                            b"<Error><Code>NoSuchBucket</Code></Error>".to_vec(),
                            None,
                            String::new(),
                        )
                    }
                }
            }
        }
    };

    let wire_len = head_content_len.unwrap_or(resp_body.len());
    let header_bytes = format!(
        "HTTP/1.1 {status} {reason}\r\n{extra_headers}Content-Length: {wire_len}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(header_bytes.as_bytes())?;
    if method != "HEAD" && !resp_body.is_empty() {
        stream.write_all(&resp_body)?;
    }
    stream.flush()?;
    Ok(())
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        403 => "Forbidden",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-s3-e2e-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap_or(dir);
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn combined(out: &Output) -> String {
    format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn write_trusted_config(home: &Path, text: &str) {
    fs::create_dir_all(home).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(home, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let cfg = home.join("config.toml");
    fs::write(&cfg, text).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&cfg, fs::Permissions::from_mode(0o600)).unwrap();
    }
}

fn forge_cmd(home: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.current_dir(cwd)
        .env("FORGE_HOME", home)
        .env_remove("FORGE_STORE")
        .env_remove("FORGE_OFFLINE")
        .env_remove("__FORGE_OFFLINE")
        .env_remove("CARGO_NET_OFFLINE")
        .env_remove("FORGE_STORE_S3_BUCKET")
        .env_remove("FORGE_STORE_S3_REGION")
        .env_remove("FORGE_STORE_S3_ENDPOINT")
        .env_remove("FORGE_STORE_S3_PREFIX")
        .env_remove("FORGE_STORE_S3_PATH_STYLE")
        .env_remove("FORGE_STORE_S3_READ_ONLY")
        .env_remove("FORGE_STORE_S3_ALLOW_HTTP")
        .env_remove("FORGE_STORE_S3_TIMEOUT_SECS")
        .env_remove("FORGE_STORE_S3_ACCESS_KEY_ID")
        .env_remove("FORGE_STORE_S3_SECRET_ACCESS_KEY")
        .env_remove("FORGE_STORE_S3_SESSION_TOKEN")
        .env_remove("AWS_ACCESS_KEY_ID")
        .env_remove("AWS_SECRET_ACCESS_KEY")
        .env_remove("AWS_SESSION_TOKEN")
        .env_remove("AWS_REGION")
        .env_remove("AWS_DEFAULT_REGION")
        .env_remove("AWS_PROFILE")
        .env_remove("AWS_DEFAULT_PROFILE")
        .env_remove("AWS_WEB_IDENTITY_TOKEN_FILE")
        .env_remove("AWS_ROLE_ARN")
        .env_remove("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
        .env_remove("AWS_CONTAINER_CREDENTIALS_FULL_URI")
        .env_remove("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE")
        .env_remove("AWS_METADATA_ENDPOINT")
        .env_remove("AWS_EC2_METADATA_DISABLED")
        .env_remove("AWS_EXECUTION_ENV")
        .env_remove("AWS_SKIP_SIGNATURE")
        .env("AWS_SHARED_CREDENTIALS_FILE", home.join("no-aws-credentials"))
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET_DIR")
        // `cargo test` sets the loader's path to its own toolchain's libraries.
        // They would replace those of the rustc a test names, which then
        // rightly shares nothing with an identical one.
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH");
    cmd
}

#[test]
fn s3_check_and_status_cli_verify_connection_and_never_leak_secrets() {
    let server = MockS3Server::start();
    let tmp = TempDir::new("cli");
    let home = tmp.path().join("forge-home");
    write_trusted_config(
        &home,
        &format!(
            "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n",
            server.endpoint()
        ),
    );

    // 1. `forge store s3 check` executes a real signed HEAD against bucket root and reports OK.
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .env("FORGE_STORE_S3_SESSION_TOKEN", TEST_TOKEN)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains(TEST_BUCKET), "{text}");
    assert!(text.contains("ok (HTTP 200; read-write ready)"), "{text}");
    assert!(text.contains("missing-key      ok (HTTP 404; s3:ListBucket confirmed)"), "{text}");
    assert!(text.contains("with session token"), "{text}");
    // Secret material must NEVER appear anywhere in stdout or stderr.
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");
    assert!(!text.contains(TEST_TOKEN), "session token leaked: {text}");
    assert!(!text.contains(TEST_AKID), "access key id leaked: {text}");

    // Verify server received signed ListObjectsV2 check + missing-key HEAD probe with x-amz-security-token.
    let reqs = server.requests();
    assert_eq!(reqs.len(), 2, "expected bucket LIST + missing-key HEAD, got: {reqs:?}");
    assert_eq!(reqs[0].method, "GET");
    assert!(
        reqs[0].path.starts_with(&format!("/{TEST_BUCKET}?")) && reqs[0].path.contains("list-type=2"),
        "expected ListObjectsV2 probe, got: {}",
        reqs[0].path
    );
    assert_eq!(reqs[0].headers.get("x-amz-security-token").map(String::as_str), Some(TEST_TOKEN));
    assert_eq!(reqs[1].method, "HEAD");
    assert_eq!(reqs[1].path, format!("/{TEST_BUCKET}/{TEST_PREFIX}/v2/.forge-s3-check-missing"));
    assert_eq!(reqs[1].headers.get("x-amz-security-token").map(String::as_str), Some(TEST_TOKEN));

    // 1b. When bucket HEAD returns 200 but missing-key HEAD returns 403 (no s3:ListBucket),
    //     `forge store s3 check` warns clearly and exits non-zero.
    server.set_behavior(ServerBehavior::ForbiddenOnMissingKey);
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("HTTP 403"), "{text}");
    assert!(text.contains("s3:ListBucket"), "{text}");
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");
    server.set_behavior(ServerBehavior::Normal);

    // 2. `forge store status` shows active S3 remote without printing keys.
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "status"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains(&format!("s3://{TEST_BUCKET}/{TEST_PREFIX}")), "{text}");
    assert!(text.contains("read-write"), "{text}");
    assert!(text.contains("credentials: yes"), "{text}");
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");
    assert!(!text.contains(TEST_AKID), "access key id leaked: {text}");

    // 3. `forge store s3 check` fails cleanly on HTTP 403 Forbidden.
    server.set_behavior(ServerBehavior::ForceStatus(403));
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("HTTP 403"), "{text}");
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");

    // 4. An invalid [store.s3] field must NOT break `[store]` path resolution or
    //    `store status`, AND `forge store config set/unset` must refuse to rewrite
    //    `config.toml` rather than silently deleting the user's `[store.s3]` section.
    let custom_store = tmp.path().join("custom-local-store");
    let invalid_s3_toml = format!(
        "[store]\npath = {:?}\nmax_size = \"4G\"\n\n[store.s3]\nbucket = \"my-cache\"\nendpoint = \"https://minio.example.com\"\ntimeout_secs = 900\n",
        custom_store.to_string_lossy().as_ref()
    );
    write_trusted_config(&home, &invalid_s3_toml);
    let path_out = forge_cmd(&home, tmp.path()).args(["store", "path"]).output().unwrap();
    assert!(path_out.status.success(), "{}", combined(&path_out));
    assert_eq!(
        String::from_utf8_lossy(&path_out.stdout).trim(),
        custom_store.to_string_lossy()
    );
    let status_invalid = forge_cmd(&home, tmp.path()).args(["store", "status"]).output().unwrap();
    let status_invalid_text = combined(&status_invalid);
    assert!(status_invalid.status.success(), "{status_invalid_text}");
    assert!(status_invalid_text.contains("invalid config"), "{status_invalid_text}");
    let other_store = tmp.path().join("other-store");
    let other_store_str = other_store.to_str().unwrap();
    for args in [
        vec!["store", "config", "set", "--max-size", "8G"],
        vec!["store", "config", "set", other_store_str],
        vec!["store", "config", "unset"],
    ] {
        let out = forge_cmd(&home, tmp.path()).args(&args).output().unwrap();
        let text = combined(&out);
        assert!(
            !out.status.success(),
            "`forge {}` must refuse to rewrite config.toml while [store.s3] is invalid:\n{text}",
            args.join(" ")
        );
        assert!(text.contains("invalid [store.s3]"), "{text}");
    }
    // Verify config.toml is byte-for-byte untouched (bucket, endpoint, timeout_secs preserved).
    let after_cfg = fs::read_to_string(home.join("config.toml")).unwrap();
    assert_eq!(after_cfg, invalid_s3_toml, "config.toml must remain untouched");
}

#[test]
fn s3_check_warns_when_the_missing_key_probe_finds_an_object() {
    let server = MockS3Server::start();
    let tmp = TempDir::new("probe-exists");
    let home = tmp.path().join("forge-home");
    write_trusted_config(
        &home,
        &format!(
            "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n",
            server.endpoint()
        ),
    );
    // A 200 on the missing-key probe means HEAD cannot tell a cache miss from a hit.
    server.seed_object(&format!("{TEST_PREFIX}/v2/.forge-s3-check-missing"), b"present");

    let out = forge_cmd(&home, tmp.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(
        !out.status.success(),
        "a present probe key does not confirm missing-key 404 behavior:\n{text}"
    );
    assert!(text.contains("HTTP 200"), "{text}");
    assert!(!text.contains("s3:ListBucket confirmed"), "{text}");
}

#[cfg(unix)]
mod e2e_builds {
    use super::*;

    fn write_file(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn write_counting_rustc(
        bin_dir: &Path,
        real_rustc: &Path,
        crate_name: &str,
        compile_log: &Path,
        leak_log: &Path,
    ) -> PathBuf {
        let script = bin_dir.join("rustc");
        let body = format!(
            "#!/bin/sh\n\
             is_target=0\n\
             prev=''\n\
             for arg in \"$@\"; do\n\
             \x20 if [ \"$prev\" = \"--crate-name\" ] && [ \"$arg\" = \"{crate_name}\" ]; then\n\
             \x20   is_target=1\n\
             \x20 fi\n\
             \x20 prev=\"$arg\"\n\
             done\n\
             if [ \"$is_target\" = \"1\" ]; then\n\
             \x20 if [ -n \"${{FORGE_STORE_S3_SECRET_ACCESS_KEY:-}}\" ] || [ -n \"${{FORGE_STORE_S3_BUCKET:-}}\" ]; then\n\
             \x20   echo 'LEAKED' >> {leak:?}\n\
             \x20 fi\n\
             \x20 printf '%s\\n' \"$$\" >> {log:?}\n\
             fi\n\
             exec {real:?} \"$@\"\n",
            leak = leak_log,
            log = compile_log,
            real = real_rustc,
        );
        common::write_executable(&script, &body);
        script
    }

    fn count_lines(path: &Path) -> usize {
        fs::read_to_string(path)
            .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0)
    }

    fn create_demo_crate(root: &Path, body: &str) {
        write_file(
            &root.join("Cargo.toml"),
            "[package]\nname = \"s3_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        );
        write_file(&root.join("src/lib.rs"), body);
    }

    fn find_rlib(dir: &Path) -> Option<PathBuf> {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for entry in fs::read_dir(&d).ok()?.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "rlib") {
                    return Some(p);
                }
            }
        }
        None
    }

    fn run_build(
        home: &Path,
        store: &Path,
        project: &Path,
        target: &Path,
        real_cargo: &Path,
        fake_rustc: &Path,
        extra_env: &[(&str, &str)],
    ) -> Output {
        let mut cmd = forge_cmd(home, project);
        cmd.args(["build", "--llvm"])
            .env("FORGE_STORE", store)
            .env("FORGE_CARGO", real_cargo)
            .env("FORGE_RUSTC", fake_rustc)
            .env("CARGO_TARGET_DIR", target);
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }

    #[test]
    fn full_s3_remote_cache_lifecycle_hit_readonly_tamper_offline_and_target_cpu_native() {
        let server = MockS3Server::start();
        let tmp = TempDir::new("builds");
        let real_cargo = PathBuf::from(env!("CARGO"));
        let real_rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| real_cargo.with_file_name("rustc"));

        let compile_log = tmp.path().join("rustc-invocations.log");
        let leak_log = tmp.path().join("env-leaks.log");
        let fake_rustc = write_counting_rustc(&tmp.path().join("bin"), &real_rustc, "s3_demo", &compile_log, &leak_log);

        let src_v1 = "pub fn answer(x: u64) -> u64 { x.wrapping_mul(17).wrapping_add(42) }\n";
        let proj_a = tmp.path().join("checkout-a");
        let proj_b = tmp.path().join("checkout-b");
        let proj_c = tmp.path().join("checkout-c");
        let proj_d = tmp.path().join("checkout-d");
        let proj_e = tmp.path().join("checkout-e");
        let proj_native = tmp.path().join("checkout-native");
        for p in [&proj_a, &proj_b, &proj_c, &proj_d, &proj_e, &proj_native] {
            create_demo_crate(p, src_v1);
        }

        let home = tmp.path().join("forge-home");
        write_trusted_config(
            &home,
            &format!(
                "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n",
                server.endpoint()
            ),
        );

        let creds = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
        ];

        // -------------------------------------------------------------------
        // Build 1: Empty L1 store A + writable S3 -> compiles locally & uploads
        // -------------------------------------------------------------------
        let store_a = tmp.path().join("store-a");
        let target_a = tmp.path().join("target-a");
        let out1 = run_build(&home, &store_a, &proj_a, &target_a, &real_cargo, &fake_rustc, &creds);
        assert!(out1.status.success(), "Build 1 failed:\n{}", combined(&out1));
        assert_eq!(count_lines(&compile_log), 1, "Build 1 must invoke rustc once");
        assert!(!leak_log.exists(), "rustc child must never inherit S3/AWS secret env vars");

        // Verify PUT ordering: every blob PUT occurred strictly BEFORE the unit manifest PUT!
        let reqs1 = server.requests();
        let put_paths: Vec<&str> = reqs1
            .iter()
            .filter(|r| r.method == "PUT")
            .map(|r| r.path.as_str())
            .collect();
        let first_unit_put = put_paths
            .iter()
            .position(|p| p.contains("/v2/units/") && p.ends_with(".json.zst"))
            .unwrap_or_else(|| panic!("expected a unit manifest PUT, got: {put_paths:?}"));
        let last_blob_put = put_paths
            .iter()
            .rposition(|p| p.contains("/v2/blobs/") && p.ends_with(".zst"))
            .unwrap_or_else(|| panic!("expected at least one blob PUT, got: {put_paths:?}"));
        assert!(
            last_blob_put < first_unit_put,
            "all blob PUTs must complete before unit manifest PUT: {put_paths:?}"
        );
        // Verify stored keys live under prefix/v2/...
        let keys = server.object_keys();
        assert!(keys.iter().any(|k| k.starts_with(&format!("{TEST_PREFIX}/v2/units/"))), "{keys:?}");
        assert!(keys.iter().any(|k| k.starts_with(&format!("{TEST_PREFIX}/v2/blobs/"))), "{keys:?}");

        // -------------------------------------------------------------------
        // Build 2: Fresh empty L1 store B + same S3 -> L2 S3 HIT (zero rustc!)
        // -------------------------------------------------------------------
        server.clear_requests();
        let store_b = tmp.path().join("store-b");
        let target_b = tmp.path().join("target-b");
        let out2 = run_build(&home, &store_b, &proj_b, &target_b, &real_cargo, &fake_rustc, &creds);
        let text2 = combined(&out2);
        assert!(out2.status.success(), "Build 2 failed:\n{text2}");
        assert_eq!(
            count_lines(&compile_log),
            1,
            "Build 2 must be an L2 S3 hit with ZERO rustc recompilation!\n{text2}\nreqs: {:?}",
            server.requests()
        );
        assert!(text2.contains("remote S3: 1 hit"), "expected remote S3 hit summary:\n{text2}");
        // Verify L1 store B was populated atomically with unit manifest + blobs,
        // and the restored `.rlib` artifact matches Build 1 byte-for-byte.
        assert!(store_b.join("v2/units").exists(), "L1 store B units dir should be populated");
        assert!(store_b.join("v2/blobs").exists(), "L1 store B blobs dir should be populated");
        let rlib_a = find_rlib(&target_a).expect("Build 1 .rlib");
        let rlib_b = find_rlib(&target_b).expect("Build 2 .rlib");
        assert_eq!(
            fs::read(&rlib_a).unwrap(),
            fs::read(&rlib_b).unwrap(),
            "L2 S3 hit must restore outputs byte-for-byte identically"
        );

        // Verify `forge store status` on store B reflects the remote S3 hit stats.
        let status_out = forge_cmd(&home, &proj_b)
            .args(["store", "status"])
            .env("FORGE_STORE", &store_b)
            .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
            .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
            .output()
            .unwrap();
        let status_text = combined(&status_out);
        assert!(status_out.status.success(), "{status_text}");
        assert!(status_text.contains("remote stats     1 hit ("), "{status_text}");
        assert!(!status_text.contains(TEST_SECRET), "{status_text}");

        // -------------------------------------------------------------------
        // Build 3: read_only = true -> fetches cleanly on hit, zero PUTs on miss
        // -------------------------------------------------------------------
        server.clear_requests();
        let store_c = tmp.path().join("store-c");
        let target_c = tmp.path().join("target-c");
        let ro_env = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
            ("FORGE_STORE_S3_READ_ONLY", "true"),
        ];
        // 3a. Hit in read-only mode (zero rustc, zero PUT).
        let out3a = run_build(&home, &store_c, &proj_c, &target_c, &real_cargo, &fake_rustc, &ro_env);
        assert!(out3a.status.success(), "Build 3a failed:\n{}", combined(&out3a));
        assert_eq!(count_lines(&compile_log), 1, "Build 3a should hit S3 in read-only mode");
        assert!(
            server.requests().iter().all(|r| r.method != "PUT"),
            "read-only hit must issue zero PUTs"
        );

        // 3b. Edit source -> miss in read-only mode -> compiles locally, ZERO PUTs!
        server.clear_requests();
        write_file(
            &proj_c.join("src/lib.rs"),
            "pub fn answer(x: u64) -> u64 { x.wrapping_mul(99).wrapping_add(1) }\n",
        );
        let out3b = run_build(&home, &store_c, &proj_c, &target_c, &real_cargo, &fake_rustc, &ro_env);
        assert!(out3b.status.success(), "Build 3b failed:\n{}", combined(&out3b));
        assert_eq!(count_lines(&compile_log), 2, "Build 3b must compile locally on miss");
        assert!(
            server.requests().iter().all(|r| r.method != "PUT"),
            "read-only miss must issue ZERO PUTs, got: {:?}",
            server.requests()
        );

        // -------------------------------------------------------------------
        // Build 4: Tampered blob bytes -> BLAKE3 rejects & falls back to rustc
        // -------------------------------------------------------------------
        server.clear_requests();
        server.set_behavior(ServerBehavior::TamperBlobs);
        let store_d = tmp.path().join("store-d");
        let target_d = tmp.path().join("target-d");
        let out4 = run_build(&home, &store_d, &proj_d, &target_d, &real_cargo, &fake_rustc, &ro_env);
        let text4 = combined(&out4);
        assert!(out4.status.success(), "Build 4 must succeed via local fallback:\n{text4}");
        assert_eq!(
            count_lines(&compile_log),
            3,
            "Build 4 must reject tampered S3 blob and compile locally!\n{text4}"
        );
        assert!(
            text4.contains("BLAKE3 verification"),
            "expected BLAKE3 verification failure warning:\n{text4}"
        );

        // -------------------------------------------------------------------
        // Build 5: Mock S3 returns 503 AND completely offline port -> fail-open!
        // -------------------------------------------------------------------
        server.clear_requests();
        server.set_behavior(ServerBehavior::ForceStatus(503));
        let store_e = tmp.path().join("store-e");
        let target_e = tmp.path().join("target-e");
        let out5 = run_build(&home, &store_e, &proj_e, &target_e, &real_cargo, &fake_rustc, &creds);
        let text5 = combined(&out5);
        assert!(out5.status.success(), "Build 5a must fail-open cleanly on 503:\n{text5}");
        assert_eq!(count_lines(&compile_log), 4, "Build 5a must compile locally when S3 returns 503");
        assert!(text5.contains("HTTP 503"), "expected concise 503 warning:\n{text5}");

        // Closed localhost port (connection refused): must also fail-open cleanly.
        let closed_port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let store_offline = tmp.path().join("store-offline");
        let target_offline = tmp.path().join("target-offline");
        let offline_ep = format!("http://127.0.0.1:{closed_port}");
        let offline_env = [
            ("FORGE_STORE_S3_ENDPOINT", offline_ep.as_str()),
            ("FORGE_STORE_S3_TIMEOUT_SECS", "5"),
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
        ];
        let out5b = run_build(&home, &store_offline, &proj_e, &target_offline, &real_cargo, &fake_rustc, &offline_env);
        let text5b = combined(&out5b);
        assert!(out5b.status.success(), "Build 5b must fail-open cleanly when offline:\n{text5b}");
        assert_eq!(count_lines(&compile_log), 5, "Build 5b must compile locally when S3 is offline");

        // -------------------------------------------------------------------
        // Build 6: `-C target-cpu=native` skips S3 fetch AND upload completely!
        // -------------------------------------------------------------------
        server.set_behavior(ServerBehavior::Normal);
        server.clear_requests();
        let store_native = tmp.path().join("store-native");
        let target_native = tmp.path().join("target-native");
        let native_env = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
            ("RUSTFLAGS", "-C target-cpu=native"),
        ];
        let out6 = run_build(&home, &store_native, &proj_native, &target_native, &real_cargo, &fake_rustc, &native_env);
        assert!(out6.status.success(), "Build 6 failed:\n{}", combined(&out6));
        assert_eq!(count_lines(&compile_log), 6, "Build 6 must compile locally");
        assert!(
            server.requests().is_empty(),
            "-C target-cpu=native must make ZERO S3 requests, got: {:?}",
            server.requests()
        );
        assert!(!leak_log.exists(), "rustc child must never inherit FORGE_STORE_S3_* env vars");

        // -------------------------------------------------------------------
        // Build 7: S3 lifecycle expiration -> HEAD returns 404 and Forge
        // re-uploads missing blobs (no stale local s3-uploaded markers!)
        // -------------------------------------------------------------------
        // 7a. Bucket wiped (blobs + manifests expired), store A still has local blobs
        //     from Build 1 (drop only store A's local unit manifests to force compile+upload).
        server.clear_objects();
        server.clear_requests();
        let _ = fs::remove_dir_all(store_a.join("v2/units"));
        let target_lifecycle = tmp.path().join("target-lifecycle");
        let out7 = run_build(&home, &store_a, &proj_a, &target_lifecycle, &real_cargo, &fake_rustc, &creds);
        assert!(out7.status.success(), "Build 7a failed:\n{}", combined(&out7));
        let reqs7 = server.requests();
        assert!(
            reqs7.iter().any(|r| r.method == "HEAD" && r.path.contains("/v2/blobs/")),
            "expected HEAD check before blob PUT: {reqs7:?}"
        );
        assert!(
            reqs7.iter().any(|r| r.method == "PUT" && r.path.contains("/v2/blobs/")),
            "expected expired blob to be re-uploaded to S3: {reqs7:?}"
        );
        assert!(
            !store_a.join("v2/s3-uploaded").exists(),
            "persistent v2/s3-uploaded markers must not exist"
        );
        // 7b. Fresh store B gets a clean L2 S3 hit from the re-uploaded blob + manifest.
        let before_hit = count_lines(&compile_log);
        let store_lc_b = tmp.path().join("store-lifecycle-b");
        let target_lc_b = tmp.path().join("target-lifecycle-b");
        let out7b = run_build(&home, &store_lc_b, &proj_b, &target_lc_b, &real_cargo, &fake_rustc, &creds);
        assert!(out7b.status.success(), "Build 7b failed:\n{}", combined(&out7b));
        assert_eq!(count_lines(&compile_log), before_hit, "Build 7b must hit S3 after re-upload");

        // 7c. Only blobs expired while manifest remains on S3: fresh store C falls back
        //     to local compile and repairs S3 by re-uploading the missing blobs!
        server.delete_blobs();
        server.clear_requests();
        let store_lc_c = tmp.path().join("store-lifecycle-c");
        let target_lc_c = tmp.path().join("target-lifecycle-c");
        let out7c = run_build(&home, &store_lc_c, &proj_b, &target_lc_c, &real_cargo, &fake_rustc, &creds);
        assert!(out7c.status.success(), "Build 7c failed:\n{}", combined(&out7c));
        assert_eq!(count_lines(&compile_log), before_hit + 1, "Build 7c must compile when S3 blobs expired");
        assert!(
            server.requests().iter().any(|r| r.method == "PUT" && r.path.contains("/v2/blobs/")),
            "Build 7c must re-upload expired blobs to S3: {:?}",
            server.requests()
        );
        let store_lc_d = tmp.path().join("store-lifecycle-d");
        let target_lc_d = tmp.path().join("target-lifecycle-d");
        let out7d = run_build(&home, &store_lc_d, &proj_b, &target_lc_d, &real_cargo, &fake_rustc, &creds);
        assert!(out7d.status.success(), "Build 7d failed:\n{}", combined(&out7d));
        assert_eq!(count_lines(&compile_log), before_hit + 1, "Build 7d must hit S3 after repair");

        // -------------------------------------------------------------------
        // Build 8: `--offline` and `CARGO_NET_OFFLINE=true` disable S3 cleanly
        // -------------------------------------------------------------------
        server.clear_requests();
        let store_flag_offline = tmp.path().join("store-flag-offline");
        let target_flag_offline = tmp.path().join("target-flag-offline");
        let out8a = forge_cmd(&home, &proj_a)
            .args(["build", "--llvm", "--offline"])
            .env("FORGE_STORE", &store_flag_offline)
            .env("FORGE_CARGO", &real_cargo)
            .env("FORGE_RUSTC", &fake_rustc)
            .env("CARGO_TARGET_DIR", &target_flag_offline)
            .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
            .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
            .output()
            .unwrap();
        assert!(out8a.status.success(), "Build 8a (--offline) failed:\n{}", combined(&out8a));
        assert!(
            server.requests().is_empty(),
            "--offline must make ZERO S3 requests, got: {:?}",
            server.requests()
        );

        let store_env_offline = tmp.path().join("store-env-offline");
        let target_env_offline = tmp.path().join("target-env-offline");
        let cargo_offline_env = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
            ("CARGO_NET_OFFLINE", "true"),
        ];
        let out8b = run_build(
            &home,
            &store_env_offline,
            &proj_a,
            &target_env_offline,
            &real_cargo,
            &fake_rustc,
            &cargo_offline_env,
        );
        assert!(out8b.status.success(), "Build 8b (CARGO_NET_OFFLINE) failed:\n{}", combined(&out8b));
        assert!(
            server.requests().is_empty(),
            "CARGO_NET_OFFLINE=true must make ZERO S3 requests, got: {:?}",
            server.requests()
        );
    }

    #[test]
    fn aws_env_vars_preserved_for_option_env_and_cached_cleanly() {
        let tmp = TempDir::new("aws-option-env");
        let real_cargo = PathBuf::from(env!("CARGO"));
        let real_rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| real_cargo.with_file_name("rustc"));

        let compile_log = tmp.path().join("rustc-aws.log");
        let leak_log = tmp.path().join("leak-aws.log");
        let fake_rustc = write_counting_rustc(&tmp.path().join("bin"), &real_rustc, "aws_env_demo", &compile_log, &leak_log);

        let create_crate = |dir: &Path| {
            write_file(
                &dir.join("Cargo.toml"),
                "[package]\nname = \"aws_env_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            );
            write_file(
                &dir.join("src/lib.rs"),
                "pub fn key() -> &'static str { option_env!(\"AWS_ACCESS_KEY_ID\").unwrap_or(\"<unset>\") }\n",
            );
            write_file(
                &dir.join("src/main.rs"),
                "fn main() { println!(\"{}\", aws_env_demo::key()); }\n",
            );
        };

        let proj1 = tmp.path().join("proj-1");
        let proj2 = tmp.path().join("proj-2");
        create_crate(&proj1);
        create_crate(&proj2);

        // No S3 configured at all.
        let home = tmp.path().join("forge-home");
        fs::create_dir_all(&home).unwrap();
        let store = tmp.path().join("store");

        // Build 1 with AWS_ACCESS_KEY_ID set -> compiles lib + bin (2 invocations) and embeds the real value.
        let target1 = tmp.path().join("target-1");
        let out1 = run_build(
            &home,
            &store,
            &proj1,
            &target1,
            &real_cargo,
            &fake_rustc,
            &[("AWS_ACCESS_KEY_ID", "AKIA_USER_VALUE_ONE")],
        );
        assert!(out1.status.success(), "Build 1 failed:\n{}", combined(&out1));
        let run1 = Command::new(target1.join("debug/aws_env_demo")).output().unwrap();
        assert!(run1.status.success());
        assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), "AKIA_USER_VALUE_ONE");
        let compiles_after_1 = count_lines(&compile_log);
        assert!(compiles_after_1 >= 1);

        // Build 2 in another checkout with the SAME AWS_ACCESS_KEY_ID -> hits local store (ZERO recompiles!).
        let target2 = tmp.path().join("target-2");
        let out2 = run_build(
            &home,
            &store,
            &proj2,
            &target2,
            &real_cargo,
            &fake_rustc,
            &[("AWS_ACCESS_KEY_ID", "AKIA_USER_VALUE_ONE")],
        );
        assert!(out2.status.success(), "Build 2 failed:\n{}", combined(&out2));
        assert_eq!(
            count_lines(&compile_log),
            compiles_after_1,
            "Build 2 with identical AWS_ACCESS_KEY_ID must hit cache instead of infinite miss!\n{}",
            combined(&out2)
        );
        let run2 = Command::new(target2.join("debug/aws_env_demo")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run2.stdout).trim(), "AKIA_USER_VALUE_ONE");

        // Build 3 with a DIFFERENT AWS_ACCESS_KEY_ID -> recompiles and embeds the new value.
        let target3 = tmp.path().join("target-3");
        let out3 = run_build(
            &home,
            &store,
            &proj2,
            &target3,
            &real_cargo,
            &fake_rustc,
            &[("AWS_ACCESS_KEY_ID", "AKIA_USER_VALUE_TWO")],
        );
        assert!(out3.status.success(), "Build 3 failed:\n{}", combined(&out3));
        assert!(count_lines(&compile_log) > compiles_after_1);
        let run3 = Command::new(target3.join("debug/aws_env_demo")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run3.stdout).trim(), "AKIA_USER_VALUE_TWO");
    }

    /// `--explain-misses` (`FORGE_EXPLAIN_MISSES=1`): a unit taken from the
    /// S3 remote cache is in the local store like one taken from it, and
    /// records its key like one; without the option nothing is recorded.
    #[test]
    fn units_from_s3_record_their_keys_only_with_explain_misses() {
        let server = MockS3Server::start();
        let tmp = TempDir::new("explain-misses");
        let real_cargo = PathBuf::from(env!("CARGO"));
        let real_rustc = std::env::var_os("RUSTC").map(PathBuf::from).unwrap_or_else(|| real_cargo.with_file_name("rustc"));
        let compile_log = tmp.path().join("compiles.log");
        let rustc = write_counting_rustc(&tmp.path().join("bin"), &real_rustc, "s3_demo", &compile_log, &tmp.path().join("leaks.log"));
        let home = tmp.path().join("forge-home");
        write_trusted_config(
            &home,
            &format!("[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n", server.endpoint()),
        );
        let creds = [("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID), ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)];
        let explained = [creds[0], creds[1], ("FORGE_EXPLAIN_MISSES", "1")];
        // Every key record of a store (`v2/keys/<package>/<key>`).
        let records = |store: &Path| -> usize {
            fs::read_dir(store.join("v2/keys")).into_iter().flatten().flatten().map(|package| fs::read_dir(package.path()).map_or(0, |r| r.count())).sum()
        };
        let build = |name: &str, env: &[(&str, &str)]| {
            let project = tmp.path().join(name);
            create_demo_crate(&project, "pub fn value() -> u32 { 1 }\n");
            let store = tmp.path().join(format!("store-{name}"));
            let out = run_build(&home, &store, &project, &tmp.path().join(format!("target-{name}")), &real_cargo, &rustc, env);
            assert!(out.status.success(), "{name}:\n{}", combined(&out));
            store
        };

        // Compiled, stored and uploaded, without the option: no record.
        let a = build("a", &creds);
        assert_eq!(count_lines(&compile_log), 1);
        assert_eq!(records(&a), 0);
        // An empty store takes the unit from S3: without the option, no record.
        let b = build("b", &creds);
        assert_eq!(count_lines(&compile_log), 1, "not taken from S3");
        assert_eq!(records(&b), 0);
        // With it, the unit taken from S3 records its key.
        let c = build("c", &explained);
        assert_eq!(count_lines(&compile_log), 1, "not taken from S3");
        assert_eq!(records(&c), 1);
    }

    /// Two machines have one release under two names (issue #1771): what one
    /// uploads serves the other if the files of the installations are the
    /// same. What an earlier Forge uploaded, under the path of rustc, still
    /// serves that path.
    #[test]
    fn identical_installations_share_the_remote_cache() {
        let server = MockS3Server::start();
        let tmp = TempDir::new("installations");
        let Some(roots) = installation::install(tmp.path(), &["stable-test", "1.0.0-test", "modified-test"], true) else {
            eprintln!("skipped: not a toolchain of rustup's");
            return;
        };
        let [stable, numeric, modified] = &roots[..] else { unreachable!() };
        fs::write(installation::libstd(modified).with_file_name("libextra-0.rlib"), "").unwrap();
        let builds = std::cell::Cell::new(0);
        // A build on a new machine: did it take the crate from S3, and which
        // units did it ask for, in order?
        let build = |root: &Path, env: &[(&str, &str)]| {
            builds.set(builds.get() + 1);
            let dir = tmp.path().join(format!("machine-{}", builds.get()));
            let home = dir.join("home");
            write_trusted_config(
                &home,
                &format!("[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n", server.endpoint()),
            );
            create_demo_crate(&dir.join("project"), "pub fn value() -> u32 { 1 }\n");
            server.clear_requests();
            let env = [&[("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID), ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)], env].concat();
            let (cargo, rustc) = (installation::tool(root, "cargo"), installation::tool(root, "rustc"));
            let out = run_build(&home, &dir.join("store"), &dir.join("project"), &dir.join("target"), &cargo, &rustc, &env);
            let text = combined(&out);
            assert!(out.status.success(), "{text}");
            let gets = server.requests().into_iter().filter(|r| r.method == "GET" && r.path.contains("/v2/units/"));
            let asked: Vec<String> = gets.map(|r| r.path.strip_prefix(&format!("/{TEST_BUCKET}/")).unwrap().to_owned()).collect();
            (text.contains("remote S3: 1 hit"), asked)
        };
        // Where the one unit in S3 is among `keys`. A unit has two keys, the
        // second for one whose compilation printed something: Cargo 1.100
        // makes rustc report unused dependencies, even none, and 1.99 does not.
        let stored = |keys: &[String]| {
            let units: Vec<String> = server.object_keys().into_iter().filter(|key| key.contains("/v2/units/")).collect();
            assert_eq!(units.len(), 1, "{units:?}");
            keys.iter().position(|key| *key == units[0]).unwrap_or_else(|| panic!("{units:?} is not one of {keys:?}"))
        };
        let distinct = |keys: &[String]| keys.iter().collect::<std::collections::HashSet<_>>().len();
        let read_only = [("FORGE_STORE_S3_READ_ONLY", "true")];

        // Nothing there: the two keys of the contents, and the two with the
        // path, of earlier versions.
        let (hit, of_stable) = build(stable, &[]);
        assert_eq!((hit, of_stable.len(), distinct(&of_stable)), (false, 4, 4), "{of_stable:?}");
        let (contents, path) = of_stable.split_at(2);
        // The other name asks for the same keys, up to the one that has it.
        let at = stored(contents);
        assert_eq!(build(numeric, &read_only), (true, contents[..=at].to_vec()));
        // Other contents have no key in common with them.
        let (hit, of_modified) = build(modified, &read_only);
        assert_eq!((hit, of_modified.len()), (false, 4), "{of_modified:?}");
        assert_eq!(distinct(&[&of_stable[..], &of_modified].concat()), 8, "{of_stable:?} {of_modified:?}");

        // With something else loaded into rustc, the path is in the key, as
        // in earlier versions.
        server.clear_objects();
        let preload = if cfg!(target_os = "macos") { ("DYLD_INSERT_LIBRARIES", "/usr/lib/libSystem.B.dylib") } else { ("LD_PRELOAD", "libc.so.6") };
        assert_eq!(build(stable, &[preload]), (false, path.to_vec()));
        let at = stored(path);
        assert_eq!(build(stable, &read_only), (true, of_stable[..=2 + at].to_vec()));
        // The other name asks for its own path, not for that one.
        let (hit, of_numeric) = build(numeric, &read_only);
        assert_eq!((hit, of_numeric.len(), &of_numeric[..2]), (false, 4, contents), "{of_numeric:?}");
        assert_eq!(distinct(&[&of_stable[..], &of_numeric[2..]].concat()), 6, "{of_stable:?} {of_numeric:?}");
    }

    /// A build on a machine of its own (`dir`): no local store, only S3.
    fn build_on(server: &MockS3Server, dir: &Path, root: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
        let home = dir.join("home");
        write_trusted_config(
            &home,
            &format!("[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n", server.endpoint()),
        );
        let mut cmd = forge_cmd(&home, &dir.join("project"));
        for (name, _) in std::env::vars_os().filter(|(name, _)| name.to_string_lossy().starts_with("CARGO_PROFILE_")) {
            cmd.env_remove(name);
        }
        cmd.args(["build", "--llvm"]).args(args).env("FORGE_STORE", dir.join("store")).env("CARGO_TARGET_DIR", dir.join("target"));
        cmd.env("FORGE_CARGO", installation::tool(root, "cargo")).env("FORGE_RUSTC", installation::tool(root, "rustc"));
        cmd.env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID).env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET);
        cmd.env("CARGO_INCREMENTAL", "0").env("FORGE_VERBOSE", "1").envs(env.iter().copied());
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{}", combined(&out));
        combined(&out)
    }

    /// What `FORGE_VERBOSE` says of a crate: `s3-hit`, or `miss` if it was
    /// compiled.
    fn is(log: &str, what: &str, name: &str) -> bool {
        log.lines().any(|line| line.trim_start_matches("forge:").trim_start().starts_with(&format!("{what} {name} ")))
    }

    /// The files of the target directory named `lib<name>-*<ext>`, without
    /// the ids of the same names, or those ids: what a dependent's key holds.
    fn built(dir: &Path, name: &str, ext: &str, ids: bool) -> Vec<Vec<u8>> {
        let (mut dirs, mut found) = (vec![dir.join("target")], Vec::new());
        while let Some(dir) = dirs.pop() {
            for path in fs::read_dir(dir).unwrap().flatten().map(|entry| entry.path()) {
                let file = path.file_name().unwrap().to_str().unwrap();
                if path.is_dir() {
                    dirs.push(path);
                } else if file.starts_with(&format!("lib{name}-")) && file.ends_with(ext) && ids == path.parent().unwrap().ends_with(".forge-ids") {
                    found.push((file.to_owned(), fs::read(&path).unwrap()));
                }
            }
        }
        found.sort();
        assert!(!found.is_empty(), "no lib{name}-*{ext}");
        found.into_iter().map(|(_, data)| data).collect()
    }

    /// Two machines with one release under two names, and a proc-macro. S3
    /// has no linked files, so each machine links the proc-macro, and the
    /// crate that uses it is shared if both wrote the same bytes. On macOS
    /// they never do with debug information, where the proc-macro names the
    /// installation. (Two builds with one *local* store share the proc-macro
    /// itself, which says nothing of S3.)
    #[test]
    fn a_crate_that_uses_a_proc_macro_is_shared_if_the_proc_macro_is_the_same() {
        let tmp = TempDir::new("proc-macro");
        let Some(roots) = installation::install(tmp.path(), &["stable-test", "1.0.0-test"], true) else {
            eprintln!("skipped: not a toolchain of rustup's");
            return;
        };
        let package = |name: &str, rest: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{rest}");
        let macro_code = r#"
            #[proc_macro_derive(Name)]
            pub fn name(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
                let name = input.into_iter().skip_while(|t| t.to_string() != "struct").nth(1).unwrap();
                format!("impl {name} {{ pub const NAME: &'static str = \"{name}\"; }}").parse().unwrap()
            }"#;
        let files = [
            ("Cargo.toml", "[workspace]\nmembers = [\"names\", \"derive\", \"model\", \"app\"]\nresolver = \"2\"\n".to_owned()),
            ("names/Cargo.toml", package("names", "")),
            ("names/src/lib.rs", "pub fn joined(names: &[&str]) -> String { names.join(\",\") }\n".to_owned()),
            ("derive/Cargo.toml", package("derive", "[lib]\nproc-macro = true\n")),
            ("derive/src/lib.rs", macro_code.to_owned()),
            ("model/Cargo.toml", package("model", "[dependencies]\nnames = { path = \"../names\" }\nderive = { path = \"../derive\" }\n")),
            ("model/src/lib.rs", "#[derive(derive::Name)]\npub struct User;\npub fn user() -> String { names::joined(&[\"model\", User::NAME]) }\n".to_owned()),
            ("app/Cargo.toml", package("app", "[dependencies]\nmodel = { path = \"../model\" }\n")),
            ("app/src/main.rs", "fn main() { println!(\"{}\", model::user()); }\n".to_owned()),
        ];
        for (profile, args) in [("release", &["--release"][..]), ("debug", &[])] {
            let server = MockS3Server::start();
            let empty = MockS3Server::start();
            let build = |name: &str, server: &MockS3Server, root: &Path| {
                let dir = tmp.path().join(format!("{profile}-{name}"));
                for (file, text) in &files {
                    write_file(&dir.join("project").join(file), text);
                }
                let log = build_on(server, &dir, root, args, &[]);
                let program = Command::new(dir.join("target").join(profile).join("app")).output().unwrap();
                assert_eq!(program.stdout, b"model,User\n", "{log}");
                (dir, log)
            };
            let (first, log) = build("first", &server, &roots[0]);
            for name in ["names", "derive", "model", "app"] {
                assert!(is(&log, "miss", name), "{name}: {log}");
            }
            // Only the two libraries are there.
            assert_eq!(server.object_keys().iter().filter(|key| key.contains("/v2/units/")).count(), 2, "{log}");

            let (second, log) = build("second", &server, &roots[1]);
            assert!(is(&log, "s3-hit", "names"), "{log}");
            assert!(is(&log, "miss", "derive") && is(&log, "miss", "app"), "{log}");
            // An id is `3 <digest> <key> <complete> <stamp of the file>`.
            let id = |dir: &Path| -> Vec<String> {
                let ids = built(dir, "derive", std::env::consts::DLL_SUFFIX, true);
                ids.into_iter().map(|id| String::from_utf8(id).unwrap().split('\t').take(4).collect::<Vec<_>>().join(" ")).collect()
            };
            let same = id(&first) == id(&second);
            eprintln!("{profile}: the proc-macros are {}", if same { "the same" } else { "different" });
            assert_eq!((is(&log, "s3-hit", "model"), is(&log, "miss", "model")), (same, !same), "{log}");
            if cfg!(target_os = "macos") && profile == "debug" {
                assert!(!same, "{log}");
            }

            // Shared or not, the libraries are those this installation writes.
            let (alone, log) = build("alone", &empty, &roots[1]);
            assert!(!log.contains("s3-hit"), "{log}");
            for name in ["names", "model"] {
                for ext in [".rlib", ".rmeta"] {
                    assert!(built(&second, name, ext, false) == built(&alone, name, ext, false), "{profile}: lib{name}{ext}");
                }
            }

            // What the second machine compiled serves the next one like it.
            let (_, log) = build("third", &server, &roots[1]);
            assert!(is(&log, "s3-hit", "names"), "{log}");
            eprintln!("{profile}: a third machine {} the crate that uses it", if is(&log, "s3-hit", "model") { "shares" } else { "compiles" });
        }
    }

    /// Units of earlier versions are under the path of rustc. A build looks
    /// there until eight units in a row are missing, so a late unit can be
    /// compiled again although S3 has it.
    #[test]
    fn units_of_earlier_versions_are_not_looked_up_after_eight_misses() {
        let tmp = TempDir::new("path-keys");
        let Some(roots) = installation::install(tmp.path(), &["stable-test"], true) else {
            eprintln!("skipped: not a toolchain of rustup's");
            return;
        };
        let server = MockS3Server::start();
        // `c0` <- `c1` <- ... <- `c7` <- the build script of `kept`, so `kept` is
        // looked up last. An edited crate and those above it are not in S3.
        let build = |machine: &str, edited: Option<usize>, env: &[(&str, &str)]| {
            let dir = tmp.path().join(machine);
            let project = dir.join("project");
            let package = |name: &str, table: &str, below: Option<usize>| {
                let below = below.map_or(String::new(), |i| format!("[{table}]\nc{i} = {{ path = \"../c{i}\" }}\n"));
                write_file(&project.join(name).join("Cargo.toml"), &format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{below}"));
            };
            write_file(&project.join("Cargo.toml"), "[workspace]\nmembers = [\"c*\", \"kept\"]\nresolver = \"2\"\n");
            for i in 0..8usize {
                package(&format!("c{i}"), "dependencies", i.checked_sub(1));
                write_file(&project.join(format!("c{i}/src/lib.rs")), &format!("pub fn edited() -> bool {{ {} }}\n", edited == Some(i)));
            }
            package("kept", "build-dependencies", Some(7));
            write_file(&project.join("kept/build.rs"), "fn main() { println!(\"cargo::rerun-if-changed=build.rs\"); }\n");
            write_file(&project.join("kept/src/lib.rs"), "pub fn kept() -> u32 { 1 }\n");
            build_on(&server, &dir, &roots[0], &[], env)
        };
        // As earlier versions did: with something else loaded into rustc.
        let preload = if cfg!(target_os = "macos") { ("DYLD_INSERT_LIBRARIES", "/usr/lib/libSystem.B.dylib") } else { ("LD_PRELOAD", "libc.so.6") };
        let log = build("earlier", None, &[preload]);
        assert!(is(&log, "miss", "kept"), "{log}");
        let read_only = [("FORGE_STORE_S3_READ_ONLY", "true")];
        for (edited, misses) in [(None, 0), (Some(1), 7), (Some(0), 8)] {
            let log = build(&format!("later-{misses}"), edited, &read_only);
            assert_eq!((0..8).filter(|i| is(&log, "miss", &format!("c{i}"))).count(), misses, "{log}");
            assert_eq!((is(&log, "s3-hit", "kept"), is(&log, "miss", "kept")), (misses < 8, misses == 8), "{misses}: {log}");
        }
    }

    #[test]
    fn s3_caches_library_rlib_but_keeps_binary_links_local() {
        let server = MockS3Server::start();
        let tmp = TempDir::new("non-link-only");
        let real_cargo = PathBuf::from(env!("CARGO"));
        let real_rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| real_cargo.with_file_name("rustc"));

        let lib_log = tmp.path().join("lib-compiles.log");
        let bin_log = tmp.path().join("bin-compiles.log");
        let script = tmp.path().join("bin/rustc");
        let body = format!(
            "#!/bin/sh\n\
             crate=''\n\
             prev=''\n\
             for arg in \"$@\"; do\n\
             \x20 if [ \"$prev\" = \"--crate-name\" ]; then\n\
             \x20   crate=\"$arg\"\n\
             \x20 fi\n\
             \x20 prev=\"$arg\"\n\
             done\n\
             if [ \"$crate\" = \"s3_lib_part\" ]; then\n\
             \x20 printf '%s\\n' \"$$\" >> {lib:?}\n\
             elif [ \"$crate\" = \"s3_bin_part\" ]; then\n\
             \x20 printf '%s\\n' \"$$\" >> {bin:?}\n\
             fi\n\
             exec {real:?} \"$@\"\n",
            lib = lib_log,
            bin = bin_log,
            real = real_rustc,
        );
        common::write_executable(&script, &body);

        let create_pkg = |dir: &Path| {
            write_file(
                &dir.join("Cargo.toml"),
                "[package]\nname = \"s3_mixed\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
                 [lib]\nname = \"s3_lib_part\"\npath = \"src/lib.rs\"\n\n\
                 [[bin]]\nname = \"s3_bin_part\"\npath = \"src/main.rs\"\n",
            );
            write_file(&dir.join("src/lib.rs"), "pub fn greet() -> &'static str { \"hello-from-rlib\" }\n");
            write_file(&dir.join("src/main.rs"), "fn main() { println!(\"{}\", s3_lib_part::greet()); }\n");
        };

        let proj_a = tmp.path().join("pkg-a");
        let proj_b = tmp.path().join("pkg-b");
        create_pkg(&proj_a);
        create_pkg(&proj_b);

        let home = tmp.path().join("forge-home");
        write_trusted_config(
            &home,
            &format!(
                "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n",
                server.endpoint()
            ),
        );
        let creds = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
        ];

        // Build 1 (store A): compiles both lib and bin, uploads ONLY the lib unit manifest to S3.
        let store_a = tmp.path().join("store-a");
        let target_a = tmp.path().join("target-a");
        let out1 = run_build(&home, &store_a, &proj_a, &target_a, &real_cargo, &script, &creds);
        assert!(out1.status.success(), "Build 1 failed:\n{}", combined(&out1));
        assert_eq!(count_lines(&lib_log), 1, "Build 1 must compile library once");
        assert_eq!(count_lines(&bin_log), 1, "Build 1 must compile/link binary once");

        let unit_keys: Vec<String> = server
            .object_keys()
            .into_iter()
            .filter(|k| k.contains("/v2/units/"))
            .collect();
        assert_eq!(
            unit_keys.len(),
            1,
            "S3 must store ONLY the non-link library unit, never the linked binary: {unit_keys:?}"
        );

        // Build 2 (fresh empty store B): library gets an S3 L2 HIT (zero lib rustc!),
        // while the final binary stays local (compiled/linked locally, zero S3 PUTs!).
        server.clear_requests();
        let store_b = tmp.path().join("store-b");
        let target_b = tmp.path().join("target-b");
        let out2 = run_build(&home, &store_b, &proj_b, &target_b, &real_cargo, &script, &creds);
        let text2 = combined(&out2);
        assert!(out2.status.success(), "Build 2 failed:\n{text2}");
        assert_eq!(count_lines(&lib_log), 1, "library must hit S3 L2 without recompiling!\n{text2}");
        assert_eq!(count_lines(&bin_log), 2, "final binary link must stay local and re-link!\n{text2}");
        assert!(
            server.requests().iter().all(|r| r.method != "PUT"),
            "Build 2 must not upload the linked binary to S3, got: {:?}",
            server.requests()
        );
        let run_bin = Command::new(target_b.join("debug/s3_bin_part")).output().unwrap();
        assert!(run_bin.status.success());
        assert_eq!(String::from_utf8_lossy(&run_bin.stdout).trim(), "hello-from-rlib");
    }
}
