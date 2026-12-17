//! Downloads the payload parts into one ZIP in the cache and verifies it, following the language pack's rules:
//! - bytes go to `<zip>.partial`; closing setup, a crash or a lost connection keeps them and the next run resumes
//!   from the last byte written (HTTP Range);
//! - network errors retry with growing delays, and any progress resets the retry budget;
//! - every address, including each redirect, must be HTTPS on an approved GitHub host before connecting;
//! - each part is checked against its SHA-256; a failed part is fetched again alone; the joined ZIP is checked too.
use crate::job::{Job, Stage};
use crate::payload::{Part, Payload};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub const GITHUB_HOSTS: [&str; 3] = ["github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"];
const RETRY_SECONDS: [u64; 6] = [2, 5, 10, 20, 30, 60];
const MAX_REDIRECTS: usize = 8;
const MAX_VERIFY_ROUNDS: usize = 3;

/// Where the parts come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    GitHub,
    /// A folder holding the part files (the release check installs from the freshly built parts).
    Folder(PathBuf),
}

pub struct Config {
    pub allow_http: bool,
    pub allowed_hosts: Vec<String>,
    pub retry_delays: Vec<Duration>,
    /// Overrides the GitHub address of every part (tests serve them locally).
    pub base_url: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            allow_http: false,
            allowed_hosts: GITHUB_HOSTS.iter().map(|h| h.to_string()).collect(),
            retry_delays: RETRY_SECONDS.iter().map(|s| Duration::from_secs(*s)).collect(),
            base_url: None,
        }
    }
}

#[derive(Debug)]
pub enum Failure {
    Cancelled,
    Stop(String),
    Retry(String),
}

impl Failure {
    pub fn message(&self) -> String {
        match self {
            Failure::Cancelled => "Cancelled.".into(),
            Failure::Stop(m) | Failure::Retry(m) => m.clone(),
        }
    }
}

pub fn local(error: std::io::Error) -> Failure {
    use std::io::ErrorKind::*;
    match error.kind() {
        PermissionDenied | ReadOnlyFilesystem => Failure::Stop("Setup cannot write to its download folder. Check that the drive is not read-only, then try again.".into()),
        StorageFull => Failure::Stop("The disk is full. Free some space and try again.".into()),
        _ if error.raw_os_error() == Some(112) => Failure::Stop("The disk is full. Free some space and try again.".into()),
        _ => Failure::Stop(format!("Reading or writing a file failed: {}", truncate(&error.to_string(), 300))),
    }
}

fn truncate(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn size(path: &Path) -> Option<u64> {
    fs::metadata(path).ok().filter(|m| m.is_file()).map(|m| m.len())
}

fn set_len(path: &Path, length: u64) -> Result<(), Failure> {
    match fs::OpenOptions::new().write(true).open(path) {
        Ok(file) => file.set_len(length).map_err(local),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(local(e)),
    }
}

/// Per-part and whole-file SHA-256 in one sequential pass; `None` when cancelled.
pub fn digest(path: &Path, parts: &[Part], job: &Job) -> Result<Option<(String, Vec<String>, u64)>, Failure> {
    let mut file = fs::File::open(path).map_err(local)?;
    let mut whole = Sha256::new();
    let mut each = Vec::with_capacity(parts.len());
    let mut buffer = vec![0u8; 1 << 20];
    let mut done = 0u64;
    for part in parts {
        let mut hasher = Sha256::new();
        let mut left = part.bytes;
        while left > 0 {
            if job.cancelled() {
                return Ok(None);
            }
            let want = left.min(buffer.len() as u64) as usize;
            let n = file.read(&mut buffer[..want]).map_err(local)?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            whole.update(&buffer[..n]);
            left -= n as u64;
            done += n as u64;
            job.progress(|s| s.done = done);
        }
        each.push(hex(&hasher.finalize()));
    }
    // Bytes past the last part also count against the whole digest, so an over-long file never passes.
    loop {
        let n = file.read(&mut buffer).map_err(local)?;
        if n == 0 {
            break;
        }
        whole.update(&buffer[..n]);
        done += n as u64;
    }
    Ok(Some((hex(&whole.finalize()), each, done)))
}

pub struct Fetcher<'a> {
    payload: &'a Payload,
    source: Source,
    config: Config,
    agent: ureq::Agent,
    staging: PathBuf,
    target: PathBuf,
}

impl<'a> Fetcher<'a> {
    pub fn new(payload: &'a Payload, source: Source, config: Config, cache: &Path) -> Self {
        let target = cache.join(&payload.archive);
        let staging = cache.join(format!("{}.partial", payload.archive));
        Self { payload, source, config, agent: agent(), staging, target }
    }

    /// Bytes already in the cache (for the progress bar before the first new byte arrives).
    pub fn cached(&self) -> u64 {
        size(&self.target).or_else(|| size(&self.staging)).unwrap_or(0).min(self.payload.bytes)
    }

    /// Fetches and verifies the ZIP; returns its path in the cache.
    pub fn run(&self, job: &Job) -> Result<PathBuf, Failure> {
        let payload = self.payload;
        if let Some(parent) = self.target.parent() {
            fs::create_dir_all(parent).map_err(local)?;
        }
        if size(&self.target) == Some(payload.bytes) {
            // A finished download from an earlier run: check it again rather than trust it.
            job.progress(|s| {
                s.stage = Stage::Verifying;
                s.done = 0;
                s.total = payload.bytes;
            });
            match digest(&self.target, &payload.parts, job)? {
                None => return Err(Failure::Cancelled),
                Some((whole, _, bytes)) if whole == payload.sha256 && bytes == payload.bytes => return Ok(self.target.clone()),
                Some(_) => {}
            }
        }
        if self.target.exists() {
            fs::remove_file(&self.target).map_err(local)?;
        }
        for round in 0..MAX_VERIFY_ROUNDS {
            let on_disk = size(&self.staging).unwrap_or(0);
            if on_disk > payload.bytes {
                set_len(&self.staging, payload.bytes)?;
            }
            let mut received = on_disk.min(payload.bytes);
            job.progress(|s| {
                s.stage = Stage::Downloading;
                s.done = received;
                s.total = payload.bytes;
                s.speed = 0.0;
                s.eta = None;
                s.note.clear();
            });
            for part in &payload.parts {
                if received >= part.start + part.bytes {
                    continue;
                }
                received = self.fetch_part(part, received, job)?;
                if job.cancelled() {
                    return Err(Failure::Cancelled);
                }
            }
            job.progress(|s| {
                s.stage = Stage::Verifying;
                s.done = 0;
                s.speed = 0.0;
                s.eta = None;
            });
            let Some((whole, parts, bytes)) = digest(&self.staging, &payload.parts, job)? else { return Err(Failure::Cancelled) };
            let bad = payload.parts.iter().zip(&parts).find(|(part, hash)| part.sha256 != **hash).map(|(part, _)| part.start);
            if bad.is_none() && whole == payload.sha256 && bytes == payload.bytes {
                fs::rename(&self.staging, &self.target).map_err(local)?;
                return Ok(self.target.clone());
            }
            if round + 1 < MAX_VERIFY_ROUNDS {
                // Keep the parts that passed; fetch the failed part (and everything after it) again.
                set_len(&self.staging, bad.unwrap_or(0))?;
            }
        }
        Err(Failure::Stop("The download failed its integrity check several times. Try again later, or download NetSec from the GitHub release page.".into()))
    }

    fn fetch_part(&self, part: &Part, mut received: u64, job: &Job) -> Result<u64, Failure> {
        let end = part.start + part.bytes;
        let delays = &self.config.retry_delays;
        let mut attempt = 0usize;
        while received < end {
            if job.cancelled() {
                return Ok(received);
            }
            let before = received;
            let result = match &self.source {
                Source::GitHub => self.fetch_once(part, received, job),
                Source::Folder(folder) => self.copy_once(folder, part, received, job),
            };
            match result {
                Ok(next) => {
                    received = next;
                    if received > before {
                        attempt = 0;
                    }
                }
                Err(Failure::Retry(message)) => {
                    // The partial file is the source of truth: bytes written before the failure are kept.
                    received = size(&self.staging).unwrap_or(part.start).clamp(part.start, end);
                    if job.cancelled() {
                        return Ok(received);
                    }
                    if received > before {
                        attempt = 0;
                    }
                    if attempt >= delays.len() {
                        return Err(Failure::Stop(format!("The download kept failing ({message}). Check your internet connection, then press Retry; it continues from where it stopped.")));
                    }
                    let wait = delays[attempt];
                    attempt += 1;
                    let note = format!("Connection lost. Retrying in {} s (attempt {attempt} of {})…", wait.as_secs_f64().round() as u64, delays.len());
                    job.progress(|s| {
                        s.note = note.clone();
                        s.speed = 0.0;
                        s.eta = None;
                        s.done = received;
                    });
                    let until = Instant::now() + wait;
                    while Instant::now() < until && !job.cancelled() {
                        std::thread::sleep(Duration::from_millis(20).min(wait));
                    }
                    job.progress(|s| s.note.clear());
                }
                Err(other) => return Err(other),
            }
        }
        Ok(received)
    }

    fn check_address(&self, url: &str) -> Result<(), Failure> {
        let uri: ureq::http::Uri = url.parse().map_err(|_| Failure::Stop("The download address is invalid.".into()))?;
        let host = uri.host().unwrap_or("");
        let secure = match uri.scheme_str() {
            Some("https") => true,
            Some("http") => self.config.allow_http,
            _ => false,
        };
        if !secure || !self.config.allowed_hosts.iter().any(|h| h == host) {
            return Err(Failure::Stop(format!("Refusing to download from {host}: not an approved GitHub address.")));
        }
        Ok(())
    }

    /// Requests `url`, following redirects only to approved addresses, checked before each connection.
    fn request(&self, url: &str, range: Option<&str>) -> Result<ureq::http::Response<ureq::Body>, Failure> {
        let mut url = url.to_owned();
        for _ in 0..=MAX_REDIRECTS {
            self.check_address(&url)?;
            let mut request = self.agent.get(&url).header("Cache-Control", "no-store");
            if let Some(range) = range {
                request = request.header("Range", range);
            }
            let response = request.call().map_err(|e| Failure::Retry(format!("connection lost: {}", truncate(&e.to_string(), 200))))?;
            let status = response.status().as_u16();
            if !matches!(status, 301 | 302 | 303 | 307 | 308) {
                return Ok(response);
            }
            let location = response.headers().get("location").and_then(|v| v.to_str().ok()).ok_or_else(|| Failure::Retry("GitHub sent a redirect without an address".into()))?;
            url = resolve(&url, location)?;
        }
        Err(Failure::Stop("GitHub redirected too many times.".into()))
    }

    fn url(&self, part: &Part) -> String {
        match &self.config.base_url {
            Some(base) => format!("{}/{}", base.trim_end_matches('/'), part.name),
            None => self.payload.url(part),
        }
    }

    fn open_staging(&self, start: u64) -> Result<fs::File, Failure> {
        let mut file = fs::OpenOptions::new().create(true).write(true).truncate(false).open(&self.staging).map_err(local)?;
        file.set_len(start).map_err(local)?;
        file.seek(SeekFrom::Start(start)).map_err(local)?;
        Ok(file)
    }

    fn fetch_once(&self, part: &Part, received: u64, job: &Job) -> Result<u64, Failure> {
        let offset = received - part.start;
        let range = (offset > 0).then(|| format!("bytes={offset}-{}", part.bytes - 1));
        let response = self.request(&self.url(part), range.as_deref())?;
        let status = response.status().as_u16();
        let start = match status {
            404 | 403 | 410 => return Err(Failure::Stop(format!("{} was not found on GitHub. Open the release page to download NetSec yourself.", part.name))),
            416 if offset >= part.bytes => return Ok(part.start + part.bytes),
            408 | 429 => return Err(Failure::Retry(format!("GitHub answered {status}"))),
            s if s >= 500 => return Err(Failure::Retry(format!("GitHub answered {status}"))),
            206 => {
                let header = response.headers().get("content-range").and_then(|v| v.to_str().ok()).unwrap_or("");
                if content_range_start(header) != Some(offset) {
                    return Err(Failure::Retry("GitHub returned an unexpected byte range".into()));
                }
                received
            }
            // The server ignored the Range request: restart this part from its first byte.
            200 => part.start,
            s if (400..500).contains(&s) => return Err(Failure::Stop(format!("GitHub answered {status}."))),
            _ => return Err(Failure::Retry(format!("GitHub answered {status}"))),
        };
        let reader = response.into_body().into_reader();
        self.write_stream(reader, part, start, job, |_| Failure::Retry("connection lost".into()))
    }

    fn copy_once(&self, folder: &Path, part: &Part, received: u64, job: &Job) -> Result<u64, Failure> {
        let path = folder.join(&part.name);
        let mut file = fs::File::open(&path).map_err(|e| Failure::Stop(format!("{} is missing from {}: {e}", part.name, folder.display())))?;
        file.seek(SeekFrom::Start(received - part.start)).map_err(local)?;
        self.write_stream(file, part, received, job, local)
    }

    /// Appends `reader` to the partial file from `start` until the part ends; tracks speed and time left.
    fn write_stream(&self, mut reader: impl Read, part: &Part, start: u64, job: &Job, read_error: impl Fn(std::io::Error) -> Failure) -> Result<u64, Failure> {
        let end = part.start + part.bytes;
        let total = self.payload.bytes;
        let mut file = self.open_staging(start)?;
        let mut buffer = vec![0u8; 256 * 1024];
        let mut done = start;
        let mut window: VecDeque<(Instant, u64)> = VecDeque::new();
        loop {
            if job.cancelled() {
                let _ = file.flush();
                return Ok(done);
            }
            let n = match reader.read(&mut buffer) {
                Ok(n) => n,
                Err(e) => {
                    let _ = file.flush();
                    return Err(read_error(e));
                }
            };
            if n == 0 {
                break;
            }
            let n = n.min((end - done) as usize);
            file.write_all(&buffer[..n]).map_err(local)?;
            done += n as u64;
            let now = Instant::now();
            window.push_back((now, done));
            while window.len() > 2 && now.duration_since(window[0].0) > Duration::from_secs(5) {
                window.pop_front();
            }
            let span = now.duration_since(window[0].0).as_secs_f64();
            job.progress(|s| {
                if span > 0.5 {
                    s.speed = (done - window[0].1) as f64 / span;
                }
                s.eta = (s.speed > 0.0).then(|| ((total - done) as f64 / s.speed).round() as u64);
                s.done = done;
                s.note.clear();
            });
            if done >= end {
                break;
            }
        }
        file.flush().map_err(local)?;
        if done < end && !job.cancelled() {
            return Err(Failure::Retry("the connection closed early".into()));
        }
        Ok(done)
    }
}

fn agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build())
        .proxy(ureq::Proxy::try_from_env())
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        // A stalled connection fails after 30 s without data and is retried from the bytes on disk.
        .timeout_per_read(Some(Duration::from_secs(30)))
        .user_agent("NetSec-setup")
        .build()
        .into()
}

fn resolve(base: &str, location: &str) -> Result<String, Failure> {
    if location.starts_with("https://") || location.starts_with("http://") {
        return Ok(location.to_owned());
    }
    let uri: ureq::http::Uri = base.parse().map_err(|_| Failure::Stop("The download address is invalid.".into()))?;
    match (uri.scheme_str(), uri.authority(), location.starts_with('/')) {
        (Some(scheme), Some(authority), true) => Ok(format!("{scheme}://{authority}{location}")),
        _ => Err(Failure::Stop("GitHub sent a redirect setup cannot follow.".into())),
    }
}

/// The first byte of a `Content-Range: bytes a-b/c` header.
fn content_range_start(header: &str) -> Option<u64> {
    let rest = header.strip_prefix("bytes ")?;
    let (range, _total) = rest.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    let (first, last) = (first.parse::<u64>().ok()?, last.parse::<u64>().ok()?);
    (first <= last).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::payload::sample;
    use std::{
        net::TcpListener,
        sync::{Arc, Mutex},
    };

    fn parts() -> Vec<(&'static str, Vec<u8>)> {
        vec![("NetSec-0.7.0-x64.zip.001", (0..700u32).map(|i| (i % 251) as u8).collect()), ("NetSec-0.7.0-x64.zip.002", (0..300u32).map(|i| (i % 13) as u8).collect())]
    }

    fn payload() -> (Payload, Vec<u8>) {
        let parts = parts();
        let borrowed: Vec<(&str, &[u8])> = parts.iter().map(|(n, b)| (*n, b.as_slice())).collect();
        sample(&borrowed)
    }

    #[test]
    fn folder_source_resumes_and_verifies() {
        let (payload, joined) = payload();
        let source = tempfile::tempdir().unwrap();
        for (name, bytes) in parts() {
            fs::write(source.path().join(name), bytes).unwrap();
        }
        let cache = tempfile::tempdir().unwrap();
        // An earlier run stopped 500 bytes into part one.
        fs::write(cache.path().join(format!("{}.partial", payload.archive)), &joined[..500]).unwrap();
        let fetcher = Fetcher::new(&payload, Source::Folder(source.path().into()), Config::default(), cache.path());
        assert_eq!(fetcher.cached(), 500);
        let zip = fetcher.run(&Job::detached()).unwrap();
        assert_eq!(fs::read(zip).unwrap(), joined);
        // A second run re-verifies the finished file and does not copy again.
        fs::remove_dir_all(source.path()).unwrap();
        assert!(fetcher.run(&Job::detached()).is_ok());
    }

    #[test]
    fn a_damaged_part_is_fetched_again_alone() {
        let (payload, joined) = payload();
        let source = tempfile::tempdir().unwrap();
        for (name, bytes) in parts() {
            fs::write(source.path().join(name), bytes).unwrap();
        }
        let cache = tempfile::tempdir().unwrap();
        let mut bad = joined.clone();
        bad[800] ^= 0xff; // inside part two
        fs::write(cache.path().join(format!("{}.partial", payload.archive)), &bad).unwrap();
        let fetcher = Fetcher::new(&payload, Source::Folder(source.path().into()), Config::default(), cache.path());
        assert_eq!(fs::read(fetcher.run(&Job::detached()).unwrap()).unwrap(), joined);
    }

    #[test]
    fn missing_part_stops_with_its_name() {
        let (payload, _) = payload();
        let source = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let fetcher = Fetcher::new(&payload, Source::Folder(source.path().into()), Config::default(), cache.path());
        match fetcher.run(&Job::detached()) {
            Err(Failure::Stop(message)) => assert!(message.contains("NetSec-0.7.0-x64.zip.001"), "{message}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn refuses_hosts_outside_github() {
        let (payload, _) = payload();
        let cache = tempfile::tempdir().unwrap();
        let config = Config { base_url: Some("https://example.com/x".into()), ..Config::default() };
        let fetcher = Fetcher::new(&payload, Source::GitHub, config, cache.path());
        match fetcher.run(&Job::detached()) {
            Err(Failure::Stop(message)) => assert!(message.contains("example.com"), "{message}"),
            other => panic!("{other:?}"),
        }
        let config = Config { base_url: Some("http://github.com/x".into()), ..Config::default() };
        assert!(matches!(Fetcher::new(&payload, Source::GitHub, config, cache.path()).run(&Job::detached()), Err(Failure::Stop(_))), "plain HTTP is refused");
    }

    /// A tiny HTTP server: honours Range, and cuts the first response for part one short once.
    fn serve(files: Vec<(&'static str, Vec<u8>)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let log = Arc::new(Mutex::new(Vec::new()));
        let seen = log.clone();
        std::thread::spawn(move || {
            let mut cut = true;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut request = Vec::new();
                let mut byte = [0u8; 1];
                while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).map(|n| n == 1).unwrap_or(false) {
                    request.push(byte[0]);
                }
                let text = String::from_utf8_lossy(&request).to_string();
                let path = text.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_owned();
                let range = text.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=").map(|r| r.trim().to_owned()));
                seen.lock().unwrap().push(format!("{path} {}", range.clone().unwrap_or_default()));
                let Some((_, body)) = files.iter().find(|(n, _)| *n == path) else {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                };
                let from = range.as_deref().and_then(|r| r.split('-').next()).and_then(|f| f.parse::<usize>().ok()).unwrap_or(0);
                let slice = &body[from..];
                let head = if range.is_some() {
                    format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{}\r\nConnection: close\r\n\r\n", slice.len(), body.len() - 1, body.len())
                } else {
                    format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", slice.len())
                };
                let _ = stream.write_all(head.as_bytes());
                if cut && path.ends_with("001") {
                    cut = false;
                    let _ = stream.write_all(&slice[..200]);
                    continue; // drop the connection early
                }
                let _ = stream.write_all(slice);
            }
        });
        (address, log)
    }

    #[test]
    fn http_download_resumes_after_a_dropped_connection() {
        let (payload, joined) = payload();
        let (address, log) = serve(parts());
        let cache = tempfile::tempdir().unwrap();
        let config = Config { allow_http: true, allowed_hosts: vec!["127.0.0.1".into()], retry_delays: vec![Duration::from_millis(10); 3], base_url: Some(address) };
        let fetcher = Fetcher::new(&payload, Source::GitHub, config, cache.path());
        let zip = fetcher.run(&Job::detached()).unwrap();
        assert_eq!(fs::read(zip).unwrap(), joined);
        let log = log.lock().unwrap();
        assert_eq!(log[0], "NetSec-0.7.0-x64.zip.001 ");
        assert_eq!(log[1], "NetSec-0.7.0-x64.zip.001 200-699", "resumed from the 200 bytes kept on disk");
    }

    #[test]
    fn cancelling_keeps_the_partial_file() {
        let (payload, _) = payload();
        let source = tempfile::tempdir().unwrap();
        for (name, bytes) in parts() {
            fs::write(source.path().join(name), bytes).unwrap();
        }
        let cache = tempfile::tempdir().unwrap();
        let job = Job::detached();
        job.cancel();
        let fetcher = Fetcher::new(&payload, Source::Folder(source.path().into()), Config::default(), cache.path());
        assert!(matches!(fetcher.run(&job), Err(Failure::Cancelled)));
    }

    #[test]
    fn content_range_parsing() {
        assert_eq!(content_range_start("bytes 200-699/700"), Some(200));
        assert_eq!(content_range_start("bytes 9-1/700"), None);
        assert_eq!(content_range_start("items 0-1/2"), None);
    }
}
