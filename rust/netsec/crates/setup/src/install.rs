//! Unpacks the verified ZIP beside the install folder, checks every file against the package's own seal
//! (`runtime_assets.json`), carries over an already downloaded language model, and swaps the new folder in.
//! Any failure before the swap leaves the existing install untouched; a failed swap is rolled back.
use crate::fetch::{local, Failure};
use crate::job::{Job, Stage};
use crate::payload::Payload;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// Written into every folder this setup installs; uninstall and reinstall only ever delete a folder holding it.
pub const MARKER: &str = "netsec-install.json";
const STAGING_MARKER: &str = ".netsec-setup-staging";
pub const UNINSTALLER: &str = "uninstall.exe";
const SEAL: &str = "runtime_assets.json";

/// A previous NetSec found in Apps & features that this setup did not install (the 0.6.x Electron app).
#[derive(Debug, Clone, PartialEq)]
pub struct OldInstall {
    pub name: String,
    pub version: String,
    pub location: PathBuf,
    pub quiet_uninstall: String,
    pub key: String,
}

impl OldInstall {
    /// Where the Electron app kept the downloaded language model.
    pub fn model_dir(&self) -> PathBuf {
        self.location.join("resources").join("runtime").join("artifacts").join("llm")
    }
}

/// The side effects that need Windows (faked in tests).
pub trait Host {
    /// Executables still running from any of these folders.
    fn running(&self, folders: &[PathBuf]) -> Vec<PathBuf>;
    /// Runs the old version's own quiet uninstaller and waits for it.
    fn remove_old(&self, old: &OldInstall, job: &Job) -> Result<(), String>;
}

pub struct Plan {
    pub dir: PathBuf,
    pub old: Option<OldInstall>,
    /// This setup executable, copied in as the uninstaller.
    pub setup_exe: PathBuf,
}

#[derive(Debug, Default)]
pub struct Report {
    /// The language model moved over from the previous install, if any.
    pub model_kept: Option<PathBuf>,
    /// Things that did not work but did not stop the install.
    pub notes: Vec<String>,
}

fn sibling(dir: &Path, suffix: &str) -> PathBuf {
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "NetSec".into());
    dir.with_file_name(format!("{name}.{suffix}"))
}

pub fn is_ours(dir: &Path) -> bool {
    dir.join(MARKER).is_file()
}

fn is_empty_dir(dir: &Path) -> bool {
    fs::read_dir(dir).map(|mut d| d.next().is_none()).unwrap_or(false)
}

/// Why `dir` cannot be the install folder, if it cannot. Setup replaces only a missing or empty folder, an
/// install of its own, or the folder of the old version it is replacing.
pub fn refuse_target(dir: &Path, old: Option<&OldInstall>) -> Option<String> {
    if !dir.is_absolute() || dir.parent().is_none_or(|p| p.parent().is_none()) {
        return Some("Choose a folder inside a drive, such as your user folder, not a drive itself.".into());
    }
    if dir.exists() && !dir.is_dir() {
        return Some(format!("{} is a file. Choose a folder.", dir.display()));
    }
    let same_as_old = old.is_some_and(|o| same_path(&o.location, dir));
    if dir.is_dir() && !is_empty_dir(dir) && !is_ours(dir) && !same_as_old {
        return Some(format!("{} already holds other files. Choose an empty folder or a new one.", dir.display()));
    }
    None
}

pub fn same_path(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| p.to_string_lossy().trim_end_matches(['\\', '/']).replace('/', "\\").to_lowercase();
    norm(a) == norm(b)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Removes a leftover folder from an earlier run, but only one that this setup marked as its own.
fn clear_leftover(dir: &Path, marker: &str) -> Result<(), Failure> {
    if !dir.exists() {
        return Ok(());
    }
    if dir.join(marker).is_file() || is_empty_dir(dir) {
        return fs::remove_dir_all(dir).map_err(local);
    }
    Err(Failure::Stop(format!("{} is in the way and was not made by NetSec Setup. Move or delete it, then press Retry.", dir.display())))
}

/// Unpacks the ZIP into `staging`, hashing every file as it is written. Returns path → (bytes, sha256).
fn unpack(zip: &Path, staging: &Path, payload: &Payload, job: &Job) -> Result<HashMap<String, (u64, String)>, Failure> {
    let damaged = |e: zip::result::ZipError| Failure::Stop(format!("The downloaded package could not be opened: {e}"));
    let mut archive = zip::ZipArchive::new(fs::File::open(zip).map_err(local)?).map_err(damaged)?;
    job.stage(Stage::Unpacking, payload.unpacked_bytes);
    let limit = payload.unpacked_bytes;
    let mut written = 0u64;
    let mut files = HashMap::new();
    let mut buffer = vec![0u8; 1 << 20];
    for index in 0..archive.len() {
        if job.cancelled() {
            return Err(Failure::Cancelled);
        }
        let mut entry = archive.by_index(index).map_err(damaged)?;
        let name = entry.name().to_owned();
        let relative = entry.enclosed_name().ok_or_else(|| Failure::Stop(format!("The package holds an unsafe path: {name}")))?;
        let output = staging.join(&relative);
        if entry.is_dir() {
            fs::create_dir_all(&output).map_err(local)?;
            continue;
        }
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(local)?;
        }
        let mut file = fs::File::create(&output).map_err(local)?;
        let mut hasher = Sha256::new();
        let mut size = 0u64;
        loop {
            if job.cancelled() {
                return Err(Failure::Cancelled);
            }
            let n = entry.read(&mut buffer).map_err(|e| Failure::Stop(format!("Unpacking {name} failed: {e}")))?;
            if n == 0 {
                break;
            }
            size += n as u64;
            written += n as u64;
            if written > limit {
                return Err(Failure::Stop("The package unpacks to more data than it declares.".into()));
            }
            hasher.update(&buffer[..n]);
            file.write_all(&buffer[..n]).map_err(local)?;
            job.progress(|s| s.done = written);
        }
        file.flush().map_err(local)?;
        files.insert(name.replace('\\', "/"), (size, hex(&hasher.finalize())));
    }
    Ok(files)
}

/// The language model the package expects: `artifacts/llm/model.json` → (file name, size).
fn expected_model(staging: &Path) -> Option<(String, u64)> {
    let bytes = fs::read(staging.join("artifacts").join("llm").join("model.json")).ok()?;
    let model: Value = serde_json::from_slice(&bytes).ok()?;
    let file = model["file"].as_str().filter(|f| f.ends_with(".gguf") && !f.contains(['/', '\\', ':']) && *f != "..")?;
    Some((file.to_owned(), model["bytes"].as_u64()?))
}

fn is_language_model(path: &str) -> bool {
    path.starts_with("artifacts/llm/") && path.ends_with(".gguf") && path.matches('/').count() == 2
}

/// Every unpacked file must be in the package's seal with the same size and digest, and every sealed file except
/// the optional language model must be present.
fn check(staging: &Path, files: &HashMap<String, (u64, String)>, job: &Job) -> Result<(), Failure> {
    job.stage(Stage::Checking, files.len() as u64);
    let bad = |what: String| Failure::Stop(format!("The downloaded package is damaged ({what}). Press Retry to download it again."));
    let seal: Value = fs::read(staging.join(SEAL)).ok().and_then(|b| serde_json::from_slice(&b).ok()).ok_or_else(|| bad(format!("{SEAL} is missing or invalid")))?;
    let entries = seal["files"].as_array().ok_or_else(|| bad(format!("{SEAL} lists no files")))?;
    let mut sealed = HashMap::new();
    for entry in entries {
        let path = entry["path"].as_str().ok_or_else(|| bad("a sealed path is missing".into()))?;
        let bytes = entry["bytes"].as_u64().ok_or_else(|| bad(format!("{path} has no size")))?;
        let sha = entry["sha256"].as_str().ok_or_else(|| bad(format!("{path} has no digest")))?;
        sealed.insert(path.to_owned(), (bytes, sha.to_owned()));
    }
    for (done, (path, (bytes, sha))) in files.iter().enumerate() {
        job.progress(|s| s.done = done as u64 + 1);
        if path == SEAL {
            continue;
        }
        match sealed.get(path) {
            Some((b, s)) if b == bytes && s == sha => {}
            Some(_) => return Err(bad(format!("{path} differs from the seal"))),
            None => return Err(bad(format!("{path} is not in the seal"))),
        }
    }
    if let Some(missing) = sealed.keys().find(|p| !files.contains_key(*p) && !is_language_model(p)) {
        return Err(bad(format!("{missing} is missing")));
    }
    Ok(())
}

/// Installs the verified ZIP into `plan.dir`.
pub fn install(payload: &Payload, zip: &Path, plan: &Plan, host: &dyn Host, job: &Job) -> Result<Report, Failure> {
    let dir = &plan.dir;
    if let Some(reason) = refuse_target(dir, plan.old.as_ref()) {
        return Err(Failure::Stop(reason));
    }
    let mut watched = vec![dir.clone()];
    if let Some(old) = &plan.old {
        watched.push(old.location.clone());
    }
    ensure_closed(host, &watched)?;
    let staging = sibling(dir, "installing");
    let previous = sibling(dir, "previous");
    clear_leftover(&staging, STAGING_MARKER)?;
    clear_leftover(&previous, MARKER)?;
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent).map_err(local)?;
    }
    fs::create_dir_all(&staging).map_err(local)?;
    fs::write(staging.join(STAGING_MARKER), b"").map_err(local)?;
    let result = (|| {
        let files = unpack(zip, &staging, payload, job)?;
        check(&staging, &files, job)?;
        fs::copy(&plan.setup_exe, staging.join(UNINSTALLER)).map_err(local)?;
        let marker = json!({"app":"NetSec","version":payload.app_version,"tag":payload.tag,"installed_by":"NetSec-Setup"});
        fs::write(staging.join(MARKER), marker.to_string()).map_err(local)?;
        Ok(())
    })();
    if let Err(failure) = result {
        let _ = fs::remove_dir_all(&staging);
        return Err(failure);
    }
    let mut report = Report::default();
    job.stage(Stage::Replacing, 0);
    ensure_closed(host, &watched)?;
    // Keep the 2.5 GB language model already downloaded by the previous version.
    let mut moved: Option<(PathBuf, PathBuf)> = None;
    if let Some((file, bytes)) = expected_model(&staging) {
        let mut candidates = vec![dir.join("artifacts").join("llm").join(&file)];
        if let Some(old) = &plan.old {
            candidates.push(old.model_dir().join(&file));
        }
        let destination = staging.join("artifacts").join("llm").join(&file);
        if let Some(found) = candidates.into_iter().find(|c| fs::metadata(c).map(|m| m.is_file() && m.len() == bytes).unwrap_or(false)) {
            if fs::rename(&found, &destination).is_ok() {
                report.model_kept = Some(destination.clone());
                moved = Some((found, destination));
            }
        }
    }
    let put_back = |moved: &Option<(PathBuf, PathBuf)>| {
        if let Some((from, to)) = moved {
            let _ = fs::rename(to, from);
        }
    };
    if let Some(old) = &plan.old {
        job.progress(|s| s.note = format!("Removing {} {}…", old.name, old.version));
        if let Err(problem) = host.remove_old(old, job) {
            report.notes.push(format!("The previous version could not be removed automatically ({problem}). Remove it in Settings → Apps."));
        }
        job.progress(|s| s.note.clear());
    }
    // The swap: current → .previous, staging → current, then delete .previous.
    let had_current = dir.exists();
    if had_current {
        if let Err(error) = fs::rename(dir, &previous) {
            put_back(&moved);
            let _ = fs::remove_dir_all(&staging);
            return Err(if error.kind() == std::io::ErrorKind::PermissionDenied || error.raw_os_error() == Some(32) {
                Failure::Stop("NetSec or a file inside its folder is still open. Close it, then press Retry.".into())
            } else {
                local(error)
            });
        }
    }
    if let Err(error) = fs::rename(&staging, dir) {
        if had_current {
            let _ = fs::rename(&previous, dir);
        }
        put_back(&moved);
        let _ = fs::remove_dir_all(&staging);
        return Err(local(error));
    }
    let _ = fs::remove_file(dir.join(STAGING_MARKER));
    if had_current && fs::remove_dir_all(&previous).is_err() {
        report.notes.push(format!("The old folder {} could not be deleted completely; you can delete it yourself.", previous.display()));
    }
    if let Some(kept) = &report.model_kept {
        report.model_kept = Some(dir.join(kept.strip_prefix(&staging).unwrap_or(kept)));
    }
    Ok(report)
}

fn ensure_closed(host: &dyn Host, folders: &[PathBuf]) -> Result<(), Failure> {
    let running = host.running(folders);
    if running.is_empty() {
        return Ok(());
    }
    let names: Vec<String> = running.iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).collect();
    Err(Failure::Stop(format!("{} is still running. Close NetSec, then press Retry.", names.join(", "))))
}

/// Removes an install made by this setup. Refuses any folder without the setup's marker.
pub fn uninstall_folder(dir: &Path, host: &dyn Host, job: &Job) -> Result<(), Failure> {
    if !is_ours(dir) {
        return Err(Failure::Stop(format!("{} was not installed by NetSec Setup, so it is left alone.", dir.display())));
    }
    ensure_closed(host, &[dir.to_path_buf()])?;
    job.stage(Stage::Removing, 0);
    let removing = sibling(dir, "removing");
    clear_leftover(&removing, MARKER)?;
    fs::rename(dir, &removing).map_err(|e| {
        if e.kind() == std::io::ErrorKind::PermissionDenied || e.raw_os_error() == Some(32) {
            Failure::Stop("A file inside the NetSec folder is still open. Close NetSec, then press Retry.".into())
        } else {
            local(e)
        }
    })?;
    fs::remove_dir_all(&removing).map_err(local)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::payload::sample;
    use std::cell::RefCell;

    struct Fake {
        running: Vec<PathBuf>,
        removed: RefCell<Vec<String>>,
    }
    impl Host for Fake {
        fn running(&self, _: &[PathBuf]) -> Vec<PathBuf> {
            self.running.clone()
        }
        fn remove_old(&self, old: &OldInstall, _: &Job) -> Result<(), String> {
            self.removed.borrow_mut().push(old.key.clone());
            // The NSIS uninstaller deletes its own folder.
            let _ = fs::remove_dir_all(&old.location);
            Ok(())
        }
    }
    fn host() -> Fake {
        Fake { running: Vec::new(), removed: RefCell::new(Vec::new()) }
    }

    fn sha(bytes: &[u8]) -> String {
        hex(&Sha256::digest(bytes))
    }

    /// A package ZIP like the release's: bin/NetSec.exe, model.json naming a 5-byte model, and the seal.
    fn package(extra: Option<(&str, &[u8])>, tamper: bool) -> (Payload, tempfile::TempDir, PathBuf) {
        let model = br#"{"file":"m.gguf","bytes":5}"#.to_vec();
        let mut files: Vec<(String, Vec<u8>)> = vec![("bin/NetSec.exe".into(), b"exe".to_vec()), ("artifacts/llm/model.json".into(), model)];
        let mut seal: Vec<Value> = files.iter().map(|(p, b)| json!({"path":p,"bytes":b.len(),"sha256":sha(b),"verification":"startup"})).collect();
        seal.push(json!({"path":"artifacts/llm/m.gguf","bytes":5,"sha256":sha(b"model"),"verification":"background"}));
        if tamper {
            files[0].1 = b"EXE".to_vec();
        }
        if let Some((p, b)) = extra {
            files.push((p.into(), b.to_vec()));
        }
        files.push((SEAL.into(), json!({"version":1,"files":seal}).to_string().into_bytes()));
        let dir = tempfile::tempdir().unwrap();
        let zip_path = dir.path().join("p.zip");
        let mut writer = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
        let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, bytes) in &files {
            writer.start_file(name.as_str(), options).unwrap();
            writer.write_all(bytes).unwrap();
        }
        writer.finish().unwrap();
        let zipped = fs::read(&zip_path).unwrap();
        let (mut payload, _) = sample(&[("NetSec-0.7.0-x64.zip.001", &zipped)]);
        payload.unpacked_bytes = files.iter().map(|(_, b)| b.len() as u64).sum();
        (payload, dir, zip_path)
    }

    fn plan(root: &Path, old: Option<OldInstall>) -> Plan {
        let setup_exe = root.join("setup.exe");
        fs::write(&setup_exe, b"setup").unwrap();
        Plan { dir: root.join("Programs").join("NetSec"), old, setup_exe }
    }

    #[test]
    fn fresh_install_writes_marker_and_uninstaller() {
        let (payload, _keep, zip) = package(None, false);
        let root = tempfile::tempdir().unwrap();
        let plan = plan(root.path(), None);
        let report = install(&payload, &zip, &plan, &host(), &Job::detached()).unwrap();
        assert_eq!(fs::read(plan.dir.join("bin/NetSec.exe")).unwrap(), b"exe");
        assert!(is_ours(&plan.dir) && plan.dir.join(UNINSTALLER).is_file());
        assert!(!plan.dir.join(STAGING_MARKER).exists());
        assert!(report.model_kept.is_none() && report.notes.is_empty());
        assert!(!sibling(&plan.dir, "installing").exists() && !sibling(&plan.dir, "previous").exists());
    }

    #[test]
    fn reinstall_keeps_the_downloaded_model_and_replaces_files() {
        let (payload, _keep, zip) = package(None, false);
        let root = tempfile::tempdir().unwrap();
        let plan = plan(root.path(), None);
        install(&payload, &zip, &plan, &host(), &Job::detached()).unwrap();
        fs::write(plan.dir.join("artifacts/llm/m.gguf"), b"model").unwrap();
        fs::write(plan.dir.join("bin/stale.dll"), b"old").unwrap();
        let report = install(&payload, &zip, &plan, &host(), &Job::detached()).unwrap();
        assert_eq!(fs::read(plan.dir.join("artifacts/llm/m.gguf")).unwrap(), b"model");
        assert_eq!(report.model_kept, Some(plan.dir.join("artifacts").join("llm").join("m.gguf")));
        assert!(!plan.dir.join("bin/stale.dll").exists(), "files of the old version do not survive");
    }

    #[test]
    fn replaces_the_electron_version_and_takes_its_model() {
        let (payload, _keep, zip) = package(None, false);
        let root = tempfile::tempdir().unwrap();
        let location = root.path().join("Programs").join("NetSec");
        let model_dir = location.join("resources/runtime/artifacts/llm");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("m.gguf"), b"model").unwrap();
        fs::write(location.join("NetSec.exe"), b"electron").unwrap();
        let old = OldInstall { name: "NetSec".into(), version: "0.6.2".into(), location: location.clone(), quiet_uninstall: String::new(), key: "guid".into() };
        let plan = plan(root.path(), Some(old));
        let fake = host();
        let report = install(&payload, &zip, &plan, &fake, &Job::detached()).unwrap();
        assert_eq!(fake.removed.borrow().as_slice(), ["guid".to_string()]);
        assert_eq!(fs::read(plan.dir.join("artifacts/llm/m.gguf")).unwrap(), b"model");
        assert!(report.model_kept.is_some());
        assert!(!plan.dir.join("NetSec.exe").exists());
    }

    #[test]
    fn a_tampered_file_fails_and_leaves_the_current_install() {
        let (good, _a, good_zip) = package(None, false);
        let root = tempfile::tempdir().unwrap();
        let plan = plan(root.path(), None);
        install(&good, &good_zip, &plan, &host(), &Job::detached()).unwrap();
        let (bad, _b, bad_zip) = package(None, true);
        match install(&bad, &bad_zip, &plan, &host(), &Job::detached()) {
            Err(Failure::Stop(m)) => assert!(m.contains("bin/NetSec.exe"), "{m}"),
            other => panic!("{other:?}"),
        }
        assert_eq!(fs::read(plan.dir.join("bin/NetSec.exe")).unwrap(), b"exe");
        assert!(!sibling(&plan.dir, "installing").exists());
    }

    #[test]
    fn an_unsealed_extra_file_fails() {
        let (payload, _keep, zip) = package(Some(("bin/extra.dll", b"x")), false);
        let root = tempfile::tempdir().unwrap();
        assert!(matches!(install(&payload, &zip, &plan(root.path(), None), &host(), &Job::detached()), Err(Failure::Stop(m)) if m.contains("extra.dll")));
    }

    #[test]
    fn running_app_blocks_the_install() {
        let (payload, _keep, zip) = package(None, false);
        let root = tempfile::tempdir().unwrap();
        let fake = Fake { running: vec![PathBuf::from(r"C:\x\NetSec.exe")], removed: RefCell::new(Vec::new()) };
        assert!(matches!(install(&payload, &zip, &plan(root.path(), None), &fake, &Job::detached()), Err(Failure::Stop(m)) if m.contains("still running")));
    }

    #[test]
    fn refuses_folders_it_does_not_own() {
        let root = tempfile::tempdir().unwrap();
        let busy = root.path().join("Documents");
        fs::create_dir_all(&busy).unwrap();
        fs::write(busy.join("thesis.docx"), b"x").unwrap();
        assert!(refuse_target(&busy, None).is_some());
        assert!(refuse_target(&root.path().join("New"), None).is_none());
        assert!(refuse_target(Path::new(r"C:\"), None).is_some());
        assert!(refuse_target(Path::new("relative"), None).is_some());
        assert!(matches!(uninstall_folder(&busy, &host(), &Job::detached()), Err(Failure::Stop(_))));
        assert!(busy.join("thesis.docx").exists());
    }

    #[test]
    fn uninstall_removes_only_its_own_folder() {
        let (payload, _keep, zip) = package(None, false);
        let root = tempfile::tempdir().unwrap();
        let plan = plan(root.path(), None);
        install(&payload, &zip, &plan, &host(), &Job::detached()).unwrap();
        uninstall_folder(&plan.dir, &host(), &Job::detached()).unwrap();
        assert!(!plan.dir.exists() && !sibling(&plan.dir, "removing").exists());
        assert!(root.path().join("setup.exe").exists());
    }
}
