//! Where NetSec keeps its runtime files and its per-user data.
use std::path::{Path,PathBuf};

const SEAL:&str="runtime_assets.json";

/// The sealed runtime folder: `NETSEC_ROOT`; else the installed layout (`<root>\bin\NetSec.exe`); else, in
/// development, the first ancestor of the executable that holds the seal and the Rust workspace.
pub fn runtime_root()->Result<PathBuf,String>{
    if let Some(root)=std::env::var_os("NETSEC_ROOT"){return Ok(PathBuf::from(root));}
    let exe=std::env::current_exe().map_err(|e|format!("Could not locate NetSec.exe: {e}"))?;
    root_for(&exe).ok_or_else(||"NetSec runtime files are missing from this installation. Reinstall NetSec.".into())
}

pub(crate) fn root_for(exe:&Path)->Option<PathBuf>{
    let folder=exe.parent()?;
    if folder.file_name().is_some_and(|n|n.eq_ignore_ascii_case("bin")){
        let root=folder.parent()?;
        if root.join(SEAL).is_file(){return Some(root.to_path_buf());}
    }
    folder.ancestors().find(|dir|dir.join(SEAL).is_file()&&dir.join("rust").join("netsec").is_dir()).map(Path::to_path_buf)
}

/// Per-user data (`%APPDATA%\NetSec`), the folder the Electron build used, so the launch count, theme and
/// verified-model marker carry over.
pub fn data_dir()->PathBuf{
    // Debug builds can be pointed at a throwaway folder so test runs never touch the real launch counter.
    #[cfg(debug_assertions)]if let Some(dir)=std::env::var_os("NETSEC_DATA_DIR"){return PathBuf::from(dir);}
    std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join("NetSec")
}

/// Replaces `file` with `bytes` through a temporary file; retries briefly while Windows holds the target.
pub fn write_atomic(file:&Path,bytes:&[u8])->std::io::Result<()>{
    if let Some(parent)=file.parent(){std::fs::create_dir_all(parent)?;}
    let staging=file.with_extension(format!("{}.tmp",file.extension().and_then(|e|e.to_str()).unwrap_or("")));
    std::fs::write(&staging,bytes)?;
    replace(&staging,file)
}

/// Renames `from` over `to`, retrying while an indexer or antivirus briefly locks the target.
pub fn replace(from:&Path,to:&Path)->std::io::Result<()>{
    let mut attempt=0;
    loop{
        match std::fs::rename(from,to){
            Ok(())=>return Ok(()),
            Err(error) if attempt<6&&matches!(error.kind(),std::io::ErrorKind::PermissionDenied)=>{
                attempt+=1;std::thread::sleep(std::time::Duration::from_millis(100*attempt));
            }
            Err(error)=>return Err(error),
        }
    }
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn bin_parent_is_root(){
        let dir=tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("bin")).unwrap();std::fs::write(dir.path().join(SEAL),"{}").unwrap();
        assert_eq!(root_for(&dir.path().join("bin").join("NetSec.exe")).unwrap(),dir.path());
    }
    #[test]fn development_root_needs_the_workspace(){
        let dir=tempfile::tempdir().unwrap();let exe=dir.path().join("rust/netsec/target/debug/NetSec.exe");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        assert!(root_for(&exe).is_none());
        std::fs::write(dir.path().join(SEAL),"{}").unwrap();
        assert_eq!(root_for(&exe).unwrap(),dir.path());
    }
    #[test]fn atomic_write_replaces(){
        let dir=tempfile::tempdir().unwrap();let file=dir.path().join("a.json");
        write_atomic(&file,b"1").unwrap();write_atomic(&file,b"2").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(),b"2");assert!(!dir.path().join("a.json.tmp").exists());
    }
}
