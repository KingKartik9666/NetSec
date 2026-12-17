//! Windows: known folders, free space, running processes, the Apps & features entry, shortcuts and the
//! previous (Electron) version's own uninstaller.
use crate::install::{same_path, Host, OldInstall};
use crate::job::Job;
use std::{
    ffi::OsString,
    os::windows::ffi::{OsStrExt, OsStringExt},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::{CloseHandle, ERROR_SUCCESS, INVALID_HANDLE_VALUE},
    Storage::FileSystem::GetDiskFreeSpaceExW,
    System::{
        Com::CoTaskMemFree,
        Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS},
        Registry::{
            RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegEnumKeyExW, RegGetValueW, RegOpenKeyExW, RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_WRITE, REG_DWORD, REG_OPTION_NON_VOLATILE, REG_SZ, RRF_RT_REG_DWORD, RRF_RT_REG_SZ,
        },
        Threading::{GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, CREATE_NO_WINDOW, PROCESS_QUERY_LIMITED_INFORMATION},
    },
    UI::Shell::{FOLDERID_Desktop, FOLDERID_LocalAppData, FOLDERID_Programs, FOLDERID_RoamingAppData, SHGetKnownFolderPath},
};

pub const UNINSTALL_ROOT: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall";
pub const UNINSTALL_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\NetSec";
const OLD_UNINSTALLER: &str = "Uninstall NetSec.exe";

fn wide(text: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    text.as_ref().encode_wide().chain(Some(0)).collect()
}

#[derive(Clone, Copy)]
pub enum Folder {
    LocalAppData,
    RoamingAppData,
    StartMenuPrograms,
    Desktop,
}

pub fn known_folder(folder: Folder) -> Option<PathBuf> {
    let id = match folder {
        Folder::LocalAppData => &FOLDERID_LocalAppData,
        Folder::RoamingAppData => &FOLDERID_RoamingAppData,
        Folder::StartMenuPrograms => &FOLDERID_Programs,
        Folder::Desktop => &FOLDERID_Desktop,
    };
    let mut raw: *mut u16 = std::ptr::null_mut();
    // SAFETY: SHGetKnownFolderPath writes a CoTaskMemAlloc'd, NUL-terminated string that we free below.
    unsafe {
        let ok = SHGetKnownFolderPath(id, 0, std::ptr::null_mut(), &mut raw) >= 0;
        let path = (ok && !raw.is_null()).then(|| {
            let len = (0..).take_while(|&i| *raw.add(i) != 0).count();
            PathBuf::from(OsString::from_wide(std::slice::from_raw_parts(raw, len)))
        });
        CoTaskMemFree(raw as _);
        path
    }
}

/// Free bytes on the drive that holds `path` (or its nearest existing parent).
pub fn free_space(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let mut free = 0u64;
    // SAFETY: plain out-parameter call with a NUL-terminated path.
    let ok = unsafe { GetDiskFreeSpaceExW(wide(existing).as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(free)
}

fn inside(path: &Path, folder: &Path) -> bool {
    let p = path.to_string_lossy().to_lowercase();
    let mut f = folder.to_string_lossy().to_lowercase();
    if !f.ends_with('\\') {
        f.push('\\');
    }
    p.starts_with(&f)
}

pub struct Windows;

impl Host for Windows {
    fn running(&self, folders: &[PathBuf]) -> Vec<PathBuf> {
        let mut found = Vec::new();
        // SAFETY: Toolhelp snapshot iteration with a correctly sized PROCESSENTRY32W; every handle is closed.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return found;
            }
            let own = GetCurrentProcessId();
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut more = Process32FirstW(snapshot, &mut entry) != 0;
            while more {
                if entry.th32ProcessID != own && entry.th32ProcessID != 0 {
                    let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, entry.th32ProcessID);
                    if !process.is_null() {
                        let mut buffer = [0u16; 1024];
                        let mut len = buffer.len() as u32;
                        if QueryFullProcessImageNameW(process, 0, buffer.as_mut_ptr(), &mut len) != 0 {
                            let path = PathBuf::from(OsString::from_wide(&buffer[..len as usize]));
                            if folders.iter().any(|f| inside(&path, f)) {
                                found.push(path);
                            }
                        }
                        CloseHandle(process);
                    }
                }
                more = Process32NextW(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
        }
        found
    }

    fn remove_old(&self, old: &OldInstall, job: &Job) -> Result<(), String> {
        let (program, arguments) = split_command(&old.quiet_uninstall).ok_or("its uninstall command could not be read")?;
        if !same_path(&program, &old.location.join(OLD_UNINSTALLER)) {
            return Err("its uninstaller is not inside its folder".into());
        }
        let mut command = Command::new(&program);
        command.raw_arg(arguments);
        let mut child = command.spawn().map_err(|e| format!("its uninstaller did not start: {e}"))?;
        // The NSIS uninstaller copies itself to %TEMP% and exits; wait for its Apps & features entry to go.
        let _ = child.wait();
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(180) {
            if job.cancelled() {
                return Err("cancelled".into());
            }
            if read_string(&format!(r"{UNINSTALL_ROOT}\{}", old.key), "DisplayName").is_none() {
                // Give the uninstaller a moment to finish deleting files after removing its entry.
                std::thread::sleep(Duration::from_millis(800));
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        Err("its uninstaller did not finish within three minutes".into())
    }
}

/// `"C:\path with spaces\x.exe" /a /b` → (path, "/a /b"); also accepts an unquoted path ending in `.exe`.
pub fn split_command(command: &str) -> Option<(PathBuf, String)> {
    let command = command.trim();
    if let Some(rest) = command.strip_prefix('"') {
        let (program, arguments) = rest.split_once('"')?;
        return Some((PathBuf::from(program), arguments.trim().to_owned()));
    }
    let lower = command.to_lowercase();
    let end = lower.find(".exe")? + 4;
    Some((PathBuf::from(&command[..end]), command[end..].trim().to_owned()))
}

struct Key(HKEY);
impl Drop for Key {
    fn drop(&mut self) {
        // SAFETY: the key was opened by this module and is closed once.
        unsafe { RegCloseKey(self.0) };
    }
}

fn read_string(subkey: &str, value: &str) -> Option<String> {
    let (subkey, value) = (wide(subkey), wide(value));
    let mut bytes = 0u32;
    // SAFETY: first call asks for the size, the second fills a buffer of that size.
    unsafe {
        if RegGetValueW(HKEY_CURRENT_USER, subkey.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), std::ptr::null_mut(), &mut bytes) != ERROR_SUCCESS || bytes == 0 {
            return None;
        }
        let mut buffer = vec![0u16; (bytes as usize).div_ceil(2)];
        if RegGetValueW(HKEY_CURRENT_USER, subkey.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buffer.as_mut_ptr() as _, &mut bytes) != ERROR_SUCCESS {
            return None;
        }
        let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
        Some(String::from_utf16_lossy(&buffer[..len]))
    }
}

#[allow(dead_code)]
fn read_dword(subkey: &str, value: &str) -> Option<u32> {
    let (subkey, value) = (wide(subkey), wide(value));
    let mut data = 0u32;
    let mut bytes = 4u32;
    // SAFETY: a DWORD-sized out buffer.
    let status = unsafe { RegGetValueW(HKEY_CURRENT_USER, subkey.as_ptr(), value.as_ptr(), RRF_RT_REG_DWORD, std::ptr::null_mut(), &mut data as *mut u32 as _, &mut bytes) };
    (status == ERROR_SUCCESS).then_some(data)
}

/// The install this setup made earlier: (folder, version).
pub fn current_install() -> Option<(PathBuf, String)> {
    let location = read_string(UNINSTALL_KEY, "InstallLocation")?;
    Some((PathBuf::from(location), read_string(UNINSTALL_KEY, "DisplayVersion").unwrap_or_default()))
}

/// NetSec entries in Apps & features that this setup did not make (the Electron app's NSIS installer).
pub fn old_installs() -> Vec<OldInstall> {
    let mut found = Vec::new();
    let root = wide(UNINSTALL_ROOT);
    let mut key: HKEY = std::ptr::null_mut();
    // SAFETY: the key is closed by `Key`; names are read into a buffer whose length is passed in.
    unsafe {
        if RegOpenKeyExW(HKEY_CURRENT_USER, root.as_ptr(), 0, KEY_READ, &mut key) != ERROR_SUCCESS {
            return found;
        }
        let key = Key(key);
        for index in 0.. {
            let mut name = [0u16; 256];
            let mut len = name.len() as u32;
            if RegEnumKeyExW(key.0, index, name.as_mut_ptr(), &mut len, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) != ERROR_SUCCESS {
                break;
            }
            let name = String::from_utf16_lossy(&name[..len as usize]);
            if name.eq_ignore_ascii_case("NetSec") {
                continue;
            }
            let subkey = format!(r"{UNINSTALL_ROOT}\{name}");
            let Some(display) = read_string(&subkey, "DisplayName") else { continue };
            if !display.starts_with("NetSec") {
                continue;
            }
            let Some(location) = read_string(&subkey, "InstallLocation").filter(|l| !l.is_empty()).map(PathBuf::from) else { continue };
            if !location.join(OLD_UNINSTALLER).is_file() {
                continue;
            }
            let quiet = read_string(&subkey, "QuietUninstallString").or_else(|| read_string(&subkey, "UninstallString").map(|u| format!("{u} /S"))).unwrap_or_default();
            if !quiet.contains("/S") {
                continue;
            }
            found.push(OldInstall { name: display, version: read_string(&subkey, "DisplayVersion").unwrap_or_default(), location, quiet_uninstall: quiet, key: name });
        }
    }
    found
}

fn set_string(key: HKEY, name: &str, value: &str) -> bool {
    let (name, value) = (wide(name), wide(value));
    // SAFETY: REG_SZ data is the NUL-terminated UTF-16 buffer and its byte length.
    unsafe { RegSetValueExW(key, name.as_ptr(), 0, REG_SZ, value.as_ptr() as _, (value.len() * 2) as u32) == ERROR_SUCCESS }
}

fn set_dword(key: HKEY, name: &str, value: u32) -> bool {
    let name = wide(name);
    // SAFETY: four bytes of DWORD data.
    unsafe { RegSetValueExW(key, name.as_ptr(), 0, REG_DWORD, &value as *const u32 as _, 4) == ERROR_SUCCESS }
}

/// Writes the Apps & features entry (HKCU, so no admin rights).
pub fn register(dir: &Path, version: &str, size_bytes: u64, today: &str) -> Result<(), String> {
    let subkey = wide(UNINSTALL_KEY);
    let mut key: HKEY = std::ptr::null_mut();
    // SAFETY: creates or opens the key for writing; closed by `Key`.
    let status = unsafe { RegCreateKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, std::ptr::null(), REG_OPTION_NON_VOLATILE, KEY_WRITE, std::ptr::null(), &mut key, std::ptr::null_mut()) };
    if status != ERROR_SUCCESS {
        return Err(format!("error {status}"));
    }
    let key = Key(key);
    let uninstaller = dir.join(crate::install::UNINSTALLER);
    let app = dir.join("bin").join("NetSec.exe");
    let ok = [
        set_string(key.0, "DisplayName", "NetSec"),
        set_string(key.0, "DisplayVersion", version),
        set_string(key.0, "Publisher", "NetSec project"),
        set_string(key.0, "InstallLocation", &dir.display().to_string()),
        set_string(key.0, "DisplayIcon", &format!("\"{}\",0", app.display())),
        set_string(key.0, "UninstallString", &format!("\"{}\" --uninstall", uninstaller.display())),
        set_string(key.0, "QuietUninstallString", &format!("\"{}\" --uninstall --quiet", uninstaller.display())),
        set_string(key.0, "URLInfoAbout", "https://github.com/KingKartik9666/NetSec"),
        set_string(key.0, "InstallDate", today),
        set_dword(key.0, "EstimatedSize", (size_bytes / 1024).min(u32::MAX as u64) as u32),
        set_dword(key.0, "NoModify", 1),
        set_dword(key.0, "NoRepair", 1),
    ];
    if ok.iter().all(|v| *v) {
        Ok(())
    } else {
        Err("some values could not be written".into())
    }
}

pub fn unregister() {
    let subkey = wide(UNINSTALL_KEY);
    // SAFETY: deletes the key and its values; a missing key is not an error worth reporting.
    unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, subkey.as_ptr()) };
}

/// Creates or replaces a `.lnk` shortcut.
pub fn shortcut(link: &Path, target: &Path, description: &str) -> Result<(), String> {
    use windows::core::{Interface, HSTRING};
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CoUninitialize, IPersistFile, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
    use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};
    if let Some(parent) = link.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    // SAFETY: COM is initialised on this thread for the duration of the calls and released afterwards.
    unsafe {
        let initialised = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let result = (|| -> windows::core::Result<()> {
            let shell: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)?;
            shell.SetPath(&HSTRING::from(target.as_os_str()))?;
            if let Some(folder) = target.parent() {
                shell.SetWorkingDirectory(&HSTRING::from(folder.as_os_str()))?;
            }
            shell.SetDescription(&HSTRING::from(description))?;
            shell.SetIconLocation(&HSTRING::from(target.as_os_str()), 0)?;
            shell.cast::<IPersistFile>()?.Save(&HSTRING::from(link.as_os_str()), true)?;
            Ok(())
        })();
        if initialised {
            CoUninitialize();
        }
        result.map_err(|e| e.message().to_string())
    }
}

pub fn start_menu_link() -> Option<PathBuf> {
    known_folder(Folder::StartMenuPrograms).map(|p| p.join("NetSec.lnk"))
}

pub fn desktop_link() -> Option<PathBuf> {
    known_folder(Folder::Desktop).map(|p| p.join("NetSec.lnk"))
}

/// Deletes `folder` a few seconds after this process exits (an uninstaller cannot delete its own running exe).
pub fn delete_after_exit(folder: &Path) {
    let _ = Command::new("cmd.exe")
        .raw_arg(format!("/d /c ping 127.0.0.1 -n 4 >nul & rmdir /s /q \"{}\"", folder.display()))
        .creation_flags(CREATE_NO_WINDOW)
        .spawn();
}

/// Starts NetSec without waiting for it.
pub fn launch(dir: &Path) -> std::io::Result<()> {
    let bin = dir.join("bin");
    Command::new(bin.join("NetSec.exe")).current_dir(&bin).spawn().map(|_| ())
}

/// Today's date as `yyyymmdd` (the format Apps & features expects for InstallDate).
pub fn today() -> String {
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    // SAFETY: GetLocalTime fills a SYSTEMTIME.
    let time = unsafe {
        let mut time = std::mem::zeroed();
        GetLocalTime(&mut time);
        time
    };
    format!("{:04}{:02}{:02}", time.wYear, time.wMonth, time.wDay)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_quoted_and_bare_commands() {
        assert_eq!(split_command(r#""C:\Users\A B\AppData\Local\Programs\NetSec\Uninstall NetSec.exe" /currentuser /S"#), Some((PathBuf::from(r"C:\Users\A B\AppData\Local\Programs\NetSec\Uninstall NetSec.exe"), "/currentuser /S".into())));
        assert_eq!(split_command(r"C:\x\u.exe /S"), Some((PathBuf::from(r"C:\x\u.exe"), "/S".into())));
        assert_eq!(split_command("nothing here"), None);
    }

    #[test]
    fn inside_is_by_folder_not_prefix() {
        assert!(inside(Path::new(r"C:\Apps\NetSec\bin\NetSec.exe"), Path::new(r"c:\apps\netsec")));
        assert!(!inside(Path::new(r"C:\Apps\NetSecOther\x.exe"), Path::new(r"C:\Apps\NetSec")));
    }

    #[test]
    fn shortcut_is_written_and_names_its_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("bin").join("NetSec.exe");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(&target, b"MZ").unwrap();
        let link = dir.path().join("links").join("NetSec.lnk");
        shortcut(&link, &target, "test").unwrap();
        let bytes = std::fs::read(&link).unwrap();
        assert_eq!(&bytes[..4], &[0x4c, 0, 0, 0], "a Shell Link file");
        let wanted = target.to_string_lossy().to_lowercase();
        let found = (0..2).any(|s| String::from_utf16_lossy(&bytes[s..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>()).to_lowercase().contains(&wanted));
        assert!(found, "the icon location carries the target path");
    }

    #[test]
    fn known_folders_resolve() {
        assert!(known_folder(Folder::LocalAppData).is_some_and(|p| p.is_dir()));
        assert!(free_space(&std::env::temp_dir()).is_some_and(|f| f > 0));
    }
}
