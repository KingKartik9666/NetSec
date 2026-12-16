//! Small Windows integrations: single instance, battery and animation settings, approved external links.

/// Only these pages may open in the default browser.
pub const EXTERNAL:[&str;2]=["https://github.com/","https://npcap.com/"];

pub fn external_allowed(url:&str)->bool{
    EXTERNAL.iter().any(|prefix|url.starts_with(prefix))&&!url.chars().any(|c|c.is_whitespace()||c.is_control()||c=='"')
}

#[cfg(windows)]
fn wide(text:&str)->Vec<u16>{text.encode_utf16().chain(Some(0)).collect()}

/// Holds the process-wide mutex; returns false (after bringing the running window forward) when NetSec already runs.
#[cfg(windows)]
pub fn single_instance()->bool{
    use windows_sys::Win32::{Foundation::{GetLastError,ERROR_ALREADY_EXISTS},System::Threading::CreateMutexW,
        UI::WindowsAndMessaging::{FindWindowW,IsIconic,SetForegroundWindow,ShowWindow,SW_RESTORE}};
    // Debug builds can run side by side (parallel screenshot runs) when NETSEC_INSTANCE is set.
    #[cfg(debug_assertions)]if std::env::var("NETSEC_INSTANCE").is_ok_and(|v|!v.is_empty()){return true;}
    let name=wide("Local\\NetSec.Desktop.SingleInstance");
    // SAFETY: the name is NUL-terminated and outlives the call; the handle is intentionally kept for the process lifetime.
    let handle=unsafe{CreateMutexW(std::ptr::null(),0,name.as_ptr())};
    if handle.is_null(){return true;}
    // SAFETY: reads the calling thread's last error immediately after CreateMutexW.
    if unsafe{GetLastError()}!=ERROR_ALREADY_EXISTS{return true;}
    let title=wide("NetSec");
    // SAFETY: plain window lookups and activation on a handle returned by FindWindowW.
    unsafe{
        let window=FindWindowW(std::ptr::null(),title.as_ptr());
        if !window.is_null(){if IsIconic(window)!=0{ShowWindow(window,SW_RESTORE);}SetForegroundWindow(window);}
    }
    false
}
#[cfg(not(windows))]
pub fn single_instance()->bool{true}

/// True while the computer runs on battery.
#[cfg(windows)]
pub fn on_battery()->bool{
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus,SYSTEM_POWER_STATUS};
    // SAFETY: the structure is plain data written by the call.
    let mut status:SYSTEM_POWER_STATUS=unsafe{std::mem::zeroed()};
    (unsafe{GetSystemPowerStatus(&mut status)})!=0&&status.ACLineStatus==0
}
#[cfg(not(windows))]
pub fn on_battery()->bool{false}

/// Windows' "Animation effects" setting (Settings › Accessibility › Visual effects).
#[cfg(windows)]
pub fn animations_enabled()->bool{
    use windows_sys::Win32::UI::WindowsAndMessaging::{SystemParametersInfoW,SPI_GETCLIENTAREAANIMATION};
    let mut enabled:i32=1;
    // SAFETY: SPI_GETCLIENTAREAANIMATION writes one BOOL into the provided pointer.
    let ok=unsafe{SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION,0,(&mut enabled as *mut i32).cast(),0)};
    ok==0||enabled!=0
}
#[cfg(not(windows))]
pub fn animations_enabled()->bool{true}

/// Lines per wheel notch (Settings › Bluetooth & devices › Mouse), default 3. "One screen at a time" (UINT_MAX)
/// falls back to 3; 0 (wheel scrolling off) is kept.
#[cfg(windows)]
pub fn wheel_lines()->u32{
    use windows_sys::Win32::UI::WindowsAndMessaging::{SystemParametersInfoW,SPI_GETWHEELSCROLLLINES};
    let mut lines:u32=3;
    // SAFETY: SPI_GETWHEELSCROLLLINES writes one UINT into the provided pointer.
    let ok=unsafe{SystemParametersInfoW(SPI_GETWHEELSCROLLLINES,0,(&mut lines as *mut u32).cast(),0)};
    if ok==0||lines==u32::MAX{3}else{lines}
}
#[cfg(not(windows))]
pub fn wheel_lines()->u32{3}

/// Opens an approved page in the default browser; anything else is refused.
pub fn open_url(url:&str)->Result<(),String>{
    if !external_allowed(url){return Err("Only the NetSec GitHub page and npcap.com can be opened from NetSec.".into());}
    open(url)
}
#[cfg(windows)]
fn open(url:&str)->Result<(),String>{
    use windows_sys::Win32::UI::{Shell::ShellExecuteW,WindowsAndMessaging::SW_SHOWNORMAL};
    let (verb,target)=(wide("open"),wide(url));
    // SAFETY: both strings are NUL-terminated and outlive the call.
    let result=unsafe{ShellExecuteW(std::ptr::null_mut(),verb.as_ptr(),target.as_ptr(),std::ptr::null(),std::ptr::null(),SW_SHOWNORMAL)};
    if result as isize<=32{Err("Could not open the default browser.".into())}else{Ok(())}
}
#[cfg(not(windows))]
fn open(_url:&str)->Result<(),String>{Err("Opening links is supported on Windows only.".into())}

/// The frameless window keeps Windows 11 rounded corners and the system drop shadow, and its border follows the
/// theme. Best effort: older Windows versions ignore the attributes.
#[cfg(windows)]
pub fn style_window(handle:&impl raw_window_handle::HasWindowHandle,dark:bool){
    use raw_window_handle::RawWindowHandle;
    use windows_sys::Win32::{Graphics::Dwm::{DwmExtendFrameIntoClientArea,DwmSetWindowAttribute,DWMWA_USE_IMMERSIVE_DARK_MODE,DWMWA_WINDOW_CORNER_PREFERENCE,DWMWCP_ROUND},UI::Controls::MARGINS};
    let Ok(handle)=handle.window_handle() else{return};
    let RawWindowHandle::Win32(win32)=handle.as_raw() else{return};
    let hwnd=win32.hwnd.get() as windows_sys::Win32::Foundation::HWND;
    let corner=DWMWCP_ROUND;let dark=i32::from(dark);let margins=MARGINS{cxLeftWidth:0,cxRightWidth:0,cyTopHeight:1,cyBottomHeight:0};
    // SAFETY: hwnd is this process's live top-level window; each attribute pointer and size describe a local i32/MARGINS.
    unsafe{
        DwmSetWindowAttribute(hwnd,DWMWA_WINDOW_CORNER_PREFERENCE as u32,(&corner as *const i32).cast(),4);
        DwmSetWindowAttribute(hwnd,DWMWA_USE_IMMERSIVE_DARK_MODE as u32,(&dark as *const i32).cast(),4);
        DwmExtendFrameIntoClientArea(hwnd,&margins);
    }
}
#[cfg(not(windows))]
pub fn style_window(_handle:&impl raw_window_handle::HasWindowHandle,_dark:bool){}

/// Free bytes available to this user on the volume holding `path`.
#[cfg(windows)]
pub fn free_space(path:&std::path::Path)->Option<u64>{
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide:Vec<u16>=path.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available=0u64;
    // SAFETY: the path is NUL-terminated; the optional outputs are null.
    let ok=unsafe{GetDiskFreeSpaceExW(wide.as_ptr(),&mut available,std::ptr::null_mut(),std::ptr::null_mut())};
    (ok!=0).then_some(available)
}
#[cfg(not(windows))]
pub fn free_space(_path:&std::path::Path)->Option<u64>{None}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn only_approved_links_open(){
        assert!(external_allowed("https://github.com/KingKartik9666/NetSec/releases/tag/language-pack-1"));
        assert!(external_allowed("https://npcap.com/#download"));
        for url in ["http://github.com/x","https://github.com.evil.example/","https://example.com/","file:///C:/","https://github.com/a b","https://github.com/\"x"]{
            assert!(!external_allowed(url),"{url}");assert!(open_url(url).is_err());
        }
    }
    #[test]fn free_space_reports_a_number(){assert!(free_space(&std::env::temp_dir()).unwrap_or(1)>0);}
}
