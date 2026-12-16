//! Small Windows integrations: single instance, battery and animation settings, approved external links, and the
//! window frame (rounded corners, a transparent surface for the Modern look, and what Modern needs to be available).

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

#[cfg(windows)]
fn hwnd_of(handle:&impl raw_window_handle::HasWindowHandle)->Option<windows_sys::Win32::Foundation::HWND>{
    let raw_window_handle::RawWindowHandle::Win32(win32)=handle.window_handle().ok()?.as_raw() else{return None};
    Some(win32.hwnd.get() as windows_sys::Win32::Foundation::HWND)
}

/// The window's handle as a number, so it can cross to the capture worker's thread.
#[cfg(windows)]
pub fn window_id(handle:&impl raw_window_handle::HasWindowHandle)->Option<isize>{hwnd_of(handle).map(|h|h as isize)}
#[cfg(not(windows))]
pub fn window_id(_handle:&impl raw_window_handle::HasWindowHandle)->Option<isize>{None}

/// Whether a move of the window should repaint it (Modern's blur is drawn and must stay lined up with the desktop).
static FOLLOW_MOVES:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
pub fn follow_moves(on:bool){FOLLOW_MOVES.store(on,std::sync::atomic::Ordering::Relaxed);}

/// egui does not repaint when the window moves (the compositor shows the last frame at the new place), which would leave
/// Modern's blur where the window was until something else repaints. This wraps the window procedure so a move
/// repaints at once, while `follow_moves(true)`; nothing else changes. Installed once.
#[cfg(windows)]
pub fn watch_moves(handle:&impl raw_window_handle::HasWindowHandle,ctx:&egui::Context){
    use std::sync::{OnceLock,atomic::{AtomicIsize,Ordering}};
    use windows_sys::Win32::{Foundation::{HWND,LPARAM,LRESULT,WPARAM},UI::WindowsAndMessaging::{CallWindowProcW,SetWindowLongPtrW,GWLP_WNDPROC,SWP_NOMOVE,WINDOWPOS,WM_WINDOWPOSCHANGED,WNDPROC}};
    static CONTEXT:OnceLock<egui::Context>=OnceLock::new();
    static PREVIOUS:AtomicIsize=AtomicIsize::new(0);
    unsafe extern "system" fn procedure(hwnd:HWND,message:u32,wparam:WPARAM,lparam:LPARAM)->LRESULT{
        if message==WM_WINDOWPOSCHANGED&&FOLLOW_MOVES.load(Ordering::Relaxed){
            // SAFETY: for WM_WINDOWPOSCHANGED, lparam points to the WINDOWPOS Windows passes with the message.
            let moved=lparam!=0&&unsafe{(*(lparam as *const WINDOWPOS)).flags}&SWP_NOMOVE==0;
            // egui never calls into Windows while it holds its own lock, so asking for a repaint here cannot deadlock.
            if moved{if let Some(ctx)=CONTEXT.get(){ctx.request_repaint();}}
        }
        // SAFETY: PREVIOUS holds the procedure this one replaced (set before this one was installed).
        let previous:WNDPROC=unsafe{std::mem::transmute::<isize,WNDPROC>(PREVIOUS.load(Ordering::Relaxed))};
        unsafe{CallWindowProcW(previous,hwnd,message,wparam,lparam)}
    }
    let Some(hwnd)=hwnd_of(handle) else{return};
    if CONTEXT.set(ctx.clone()).is_err(){return;}
    // SAFETY: hwnd is this process's live top-level window, on this (its own) thread. The previous procedure is stored
    // before the new one can run: SetWindowLongPtrW returns it, and no message is dispatched in between.
    unsafe{
        let ours:unsafe extern "system" fn(HWND,u32,WPARAM,LPARAM)->LRESULT=procedure;
        let old=windows_sys::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW(hwnd,GWLP_WNDPROC);
        if old==0{return;}
        PREVIOUS.store(old,Ordering::Relaxed);
        SetWindowLongPtrW(hwnd,GWLP_WNDPROC,ours as usize as isize);
    }
}
#[cfg(not(windows))]
pub fn watch_moves(_handle:&impl raw_window_handle::HasWindowHandle,_ctx:&egui::Context){}

/// The frameless window keeps Windows 11 rounded corners and the system drop shadow, and its border follows the
/// theme. No system backdrop (owner, 16 Dec: no Windows Acrylic): the Modern look's see-through and blur are the app's
/// own. Best effort: older Windows versions ignore the attributes.
#[cfg(windows)]
pub fn style_window(handle:&impl raw_window_handle::HasWindowHandle,dark:bool){
    use windows_sys::Win32::{Graphics::Dwm::{DwmExtendFrameIntoClientArea,DwmSetWindowAttribute,DWMWA_SYSTEMBACKDROP_TYPE,DWMWA_USE_IMMERSIVE_DARK_MODE,
        DWMWA_WINDOW_CORNER_PREFERENCE,DWMWCP_ROUND,DWMSBT_NONE},UI::Controls::MARGINS};
    let Some(hwnd)=hwnd_of(handle) else{return};
    let corner=DWMWCP_ROUND;let dark=i32::from(dark);
    let (margins,backdrop)=(MARGINS{cxLeftWidth:0,cxRightWidth:0,cyTopHeight:1,cyBottomHeight:0},DWMSBT_NONE);
    // SAFETY: hwnd is this process's live top-level window; each attribute pointer and size describe a local i32/MARGINS.
    unsafe{
        DwmSetWindowAttribute(hwnd,DWMWA_WINDOW_CORNER_PREFERENCE as u32,(&corner as *const i32).cast(),4);
        DwmSetWindowAttribute(hwnd,DWMWA_USE_IMMERSIVE_DARK_MODE as u32,(&dark as *const i32).cast(),4);
        DwmExtendFrameIntoClientArea(hwnd,&margins);
        DwmSetWindowAttribute(hwnd,DWMWA_SYSTEMBACKDROP_TYPE as u32,(&backdrop as *const i32).cast(),4);
    }
}
#[cfg(not(windows))]
pub fn style_window(_handle:&impl raw_window_handle::HasWindowHandle,_dark:bool){}

/// Makes the window's own GDI surface transparent, once, before the first see-through frame. winit keeps that surface
/// under the DirectComposition swap chain and it starts opaque white; with the blur-behind winit enables for a
/// transparent window, GDI black is alpha 0. The class brush keeps it black when a resize reallocates it.
#[cfg(windows)]
pub fn clear_window_surface(handle:&impl raw_window_handle::HasWindowHandle){
    use windows_sys::Win32::{Foundation::RECT,Graphics::Gdi::{FillRect,GetDC,GetStockObject,InvalidateRect,ReleaseDC,BLACK_BRUSH,HBRUSH},
        UI::WindowsAndMessaging::{GetClientRect,SetClassLongPtrW,GCLP_HBRBACKGROUND}};
    let Some(hwnd)=hwnd_of(handle) else{return};
    // SAFETY: hwnd is this process's live top-level window; the stock brush needs no release; the DC is released.
    unsafe{
        let brush=GetStockObject(BLACK_BRUSH) as HBRUSH;
        SetClassLongPtrW(hwnd,GCLP_HBRBACKGROUND,brush as isize);
        let mut rect:RECT=std::mem::zeroed();GetClientRect(hwnd,&mut rect);
        let dc=GetDC(hwnd);if !dc.is_null(){FillRect(dc,&rect,brush);ReleaseDC(hwnd,dc);}
        InvalidateRect(hwnd,std::ptr::null(),1);
    }
}
#[cfg(not(windows))]
pub fn clear_window_surface(_handle:&impl raw_window_handle::HasWindowHandle){}

/// Why the Modern look cannot be shown here, as a sentence for Settings, or `None` when it can. `composited`: the
/// renderer runs on DirectX 12 with a transparent swap chain.
pub fn modern_blocker(build:u32,transparency:bool,high_contrast:bool,composited:bool)->Option<&'static str>{
    // Settings shows these after "Modern is unavailable."
    if build<22621{Some("It needs Windows 11, version 22H2 or later.")}
    else if high_contrast{Some("A contrast theme is on.")}
    else if !transparency{Some("Turn on Transparency effects in Windows Settings › Personalization › Colors.")}
    else if !composited{Some("It needs DirectX 12 graphics.")}
    else{None}
}

/// The Windows build number (`CurrentBuildNumber`), 0 when unknown.
#[cfg(windows)]
pub fn windows_build()->u32{
    use windows_sys::Win32::System::Registry::{RegGetValueW,HKEY_LOCAL_MACHINE,RRF_RT_REG_SZ};
    let (key,value)=(wide("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion"),wide("CurrentBuildNumber"));
    let mut buffer=[0u16;32];let mut bytes=(buffer.len()*2) as u32;
    // SAFETY: both names are NUL-terminated; the buffer and its byte size describe a local array.
    let status=unsafe{RegGetValueW(HKEY_LOCAL_MACHINE,key.as_ptr(),value.as_ptr(),RRF_RT_REG_SZ,std::ptr::null_mut(),buffer.as_mut_ptr().cast(),&mut bytes)};
    if status!=0{return 0;}
    String::from_utf16_lossy(&buffer[..(bytes as usize/2).min(buffer.len())]).trim_end_matches('\0').trim().parse().unwrap_or(0)
}
#[cfg(not(windows))]
pub fn windows_build()->u32{0}

/// Windows' "Transparency effects" setting (Settings › Personalization › Colors); on when unset.
#[cfg(windows)]
pub fn transparency_effects()->bool{
    use windows_sys::Win32::System::Registry::{RegGetValueW,HKEY_CURRENT_USER,RRF_RT_REG_DWORD};
    let (key,value)=(wide("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),wide("EnableTransparency"));
    let mut data:u32=1;let mut bytes=4u32;
    // SAFETY: both names are NUL-terminated; the output is one local DWORD with its byte size.
    let status=unsafe{RegGetValueW(HKEY_CURRENT_USER,key.as_ptr(),value.as_ptr(),RRF_RT_REG_DWORD,std::ptr::null_mut(),(&mut data as *mut u32).cast(),&mut bytes)};
    status!=0||data!=0
}
#[cfg(not(windows))]
pub fn transparency_effects()->bool{false}

/// A Windows contrast theme (high contrast) is on.
#[cfg(windows)]
pub fn high_contrast()->bool{
    use windows_sys::Win32::UI::{Accessibility::{HCF_HIGHCONTRASTON,HIGHCONTRASTW},WindowsAndMessaging::{SystemParametersInfoW,SPI_GETHIGHCONTRAST}};
    // SAFETY: the structure is plain data; cbSize is set before SPI_GETHIGHCONTRAST writes it.
    let mut info:HIGHCONTRASTW=unsafe{std::mem::zeroed()};info.cbSize=std::mem::size_of::<HIGHCONTRASTW>() as u32;
    let ok=unsafe{SystemParametersInfoW(SPI_GETHIGHCONTRAST,info.cbSize,(&mut info as *mut HIGHCONTRASTW).cast(),0)};
    ok!=0&&info.dwFlags&HCF_HIGHCONTRASTON!=0
}
#[cfg(not(windows))]
pub fn high_contrast()->bool{false}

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
    /// Modern needs Windows 11 22H2+, Transparency effects, no contrast theme and the composited DirectX 12 renderer;
    /// each missing condition names itself (the operating system first, since nothing else then helps).
    #[test]fn modern_look_names_what_blocks_it(){
        assert_eq!(modern_blocker(26300,true,false,true),None);
        assert_eq!(modern_blocker(22621,true,false,true),None);
        assert!(modern_blocker(22000,true,false,true).unwrap().contains("Windows 11"));
        assert!(modern_blocker(19045,false,true,false).unwrap().contains("Windows 11"));
        assert!(modern_blocker(0,true,false,true).is_some(),"an unreadable build number must not enable Modern");
        assert!(modern_blocker(26300,true,true,true).unwrap().contains("contrast"));
        assert!(modern_blocker(26300,false,false,true).unwrap().contains("Transparency effects"));
        assert!(modern_blocker(26300,true,false,false).unwrap().contains("DirectX 12"));
    }
    /// The live system reads give plausible values on the build PC (Windows 11).
    #[cfg(windows)]#[test]fn system_reads_are_plausible(){assert!(windows_build()>=10240,"build {}",windows_build());let _=(transparency_effects(),high_contrast());}
}
