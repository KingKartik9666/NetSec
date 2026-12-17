//! Modern's blur (owner, 16 Dec: "a complete transparent window like glass and we will post process blurs and settings
//! into app window"). Windows only lets an app see what lies behind its own window by capturing the screen, so while
//! the Glass slider is between Clear and Matte NetSec
//! 1. leaves its window out of screen capture (`WDA_EXCLUDEFROMCAPTURE`): the capture then shows what is behind the
//!    window, and screenshots, recordings and screen sharing see through NetSec as well;
//! 2. captures the monitor holding the window with Windows Graphics Capture on a worker thread, shrinks each frame on
//!    the GPU to the mip level that suits the blur, finishes the blur on the CPU and hands the image to the window;
//! 3. draws that image under the page tint, mapped to where the window sits on the monitor.
//!
//! The capture is of the whole monitor, so a window or notification in front of NetSec shows in the blur as well.
//! Clear, Matte and the Legacy look never capture. If the exclusion or the capture is refused the blur stays off for
//! the session and the slider only sets the tint (capturing without the exclusion would blur the window into itself).
use egui::{Pos2,Rect};
use std::sync::{Arc,Condvar,Mutex};
use std::time::Duration;

/// Whether the blur is wanted: the Modern look (or the ease into it) with the slider strictly between Clear and Matte.
/// The slider moves in whole percents, so "strictly between" is what its label shows (1 % to 99 %).
pub fn wanted(clear:f32,glass:f32)->bool{clear>0.0&&glass>0.0&&glass<1.0}

/// The mip level to read back for a blur of `sigma` physical pixels, and the blur left to do there. Each level halves
/// the image; the level is the smallest at which at least 1.5 pixels of blur remain, so the image is smooth before
/// it is scaled up again. Shrinking (a box per level) and the bilinear scale-up add about a quarter of a level pixel of
/// variance, which the remainder leaves out. `lowest` is the first level small enough to upload as one texture.
pub fn level_for(sigma:f32,levels:u32,lowest:u32)->(u32,f32){
    let mut level=lowest.min(levels.saturating_sub(1));
    if sigma<=0.5{return (level,0.0);}
    while level+1<levels&&sigma/((1u32<<(level+1)) as f32)>=1.5{level+=1;}
    let at=sigma/((1u32<<level) as f32);
    (level,(at*at-if level>0{0.25}else{0.0}).max(0.0).sqrt())
}

/// The first mip level of a `size` image whose sides both fit `max_side` (the renderer's texture limit).
pub fn lowest_level(size:(u32,u32),max_side:u32)->u32{
    let mut level=0;
    while level<31&&((size.0>>level).max(size.1>>level))>max_side.max(1){level+=1;}
    level
}

/// A Gaussian blur of `sigma` pixels on an opaque RGBA image, as three box blurs each way (edges clamp). `scratch` is
/// reused between calls. Rows are summed with a sliding window and columns with one running sum per column, so both
/// passes read memory in order; large images split their rows over a few threads.
pub fn blur(rgba:&mut [u8],w:usize,h:usize,sigma:f32,scratch:&mut Vec<u8>){
    if sigma<0.3||w==0||h==0||rgba.len()<w*h*4{return;}
    scratch.resize(rgba.len(),0);
    for size in box_sizes(sigma){
        let r=(size-1)/2;
        split_rows(rgba,scratch,w,h,|src,dst,y0,y1|box_rows(&src[y0*w*4..y1*w*4],dst,w,r));
        split_rows(scratch,rgba,w,h,|src,dst,y0,y1|box_cols(src,dst,w,h,r,y0,y1));
    }
}

/// Runs `pass(src, rows y0..y1 of dst, y0, y1)` over `dst` in horizontal bands, on up to four threads for a large image.
fn split_rows(src:&[u8],dst:&mut [u8],w:usize,h:usize,pass:impl Fn(&[u8],&mut [u8],usize,usize)+Sync){
    let threads=if w*h>=512*512{std::thread::available_parallelism().map_or(1,|n|n.get()).min(4)}else{1};
    if threads<=1{pass(src,&mut dst[..w*h*4],0,h);return;}
    let band=h.div_ceil(threads);
    std::thread::scope(|scope|{
        for (i,rows) in dst[..w*h*4].chunks_mut(band*w*4).enumerate(){
            let (y0,pass)=(i*band,&pass);
            let y1=(y0+band).min(h);
            scope.spawn(move||pass(src,rows,y0,y1));
        }
    });
}

/// Three box widths (odd) whose successive application approximates a Gaussian of `sigma` (Kovesi, "Fast almost-Gaussian
/// filtering", 2010).
fn box_sizes(sigma:f32)->[usize;3]{
    let n=3.0;
    let ideal=(12.0*sigma*sigma/n+1.0).sqrt();
    let mut lower=ideal.floor() as i32;if lower%2==0{lower-=1;}
    let lower=lower.max(1);
    let m=((12.0*sigma*sigma-n*(lower*lower) as f32-4.0*n*lower as f32-3.0*n)/(-4.0*lower as f32-4.0)).round() as i32;
    [0,1,2].map(|i|if i<m{lower as usize}else{(lower+2) as usize})
}

/// One box blur of radius `r` along each row of `src` into the same rows of `dst`; alpha is left opaque.
fn box_rows(src:&[u8],dst:&mut [u8],w:usize,r:usize){
    let (div,last)=((2*r+1) as u32,w-1);
    for (s,d) in src.chunks_exact(w*4).zip(dst.chunks_exact_mut(w*4)){
        let mut sum=[0u32;3];
        for k in 0..=2*r{let i=k.saturating_sub(r).min(last)*4;for c in 0..3{sum[c]+=s[i+c] as u32;}}
        for (x,out) in d.chunks_exact_mut(4).enumerate(){
            for c in 0..3{out[c]=((sum[c]+div/2)/div) as u8;}
            out[3]=255;
            let (add,sub)=((x+r+1).min(last)*4,x.saturating_sub(r)*4);
            for c in 0..3{sum[c]=sum[c]+s[add+c] as u32-s[sub+c] as u32;}
        }
    }
}

/// One box blur of radius `r` down the columns of the whole `src` image, writing its rows `y0..y1` into `dst` (which
/// holds just those rows). One running sum per column and channel, moved a row at a time.
fn box_cols(src:&[u8],dst:&mut [u8],w:usize,h:usize,r:usize,y0:usize,y1:usize){
    let (div,row,last)=((2*r+1) as u32,w*4,h-1);
    let line=|y:usize|&src[y*row..(y+1)*row];
    let mut sum=vec![0u32;w*3];
    for k in 0..=2*r{
        let y=(y0+k).saturating_sub(r).min(last);
        for (s,p) in sum.chunks_exact_mut(3).zip(line(y).chunks_exact(4)){for c in 0..3{s[c]+=p[c] as u32;}}
    }
    for (y,out) in (y0..y1).zip(dst.chunks_exact_mut(row)){
        for (o,s) in out.chunks_exact_mut(4).zip(sum.chunks_exact(3)){for c in 0..3{o[c]=((s[c]+div/2)/div) as u8;}o[3]=255;}
        let (add,sub)=(line((y+r+1).min(last)),line(y.saturating_sub(r)));
        for ((s,a),b) in sum.chunks_exact_mut(3).zip(add.chunks_exact(4)).zip(sub.chunks_exact(4)){for c in 0..3{s[c]=s[c]+a[c] as u32-b[c] as u32;}}
    }
}

/// Where the captured monitor image goes: the window's client area (physical origin and size on the desktop) clipped to
/// the monitor, as a rectangle in points within the window and the matching texture coordinates. `None` when the window
/// is off that monitor.
pub fn placement(origin:[i32;2],size:[i32;2],monitor:[i32;4],ppp:f32)->Option<(Rect,Rect)>{
    let (l,t)=(origin[0].max(monitor[0]),origin[1].max(monitor[1]));
    let (r,b)=((origin[0]+size[0]).min(monitor[2]),(origin[1]+size[1]).min(monitor[3]));
    if r<=l||b<=t||monitor[2]<=monitor[0]||monitor[3]<=monitor[1]{return None;}
    let local=|x:i32,y:i32|Pos2::new((x-origin[0]) as f32/ppp,(y-origin[1]) as f32/ppp);
    let (mw,mh)=((monitor[2]-monitor[0]) as f32,(monitor[3]-monitor[1]) as f32);
    let uv=|x:i32,y:i32|Pos2::new((x-monitor[0]) as f32/mw,(y-monitor[1]) as f32/mh);
    Some((Rect::from_min_max(local(l,t),local(r,b)),Rect::from_min_max(uv(l,t),uv(r,b))))
}

/// What the window asks of the worker. `every` is the shortest time between two reads of the screen; `epoch` counts the
/// times the window has been left out of capture, so the worker never uses a frame from before the latest exclusion;
/// `max_side` is the renderer's texture limit.
#[derive(Clone,Copy,PartialEq,Debug)]
struct Want{hwnd:isize,sigma:f32,every:Duration,run:bool,quit:bool,epoch:u32,max_side:u32}

/// One blurred capture: the image, the monitor it covers (physical desktop pixels: left, top, right, bottom) and the
/// exclusion it was captured under.
struct Shot{image:egui::ColorImage,monitor:[i32;4],epoch:u32}

#[derive(Default)]
struct State{want:Option<Want>,shot:Option<Shot>,error:Option<String>}

#[derive(Default)]
struct Shared{state:Mutex<State>,wake:Condvar}

/// The window's side of the capture: switches the exclusion, steers the worker and keeps the newest image as a texture.
#[derive(Default)]
pub struct Behind{
    shared:Arc<Shared>,
    started:bool,
    excluded:bool,
    /// Why the blur is off for this session (exclusion or capture refused).
    failed:Option<String>,
    texture:Option<egui::TextureHandle>,
    monitor:[i32;4],
    epoch:u32,
}

impl Behind{
    /// Called every frame. `on`: the blur is wanted (see `wanted`); `paused`: the window is minimised (the exclusion and
    /// the last image stay, so the restored window shows the blur at once while capture resumes); `sigma`: its strength
    /// in physical pixels; `saver`: on battery. Returns the texture to draw and the monitor it covers, once the first
    /// image has arrived. The screen behind is read at most 30 times a second, 15 without focus and 10 on battery
    /// (a full-size read, for a light blur, at most 15), also while the slider is being dragged.
    pub fn update(&mut self,ctx:&egui::Context,hwnd:Option<isize>,on:bool,paused:bool,sigma:f32,saver:bool)->Option<(egui::TextureId,[i32;4])>{
        let on=on&&self.failed.is_none();
        let Some(hwnd)=hwnd else{return None};
        if on&&!self.excluded{
            if exclude(hwnd,true){self.excluded=true;self.epoch=self.epoch.wrapping_add(1);}
            else{self.failed=Some("Windows did not let NetSec leave its window out of screen capture.".into());return None;}
        }
        if !on&&self.excluded{exclude(hwnd,false);self.excluded=false;}
        let (focused,max_side)=ctx.input(|i|(i.viewport().focused.unwrap_or(true),i.max_texture_side));
        let want=Want{hwnd,sigma,every:Duration::from_millis(if saver{100}else if focused{33}else{66}),run:on&&!paused,quit:false,
            epoch:self.epoch,max_side:max_side.min(u32::MAX as usize) as u32};
        let (shot,error)={
            let mut state=self.shared.state.lock().expect("capture state");
            if state.want!=Some(want){state.want=Some(want);self.shared.wake.notify_one();}
            (state.shot.take(),state.error.take())
        };
        if let Some(error)=error{
            self.failed=Some(error);
            if self.excluded{exclude(hwnd,false);self.excluded=false;}
            self.texture=None;return None;
        }
        if want.run&&!self.started{self.started=true;spawn(self.shared.clone(),ctx.clone());}
        if !on{self.texture=None;return None;}
        // A frame from before the latest exclusion may hold the window itself: it is never shown.
        if let Some(shot)=shot.filter(|s|s.epoch==self.epoch){
            self.monitor=shot.monitor;
            match &mut self.texture{
                // Same size: write into the texture egui-wgpu already holds (a full `set` makes a new texture, view and
                // bind group every shot). egui-wgpu reuses the bind group when the options are unchanged.
                Some(texture) if texture.resolution()==shot.image.resolution()=>texture.set_partial([0,0],shot.image,egui::TextureOptions::LINEAR),
                Some(texture)=>texture.set(shot.image,egui::TextureOptions::LINEAR),
                None=>self.texture=Some(ctx.load_texture("netsec-behind",shot.image,egui::TextureOptions::LINEAR)),
            }
        }
        self.texture.as_ref().map(|t|(t.id(),self.monitor))
    }

    /// Why the blur is unavailable this session, if it is.
    pub fn failure(&self)->Option<&str>{self.failed.as_deref()}
}

impl Drop for Behind{
    fn drop(&mut self){
        if let Ok(mut state)=self.shared.state.lock(){
            if let Some(want)=&mut state.want{want.quit=true;}else{state.want=Some(Want{hwnd:0,sigma:0.0,every:Duration::ZERO,run:false,quit:true,epoch:0,max_side:0});}
        }
        self.shared.wake.notify_one();
    }
}

#[cfg(windows)]
fn exclude(hwnd:isize,on:bool)->bool{
    use windows::Win32::{Foundation::HWND,UI::WindowsAndMessaging::{GetWindowDisplayAffinity,SetWindowDisplayAffinity,WDA_EXCLUDEFROMCAPTURE,WDA_NONE}};
    let (window,affinity)=(HWND(hwnd as *mut core::ffi::c_void),if on{WDA_EXCLUDEFROMCAPTURE}else{WDA_NONE});
    // SAFETY: hwnd is this process's live top-level window; the out pointer is a local u32.
    unsafe{
        if SetWindowDisplayAffinity(window,affinity).is_err(){return false;}
        let mut now=0u32;
        GetWindowDisplayAffinity(window,&mut now).is_ok()&&now==affinity.0
    }
}
#[cfg(not(windows))]
fn exclude(_hwnd:isize,_on:bool)->bool{false}

/// The window's client area on the desktop: its physical top-left corner.
#[cfg(windows)]
pub fn client_origin(hwnd:isize)->Option<[i32;2]>{
    use windows::Win32::{Foundation::{HWND,POINT},Graphics::Gdi::ClientToScreen};
    let mut at=POINT{x:0,y:0};
    // SAFETY: hwnd is this process's live top-level window; the point is a local.
    unsafe{ClientToScreen(HWND(hwnd as *mut core::ffi::c_void),&mut at)}.as_bool().then_some([at.x,at.y])
}
#[cfg(not(windows))]
pub fn client_origin(_hwnd:isize)->Option<[i32;2]>{None}

#[cfg(windows)]
fn spawn(shared:Arc<Shared>,ctx:egui::Context){
    let worker=shared.clone();
    let spawned=std::thread::Builder::new().name("netsec-behind".into()).spawn(move||{
        if let Err(error)=worker::run(&worker,&ctx){
            if let Ok(mut state)=worker.state.lock(){state.error=Some(format!("The screen behind the window could not be captured ({}).",error.message()));}
            ctx.request_repaint();
        }
    });
    if spawned.is_err(){
        // Reported on the next frame like any other failure.
        if let Ok(mut state)=shared.state.lock(){state.error=Some("The capture thread could not start.".into());}
    }
}
#[cfg(not(windows))]
fn spawn(shared:Arc<Shared>,_ctx:egui::Context){
    if let Ok(mut state)=shared.state.lock(){state.error=Some("The blur needs Windows.".into());}
}

#[cfg(windows)]
mod worker{
    use super::{Shared,Shot,blur,level_for,lowest_level};
    use std::time::{Duration,Instant};
    use windows::{
        Foundation::TimeSpan,
        Graphics::{Capture::{Direct3D11CaptureFramePool,GraphicsCaptureAccess,GraphicsCaptureAccessKind,GraphicsCaptureItem,GraphicsCaptureSession},
            DirectX::{Direct3D11::IDirect3DDevice,DirectXPixelFormat},SizeInt32},
        Win32::{
            Foundation::{HMODULE,HWND},
            Graphics::{Direct3D::D3D_DRIVER_TYPE_HARDWARE,Direct3D11::*,Dxgi::{Common::{DXGI_FORMAT_B8G8R8A8_UNORM,DXGI_SAMPLE_DESC},IDXGIDevice},
                Gdi::{GetMonitorInfoW,HMONITOR,MONITOR_DEFAULTTONEAREST,MONITORINFO,MonitorFromWindow}},
            System::WinRT::{Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice,IDirect3DDxgiInterfaceAccess},Graphics::Capture::IGraphicsCaptureItemInterop,
                RO_INIT_MULTITHREADED,RoInitialize},
        },
        core::{HRESULT,Interface,Result,factory},
    };

    /// A running capture of one monitor (at its desktop rectangle when started), begun under exclusion `epoch`.
    struct Live{monitor:HMONITOR,rect:[i32;4],epoch:u32,pool:Direct3D11CaptureFramePool,session:GraphicsCaptureSession,size:SizeInt32,interval:Duration}
    impl Drop for Live{fn drop(&mut self){let _=self.session.Close();let _=self.pool.Close();}}

    /// The last frame with its mip chain, and one CPU-readable texture per level read so far.
    #[derive(Default)]
    struct Chain{texture:Option<ID3D11Texture2D>,view:Option<ID3D11ShaderResourceView>,size:(u32,u32),levels:u32,staging:Vec<Option<ID3D11Texture2D>>}

    pub fn run(shared:&Shared,ctx:&egui::Context)->Result<()>{
        // SAFETY: called once on this fresh worker thread.
        unsafe{RoInitialize(RO_INIT_MULTITHREADED)?};
        let (device,context)=unsafe{
            let (mut device,mut context)=(None,None);
            D3D11CreateDevice(None,D3D_DRIVER_TYPE_HARDWARE,HMODULE::default(),D3D11_CREATE_DEVICE_BGRA_SUPPORT,None,D3D11_SDK_VERSION,Some(&mut device),None,Some(&mut context))?;
            (device.ok_or_else(windows::core::Error::empty)?,context.ok_or_else(windows::core::Error::empty)?)
        };
        let direct:IDirect3DDevice=unsafe{CreateDirect3D11DeviceFromDXGIDevice(&device.cast::<IDXGIDevice>()?)?}.cast()?;
        if !GraphicsCaptureSession::IsSupported()?{return Err(windows::core::Error::new(HRESULT(-1),"screen capture is not supported here"));}
        borderless();
        let (mut live,mut chain)=(None::<Live>,Chain::default());
        let (mut fresh,mut done):(bool,Option<f32>)=(false,None);
        // When the next read may happen, and the buffers each read reuses.
        let (mut next_read,mut scratch)=(Instant::now(),Vec::new());
        // The level and pixels of the last image blurred and handed over. Windows composes a new frame of the monitor
        // whenever anything on it changes, NetSec's own (excluded) window included, so every repaint brought a new
        // capture, a new blur, a texture upload and another repaint, about 30 times a second with nothing behind the
        // window moving. A frame whose pixels match the last one changes nothing and is dropped here.
        let mut last:Option<(u32,Vec<u8>)>=None;
        loop{
            let want={
                let mut state=shared.state.lock().expect("capture state");
                // Paused: drop the capture and sleep until something changes.
                if !state.want.is_some_and(|w|w.run||w.quit){
                    // The CPU buffers go too: at a light blur each holds a full-size frame (up to 8 MB at 1080p).
                    (live,chain,done,last,scratch)=(None,Chain::default(),None,None,Vec::new());
                    while !state.want.is_some_and(|w|w.run||w.quit){state=shared.wake.wait(state).expect("capture state");}
                }
                state.want.expect("a request")
            };
            if want.quit{return Ok(());}
            let monitor=unsafe{MonitorFromWindow(HWND(want.hwnd as *mut core::ffi::c_void),MONITOR_DEFAULTTONEAREST)};
            let rect=monitor_rect(monitor)?;
            // A new monitor, a new resolution or arrangement (the same monitor at another rectangle), or a new exclusion
            // (frames already pooled may show the window itself): start again.
            if live.as_ref().is_none_or(|l|l.monitor!=monitor||l.rect!=rect||l.epoch!=want.epoch){
                // The old capture closes before the new one opens.
                drop(live.take());(chain,done)=(Chain::default(),None);
                // The window has just been left out of capture; give the compositor a frame or two to apply that
                // before the first image is taken (it would otherwise show the window blurred into itself).
                std::thread::sleep(Duration::from_millis(60));
                live=Some(start(&direct,monitor,rect,want.epoch)?);
            }
            let live=live.as_mut().expect("a capture");
            // Windows renders capture frames no faster than the reads use them (33 ms focused, 66 ms behind other
            // windows, 100 ms on battery); best effort, as when the session starts.
            if live.interval!=want.every{
                let _=live.session.SetMinUpdateInterval(TimeSpan{Duration:(want.every.as_nanos()/100).min(i64::MAX as u128) as i64});live.interval=want.every;
            }
            let mut newest=None;
            loop{
                match live.pool.TryGetNextFrame(){
                    Ok(frame)=>{if let Some(old)=newest.replace(frame){let _=old.Close();}}
                    // windows-rs reports "no frame yet" as an error with a zero code.
                    Err(error) if error.code()==HRESULT(0)=>break,
                    Err(error)=>return Err(error),
                }
            }
            if let Some(frame)=newest{
                let content=frame.ContentSize()?;
                if content!=live.size{
                    live.pool.Recreate(&direct,DirectXPixelFormat::B8G8R8A8UIntNormalized,2,content)?;live.size=content;
                }else{
                    let texture:ID3D11Texture2D=unsafe{frame.Surface()?.cast::<IDirect3DDxgiInterfaceAccess>()?.GetInterface()?};
                    chain.take(&device,&context,&texture)?;fresh=true;
                }
                frame.Close()?;
            }
            let due=chain.texture.is_some()&&(fresh||done.is_none_or(|d|(d-want.sigma).abs()>0.25));
            let now=Instant::now();
            if due&&now>=next_read{
                let (level,rest)=level_for(want.sigma,chain.levels,lowest_level(chain.size,want.max_side));
                let mut image=chain.read(&device,&context,level)?;
                let same=done.is_some_and(|d|(d-want.sigma).abs()<=0.25)&&last.as_ref().is_some_and(|(l,raw)|*l==level&&raw.as_slice()==image.as_raw());
                if !same{
                    match &mut last{
                        Some((l,raw)) if raw.len()==image.as_raw().len()=>{*l=level;raw.copy_from_slice(image.as_raw());}
                        _=>last=Some((level,image.as_raw().to_vec())),
                    }
                    let [w,h]=image.resolution();
                    blur(image.as_raw_mut(),w,h,rest,&mut scratch);
                    if let Ok(mut state)=shared.state.lock(){state.shot=Some(Shot{image,monitor:live.rect,epoch:live.epoch});}
                    // One pass: a zero delay (`request_repaint`) makes egui run a second, identical pass after it.
                    ctx.request_repaint_after(Duration::from_millis(1));
                    // `done` is the blur of the image on screen: a dropped read leaves it, so slow slider steps add up
                    // until they pass the tolerance instead of each being forgiven.
                    done=Some(want.sigma);
                }
                fresh=false;
                // Reads keep to the asked rate even while the slider moves (every move changes the request); full-size
                // work, for a light blur, is the costliest and never comes faster than every 66 ms.
                next_read=now+if level==0{want.every.max(Duration::from_millis(66))}else{want.every};
            }
            // Wait for the next frame, a changed request, or the moment a read held back by the rate becomes due.
            let wait=if due{next_read.saturating_duration_since(Instant::now()).max(Duration::from_millis(1))}else{want.every};
            let state=shared.state.lock().expect("capture state");
            let _=shared.wake.wait_timeout_while(state,wait,|s|s.want==Some(want));
        }
    }

    /// The monitor's rectangle on the desktop, in physical pixels.
    fn monitor_rect(monitor:HMONITOR)->Result<[i32;4]>{
        let mut info=MONITORINFO{cbSize:std::mem::size_of::<MONITORINFO>() as u32,..Default::default()};
        unsafe{GetMonitorInfoW(monitor,&mut info).ok()?};
        let r=info.rcMonitor;
        Ok([r.left,r.top,r.right,r.bottom])
    }

    /// Asks once for capture without the yellow screen border (granted to desktop apps without a prompt); best effort.
    fn borderless(){
        let Ok(request)=GraphicsCaptureAccess::RequestAccessAsync(GraphicsCaptureAccessKind::Borderless) else{return};
        let began=Instant::now();
        while request.Status().is_ok_and(|s|s.0==0)&&began.elapsed()<Duration::from_secs(2){std::thread::sleep(Duration::from_millis(10));}
        let _=request.GetResults();
    }

    fn start(direct:&IDirect3DDevice,monitor:HMONITOR,rect:[i32;4],epoch:u32)->Result<Live>{
        let item:GraphicsCaptureItem=unsafe{factory::<GraphicsCaptureItem,IGraphicsCaptureItemInterop>()?.CreateForMonitor(monitor)?};
        let size=item.Size()?;
        let pool=Direct3D11CaptureFramePool::CreateFreeThreaded(direct,DirectXPixelFormat::B8G8R8A8UIntNormalized,2,size)?;
        let session=pool.CreateCaptureSession(&item)?;
        let _=session.SetIsCursorCaptureEnabled(false);
        let _=session.SetIsBorderRequired(false);
        let _=session.SetMinUpdateInterval(TimeSpan{Duration:33*10_000});
        session.StartCapture()?;
        Ok(Live{monitor,rect,epoch,pool,session,size,interval:Duration::from_millis(33)})
    }

    impl Chain{
        /// Copies a captured frame into the mip-chained texture (made to its size) and builds the smaller levels.
        fn take(&mut self,device:&ID3D11Device,context:&ID3D11DeviceContext,frame:&ID3D11Texture2D)->Result<()>{
            let mut desc=D3D11_TEXTURE2D_DESC::default();
            unsafe{frame.GetDesc(&mut desc)};
            if self.texture.is_none()||self.size!=(desc.Width,desc.Height){
                *self=Chain::default();
                let chained=texture(device,desc.Width,desc.Height,0,D3D11_USAGE_DEFAULT,(D3D11_BIND_SHADER_RESOURCE.0|D3D11_BIND_RENDER_TARGET.0) as u32,0,D3D11_RESOURCE_MISC_GENERATE_MIPS.0 as u32)?;
                let mut view=None;
                unsafe{device.CreateShaderResourceView(&chained,None,Some(&mut view))?};
                self.levels=32-desc.Width.max(desc.Height).leading_zeros();
                self.staging=vec![None;self.levels as usize];
                (self.texture,self.view,self.size)=(Some(chained),view,(desc.Width,desc.Height));
            }
            let (Some(chained),Some(view))=(&self.texture,&self.view) else{return Ok(())};
            unsafe{
                context.CopySubresourceRegion(chained,0,0,0,0,frame,0,None);
                context.GenerateMips(view);
            }
            Ok(())
        }

        /// Reads one level back as an opaque image (BGRA swapped to RGBA straight into the image's own pixels).
        fn read(&mut self,device:&ID3D11Device,context:&ID3D11DeviceContext,level:u32)->Result<egui::ColorImage>{
            let (w,h)=((self.size.0>>level).max(1),(self.size.1>>level).max(1));
            // Only the level being read keeps its staging copy; the slider rarely returns to an old level.
            for (i,s) in self.staging.iter_mut().enumerate(){if i!=level as usize{*s=None;}}
            let slot=&mut self.staging[level as usize];
            if slot.is_none(){*slot=Some(texture(device,w,h,1,D3D11_USAGE_STAGING,0,D3D11_CPU_ACCESS_READ.0 as u32,0)?);}
            let (Some(staging),Some(chained))=(slot.as_ref(),&self.texture) else{return Err(windows::core::Error::empty())};
            let row=w as usize*4;
            let mut image=egui::ColorImage::filled([w as usize,h as usize],egui::Color32::BLACK);
            let out=image.as_raw_mut();
            unsafe{
                context.CopySubresourceRegion(staging,0,0,0,0,chained,level,None);
                let mut mapped=D3D11_MAPPED_SUBRESOURCE::default();
                context.Map(staging,0,D3D11_MAP_READ,0,Some(&mut mapped))?;
                for (y,dst) in out.chunks_exact_mut(row).enumerate(){
                    // SAFETY: the mapped level holds `h` rows of at least `row` bytes, `RowPitch` apart.
                    let src=std::slice::from_raw_parts((mapped.pData as *const u8).add(y*mapped.RowPitch as usize),row);
                    for (d,s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)){d[0]=s[2];d[1]=s[1];d[2]=s[0];}
                }
                context.Unmap(staging,0);
            }
            Ok(image)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn texture(device:&ID3D11Device,w:u32,h:u32,mips:u32,usage:D3D11_USAGE,bind:u32,cpu:u32,misc:u32)->Result<ID3D11Texture2D>{
        let desc=D3D11_TEXTURE2D_DESC{Width:w,Height:h,MipLevels:mips,ArraySize:1,Format:DXGI_FORMAT_B8G8R8A8_UNORM,SampleDesc:DXGI_SAMPLE_DESC{Count:1,Quality:0},
            Usage:usage,BindFlags:bind,CPUAccessFlags:cpu,MiscFlags:misc};
        let mut out=None;
        unsafe{device.CreateTexture2D(&desc,None,Some(&mut out))?};
        out.ok_or_else(windows::core::Error::empty)
    }
}

#[cfg(test)]mod tests{
    use super::*;

    #[test]fn the_blur_runs_only_between_clear_and_matte_in_modern(){
        assert!(wanted(1.0,0.6));assert!(wanted(0.3,0.01));
        assert!(!wanted(1.0,0.0),"Clear");assert!(!wanted(1.0,1.0),"Matte");
        assert!(!wanted(0.0,0.6),"Legacy");
    }

    /// The level leaves at least 1.5 pixels of blur to finish (so the scaled-up image is smooth), and the total comes
    /// back to the requested strength.
    #[test]fn the_mip_level_leaves_a_smooth_remainder(){
        assert_eq!(level_for(0.0,11,0),(0,0.0));
        let (level,rest)=level_for(1.0,11,0);assert_eq!(level,0);assert!((rest-1.0).abs()<1e-6);
        for sigma in [3.0f32,7.5,20.0,37.5,45.0]{
            let (level,rest)=level_for(sigma,11,0);
            let scale=(1u32<<level) as f32;
            assert!(level>0&&sigma/scale>=1.5&&sigma/(2.0*scale)<1.5,"sigma {sigma}: level {level}");
            assert!(((rest*rest+0.25).sqrt()*scale-sigma).abs()<1e-3,"sigma {sigma}: {rest}");
        }
        assert_eq!(level_for(37.5,11,0).0,4);
        assert_eq!(level_for(500.0,3,0).0,2,"never past the last level");
    }

    /// A monitor wider than the renderer's texture limit (a spanned 11520-pixel display) is never read back whole: a
    /// light blur starts at the first level that fits, with what blur is left to do there.
    #[test]fn the_read_level_fits_the_texture_limit(){
        assert_eq!(lowest_level((1920,1080),8192),0);
        assert_eq!(lowest_level((11520,2160),8192),1);
        assert_eq!(lowest_level((40000,2160),8192),3);
        assert_eq!(level_for(1.0,14,1),(1,0.0),"too little blur for that level: none is added");
        let (level,rest)=level_for(4.0,14,1);assert_eq!(level,1);assert!((rest-(4.0f32-0.25).sqrt()).abs()<1e-5);
        assert_eq!(level_for(40.0,14,1).0,4,"a heavy blur picks its own level as before");
    }

    /// The reference: three box blurs each way, one pixel and channel at a time with clamped edges (the first version).
    fn reference_blur(rgba:&mut [u8],w:usize,h:usize,sigma:f32){
        for size in box_sizes(sigma){
            let r=(size-1) as isize/2;
            for horizontal in [true,false]{
                let src=rgba.to_vec();
                for y in 0..h{for x in 0..w{for c in 0..3{
                    let mut sum=0u32;
                    for k in -r..=r{
                        let (sx,sy)=if horizontal{((x as isize+k).clamp(0,w as isize-1) as usize,y)}else{(x,(y as isize+k).clamp(0,h as isize-1) as usize)};
                        sum+=src[(sy*w+sx)*4+c] as u32;
                    }
                    let div=(2*r+1) as u32;rgba[(y*w+x)*4+c]=((sum+div/2)/div) as u8;
                }rgba[(y*w+x)*4+3]=255;}}
            }
        }
    }

    /// The sliding sums give exactly the reference result, single-threaded and split over threads (a 600 × 500 image).
    #[test]fn the_fast_blur_matches_the_reference_exactly(){
        for (w,h,sigma) in [(37usize,23usize,2.2f32),(5,3,6.0),(600,500,3.1)]{
            let src=image(w,h,|x,y|[(x*7+y*3) as u8,(x*x+y*11) as u8,((x^y)*5) as u8]);
            let (mut fast,mut slow,mut scratch)=(src.clone(),src.clone(),Vec::new());
            blur(&mut fast,w,h,sigma,&mut scratch);reference_blur(&mut slow,w,h,sigma);
            assert!(fast==slow,"{w}x{h} sigma {sigma}");
        }
    }

    fn image(w:usize,h:usize,f:impl Fn(usize,usize)->[u8;3])->Vec<u8>{
        let mut out=Vec::with_capacity(w*h*4);
        for y in 0..h{for x in 0..w{let [r,g,b]=f(x,y);out.extend([r,g,b,255]);}}
        out
    }

    #[test]fn the_blur_keeps_flat_colour_and_spreads_a_point_like_a_gaussian(){
        let (w,h)=(41,9);
        let mut scratch=Vec::new();
        let mut flat=image(w,h,|_,_|[30,140,220]);let before=flat.clone();
        blur(&mut flat,w,h,4.0,&mut scratch);assert_eq!(flat,before);
        // A bright column: its spread across x matches sigma, sums are kept, and it stays centred.
        let sigma=3.0;
        let mut line=image(w,h,|x,_|if x==20{[255,255,255]}else{[0,0,0]});
        blur(&mut line,w,h,sigma,&mut scratch);
        let row:Vec<f32>=(0..w).map(|x|line[(4*w+x)*4] as f32).collect();
        let total:f32=row.iter().sum();
        assert!((total-255.0).abs()<12.0,"{total}");
        let mean=row.iter().enumerate().map(|(x,v)|x as f32*v).sum::<f32>()/total;
        let variance=row.iter().enumerate().map(|(x,v)|(x as f32-mean).powi(2)*v).sum::<f32>()/total;
        assert!((mean-20.0).abs()<0.2,"{mean}");
        assert!((variance.sqrt()-sigma).abs()<0.4,"{}",variance.sqrt());
        assert!(line.chunks_exact(4).all(|p|p[3]==255));
    }

    /// The window's client area maps to its part of the monitor; past the monitor's edge it is clipped (that part gets
    /// the tint only), and a window on another monitor gets nothing.
    #[test]fn the_capture_lines_up_with_the_window(){
        let monitor=[0,0,1920,1080];
        let (rect,uv)=placement([100,50],[800,600],monitor,1.25).unwrap();
        assert_eq!(rect,Rect::from_min_max(Pos2::ZERO,Pos2::new(640.0,480.0)));
        assert!((uv.min.x-100.0/1920.0).abs()<1e-6&&(uv.max.y-650.0/1080.0).abs()<1e-6);
        let (rect,uv)=placement([1500,-100],[800,600],monitor,1.0).unwrap();
        assert_eq!(rect,Rect::from_min_max(Pos2::new(0.0,100.0),Pos2::new(420.0,600.0)));
        assert_eq!((uv.max.x,uv.min.y),(1.0,0.0));
        assert!(placement([2000,0],[800,600],monitor,1.0).is_none());
        // A monitor left of the primary one has negative coordinates.
        let (_,uv)=placement([-1800,0],[800,600],[-1920,0,0,1080],1.0).unwrap();
        assert!((uv.min.x-120.0/1920.0).abs()<1e-6);
    }
}
