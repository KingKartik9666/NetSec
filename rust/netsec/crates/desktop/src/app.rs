//! The window: the frameless chrome (title bar, aurora backdrop, floating header), the boot screen until the runtime
//! is ready, then the five pages with page transitions; the theme wave; the exit confirmation; battery saver and
//! reduced motion.
use crate::{backdrop,boot::{self,Boot,Decision,Phase,StepState},bridge::{Bridge,Task},chrome,motion,pack::{LanguagePack,Snapshot,Status},platform,prefs,
    screens::{self,Cx,Go,Page},theme::{self,Theme,size},usage::Usage,widgets::{self,Tone}};
use egui::{Align,Color32,Frame,LayerId,Layout,Margin,Order,Pos2,RichText,Stroke,Vec2,ViewportCommand};
use serde_json::{Value,json};
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}},time::{Duration,Instant}};

const TIPS:[&str;4]=[
    "Everything runs on this PC. Captures, results and explanations stay on your device.",
    "Live monitoring starts only when you press Start, and stops when you close NetSec.",
    "Written explanations are checked sentence by sentence against the stored evidence.",
    "Every detector result comes with its own XAI evidence, with or without the language pack.",
];

#[derive(PartialEq,Eq,Clone,Copy)]
enum Exit{None,Asking,Closing}

/// Page change: the outgoing page, frozen as a screenshot, fades and diffuses where it is (no drift, so nothing blurs
/// while it moves) over 220 ms; 40 ms in, the new page pops in place (fade, scale .985 to 1) over 240 ms.
use motion::tokens::{PAGE_OUT,PAGE_DELAY,PAGE_IN};
/// The incoming page's starting scale (a pop, about the visible viewport's centre).
const PAGE_FROM:f32=0.985;
/// The Legacy look's theme wave: the new theme spreads in a circle from the theme button over 0.8 s. (Modern spreads
/// as a soft gradient instead: see `spread`.)
const WAVE:f64=0.8;
/// Boot to workspace (owner, 16 Dec: slower, so loading never looks like a jump). Once the runtime is ready the ring
/// finishes, holds `ARRIVE_HOLD`, and the boot column fades and diffuses in place over `ARRIVE_OUT`. The workspace then makes
/// a gentler first entrance: `ARRIVE_DELAY` hidden (its first and heaviest frame, about 13 ms, renders unseen), then a
/// fade and rise over `ARRIVE_IN`, header included, with no sideways slide.
const ARRIVE_HOLD:f64=0.25;
const ARRIVE_OUT:f64=0.45;
const ARRIVE_DELAY:f64=0.15;
const ARRIVE_IN:f64=1.2;
/// Reduced motion: plain fades instead.
const FADE_IN:f64=0.2;
const FADE_OUT:f64=0.16;
const WAVE_FADE:f64=0.2;
/// Battery saver in the Modern look, and a see-through Legacy frame (a look change still easing): the theme change
/// crossfades over this long.
const MODERN_THEME_FADE:f64=0.25;
/// The boot column's diffusion as it leaves, in points.
const ARRIVE_DIFFUSE:f32=6.0;
/// When the language pack's hash pass starts, counted from the runtime hand-off: after ARRIVE_HOLD+ARRIVE_OUT+ARRIVE_DELAY+ARRIVE_IN (2.05 s) and a margin.
const VERIFY_AFTER:Duration=Duration::from_secs(3);
/// A change of look eases the page between opaque and the Modern tint over this long.
const LOOK_EASE:f32=0.35;

/// Why Modern cannot be shown right now (see `platform::modern_blocker`).
fn look_blocker(build:u32,composited:bool)->Option<&'static str>{
    platform::modern_blocker(build,platform::transparency_effects(),platform::high_contrast(),composited)
}

type ShotSlot=Arc<std::sync::Mutex<Option<Arc<egui::ColorImage>>>>;
fn shot_slot(ctx:&egui::Context)->ShotSlot{
    let shot:ShotSlot=Default::default();let (slot,repaint)=(shot.clone(),ctx.clone());
    ctx.request_screenshot(move|image|{*slot.lock().expect("screenshot slot")=Some(image);repaint.request_repaint();});
    shot
}
/// A press below `below` (the title bar's bottom): the theme wave takes it.
fn wave_swallows(event:&egui::Event,below:f32)->bool{
    matches!(event,egui::Event::PointerButton{pos,pressed:true,..} if pos.y>=below)
}
struct PendingTheme{preference:prefs::Theme,origin:Pos2,shot:ShotSlot,asked:f64,work:Option<std::thread::JoinHandle<Prepared>>}
/// The captured old frame, made ready off the UI thread: on the GPU with its blur levels (Modern's spread), or as an
/// image for egui (the crossfade, the tint taken out where the frame sees through).
enum Prepared{Spread(crate::spread::Old),Native(crate::native_texture::Texture),Image(egui::ColorImage)}
struct Wave{old:OldFrame,origin:Pos2,started:f64}
/// The frame before the theme change: a texture under Legacy's circle, or on the GPU for Modern's spread.
enum OldFrame{Texture(Level),Spread(Spreading)}
/// Modern's spread, fixed when it starts: its length, whether it moves (a spread) or only fades, the old frame's
/// blur, what the live frame looked like (scroll, zoom, window position), and when an early finish began.
struct Spreading{old:crate::spread::Old,length:f64,moving:bool,sigma:f32,scroll:f32,ppp:f32,window:Option<Pos2>,finish:Option<f64>}
impl Wave{
    fn spreads(&self)->bool{matches!(self.old,OldFrame::Spread(_))}
    /// Finishes a spread early with a short fade (anything else ignores this).
    fn finish(&mut self,now:f64){if let OldFrame::Spread(s)=&mut self.old{s.finish.get_or_insert(now);}}
}
/// An early finish of Modern's spread fades the rest of the old frame out over this long.
const SPREAD_FINISH:f64=0.15;
/// Input that ends Modern's spread early: it never drops input, but nothing may move under the frozen frame.
fn interrupts_spread(event:&egui::Event)->bool{
    matches!(event,egui::Event::PointerButton{pressed:true,..}|egui::Event::MouseWheel{..}|egui::Event::Key{pressed:true,..}
        |egui::Event::Zoom(_)|egui::Event::Text(_)|egui::Event::Paste(_))
}
fn window_position(ctx:&egui::Context)->Option<Pos2>{ctx.input(|i|i.viewport().outer_rect.map(|r|r.min))}
/// `after_spread`: asked during Modern's spread, so the capture waits until the spread has finished.
struct PendingPage{go:Go,shot:Option<ShotSlot>,asked:f64,after_spread:bool,work:Option<PageWork>}
/// The outgoing page being prepared off the UI thread: the tint removal and the blur pyramid cost several
/// milliseconds on a full frame, which, landing with the new page's first layout, dropped a frame or two at 144 Hz.
/// The page changes on the first frame after it finishes (the current page stays live until then).
struct PageWork{job:std::thread::JoinHandle<PageOut>,fade:bool,cap:Option<f32>}
/// The prepared outgoing page: where it sits and its pyramid levels, each with the texture coordinate where the region
/// ends. The worker uploads the levels itself when it can (see `native_texture`); otherwise egui uploads the images.
struct PageOut{rect:egui::Rect,levels:Vec<(Level,egui::Vec2)>}
enum Level{Native(crate::native_texture::Texture),Image(egui::ColorImage),Managed(egui::TextureHandle)}
impl Level{
    /// The texture to draw; images become managed textures when the page changes.
    fn id(&self)->egui::TextureId{match self{Level::Native(t)=>t.id(),Level::Managed(t)=>t.id(),Level::Image(_)=>egui::TextureId::default()}}
}
/// The frozen outgoing page: the screenshot region below the header (`crop`), as a blur pyramid (full resolution
/// first, each with the texture coordinate where the region ends). It never moves.
struct Outgoing{levels:Vec<(Level,egui::Vec2)>,crop:egui::Rect,started:f64,
    /// Reduced motion: a plain 160 ms fade, no diffusion.
    fade:bool,
    /// Taken over Modern's blurred capture (the frame holds the blurred desktop): the page diffuses no further than the
    /// desktop already is, so only its content visibly leaves. Points; `None` otherwise.
    cap:Option<f32>}
/// The outgoing page diffuses to σ 10 points (15 pixels at 150 %); halvings down to 1/32 cover it.
const BLUR_HALVINGS:usize=5;

pub struct NetSecApp{
    rt:Arc<tokio::runtime::Runtime>,data:PathBuf,usage:Usage,preference:prefs::Theme,root:Result<PathBuf,String>,
    pack:Option<LanguagePack>,skip_pack:bool,boot:Option<Boot>,bridge:Option<Bridge>,
    page:Page,home:screens::home::State,analysis:screens::analysis::State,live:screens::live::State,
    settings:screens::settings::State,help:screens::help::State,
    catalog:Value,samples:Value,catalog_task:Option<Task<Result<(Value,Value),String>>>,catalog_error:String,
    exit:Exit,allow_close:Arc<AtomicBool>,power_saver:bool,power_checked:Instant,motion:bool,started:Instant,
    nav:chrome::Nav,scroll_y:f32,wheel:motion::WheelGlide,wheel_to:Option<f32>,header_bottom:f32,backdrop:backdrop::Backdrop,
    pending_page:Option<PendingPage>,outgoing:Option<Outgoing>,entered:f64,to_top:bool,
    pending_theme:Option<PendingTheme>,wave:Option<Wave>,restyle:bool,
    /// Whether Modern's theme spread has its GPU pipelines (the wgpu renderer is up).
    spread:bool,
    /// When the exit dialog began to leave (it fades and diffuses out before it is gone).
    exit_leaving:Option<f64>,
    /// The boot ring's shown progress (eased toward the real value), when the boot column began to leave, whether the
    /// workspace has taken over, and whether its entrance is the first (gentler) one.
    ring:f32,outro:Option<f64>,arrived:bool,first_entry:bool,
    /// The saved look, whether the renderer can show a see-through window (DirectX 12 composition), why Modern is
    /// unavailable (rechecked every 2 s while focused), the Windows build, the see-through amount shown (0 Legacy, 1
    /// Modern; eases on a change), and which palette egui's styles carry.
    look:prefs::Look,composited:bool,build:u32,blocker:Option<&'static str>,blocker_checked:f64,clear:f32,clear_last:Option<f64>,
    styled_modern:bool,
    /// Modern's Glass slider, 0 (Clear) to 1 (Matte); the blurred capture of the screen behind the window, the window's
    /// handle, and whether last frame's capture was drawn and covered the whole window.
    glass:f32,behind:crate::capture::Behind,window:Option<isize>,drawn_behind:bool,covered:bool,
    /// When the Glass value last changed and has not been saved yet.
    glass_changed:Option<f64>,
    #[cfg(debug_assertions)]shots:Option<crate::devshots::DevShots>,
    /// Debug builds: the frame-time log (`NETSEC_DEV_FRAMETIMES`) and the scripted performance run (`NETSEC_DEV_PERF`).
    #[cfg(debug_assertions)]frames:Option<crate::devshots::FrameLog>,
    #[cfg(debug_assertions)]perf:Option<crate::devshots::Perf>,
}

impl NetSecApp{
    pub fn new(cc:&eframe::CreationContext<'_>,usage:Usage)->Self{
        crate::trace::mark(&format!("renderer ready on {}, app setup begins",cc.wgpu_render_state.as_ref().map_or("no adapter".into(),|s|{let a=s.adapter.get_info();format!("{} ({:?}, {:?})",a.name,a.backend,a.device_type)})));
        let ctx=cc.egui_ctx.clone();
        theme::install_fonts(&ctx);
        // Chromium's wheel distance: 100 points per notch at Windows' default 3 lines (egui's native default is 40).
        let lines=platform::wheel_lines();
        ctx.options_mut(|o|o.input_options.line_scroll_speed=100.0*lines as f32/3.0);
        let data=crate::paths::data_dir();let preference=prefs::load(&data);let look=prefs::load_look(&data);let glass=prefs::load_glass(&data);
        let composited=cc.wgpu_render_state.as_ref().is_some_and(|s|s.adapter.get_info().backend==eframe::wgpu::Backend::Dx12);
        // Modern (and so its theme spread) needs DirectX 12; other renderers keep the plain crossfade.
        let spread=composited&&cc.wgpu_render_state.as_ref().is_some_and(|s|{crate::spread::install(s);true});
        let build=platform::windows_build();
        let blocker=look_blocker(build,composited);
        let modern=look==prefs::Look::Modern&&blocker.is_none();
        theme::apply(&ctx,preference,modern);
        let rt=Arc::new(tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().thread_name("netsec-runtime").build().expect("Create the analysis executor"));
        let root=crate::paths::runtime_root();
        let pack=root.as_ref().ok().map(|root|{let repaint=ctx.clone();LanguagePack::new(crate::pack::Config::new(root.clone(),data.clone()),move||repaint.request_repaint())});
        let mut app=Self{rt,data,usage,preference,root,pack,skip_pack:false,boot:None,bridge:None,page:Page::Home,
            home:Default::default(),analysis:Default::default(),live:Default::default(),settings:Default::default(),help:Default::default(),
            catalog:json!({"models":[],"schema":{"feature_names":[]}}),samples:json!({"samples":[]}),catalog_task:None,catalog_error:String::new(),
            exit:Exit::None,allow_close:Arc::new(AtomicBool::new(false)),power_saver:platform::on_battery(),power_checked:Instant::now(),
            motion:platform::animations_enabled(),started:Instant::now(),
            nav:Default::default(),scroll_y:0.0,wheel:Default::default(),wheel_to:None,header_bottom:chrome::TITLE_BAR+chrome::HEADER,backdrop:Default::default(),
            pending_page:None,outgoing:None,entered:f64::NEG_INFINITY,to_top:false,pending_theme:None,wave:None,restyle:false,spread,exit_leaving:None,
            ring:0.0,outro:None,arrived:false,first_entry:false,
            look,composited,build,blocker,blocker_checked:0.0,clear:if modern{1.0}else{0.0},clear_last:None,styled_modern:modern,
            glass,behind:Default::default(),window:platform::window_id(cc),drawn_behind:false,covered:false,glass_changed:None,
            #[cfg(debug_assertions)]shots:crate::devshots::DevShots::from_env(),
            #[cfg(debug_assertions)]frames:crate::devshots::FrameLog::from_env(),
            #[cfg(debug_assertions)]perf:crate::devshots::Perf::from_env()};
        if composited{platform::clear_window_surface(cc);}
        platform::style_window(cc,theme::resolves_dark(&ctx,preference));
        platform::watch_moves(cc,&ctx);
        app.start_boot(&ctx);
        crate::trace::mark("app setup done");
        app
    }

    /// Switches the theme. With motion on, the current frame is captured first and the new theme spreads from
    /// `origin` over it; otherwise it switches at once.
    fn request_theme(&mut self,ctx:&egui::Context,preference:prefs::Theme,origin:Pos2,t:&Theme){
        if preference==self.preference||self.pending_theme.is_some(){return;}
        if theme::resolves_dark(ctx,preference)!=t.dark{
            // Legacy's wave ends at once (its ring would freeze into the capture). Modern's spread keeps painting, so the
            // capture holds exactly the mix on screen and the next spread starts from it.
            if !self.wave.as_ref().is_some_and(Wave::spreads){self.wave=None;}
            self.pending_theme=Some(PendingTheme{preference,origin,shot:shot_slot(ctx),asked:ctx.input(|i|i.time),work:None});
        }else{self.apply_theme(ctx,preference);}
    }

    fn apply_theme(&mut self,ctx:&egui::Context,preference:prefs::Theme){
        self.preference=preference;theme::apply(ctx,preference,self.styled_modern);self.restyle=true;
        let data=self.data.clone();prefs::later(move||{let _=prefs::save(&data,preference);});
    }

    /// Starts the wave once the captured frame arrives (or switches plainly if it never does).
    fn advance_theme(&mut self,ctx:&egui::Context,render:Option<&eframe::egui_wgpu::RenderState>){
        if self.pending_theme.is_none(){return;}
        let now=ctx.input(|i|i.time);
        let t=self.theme(ctx);let moving=t.moves();
        let Some(pending)=&mut self.pending_theme else{return};
        if pending.work.is_none(){
            let Some(image)=pending.shot.lock().expect("theme shot").take() else{
                if now-pending.asked>0.5{let preference=pending.preference;self.pending_theme=None;self.apply_theme(ctx,preference);}else{ctx.request_repaint();}
                return;
            };
            // The blur levels (or the untinted copy) take a few milliseconds: a worker makes them while the frame holds
            // still, so the change starts on time. Modern mixes the frames exactly on the GPU, tint and all, so its frame
            // goes up untouched; see-through, the crossfade's frame holds the old theme's tint over the desktop, and the
            // new page paints its own tint under it: the old tint comes out so the two do not stack into a darker frame.
            let uploader=if self.styled_modern&&self.spread{render.and_then(crate::spread::uploader)}else{None};
            let native=render.map(crate::native_texture::Uploader::new);
            let levels=if moving{crate::spread::LEVELS}else{1};
            let tint=t.see_through().then(||t.page());
            let prepare=move||match uploader.and_then(|u|u.upload(&image,levels)){
                Some(old)=>Prepared::Spread(old),
                None=>{
                    let mut image=Arc::unwrap_or_clone(image);if let Some(tint)=tint{motion::remove_tint(&mut image,tint);}
                    match native.and_then(|u|u.upload(&image,"netsec-theme-wave")){Some(texture)=>Prepared::Native(texture),None=>Prepared::Image(image)}
                }
            };
            match std::thread::Builder::new().name("netsec-theme-old".into()).spawn(prepare){
                Ok(job)=>{pending.work=Some(job);ctx.request_repaint();return;}
                // No thread: the old theme switches plainly.
                Err(_)=>{let preference=pending.preference;self.pending_theme=None;self.apply_theme(ctx,preference);return;}
            }
        }
        if pending.work.as_ref().is_some_and(|w|!w.is_finished()){ctx.request_repaint();return;}
        let Some(PendingTheme{preference,origin,work:Some(job),..})=self.pending_theme.take() else{return};
        let old=match job.join(){
            Ok(Prepared::Spread(old))=>{
                let length=if moving{crate::spread::SPREAD}else if t.motion{MODERN_THEME_FADE}else{WAVE_FADE};
                // Where the frame holds the blurred desktop, the old theme diffuses no further than it (as page changes do).
                let sigma=if !moving{0.0}else if self.drawn_behind&&t.clear>=1.0{crate::spread::SIGMA.min(theme::glass_blur(t.glass))}else{crate::spread::SIGMA};
                Some(OldFrame::Spread(Spreading{old,length,moving,sigma,scroll:self.scroll_y,ppp:ctx.pixels_per_point(),window:window_position(ctx),finish:None}))
            },
            Ok(Prepared::Native(texture))=>Some(OldFrame::Texture(Level::Native(texture))),
            Ok(Prepared::Image(image))=>Some(OldFrame::Texture(Level::Managed(ctx.load_texture("netsec-theme-wave",image,egui::TextureOptions::LINEAR)))),
            Err(_)=>None,
        };
        self.apply_theme(ctx,preference);
        if let Some(old)=old{self.wave=Some(Wave{old,origin,started:now});}
    }

    /// The theme wave. Legacy: inside the growing circle the new theme is live; outside, the frozen old frame; an
    /// iridescent ring rides the edge. Modern: the new theme spreads from the button to the borders as a wide soft
    /// gradient while the old one diffuses away (`spread`). Reduced motion: a 200 ms crossfade; battery saver (and a
    /// see-through Legacy frame): a 250 ms one.
    fn paint_wave(&mut self,ctx:&egui::Context,t:&Theme){
        let (scroll,styled_modern)=(self.scroll_y,self.styled_modern);
        let Some(wave)=&mut self.wave else{return};
        let now=ctx.input(|i|i.time);
        let screen=ctx.content_rect();
        if let OldFrame::Spread(s)=&mut wave.old{
            let ppp=ctx.pixels_per_point();
            // Anything that moves the live frame under the frozen one (a scroll, zoom, resize or moved window, or a
            // change of look or of motion setting) finishes the spread with a short fade: no ghost, no cut.
            let fits=s.old.size().iter().zip([screen.width(),screen.height()]).all(|(&px,pt)|((pt*ppp).round()-px as f32).abs()<=1.0);
            if !fits||ppp!=s.ppp||(scroll-s.scroll).abs()>0.5||window_position(ctx)!=s.window||!styled_modern||t.moves()!=s.moving{s.finish.get_or_insert(now);}
            let p=((now-wave.started)/s.length) as f32;
            let f=s.finish.map_or(0.0,|at|((now-at)/SPREAD_FINISH) as f32);
            if p>=1.0||f>=1.0{self.wave=None;return;}
            let frame=if s.moving{crate::spread::Frame::spreading(screen,wave.origin,p,s.sigma)}else{crate::spread::Frame::fading(motion::ease_ui(p))};
            let frame=frame.finishing(motion::ease_ui(f));
            ctx.layer_painter(LayerId::new(Order::Debug,egui::Id::unique("netsec-theme-spread"))).add(crate::spread::shape(screen,&s.old,ppp,frame));
            ctx.request_repaint();return;
        }
        let OldFrame::Texture(texture)=&wave.old else{return};
        let painter=ctx.layer_painter(LayerId::new(Order::Foreground,egui::Id::unique("netsec-theme-wave")));
        if !t.moves()||t.see_through(){
            let p=((now-wave.started)/if t.motion{MODERN_THEME_FADE}else{WAVE_FADE}) as f32;
            if p>=1.0{self.wave=None;return;}
            let mut mesh=egui::Mesh::with_texture(texture.id());
            mesh.add_rect_with_uv(screen,egui::Rect::from_min_max(Pos2::ZERO,Pos2::new(1.0,1.0)),Color32::WHITE.gamma_multiply(1.0-motion::ease_ui(p)));
            painter.add(egui::Shape::mesh(mesh));ctx.request_repaint();return;
        }
        let p=((now-wave.started)/WAVE) as f32;
        if p>=1.0{self.wave=None;return;}
        let o=wave.origin;
        let reach=((o.x-screen.left()).max(screen.right()-o.x)).hypot((o.y-screen.top()).max(screen.bottom()-o.y));
        let radius=motion::wave(p)*(reach+48.0).ceil();
        painter.add(motion::texture_outside_circle(texture.id(),screen,o,radius));
        painter.add(motion::wave_ring(o,radius,p));
        ctx.request_repaint();
    }

    /// Begins navigation. The current frame is captured first; the switch happens when it arrives, and the capture
    /// becomes the outgoing page (it fades and diffuses in place, or with reduced motion simply fades).
    fn navigate(&mut self,ctx:&egui::Context,go:Go,_t:&Theme){
        if go.page==self.page&&self.pending_page.is_none(){
            if go.input.is_some(){self.switch_page(ctx,go);}else{self.to_top=true;}
            return;
        }
        // A newer navigation during a transition keeps the old outgoing page on screen until the new capture arrives:
        // that capture holds it, partly faded, so the hand-over is seamless instead of a one-frame cut.
        // Reduced motion still crossfades (web: the old page fades over 160 ms), so it captures the frame too.
        // During Modern's theme spread the capture waits for it to finish (a short fade), so it holds one theme,
        // header and title bar included.
        let now=ctx.input(|i|i.time);
        let after_spread=match &mut self.wave{Some(wave) if wave.spreads()=>{wave.finish(now);true},_=>false};
        let shot=(!after_spread).then(||shot_slot(ctx));
        self.pending_page=Some(PendingPage{go,shot,asked:now,after_spread,work:None});
    }

    /// Completes a pending navigation once its screenshot has arrived (or after 0.3 s if it never does).
    fn advance_page(&mut self,ctx:&egui::Context,render:Option<&eframe::egui_wgpu::RenderState>){
        if self.pending_page.is_none(){return;}
        let now=ctx.input(|i|i.time);
        let t=self.theme(ctx);let (header_bottom,drawn_behind)=(self.header_bottom,self.drawn_behind);
        let Some(pending)=&mut self.pending_page else{return};
        if pending.after_spread{
            if !self.wave.as_ref().is_some_and(Wave::spreads){pending.after_spread=false;pending.shot=Some(shot_slot(ctx));pending.asked=now;}
            ctx.request_repaint();return;
        }
        if pending.work.is_none(){
            let image=pending.shot.as_ref().and_then(|s|s.lock().expect("page shot").take());
            let ready=pending.shot.is_none()||image.is_some()||now-pending.asked>0.3;
            if !ready{ctx.request_repaint();return;}
            if let Some(image)=image{
                let screen=ctx.content_rect();
                // Diffusion (and its blur pyramid) is movement-class work: reduced motion and power saver get the plain fade.
                let fade=!t.moves();
                // See-through: the frame already holds the page tint, which the new page paints again under it.
                let tint=t.see_through().then(||t.page());
                let region=egui::Rect::from_min_max(Pos2::new(screen.left(),header_bottom),screen.max);
                let ppp=ctx.pixels_per_point();
                let uploader=render.map(crate::native_texture::Uploader::new);
                // Reduced motion only fades, so it needs no blur levels.
                let prepare=move||{
                    let image=match tint{Some(tint)=>{let mut owned=Arc::unwrap_or_clone(image);motion::remove_tint(&mut owned,tint);Arc::new(owned)},None=>image};
                    let pyramid=motion::blur_pyramid(&image,region,ppp,if fade{0}else{BLUR_HALVINGS});
                    drop(image);
                    let levels=pyramid.levels.into_iter().enumerate().map(|(k,(level,uv))|{
                        let native=uploader.as_ref().and_then(|u|u.upload(&level,&format!("netsec-page-out-{k}")));
                        (native.map_or(Level::Image(level),Level::Native),uv)
                    }).collect();
                    PageOut{rect:pyramid.rect,levels}
                };
                // Any part of the frame that holds the blurred capture of the desktop caps the diffusion (blurring it further
                // would visibly change the background under the page).
                let cap=(drawn_behind&&t.clear>=1.0).then(||theme::glass_blur(t.glass));
                match std::thread::Builder::new().name("netsec-page-out".into()).spawn(prepare){
                    Ok(job)=>{pending.work=Some(PageWork{job,fade,cap});ctx.request_repaint();return;}
                    // No thread: the page changes without the outgoing snapshot, as when the capture never arrives.
                    Err(_)=>{}
                }
            }
        }else if pending.work.as_ref().is_some_and(|w|!w.job.is_finished()){ctx.request_repaint();return;}
        let go=pending.go;let work=pending.work.take();self.pending_page=None;
        // A spread that began while the capture was on its way: its old frame must not ghost over the next page.
        if self.wave.as_ref().is_some_and(Wave::spreads){self.wave=None;}
        if let Some(PageWork{job,fade,cap})=work{
            if let Ok(PageOut{rect,levels})=job.join(){
                let levels=levels.into_iter().enumerate().map(|(k,(level,uv))|(match level{
                    Level::Image(image)=>Level::Managed(ctx.load_texture(format!("netsec-page-out-{k}"),image,egui::TextureOptions::LINEAR)),
                    level=>level,
                },uv)).collect();
                self.outgoing=Some(Outgoing{levels,crop:rect,started:now,fade,cap});
            }
        }
        self.switch_page(ctx,go);
    }

    /// The outgoing page (painted under the new one): it fades and diffuses in place (σ 0 → 10 points) over 220 ms on
    /// the UI ease-out, so it starts leaving the moment the user clicks. It never moves, so nothing blurs in motion. The
    /// diffusion crossfades the two pyramid levels around σ, so it softens smoothly instead of splitting into copies.
    fn outgoing_shapes(&mut self,ctx:&egui::Context)->egui::Shape{
        let Some(out)=&self.outgoing else{return egui::Shape::Noop};
        let now=ctx.input(|i|i.time);
        let quad=|rect:egui::Rect,(texture,uv):&(Level,egui::Vec2),alpha:f32|{
            let mut mesh=egui::Mesh::with_texture(texture.id());
            mesh.add_rect_with_uv(rect,egui::Rect::from_min_max(Pos2::ZERO,uv.to_pos2()),Color32::WHITE.gamma_multiply(alpha));
            egui::Shape::mesh(mesh)
        };
        let p=((now-out.started)/if out.fade{FADE_OUT}else{PAGE_OUT}) as f32;
        if p>=1.0{self.outgoing=None;return egui::Shape::Noop;}
        ctx.request_repaint();
        let e=motion::ease_ui(p);
        if out.fade{return quad(out.crop,&out.levels[0],1.0-e);}
        let blur=(motion::tokens::PAGE_BLUR*e).min(out.cap.unwrap_or(f32::INFINITY));
        let (lower,upper,share)=motion::blur_levels(blur*ctx.pixels_per_point(),out.levels.len()-1);
        let (a_lower,a_upper)=motion::blur_alphas(1.0-e,share);
        let mut shapes=vec![quad(out.crop,&out.levels[lower],a_lower)];
        if upper!=lower&&a_upper>0.0{shapes.push(quad(out.crop,&out.levels[upper],a_upper));}
        egui::Shape::Vec(shapes)
    }

    fn switch_page(&mut self,ctx:&egui::Context,go:Go){
        if go.page!=self.page{
            if let Some(bridge)=self.bridge.clone(){
                let t=self.theme(ctx);let focused=ctx.input(|i|i.viewport().focused.unwrap_or(true));
                let (mut preference,mut look,mut glass)=(self.preference,self.look,self.glass);
                let mut cx=Cx{bridge:&bridge,theme:&t,go:&mut None,catalog:&self.catalog,samples:&self.samples,refresh_catalog:&mut false,
                    power_saver:self.power_saver,focused,data_dir:&self.data,theme_preference:&mut preference,look:&mut look,look_blocker:self.blocker,
                    glass:&mut glass,blur_failure:self.behind.failure(),pack:self.pack.as_ref()};
                match self.page{
                    Page::Home=>screens::home::leave(&mut self.home,&mut cx),Page::Analysis=>screens::analysis::leave(&mut self.analysis,&mut cx),
                    Page::Live=>screens::live::leave(&mut self.live,&mut cx),Page::Settings=>screens::settings::leave(&mut self.settings,&mut cx),
                    Page::Help=>screens::help::leave(&mut self.help,&mut cx),
                }
            }
        }
        if go.page==Page::Analysis{if let Some(input)=go.input{screens::analysis::open_with(&mut self.analysis,input);}}
        self.page=go.page;self.to_top=true;self.scroll_y=0.0;
        self.entered=ctx.input(|i|i.time);motion::new_visit(ctx);
        motion::set_scroll(ctx,motion::Scroll{offset:0.0,..motion::scroll(ctx)});
    }

    /// Whether the workspace has taken over from the boot screen. With motion, the ring first finishes, holds a beat
    /// and the boot column leaves (`ARRIVE_*`); reduced motion goes straight to the workspace's plain fade.
    fn arrive(&mut self,ctx:&egui::Context,t:&Theme)->bool{
        if self.arrived{return true;}
        let now=ctx.input(|i|i.time);
        let go=!t.motion||match self.outro{
            None=>{if self.ring>=0.999{self.outro=Some(now);}false}
            Some(began)=>now>=began+ARRIVE_HOLD+ARRIVE_OUT,
        };
        if !go{ctx.request_repaint();return false;}
        self.arrived=true;self.first_entry=true;
        self.entered=now;motion::new_visit(ctx);
        screens::home::arrive(&mut self.home,now+if t.motion{ARRIVE_DELAY}else{0.0});
        true
    }

    fn start_boot(&mut self,ctx:&egui::Context){
        self.ring=0.0;self.outro=None;self.arrived=false;self.first_entry=false;
        let repaint=ctx.clone();
        self.boot=Some(Boot::start(self.root.clone(),self.pack.clone(),self.usage.first(),self.skip_pack,move||repaint.request_repaint()));
    }

    fn theme(&self,ctx:&egui::Context)->Theme{
        let clear=motion::smoothstep(self.clear);
        Theme{glass:self.glass,behind:self.covered&&clear>=1.0,..Theme::of(ctx,self.motion,self.power_saver,clear)}
    }

    /// Modern's blur: the captured screen behind the window, drawn first on the background layer (under the page tint)
    /// and lined up with where the window sits on the monitor. Returns whether it was drawn, and whether it covers the
    /// whole window.
    fn paint_behind(&mut self,ctx:&egui::Context,t:&Theme)->(bool,bool){
        let minimized=ctx.input(|i|i.viewport().minimized.unwrap_or(false));
        let ppp=ctx.pixels_per_point();
        let on=crate::capture::wanted(t.clear,t.glass);
        let shown=self.behind.update(ctx,self.window,on,minimized,theme::glass_blur(t.glass)*ppp,t.saver);
        platform::follow_moves(shown.is_some());
        let Some((texture,monitor))=shown else{return (false,false)};
        let Some(origin)=self.window.and_then(crate::capture::client_origin) else{return (false,false)};
        let screen=ctx.content_rect();
        let size=[(screen.width()*ppp).round() as i32,(screen.height()*ppp).round() as i32];
        let Some((rect,uv))=crate::capture::placement(origin,size,monitor,ppp) else{return (false,false)};
        let rect=rect.translate(screen.min.to_vec2());
        let mut mesh=egui::Mesh::with_texture(texture);
        mesh.add_rect_with_uv(rect,uv,Color32::WHITE.gamma_multiply(t.clear));
        ctx.layer_painter(LayerId::background()).add(egui::Shape::mesh(mesh));
        (true,rect.expand(1.0).contains_rect(screen))
    }

    /// Keeps the look current: rechecks what Windows allows, eases the see-through amount toward the chosen look,
    /// and swaps egui's palette at the halfway point.
    fn update_look(&mut self,ctx:&egui::Context){
        let now=ctx.input(|i|i.time);
        let focused=ctx.input(|i|i.viewport().focused.unwrap_or(true));
        if focused&&now-self.blocker_checked>2.0{self.blocker=look_blocker(self.build,self.composited);self.blocker_checked=now;}
        let target=if self.look==prefs::Look::Modern&&self.blocker.is_none(){1.0}else{0.0};
        let dt=self.clear_last.map_or(0.0,|last|(now-last).clamp(0.0,0.05)) as f32;self.clear_last=Some(now);
        if self.clear!=target{
            self.clear=if self.motion{if target>self.clear{(self.clear+dt/LOOK_EASE).min(target)}else{(self.clear-dt/LOOK_EASE).max(target)}}else{target};
            ctx.request_repaint();
        }
        let modern=self.clear>=0.5;
        if modern!=self.styled_modern{self.styled_modern=modern;theme::apply(ctx,self.preference,modern);}
    }

    /// Saves the Glass value once it has rested for half a second with no button held (a drag, a held arrow key or a
    /// screen reader's steps write the file once, not on every step), and on exit. A value changed by a drag that ended
    /// somewhere else (the slider left the screen mid-drag) is saved the same way.
    fn save_glass_when_settled(&mut self,ctx:&egui::Context){
        let Some(changed)=self.glass_changed else{return};
        let (now,held)=ctx.input(|i|(i.time,i.pointer.any_down()||!i.keys_down.is_empty()));
        if !held&&now-changed>=0.5{
            let (data,glass)=(self.data.clone(),self.glass);prefs::later(move||{let _=prefs::save_glass(&data,glass);});self.glass_changed=None;
        }else{ctx.request_repaint_after(Duration::from_millis(500));}
    }

    fn refresh_catalog(&mut self,ctx:&egui::Context){
        if let Some(bridge)=&self.bridge{
            self.catalog_task=Some(bridge.call(ctx,|app|Ok((app.catalog_view(),app.samples_view()))));
        }
    }

    fn page_busy(&self)->bool{
        screens::analysis::busy(&self.analysis)||screens::live::busy(&self.live)||screens::home::busy(&self.home)
            ||screens::settings::busy(&self.settings)||screens::help::busy(&self.help)
    }

    fn downloading(&self)->bool{
        self.pack.as_ref().is_some_and(|p|matches!(p.snapshot().status,Status::Downloading|Status::Retrying|Status::Verifying))
    }

    /// Stops work in order, then lets the window close: the download keeps its bytes and resumes next launch.
    fn begin_closing(&mut self,ctx:&egui::Context){
        if self.exit==Exit::Closing{return;}
        self.exit=Exit::Closing;
        let (pack,app,allow,ctx)=(self.pack.clone(),self.bridge.as_ref().map(|b|b.app.clone()),self.allow_close.clone(),ctx.clone());
        std::thread::spawn(move||{
            if let Some(pack)=pack{pack.suspend(Duration::from_secs(3));}
            if let Some(app)=app{netsec_runtime::service::shutdown(&app);}
            allow.store(true,Ordering::Release);
            ctx.send_viewport_cmd(ViewportCommand::Close);ctx.request_repaint();
        });
    }

    fn handle_close(&mut self,ctx:&egui::Context){
        if !ctx.input(|i|i.viewport().close_requested()){return;}
        if self.allow_close.load(Ordering::Acquire){return;}
        ctx.send_viewport_cmd(ViewportCommand::CancelClose);
        match self.exit{
            Exit::Closing=>{}
            // Session results live in memory only, so a ready workspace always asks first; so does a running download.
            _ if self.bridge.is_some()||self.downloading()=>self.exit=Exit::Asking,
            _=>self.begin_closing(ctx),
        }
    }
}

impl eframe::App for NetSecApp{
    /// Transparent: the backdrop paints every pixel (opaque in Legacy, the tint in Modern).
    fn clear_color(&self,_visuals:&egui::Visuals)->[f32;4]{[0.0;4]}
    /// While the theme wave runs, clicks below the title bar are swallowed, as the web view transition's overlay does
    /// (spec §4.8): a click would otherwise start a page change or a second wave whose capture freezes this wave's ring
    /// into it. The window controls and the keyboard stay live.
    ///
    /// Debug builds: `NETSEC_DEV_SLOWMO=<factor>` (for example 0.1) slows the app clock, and so every animation, so
    /// that screenshot bursts of transitions land on exact animation times even when frames are slow.
    fn raw_input_hook(&mut self,ctx:&egui::Context,raw_input:&mut egui::RawInput){
        #[cfg(debug_assertions)]{
            static SCALE:std::sync::OnceLock<Option<f64>>=std::sync::OnceLock::new();
            if let Some(scale)=*SCALE.get_or_init(||std::env::var("NETSEC_DEV_SLOWMO").ok().and_then(|v|v.parse::<f64>().ok()).filter(|v|*v>0.0)){
                if let Some(time)=raw_input.time.as_mut(){*time*=scale;}
                raw_input.predicted_dt*=scale as f32;
            }
            // The scripted performance run owns the pointer and the wheel.
            if let Some(perf)=&mut self.perf{perf.input(raw_input);}
        }
        let t=self.theme(ctx);
        match &mut self.wave{
            // Modern's spread never drops input: a press, key, wheel or zoom finishes it early with a short fade.
            Some(wave) if wave.spreads()=>if raw_input.events.iter().any(interrupts_spread){wave.finish(raw_input.time.unwrap_or_else(||ctx.input(|i|i.time)));},
            Some(_) if t.moves()&&!t.see_through()=>{
                let below=ctx.content_rect().top()+chrome::TITLE_BAR;
                raw_input.events.retain(|e|!wave_swallows(e,below));
            }
            _=>{}
        }
    }

    fn ui(&mut self,ui:&mut egui::Ui,frame:&mut eframe::Frame){
        let ctx=ui.ctx().clone();
        motion::set_pixels_per_point(ctx.pixels_per_point());
        #[cfg(debug_assertions)]if let Some(log)=&mut self.frames{
            log.begin(&ctx,frame.info().cpu_usage);
            if log.note.is_none(){log.note=frame.wgpu_render_state().map(|s|{let a=s.adapter.get_info();format!("adapter: {} ({:?}, {:?}), pixels per point {}",a.name,a.device_type,a.backend,ctx.pixels_per_point())});}
        }
        self.handle_close(&ctx);
        self.save_glass_when_settled(&ctx);
        self.advance_theme(&ctx,frame.wgpu_render_state());
        self.advance_page(&ctx,frame.wgpu_render_state());
        self.update_look(&ctx);
        if std::mem::take(&mut self.restyle){platform::style_window(frame,ctx.theme()==egui::Theme::Dark);}
        if self.power_checked.elapsed()>Duration::from_secs(20){self.power_saver=platform::on_battery();self.motion=platform::animations_enabled();self.power_checked=Instant::now();}
        if self.bridge.is_none(){
            if let Some(app)=self.boot.as_ref().and_then(Boot::take_ready){
                // The language pack's 3 GB hash pass waits until the boot hand-off and first entrance are over.
                let later=Arc::downgrade(&app);
                let _=std::thread::Builder::new().name("netsec-verify-later".into()).spawn(move||{std::thread::sleep(VERIFY_AFTER);if let Some(app)=later.upgrade(){app.llm.verify_soon();}});
                self.bridge=Some(Bridge::new(app,self.rt.clone()));self.refresh_catalog(&ctx);
            }
        }
        if let Some(task)=&mut self.catalog_task{
            if let Some(result)=task.poll(){
                self.catalog_task=None;
                match result{Ok((catalog,samples))=>{self.catalog=catalog;self.samples=samples;self.catalog_error.clear();},Err(e)=>self.catalog_error=e}
            }
        }
        let booted=self.bridge.is_some()&&self.boot.as_ref().is_none_or(|b|b.view().phase==Phase::Ready);
        // The workspace takes over once the boot column has left (see `ARRIVE_*`).
        let ready=booted&&{let t=self.theme(&ctx);self.arrive(&ctx,&t)};
        if ready{crate::trace::once("workspace shown");}
        #[allow(unused_mut)]let mut forced:Option<(Snapshot,bool)>=None;
        #[cfg(debug_assertions)]if ready{forced=self.stage_scene(&ctx);self.drive_perf(&ctx);self.dev_look_flip(&ctx);}
        let t=self.theme(&ctx);
        (self.drawn_behind,self.covered)=self.paint_behind(&ctx,&t);
        let t=self.theme(&ctx);
        let home=ready&&forced.is_none()&&self.page==Page::Home;
        let backdrop=self.backdrop.begin(&ctx,&t,home,self.scroll_y);
        let out_slot=ctx.layer_painter(LayerId::background()).add(egui::Shape::Noop);
        self.lap(0);
        chrome::resize_edges(&ctx);
        egui::Panel::top("title-bar").exact_size(chrome::TITLE_BAR).resizable(false).show_separator_line(false).frame(Frame::NONE).show(ui,|ui|chrome::title_bar(ui,&t));
        self.lap(1);
        if ready&&forced.is_none(){self.workspace(ui,&t);}else{self.boot_screen(ui,&t,forced);}
        if self.exit!=Exit::None||self.exit_leaving.is_some(){self.exit_dialog(&ctx,&t);}
        self.lap(3);
        let outgoing=self.outgoing_shapes(&ctx);
        ctx.layer_painter(LayerId::background()).set(out_slot,outgoing);
        self.lap(4);
        #[cfg(debug_assertions)]if let Some(perf)=&mut self.perf{perf.observe_cards(crate::glass::panels(&ctx));}
        self.backdrop.end(&ctx,&t,backdrop);
        self.lap(5);
        self.paint_wave(&ctx,&t);
        self.lap(6);
        #[cfg(debug_assertions)]if let Some(shots)=&mut self.shots{
            if shots.after_frame(&ctx,ready){self.shots=None;self.allow_close.store(true,Ordering::Release);crate::devshots::DevShots::finish(&ctx);}
        }
        #[cfg(debug_assertions)]if let Some(log)=&mut self.frames{log.end(&ctx,self.perf.as_ref().map_or("app",|p|p.label()));}
        crate::trace::frame(frame.info().cpu_usage);
    }

    fn on_exit(&mut self){
        #[cfg(debug_assertions)]if let Some(log)=&mut self.frames{log.write();}
        // The slider's last position joins the queue, so every write stays on the one ordered writer (two writers would
        // share the staging file). Each save retries for up to 2.1 s while something holds the file, so the wait covers
        // two held saves before the process exit ends the writer.
        if self.glass_changed.take().is_some(){let (data,glass)=(self.data.clone(),self.glass);prefs::later(move||{let _=prefs::save_glass(&data,glass);});}
        prefs::flush(Duration::from_millis(4500));
        if let Some(pack)=&self.pack{pack.suspend(Duration::from_secs(2));}
        if let Some(bridge)=&self.bridge{netsec_runtime::service::shutdown(&bridge.app);}
    }
}

impl NetSecApp{
    /// Debug builds with `NETSEC_DEV_FRAMETIMES`: adds the time since the last mark to frame section `section`
    /// (see `devshots::SECTIONS`). Release builds compile it to nothing.
    #[inline]fn lap(&mut self,_section:usize){#[cfg(debug_assertions)]if let Some(log)=&mut self.frames{log.lap(_section);}}
}

#[cfg(debug_assertions)]
impl NetSecApp{
    /// The scripted performance run: carries out the step that just began, and closes the window at the end.
    fn drive_perf(&mut self,ctx:&egui::Context){
        let Some(perf)=&mut self.perf else{return};
        if perf.done(){
            if self.exit!=Exit::Closing{if let Some(log)=&mut self.frames{log.write();}self.allow_close.store(true,Ordering::Release);crate::devshots::DevShots::finish(ctx);}
            return;
        }
        let Some(command)=perf.command(ctx) else{return};
        let t=self.theme(ctx);
        match command{
            crate::devshots::PerfCommand::Go(page)=>self.navigate(ctx,Go::to(page),&t),
            crate::devshots::PerfCommand::Theme=>{
                let screen=ctx.content_rect();
                let origin=Pos2::new(chrome::theme_button_x(screen),screen.top()+chrome::TITLE_BAR+chrome::HEADER/2.0-self.scroll_y.clamp(0.0,chrome::TUCK));
                let next=if t.dark{prefs::Theme::Light}else{prefs::Theme::Dark};
                self.request_theme(ctx,next,origin,&t);
            }
        }
    }

    /// `NETSEC_DEV_LOOK_FLIP=<s>[,<s>...]` toggles Modern and Legacy at each listed time (app-clock seconds after the
    /// workspace is first ready), as the Settings control would, so real-window captures can catch the ease both ways.
    fn dev_look_flip(&mut self,ctx:&egui::Context){
        static AT:std::sync::OnceLock<Vec<f64>>=std::sync::OnceLock::new();
        static STATE:std::sync::Mutex<(Option<f64>,usize)>=std::sync::Mutex::new((None,0));
        let at=AT.get_or_init(||std::env::var("NETSEC_DEV_LOOK_FLIP").map(|v|v.split(',').filter_map(|s|s.trim().parse().ok()).collect()).unwrap_or_default());
        let now=ctx.input(|i|i.time);
        let mut state=STATE.lock().expect("look flip");
        let start=*state.0.get_or_insert(now);
        let Some(&next)=at.get(state.1) else{return};
        if now-start>=next{
            state.1+=1;
            self.look=match self.look{prefs::Look::Modern=>prefs::Look::Legacy,prefs::Look::Legacy=>prefs::Look::Modern};
            eprintln!("look flip {} -> {:?}",state.1,self.look);
        }
        ctx.request_repaint();
    }

    /// Puts the window into the state the current screenshot scene needs; returns a forced pack panel.
    fn stage_scene(&mut self,ctx:&egui::Context)->Option<(Snapshot,bool)>{
        use crate::devshots::{DevShots,Scene};
        match self.shots.as_ref()?.scene()?{
            Scene::Boot=>None,
            Scene::Pack(status,first)=>Some((DevShots::snapshot(status),first)),
            Scene::Page(page,dark)=>{
                if self.page!=page{self.page=page;motion::new_visit(ctx);}
                self.exit=Exit::None;self.entered=f64::NEG_INFINITY;
                let want=if dark{prefs::Theme::Dark}else{prefs::Theme::Light};
                if self.preference!=want{self.preference=want;theme::apply(ctx,want,self.styled_modern);self.restyle=true;}
                None
            }
            Scene::Exit=>{if self.page!=Page::Home{self.page=Page::Home;motion::new_visit(ctx);}if self.exit==Exit::None{self.exit=Exit::Asking;}None}
            Scene::Motion(kind)=>{
                let shots=self.shots.as_mut()?;
                if shots.take_trigger(){
                    let t=self.theme(ctx);
                    match kind{
                        crate::devshots::Motion::Nav=>self.navigate(ctx,Go::to(Page::Analysis),&t),
                        crate::devshots::Motion::Theme=>{
                            // The theme button's centre (header right edge, inside the side margin).
                            let screen=ctx.content_rect();
                            let origin=Pos2::new(chrome::theme_button_x(screen),screen.top()+chrome::TITLE_BAR+chrome::HEADER/2.0);
                            self.request_theme(ctx,prefs::Theme::Dark,origin,&t);
                        }
                    }
                }else if !self.shots.as_ref().is_some_and(|s|s.motion_running()){
                    // Before the trigger: Home (Nav) or CSV analysis (Theme), light theme, settled.
                    let page=if kind==crate::devshots::Motion::Nav{Page::Home}else{Page::Analysis};
                    if self.page!=page{self.page=page;motion::new_visit(ctx);}
                    self.exit=Exit::None;self.entered=f64::NEG_INFINITY;
                    if self.preference!=prefs::Theme::Light{self.preference=prefs::Theme::Light;theme::apply(ctx,prefs::Theme::Light,self.styled_modern);self.restyle=true;}
                }
                None
            }
        }
    }
}

impl NetSecApp{
    fn workspace(&mut self,ui:&mut egui::Ui,t:&Theme){
        let ctx=ui.ctx().clone();
        let now=ctx.input(|i|i.time);
        let mut go:Option<Go>=None;let mut theme_to:Option<(prefs::Theme,Pos2)>=None;
        let bridge=self.bridge.clone().expect("workspace needs the runtime");
        let mut refresh=false;let focused=ctx.input(|i|i.viewport().focused.unwrap_or(true));
        // The incoming page: 40 ms hidden, then it pops in place over 240 ms on the UI ease-out: opacity 0 to 1 and
        // scale .985 to 1 about the visible viewport's centre. It takes the same place the old page leaves from, so the
        // two never travel. Reduced motion: a 200 ms fade; power saver: the fade without the scale.
        let since=(now-self.entered) as f32;
        // The first entrance after the boot screen is gentler (owner, 16 Dec): longer, rising 18 points from below.
        let first=self.first_entry&&t.motion;
        let (delay,length)=if first{(ARRIVE_DELAY,ARRIVE_IN)}else{(PAGE_DELAY,PAGE_IN)};
        if first&&since>=(delay+length) as f32{self.first_entry=false;}
        // Reduced motion: the first arrival is the plain fade, header included; later page changes leave the header be.
        let first_fade=self.first_entry&&!t.motion;
        if first_fade&&since>=FADE_IN as f32{self.first_entry=false;}
        let moves=t.moves();
        let (opacity,offset,scale)=if !t.motion{(motion::ease_ui(since/FADE_IN as f32),Vec2::ZERO,1.0)}else{
            let q=((since-delay as f32)/length as f32).clamp(0.0,1.0);
            if first{
                let e=motion::ease_soft;
                (motion::kf(q,&[(0.0,0.0),(0.5,0.85),(1.0,1.0)],e),Vec2::new(0.0,if moves{18.0*(1.0-e(q))}else{0.0}),1.0)
            }else{
                let e=motion::ease_ui(q);
                (e,Vec2::ZERO,if moves{PAGE_FROM+(1.0-PAGE_FROM)*e}else{1.0})
            }
        };
        // The header fades in with the first entrance; afterwards it stays put while pages change under it.
        let header_opacity=if first||first_fade{opacity}else{1.0};
        if since<(delay+length) as f32{ctx.request_repaint();}
        let mut help=false;
        let screen=ctx.content_rect();
        let page_clip=egui::Rect::from_min_max(Pos2::new(screen.left(),self.header_bottom),screen.max);
        egui::CentralPanel::default().frame(Frame::NONE).show(ui,|ui|{
            ui.set_clip_rect(ui.clip_rect().intersect(page_clip));
            let mut area=egui::ScrollArea::vertical().id_salt(("page",self.page as u8)).auto_shrink([false,false]);
            // The wheel glides (web smoothScroll); nested areas still take their own wheel first. Reduced motion and the
            // exit dialog keep egui's native steps.
            let glide=t.motion&&matches!(self.exit,Exit::None);
            if glide{area=area.scroll_source(egui::containers::scroll_area::ScrollSource{mouse_wheel:false,..Default::default()});}
            if std::mem::take(&mut self.to_top){area=area.vertical_scroll_offset(0.0);self.wheel.stop();}
            else if let Some(offset)=self.wheel_to.take(){area=area.vertical_scroll_offset(offset);}
            let output=area.show(ui,|ui|{
                ui.add_space(chrome::HEADER);
                Frame::new().inner_margin(theme::page_margin(screen.width())).show(ui,|ui|{
                    let width=ui.available_width().min(theme::space::MAX_WIDTH);
                    ui.vertical_centered(|ui|{
                        ui.set_max_width(width);
                        ui.with_layout(Layout::top_down(Align::Min),|ui|{
                            motion::shifted_scaled_about(ui,page_clip.center(),opacity,offset,scale,|ui|{
                                if !self.catalog_error.is_empty(){
                                    widgets::notice(ui,t,Tone::Negative,&format!("The analysis runtime did not answer: {}",self.catalog_error));
                                    if widgets::secondary(ui,t,"Reconnect",true).clicked(){refresh=true;}
                                }
                                let (mut preference,mut look,mut glass)=(self.preference,self.look,self.glass);
                                let mut cx=Cx{bridge:&bridge,theme:t,go:&mut go,catalog:&self.catalog,samples:&self.samples,refresh_catalog:&mut refresh,
                                    power_saver:self.power_saver,focused,data_dir:&self.data,theme_preference:&mut preference,look:&mut look,look_blocker:self.blocker,
                                    glass:&mut glass,blur_failure:self.behind.failure(),pack:self.pack.as_ref()};
                                match self.page{
                                    Page::Home=>screens::home::show(ui,&mut self.home,&mut cx),
                                    Page::Analysis=>screens::analysis::show(ui,&mut self.analysis,&mut cx),
                                    Page::Live=>screens::live::show(ui,&mut self.live,&mut cx),
                                    Page::Settings=>screens::settings::show(ui,&mut self.settings,&mut cx),
                                    Page::Help=>screens::help::show(ui,&mut self.help,&mut cx),
                                }
                                if preference!=self.preference{
                                    let origin=ctx.input(|i|i.pointer.interact_pos()).unwrap_or(screen.center());
                                    theme_to=Some((preference,origin));
                                }
                                if look!=self.look{self.look=look;let data=self.data.clone();prefs::later(move||{let _=prefs::save_look(&data,look);});}
                                if glass!=self.glass{self.glass=glass;self.glass_changed=Some(now);ctx.request_repaint();}
                                help=chrome::footer(ui,t);
                            });
                        });
                    });
                });
            });
            self.scroll_y=output.state.clamped_offset().y;
            let max=(output.content_size.y-output.inner_rect.height()).max(0.0);
            if glide{
                // egui's delta moves the content (positive = down), so the page offset moves the other way.
                let step=ctx.input_mut(|i|std::mem::take(&mut i.smooth_scroll_delta.y));
                let dt=ctx.input(|i|i.stable_dt).min(0.1);
                // Whole physical pixels: the page then moves in steps the pixel grid repeats, so text, hairlines and
                // glass edges keep their sharpness from frame to frame instead of shimmering through fractions.
                self.wheel_to=self.wheel.update_snapped(self.scroll_y,max,-step,dt,ctx.pixels_per_point());
                if self.wheel_to.is_some(){ctx.request_repaint();}
            }else{self.wheel.stop();self.wheel_to=None;}
            motion::set_scroll(&ctx,motion::Scroll{offset:self.scroll_y,max,viewport:output.inner_rect.intersect(page_clip)});
        });
        self.lap(2);
        let shown=self.pending_page.as_ref().map_or(self.page,|p|p.go.page);
        let busy=self.pending_page.is_some()||self.outgoing.is_some();
        let header=chrome::header(&ctx,t,&mut self.nav,shown,self.scroll_y,screen.top()+chrome::TITLE_BAR,busy,header_opacity);
        self.header_bottom=header.bottom;
        if let Some(origin)=header.toggle_theme{
            let next=if t.dark{prefs::Theme::Light}else{prefs::Theme::Dark};
            theme_to=Some((next,origin));
        }
        go=header.go.or(go);
        if help{go=Some(Go::to(Page::Help));}
        if let Some((preference,origin))=theme_to{self.request_theme(&ctx,preference,origin,t);}
        if refresh{self.refresh_catalog(&ctx);}
        if let Some(go)=go{self.navigate(&ctx,go,t);}
    }

    fn boot_screen(&mut self,ui:&mut egui::Ui,t:&Theme,forced:Option<(Snapshot,bool)>){
        let ctx=ui.ctx().clone();
        let Some(boot)=&self.boot else{return};
        let view=boot.view();
        let (snapshot,first,pack_mode)=match forced{
            Some((snapshot,first))=>(Some(snapshot),first,true),
            None=>{let s=self.pack.as_ref().map(LanguagePack::snapshot);let mode=view.phase==Phase::PackPrompt&&s.is_some();(s,boot.first_launch,mode)}
        };
        let failed=match &view.phase{Phase::Failed(message)=>Some(message.clone()),_=>None};
        // The checklist's progress moves in fifths; the ring glides between them instead of jumping.
        let fraction=if pack_mode{snapshot.as_ref().map_or(0.0,pack_fraction)}else{
            let target=boot::progress(&view.steps);
            self.ring=if t.motion{motion::ease_toward(self.ring,target,ctx.input(|i|i.stable_dt).min(0.05))}else{target};
            self.ring
        };
        // Leaving (see `ARRIVE_*`): after the hold, the column fades and diffuses where it is.
        let now=ctx.input(|i|i.time);
        let leave=self.outro.map_or(0.0,|began|motion::ease_ui((((now-began-ARRIVE_HOLD)/ARRIVE_OUT) as f32).clamp(0.0,1.0)));
        let elapsed=self.started.elapsed().as_secs_f64();
        let mut action:Option<&str>=None;
        egui::CentralPanel::default().frame(Frame::NONE).show(ui,|ui|{
            egui::ScrollArea::vertical().auto_shrink([false,false]).show(ui,|ui|{
                // Centre the column using the height it took last frame.
                let height_id=egui::Id::unique("netsec-boot-height");
                let measured=ui.data(|d|d.get_temp::<f32>(height_id));let last=measured.unwrap_or(720.0);
                let top=ui.min_rect().top();
                ui.vertical_centered(|ui|{
                    ui.set_max_width(560.0);ui.add_space(((ui.available_height()-last)*0.5).clamp(20.0,220.0));
                    let start=ui.cursor().top();
                    let (layer,first_shape)=(ui.layer_id(),motion::next_shape(&ctx,ui.layer_id()));
                    ui.scope(|ui|{
                    let (rect,_)=ui.allocate_exact_size(Vec2::new(260.0,244.0),egui::Sense::hover());
                    let center=rect.center_top()+Vec2::new(0.0,116.0);
                    let painter=ui.painter_at(rect.expand(8.0));
                    widgets::orbit(&painter,center,90.0,elapsed,t);
                    widgets::progress_ring(&painter,center,112.0,fraction,t);
                    if failed.is_none(){widgets::painter_text(&painter,Pos2::new(center.x,rect.bottom()-4.0),&format!("{}%",(fraction*100.0).floor()),size::SMALL,t.p.muted,true);}
                    let _=top;
                    ui.add_space(14.0);
                    let (label,title,description)=if let Some(_)=&failed{
                        ("Service paused","A pause in the signal.","The local analysis service could not start or has stopped. Restore the runtime and try again. No substitute prediction was returned.".to_string())
                    }else if pack_mode{
                        let (title,description)=pack_copy(snapshot.as_ref().expect("pack"),first);("Language pack",title,description)
                    }else{("Initialising resources","Bringing things into focus.","Starting your private, local analysis workspace. Monitoring and language generation begin only when you request them.".to_string())};
                    ui.label(theme::eyebrow(label,t).color(t.p.accent));
                    ui.add_space(2.0);
                    ui.label(theme::title(title,size::DISPLAY));
                    ui.add_space(2.0);ui.label(theme::lead(description,t));
                    ui.add_space(18.0);
                    ui.with_layout(Layout::top_down(Align::Min),|ui|{
                        if let Some(message)=&failed{
                            widgets::inset(ui,t,|ui|{ui.label(theme::mono(message.as_str(),t));});
                            ui.add_space(10.0);
                            if widgets::primary(ui,t,"Try again",true).clicked(){action=Some("retry");}
                        }else if pack_mode{
                            let pack=snapshot.as_ref().expect("pack");
                            pack_panel(ui,t,pack,&mut action);
                        }else{
                            step_list(ui,t,&view.steps);
                        }
                    });
                    if failed.is_none(){
                        ui.add_space(22.0);
                        let tip=TIPS[((elapsed/7.0) as usize+self.usage.launches as usize)%TIPS.len()];
                        ui.label(theme::small(format!("Tip: {tip}"),t));
                    }
                    });
                    // Diffusion is offset copies: power saver and reduced motion get the plain fade (one copy).
                    if leave>0.0{motion::diffuse_since(&ctx,layer,first_shape,if t.moves(){ARRIVE_DIFFUSE*leave}else{0.0},1.0-leave);}
                    let used=ui.cursor().top()-start;
                    ui.data_mut(|d|d.insert_temp(height_id,used));
                    // The very first frame (the one the window opens with) only guessed the height: lay it out again
                    // with the measured one before anything is shown, so the column does not jump on the next frame.
                    if measured.is_none()&&(used-last).abs()>0.5{ctx.request_discard("boot column measured");}
                });
            });
        });
        match action{
            Some("download")=>{if let Some(p)=&self.pack{p.download();}}
            Some("pause")=>{if let Some(p)=&self.pack{p.pause();}}
            Some("continue")=>{
                if let Some(p)=&self.pack{if p.running(){p.pause();}}
                self.skip_pack=true;if let Some(b)=&self.boot{b.decide(Decision::Continue);}
            }
            Some("open")=>{if let Some(page)=self.pack.as_ref().and_then(LanguagePack::release_page){let _=platform::open_url(&page);}}
            Some("retry")=>{self.bridge=None;self.start_boot(&ctx);}
            _=>{}
        }
        // Animate the orbit at the display's own rate: a fixed 16 ms ran it at 60 fps on a 144 Hz screen, a visible
        // judder next to the 144-fps workspace. Power saver stops the orbit and only repaints while the ring is still
        // easing toward its value (or the column is leaving); otherwise repaints come from progress events.
        if t.motion&&failed.is_none(){
            if t.moves(){ctx.request_repaint();}
            else if self.outro.is_some()||(!pack_mode&&(self.ring-boot::progress(&view.steps)).abs()>1e-3){ctx.request_repaint_after(Duration::from_millis(16));}
        }
    }

    /// The exit dialog. It pops in from the centre (scale .96 to 1 and fade, on a critically damped 0.25 s spring, with
    /// its backdrop fading in alongside) and, on "Keep working", Escape or a backdrop click, fades and diffuses out in
    /// place over 0.18 s with the backdrop fading with it, instead of vanishing in one frame. Reduced motion: fades only.
    fn exit_dialog(&mut self,ctx:&egui::Context,t:&Theme){
        use motion::tokens::{MODAL_IN,MODAL_DIFFUSE,POP_FROM};
        // Reduced motion shows it at once, so it leaves in the short focus fade rather than the full exit.
        let modal_out=if t.motion{motion::tokens::MODAL_OUT}else{motion::tokens::FOCUS_OUT};
        let id=egui::Id::unique("netsec-exit-dialog");
        let now=ctx.input(|i|i.time);
        let closing=self.exit==Exit::Closing;let downloading=self.downloading();
        if self.exit!=Exit::None{
            if let Some(at)=self.exit_leaving.take(){
                // Asked again while leaving: it pops back from where it is.
                let shown=1.0-motion::ease_ui((((now-at)/modal_out as f64) as f32).min(1.0));
                ctx.data_mut(|d|d.insert_temp(id.with("pop"),motion::Spring::new(shown)));
            }
        }
        let leaving=self.exit_leaving;
        // x: 0 hidden, 1 shown.
        let x=match leaving{
            Some(at)=>{
                let p=((now-at)/modal_out as f64) as f32;
                if p>=1.0{self.exit_leaving=None;ctx.data_mut(|d|d.remove::<motion::Spring>(id.with("pop")));return;}
                ctx.request_repaint();
                1.0-motion::ease_ui(p)
            }
            None=>motion::spring_to(ctx,id.with("pop"),0.0,1.0,MODAL_IN,!t.motion),
        };
        let mut choice=None;
        let frame=Frame::new().fill(t.p.popup).stroke(Stroke::new(1.0,t.p.glass_line)).corner_radius(theme::radius::cr(theme::radius::BOX))
            .inner_margin(Margin::same((theme::space::DIALOG-1.0) as i8))
            .shadow(egui::Shadow{offset:[0,18],blur:44,spread:0,color:Color32::from_black_alpha(if t.dark{140}else{50})});
        let backdrop=Color32::from_black_alpha(((if t.dark{150.0}else{90.0})*x).round() as u8);
        let area=egui::Modal::default_area(id).fade_in(false).interactable(leaving.is_none());
        let modal=egui::Modal::new(id).area(area).frame(Frame::NONE).backdrop_color(backdrop).show(ctx,|ui|{
            let (layer,start)=(ui.layer_id(),motion::next_shape(ctx,ui.layer_id()));
            if leaving.is_none(){ui.multiply_opacity(x);}
            let card=frame.show(ui,|ui|{
                ui.set_width(420.0);
                if closing{
                    ui.label(theme::title("Wrapping up.",size::H2));
                    ui.label(theme::muted("Stopping monitoring and closing the local analysis runtime.",t));
                    ui.add(egui::Spinner::new());
                    return;
                }
                ui.label(theme::title("Close NetSec?",size::H2));
                let text=if downloading{"Closing NetSec pauses the language pack download. It continues from where it stopped the next time you open NetSec."}
                    else{"Export anything you want to keep. Closing stops monitoring and closes the local analysis runtime; results live only in this session."};
                ui.label(theme::muted(text,t));ui.add_space(theme::space::S);
                ui.horizontal(|ui|{
                    ui.spacing_mut().item_spacing.x=theme::space::M;
                    if widgets::secondary(ui,t,"Keep working",true).clicked(){choice=Some(false);}
                    if widgets::primary(ui,t,"Exit NetSec",true).clicked(){choice=Some(true);}
                });
            }).response.rect;
            if leaving.is_some(){
                // Exit: in place (no scale), fading and diffusing (reduced motion or power saver: fading only).
                motion::diffuse_since(ctx,layer,start,if t.moves(){MODAL_DIFFUSE*(1.0-x)}else{0.0},x);
            }else if t.moves(){
                // Enter: a pop from the centre (the dialog is not anchored to a control).
                motion::scale_since(ctx,layer,start,card.center(),POP_FROM+(1.0-POP_FROM)*x);
            }
        });
        if leaving.is_some(){return;}
        if !closing&&(modal.should_close()||ctx.input(|i|i.key_pressed(egui::Key::Escape))){choice=choice.or(Some(false));}
        match choice{
            Some(true)=>self.begin_closing(ctx),
            Some(false)=>{self.exit=Exit::None;self.exit_leaving=Some(now);ctx.request_repaint();}
            None=>{}
        }
        let _=self.page_busy();
    }
}

fn step_list(ui:&mut egui::Ui,t:&Theme,steps:&[boot::Step]){
    widgets::card(ui,t,|ui|{
        for step in steps{
            ui.horizontal(|ui|{
                let (icon,color)=match step.state{
                    StepState::Done=>(widgets::Icon::Check,t.p.positive),StepState::Skipped=>(widgets::Icon::Dash,t.p.quiet),StepState::Active=>(widgets::Icon::Dot,t.p.accent),
                    StepState::Failed=>(widgets::Icon::Cross,t.p.negative),StepState::Pending=>(widgets::Icon::Ring,t.p.quiet),
                };
                let (rect,_)=ui.allocate_exact_size(Vec2::splat(18.0),egui::Sense::hover());
                widgets::paint_icon(ui.painter(),rect,icon,color,t.p.raised);
                let ink=if step.state==StepState::Pending{t.p.quiet}else{t.p.ink};
                ui.label(RichText::new(step.label).size(size::BODY).color(ink));
                ui.with_layout(Layout::right_to_left(Align::Center),|ui|{ui.label(theme::small(step.detail.as_str(),t));});
            });
        }
    });
}

fn pack_panel(ui:&mut egui::Ui,t:&Theme,pack:&Snapshot,action:&mut Option<&str>){
    widgets::card(ui,t,|ui|{
        ui.horizontal(|ui|{
            ui.label(theme::title(pack.name.as_str(),size::BODY+1.0));
            ui.with_layout(Layout::right_to_left(Align::Center),|ui|{ui.label(theme::small(format!("{} GB",gb(pack.total)),t));});
        });
        let filled=if pack.status==Status::Verifying{(pack.verifying as f64*pack.total as f64) as u64}else if pack.status==Status::Installed{pack.total}else{pack.received};
        widgets::segments(ui,t,&pack.parts,filled);
        let line=pack_line(pack);
        if matches!(pack.status,Status::Failed|Status::Retrying){widgets::notice(ui,t,if pack.status==Status::Failed{Tone::Negative}else{Tone::Warning},&line);}
        else{ui.label(theme::muted(line,t));}
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui|{
            let busy=matches!(pack.status,Status::Downloading|Status::Retrying);
            if pack.downloadable&&!matches!(pack.status,Status::Verifying|Status::Installed){
                let label=if busy{"Pause"}else if pack.status==Status::Failed{"Retry download"}else if matches!(pack.status,Status::Partial|Status::Paused){"Resume download"}else{"Download language pack"};
                if widgets::primary(ui,t,label,true).clicked(){*action=Some(if busy{"pause"}else{"download"});}
            }
            if pack.status!=Status::Installed&&widgets::secondary(ui,t,"Continue without the assistant",true).clicked(){*action=Some("continue");}
            if pack.release_page.is_some()&&widgets::secondary(ui,t,"Open GitHub page",true).on_hover_text("Download the language pack yourself from the NetSec release page").clicked(){*action=Some("open");}
        });
    });
}

fn gb(bytes:u64)->String{format!("{:.2}",bytes as f64/1e9)}
fn share(part:u64,whole:u64)->u64{if whole==0{0}else{(part as f64/whole as f64*100.0).floor().min(100.0) as u64}}

pub fn pack_fraction(pack:&Snapshot)->f32{
    match pack.status{Status::Verifying=>pack.verifying,Status::Installed=>1.0,_ if pack.total>0=>pack.received as f32/pack.total as f32,_=>0.0}
}

fn minutes(seconds:Option<u64>)->String{
    match seconds{Some(s) if s>0&&s<90=>"under 2 minutes left".into(),Some(s) if s>=90=>format!("about {} minutes left",(s as f64/60.0).round()),_=>String::new()}
}

fn pack_copy(pack:&Snapshot,first_launch:bool)->(&'static str,String){
    let done=share(pack.received,pack.total);
    match pack.status{
        Status::Missing if first_launch=>("One more piece: the language pack.",format!("NetSec writes plain-English explanations with a local language model. It is a one-time {} GB download from the NetSec GitHub release. Detection, live monitoring and XAI evidence all work without it.",gb(pack.total))),
        Status::Missing=>("Language pack not found.","The local language model is not on this device, so written explanations are off. Download it again, or continue without it.".into()),
        Status::Damaged=>("Language pack damaged.","The language model on this device failed its integrity check and will not be used. Download a fresh copy, or continue without it.".into()),
        Status::Partial|Status::Paused=>("Language pack paused.",format!("Paused at {done}%. Resume to continue from where it stopped. Nothing already downloaded is lost.")),
        Status::Downloading|Status::Retrying=>("Downloading the language pack.","If the connection drops or NetSec closes, the download continues from where it stopped. Every part is checked before NetSec uses it.".into()),
        Status::Verifying=>("Checking the language pack.","Comparing every part with its published fingerprint before NetSec uses it.".into()),
        Status::Failed=>("Download stopped.","The language pack did not finish downloading. What was already downloaded is kept.".into()),
        _=>("Language pack ready.","Starting your workspace.".into()),
    }
}

fn pack_line(pack:&Snapshot)->String{
    match pack.status{
        Status::Downloading=>{
            let speed=if pack.speed>0.0{format!(", {:.1} MB/s",pack.speed/1e6)}else{String::new()};
            let eta=minutes(pack.eta);
            format!("{} of {} GB downloaded{speed}{}.",gb(pack.received),gb(pack.total),if eta.is_empty(){String::new()}else{format!(", {eta}")})
        }
        Status::Retrying|Status::Failed=>pack.error.clone(),
        Status::Verifying=>format!("Checked {}% of {} GB.",(pack.verifying*100.0).floor(),gb(pack.total)),
        Status::Partial|Status::Paused=>format!("{} of {} GB downloaded.",gb(pack.received),gb(pack.total)),
        _=>format!("{} GB from GitHub, in {} parts.",gb(pack.total),pack.parts.len()),
    }
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn the_theme_wave_takes_presses_below_the_title_bar_only(){
        let press=|y:f32,pressed:bool|egui::Event::PointerButton{pos:Pos2::new(300.0,y),button:egui::PointerButton::Primary,pressed,modifiers:Default::default()};
        assert!(wave_swallows(&press(200.0,true),36.0),"a click on the page or header waits for the wave");
        assert!(!wave_swallows(&press(12.0,true),36.0),"the window controls stay live");
        assert!(!wave_swallows(&press(200.0,false),36.0),"a release still ends a press begun before the wave");
        assert!(!wave_swallows(&egui::Event::Key{key:egui::Key::Enter,physical_key:None,pressed:true,repeat:false,modifiers:Default::default()},36.0));
    }
    #[test]fn the_spread_finishes_early_on_input_that_would_move_the_page(){
        let press=|pressed:bool|egui::Event::PointerButton{pos:Pos2::new(300.0,200.0),button:egui::PointerButton::Primary,pressed,modifiers:Default::default()};
        let key=|pressed:bool|egui::Event::Key{key:egui::Key::Enter,physical_key:None,pressed,repeat:false,modifiers:Default::default()};
        let wheel=egui::Event::MouseWheel{unit:egui::MouseWheelUnit::Line,delta:egui::vec2(0.0,-1.0),phase:egui::TouchPhase::Move,source:egui::MouseWheelSource::Wheel,modifiers:Default::default()};
        for event in [press(true),key(true),wheel,egui::Event::Zoom(1.1),egui::Event::Text("a".into())]{assert!(interrupts_spread(&event),"{event:?}");}
        for event in [press(false),key(false),egui::Event::PointerMoved(Pos2::new(5.0,5.0)),egui::Event::WindowFocused(true)]{assert!(!interrupts_spread(&event),"{event:?}");}
    }
}
