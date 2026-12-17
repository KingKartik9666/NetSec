//! Debug builds only: with `NETSEC_DEV_SHOTS=<folder>` set, walks through the boot screen, the language-pack
//! panel states, every page in both themes and the exit dialog, saves a PNG of each, then closes the window.
use crate::{pack::{Snapshot,Status},screens::Page};
use egui::{ColorImage,ViewportCommand};
use std::{path::PathBuf,sync::{Arc,Mutex},time::{Duration,Instant}};

#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Scene{Boot,Pack(Status,bool),Page(Page,bool),Exit,Motion(Motion)}

/// A scripted transition captured as a burst: `Nav` goes Home to CSV analysis, `Theme` switches light to dark from the
/// theme button.
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Motion{Nav,Theme}

/// Burst offsets after the trigger, in seconds.
const BURST:[f32;8]=[0.05,0.15,0.3,0.45,0.6,0.8,1.1,1.7];

pub struct DevShots{dir:PathBuf,scenes:Vec<(String,Scene)>,index:usize,frames:u32,requested:bool,image:Arc<Mutex<Option<Arc<ColorImage>>>>,wait:Duration,since:Option<Instant>,
    /// Motion scenes: when the transition was triggered, whether the app has taken the trigger, and the burst frame.
    triggered:Option<f64>,trigger:bool,burst:usize}

impl DevShots{
    pub fn from_env()->Option<Self>{
        let dir=PathBuf::from(std::env::var_os("NETSEC_DEV_SHOTS")?);
        std::fs::create_dir_all(&dir).ok()?;
        let mut scenes=vec![("01-boot".to_string(),Scene::Boot)];
        for (name,status,first) in [("02-pack-first",Status::Missing,true),("03-pack-missing",Status::Missing,false),("04-pack-downloading",Status::Downloading,false),
            ("05-pack-retrying",Status::Retrying,false),("06-pack-paused",Status::Paused,false),("07-pack-verifying",Status::Verifying,false),("08-pack-damaged",Status::Damaged,false)]{
            scenes.push((name.into(),Scene::Pack(status,first)));
        }
        let mut n=9;
        for dark in [false,true]{
            for page in Page::ALL{scenes.push((format!("{n:02}-{}-{}",slug(page.label()),if dark{"dark"}else{"light"}),Scene::Page(page,dark)));n+=1;}
        }
        scenes.push((format!("{n:02}-exit-dialog"),Scene::Exit));
        // NETSEC_DEV_MOTION=1 adds the transition bursts (light Home to CSV analysis; the theme wave to dark).
        if std::env::var_os("NETSEC_DEV_MOTION").is_some(){
            scenes.push(("20-motion-nav".into(),Scene::Motion(Motion::Nav)));
            scenes.push(("21-motion-theme".into(),Scene::Motion(Motion::Theme)));
        }
        if let Ok(only)=std::env::var("NETSEC_DEV_SHOTS_ONLY"){scenes.retain(|(name,_)|name.contains(&only));}
        // NETSEC_DEV_SHOTS_WAIT_MS: extra time each page scene waits (e.g. for a demo analysis to finish).
        let wait=Duration::from_millis(std::env::var("NETSEC_DEV_SHOTS_WAIT_MS").ok().and_then(|v|v.parse().ok()).unwrap_or(0));
        Some(Self{dir,scenes,index:0,frames:0,requested:false,image:Arc::default(),wait,since:None,triggered:None,trigger:false,burst:0})
    }

    pub fn scene(&self)->Option<Scene>{self.scenes.get(self.index).map(|(_,s)|*s)}

    /// For motion scenes: true once, on the frame the app should start the transition.
    pub fn take_trigger(&mut self)->bool{
        if self.trigger{self.trigger=false;true}else{false}
    }
    /// For motion scenes: the transition has started (the app must stop resetting the scene).
    pub fn motion_running(&self)->bool{self.triggered.is_some()}

    /// A made-up language pack for the panel scenes: 4.7 GB in 4 parts.
    pub fn snapshot(status:Status)->Snapshot{
        let parts=vec![1_200_000_000,1_200_000_000,1_200_000_000,1_100_000_000];let total:u64=parts.iter().sum();
        let received=match status{Status::Missing|Status::Damaged=>0,Status::Verifying=>total,_=>total*41/100};
        Snapshot{status,received,total,speed:if status==Status::Downloading{6_400_000.0}else{0.0},eta:(status==Status::Downloading).then_some(430),
            error:if status==Status::Retrying{"The connection dropped. Retrying in 10 seconds (attempt 3).".into()}else{String::new()},
            verifying:if status==Status::Verifying{0.62}else{0.0},intent:None,name:"Qwen3 4B language pack".into(),downloadable:true,
            release_page:Some("https://github.com/".into()),parts}
    }

    /// Call at the end of every frame once the workspace is ready (`ready`); returns true when all scenes are saved.
    pub fn after_frame(&mut self,ctx:&egui::Context,ready:bool)->bool{
        let Some((name,scene))=self.scenes.get(self.index).cloned() else{return true};
        ctx.request_repaint();
        if let Scene::Motion(_)=scene{return self.motion_frame(ctx,ready,&name);}
        if let Some(image)=self.image.lock().expect("shot").take(){
            let path=self.dir.join(format!("{name}.png"));
            let (w,h)=(image.width() as u32,image.height() as u32);
            let rgb:Vec<u8>=image.pixels().iter().flat_map(|c|{let [r,g,b,_]=c.to_srgba_unmultiplied();[r,g,b]}).collect();
            if let Err(error)=image::save_buffer(&path,&rgb,w,h,image::ExtendedColorType::Rgb8){eprintln!("{}: {error}",path.display());}
            self.index+=1;self.frames=0;self.requested=false;self.since=None;
            return self.index>=self.scenes.len();
        }
        // The boot scene is taken mid-boot; every other scene waits for the runtime and lets layout settle.
        if scene!=Scene::Boot&&!ready{return false;}
        self.frames+=1;let since=*self.since.get_or_insert_with(Instant::now);
        let settle=match scene{Scene::Boot=>24,Scene::Exit=>45,_=>12};
        let waited=matches!(scene,Scene::Page(..))&&since.elapsed()<self.wait;
        if self.frames>=settle&&!waited&&!self.requested{
            self.requested=true;let slot=self.image.clone();let repaint=ctx.clone();
            ctx.request_screenshot(move|image|{*slot.lock().expect("shot")=Some(image);repaint.request_repaint();});
        }
        false
    }

    pub fn finish(ctx:&egui::Context){ctx.send_viewport_cmd(ViewportCommand::Close);}

    fn save(&self,image:&ColorImage,name:&str){
        let path=self.dir.join(format!("{name}.png"));
        let (w,h)=(image.width() as u32,image.height() as u32);
        let rgb:Vec<u8>=image.pixels().iter().flat_map(|c|{let [r,g,b,_]=c.to_srgba_unmultiplied();[r,g,b]}).collect();
        if let Err(error)=image::save_buffer(&path,&rgb,w,h,image::ExtendedColorType::Rgb8){eprintln!("{}: {error}",path.display());}
    }

    /// A motion scene: settle, trigger, then capture one frame at each burst offset.
    fn motion_frame(&mut self,ctx:&egui::Context,ready:bool,name:&str)->bool{
        if !ready{return false;}
        if let Some(image)=self.image.lock().expect("shot").take(){
            self.save(&image,&format!("{name}-{}",self.burst));
            self.burst+=1;self.requested=false;
            if self.burst>=BURST.len(){
                self.index+=1;self.frames=0;self.since=None;self.triggered=None;self.trigger=false;self.burst=0;
                return self.index>=self.scenes.len();
            }
        }
        self.frames+=1;let since=*self.since.get_or_insert_with(Instant::now);
        let Some(started)=self.triggered else{
            if self.frames>=30&&since.elapsed()>=Duration::from_millis(2500).max(self.wait){self.triggered=Some(ctx.input(|i|i.time));self.trigger=true;}
            return false;
        };
        // App-clock time (slowed by NETSEC_DEV_SLOWMO), so offsets match the animation timeline.
        if !self.requested&&(ctx.input(|i|i.time)-started) as f32>=BURST[self.burst]{
            self.requested=true;let slot=self.image.clone();let repaint=ctx.clone();
            ctx.request_screenshot(move|image|{*slot.lock().expect("shot")=Some(image);repaint.request_repaint();});
        }
        false
    }
}

fn slug(label:&str)->String{label.to_ascii_lowercase().replace(' ',"-")}

// ----- Frame timing (NETSEC_DEV_FRAMETIMES=<file.csv>) and the scripted performance run (NETSEC_DEV_PERF=1) -----

/// Parts of a frame the log times separately; `NetSecApp::ui` marks each by its index here as it finishes.
pub const SECTIONS:[&str;7]=["backdrop","title","page","header","outgoing","dots","wave"];

struct Row{at:f64,label:String,interval:f32,ui:f32,cpu:Option<f32>,sections:[f32;7],shapes:u32,vertices:u32,
    /// The frame before asked for an immediate repaint (something was moving), and what asked for repaints in it.
    asked:bool,causes:Vec<String>}

/// Debug builds: with `NETSEC_DEV_FRAMETIMES=<file.csv>` every frame is timed: the gap since the previous frame, the
/// time `ui` took (split into sections), and eframe's CPU time for the whole frame (ui, tessellation and the GPU
/// submit, without the vsync wait). The rows go to the CSV and a per-scenario summary to `<file>.summary.txt` when the
/// window closes. Without the variable nothing is timed.
pub struct FrameLog{path:PathBuf,rows:Vec<Row>,last:Option<Instant>,begun:Instant,lap:Instant,sections:[f32;7],written:bool,asked:bool,
    /// The GPU adapter and anything else worth a line at the top of the summary.
    pub note:Option<String>}

impl FrameLog{
    pub fn from_env()->Option<Self>{
        let path=PathBuf::from(std::env::var_os("NETSEC_DEV_FRAMETIMES")?);
        if let Some(dir)=path.parent(){std::fs::create_dir_all(dir).ok()?;}
        let now=Instant::now();
        Some(Self{path,rows:Vec::with_capacity(8192),last:None,begun:now,lap:now,sections:[0.0;7],written:false,asked:false,note:None})
    }
    /// Start of a frame. `cpu` is eframe's figure for the previous frame.
    pub fn begin(&mut self,ctx:&egui::Context,cpu:Option<f32>){
        let asked=ctx.requested_repaint_last_pass();
        let causes:Vec<String>=ctx.repaint_causes().iter().map(|c|format!("{}:{}",c.file.rsplit(['/','\\']).next().unwrap_or(c.file),c.line)).collect();
        if let Some(row)=self.rows.last_mut(){row.cpu=cpu;row.causes=causes;}
        self.asked=asked;
        self.begun=Instant::now();self.lap=self.begun;self.sections=[0.0;7];
    }
    /// Adds the time since the previous mark to `section`.
    pub fn lap(&mut self,section:usize){
        let now=Instant::now();self.sections[section]+=(now-self.lap).as_secs_f32()*1000.0;self.lap=now;
    }
    /// End of a frame: records it under `label` (the scenario running).
    pub fn end(&mut self,ctx:&egui::Context,label:&str){
        let now=Instant::now();
        let interval=self.last.map_or(0.0,|l|(self.begun-l).as_secs_f32()*1000.0);self.last=Some(self.begun);
        let mut layers:Vec<egui::LayerId>=ctx.memory(|m|m.layer_ids().collect());
        if !layers.contains(&egui::LayerId::background()){layers.push(egui::LayerId::background());}
        let (shapes,vertices)=ctx.graphics(|g|{
            let (mut shapes,mut vertices)=(0u32,0u32);
            for layer in &layers{
                if let Some(list)=g.get(*layer){for clipped in list.all_entries(){count(&clipped.shape,&mut shapes,&mut vertices);}}
            }
            (shapes,vertices)
        });
        self.rows.push(Row{at:ctx.input(|i|i.time),label:label.to_string(),interval,ui:(now-self.begun).as_secs_f32()*1000.0,cpu:None,sections:self.sections,shapes,vertices,asked:self.asked,causes:Vec::new()});
    }
    /// Writes the CSV and the summary (once).
    pub fn write(&mut self){
        if self.written{return;}self.written=true;
        let mut csv=format!("t,label,interval_ms,ui_ms,cpu_ms,{},shapes,mesh_vertices,asked,repaint_causes\n",SECTIONS.map(|s|format!("{s}_ms")).join(","));
        for r in &self.rows{
            csv.push_str(&format!("{:.4},{},{:.3},{:.3},{},{},{},{},{},{}\n",r.at,r.label,r.interval,r.ui,r.cpu.map_or(String::new(),|c|format!("{:.3}",c*1000.0)),
                r.sections.map(|s|format!("{s:.3}")).join(","),r.shapes,r.vertices,r.asked as u8,r.causes.join(" ")));
        }
        if let Err(error)=std::fs::write(&self.path,csv){eprintln!("{}: {error}",self.path.display());}
        let summary=format!("{}\n{}",self.note.as_deref().unwrap_or(""),summarize(&self.rows));
        let path=self.path.with_extension("summary.txt");
        if let Err(error)=std::fs::write(&path,summary){eprintln!("{}: {error}",path.display());}
    }
}
impl Drop for FrameLog{fn drop(&mut self){self.write();}}

/// Counts shapes and the vertices of the meshes and text among them (a rough size of the frame).
fn count(shape:&egui::Shape,shapes:&mut u32,vertices:&mut u32){
    match shape{
        egui::Shape::Vec(list)=>for s in list{count(s,shapes,vertices);},
        egui::Shape::Mesh(mesh)=>{*shapes+=1;*vertices+=mesh.vertices.len() as u32;}
        egui::Shape::Text(text)=>{*shapes+=1;*vertices+=text.galley.num_vertices as u32;}
        egui::Shape::Noop=>{}
        _=>*shapes+=1,
    }
}

/// p50 / p95 / max of `values` (milliseconds).
pub fn percentiles(values:&[f32])->(f32,f32,f32){
    if values.is_empty(){return (0.0,0.0,0.0);}
    let mut v=values.to_vec();v.sort_by(f32::total_cmp);
    let at=|q:f32|v[((v.len() as f32-1.0)*q).round() as usize];
    (at(0.5),at(0.95),*v.last().unwrap_or(&0.0))
}

fn summarize(rows:&[Row])->String{
    let mut labels:Vec<&str>=Vec::new();
    for r in rows{if !labels.contains(&r.label.as_str()){labels.push(&r.label);}}
    // A dropped frame: something was moving (the frame before asked for an immediate repaint), yet the gap ran past
    // 1.5 refresh periods (the refresh period is the median gap of such frames).
    let period=percentiles(&rows.iter().filter(|r|r.asked&&r.interval>0.0).map(|r|r.interval).collect::<Vec<_>>()).0;
    let mut out=format!("refresh period {period:.2} ms\n{:<22}{:>7}{:>8}{:>7}{:>6}{:>6} | {:>20} | {:>20} | {:>20} | {}\n","scenario","frames","secs","fps","moving","drops","cpu p50/p95/max ms","ui p50/p95/max ms","gap p50/p95/max ms","mean ms per section; shapes; mesh vertices");
    let mut causes_out=String::from("\nWhat asked for repaints (egui repaint causes, frames per call site):\n");
    for label in labels{
        let set:Vec<&Row>=rows.iter().filter(|r|r.label==label).collect();
        let secs=(set.last().map_or(0.0,|r|r.at)-set.first().map_or(0.0,|r|r.at)).max(1e-3);
        let cpu:Vec<f32>=set.iter().filter_map(|r|r.cpu.map(|c|c*1000.0)).collect();
        let ui:Vec<f32>=set.iter().map(|r|r.ui).collect();
        let gap:Vec<f32>=set.iter().skip(1).map(|r|r.interval).collect();
        let f=|(a,b,c):(f32,f32,f32)|format!("{a:>6.2}/{b:>6.2}/{c:>6.2}");
        let mean=|k:usize|set.iter().map(|r|r.sections[k]).sum::<f32>()/set.len() as f32;
        let sections:Vec<String>=SECTIONS.iter().enumerate().map(|(k,name)|format!("{name} {:.2}",mean(k))).collect();
        let shapes=set.iter().map(|r|r.shapes).max().unwrap_or(0);let vertices=set.iter().map(|r|r.vertices).max().unwrap_or(0);
        let moving=set.iter().filter(|r|r.asked).count();
        let drops=set.iter().filter(|r|r.asked&&r.interval>1.5*period).count();
        out.push_str(&format!("{label:<22}{:>7}{secs:>8.2}{:>7.1}{moving:>6}{drops:>6} | {} | {} | {} | {}; {shapes}; {vertices}\n",set.len(),set.len() as f64/secs,f(percentiles(&cpu)),f(percentiles(&ui)),f(percentiles(&gap)),sections.join(", ")));
        let mut tally:Vec<(String,usize)>=Vec::new();
        for r in &set{for c in &r.causes{match tally.iter_mut().find(|(k,_)|k==c){Some(e)=>e.1+=1,None=>tally.push((c.clone(),1))}}}
        tally.sort_by(|a,b|b.1.cmp(&a.1));
        causes_out.push_str(&format!("{label:<22}{}\n",tally.iter().take(6).map(|(k,n)|format!("{k} x{n}")).collect::<Vec<_>>().join(", ")));
    }
    out+&causes_out
}

/// What the scripted run asks the window to do at the start of a step.
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum PerfCommand{Go(Page),Theme}

#[derive(Clone,Copy,Debug)]
enum Step{
    /// Wait (the page keeps whatever it is doing).
    Idle(f32),
    /// Navigate, then wait.
    Go(Page,f32),
    /// Flip the theme from the theme button, then wait.
    Theme(f32),
    /// `notches` wheel notches (positive scrolls down), one every `every` seconds, with the pointer at `at`; then `tail`.
    Wheel{notches:i32,every:f32,tail:f32,at:(f32,f32)},
    /// The pointer moves from `from` to `to` (fractions of the window) over `secs`, there and back.
    Sweep{from:(f32,f32),to:(f32,f32),secs:f32},
    /// The pointer crosses each Home route card (found from last frame's glass) left to right, then leaves.
    Cards(f32),
}

/// Debug builds: `NETSEC_DEV_PERF=1` drives the window through a fixed script once the workspace is ready (idle Home,
/// pointer over the dot field, wheel scrolling, hovering the route cards, every page change with its lens glide, the
/// theme wave both ways) with synthetic input, then closes. Pair it with `NETSEC_DEV_FRAMETIMES`.
pub struct Perf{steps:Vec<(&'static str,Step)>,index:usize,started:Option<f64>,issued:bool,wheels:i32,cards:Vec<egui::Rect>,
    /// Release build timing must not include the pointer of whoever is at the desk: the script owns the pointer.
    pointer:Option<egui::Pos2>}

impl Perf{
    pub fn from_env()->Option<Self>{
        std::env::var_os("NETSEC_DEV_PERF")?;
        use Page::*;
        let down=|n:i32|Step::Wheel{notches:n,every:0.12,tail:1.4,at:(0.5,0.62)};
        let steps=vec![
            ("home-enter",Step::Idle(3.0)),
            ("home-idle",Step::Idle(4.0)),
            ("home-dots",Step::Sweep{from:(0.15,0.30),to:(0.85,0.45),secs:3.0}),
            ("home-scroll",down(6)),
            ("home-cards",Step::Cards(4.0)),
            ("home-scroll-up",down(-6)),
            ("nav-live",Step::Go(Live,1.6)),("live-idle",Step::Idle(2.0)),
            ("nav-csv",Step::Go(Analysis,1.6)),("csv-idle",Step::Idle(2.0)),("csv-scroll",down(8)),
            ("nav-settings",Step::Go(Settings,1.6)),("settings-idle",Step::Idle(2.0)),
            ("nav-help",Step::Go(Help,1.6)),("help-scroll",down(10)),("help-idle",Step::Idle(2.0)),
            ("nav-home",Step::Go(Home,1.6)),
            ("theme-dark",Step::Theme(2.2)),("home-idle-dark",Step::Idle(3.0)),("nav-csv-dark",Step::Go(Analysis,1.6)),
            ("csv-scroll-dark",down(8)),("nav-home-dark",Step::Go(Home,1.6)),
            ("theme-light",Step::Theme(2.2)),
        ];
        Some(Self{steps,index:0,started:None,issued:false,wheels:0,cards:Vec::new(),pointer:None})
    }
    /// The scenario running now (frames before the script starts count as "boot").
    pub fn label(&self)->&'static str{
        if self.started.is_none(){return "boot";}
        self.steps.get(self.index).map_or("done",|s|s.0)
    }
    /// Remembers the Home route cards (panel glass) for the `Cards` step.
    pub fn observe_cards(&mut self,cards:Vec<egui::Rect>){if !cards.is_empty(){self.cards=cards;}}

    /// Called from `raw_input_hook`: the synthetic pointer and wheel events for this moment.
    pub fn input(&mut self,raw:&mut egui::RawInput){
        // The scripted window behaves as the focused one, whatever else the desktop is doing.
        if let Some(info)=raw.viewports.get_mut(&egui::ViewportId::ROOT){info.focused=Some(true);}
        // Real pointer events would mix with the script's: drop them.
        raw.events.retain(|e|!matches!(e,egui::Event::PointerMoved(_)|egui::Event::PointerButton{..}|egui::Event::MouseWheel{..}|egui::Event::PointerGone));
        let (Some(started),Some(now))=(self.started,raw.time) else{return};
        let Some(screen)=raw.screen_rect.or_else(||raw.viewports.get(&egui::ViewportId::ROOT).and_then(|v|v.inner_rect.map(|r|egui::Rect::from_min_size(egui::Pos2::ZERO,r.size())))) else{return};
        let at=|(x,y):(f32,f32)|screen.min+egui::vec2(x*screen.width(),y*screen.height());
        let t=(now-started) as f32;
        let mut moved=|pos:Option<egui::Pos2>,events:&mut Vec<egui::Event>|{
            if pos!=self.pointer{events.push(match pos{Some(p)=>egui::Event::PointerMoved(p),None=>egui::Event::PointerGone});self.pointer=pos;}
        };
        match self.steps.get(self.index).map(|s|s.1){
            Some(Step::Wheel{notches,every,at:point,..})=>{
                moved(Some(at(point)),&mut raw.events);
                let due=((t/every).floor() as i32+1).min(notches.abs());
                while self.wheels<due{
                    self.wheels+=1;
                    raw.events.push(egui::Event::MouseWheel{unit:egui::MouseWheelUnit::Line,delta:egui::vec2(0.0,-(notches.signum() as f32)),
                        phase:egui::TouchPhase::Move,source:egui::MouseWheelSource::Wheel,modifiers:Default::default()});
                }
            }
            Some(Step::Sweep{from,to,secs})=>{
                let p=(t/secs).clamp(0.0,1.0);let k=if p<0.5{p*2.0}else{2.0-p*2.0};
                let (a,b)=(at(from),at(to));moved(Some(a+(b-a)*k),&mut raw.events);
            }
            Some(Step::Cards(secs))=>{
                let cards:Vec<egui::Rect>=self.cards.iter().copied().filter(|c|c.intersects(screen)).collect();
                if cards.is_empty(){moved(None,&mut raw.events);return;}
                let share=secs/cards.len() as f32;let i=((t/share) as usize).min(cards.len()-1);
                let p=((t-share*i as f32)/share).clamp(0.0,1.0);let card=cards[i];
                // Enter from the left, rest in the middle for most of the share, then leave to the right.
                let x=if p<0.15{card.left()+card.width()*0.5*(p/0.15)}else if p<0.85{card.center().x}else{card.center().x+card.width()*0.6*((p-0.85)/0.15)};
                moved(Some(egui::pos2(x,card.center().y)),&mut raw.events);
            }
            _=>moved(None,&mut raw.events),
        }
    }

    /// Called once per frame with the workspace ready: a command to carry out now, if a step just began.
    pub fn command(&mut self,ctx:&egui::Context)->Option<PerfCommand>{
        let now=ctx.input(|i|i.time);
        let started=*self.started.get_or_insert(now);
        let (_,step)=*self.steps.get(self.index)?;
        let elapsed=(now-started) as f32;
        let length=match step{Step::Idle(s)|Step::Go(_,s)|Step::Theme(s)|Step::Cards(s)=>s,Step::Sweep{secs,..}=>secs,
            Step::Wheel{notches,every,tail,..}=>notches.abs() as f32*every+tail};
        if elapsed>=length{
            self.index+=1;self.started=Some(now);self.issued=false;self.wheels=0;
            ctx.request_repaint();
            return None;
        }
        // Wake for the next scripted moment; pointer moves repaint every frame, as a real mouse does.
        match step{
            Step::Sweep{..}|Step::Cards(_)=>ctx.request_repaint(),
            Step::Wheel{every,..}=>ctx.request_repaint_after(Duration::from_secs_f32((every-elapsed%every).max(0.001))),
            _=>ctx.request_repaint_after(Duration::from_secs_f32((length-elapsed).max(0.001))),
        }
        if std::mem::replace(&mut self.issued,true){return None;}
        match step{Step::Go(page,_)=>Some(PerfCommand::Go(page)),Step::Theme(_)=>Some(PerfCommand::Theme),_=>None}
    }
    pub fn done(&self)->bool{self.index>=self.steps.len()}
}

#[cfg(test)]mod tests{
    #[test]fn percentiles_pick_ranked_values(){
        let v:Vec<f32>=(1..=100).map(|k|k as f32).collect();
        let (p50,p95,max)=super::percentiles(&v);
        assert!((p50-50.0).abs()<=1.0&&(p95-95.0).abs()<=1.0&&max==100.0,"{p50} {p95} {max}");
        assert_eq!(super::percentiles(&[]),(0.0,0.0,0.0));
    }
}
