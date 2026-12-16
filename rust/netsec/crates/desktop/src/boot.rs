//! The boot sequence shown on every launch: workspace settings, runtime files, language pack, analysis engine,
//! workspace interface. The language-pack step pauses the sequence to offer the download when the pack is
//! missing, damaged or unfinished; the app never needs the pack to run.
use crate::pack::{Intent,LanguagePack,Status};
use netsec_runtime::application::Application;
use std::{path::PathBuf,sync::{Arc,Mutex,mpsc},time::{Duration,Instant}};

/// The shortest boot sequence (owner, 16 Dec: give the app time to load, so the screen does not flash past).
pub const MINIMUM:Duration=Duration::from_millis(2000);
/// The shortest time a step shows as active, so each tick reads as its own beat instead of a blink.
pub const STEP_MINIMUM:Duration=Duration::from_millis(280);

/// How long to wait so that something begun `elapsed` ago lasts at least `minimum`. Slow work is never padded.
pub fn padding(elapsed:Duration,minimum:Duration)->Duration{minimum.saturating_sub(elapsed)}

#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum StepState{Pending,Active,Done,Skipped,Failed}

#[derive(Clone,Debug)]
pub struct Step{pub id:&'static str,pub label:&'static str,pub state:StepState,pub detail:String}

#[derive(Clone,Debug,PartialEq)]
pub enum Phase{Running,PackPrompt,Failed(String),Ready}

#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Decision{Continue}

#[derive(Clone)]
pub struct View{pub steps:Vec<Step>,pub phase:Phase}

/// A running boot. The worker thread owns the order; the UI reads `view()` and answers the pack prompt.
pub struct Boot{shared:Arc<Mutex<View>>,decision:mpsc::Sender<Decision>,result:mpsc::Receiver<Arc<Application>>,pub pack:Option<LanguagePack>,pub first_launch:bool}

pub fn steps()->Vec<Step>{
    [("workspace","Workspace settings"),("runtime","Runtime files"),("pack","Language pack"),("engine","Analysis engine"),("interface","Workspace interface")]
        .into_iter().map(|(id,label)|Step{id,label,state:StepState::Pending,detail:String::new()}).collect()
}

impl Boot{
    /// Starts the sequence. `skip_pack` is set once the person chose to continue without the assistant this session.
    pub fn start(root:Result<PathBuf,String>,pack:Option<LanguagePack>,first_launch:bool,skip_pack:bool,repaint:impl Fn()+Send+Sync+'static)->Self{
        let shared=Arc::new(Mutex::new(View{steps:steps(),phase:Phase::Running}));
        let (decision_tx,decision_rx)=mpsc::channel();let (result_tx,result_rx)=mpsc::channel();
        let (view,owned_pack)=(shared.clone(),pack.clone());
        std::thread::Builder::new().name("netsec-boot".into()).spawn(move||{
            let began=Instant::now();
            // The load (asset seal hash, catalog, samples, reference) needs nothing the earlier steps produce, so it runs
            // beside their pacing and the engine step only joins it. The language pack's own hash pass starts later.
            let early=root.as_ref().ok().filter(|r|r.join("runtime_assets.json").is_file()).cloned()
                .and_then(|r|std::thread::Builder::new().name("netsec-load".into()).spawn(move||Application::load(r)).ok());
            let set=|id:&str,state:StepState,detail:&str|{
                let mut view=view.lock().unwrap_or_else(|e|e.into_inner());
                if let Some(step)=view.steps.iter_mut().find(|s|s.id==id){step.state=state;step.detail=detail.to_owned();}
                crate::trace::mark(&format!("boot {id} {state:?}"));
                drop(view);repaint();
            };
            let phase=|phase:Phase|{view.lock().unwrap_or_else(|e|e.into_inner()).phase=phase;repaint();};
            let fail=|id:&str,message:String|{set(id,StepState::Failed,"");phase(Phase::Failed(message));};
            // Each step stays active for at least STEP_MINIMUM (counted from when it became active).
            let pace=|since:Instant|std::thread::sleep(padding(since.elapsed(),STEP_MINIMUM));
            let mut since=Instant::now();
            set("workspace",StepState::Active,"");
            pace(since);
            set("workspace",StepState::Done,if first_launch{"First launch"}else{""});
            since=Instant::now();set("runtime",StepState::Active,"");
            let root=match root{Ok(root) if root.join("runtime_assets.json").is_file()=>root,
                Ok(_)=>return fail("runtime","NetSec runtime files are missing from this installation. Reinstall NetSec.".into()),
                Err(e)=>return fail("runtime",e)};
            pace(since);
            set("runtime",StepState::Done,"");
            since=Instant::now();set("pack",StepState::Active,"Checking");
            match &owned_pack{
                None=>{pace(since);set("pack",StepState::Skipped,"Could not be checked; continuing without the assistant")},
                Some(pack)=>match pack.inspect(){
                    Status::Installed=>{pace(since);set("pack",StepState::Done,"Ready")},
                    Status::Unavailable=>{pace(since);set("pack",StepState::Skipped,"Not included in this build")},
                    _ if skip_pack=>{pace(since);set("pack",StepState::Skipped,"Continuing without the assistant")},
                    status=>{
                        // An interrupted download (app closed, crash, lost connection) resumes by itself; a paused one waits.
                        if status==Status::Partial&&pack.snapshot().intent==Some(Intent::Download){pack.download();}
                        phase(Phase::PackPrompt);
                        let installed=loop{
                            if pack.snapshot().status==Status::Installed{break true;}
                            match decision_rx.recv_timeout(Duration::from_millis(60)){
                                Ok(Decision::Continue)|Err(mpsc::RecvTimeoutError::Disconnected)=>break false,
                                Err(mpsc::RecvTimeoutError::Timeout)=>{}
                            }
                        };
                        phase(Phase::Running);
                        if installed{set("pack",StepState::Done,"Ready")}else{set("pack",StepState::Skipped,"Continuing without the assistant")}
                    }
                },
            }
            since=Instant::now();set("engine",StepState::Active,"");
            let loaded=match early{Some(load)=>load.join().unwrap_or_else(|_|Err("The analysis engine stopped while loading.".into())),None=>Application::load(root)};
            let app=match loaded{Ok(app)=>app,Err(e)=>return fail("engine",e)};
            pace(since);
            set("engine",StepState::Done,"");
            since=Instant::now();set("interface",StepState::Active,"");
            // Keep the sequence readable on fast machines; slow steps are never padded.
            std::thread::sleep(padding(since.elapsed(),STEP_MINIMUM).max(padding(began.elapsed(),MINIMUM)));
            set("interface",StepState::Done,"");
            let _=result_tx.send(app);
            phase(Phase::Ready);
        }).expect("start the boot sequence");
        Self{shared,decision:decision_tx,result:result_rx,pack,first_launch}
    }

    pub fn view(&self)->View{self.shared.lock().unwrap_or_else(|e|e.into_inner()).clone()}
    pub fn decide(&self,decision:Decision){let _=self.decision.send(decision);}
    /// The loaded runtime, once, when the sequence finished.
    pub fn take_ready(&self)->Option<Arc<Application>>{self.result.try_recv().ok()}
}

/// Overall progress of the checklist (0..1), counting an active step as half done.
pub fn progress(steps:&[Step])->f32{
    if steps.is_empty(){return 0.0;}
    steps.iter().map(|s|match s.state{StepState::Done|StepState::Skipped=>1.0,StepState::Active=>0.5,_=>0.0}).sum::<f32>()/steps.len() as f32
}

#[cfg(test)]mod tests{
    use super::*;
    fn wait(boot:&Boot,until:impl Fn(&View)->bool)->View{
        let started=Instant::now();
        loop{let view=boot.view();if until(&view){return view;}assert!(started.elapsed()<Duration::from_secs(60),"boot stuck: {:?}",view.phase);std::thread::sleep(Duration::from_millis(10));}
    }
    #[test]fn padding_tops_up_fast_work_only(){
        let ms=Duration::from_millis;
        assert_eq!(padding(ms(100),STEP_MINIMUM),STEP_MINIMUM-ms(100));
        assert_eq!(padding(ms(900),STEP_MINIMUM),Duration::ZERO,"slow work is never padded");
        assert_eq!(padding(ms(0),MINIMUM),MINIMUM);
    }
    #[test]fn steps_in_order(){
        let ids:Vec<_>=steps().iter().map(|s|s.id).collect();
        assert_eq!(ids,["workspace","runtime","pack","engine","interface"]);
    }
    #[test]fn missing_runtime_reports_error(){
        let dir=tempfile::tempdir().unwrap();
        let boot=Boot::start(Ok(dir.path().into()),None,true,false,||{});
        let view=wait(&boot,|v|matches!(v.phase,Phase::Failed(_)));
        assert_eq!(view.phase,Phase::Failed("NetSec runtime files are missing from this installation. Reinstall NetSec.".into()));
        assert_eq!(view.steps[0].detail,"First launch");assert_eq!(view.steps[1].state,StepState::Failed);
        let error=Boot::start(Err("no root".into()),None,false,false,||{});
        assert_eq!(wait(&error,|v|matches!(v.phase,Phase::Failed(_))).phase,Phase::Failed("no root".into()));
    }
    #[test]fn development_runtime_boots_without_the_language_pack(){
        let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..").canonicalize().unwrap();
        let started=Instant::now();
        let boot=Boot::start(Ok(root),None,false,false,||{});
        // Every step is seen active for a moment (checked every 10 ms), so none blinks straight to done.
        let seen=std::cell::RefCell::new(std::collections::HashSet::new());
        let view=wait(&boot,|v|{
            seen.borrow_mut().extend(v.steps.iter().filter(|s|s.state==StepState::Active).map(|s|s.id));
            matches!(v.phase,Phase::Ready|Phase::Failed(_))
        });
        assert_eq!(view.phase,Phase::Ready,"{:?}",view.steps);
        assert_eq!(seen.borrow().len(),5,"steps seen active: {:?}",seen.borrow());
        assert!(boot.take_ready().is_some());assert!(started.elapsed()>=MINIMUM);
        assert!(view.steps.iter().all(|s|matches!(s.state,StepState::Done|StepState::Skipped)));
        assert!((progress(&view.steps)-1.0).abs()<1e-6);
    }
}
