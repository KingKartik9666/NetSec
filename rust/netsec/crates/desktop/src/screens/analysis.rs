//! CSV analysis: 01 Choose your perspective, 02 Add an observation, 03 Follow the evidence, 04 Why this result?
//! Port of `Analysis.tsx`, `Results.tsx`, `Evidence.tsx` (`Evidence`) and the `useAnalysis`/`useEvidence` hooks. The
//! rules and the text they derive live in `logic::analysis` with their tests; this file holds the state machine
//! (jobs, polling, cancellation, generation tickets) and the drawing.
use super::{Cx,InputKind,chat::ChatPanel,evidence,home};
use crate::{bridge::Task,glass,logic::analysis::{self as rules,Binding,Generation,Mode},motion,theme::{self,Theme},widgets::{self,Tone}};
use egui::{Align,Color32,CornerRadius,FontId,Frame,Layout,Margin,Pos2,Rect,Response,RichText,Sense,Shape,Stroke,Ui,UiBuilder,Vec2,emath::TSTransform,text::LayoutJob};
use netsec_runtime::{application::Application,service::{self,EvidenceRequest,Failure}};
use serde_json::Value;
use std::{collections::BTreeSet,path::{Path,PathBuf},sync::Arc,time::{Duration,Instant}};

type Reply=Result<Value,Failure>;

const POLL_ACTIVE:Duration=Duration::from_millis(1500);
const POLL_IDLE:Duration=Duration::from_secs(8);
const POLL_LIMIT:Duration=Duration::from_secs(2*60*60);
const POLL_LIMIT_MESSAGE:&str="Automatic progress checks reached their two-hour limit. Check progress or cancel the server job explicitly.";
const NO_JOB_ID:&str="The runtime did not return an analysis job identity.";
const DETACH_FAILED:&str="The previous input was detached, but cancellation was not confirmed: ";
const CSV_IDLE:&str="Files stay in this request. Labels never become model inputs.";
const CSV_NONE:&str="No CSV selected.";
const CSV_READING:&str="Reading the selected file locally…";
const XAI_RUNNING:&str="Running the requested explanation on this model’s actual output…";
const XAI_DONE:&str="Explanation complete for this model, input and row.";
const XAI_FAILED:&str="This explanation failed. Model predictions remain available.";
/// Below this width the two-column grids stack, as React's grid does under 900 px.
const TWO_COLUMNS:f32=900.0;

/// The XAI half of `useEvidence`: one explanation for the current binding and method.
#[derive(Default)]
struct Evidence{key:String,generation:Generation,explanation:Option<Value>,busy:bool,error:String,status:String,task:Option<Pending>}
struct Pending{ticket:u64,key:String,binding:Binding,task:Task<Reply>}

impl Evidence{
    /// A new key (job, model, row or method) drops the explanation on screen and any reply still on its way.
    fn rebind(&mut self,key:String){
        if key==self.key{return;}
        self.generation.invalidate();
        *self=Evidence{key,generation:std::mem::take(&mut self.generation),..Default::default()};
    }
    /// Leaving the page: a request still running is dropped; a finished explanation stays with its binding.
    fn drop_pending(&mut self){
        if self.task.take().is_some(){self.generation.invalidate();self.busy=false;self.status.clear();}
    }
}

pub struct State{
    selected:BTreeSet<String>,mode:Mode,input_kind:InputKind,sample_id:String,
    csv:String,csv_loading:bool,csv_status:String,rows_text:String,
    job:Option<Value>,input_snapshot:Value,row_index:usize,evidence_model:String,records:Vec<Value>,
    starting:bool,cancelling:bool,polling_paused:bool,input_error:String,job_error:String,
    /// Tickets for job replies; moves on whenever the input is detached.
    generation:Generation,
    create:Option<(u64,Task<Reply>)>,
    poll:Option<(u64,String,Task<Reply>)>,next_poll:Option<Instant>,poll_deadline:Option<Instant>,force_poll:bool,
    cancel:Option<(u64,String,Task<Reply>)>,
    /// Create replies for an input that was detached meanwhile: the job they made is cancelled on arrival.
    orphans:Vec<Task<Reply>>,
    /// Cancellations of detached jobs; a failure is reported.
    detached:Vec<Task<Reply>>,
    csv_read:Option<(u64,String,u64,Task<Result<Vec<u8>,String>>)>,
    catalog_seen:Option<Value>,
    method:&'static str,
    evidence:Evidence,
    chat:ChatPanel,
    example_note:Option<(Tone,String)>,export_note:Option<(Tone,String)>,
    ctx:Option<egui::Context>,
    open_request:Option<InputKind>,
    /// When this visit to the page began (the model chips rise in from it).
    entered:Option<f64>,
    #[cfg(debug_assertions)]demo:demo::Demo,
}

impl Default for State{
    fn default()->Self{
        Self{selected:BTreeSet::new(),mode:Mode::Selected,input_kind:InputKind::default(),sample_id:String::new(),
            csv:String::new(),csv_loading:false,csv_status:CSV_IDLE.into(),rows_text:String::new(),
            job:None,input_snapshot:Value::Null,row_index:0,evidence_model:String::new(),records:Vec::new(),
            starting:false,cancelling:false,polling_paused:false,input_error:String::new(),job_error:String::new(),
            generation:Generation::default(),create:None,poll:None,next_poll:None,poll_deadline:None,force_poll:false,cancel:None,
            orphans:Vec::new(),detached:Vec::new(),csv_read:None,catalog_seen:None,method:"shap",evidence:Evidence::default(),
            chat:ChatPanel::default(),example_note:None,export_note:None,ctx:None,open_request:None,entered:None,
            #[cfg(debug_assertions)]demo:Default::default()}
    }
}

/// Opens the page with the given input selected (Home's validation-sample link); applied on the next frame.
pub fn open_with(state:&mut State,input:InputKind){state.open_request=Some(input);}

/// A job, its creation or an explanation is running, or the evidence chat is busy.
pub fn busy(state:&State)->bool{
    state.starting||state.create.is_some()||rules::active(state.job.as_ref())||state.evidence.busy||state.chat.busy()
}

/// Leaving the page detaches its input: an active job is cancelled (errors ignored, as on unmount), late replies
/// are dropped and the chat is closed. A finished analysis and its explanation stay for when the person returns.
pub fn leave(state:&mut State,cx:&mut Cx){
    if let Some(id)=rules::detach(state.job.as_ref()){
        match &state.ctx{Some(ctx)=>drop(cx.bridge.call(ctx,move|app|service::cancel_job(app,&id))),None=>{let _=service::cancel_job(&cx.bridge.app,&id);}}
        state.clear_job();
    }
    if let Some((_,task))=state.create.take(){state.orphans.push(task);}
    settle_in_background(cx.bridge.app.clone(),std::mem::take(&mut state.orphans));
    state.generation.invalidate();
    state.starting=false;state.cancelling=false;state.poll=None;state.cancel=None;state.next_poll=None;state.force_poll=false;state.detached.clear();
    if state.csv_read.take().is_some(){state.csv_loading=false;state.csv_status=CSV_NONE.into();}
    state.evidence.drop_pending();
    state.chat.close(cx);
    state.entered=None;
}

/// Something the person did this frame; applied after drawing.
enum Action{Refresh,Mode(Mode),Toggle(String,bool),Kind(InputKind),Sample(String),Rows(String),PickCsv,ExampleCsv,Run,Cancel,Resume,Export,
    FocusRow(usize),FocusModel(String),Method(&'static str),Explain}

pub fn show(ui:&mut Ui,state:&mut State,cx:&mut Cx){
    let ctx=ui.ctx().clone();
    state.ctx=Some(ctx.clone());
    if let Some(kind)=state.open_request.take(){if kind!=state.input_kind{state.invalidate(cx);state.input_kind=kind;}}
    state.sync(cx);
    state.pump(&ctx,cx);
    #[cfg(debug_assertions)]demo::drive(state,cx,&ctx);
    state.sync_evidence();
    let t=*cx.theme;
    let mut actions=Vec::new();
    #[cfg(debug_assertions)]let page_top=ui.cursor().top();
    let entered=*state.entered.get_or_insert(ui.input(|i|i.time));

    // CSS stacks blocks without item spacing: every gap below is exact.
    let (top,results_top,evidence_top)=evidence::exact(ui,|ui|{
        widgets::page_header(ui,&t,"Compare / explain / understand","CSV analysis.",
            "Choose models, then supply a CSV, an included sample or feature rows. Extensive mode runs every available model compatible with this schema.");
        let top=ui.cursor().top();
        perspective(ui,&t,state,cx,entered,&mut actions);
        ui.add_space(28.0);
        let results_top=ui.cursor().top();
        // The input and results panels share a row (.85fr | 1.15fr, gap 22) and end on one line.
        home::columns_gap(ui,"analysis-grid",&[0.85,1.15],TWO_COLUMNS,true,22.0,|i,ui,fill|{
            grid_panel(ui,&t,fill,|ui|if i==0{observation(ui,&t,state,cx,&mut actions)}else{results(ui,&t,state,&mut actions)})
        });
        ui.add_space(22.0);
        let evidence_top=ui.cursor().top();
        why(ui,&t,state,cx,&mut actions);
        (top,results_top,evidence_top)
    });
    #[cfg(debug_assertions)]demo::scroll(ui,state,t.dark,&[("top",top),("results",results_top),("evidence",evidence_top),("end",ui.cursor().top())]);
    let _=(top,results_top,evidence_top);
    #[cfg(debug_assertions)]super::home::dev_scroll(ui,page_top);

    for action in actions{state.apply(action,&ctx,cx);}
    state.sync_evidence();
    state.settle_schedule();
    if let Some(due)=state.next_poll{ctx.request_repaint_after(due.saturating_duration_since(Instant::now()));}
}

fn models<'a>(cx:&'a Cx)->&'a [Value]{cx.catalog["models"].as_array().map_or(&[],Vec::as_slice)}
fn samples<'a>(cx:&'a Cx)->&'a [Value]{cx.samples["samples"].as_array().map_or(&[],Vec::as_slice)}
fn columns_of(cx:&Cx)->usize{cx.catalog["schema"]["feature_names"].as_array().map_or(0,Vec::len)}

impl State{
    fn active(&self)->bool{rules::active(self.job.as_ref())}
    fn ids(&self,cx:&Cx)->Vec<String>{rules::requested_models(models(cx),&self.selected,self.mode,&cx.catalog["schema"])}
    fn binding(&self)->Option<Binding>{rules::binding(self.job.as_ref(),self.row_index,&self.evidence_model)}

    /// The catalog effect (keep still-eligible choices, else the default model) and the samples effect.
    fn sync(&mut self,cx:&Cx){
        if self.catalog_seen.as_ref()!=Some(cx.catalog){
            let eligible=rules::eligible_models(models(cx),&cx.catalog["schema"]);
            self.selected=rules::reconcile_selection(&self.selected,&eligible);
            self.catalog_seen=Some(cx.catalog.clone());
        }
        let list=samples(cx);
        if !list.iter().any(|s|rules::sample_id(s)==self.sample_id){self.sample_id=list.first().map(rules::sample_id).unwrap_or_default();}
    }

    /// Keeps the evidence bound to the current prediction and the chat source in step with it.
    fn sync_evidence(&mut self){
        let binding=self.binding();
        self.evidence.rebind(rules::evidence_key(binding.as_ref(),self.method));
        self.chat.set_source(binding.map(|b|rules::chat_source(&b,self.evidence.explanation.as_ref())));
    }

    fn clear_job(&mut self){
        self.job=None;self.input_snapshot=Value::Null;self.row_index=0;self.evidence_model.clear();self.records.clear();
        self.polling_paused=false;self.cancelling=false;self.export_note=None;
        self.poll=None;self.next_poll=None;self.poll_deadline=None;self.force_poll=false;self.cancel=None;
    }

    /// `invalidate()`: detaches the input. Replies still on their way are dropped, an active job is cancelled (a failed
    /// cancellation is reported) and the evidence chat is closed.
    fn invalidate(&mut self,cx:&mut Cx){
        let old=rules::detach(self.job.as_ref());
        self.generation.invalidate();
        if let Some((_,task))=self.create.take(){self.orphans.push(task);}
        self.clear_job();
        if self.csv_read.take().is_some(){self.csv_status=CSV_NONE.into();}
        self.csv_loading=false;self.starting=false;self.input_error.clear();self.job_error.clear();
        self.chat.close(cx);
        if let (Some(id),Some(ctx))=(old,self.ctx.clone()){self.detached.push(cx.bridge.call(&ctx,move|app|service::cancel_job(app,&id)));}
    }

    /// `publish(job)`: shows the job and keeps the focus where it is still valid.
    fn publish(&mut self,job:Value)->Result<(),String>{
        rules::check_job(&job)?;
        self.job=Some(job);self.refocus();self.settle_schedule();Ok(())
    }
    /// Drops a scheduled status check that will never start (the job stopped, or checks are paused), as React's poll
    /// loop returns on a terminal state. A stale schedule would otherwise request a repaint on every frame.
    fn settle_schedule(&mut self){
        if self.polling_paused||!(self.active()||self.force_poll){self.next_poll=None;}
    }
    fn refocus(&mut self){
        if let Some(job)=&self.job{
            let (row,model)=rules::focus_after_publish(job,self.row_index,&self.evidence_model);
            self.row_index=row;self.evidence_model=model;
        }
    }
    fn job_id(&self)->Option<String>{self.job.as_ref().and_then(|j|j["id"].as_str()).map(str::to_owned)}

    fn start_polling(&mut self,now:Instant){
        self.polling_paused=false;self.job_error.clear();self.poll_deadline=Some(now+POLL_LIMIT);self.next_poll=Some(now);
    }

    /// Collects the replies that arrived since the last frame and starts the next status check when it is due.
    fn pump(&mut self,ctx:&egui::Context,cx:&mut Cx){
        let now=Instant::now();
        self.orphans.retain_mut(|task|match task.poll(){
            Some(Ok(job))=>{if let Some(id)=job["id"].as_str().map(str::to_owned){drop(cx.bridge.call(ctx,move|app|service::cancel_job(app,&id)));}false}
            Some(Err(_))=>false,None=>true,
        });
        let mut detach_error=None;
        self.detached.retain_mut(|task|match task.poll(){Some(Err(failure))=>{detach_error=Some(failure.message);false}Some(Ok(_))=>false,None=>true});
        if let Some(message)=detach_error{self.job_error=format!("{DETACH_FAILED}{message}");}

        if let Some(reply)=self.create.as_mut().and_then(|(_,task)|task.poll()){
            let ticket=self.create.take().map_or(0,|(ticket,_)|ticket);
            if self.generation.current(ticket){
                self.starting=false;
                let result=reply.map_err(|f|f.message).and_then(|job|if rules::truthy(&job["id"]){Ok(job)}else{Err(NO_JOB_ID.to_string())})
                    .and_then(|job|self.publish(job));
                match result{Ok(())=>self.start_polling(now),Err(message)=>self.job_error=message}
            }else if let Ok(job)=reply{
                if let Some(id)=job["id"].as_str().map(str::to_owned){drop(cx.bridge.call(ctx,move|app|service::cancel_job(app,&id)));}
            }
        }

        if let Some(reply)=self.poll.as_mut().and_then(|(_,_,task)|task.poll()){
            if let Some((ticket,id,_))=self.poll.take(){
                if self.generation.current(ticket)&&self.job_id().as_deref()==Some(id.as_str()){
                    match reply.map_err(|f|f.message).and_then(|job|self.publish(job)){
                        Ok(())=>if self.active(){self.next_poll=Some(now+cx.poll_every(POLL_ACTIVE,POLL_IDLE));},
                        Err(message)=>{self.polling_paused=true;self.job_error=message;}
                    }
                }
            }
        }
        let due=self.next_poll.is_some_and(|due|now>=due);
        if self.poll.is_none()&&!self.polling_paused&&(self.active()||self.force_poll)&&due{
            self.next_poll=None;
            if self.poll_deadline.is_some_and(|deadline|now>=deadline){
                self.polling_paused=true;self.job_error=POLL_LIMIT_MESSAGE.into();
            }else if let Some(id)=self.job_id(){
                self.force_poll=false;
                let ticket=self.generation.value();let query=id.clone();
                self.poll=Some((ticket,id,cx.bridge.call(ctx,move|app|service::job(app,&query))));
            }
        }

        if let Some(reply)=self.cancel.as_mut().and_then(|(_,_,task)|task.poll()){
            if let Some((ticket,id,_))=self.cancel.take(){
                if self.generation.current(ticket){
                    self.cancelling=false;
                    match reply{
                        Ok(job)=>if self.job_id().as_deref()==Some(id.as_str()){if let Err(message)=self.publish(job){self.job_error=message;}},
                        Err(failure)=>self.job_error=failure.message,
                    }
                }
            }
        }

        if let Some(reply)=self.csv_read.as_mut().and_then(|(_,_,_,task)|task.poll()){
            if let Some((ticket,name,bytes,_))=self.csv_read.take(){
                if self.generation.current(ticket){
                    self.csv_loading=false;
                    match reply.and_then(|data|rules::decode_csv(&data)){
                        Ok(csv)=>{self.csv=csv;self.csv_status=rules::csv_status(&name,bytes);}
                        Err(message)=>{self.input_error=message;self.csv_status=CSV_NONE.into();}
                    }
                }
            }
        }

        if let Some(reply)=self.evidence.task.as_mut().and_then(|pending|pending.task.poll()){
            if let Some(pending)=self.evidence.task.take(){
                if self.evidence.generation.current(pending.ticket)&&pending.key==self.evidence.key{
                    self.evidence.busy=false;
                    match reply.map_err(|f|f.message).and_then(|e|rules::check_explanation(&e).map(|()|e)){
                        Ok(explanation)=>{
                            self.evidence.status=XAI_DONE.into();
                            if self.job_id().as_deref()==Some(pending.binding.job_id.as_str()){self.records.push(rules::evidence_record(&pending.binding,&explanation));}
                            self.evidence.explanation=Some(explanation);
                        }
                        Err(message)=>{self.evidence.error=message;self.evidence.status=XAI_FAILED.into();}
                    }
                }
            }
        }
        self.settle_schedule();
    }

    fn apply(&mut self,action:Action,ctx:&egui::Context,cx:&mut Cx){
        match action{
            Action::Refresh=>*cx.refresh_catalog=true,
            Action::Mode(mode)=>if mode!=self.mode{self.invalidate(cx);self.mode=mode;},
            Action::Toggle(id,on)=>{self.invalidate(cx);if on{self.selected.insert(id);}else{self.selected.remove(&id);}}
            Action::Kind(kind)=>if kind!=self.input_kind{self.invalidate(cx);self.input_kind=kind;},
            Action::Sample(id)=>if id!=self.sample_id{self.invalidate(cx);self.sample_id=id;},
            Action::Rows(text)=>{self.invalidate(cx);self.rows_text=text;}
            Action::PickCsv=>self.pick_csv(ctx,cx),
            Action::ExampleCsv=>self.example_note=self.save_example(cx),
            Action::Run=>self.run(ctx,cx),
            Action::Cancel=>self.cancel(ctx,cx),
            Action::Resume=>if self.job.is_some(){self.start_polling(Instant::now());self.force_poll=true;},
            Action::Export=>self.export_note=self.export(),
            Action::FocusRow(row)=>{self.row_index=row;self.refocus();}
            Action::FocusModel(id)=>self.evidence_model=id,
            Action::Method(method)=>self.method=method,
            Action::Explain=>self.explain(ctx,cx),
        }
    }

    /// `run()`: checks the input, detaches the previous one, then creates the job and starts polling it.
    fn run(&mut self,ctx:&egui::Context,cx:&mut Cx){
        if self.starting||self.active(){return;}
        let ids=self.ids(cx);
        let input=match rules::prepare_input(self.input_kind,&self.sample_id,cx.samples,&self.csv,self.csv_loading,&self.rows_text,columns_of(cx),&ids){
            Ok(input)=>input,Err(message)=>{self.input_error=message;return;}
        };
        self.invalidate(cx);
        let ticket=self.generation.value();
        self.input_snapshot=rules::input_snapshot(&cx.catalog["schema"],&input);self.starting=true;
        let request=rules::job_request(ids,self.mode,input);
        self.create=Some((ticket,cx.bridge.call(ctx,move|app|service::create_job(app,request))));
    }

    fn cancel(&mut self,ctx:&egui::Context,cx:&mut Cx){
        if !self.active()||self.cancelling{return;}
        let Some(id)=self.job_id() else{return};
        self.cancelling=true;self.job_error.clear();
        let query=id.clone();
        self.cancel=Some((self.generation.value(),id,cx.bridge.call(ctx,move|app|service::cancel_job(app,&query))));
    }

    /// `readCsv`: a cancelled dialog changes nothing; a chosen file detaches the input, then is checked and read off
    /// the UI thread.
    fn pick_csv(&mut self,ctx:&egui::Context,cx:&mut Cx){
        let mut dialog=rfd::FileDialog::new().set_title("Choose a prepared traffic CSV").add_filter("CSV",&["csv"]);
        if let Some(dir)=downloads(){dialog=dialog.set_directory(dir);}
        let Some(path)=dialog.pick_file() else{return};
        self.invalidate(cx);
        self.csv.clear();self.csv_status=CSV_NONE.into();
        let name=path.file_name().map(|n|n.to_string_lossy().into_owned()).unwrap_or_default();
        let bytes=match std::fs::metadata(&path){Ok(meta)=>meta.len(),Err(error)=>{self.input_error=format!("CSV could not be read: {error}");return;}};
        if let Err(message)=rules::check_csv_file(&name,bytes){self.input_error=message;return;}
        self.csv_loading=true;self.csv_status=CSV_READING.into();
        self.csv_read=Some((self.generation.value(),name,bytes,cx.bridge.call(ctx,move|_|std::fs::read(&path).map_err(|e|format!("CSV could not be read: {e}")))));
    }

    fn save_example(&self,cx:&Cx)->Option<(Tone,String)>{
        let sample=samples(cx).iter().find(|s|rules::sample_id(s)==self.sample_id)?;
        let content=rules::example_csv(&cx.catalog["schema"]["feature_names"],&sample["row"]);
        save_as(&format!("netsec-{}.csv",rules::sample_id(sample)),("CSV",&["csv"]),&content)
    }

    fn export(&self)->Option<(Tone,String)>{
        let job=self.job.as_ref()?;
        save_as(&format!("netsec-{}.json",job["id"].as_str().unwrap_or("analysis")),("JSON",&["json"]),&rules::export_json(job,&self.input_snapshot,&self.records))
    }

    /// `useEvidence.request()`: one explanation of the bound prediction, computed off the UI thread.
    fn explain(&mut self,ctx:&egui::Context,cx:&mut Cx){
        let Some(binding)=self.binding() else{return};
        if self.evidence.busy{return;}
        let request=EvidenceRequest{job_id:binding.job_id.clone(),model_id:binding.model_id.clone(),row_index:binding.row_index,method:Some(self.method.into()),explanation:None};
        self.evidence.busy=true;self.evidence.error.clear();self.evidence.status=XAI_RUNNING.into();
        let task=cx.bridge.call(ctx,move|app|service::explain(app,request));
        self.evidence.task=Some(Pending{ticket:self.evidence.generation.value(),key:self.evidence.key.clone(),binding,task});
    }
}

/// Late create replies after the page was left: cancel whatever job they made (the page no longer polls).
fn settle_in_background(app:Arc<Application>,mut tasks:Vec<Task<Reply>>){
    if tasks.is_empty(){return;}
    std::thread::spawn(move||{
        let deadline=Instant::now()+Duration::from_secs(120);
        while !tasks.is_empty()&&Instant::now()<deadline{
            tasks.retain_mut(|task|match task.poll(){
                Some(Ok(job))=>{if let Some(id)=job["id"].as_str(){let _=service::cancel_job(&app,id);}false}
                Some(Err(_))=>false,None=>true,
            });
            std::thread::sleep(Duration::from_millis(50));
        }
    });
}

/// The person's Downloads folder, when it exists.
fn downloads()->Option<PathBuf>{
    let dir=PathBuf::from(std::env::var("USERPROFILE").ok()?).join("Downloads");
    dir.is_dir().then_some(dir)
}

/// Saves `content` where the person chooses; `None` when the dialog is cancelled.
fn save_as(name:&str,filter:(&str,&[&str]),content:&str)->Option<(Tone,String)>{
    let mut dialog=rfd::FileDialog::new().set_file_name(name).add_filter(filter.0,filter.1);
    if let Some(dir)=downloads(){dialog=dialog.set_directory(dir);}
    let path=dialog.save_file()?;
    Some(write_file(&path,content))
}
fn write_file(path:&Path,content:&str)->(Tone,String){
    match std::fs::write(path,content){
        Ok(())=>(Tone::Neutral,format!("Saved to {}.",path.display())),
        Err(error)=>(Tone::Negative,format!("The file could not be saved: {error}")),
    }
}

// ---- Drawing ----
// The glass UI of the web build (`Analysis.tsx`, `Results.tsx`, `Evidence.tsx` with `native.css` and `glass.css`):
// sizes and gaps follow the measured spec (`glass-spec-tokens.md`); every vertical gap is explicit.

/// The text rules separate facts with ", " (from when the UI font lacked the middle dot); the web build used " · ".
/// Restores the glyph in the first `n` separators of a line whose leading parts never contain ", ".
fn dots(text:&str,n:usize)->String{text.replacen(", "," \u{b7} ",n)}
/// The same for a line whose last part never contains ", " ("label, 98.64%").
fn last_dot(text:&str)->String{
    match text.rfind(", "){Some(i)=>format!("{} \u{b7} {}",&text[..i],&text[i+2..]),None=>text.to_owned()}
}
/// A validation sample's name as the samples list writes it ("Normal network activity · observation 14435").
fn sample_label(sample:&Value)->String{
    let name=rules::sample_name(sample);
    match name.rfind(", observation "){Some(i)=>format!("{} \u{b7} {}",&name[..i],&name[i+2..]),None=>name}
}

/// Field label (web `.field-label`): 13 px Medium ink, line height 1.5. Returns its response so the control below can
/// be `labelled_by` it, as `<label htmlFor>` names it.
fn field_label(ui:&mut Ui,t:&Theme,text:&str)->Response{
    let mut format=egui::TextFormat::simple(FontId::new(13.0,theme::medium()),t.p.ink);format.line_height=Some(19.5);
    let mut job=LayoutJob::single_section(text.to_owned(),format);job.wrap.max_width=ui.available_width();
    let galley=ui.painter().layout_job(job);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(ui.available_width(),galley.size().y),Sense::hover());
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,text));
    // Drawn a point up: egui sets Inter about that much lower in a line box than the browser does.
    ui.painter().galley(rect.min-Vec2::new(0.0,1.0),galley,t.p.ink);
    response
}
fn help(ui:&mut Ui,t:&Theme,text:&str){evidence::help(ui,t,text);}
fn file_note(ui:&mut Ui,t:&Theme,note:&Option<(Tone,String)>){
    match note{
        Some((Tone::Negative,text))=>{ui.add_space(10.0);widgets::notice(ui,t,Tone::Negative,text);}
        Some((_,text))=>{ui.add_space(9.0);help(ui,t,text);}
        None=>{}
    }
}
/// An error notice with the gap above it (nothing when there is no error).
fn error_notice(ui:&mut Ui,t:&Theme,text:&str,gap:f32){
    if text.is_empty(){return;}
    ui.add_space(gap);
    widgets::notice(ui,t,Tone::Negative,text);
}

/// A panel heading row (web `.panel-heading`): the step badge and the 20 px title on the left, one control on the
/// right, centred in a row `height` tall (48 with a button beside the title, 27 with a tag).
fn heading_row(ui:&mut Ui,t:&Theme,number:&str,title:&str,height:f32,right:impl FnOnce(&mut Ui)){
    // The theme's 36-pt minimum control height would make the badge row taller than a 27-pt tag row.
    home::split_row(ui,height,|ui|{ui.spacing_mut().interact_size.y=27.0;widgets::step_heading(ui,t,number,title,None)},right);
}

/// A row of exactly `height`, its contents left to right and centred vertically.
fn row(ui:&mut Ui,height:f32,add:impl FnOnce(&mut Ui)){
    let rect=Rect::from_min_size(ui.cursor().min,Vec2::new(ui.available_width(),height));
    let mut child=ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)));
    add(&mut child);
    ui.advance_cursor_after_rect(rect.union(child.min_rect()));
}

/// A glass panel in a grid row, stretched to `fill` (the tallest panel of the row last frame) so the row ends on one
/// line, as CSS grid cells do. Returns the panel's natural height.
fn grid_panel(ui:&mut Ui,t:&Theme,fill:f32,add:impl FnOnce(&mut Ui))->f32{
    // The card's padding above and below its content.
    const PAD:f32=2.0*widgets::CARD_PAD;
    widgets::card(ui,t,|ui|{add(ui);home::fill_to(ui,(fill-PAD).max(0.0))+PAD})
}

/// Inset glass with its own edge colours (result and insight cards): `fill`, a 1-px `border` and the top rim, radius 9.
/// The padding includes the 1-px border, as CSS adds it outside the padding.
fn glass_inset<R>(ui:&mut Ui,t:&Theme,pad:i8,fill:Color32,border:Color32,add:impl FnOnce(&mut Ui)->R)->R{
    let slot=ui.painter().add(Shape::Noop);
    let inner=Frame::new().inner_margin(Margin::same(pad)).show(ui,|ui|{ui.set_width(ui.available_width());add(ui)});
    let rect=inner.response.rect;
    ui.painter().set(slot,Shape::Vec(vec![
        Shape::Rect(egui::epaint::RectShape::new(rect,CornerRadius::same(9),fill,Stroke::new(1.0,border),egui::StrokeKind::Inside)),
        glass::rims(rect,9.0,t.p.rim,Color32::TRANSPARENT),
    ]));
    inner.inner
}

/// Draws `add` rising into place: opacity `k`, `rise` points lower and `shrink` smaller at k = 0, settled at 1. Unlike
/// `motion::shifted_scaled` it adds no child scope, so a wrapping row still wraps its items.
fn rising(ui:&mut Ui,k:f32,rise:f32,shrink:f32,add:impl FnOnce(&mut Ui)->Response)->Response{
    if k>=1.0{return add(ui);}
    let layer=ui.layer_id();
    let start=ui.ctx().graphics(|g|g.get(layer).map_or(0,|l|l.next_idx().0));
    let opacity=ui.opacity();
    ui.set_opacity(opacity*k.clamp(0.0,1.0));
    let response=add(ui);
    ui.set_opacity(opacity);
    let c=response.rect.center().to_vec2();
    let transform=TSTransform::from_translation(c+Vec2::new(0.0,rise*(1.0-k)))*TSTransform::from_scaling(1.0-shrink*(1.0-k))*TSTransform::from_translation(-c);
    ui.ctx().graphics_mut(|g|{let list=g.entry(layer);let end=list.next_idx();list.transform_range(egui::layers::ShapeIdx(start),end,transform);});
    ui.ctx().request_repaint();
    response
}

#[derive(Clone,Copy,PartialEq,Eq)]
enum Look{Primary,Secondary}

/// A web `.primary-button` / `.secondary-button` at a chosen size: `width` None fits the label (padding 15 / 17),
/// `Some` stretches it, as inside the input and insight cards. The primary label is left-aligned, the secondary
/// centred. `arrow` adds the web label's trailing "↗" to the drawing only: the accessible name stays `text`. Hover
/// brightens and lifts 1 point; press scales to .975; disabled is drawn at .48 opacity.
#[allow(clippy::too_many_arguments)]
fn button(ui:&mut Ui,t:&Theme,look:Look,text:&str,arrow:bool,enabled:bool,width:Option<f32>,height:f32)->Response{
    let label=if arrow{format!("{text} \u{2197}")}else{text.to_owned()};
    let family=if look==Look::Primary{theme::semibold()}else{egui::FontFamily::Proportional};
    let galley=ui.painter().layout_no_wrap(label,FontId::new(13.0,family),if look==Look::Primary{Color32::WHITE}else{t.p.ink});
    let pad=if look==Look::Primary{15.0}else{17.0};
    let size=Vec2::new(width.unwrap_or(galley.size().x+2.0*pad),height);
    let (rect,response)=ui.allocate_exact_size(size,if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,enabled,text));
    if !ui.is_rect_visible(rect){return response;}
    let ctx=ui.ctx().clone();
    let down=response.is_pointer_button_down_on();
    let hover=motion::approach(&ctx,response.id.with("hover"),if enabled&&(response.hovered()||response.has_focus()){1.0}else{0.0},t.tween(0.45));
    let press=motion::approach(&ctx,response.id.with("press"),if enabled&&down{1.0}else{0.0},t.tween(if down{0.12}else{0.45}));
    let r=Rect::from_center_size(rect.center()-Vec2::new(0.0,hover),rect.size()*(1.0-0.025*press));
    let mut painter=ui.painter().clone();
    if !enabled{painter.multiply_opacity(0.48);}
    match look{
        Look::Primary=>{
            // The coloured glow `0 12 26 -14 #4c54d4@.8` (hover `0 16 32 -14 @.9`).
            painter.add(css_shadow(r,Vec2::new(0.0,12.0+4.0*hover),26.0+6.0*hover,-14.0,t.p.accent_strong.gamma_multiply(0.8+0.1*hover)));
            let stops:Vec<(f32,Color32)>=theme::PRIMARY.iter().zip(theme::PRIMARY_HOVER.iter()).map(|((a,ca),(b,cb))|(a+(b-a)*hover,motion::mix(*ca,*cb,hover))).collect();
            painter.add(motion::gradient_rect(r,6.0,135.0,&stops));
            painter.add(glass::rims(r,6.0,Color32::from_white_alpha((76.0+13.0*hover) as u8),Color32::from_black_alpha(38)));
            painter.galley(Pos2::new(r.left()+pad,r.center().y-galley.size().y*0.5-1.0),galley,Color32::WHITE);
        }
        Look::Secondary=>{
            painter.rect(r,CornerRadius::same(6),motion::mix(t.p.tint,t.p.tint_hover,hover),Stroke::new(1.0,motion::mix(t.p.line_strong,t.p.accent.gamma_multiply(0.4),hover)),egui::StrokeKind::Inside);
            painter.add(glass::rims(r,6.0,t.p.rim.gamma_multiply(1.0-hover),Color32::TRANSPARENT));
            painter.galley(r.center()-galley.size()*0.5-Vec2::new(0.0,1.0),galley,t.p.ink);
            glass::register(&ctx,r,false);
        }
    }
    widgets::focus_ring(ui,t,&response,r,6.0);
    response
}

/// A CSS `box-shadow` (offset, blur, spread) as a mesh sampled densely across its soft edges, so a wide, flat
/// glow keeps the browser's Gaussian fall-off along its whole length. Drawn under the element that casts it.
fn css_shadow(rect:Rect,offset:Vec2,blur:f32,spread:f32,color:Color32)->Shape{
    let core=rect.translate(offset).expand(spread);
    if core.width()<=0.0||core.height()<=0.0||color.a()==0{return Shape::Noop;}
    // Abramowitz and Stegun 7.1.26.
    fn erf(x:f32)->f32{
        let t=1.0/(1.0+0.327_591_1*x.abs());
        let y=1.0-(((((1.061_405_4*t-1.453_152)*t)+1.421_413_7)*t-0.284_496_74)*t+0.254_829_6)*t*(-x*x).exp();
        y.copysign(x)
    }
    let k=1.0/((blur/2.0).max(0.01)*std::f32::consts::SQRT_2);
    let reach=1.5*blur;
    let axis=|v:f32,a:f32,b:f32|0.5*(erf((v-a)*k)-erf((v-b)*k));
    let samples=|a:f32,b:f32|{
        let mut v:Vec<f32>=(0..=12).flat_map(|i|{let f=i as f32/12.0;[a-reach+2.0*reach*f,b-reach+2.0*reach*f]}).collect();
        v.sort_by(f32::total_cmp);v.dedup_by(|x,y|(*x-*y).abs()<0.5);v
    };
    let (xs,ys)=(samples(core.left(),core.right()),samples(core.top(),core.bottom()));
    let mut mesh=egui::Mesh::default();
    for y in &ys{for x in &xs{
        mesh.colored_vertex(Pos2::new(*x,*y),color.gamma_multiply(axis(*x,core.left(),core.right())*axis(*y,core.top(),core.bottom())));
    }}
    let w=xs.len() as u32;
    for j in 0..ys.len() as u32-1{for i in 0..w-1{
        let a=j*w+i;
        mesh.add_triangle(a,a+1,a+w+1);mesh.add_triangle(a,a+w+1,a+w);
    }}
    Shape::mesh(mesh)
}

/// The trailing glyph of a text button.
#[derive(Clone,Copy,PartialEq,Eq)]
enum Glyph{UpRight,Down}

/// A web `.text-button`: no box, 12 px ink, underlined 4 points below the baseline, at least 40 tall
/// ([`widgets::text_link`]). The glyph is part of the drawing only; `info` names the control for assistive technology.
fn text_button(ui:&mut Ui,t:&Theme,text:&str,glyph:Glyph,enabled:bool,info:egui::WidgetInfo)->Response{
    widgets::text_link(ui,t,text,match glyph{Glyph::UpRight=>'\u{2197}',Glyph::Down=>'\u{2193}'},40.0,enabled,info)
}

/// The file picker (web `input[type=file]`): a pill button, padding 8 × 18, SemiBold, inset glass.
fn file_button(ui:&mut Ui,t:&Theme,text:&str,enabled:bool)->Response{
    let galley=ui.painter().layout_no_wrap(text.to_owned(),FontId::new(13.0,theme::semibold()),t.p.ink);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(galley.size().x+38.0,38.0),if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,enabled,text));
    if ui.is_rect_visible(rect){
        let hover=motion::approach(ui.ctx(),response.id.with("hover"),if enabled&&(response.hovered()||response.has_focus()){1.0}else{0.0},t.tween(0.45));
        let mut painter=ui.painter().clone();
        if !enabled{painter.multiply_opacity(0.48);}
        painter.add(glass::pill(rect,motion::mix(t.p.tint,t.p.tint_hover,hover),Stroke::new(1.0,motion::mix(t.p.line_strong,t.p.accent.gamma_multiply(0.4),hover))));
        painter.add(glass::rims(rect,19.0,t.p.rim,Color32::TRANSPARENT));
        painter.galley(rect.center()-galley.size()*0.5-Vec2::new(0.0,1.0),galley,t.p.ink);
        widgets::focus_ring(ui,t,&response,rect,19.0);
    }
    if enabled{response.on_hover_cursor(egui::CursorIcon::PointingHand)}else{response}
}

/// 01: analysis mode and the saved models.
fn perspective(ui:&mut Ui,t:&Theme,s:&State,cx:&Cx,entered:f64,actions:&mut Vec<Action>){
    let ids=s.ids(cx);
    let allowed:BTreeSet<&str>=rules::eligible_models(models(cx),&cx.catalog["schema"]).iter().filter_map(|m|m["id"].as_str()).collect();
    let extensive=s.mode==Mode::Extensive;
    widgets::card(ui,t,|ui|{
        heading_row(ui,t,"01","Choose your perspective",48.0,|ui|{
            if widgets::secondary(ui,t,"Refresh availability",true).on_hover_text("Reload the saved models and validation samples from the runtime").clicked(){actions.push(Action::Refresh);}
        });
        ui.add_space(18.0);
        field_label(ui,t,"Analysis mode");
        ui.add_space(8.0);
        let mut mode=s.mode;
        if widgets::segmented(ui,t,"analysis-mode",&mut mode,&[(Mode::Selected,"Selected models"),(Mode::Extensive,"Extensive \u{b7} all compatible models")]){actions.push(Action::Mode(mode));}
        ui.add_space(12.0);
        help(ui,t,&rules::selection_note(ids.len()));
        ui.add_space(16.0);
        // The saved models as chips in a wrapping row (gap 10). Each rises in as the page opens, 60 ms after the last.
        let now=ui.input(|i|i.time);
        ui.horizontal_wrapped(|ui|{
            ui.spacing_mut().item_spacing=Vec2::splat(10.0);
            for (i,model) in models(cx).iter().enumerate(){
                let id=model["id"].as_str().unwrap_or("");
                let ok=allowed.contains(id);
                let enabled=!extensive&&ok;
                let checked=if extensive{ok}else{s.selected.contains(id)};
                let label=model["label"].as_str().unwrap_or(id);
                let k=if t.motion{motion::ease_soft(((now-entered-0.06*i.min(9) as f64)/0.9).clamp(0.0,1.0) as f32)}else{1.0};
                let mut response=rising(ui,k,14.0,0.02,|ui|widgets::chip(ui,t,label,checked,enabled));
                let tip=model["reason"].as_str().filter(|r|!r.is_empty()).or(extensive.then_some("Extensive mode runs every available compatible model."));
                if let Some(tip)=tip{response=response.on_hover_text(tip);}
                if enabled&&response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked(){actions.push(Action::Toggle(id.to_owned(),!checked));}
            }
        });
        ui.add_space(4.0);
    });
}

/// 02: the input (included sample, CSV or feature rows), the schema and the run button.
fn observation(ui:&mut Ui,t:&Theme,s:&State,cx:&Cx,actions:&mut Vec<Action>){
    heading_row(ui,t,"02","Add an observation",27.0,|ui|{widgets::tag(ui,t,"Local / CPU",Tone::Neutral);});
    ui.add_space(18.0);
    field_label(ui,t,"Input source");
    ui.add_space(8.0);
    let mut kind=s.input_kind;
    if widgets::segmented(ui,t,"analysis-input",&mut kind,&[(InputKind::Sample,"Included sample"),(InputKind::Csv,"CSV"),(InputKind::Rows,"Feature rows")]){actions.push(Action::Kind(kind));}
    ui.add_space(16.0);
    match s.input_kind{
        InputKind::Sample=>{
            let list=samples(cx);
            let current=list.iter().find(|x|rules::sample_id(x)==s.sample_id);
            let label=field_label(ui,t,"Source-validation example");
            ui.add_space(8.0);
            let options:Vec<(String,String)>=list.iter().map(|x|(rules::sample_id(x),sample_label(x))).collect();
            let shown=current.map_or_else(String::new,sample_label);
            let (field,chosen)=evidence::select(ui,t,"analysis-sample",!list.is_empty(),&shown,&s.sample_id,&options);
            let _=field.labelled_by(label.id);
            if let Some(id)=chosen.filter(|id|*id!=s.sample_id){actions.push(Action::Sample(id));}
            ui.add_space(9.0);
            help(ui,t,&rules::sample_description(current));
            let info=egui::WidgetInfo::labeled(egui::Role::Link,current.is_some(),"Download this example CSV");
            if text_button(ui,t,"Download this example CSV",Glyph::UpRight,current.is_some(),info).on_hover_text("Save this validation example as a CSV in the prepared schema").clicked(){actions.push(Action::ExampleCsv);}
            file_note(ui,t,&s.example_note);
        }
        InputKind::Csv=>{
            field_label(ui,t,"Prepared traffic CSV \u{b7} 500 rows / 10 MB");
            ui.add_space(8.0+12.0);
            if file_button(ui,t,"Choose a CSV file",!s.csv_loading).on_hover_text("Choose a UTF-8 .csv file no larger than 10 MB").clicked(){actions.push(Action::PickCsv);}
            ui.add_space(12.0+9.0);
            help(ui,t,&s.csv_status);
            ui.add_space(9.0);
            help(ui,t,"Exact prepared feature names are required. Missing measurements are blank; measured zeros are 0.");
        }
        InputKind::Rows=>{
            let label=field_label(ui,t,"Ordered feature values \u{b7} JSON");
            ui.add_space(8.0);
            rows_editor(ui,t,&s.rows_text,label.id,actions);
            ui.add_space(9.0);
            help(ui,t,"Supply one row or a list of rows in schema order. Unavailable measurements use null.");
        }
    }
    // The schema disclosure: a hairline above, 20 points apart from its neighbours.
    ui.add_space(20.0);
    widgets::rule_colored(ui,t.p.line);
    ui.add_space(18.0);
    let names=cx.catalog["schema"]["feature_names"].as_array().map_or(&[][..],Vec::as_slice);
    evidence::details(ui,t,"analysis-schema","Feature schema & input limits",|ui|{
        ui.add_space(4.0);
        help(ui,t,&dots(&rules::schema_summary(names.len()),1));
        ui.add_space(12.0);
        Frame::new().fill(t.p.soft).corner_radius(CornerRadius::same(8)).inner_margin(Margin{left:16,right:12,top:12,bottom:12}).show(ui,|ui|{
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical().id_salt("analysis-schema-names").max_height(196.0).auto_shrink([false,true]).show(ui,|ui|{
                ui.spacing_mut().item_spacing.y=0.0;
                for (i,name) in names.iter().enumerate(){
                    ui.horizontal_top(|ui|{
                        ui.spacing_mut().item_spacing.x=0.0;ui.set_row_height(19.8);
                        let number=RichText::new(format!("{}.",i+1)).monospace().size(11.0).line_height(Some(19.8)).color(t.p.muted);
                        ui.add_sized([30.0,19.8],egui::Label::new(number));
                        ui.add(egui::Label::new(RichText::new(name.as_str().unwrap_or("")).monospace().size(11.0).line_height(Some(19.8)).color(t.p.ink)).wrap());
                    });
                }
            });
        });
        ui.add_space(4.0);
    });
    error_notice(ui,t,&s.input_error,20.0);
    ui.add_space(20.0);
    let running=s.active();
    let enabled=!s.ids(cx).is_empty()&&!s.starting&&!running&&!s.csv_loading;
    let width=ui.available_width();
    let label=rules::run_label(s.starting,s.mode);
    let run=button(ui,t,Look::Primary,label,!s.starting,enabled,Some(width),48.0);
    if run.on_disabled_hover_text(if running{"An analysis is running. Cancel it or wait for it to finish."}else{"Choose at least one available compatible model and an input."}).clicked(){actions.push(Action::Run);}
    ui.add_space(12.0);
    help(ui,t,"Predictions are hypotheses. Agreement does not establish ground truth.");
}

/// The feature-rows field (web `textarea`): radius 8, padding 14, seven 12-px mono lines (line height 1.7), inset
/// glass with the strong hairline; focus turns the border accent with a 4-pt ring.
fn rows_editor(ui:&mut Ui,t:&Theme,rows_text:&str,label:egui::Id,actions:&mut Vec<Action>){
    let mut text=rows_text.to_owned();
    let slot=ui.painter().add(Shape::Noop);
    let mut layouter=|ui:&Ui,buffer:&dyn egui::TextBuffer,wrap:f32|{
        let mut format=egui::TextFormat::simple(FontId::monospace(12.0),t.p.ink);format.line_height=Some(20.4);
        let mut job=LayoutJob::single_section(buffer.as_str().to_owned(),format);job.wrap.max_width=wrap;
        ui.painter().layout_job(job)
    };
    let inner=Frame::new().inner_margin(Margin::same(15)).show(ui,|ui|{
        let edit=egui::TextEdit::multiline(&mut text).frame(Frame::NONE).margin(Margin::ZERO).desired_rows(7).desired_width(f32::INFINITY)
            .layouter(&mut layouter).hint_text(RichText::new("[12, 0, null, \u{2026}]").monospace().size(12.0).color(t.p.quiet));
        ui.add(edit)
    });
    let edit=inner.inner;
    let rect=inner.response.rect;
    let focus=motion::approach(ui.ctx(),edit.id.with("ring"),if edit.has_focus(){1.0}else{0.0},t.tween(0.5));
    let hover=motion::approach(ui.ctx(),edit.id.with("hover"),if edit.hovered(){1.0}else{0.0},t.tween(0.45));
    let border=motion::mix(motion::mix(t.p.line_strong,t.p.accent.gamma_multiply(0.4),hover),t.p.accent.gamma_multiply(0.7),focus);
    let mut shapes=Vec::new();
    if focus>0.0{shapes.push(Shape::Rect(egui::epaint::RectShape::stroke(rect,CornerRadius::same(8),Stroke::new(4.0,t.p.accent.gamma_multiply(0.22*focus)),egui::StrokeKind::Outside)));}
    shapes.push(Shape::Rect(egui::epaint::RectShape::new(rect,CornerRadius::same(8),motion::mix(t.p.tint,t.p.tint_hover,hover),Stroke::new(1.0,border),egui::StrokeKind::Inside)));
    ui.painter().set(slot,Shape::Vec(shapes));
    if edit.labelled_by(label).on_hover_text("Ordered feature values as JSON").changed(){actions.push(Action::Rows(text));}
}

/// 03: the job, its progress, the agreement note and every model's own result.
fn results(ui:&mut Ui,t:&Theme,s:&State,actions:&mut Vec<Action>){
    heading_row(ui,t,"03","Follow the evidence",48.0,|ui|{
        if button(ui,t,Look::Secondary,"Export JSON",true,s.job.is_some(),None,48.0).on_hover_text("Save the job, its input and the explanations as JSON").clicked(){actions.push(Action::Export);}
    });
    file_note(ui,t,&s.export_note);
    let Some(job)=&s.job else{
        empty_state(ui,t);
        error_notice(ui,t,&s.job_error,0.0);
        return;
    };
    let status=job["status"].as_str().unwrap_or("");
    let running=s.active();
    ui.add_space(20.0);
    let buttons=running||s.polling_paused;
    row(ui,if buttons{48.0}else{22.0},|ui|{
        ui.spacing_mut().item_spacing.x=12.0;
        let tone=match status{"queued"|"running"=>Tone::Accent,"failed"|"incompatible"=>Tone::Negative,_=>Tone::Neutral};
        widgets::tag(ui,t,&rules::sentence_case(status),tone);
        if running&&widgets::secondary(ui,t,"Cancel remaining work",!s.cancelling).clicked(){actions.push(Action::Cancel);}
        if s.polling_paused&&widgets::secondary(ui,t,"Check progress",true).on_hover_text("Ask the runtime for this job's progress again").clicked(){actions.push(Action::Resume);}
    });
    ui.add_space(16.0);
    let progress=rules::progress_line(job);
    field_label(ui,t,&progress);
    ui.add_space(19.0);
    progress_bar(ui,t,&progress,rules::progress_fraction(job));
    ui.add_space(12.0);
    help(ui,t,&dots(&rules::job_source_line(job),2));
    ui.add_space(16.0);
    let label=field_label(ui,t,"Inspect observation");
    ui.add_space(8.0);
    let options:Vec<(usize,String)>=(0..rules::row_count(job)).map(|i|(i,format!("Observation {}",i+1))).collect();
    let (field,chosen)=evidence::select(ui,t,"analysis-row",true,&format!("Observation {}",s.row_index+1),&s.row_index,&options);
    let _=field.labelled_by(label.id);
    if let Some(row)=chosen.filter(|row|*row!=s.row_index){actions.push(Action::FocusRow(row));}
    ui.add_space(12.0);
    let models=job["models"].as_array().map_or(&[][..],Vec::as_slice);
    // The agreement note (web `.agreement-note`): a soft block, padding 12 × 14, 12 px, line height 1.65.
    Frame::new().fill(t.p.soft).corner_radius(CornerRadius::same(8)).inner_margin(Margin::symmetric(14,12)).show(ui,|ui|{
        ui.set_width(ui.available_width());
        ui.add(egui::Label::new(RichText::new(rules::agreement_note(&rules::agreement(models,s.row_index))).size(12.0).line_height(Some(19.8)).color(t.p.ink)).wrap());
    });
    let job_id=job["id"].as_str().unwrap_or("");
    for (i,model) in models.iter().enumerate(){
        ui.add_space(if i==0{12.0}else{10.0});
        result_item(ui,t,job_id,model,s.row_index,s.evidence_model==model["model_id"].as_str().unwrap_or("\u{0}"),actions);
    }
    error_notice(ui,t,&s.job_error,12.0);
}

/// Before any job (web `.native-empty`): at least 260 tall with padding 30, the copy centred both ways.
fn empty_state(ui:&mut Ui,t:&Theme){
    let key=ui.scope_id().with("netsec-empty-copy");
    let copy:f32=ui.data(|d|d.get_temp(key)).unwrap_or(161.3);
    let top=ui.cursor().top();
    ui.add_space(30.0+((200.0-copy)/2.0).max(0.0));
    let start=ui.cursor().top();
    // The web copy: eyebrow (line 1.5), h3 (28 px in a 42-pt line box), the paragraph and its 13-pt bottom margin. The
    // gaps between them are the measured glyph distances of the web build (egui sets Inter a little differently).
    ui.vertical_centered(|ui|{
        ui.label(theme::eyebrow("A decision, with context",t).line_height(Some(16.5)));
        ui.add_space(19.0);
        ui.label(RichText::new("Your analysis starts here.").family(theme::bold()).size(28.0).extra_letter_spacing(-1.0).line_height(Some(42.0)).color(t.p.ink));
        ui.add_space(12.0+12.0);
        let width=ui.available_width().min(340.0);
        ui.allocate_ui_with_layout(Vec2::new(width,0.0),Layout::top_down(Align::Center),|ui|{
            ui.set_max_width(width);
            ui.label(RichText::new("Select models and an input. Each model\u{2019}s actual result and elapsed time will appear here.").size(13.0).line_height(Some(23.4)).color(t.p.muted));
        });
        ui.add_space(13.0);
    });
    let used=ui.cursor().top()-start;
    if (used-copy).abs()>0.5{ui.data_mut(|d|d.insert_temp(key,used));ui.ctx().request_repaint();}
    ui.add_space((260.0-(ui.cursor().top()-top)).max(30.0));
}

/// The job's progress (web `progress`): a full pill 8 tall, soft track and accent fill, named by the line above it
/// (React ties `<progress>` to that label) with its percentage.
fn progress_bar(ui:&mut Ui,t:&Theme,label:&str,fraction:f32){
    let (rect,response)=ui.allocate_exact_size(Vec2::new(ui.available_width(),8.0),Sense::hover());
    response.widget_info(||{
        let mut info=egui::WidgetInfo::labeled(egui::Role::ProgressIndicator,true,label);
        info.value=Some((f64::from(fraction)*100.0).floor());
        info
    });
    let painter=ui.painter();
    painter.rect_filled(rect,CornerRadius::same(4),t.p.soft);
    if fraction>0.0{
        painter.rect_filled(Rect::from_min_size(rect.min,Vec2::new((rect.width()*fraction.min(1.0)).max(8.0),rect.height())),CornerRadius::same(4),t.p.accent);
    }
}

/// A probability chip (web `.result-alternatives li`): a pill, padding 5 × 10, soft fill, 11 px ink. Its size is known
/// before it is placed, so a wrapping row moves it to the next line instead of squeezing it.
fn probability(ui:&mut Ui,t:&Theme,text:&str){
    let galley=ui.painter().layout_no_wrap(text.to_owned(),FontId::proportional(11.0),t.p.ink);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(galley.size().x+20.0,26.5),Sense::hover());
    ui.painter().rect_filled(rect,CornerRadius::same(20),t.p.soft);
    ui.painter().galley(rect.center()-galley.size()/2.0,galley,t.p.ink);
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,text));
}

/// One model's own result for the inspected observation (never a substitute when it has none): inset glass, radius
/// 9, padding 16; the focused model's border turns iris, a failed one is tinted. It focuses in as it first appears.
fn result_item(ui:&mut Ui,t:&Theme,job_id:&str,model:&Value,row:usize,focused:bool,actions:&mut Vec<Action>){
    let status=model["status"].as_str().unwrap_or("");
    let failed=matches!(status,"failed"|"incompatible");
    let (fill,line)=match (failed,t.dark){
        (true,false)=>(Color32::from_rgba_unmultiplied(239,220,215,105),Color32::from_rgba_unmultiplied(146,65,49,92)),
        (true,true)=>(Color32::from_rgba_unmultiplied(244,164,147,28),Color32::from_rgba_unmultiplied(242,147,126,89)),
        _=>(t.p.tint,t.p.glass_line),
    };
    let line=if focused{if t.dark{Color32::from_rgb(0x8a,0x95,0xff)}else{Color32::from_rgb(0x5e,0x64,0xd7)}}else{line};
    let id=model["model_id"].as_str().unwrap_or("").to_owned();
    // Focus-in (850 ms): from transparent, 8 points lower and .985 scale.
    let key=egui::Id::unique(("netsec-result-in",job_id,id.as_str()));
    let now=ui.input(|i|i.time);
    let since=now-ui.data_mut(|d|*d.get_temp_mut_or_insert_with(key,||now));
    let k=if t.motion{motion::ease_soft((since/0.85).clamp(0.0,1.0) as f32)}else{1.0};
    let width=ui.available_width();
    rising(ui,k,8.0,0.015,|ui|{
        ui.allocate_ui_with_layout(Vec2::new(width,0.0),Layout::top_down(Align::Min),|ui|{
            glass_inset(ui,t,17,fill,line,|ui|result_body(ui,t,model,row,status,focused,&id,actions));
        }).response
    });
}

#[allow(clippy::too_many_arguments)]
fn result_body(ui:&mut Ui,t:&Theme,model:&Value,row:usize,status:&str,focused:bool,id:&str,actions:&mut Vec<Action>){
    // Heading: the model name (15 px Bold) and, on the right, its status and time (10 px upper case, tracked).
    let width=ui.available_width();
    let mut format=egui::TextFormat::simple(FontId::proportional(10.0),t.p.ink);format.extra_letter_spacing=0.7;format.line_height=Some(15.0);
    let status_galley=ui.painter().layout_job(LayoutJob::single_section(dots(&rules::model_status_line(model),1).to_uppercase(),format));
    let top=ui.cursor().min;
    let name_width=(width-status_galley.size().x-12.0).max(80.0);
    let mut name=ui.new_child(UiBuilder::new().max_rect(Rect::from_min_size(top,Vec2::new(name_width,f32::INFINITY))).layout(Layout::top_down(Align::Min)));
    name.add(egui::Label::new(RichText::new(model["label"].as_str().unwrap_or("")).family(theme::bold()).size(15.0).line_height(Some(19.5)).color(t.p.ink)).wrap());
    let name_rect=name.min_rect();
    let status_text=rules::model_status_line(model);
    let status_rect=Rect::from_min_size(Pos2::new(top.x+width-status_galley.size().x,top.y+(19.5-status_galley.size().y)/2.0),status_galley.size());
    ui.painter().galley(status_rect.min,status_galley,t.p.ink);
    ui.advance_cursor_after_rect(name_rect.union(status_rect));
    ui.interact(status_rect,ui.scope_id().with(("result-status",id)),Sense::hover()).widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,&status_text));
    let prediction=Some(&model["predictions"][row]).filter(|p|status=="completed"&&rules::truthy(p));
    match prediction{
        Some(prediction)=>{
            ui.add_space(14.0);
            ui.add(egui::Label::new(RichText::new(rules::prediction_title(prediction)).family(theme::bold()).size(21.0).line_height(Some(26.25)).color(t.p.ink)).wrap());
            ui.add_space(7.0);
            help(ui,t,&dots(&rules::score_line(prediction),1));
            if let Some(line)=rules::attack_line(prediction){ui.add_space(5.0);help(ui,t,&dots(&line,1));}
            let alternatives=rules::alternatives(prediction);
            if !alternatives.is_empty(){
                ui.add_space(11.0);
                ui.horizontal_wrapped(|ui|{ui.spacing_mut().item_spacing=Vec2::new(8.0,8.0);ui.set_row_height(26.5);for item in &alternatives{probability(ui,t,&last_dot(item));}});
            }
            ui.add_space(12.0);
            let info=egui::WidgetInfo::selected(egui::Role::Button,true,focused,"Inspect this model");
            if text_button(ui,t,"Inspect this model",Glyph::Down,true,info).on_hover_text("Show this model's evidence in 04 Why this result?").clicked(){actions.push(Action::FocusModel(id.to_owned()));}
        }
        None=>{ui.add_space(5.0);help(ui,t,&rules::model_message(model));}
    }
    ui.add_space(10.0);
    let mut format=egui::TextFormat::simple(FontId::monospace(10.0),t.p.ink);format.line_height=Some(16.0);
    let mut job=LayoutJob::single_section(format!("Artifact {}",model["artifact_sha256"].as_str().unwrap_or("")),format);
    job.wrap=egui::text::TextWrapping{max_width:width,break_anywhere:true,..Default::default()};
    ui.add(egui::Label::new(job));
    ui.add_space(10.0);
}

/// 04: the XAI explanation of the inspected prediction and the plain-English chat about it.
fn why(ui:&mut Ui,t:&Theme,s:&mut State,cx:&mut Cx,actions:&mut Vec<Action>){
    let binding=s.binding();
    widgets::card(ui,t,|ui|{
        heading_row(ui,t,"04","Why this result?",27.0,|ui|{widgets::tag(ui,t,"On request",Tone::Neutral);});
        ui.add_space(15.0);
        ui.add(egui::Label::new(RichText::new(dots(&rules::evidence_source(s.job.as_ref(),binding.as_ref()),2)).size(13.0).line_height(Some(22.1)).color(t.p.muted)).wrap());
        ui.add_space(22.0);
        // Two insight cards (1fr | 1fr, gap 24) that end on one line.
        home::columns_gap(ui,"analysis-insight",&[1.0,1.0],TWO_COLUMNS,true,24.0,|i,ui,fill|{
            motion::reveal(ui,t.motion,|ui|{
                if i==0{insight_card(ui,t,fill,"Explainable AI",'\u{2197}',|ui|xai_card(ui,t,s,binding.as_ref(),actions))}
                else{insight_card(ui,t,fill,"Plain English",'\u{2727}',|ui|english_card(ui,t,s,cx,binding.is_some()))}
            })
        });
    });
}

/// An insight card (web `.insight-card`): inset glass, radius 9, padding 24; the 22-px title with its glyph on the
/// right, 15 points above the content. Stretched to `fill`; returns its natural height.
fn insight_card(ui:&mut Ui,t:&Theme,fill:f32,title:&str,glyph:char,add:impl FnOnce(&mut Ui))->f32{
    const PAD:f32=50.0;
    glass_inset(ui,t,25,t.p.tint,t.p.glass_line,|ui|{
        home::split_row(ui,28.6,|ui|{
            ui.label(RichText::new(title).family(theme::medium()).size(22.0).extra_letter_spacing(-1.0).line_height(Some(28.6)).color(t.p.ink));
        },|ui|{
            let (rect,_)=ui.allocate_exact_size(Vec2::new(16.0,22.0),Sense::hover());
            ui.painter().text(rect.center(),egui::Align2::CENTER_CENTER,glyph,FontId::proportional(15.0),t.p.ink);
        });
        ui.add_space(15.0);
        add(ui);
        home::fill_to(ui,(fill-PAD).max(0.0))+PAD
    })
}

fn xai_card(ui:&mut Ui,t:&Theme,s:&State,binding:Option<&Binding>,actions:&mut Vec<Action>){
    let completed=s.job.as_ref().map(|job|rules::completed_models(job,s.row_index)).unwrap_or_default();
    ui.add_space(15.0);
    let label=field_label(ui,t,"Completed model");
    ui.add_space(8.0);
    let shown=completed.iter().find(|m|m["model_id"].as_str()==Some(s.evidence_model.as_str()))
        .map_or(if completed.is_empty(){"No completed models"}else{""},|m|m["label"].as_str().unwrap_or(""));
    let options:Vec<(String,String)>=completed.iter().map(|m|(m["model_id"].as_str().unwrap_or("").to_owned(),m["label"].as_str().unwrap_or("").to_owned())).collect();
    let (field,chosen)=evidence::select(ui,t,"analysis-evidence-model",!completed.is_empty(),shown,&s.evidence_model,&options);
    let _=field.labelled_by(label.id);
    if let Some(id)=chosen.filter(|id|*id!=s.evidence_model){actions.push(Action::FocusModel(id));}
    ui.add_space(16.0);
    let label=field_label(ui,t,"Explanation method");
    ui.add_space(8.0);
    let options:Vec<(&'static str,String)>=rules::METHODS.iter().map(|(id,label,_)|(*id,dots(label,1))).collect();
    let (field,chosen)=evidence::select(ui,t,"analysis-xai-method",binding.is_some(),&dots(rules::method_label(s.method),1),&s.method,&options);
    let _=field.labelled_by(label.id);
    if let Some(method)=chosen.filter(|m|*m!=s.method){actions.push(Action::Method(method));}
    ui.add_space(9.0);
    help(ui,t,rules::method_note(s.method));
    ui.add_space(15.0);
    let width=ui.available_width();
    let explain=button(ui,t,Look::Secondary,"Explain this prediction",false,binding.is_some()&&!s.evidence.busy,Some(width),45.0)
        .on_disabled_hover_text(if s.evidence.busy{"An explanation is running."}else{"Complete a model prediction to inspect its evidence."});
    if explain.clicked(){actions.push(Action::Explain);}
    ui.add_space(9.0);
    if s.evidence.busy{
        row(ui,21.0,|ui|{ui.spacing_mut().item_spacing.x=8.0;ui.add(egui::Spinner::new().size(14.0).color(t.p.accent));help(ui,t,&s.evidence.status);});
    }else if !s.evidence.status.is_empty(){help(ui,t,&s.evidence.status);}
    error_notice(ui,t,&s.evidence.error,9.0);
    if let Some(explanation)=&s.evidence.explanation{
        ui.add_space(21.0);
        evidence::explanation_view(ui,"analysis-xai",explanation,t);
    }
}

fn english_card(ui:&mut Ui,t:&Theme,s:&mut State,cx:&mut Cx,bound:bool){
    ui.add_space(17.0);
    ui.add(egui::Label::new(RichText::new("A local language model translates the selected XAI result into plain English: what it shows for this result and why the model gave this answer. Each sentence is checked before it is shown.").size(13.0).line_height(Some(23.4)).color(t.p.muted)).wrap());
    ui.add_space(15.0);
    help(ui,t,"Local language model \u{b7} GPU first; on CPU answers are slower \u{b7} on request");
    let explained=s.evidence.explanation.is_some();
    if bound&&!explained{ui.add_space(9.0);help(ui,t,rules::CHOOSE_XAI);}
    let enabled=bound&&explained&&!s.chat.opening();
    let why_disabled=if !bound{"Complete a model prediction to inspect its evidence."}else if !explained{rules::CHOOSE_XAI}else{"Pinning the evidence for the chat."};
    let width=ui.available_width();
    let mut open=None;
    ui.add_space(16.0);
    if button(ui,t,Look::Primary,"Explain in plain English",true,enabled,Some(width),45.0).on_disabled_hover_text(why_disabled).clicked(){open=Some(true);}
    ui.add_space(15.0);
    if button(ui,t,Look::Secondary,rules::chat_button_label(s.chat.opening(),s.chat.is_open()),false,enabled,Some(width),45.0).on_disabled_hover_text(why_disabled).clicked(){open=Some(false);}
    if let Some(explain)=open{s.chat.open(cx,explain);}
    error_notice(ui,t,s.chat.error(),10.0);
    // The chat lays itself out with the app's normal spacing.
    let spacing=ui.ctx().global_style().spacing.item_spacing.y;
    ui.spacing_mut().item_spacing.y=spacing;
    s.chat.show(ui,cx);
}

/// Debug builds only: `NETSEC_DEV_DEMO=analysis:<text>` runs the first validation sample whose id, label or name
/// contains the text, then asks for a SHAP explanation of the first completed model, so the screenshot scenes show
/// results and evidence. Once the job has finished the page scrolls to the results (light theme) or to the evidence
/// (dark theme); `NETSEC_DEV_DEMO_SCROLL=top|results|evidence|end` fixes the target for both.
#[cfg(debug_assertions)]
mod demo{
    use super::*;
    #[derive(Default)]
    pub struct Demo{checked:bool,needle:Option<String>,ran:bool,explained:bool,scroll:Option<String>,settled:(String,bool),frames:u32}

    pub fn drive(s:&mut State,cx:&mut Cx,ctx:&egui::Context){
        if !s.demo.checked{
            s.demo.checked=true;
            let spec=std::env::var("NETSEC_DEV_DEMO").unwrap_or_default();
            if let Some(rest)=spec.strip_prefix("analysis"){
                s.demo.needle=Some(rest.trim_start_matches(':').to_lowercase());
                s.demo.scroll=std::env::var("NETSEC_DEV_DEMO_SCROLL").ok();
            }
        }
        let Some(needle)=s.demo.needle.clone() else{return};
        if !s.demo.ran{
            if s.ids(cx).is_empty(){return;}
            // `analysis:rows=<json>` runs typed feature rows instead (to see the rows input and its messages).
            if let Some(rows)=needle.strip_prefix("rows="){
                s.invalidate(cx);s.input_kind=InputKind::Rows;s.rows_text=rows.to_owned();s.run(ctx,cx);s.demo.ran=true;s.demo.explained=true;
                return;
            }
            let found=samples(cx).iter().find(|x|["id","label","display_name"].iter().any(|k|rules::metadata_value(&x[*k]).to_lowercase().contains(&needle)));
            let Some(id)=found.map(rules::sample_id) else{if !samples(cx).is_empty(){s.demo.needle=None;}return};
            if s.input_kind!=InputKind::Sample{s.invalidate(cx);s.input_kind=InputKind::Sample;}
            s.sample_id=id;s.run(ctx,cx);s.demo.ran=true;
            return;
        }
        if !s.demo.explained&&!s.active()&&s.binding().is_some(){
            s.method="shap";s.sync_evidence();s.explain(ctx,cx);s.demo.explained=true;
        }
    }

    /// Scrolls the page to the demo target for a moment whenever the target or the evidence on screen changes.
    pub fn scroll(ui:&mut Ui,s:&mut State,dark:bool,anchors:&[(&str,f32)]){
        if s.demo.needle.is_none()||!s.demo.ran||s.active(){return;}
        let target=s.demo.scroll.clone().unwrap_or_else(||if dark{"evidence"}else{"results"}.into());
        let key=(target.clone(),s.evidence.explanation.is_some());
        if key!=s.demo.settled{s.demo.settled=key;s.demo.frames=0;}
        if s.demo.frames>=60{return;}
        s.demo.frames+=1;
        if let Some((_,y))=anchors.iter().find(|(name,_)|*name==target){
            let align=if target=="end"{Align::Max}else{Align::Min};
            ui.scroll_to_rect(Rect::from_min_size(Pos2::new(ui.min_rect().left(),*y-12.0),Vec2::new(1.0,1.0)),Some(align));
        }
        ui.ctx().request_repaint();
    }
}

#[cfg(test)]mod tests{
    use super::*;
    use serde_json::json;

    fn job(status:&str)->Value{
        json!({"id":"job-1","status":status,"input":{"id":"input-1","row_count":1,"origin":"sample"},"progress":{"completed":0,"total":1},
            "models":[{"model_id":"xgboost","label":"XGBoost","status":if status=="cancelled"{"cancelled"}else{"running"},"predictions":[]}]})
    }

    /// Review finding: a cancel reply arriving between two status checks left the next check scheduled for a job
    /// that had stopped, so the page asked for a repaint on every frame. React's poll loop returns on a terminal state.
    #[test]fn a_cancel_reply_drops_the_scheduled_status_check(){
        let mut state=State::default();
        state.publish(job("running")).unwrap();
        state.next_poll=Some(Instant::now()+POLL_ACTIVE);
        state.publish(job("cancelled")).unwrap();
        assert_eq!(state.next_poll,None);
    }

    #[test]fn an_active_job_keeps_its_scheduled_status_check(){
        let mut state=State::default();
        state.next_poll=Some(Instant::now()+POLL_ACTIVE);
        state.publish(job("running")).unwrap();
        assert!(state.next_poll.is_some());
    }

    #[test]fn paused_checks_are_not_scheduled_but_an_explicit_check_is(){
        let mut state=State::default();
        state.publish(job("running")).unwrap();
        state.next_poll=Some(Instant::now());state.polling_paused=true;
        state.settle_schedule();
        assert_eq!(state.next_poll,None);
        // "Check progress" asks once even when the job has already stopped, as React's resume() does.
        let mut state=State::default();
        state.publish(job("cancelled")).unwrap();
        state.start_polling(Instant::now());state.force_poll=true;
        state.settle_schedule();
        assert!(state.next_poll.is_some());
    }
}
