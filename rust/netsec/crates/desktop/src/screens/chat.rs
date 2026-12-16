//! The evidence chat shared by CSV analysis and Live screening: port of `Chat.tsx` (EvidenceChat) and
//! `chatNavigation.ts` (useOpenChat). The rules and their tests live in `logic::chat`; this file makes the runtime
//! calls (always through the bridge, never on the UI thread) and draws the conversation.
use super::Cx;
use crate::{bridge::Task,glass,logic::chat::{self as rules,Generation,Item,Next,Reveal,Watch},motion,theme::{self,size,Theme},widgets::{self,Tone}};
use egui::{text::{LayoutJob,TextFormat},Align,Color32,CornerRadius,FontId,Frame,Key,KeyboardShortcut,Layout,Margin,Modifiers,Pos2,Rect,RichText,Sense,Stroke,StrokeKind,Ui,Vec2};
use netsec_runtime::service::{self,ChatMessage,ChatReset,Failure};
use serde_json::{Map,Value};
use std::time::Duration;

type Answer=Result<Value,Failure>;

/// The evidence chat for one host panel. The host keeps one `ChatPanel` per page and:
/// - calls `set_source` every frame with the evidence the chat would pin (`None` when nothing is selected);
/// - calls `open(cx, explain)` from its "Explain in plain English" (`explain=true`) and "Open evidence chat"
///   (`explain=false`) buttons, disabled while `opening()`;
/// - calls `show(ui, cx)` where the conversation belongs (draws nothing while closed). Call it every frame, open or
///   not: it also completes a pending open;
/// - calls `close(cx)` from `leave`.
#[derive(Default)]
pub struct ChatPanel{
    source:Option<Value>,
    /// The source as JSON text: a new key cancels a pending open (`useOpenChat`'s effect on `key`).
    key:String,
    opens:Generation,
    pending:Option<Opening>,
    error:String,
    chat:Option<Conversation>,
    /// A context left mid-answer: its next load resets it first, so the abandoned turn never shows
    /// (React's `cancelling` map).
    cancelled:Option<String>,
    /// The window's context, for the repaint when a background call finishes.
    ctx:Option<egui::Context>,
}

struct Opening{ticket:u64,key:String,explain:bool,task:Task<Answer>}

impl ChatPanel{
    /// The `chat_create` body: `{model_id, job_id, row_index, explanation_id?}` (CSV analysis) or
    /// `{model_id, observation_id}` (Live). A changed source cancels a pending open; an open conversation stays
    /// until it is closed.
    pub fn set_source(&mut self,source:Option<Value>){
        let key=source.as_ref().map(Value::to_string).unwrap_or_default();
        if key!=self.key{self.key=key;self.opens.next();self.pending=None;self.error.clear();}
        self.source=source;
    }

    /// Pins the source as a chat context and shows the conversation; `explain` also asks for the initial
    /// plain-English explanation.
    pub fn open(&mut self,cx:&mut Cx,explain:bool){
        let Some(source)=self.source.clone() else{return};
        if self.pending.is_some(){return;}
        let ticket=self.opens.next();self.error.clear();
        let task=cx.bridge.call(&self.repaint(),move|app|{
            let request=serde_json::from_value(source).map_err(|e|Failure::new(400,format!("The evidence could not be pinned: {e}")))?;
            service::chat_create(app,request)
        });
        self.pending=Some(Opening{ticket,key:self.key.clone(),explain,task});
    }

    /// A context is being created (disable the open buttons).
    pub fn opening(&self)->bool{self.pending.is_some()}

    /// The last open failure, or empty.
    pub fn error(&self)->&str{&self.error}

    pub fn is_open(&self)->bool{self.chat.is_some()}

    /// Draws the conversation while open.
    pub fn show(&mut self,ui:&mut Ui,cx:&mut Cx){self.show_filling(ui,cx,0.0);}

    /// `show`, with `spare` height the host card has below its content: the transcript grows into it, so the
    /// composer sits at the bottom of the card (React's flex column).
    pub fn show_filling(&mut self,ui:&mut Ui,cx:&mut Cx,spare:f32){
        self.ctx=Some(ui.ctx().clone());
        self.settle_open(cx);
        // The bridge repaints when the call returns; this only covers an open started before the first `show`.
        if self.pending.is_some(){ui.ctx().request_repaint_after(Duration::from_millis(250));}
        #[cfg(debug_assertions)]self.demo_open(cx);
        let Some(chat)=&mut self.chat else{return};
        if chat.show(ui,cx,spare){self.close(cx);}
    }

    /// Debug builds: `NETSEC_DEV_DEMO_CHAT=explain` (or `discuss`) opens the chat once, as its button would, as soon as
    /// the host has evidence to pin, so screenshots show the conversation (`NETSEC_DEV_DEMO_ASK` then asks a follow-up).
    /// It goes through the same `open` as the buttons: the runtime pins the evidence and the explainer gate applies.
    #[cfg(debug_assertions)]
    fn demo_open(&mut self,cx:&mut Cx){
        static MODE:std::sync::OnceLock<Option<bool>>=std::sync::OnceLock::new();
        static DONE:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
        let Some(explain)=*MODE.get_or_init(||match std::env::var("NETSEC_DEV_DEMO_CHAT").ok().as_deref(){Some("explain")=>Some(true),Some("discuss")=>Some(false),_=>None}) else{return};
        // Wait for evidence with an XAI result (CSV analysis) or a scored window (Live), as a person would.
        let ready=self.source.as_ref().is_some_and(|s|s.get("explanation_id").is_some()||s.get("observation_id").is_some());
        if !ready||self.chat.is_some()||self.pending.is_some(){return;}
        if DONE.swap(true,std::sync::atomic::Ordering::Relaxed){return;}
        self.open(cx,explain);
    }

    /// Cancels any answer in progress and resets the conversation.
    pub fn close(&mut self,cx:&mut Cx){
        self.opens.next();self.pending=None;self.error.clear();
        if let Some(chat)=self.chat.take(){if chat.busy{self.cancel(cx,chat.id);}}
    }

    /// Opening or answering.
    pub fn busy(&self)->bool{self.pending.is_some()||self.chat.as_ref().is_some_and(|c|c.busy||c.loading)}

    fn repaint(&self)->egui::Context{self.ctx.clone().unwrap_or_default()}

    /// Aborting a request does not stop the server's turn, which holds the only language slot; closing or leaving
    /// mid-answer therefore resets the context (which also discards the abandoned turn).
    fn cancel(&mut self,cx:&Cx,id:String){
        let context_id=id.clone();
        drop(cx.bridge.call(&self.repaint(),move|app|service::chat_reset(app,ChatReset{context_id})));
        self.cancelled=Some(id);
    }

    fn settle_open(&mut self,cx:&mut Cx){
        let Some(result)=self.pending.as_mut().and_then(|o|o.task.poll()) else{return};
        let Some(opening)=self.pending.take() else{return};
        if !self.opens.current(opening.ticket)||opening.key!=self.key{return;}
        match result{
            Ok(view)=>match view["id"].as_str().filter(|id|!id.is_empty()){
                Some(id)=>{
                    let id=id.to_owned();
                    // Every open shows a fresh chat (React remounts it). One left mid-answer is cancelled; for the
                    // same context the new chat's load does that reset itself, before it reads the context.
                    if let Some(old)=self.chat.take(){
                        if old.busy{if old.id==id{self.cancelled=Some(old.id);}else{self.cancel(cx,old.id);}}
                    }
                    let reset_first=self.cancelled.as_deref()==Some(id.as_str());
                    if reset_first{self.cancelled=None;}
                    let mut chat=Conversation::new(id,opening.explain);
                    chat.load(cx,&self.repaint(),reset_first);
                    self.chat=Some(chat);
                }
                None=>self.error=rules::NO_CONTEXT.into(),
            },
            Err(failure)=>self.error=failure.message,
        }
    }
}

/// One open discussion of a pinned context (`EvidenceChat`).
struct Conversation{
    id:String,
    /// "Explain in plain English" opened it: ask for the initial explanation once the context has loaded.
    initial:bool,
    /// The latest server view, merged (`merge_pending`) so a late view never removes a shown sentence.
    context:Option<Value>,
    loading:bool,
    busy:bool,
    error:String,
    question:String,
    /// The index of the reply that has just arrived and is still being released onto the screen.
    fresh:Option<usize>,
    reveal:Reveal,
    /// The (request, index) the reveal belongs to: a new turn, a clear or a reload starts a fresh one.
    reveal_for:Option<(u64,usize)>,
    tickets:Generation,
    ticket:u64,
    call:Option<Call>,
    watch:Option<Watch>,
    next_poll:f64,
    /// Drawing state: (message count, busy) last frame, whether the context was there, and one-shot requests.
    seen:(usize,bool),
    had_context:bool,
    arrived:bool,
    focus:bool,
    scroll_end:bool,
    /// Unique per opened chat (React remounts the panel on every open), so each open plays the panel's entrance.
    serial:u64,
    #[cfg(debug_assertions)]demo_ask:Option<String>,
}

/// Numbers the opened chats (`Conversation::serial`).
static OPENED:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);

struct Call{ticket:u64,kind:Kind,task:Task<Answer>}
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
enum Kind{Load,Send{message:bool},Poll,Recover,Reset}

impl Conversation{
    fn new(id:String,initial:bool)->Self{
        Self{id,initial,context:None,loading:true,busy:false,error:String::new(),question:String::new(),fresh:None,reveal:Reveal::default(),
            reveal_for:None,tickets:Generation::default(),ticket:0,call:None,watch:None,next_poll:0.0,seen:(0,false),had_context:false,
            arrived:false,focus:false,scroll_end:false,serial:OPENED.fetch_add(1,std::sync::atomic::Ordering::Relaxed),
            #[cfg(debug_assertions)]demo_ask:std::env::var("NETSEC_DEV_DEMO_ASK").ok().filter(|q|!q.trim().is_empty())}
    }

    /// A new request replaces the one in flight; its reply, if it still comes, is dropped.
    fn invalidate(&mut self)->u64{self.call=None;self.watch=None;self.ticket=self.tickets.next();self.ticket}

    fn request(&mut self,cx:&Cx,ctx:&egui::Context,kind:Kind,work:impl FnOnce(&std::sync::Arc<netsec_runtime::application::Application>)->Answer+Send+'static){
        self.call=Some(Call{ticket:self.ticket,kind,task:cx.bridge.call(ctx,work)});
    }

    fn view_request(&mut self,cx:&Cx,ctx:&egui::Context,kind:Kind){
        let id=self.id.clone();
        self.request(cx,ctx,kind,move|app|service::chat_view(app,&id));
    }

    /// Every server view goes through `merge_pending`.
    fn merge(&mut self,view:Value){
        let latest=self.context.as_ref().filter(|c|c["id"]==view["id"]);
        self.context=Some(rules::merge_pending(latest,view));
    }

    fn latest_busy(&self)->bool{self.context.as_ref().is_some_and(|c|c["busy"]==true)}
    fn message_count(&self)->usize{self.context.as_ref().and_then(|c|c["messages"].as_array()).map_or(0,Vec::len)}

    fn load(&mut self,cx:&Cx,ctx:&egui::Context,reset_first:bool){
        self.invalidate();self.context=None;self.question.clear();self.busy=false;self.error.clear();self.loading=true;self.fresh=None;
        let id=self.id.clone();
        self.request(cx,ctx,Kind::Load,move|app|{
            if reset_first{let _=service::chat_reset(app,ChatReset{context_id:id.clone()});}
            service::chat_view(app,&id)
        });
    }

    /// Starts a turn: a question, or (`None`) the initial explanation. Never without a selected XAI result.
    fn start(&mut self,cx:&Cx,ctx:&egui::Context,message:Option<String>){
        let Some(context)=&self.context else{return};
        if self.busy||!rules::xai_required(Some(context)).is_empty(){return;}
        let revision=context["revision"].as_u64().unwrap_or(0);
        self.invalidate();self.busy=true;self.error.clear();self.fresh=None;
        let kind=Kind::Send{message:message.is_some()};
        let request=ChatMessage{context_id:self.id.clone(),initial:message.is_none(),message,revision};
        self.request(cx,ctx,kind,move|app|service::chat_send(app,request));
    }

    fn reset(&mut self,cx:&Cx,ctx:&egui::Context){
        if self.context.is_none(){return;}
        self.invalidate();self.busy=true;self.error.clear();self.fresh=None;
        let context_id=self.id.clone();
        self.request(cx,ctx,Kind::Reset,move|app|service::chat_reset(app,ChatReset{context_id}));
    }

    /// Shows the error, then re-reads the context so the transcript matches the server; busy ends after that.
    fn fail(&mut self,cx:&Cx,ctx:&egui::Context,message:String){
        self.error=message;self.watch=None;
        self.view_request(cx,ctx,Kind::Recover);
    }

    fn begin_watch(&mut self,now:f64){
        if let Some(context)=&self.context{self.watch=Some(Watch::new(context,now));}
        self.next_poll=now+rules::POLL.as_secs_f64();
    }

    /// Takes a finished call's reply (at most one per frame).
    fn settle(&mut self,cx:&Cx,ctx:&egui::Context,now:f64){
        let Some(result)=self.call.as_mut().and_then(|c|c.task.poll()) else{return};
        let Some(call)=self.call.take() else{return};
        if !self.tickets.current(call.ticket){return;}
        match (call.kind,result){
            (Kind::Load,Ok(view))=>{
                self.loading=false;
                if view["id"]!=self.id.as_str(){return;}
                self.merge(view);
                let next=self.context.as_ref().map_or(Next::Idle,|c|rules::after_load(c,self.initial));
                match next{
                    Next::Watch=>{self.busy=true;self.fresh=Some(self.message_count()+1);self.begin_watch(now);}
                    Next::Explain=>self.start(cx,ctx,None),
                    Next::Idle=>{}
                }
            }
            (Kind::Load,Err(failure))=>{self.loading=false;self.error=failure.message;}
            (Kind::Send{message},Ok(turn))=>{
                if turn["context_id"]!=self.id.as_str(){self.fail(cx,ctx,rules::WRONG_CONTEXT.into());return;}
                // A gated question is answered at once by the app policy; an accepted one is busy and streams into `pending`.
                self.fresh=rules::fresh_after_send(&turn);self.merge(turn);
                if message{self.question.clear();}
                if self.latest_busy(){self.begin_watch(now);}else{self.busy=false;}
            }
            (Kind::Poll,Ok(view))=>{
                self.merge(view);
                if let (Some(watch),Some(context))=(&mut self.watch,&self.context){watch.observe(context,now);}
                if self.latest_busy(){self.next_poll=now+rules::POLL.as_secs_f64();}else{self.busy=false;self.watch=None;}
            }
            (Kind::Send{..}|Kind::Poll,Err(failure))=>self.fail(cx,ctx,failure.message),
            (Kind::Recover,result)=>{if let Ok(view)=result{self.merge(view);}self.busy=false;}
            (Kind::Reset,Ok(view))=>{self.merge(view);self.question.clear();self.busy=false;}
            (Kind::Reset,Err(failure))=>{self.error=failure.message;self.busy=false;}
        }
    }

    /// Polls a running turn every 300 ms; stops with the timeout copy after 90 s without progress.
    fn tick(&mut self,cx:&Cx,ctx:&egui::Context,now:f64){
        if self.call.is_some(){return;}
        let Some(watch)=&self.watch else{return};
        if watch.stalled(now){self.fail(cx,ctx,rules::TIMEOUT.into());return;}
        if now>=self.next_poll{self.view_request(cx,ctx,Kind::Poll);}
        else{ctx.request_repaint_after(Duration::from_secs_f64(self.next_poll-now));}
    }

    /// Returns true when the person asked to close the chat.
    fn show(&mut self,ui:&mut Ui,cx:&mut Cx,spare:f32)->bool{
        let now=ui.input(|i|i.time);let ctx=ui.ctx().clone();
        self.settle(cx,&ctx,now);
        self.tick(cx,&ctx,now);
        #[cfg(debug_assertions)]self.demo(cx,&ctx);
        // React's effects: focus the composer when a context arrives or an answer ends; follow the transcript to its end
        // when a message is added or the busy state changes.
        let seen=(self.message_count(),self.busy);
        if seen!=self.seen{self.scroll_end=true;}
        if self.context.is_some()&&!self.busy&&(self.seen.1||!self.had_context){self.focus=true;}
        self.seen=seen;self.had_context=self.context.is_some();
        // Its own layout: a host column may be justified, which would stretch the word spacing of wrapped text. The
        // panel enters with `focus-in` (0.9 s) each time it opens, as `.evidence-chat` does.
        let (t,key)=(*cx.theme,egui::Id::unique(("chat-panel",self.serial)));
        ui.with_layout(Layout::top_down(Align::Min),|ui|enter(ui,&t,key,now,PANEL_IN,|ui|self.draw(ui,cx,&ctx,now,spare))).inner
    }

    /// Debug builds: `NETSEC_DEV_DEMO_ASK=<question>` sends one follow-up once the first answer has finished.
    #[cfg(debug_assertions)]
    fn demo(&mut self,cx:&Cx,ctx:&egui::Context){
        if self.busy||self.message_count()==0||self.call.is_some(){return;}
        if let Some(question)=self.demo_ask.take().and_then(|q|rules::sendable(&q)){self.question=question.clone();self.start(cx,ctx,Some(question));}
    }

    fn draw(&mut self,ui:&mut Ui,cx:&mut Cx,ctx:&egui::Context,now:f64,spare:f32)->bool{
        let t=*cx.theme;
        let blocked=rules::xai_required(self.context.as_ref());
        let locked=self.busy||!blocked.is_empty();
        let (mut close,mut reset,mut send)=(false,false,false);
        let top=ui.cursor().min;
        // Every gap below is the CSS one (egui would add its item spacing between widgets).
        ui.spacing_mut().item_spacing.y=0.0;
        // `.evidence-chat` inside the Plain English card: 24 above, a hairline, 22 below.
        ui.add_space(24.0);
        let (rule,_)=ui.allocate_exact_size(Vec2::new(ui.available_width(),1.0),Sense::hover());
        ui.painter().rect_filled(rule,0.0,t.p.glass_line);
        ui.add_space(22.0);

        // Heading: the title (17 px SemiBold) over the pinned-evidence line, with [Clear chat][Close] on the right,
        // centred on them; the buttons move under the heading when the title block would be narrower than 220.
        let clear=if self.busy{"Cancel & clear"}else{"Clear chat"};
        let hint=if self.busy{"Stop the answer in progress and clear this discussion"}else{"Clear this discussion"};
        let small=Look{height:40.0,pad:14.0,..Look::SECONDARY};
        let label_width=|text:&str|ui.painter().layout_no_wrap(text.to_owned(),FontId::proportional(small.font),t.p.ink).size().x+2.0*small.pad+2.0;
        let buttons_width=(label_width(clear).ceil()+8.0+label_width("Close").ceil()).ceil();
        let mut buttons=|ui:&mut Ui|{
            ui.spacing_mut().item_spacing.x=8.0;
            if button(ui,&t,clear,self.context.is_some(),small).on_hover_text(hint).clicked(){reset=true;}
            if button(ui,&t,"Close",true,small).on_hover_text("Close this discussion").clicked(){close=true;}
        };
        let heading_text=heading_line(self.context.as_ref(),self.loading);
        let title_block=|ui:&mut Ui|{
            ui.label(RichText::new("Talk through the evidence").family(theme::semibold()).size(17.0).extra_letter_spacing(-0.3).line_height(Some(22.1)).color(t.p.ink));
            ui.add_space(2.0);
            paragraph_text(ui,&heading_text,size::SMALL,1.75,t.p.muted);
        };
        let width=ui.available_width();
        if width-buttons_width-16.0>=220.0{
            let row=ui.cursor().min;
            let left=ui.allocate_ui_with_layout(Vec2::new(width-buttons_width-16.0,0.0),Layout::top_down(Align::Min),title_block).response.rect;
            let height=left.height().max(small.height);
            let place=Rect::from_min_size(Pos2::new(row.x+width-buttons_width,row.y+(height-small.height)*0.5),Vec2::new(buttons_width,small.height));
            buttons(&mut ui.new_child(egui::UiBuilder::new().max_rect(place).layout(Layout::left_to_right(Align::Center))));
            ui.advance_cursor_after_rect(Rect::from_min_size(row,Vec2::new(width,height)));
        }else{
            ui.allocate_ui_with_layout(Vec2::new(width,0.0),Layout::top_down(Align::Min),title_block);
            ui.add_space(10.0);
            ui.allocate_ui_with_layout(Vec2::new(width,small.height),Layout::left_to_right(Align::Center),|ui|buttons(ui));
        }

        // Transcript (`.chat-messages`): 16 below the heading; at least 96 tall and at most min(560, 64 % of the window)
        // before it scrolls, growing into any `spare` height the card row leaves. Messages stack from the bottom, next to
        // the composer; before the first message its note (or the wait notice) sits centred in it.
        ui.add_space(16.0);
        let cap=(ctx.content_rect().height()*0.64).min(560.0);
        let least=96.0+spare.max(0.0);
        let items=self.context.as_ref().map(rules::items).unwrap_or_default();
        let context_id=self.id.clone();
        let scroll_end=std::mem::take(&mut self.scroll_end);
        // The jump to the end is instant: while an animated jump runs egui stops sticking to the end, and a question that
        // arrives during it would leave the wait notice below the visible part.
        let follow=!items.is_empty()||self.busy;
        let measured=egui::Id::unique(("chat-transcript-height",&context_id));
        // Its height is fixed by these numbers, not by the space the page has left below it (deep in a scrolled page that
        // is little or none, which would squeeze it to egui's 64-point minimum).
        let tall=cap.max(least);
        let layer=ui.layer_id();
        let first=ui.ctx().graphics(|g|g.get(layer).map_or(egui::layers::ShapeIdx(0),|l|l.next_idx()));
        let transcript=egui::ScrollArea::vertical().id_salt(("chat-transcript",&context_id)).max_height(tall).min_scrolled_height(tall).auto_shrink([false,true]).stick_to_bottom(follow).animated(false).show(ui,|ui|{
            ui.spacing_mut().item_spacing.y=0.0;
            // Padding 4 above and 8 below the messages, inside the scrolled area.
            let inner=least-12.0;
            ui.add_space(4.0);
            if self.context.is_none(){
                if self.busy{wait_notice(ui,&t,rules::wait_text(None),now);}
            }else if items.is_empty(){
                // Both notes sit centred and width-capped (`.chat-empty`); the XAI one is a status (a blocked context never
                // has messages: the server refuses every turn).
                if !blocked.is_empty(){centered_note(ui,&t,&blocked,inner,egui::Role::Status);}
                else if self.busy{
                    ui.allocate_ui_with_layout(Vec2::new(ui.available_width(),inner),Layout::centered_and_justified(egui::Direction::TopDown),|ui|{
                        ui.allocate_ui_with_layout(Vec2::ZERO,Layout::top_down(Align::Center),|ui|wait_notice(ui,&t,rules::wait_text(self.context.as_ref()),now));
                    });
                }
                else{centered_note(ui,&t,"Ask what the selected XAI shows for this result. Answers use only the pinned evidence; newer results do not change it.",inner,egui::Role::Label);}
            }else{
                let last:f32=ctx.data(|d|d.get_temp(measured)).unwrap_or(inner);
                ui.add_space((inner-last).max(0.0));
                let start=ui.cursor().top();
                for (index,item) in items.iter().enumerate(){
                    if index>0{ui.add_space(14.0);}
                    let key=egui::Id::unique(("chat-message",&context_id,index));
                    if item.user{enter(ui,&t,key,now,FOCUS_IN,|ui|user_message(ui,&t,&item.text));}
                    else{enter(ui,&t,key,now,FOCUS_IN,|ui|self.assistant_message(ui,&t,&context_id,index,item,now));}
                }
                if self.busy{ui.add_space(14.0);wait_notice(ui,&t,rules::wait_text(self.context.as_ref()),now);}
                let used=ui.cursor().top()-start;
                if (used-last).abs()>0.5{ctx.data_mut(|d|d.insert_temp(measured,used));ctx.request_repaint();}
            }
            ui.add_space(8.0);
            if scroll_end{ui.scroll_to_cursor(Some(Align::BOTTOM));}
        });
        // Once scrolled, the top edge fades over 28·clamp(scrollTop/48, 0, 1) points (static at any position; reduced
        // motion keeps it, as the CSS does).
        fade_top(ui.ctx(),layer,first,transcript.inner_rect.top(),28.0*(transcript.state.clamped_offset().y/48.0).clamp(0.0,1.0));

        if self.context.is_some(){
            // Suggestions (`.chat-suggestion`, secondary glass): r 18, padding 9×12, 11 px, 38 tall; 14 below the
            // transcript, 8 apart. They brighten and turn iris on hover but do not lift.
            ui.add_space(14.0);
            let chip=Look{font:11.0,height:38.0,pad:12.0,radius:18.0,lift:false,..Look::SECONDARY};
            ui.horizontal_wrapped(|ui|{
                ui.spacing_mut().item_spacing=Vec2::new(8.0,8.0);
                for suggestion in rules::SUGGESTIONS{
                    if button(ui,&t,suggestion,!locked,chip).on_hover_text("Put this question in the box below").clicked(){self.question=suggestion.into();self.focus=true;}
                }
            });
            // Composer: the field label 8 above a 14-px textarea (r 12, padding 12×14, at least 76 tall), then the count
            // and the send button 10 below it.
            ui.add_space(14.0);
            let label=ui.label(RichText::new("Ask about this evidence").family(theme::medium()).size(13.0).line_height(Some(19.5)).color(t.p.ink));
            ui.add_space(8.0);
            let id=ui.make_persistent_id(("chat-question",&context_id));
            let ink=t.p.ink;
            let mut layouter=move|ui:&Ui,text:&dyn egui::TextBuffer,wrap:f32|{
                let mut job=LayoutJob::single_section(text.as_str().to_owned(),TextFormat{font_id:FontId::proportional(MESSAGE),color:ink,line_height:Some(MESSAGE*1.6),..Default::default()});
                job.wrap.max_width=wrap;ui.fonts_mut(|f|f.layout_job(job))
            };
            let composer=egui::TextEdit::multiline(&mut self.question).id(id).desired_rows(3).desired_width(f32::INFINITY)
                .char_limit(rules::MAX_QUESTION).margin(Margin::symmetric(14,12)).min_size(Vec2::new(0.0,76.0)).layouter(&mut layouter)
                .hint_text(RichText::new("What does this XAI show? Why did this feature push the result?").size(MESSAGE).color(t.p.quiet))
                .return_key(KeyboardShortcut::new(Modifiers::SHIFT,Key::Enter));
            let response=ui.add_enabled(!locked,composer).labelled_by(label.id);
            field_focus(ui,&t,&response,12.0);
            if response.has_focus()&&ui.input(|i|i.key_pressed(Key::Enter)&&!i.modifiers.shift){send=true;}
            if std::mem::take(&mut self.focus)&&!locked{response.request_focus();}
            rules::clamp_question(&mut self.question);
            ui.add_space(10.0);
            let count=format!("{}/{} \u{b7} Shift+Enter for a new line",self.question.chars().count(),rules::MAX_QUESTION);
            let ready=rules::sendable(&self.question).is_some()&&!locked;
            let send_look=Look{height:42.0,min_width:150.0,center:true,..Look::PRIMARY}.arrow().on_inset();
            super::home::split_row(ui,send_look.height,|ui|{paragraph_text(ui,&count,size::SMALL,1.7,t.p.muted);},|ui|{
                if button(ui,&t,"Ask locally",ready,send_look).on_hover_text("Ask the local language model about this evidence").clicked(){send=true;}
            });
            if let Some(context)=&self.context{
                ui.add_space(8.0);
                let mut pinned=Map::new();
                pinned.insert("binding".into(),context["binding"].clone());pinned.insert("points".into(),context["points"].clone());
                details(ui,&t,&format!("chat-{context_id}-pinned"),"Pinned evidence & provenance",&Value::Object(pinned));
            }
        }
        if !self.error.is_empty(){ui.add_space(10.0);widgets::notice(ui,&t,Tone::Negative,&self.error);}
        ui.add_space(6.0);
        paragraph_text(ui,"Answers explain only the selected XAI result and are checked before they are shown.",size::SMALL,1.7,t.p.muted);

        // A new discussion scrolls into view once (React: scrollIntoView, block nearest).
        if !std::mem::replace(&mut self.arrived,true){
            ui.scroll_to_rect(Rect::from_min_max(top,Pos2::new(top.x+ui.available_width(),ui.cursor().min.y)),None);
        }
        if send{
            if let Some(question)=rules::sendable(&self.question){if self.context.is_some(){self.start(cx,ctx,Some(question));}}
        }
        if reset{self.reset(cx,ctx);}
        close
    }

    /// An answer (`.chat-message.assistant`): no bubble; 4 above the role, the text 8 below it (14 px, line height
    /// 1.85), then the footer, meta line, citations and sources, 8 apart.
    fn assistant_message(&mut self,ui:&mut Ui,t:&Theme,context_id:&str,index:usize,item:&Item,now:f64){
        ui.vertical(|ui|{
            ui.spacing_mut().item_spacing.y=0.0;
            ui.add_space(4.0);
            let role=role_galley(ui,t,item.role());
            let (rect,response)=ui.allocate_exact_size(role.size(),Sense::hover());
            response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,item.role()));
            ui.painter().galley(rect.min,role,t.p.muted);
            ui.add_space(8.0);
            let (body,footer)=rules::split_footer(&item.all_sentences());
            let animate=self.fresh==Some(index)&&t.motion;
            if animate&&self.reveal_for!=Some((self.ticket,index)){self.reveal=Reveal::default();self.reveal_for=Some((self.ticket,index));}
            let spans:Vec<Span>=if body.is_empty(){vec![Span{text:item.text.clone(),label:None}]}
                else{body.iter().map(|s|Span{text:s["text"].as_str().unwrap_or("").to_owned(),label:(s["source"]=="template").then(||rules::label_of(s).to_owned())}).collect()};
            let spoken=if body.is_empty(){item.text.clone()}else{rules::spoken(&body)};
            let shown=animate.then(||{
                let texts:Vec<&str>=spans.iter().map(|s|s.text.as_str()).collect();
                let shown=self.reveal.step(&texts,now);
                if !self.reveal.settled(now){ui.ctx().request_repaint();}
                shown
            });
            // Painted while characters are still arriving or fading in; ordinary selectable text once settled.
            let reveal=shown.as_deref().filter(|_|!self.reveal.settled(now)).map(|s|(&self.reveal,s));
            paragraph(ui,t,&spans,reveal,now,&spoken);
            for sentence in &footer{
                // React prefixes the fixed footer with screen-reader text naming its source ("NetSec text: ").
                ui.add_space(8.0);
                let text=sentence["text"].as_str().unwrap_or("");
                let response=paragraph_text(ui,text,size::SMALL,1.7,t.p.muted);
                response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,format!("{}: {text}",rules::NETSEC_LABEL)));
                response.on_hover_text(rules::NETSEC_LABEL);
            }
            // The CSS margins below collapse: each gap is the larger of the two neighbours' (p 8, meta 4, citations 8,
            // details 2). The message box keeps its last child's bottom margin (a flex item does not pass it on).
            let mut margin=8.0;
            if let Some(reply)=&item.reply{
                let meta=rules::reply_meta(reply," \u{b7} ");
                if !meta.is_empty(){ui.add_space(8.0);paragraph_text(ui,&meta,size::SMALL,1.6,t.p.muted);margin=4.0;}
                if let Some(citations)=reply["citations"].as_array().filter(|c|!c.is_empty()){
                    // `.chat-citations` rise in once the sentence has had time to land (0.9 s, 0.6 s late).
                    ui.add_space(8.0);margin=8.0;
                    let key=egui::Id::unique(("chat-citations",context_id,index));
                    enter(ui,t,key,now,RISE_IN,|ui|ui.horizontal_wrapped(|ui|{
                        ui.spacing_mut().item_spacing=Vec2::new(6.0,6.0);
                        for point in citations{
                            // One evidence point the answer cites: its id and kind, with the source and text on hover.
                            let text=format!("{} \u{b7} {}",point["id"].as_str().unwrap_or(""),point["kind"].as_str().unwrap_or(""));
                            citation(ui,t,&text).on_hover_text(format!("{}: {}",point["source"].as_str().unwrap_or(""),point["text"].as_str().unwrap_or("")));
                        }
                    }));
                }
                ui.add_space(margin);
                let mut sources=Map::new();
                for key in ["sentences","citations","grounding","model","provider","device","llm_executed","warnings"]{
                    if let Some(value)=reply.get(key){sources.insert(key.into(),value.clone());}
                }
                details(ui,t,&format!("chat-{context_id}-{index}-sources"),"Answer sources & validation",&Value::Object(sources));
            }else{ui.add_space(margin);}
        });
    }
}

/// One cited evidence point (`.chat-citations span`): r 20, padding 4×8, soft fill, hairline, 10 px.
fn citation(ui:&mut Ui,t:&Theme,text:&str)->egui::Response{
    let galley=ui.painter().layout_job(LayoutJob::single_section(text.to_owned(),TextFormat{font_id:FontId::proportional(10.0),color:t.p.ink,line_height:Some(15.0),..Default::default()}));
    let (rect,response)=ui.allocate_exact_size(galley.size()+Vec2::new(18.0,10.0),Sense::hover());
    ui.painter().rect(rect,CornerRadius::same(20),t.p.soft,Stroke::new(1.0,t.p.line),StrokeKind::Inside);
    ui.painter().galley(rect.min+Vec2::new(9.0,5.0),galley,t.p.ink);
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,text));
    response
}

/// The line under the chat's title. The rules join model, method and source with ", " (a model label may contain one
/// itself, so only the last two separators are replaced); the old panel used " · ".
fn heading_line(context:Option<&Value>,loading:bool)->String{
    let line=rules::heading(context,loading);
    if context.is_none(){return line;}
    let mut parts:Vec<&str>=line.rsplitn(3,", ").collect();parts.reverse();parts.join(" \u{b7} ")
}

/// A focused field (select, textarea): its border turns accent@.70 and a 4-px accent@.22 ring surrounds it.
pub(super) fn field_focus(ui:&Ui,t:&Theme,response:&egui::Response,radius:f32){
    if !response.has_focus(){return;}
    let painter=ui.painter();
    painter.rect_stroke(response.rect,CornerRadius::same(radius as u8),Stroke::new(1.0,t.p.accent.gamma_multiply(0.7)),StrokeKind::Inside);
    painter.rect_stroke(response.rect,CornerRadius::same((radius+4.0) as u8),Stroke::new(4.0,t.p.accent.gamma_multiply(0.22)),StrokeKind::Outside);
}

/// One run of answer text: a verified sentence, or a reply's whole text when it has no sentences. Template sentences
/// carry their source label (shown on hover, in a quieter tone; no visible tag in the text).
struct Span{text:String,label:Option<String>}

/// The answer as one wrapped paragraph. While `reveal` runs, each span shows its released characters; the ones still
/// fading in go from the accent to the text colour as they appear. Without a reveal it is a selectable label, so the
/// answer can be selected and copied like React's DOM text. Assistive technology gets `spoken` whole.
fn paragraph(ui:&mut Ui,t:&Theme,spans:&[Span],reveal:Option<(&Reveal,&[usize])>,now:f64,spoken:&str){
    let font=FontId::proportional(MESSAGE);
    let format=|color:Color32|TextFormat{font_id:font.clone(),color,line_height:Some(MESSAGE*1.85),..Default::default()};
    // `char-in` (0.6 s ease-soft) starts each character at opacity 0, blurred 4 px, in the accent. The blur is drawn as
    // four offset copies at a quarter opacity (±.35 × blur), with the fading characters grouped into three blur
    // levels: one job per level holds the same text, transparent except that level's characters, so all lay out alike.
    const LEVELS:[f32;3]=[3.0,1.75,0.9];
    let level=|k:f32|{let blur=4.0*(1.0-k);LEVELS.iter().position(|b|blur>=b-0.6).filter(|_|blur>=0.5)};
    let wrap=ui.available_width();
    let mut jobs:Vec<LayoutJob>=(0..if reveal.is_some(){1+LEVELS.len()}else{1}).map(|_|{let mut job=LayoutJob::default();job.wrap.max_width=wrap;job}).collect();
    // Appends `text` to every job: in `color` to the sharp one (index 0) or to its blur level's, transparent elsewhere.
    let push=|jobs:&mut Vec<LayoutJob>,text:&str,color:Color32,blur:Option<usize>|{
        for (k,job) in jobs.iter_mut().enumerate(){
            let shown=match blur{None=>k==0,Some(b)=>k==b+1};
            job.append(text,0.0,format(if shown{if k==0{color}else{color.gamma_multiply(0.25)}}else{Color32::TRANSPARENT}));
        }
    };
    let mut ranges=Vec::new();let mut at=0usize;
    for (index,span) in spans.iter().enumerate(){
        // Template sentences read in a quieter tone (ink at 74 %).
        let color=if span.label.is_some(){t.p.ink.gamma_multiply(0.74)}else{t.p.ink};
        let total=span.text.chars().count();
        let count=reveal.map_or(total,|(_,shown)|shown.get(index).copied().unwrap_or(0).min(total));
        if count==0{continue;}
        // Sentences are joined by one space (none after the last, so a copied answer has no trailing space).
        if at>0{push(&mut jobs," ",color,None);at+=1;}
        let start=at;
        match reveal{
            None=>push(&mut jobs,&span.text,color,None),
            Some((reveal,_))=>{
                let settled=reveal.fading(index,now).0.min(count);
                let text:String=span.text.chars().take(settled).collect();
                if !text.is_empty(){push(&mut jobs,&text,color,None);}
                for (offset,c) in span.text.chars().enumerate().skip(settled).take(count-settled){
                    let k=motion::ease_soft(reveal.alpha(index,offset,now));
                    push(&mut jobs,c.encode_utf8(&mut [0;4]),t.p.accent.lerp_to_gamma(color,k).gamma_multiply(k),if t.motion{level(k)}else{None});
                }
            }
        }
        at+=count;ranges.push((start..at,index));
    }
    if jobs[0].sections.is_empty(){return;}
    let mut jobs=jobs.into_iter();
    let galley=ui.painter().layout_job(jobs.next().unwrap_or_default());
    let response=if reveal.is_none(){ui.add(egui::Label::new(galley.clone()).selectable(true))}
        else{
            let (rect,response)=ui.allocate_exact_size(galley.size(),Sense::hover());
            ui.painter().galley(rect.min,galley.clone(),t.p.ink);
            for (job,blur) in jobs.zip(LEVELS){
                if job.sections.iter().all(|s|s.format.color==Color32::TRANSPARENT){continue;}
                let soft=ui.painter().layout_job(job);let d=0.35*blur;
                for offset in [Vec2::new(-d,0.0),Vec2::new(d,0.0),Vec2::new(0.0,-d),Vec2::new(0.0,d)]{ui.painter().galley(rect.min+offset,soft.clone(),t.p.ink);}
            }
            response
        };
    // The label draws a left-aligned galley at its top-left corner too.
    let origin=response.rect.min;
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,spoken));
    let hovered=response.hover_pos().map(|pos|galley.cursor_from_pos(pos-origin).index.0)
        .and_then(|char_index|ranges.iter().find(|(range,_)|range.contains(&char_index)).and_then(|(_,index)|spans[*index].label.clone()));
    if let Some(label)=hovered{response.on_hover_text(label);}
}

/// The person's question (`.chat-message.user`): a bubble at the right, at most 88 % of the width; padding 12×16,
/// radii 16/16/4/16, soft fill and a hairline; the "YOU" role, then the question 6 points below it.
fn user_message(ui:&mut Ui,t:&Theme,text:&str){
    const PAD:Vec2=Vec2::new(16.0,12.0);
    let width=ui.available_width();
    let wrap=(width*0.88-2.0*PAD.x-2.0).max(120.0);
    let galley=ui.painter().layout_job(message_job(text,t.p.ink,wrap));
    let role=role_galley(ui,t,"You");
    let inner=Vec2::new(galley.size().x.max(role.size().x).ceil(),role.size().y+6.0+galley.size().y);
    let size=inner+2.0*PAD+Vec2::splat(2.0);
    let (row,_)=ui.allocate_exact_size(Vec2::new(width,size.y),Sense::hover());
    let rect=Rect::from_min_size(Pos2::new(row.right()-size.x,row.top()),size);
    let radius=CornerRadius{nw:16,ne:16,se:4,sw:16};
    ui.painter().rect(rect,radius,t.p.soft,Stroke::new(1.0,t.p.line),StrokeKind::Inside);
    // The role, then the question 6 below it, in a child that does not move the transcript's cursor (the row is already
    // allocated). The role is a label node ahead of the question, so assistive technology hears who asked; the question
    // is selectable like React's DOM text.
    let mut content=ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_size(rect.min+PAD+Vec2::splat(1.0),inner)).layout(Layout::top_down(Align::Min)));
    content.spacing_mut().item_spacing.y=0.0;
    let (at,response)=content.allocate_exact_size(role.size(),Sense::hover());
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,"You"));
    content.painter().galley(at.min,role,t.p.muted);
    content.add_space(6.0);
    content.add(egui::Label::new(galley).selectable(true));
}

/// A muted 12-px note centred in `height` of the transcript (`.chat-empty`, max 34ch), or in its own height.
fn centered_note(ui:&mut Ui,t:&Theme,text:&str,height:f32,role:egui::Role){
    let width=ui.available_width();
    let mut job=LayoutJob::default();
    job.append(text,0.0,TextFormat{font_id:FontId::proportional(size::SMALL),color:t.p.muted,line_height:Some(21.0),..Default::default()});
    job.wrap.max_width=width.min(252.0);job.halign=Align::Center;
    let galley=ui.painter().layout_job(job);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(width,galley.size().y.max(height)),Sense::hover());
    ui.painter().galley(Pos2::new(rect.center().x,rect.center().y-galley.size().y*0.5),galley.clone(),t.p.muted);
    response.widget_info(||egui::WidgetInfo::labeled(role,true,text));
}

/// "Working locally with this evidence…" (`.chat-wait`): a soft pill (padding 8×14) with three 5-px accent dots that
/// pulse 0.18 s apart over 1.4 s, rising 3 points (still when motion is off), then the 12-px note.
fn wait_notice(ui:&mut Ui,t:&Theme,text:&str,now:f64){
    const PAD:Vec2=Vec2::new(14.0,8.0);
    let label=ui.painter().layout_job(LayoutJob::single_section(text.to_owned(),TextFormat{font_id:FontId::proportional(size::SMALL),color:t.p.muted,line_height:Some(20.4),..Default::default()}));
    let dots=3.0*5.0+2.0*4.0;
    let size=Vec2::new(dots+10.0+label.size().x,label.size().y)+2.0*PAD;
    let (rect,response)=ui.allocate_exact_size(size,Sense::hover());
    ui.painter().rect_filled(rect,CornerRadius::same(255),t.p.soft);
    let y=rect.center().y;
    for k in 0..3{
        // wait-dot keyframes (ease-soft): 0 % and 100 % opacity .25, scale .8; 40 % opacity 1, 3 points up, scale 1.
        let level=if t.motion{
            let phase=((now-0.18*k as f64).rem_euclid(1.4)/1.4) as f32;
            motion::ease_soft(if phase<0.4{phase/0.4}else{1.0-(phase-0.4)/0.6})
        }else{1.0};
        let center=Pos2::new(rect.left()+PAD.x+2.5+k as f32*9.0,y-3.0*level);
        ui.painter().circle_filled(center,2.5*(0.8+0.2*level),t.p.accent.gamma_multiply(0.25+0.75*level));
    }
    ui.painter().galley(Pos2::new(rect.left()+PAD.x+dots+10.0,y-label.size().y*0.5),label,t.p.muted);
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Status,true,text));
    if t.motion{ui.ctx().request_repaint_after(Duration::from_millis(33));}
}

/// The answer and question text: 14 px, line height 1.85.
fn message_job(text:&str,color:Color32,wrap:f32)->LayoutJob{
    let mut job=LayoutJob::single_section(text.to_owned(),TextFormat{font_id:FontId::proportional(MESSAGE),color,line_height:Some(MESSAGE*1.85),..Default::default()});
    job.wrap.max_width=wrap;job
}
const MESSAGE:f32=14.0;

/// A message's role ("YOU", "LOCAL XAI ASSISTANT"): 10 px upper case, 1-px tracking, muted.
fn role_galley(ui:&Ui,t:&Theme,role:&str)->std::sync::Arc<egui::Galley>{
    egui::WidgetText::from(RichText::new(role.to_uppercase()).size(10.0).extra_letter_spacing(1.0).line_height(Some(15.0)).color(t.p.muted))
        .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Small)
}

/// An entrance keyframe set: duration and delay (s), the start's downward offset and scale (ease-soft, from opacity 0).
#[derive(Clone,Copy)]
pub(super) struct Entrance{seconds:f64,delay:f64,rise:f32,scale:f32}
/// `focus-in` (messages): 0.85 s from 8 points down at scale .985 (its blur is not drawn).
pub(super) const FOCUS_IN:Entrance=Entrance{seconds:0.85,delay:0.0,rise:8.0,scale:0.985};
/// The evidence-chat panel's `focus-in`: 0.9 s.
const PANEL_IN:Entrance=Entrance{seconds:0.9,..FOCUS_IN};
/// `rise-in` (citations): 0.9 s, 0.6 s late, from 14 points down at scale .98.
const RISE_IN:Entrance=Entrance{seconds:0.9,delay:0.6,rise:14.0,scale:0.98};

/// Shapes painted by `add` enter as `e` describes, counted from the first frame `key` was drawn. Still when motion is
/// off.
pub(super) fn enter<R>(ui:&mut Ui,t:&Theme,key:egui::Id,now:f64,e:Entrance,add:impl FnOnce(&mut Ui)->R)->R{
    if !t.motion{return ui.scope(add).inner;}
    let born=ui.ctx().data_mut(|d|*d.get_temp_mut_or_insert_with(key,||now));
    let p=((now-born-e.delay)/e.seconds).clamp(0.0,1.0) as f32;
    if p>=1.0{return ui.scope(add).inner;}
    ui.ctx().request_repaint();
    let k=motion::ease_soft(p);
    motion::shifted_scaled(ui,k,Vec2::new(0.0,e.rise*(1.0-k)),e.scale+(1.0-e.scale)*k,add)
}

// ----- Glass controls at the old UI's measurements, shared by the chat and Live screening -----

/// How a glass button is drawn (glass.css). `primary`: the iris gradient, white SemiBold text and an accent glow;
/// otherwise clear glass (tint fill, strong hairline, top rim). `width` fixes the width (full-width buttons);
/// otherwise the label plus `pad` on each side, at least `min_width`. `arrow` draws the label's trailing "↗"; the
/// accessible name stays the label without it. `lift`: hover raises it 1 point (buttons; not the suggestion chips).
/// `inset`: it sits on an inset card rather than on the panel (what a disabled primary's faded label shows through).
#[derive(Clone,Copy,Debug)]
pub(super) struct Look{pub primary:bool,pub font:f32,pub height:f32,pub pad:f32,pub radius:f32,pub width:Option<f32>,pub min_width:f32,pub center:bool,pub arrow:bool,pub lift:bool,pub inset:bool}
impl Look{
    /// `.primary-button`: r 6, min-height 48, padding 12×15, 13 px SemiBold, left-aligned.
    pub(super) const PRIMARY:Look=Look{primary:true,font:13.0,height:48.0,pad:15.0,radius:6.0,width:None,min_width:0.0,center:false,arrow:false,lift:true,inset:false};
    /// `.secondary-button`: r 6, min-height 48, padding 12×17, 13 px Regular, centred.
    pub(super) const SECONDARY:Look=Look{primary:false,font:13.0,height:48.0,pad:17.0,radius:6.0,width:None,min_width:0.0,center:true,arrow:false,lift:true,inset:false};
    pub(super) const fn wide(self,width:f32)->Look{Look{width:Some(width),..self}}
    pub(super) const fn tall(self,height:f32)->Look{Look{height,..self}}
    pub(super) const fn arrow(self)->Look{Look{arrow:true,..self}}
    pub(super) const fn on_inset(self)->Look{Look{inset:true,..self}}
}

/// The surface under a button as the palette composes it: the page colour, the glass panel and, on an inset card, its
/// tint. A disabled primary is faded as one layer, so this is what its label shows through. (The aurora under the glass
/// tints the real surface a little; it has no single colour to take.)
fn surface(t:&Theme,inset:bool)->Color32{
    let over=|below:Color32,above:Color32|{let [r,g,b,a]=above.to_srgba_unmultiplied();below.lerp_to_gamma(Color32::from_rgb(r,g,b),a as f32/255.0)};
    let panel=over(t.p.bg,t.p.panel);
    if inset{over(panel,t.p.tint)}else{panel}
}

/// One glass button. Hover (0.45 s ease-out) lifts it 1 point and brightens it; a press scales it to .975 (0.12 s);
/// disabled draws it at 48 % opacity without hover.
pub(super) fn button(ui:&mut Ui,t:&Theme,text:&str,enabled:bool,look:Look)->egui::Response{
    let family=if look.primary{theme::semibold()}else{egui::FontFamily::Proportional};
    let shown=if look.arrow{format!("{text} \u{2197}")}else{text.to_owned()};
    // The colour is set on the text itself: a galley laid out without one takes the theme's ink, which `galley`'s
    // fallback colour does not override. The 1.5 line box is the CSS one, so the label centres as it did there.
    let galley=egui::WidgetText::from(RichText::new(shown).family(family).size(look.font).line_height(Some(look.font*1.5)).color(if look.primary{Color32::WHITE}else{t.p.ink}))
        .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Button);
    let width=look.width.unwrap_or((galley.size().x+2.0*look.pad+2.0).ceil().max(look.min_width));
    let (rect,response)=ui.allocate_exact_size(Vec2::new(width,look.height),if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,enabled,text));
    if ui.is_rect_visible(rect){
        let ctx=ui.ctx().clone();
        let hover=motion::approach(&ctx,response.id.with("hover"),if enabled&&(response.hovered()||response.has_focus()){1.0}else{0.0},t.tween(0.45));
        let down=enabled&&response.is_pointer_button_down_on();
        let press=motion::approach(&ctx,response.id.with("press"),if down{1.0}else{0.0},t.tween(if down{0.12}else{0.45}));
        let r=Rect::from_center_size(rect.center()-Vec2::new(0.0,if look.lift{hover}else{0.0}),rect.size()*(1.0-0.025*press));
        let mut painter=ui.painter().clone();
        if !enabled{painter.multiply_opacity(0.48);}
        let radius=look.radius;
        if look.primary{
            // `0 12px 26px -14px accent@.8`, on hover `0 16px 32px -14px accent@.9`: drawn outside the button only.
            painter.add(outer_shadow(r,radius,Vec2::new(0.0,12.0+4.0*hover),26.0+6.0*hover,-14.0,t.p.accent_strong.gamma_multiply(0.8+0.1*hover)));
            let stops:Vec<(f32,Color32)>=theme::PRIMARY.iter().zip(theme::PRIMARY_HOVER.iter()).map(|((a,ca),(b,cb))|(a+(b-a)*hover,motion::mix(*ca,*cb,hover))).collect();
            painter.add(motion::gradient_rect(r,radius,135.0,&stops));
            painter.add(glass::rims(r,radius,Color32::from_white_alpha((76.0+13.0*hover) as u8),Color32::from_black_alpha((38.0*(1.0-hover)) as u8)));
        }else{
            painter.rect(r,CornerRadius::same(radius as u8),motion::mix(t.p.tint,t.p.tint_hover,hover),
                Stroke::new(1.0,motion::mix(t.p.line_strong,t.p.accent.gamma_multiply(0.4),hover)),StrokeKind::Inside);
            painter.add(glass::rims(r,radius,t.p.rim.gamma_multiply(1.0-hover),Color32::TRANSPARENT));
            glass::register(&ctx,r,false);
        }
        let x=if look.center{r.center().x-galley.size().x*0.5}else{r.left()+1.0+look.pad};
        // Chrome sets button text about 2 points higher than egui centres the same line box (measured on the old
        // screenshots at 46 and 48 points tall).
        let at=Pos2::new(x,r.center().y-galley.size().y*0.5-(look.font*0.15).round());
        if look.primary{
            // White on the iris: egui's light-theme glyph atlas maps coverage to alpha linearly, which leaves light text
            // on a dark fill thin (the dark theme uses 2c − c²). Two passes give 2c − c² in the light theme too.
            let passes=if t.dark{1}else{2};
            if enabled{for _ in 0..passes{painter.galley(at,galley.clone(),Color32::WHITE);}}
            else{
                // CSS fades the button as one layer, so its white text lands on the surface below at 48 %, not on the
                // faded fill.
                let ink=surface(t,look.inset).lerp_to_gamma(Color32::WHITE,0.48);
                for _ in 0..passes{ui.painter().galley_with_override_text_color(at,galley.clone(),ink);}
            }
        }else{painter.galley(at,galley,t.p.ink);}
        widgets::focus_ring(ui,t,&response,r,radius);
    }
    response
}

/// A CSS `box-shadow: x y blur spread color` drawn only outside `rect` (rounded by `radius`), as `glass::drop_shadow`
/// does, but with vertices every 16 points along the straight edges as well as round the corners. A wide button's
/// glow (spread −14) fades out towards its corners; with vertices only there, the faint corner value would be
/// stretched along the whole bottom edge.
fn outer_shadow(rect:Rect,radius:f32,offset:Vec2,blur:f32,spread:f32,color:Color32)->egui::Shape{
    fn erf(x:f32)->f32{
        // Abramowitz and Stegun 7.1.26 (error below 1.5e-7).
        let t=1.0/(1.0+0.327_591_1*x.abs());
        let y=1.0-(((((1.061_405_4*t-1.453_152_0)*t)+1.421_413_7)*t-0.284_496_74)*t+0.254_829_6)*t*(-x*x).exp();
        y.copysign(x)
    }
    let shadow=rect.translate(offset).expand(spread);
    let k=1.0/((blur/2.0).max(0.01)*std::f32::consts::SQRT_2);
    let axis=|v:f32,a:f32,b:f32|if a>=b{0.0}else{0.5*(erf((v-a)*k)-erf((v-b)*k))};
    let strength=|p:Pos2|axis(p.x,shadow.left(),shadow.right())*axis(p.y,shadow.top(),shadow.bottom());
    let reach=offset.x.abs().max(offset.y.abs())+spread.max(0.0)+1.5*blur;
    let r=radius.clamp(0.0,rect.width().min(rect.height())/2.0);
    let inner=rect.shrink(r);
    // The outline as (point on the inner rect, outward direction): each corner's quarter arc, then the straight edge
    // to the next corner.
    let corners=[(inner.right_top(),-90.0f32),(inner.right_bottom(),0.0),(inner.left_bottom(),90.0),(inner.left_top(),180.0)];
    let mut outline=Vec::new();
    for (i,(centre,start)) in corners.iter().enumerate(){
        let dir=|degrees:f32|Vec2::angled(degrees.to_radians());
        for s in 0..=8{outline.push((*centre,dir(start+90.0*s as f32/8.0)));}
        let next=corners[(i+1)%4].0;
        let pieces=((next-*centre).length()/16.0).ceil().max(1.0) as usize;
        for s in 1..pieces{outline.push((*centre+(next-*centre)*(s as f32/pieces as f32),dir(start+90.0)));}
    }
    let steps:Vec<f32>=[0.0f32,1.5,4.0,8.0,13.0,20.0,29.0,40.0,54.0,70.0].into_iter().filter(|d|*d<reach).chain(std::iter::once(reach)).collect();
    let mut mesh=egui::Mesh::default();
    for d in &steps{
        for (base,dir) in &outline{let pos=*base+*dir*(r+d);mesh.colored_vertex(pos,color.gamma_multiply(strength(pos)));}
    }
    let ring=outline.len() as u32;
    for step in 0..steps.len() as u32-1{
        for i in 0..ring{
            let (a,b)=(step*ring+i,step*ring+(i+1)%ring);
            mesh.add_triangle(a,b,b+ring);mesh.add_triangle(a,b+ring,a+ring);
        }
    }
    egui::Shape::mesh(mesh)
}

/// A mini-tag ("PASSIVE / LOCAL"): r 4, padding 4×7, glass-tint fill without a border, 9 px upper case with .5-px
/// tracking, muted.
pub(super) fn mini_tag(ui:&mut Ui,t:&Theme,text:&str)->egui::Response{
    let galley=egui::WidgetText::from(RichText::new(text.to_uppercase()).size(9.0).extra_letter_spacing(0.5).line_height(Some(13.5)).color(t.p.muted))
        .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Small);
    let (rect,response)=ui.allocate_exact_size(galley.size()+Vec2::new(14.0,8.0),Sense::hover());
    ui.painter().rect_filled(rect,CornerRadius::same(4),t.p.tint);
    ui.painter().galley(rect.min+Vec2::new(7.0,4.0),galley,t.p.muted);
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,text));
    response
}

/// An inset glass card (`.insight-card` r 9 padding 24, `.result-item` r 9 padding 16): tint fill, a 1-px glass
/// hairline and the top rim. Pass `fill` to stretch it to that content height.
pub(super) fn inset_card<R>(ui:&mut Ui,t:&Theme,pad:i8,add:impl FnOnce(&mut Ui)->R)->R{
    let slot=ui.painter().add(egui::Shape::Noop);
    let inner=Frame::new().inner_margin(Margin::same(pad)).show(ui,|ui|{ui.set_width(ui.available_width());add(ui)});
    let rect=inner.response.rect;
    ui.painter().set(slot,egui::Shape::Vec(vec![
        egui::Shape::Rect(egui::epaint::RectShape::new(rect,CornerRadius::same(9),t.p.tint,Stroke::new(1.0,t.p.glass_line),StrokeKind::Inside)),
        glass::rims(rect,9.0,t.p.rim,Color32::TRANSPARENT),
    ]));
    inner.inner
}

/// A disclosure at the CSS measurements: `widgets::json_details`, which lays out the summary row and the JSON block
/// exactly as this page did (12 px summary at least 32 tall, the marker at the content edge, the label 13 in).
pub(super) fn details(ui:&mut Ui,t:&Theme,id:&str,title:&str,value:&Value){widgets::json_details(ui,t,id,title,value);}

/// CSS's transcript mask (`linear-gradient(transparent 0, #000 F)` down from the top edge), which egui does not have:
/// the shapes painted on `layer` since `first` that reach into the band from `top` to `top + reach` are tessellated and
/// their vertex colours scaled by the mask. Triangles are cut along the band's edges, so the fade is linear inside it;
/// what lies wholly above `top` is clipped away anyway and is dropped.
fn fade_top(ctx:&egui::Context,layer:egui::LayerId,first:egui::layers::ShapeIdx,top:f32,reach:f32){
    if reach<0.5{return;}
    let bottom=top+reach;
    let mut tessellator=egui::epaint::tessellator::Tessellator::new(ctx.pixels_per_point(),ctx.tessellation_options(|o|*o),ctx.fonts(|f|f.font_image_resolution()),Vec::new());
    ctx.graphics_mut(|g|{
        let list=g.entry(layer);
        for index in first.0..list.next_idx().0{
            list.mutate_shape(egui::layers::ShapeIdx(index),|clipped|{
                let bounds=clipped.shape.visual_bounding_rect();
                if !bounds.is_positive()||bounds.top()>=bottom||!fadeable(&clipped.shape){return;}
                if bounds.bottom()<=top{clipped.shape=egui::Shape::Noop;return;}
                let mut mesh=egui::Mesh::default();
                tessellator.set_clip_rect(clipped.clip_rect);
                tessellator.tessellate_shape(std::mem::replace(&mut clipped.shape,egui::Shape::Noop),&mut mesh);
                clipped.shape=egui::Shape::mesh(masked(&mesh,top,bottom));
            });
        }
    });
}

/// Shapes `fade_top` can tessellate into one mesh: no paint callbacks and no textures other than the font atlas.
fn fadeable(shape:&egui::Shape)->bool{
    match shape{
        egui::Shape::Callback(_)=>false,
        egui::Shape::Mesh(mesh)=>mesh.texture_id==egui::TextureId::default(),
        egui::Shape::Rect(rect)=>rect.brush.is_none(),
        egui::Shape::Vec(shapes)=>shapes.iter().all(fadeable),
        _=>true,
    }
}

/// `mesh` without what lies above `top`, its colours scaled from 0 at `top` to 1 at `bottom`.
fn masked(mesh:&egui::Mesh,top:f32,bottom:f32)->egui::Mesh{
    use egui::epaint::Vertex;
    let alpha=|y:f32|((y-top)/(bottom-top)).clamp(0.0,1.0);
    let mut out=egui::Mesh::with_texture(mesh.texture_id);
    for triangle in mesh.indices.chunks_exact(3){
        let corners:Vec<Vertex>=triangle.iter().map(|i|mesh.vertices[*i as usize]).collect();
        let shown=cut(&corners,top,true);
        // Cut again at `bottom`, so each piece lies where the mask is linear (or 1).
        for piece in [cut(&shown,bottom,false),cut(&shown,bottom,true)]{
            if piece.len()<3{continue;}
            let base=out.vertices.len() as u32;
            out.vertices.extend(piece.iter().map(|v|Vertex{color:v.color.gamma_multiply(alpha(v.pos.y)),..*v}));
            for k in 1..piece.len() as u32-1{out.add_triangle(base,base+k,base+k+1);}
        }
    }
    out
}

/// One Sutherland–Hodgman step against the line y = `at`: the part of the convex polygon at or below it (`below`) or at
/// or above it. Position, texture coordinate and colour are interpolated along the cut edges.
fn cut(polygon:&[egui::epaint::Vertex],at:f32,below:bool)->Vec<egui::epaint::Vertex>{
    let inside=|v:&egui::epaint::Vertex|if below{v.pos.y>=at}else{v.pos.y<=at};
    let mix=|a:u8,b:u8,k:f32|(a as f32+(b as f32-a as f32)*k).round() as u8;
    let mut out=Vec::with_capacity(polygon.len()+2);
    for (i,a) in polygon.iter().enumerate(){
        let b=&polygon[(i+1)%polygon.len()];
        if inside(a){out.push(*a);}
        if inside(a)!=inside(b){
            let k=(at-a.pos.y)/(b.pos.y-a.pos.y);
            let (ca,cb)=(a.color,b.color);
            out.push(egui::epaint::Vertex{pos:a.pos+(b.pos-a.pos)*k,uv:a.uv+(b.uv-a.uv)*k,
                color:Color32::from_rgba_premultiplied(mix(ca.r(),cb.r(),k),mix(ca.g(),cb.g(),k),mix(ca.b(),cb.b(),k),mix(ca.a(),cb.a(),k))});
        }
    }
    out
}

/// A wrapped paragraph at `size` with a CSS line height (`line` × size).
pub(super) fn paragraph_text(ui:&mut Ui,text:&str,size:f32,line:f32,color:Color32)->egui::Response{
    ui.add(egui::Label::new(RichText::new(text).size(size).line_height(Some(size*line)).color(color)).wrap())
}

/// Runs `add` with the theme's item spacing (shared widgets lay out with it; these cards place their parts exactly).
pub(super) fn spaced<R>(ui:&mut Ui,add:impl FnOnce(&mut Ui)->R)->R{
    let spacing=ui.ctx().global_style().spacing.item_spacing;
    ui.scope(|ui|{ui.spacing_mut().item_spacing=spacing;add(ui)}).inner
}
