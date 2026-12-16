//! Live screening (port of `Live.tsx`). Monitoring starts only from the Start button, never on page load. The page
//! polls the runtime's status while it is shown; leaving the page closes the chat and stops polling but leaves a
//! running session alone, as the React page did (closing NetSec stops it).
use super::{Cx,chat::{ChatPanel,FOCUS_IN,Look,button,enter,inset_card,mini_tag,paragraph_text,spaced},evidence,home::{columns_gap,field_label,fill_to,page_heading,split_row}};
use crate::{bridge::Task,logic::live::{self as logic,Adapter,Gate,Mode},platform,theme::{self,Theme,size},widgets::{self,Tone}};
use egui::{RichText,Ui,Vec2};
use netsec_runtime::service::{self,LiveStart};
use serde_json::{Value,json};
use std::time::{Duration,Instant};

/// The native runtime runs in-process, so there is no separate service that can stop under the page (React's
/// `failed`); the rules keep the flag so they stay the React rules.
const FAILED:bool=false;

pub struct State{
    started:bool,
    status:Value,
    adapters:Vec<Adapter>,
    adapters_reply:Value,
    adapter:String,
    mode:Mode,
    error:String,
    gate:Gate,
    adapters_task:Option<Task<Result<Value,String>>>,
    status_task:Option<(u64,Task<Value>)>,
    command_task:Option<Task<(Option<String>,Value)>>,
    next_poll:Option<Instant>,
    chat:ChatPanel,
    /// Debug-only screenshot demo: the fixture status is shown as if received and nothing is polled.
    demo:bool,
}

impl Default for State{
    fn default()->Self{
        Self{started:false,status:json!({}),adapters:Vec::new(),adapters_reply:Value::Null,adapter:String::new(),mode:Mode::default(),
            error:String::new(),gate:Gate::default(),adapters_task:None,status_task:None,command_task:None,next_poll:None,
            chat:ChatPanel::default(),demo:false}
    }
}

enum Action{Start,Stop,Npcap,Explain,Discuss}

pub fn show(ui:&mut Ui,state:&mut State,cx:&mut Cx){
    let t=*cx.theme;
    let ctx=ui.ctx().clone();
    if !state.started{
        state.started=true;
        #[cfg(debug_assertions)]{state.demo=demo_status(state,cx);}
        // Listing adapters reads Windows adapter data and enumerates Npcap; it opens no capture handle.
        state.adapters_task=Some(cx.bridge.call(&ctx,|app|service::live_adapters(app).map_err(|f|f.message)));
    }
    receive(state,cx,&ctx);
    #[cfg(debug_assertions)]demo_npcap(state);

    let status=state.status.clone();
    let selected=logic::live_prediction(&status);
    state.chat.set_source(logic::chat_source(selected));
    let controls=logic::controls(&status,state.adapters.len(),&state.adapter,state.gate.pending(),FAILED);
    let mut action=None;
    #[cfg(debug_assertions)]let top=ui.cursor().top();

    // The heading ends 20 below its rule (`margin-bottom: 20px`).
    page_heading(ui,&t,"This PC / explicit observation","Live screening","Full CSV models require measurements that packet windows cannot provide.");
    // `.native-analysis-grid`: [.85fr | 1.15fr], gap 22, then 22 to the next panel.
    columns_gap(ui,"live-top",&[0.85,1.15],760.0,true,22.0,|i,ui,fill|{
        widgets::card(ui,&t,|ui|{
            // Every gap inside is the CSS one: no egui item spacing.
            ui.spacing_mut().item_spacing.y=0.0;
            if i==0{choose(ui,&t,state,&status,controls,&mut action);}else{observations(ui,&t,&status);}
            fill_to(ui,fill)
        })
    });
    ui.add_space((22.0-ui.spacing().item_spacing.y).max(0.0));
    widgets::card(ui,&t,|ui|{
        ui.spacing_mut().item_spacing.y=0.0;
        heading(ui,&t,"Why this window?","XAI \u{b7} on request");
        intro(ui,&t,logic::intro(selected));
        // 22 below the intro, as under the CSV page's "Why this result?" intro; the verdict then sits 24 above the insight
        // cards (the grid's own gap). The old Live page had neither, so the cards touched the text and each other.
        ui.add_space(22.0);
        if let Some(value)=selected{verdict_card(ui,&t,value);ui.add_space(24.0);}
        // A merged verdict explains two classes side by side (its merge note says so): the explanations then take
        // the full width and Plain English follows below; otherwise the two panels share the row as in React.
        let merged=logic::explanations(selected).items.len()>1;
        let spare_key=ui.scope_id().with("live-plain-spare");
        columns_gap(ui,"live-insight",&[1.0,1.0],if merged{f32::INFINITY}else{900.0},true,24.0,|i,ui,fill|{
            inset_card(ui,&t,24,|ui|{
                if i==0{explainable(ui,&t,selected);fill_to(ui,fill)}
                else{
                    // The chat's transcript takes the height the row leaves below this card's content (React's flex
                    // column), so the composer ends with the card. The card reports its height without that share,
                    // so the row height does not feed on itself.
                    let natural:f32=ui.ctx().data(|d|d.get_temp(spare_key)).unwrap_or(0.0);
                    let spare=if state.chat.is_open(){(fill-natural).max(0.0)}else{0.0};
                    let top=ui.min_rect().top();
                    plain_english(ui,&t,state,selected,cx,&mut action,spare);
                    let own=(ui.min_rect().bottom()-top-spare).max(0.0);
                    if (own-natural).abs()>0.5{ui.ctx().data_mut(|d|d.insert_temp(spare_key,own));ui.ctx().request_repaint();}
                    fill_to(ui,fill);
                    own
                }
            })
        });
    });

    match action{
        Some(Action::Start)=>command(state,cx,&ctx,true),
        Some(Action::Stop)=>command(state,cx,&ctx,false),
        Some(Action::Npcap)=>{if let Err(error)=platform::open_url(logic::NPCAP_DOWNLOAD){state.error=error;}}
        Some(Action::Explain)=>state.chat.open(cx,true),
        Some(Action::Discuss)=>state.chat.open(cx,false),
        None=>{}
    }
    schedule(state,cx,&ctx);
    #[cfg(debug_assertions)]super::home::dev_scroll(ui,top);
}

/// Closes the chat and forgets the page, as React unmounts it; a running session keeps running.
pub fn leave(state:&mut State,cx:&mut Cx){
    state.chat.close(cx);
    *state=State::default();
}

pub fn busy(state:&State)->bool{state.command_task.is_some()||state.chat.busy()}

/// Applies finished runtime calls: the adapter list, a status reply (only for the current generation) and a command.
fn receive(state:&mut State,cx:&Cx,ctx:&egui::Context){
    if let Some(result)=state.adapters_task.as_mut().and_then(Task::poll){
        state.adapters_task=None;
        match result{
            Ok(reply)=>{state.adapters=logic::adapters(&reply);state.adapter=logic::default_adapter(&state.adapters);state.adapters_reply=reply;}
            Err(message)=>state.error=message,
        }
    }
    if let Some((ticket,task))=&mut state.status_task{
        if let Some(value)=task.poll(){
            if state.gate.accepts(*ticket){state.status=value;}
            state.status_task=None;state.next_poll=Some(Instant::now()+interval(cx));
        }
    }
    if let Some((error,status))=state.command_task.as_mut().and_then(Task::poll){
        state.command_task=None;
        if let Some(error)=error{state.error=error;}
        state.status=status;state.gate.end();state.next_poll=Some(Instant::now()+interval(cx));
        ctx.request_repaint();
    }
}

fn interval(cx:&Cx)->Duration{cx.poll_every(Duration::from_secs(3),Duration::from_secs(8))}

/// Fetches the status every 3 s (8 s without focus) while the page is shown and no command runs.
fn schedule(state:&mut State,cx:&Cx,ctx:&egui::Context){
    if state.demo||state.status_task.is_some(){return;}
    let Some(ticket)=state.gate.ticket() else{return};
    let now=Instant::now();
    match state.next_poll{
        Some(at) if at>now=>ctx.request_repaint_after(at-now),
        _=>state.status_task=Some((ticket,cx.bridge.call(ctx,|app|app.live.status()))),
    }
}

/// Start or Stop: shows the pending state at once, ignores status replies requested before it, and shows the
/// runtime's answer (or its error and the current status) when it returns.
fn command(state:&mut State,cx:&Cx,ctx:&egui::Context,start:bool){
    if !state.gate.begin(){return;}
    state.error.clear();
    state.status=logic::pending_status(start);
    state.demo=false;
    let (adapter_id,mode)=(state.adapter.clone(),state.mode.id().to_owned());
    state.command_task=Some(cx.bridge.call(ctx,move|app|{
        let result=if start{service::live_start(app,LiveStart{adapter_id,mode}).map_err(|f|f.message)}else{Ok(app.live.stop())};
        match result{Ok(status)=>(None,status),Err(error)=>(Some(error),app.live.status())}
    }));
}

/// A panel heading row (`.panel-heading`): the 20-px Medium title and a mini-tag at the right, centred on it. The 1
/// point above (inside the card's 29-point inset, padding and border) matches the old title's position.
fn heading(ui:&mut Ui,t:&Theme,title:&str,tag:&str){
    ui.add_space(1.0);
    split_row(ui,26.0,|ui|{ui.label(theme::title(title,20.0).line_height(Some(26.0)));},|ui|{mini_tag(ui,t,tag);});
}

/// `.panel-intro` under a heading: 13 px muted, line height 1.7 (12 above in CSS; 11 here for the heading's 2).
fn intro(ui:&mut Ui,t:&Theme,text:&str){
    ui.add_space(11.0);
    paragraph_text(ui,text,13.0,1.7,t.p.muted);
}

/// A key/value list (`.evidence-meta`: 12 px rows 9 apart). egui's grid would make every row a control's height.
fn facts(ui:&mut Ui,t:&Theme,id:&str,rows:&[(String,String)]){
    spaced(ui,|ui|{ui.spacing_mut().interact_size.y=20.4;widgets::key_values(ui,t,id,rows);});
}

/// `.field-help`: 12 px muted, line height 1.75.
fn help(ui:&mut Ui,t:&Theme,text:&str)->egui::Response{paragraph_text(ui,text,size::SMALL,1.75,t.p.muted)}

/// A labelled select (`.field-label` 16 above / 8 below, then the glass field the CSV page uses: r 12, 46 tall, the
/// caret that turns over and the frosted picker with the chosen option ticked). React names each `<select>` with its
/// `<label htmlFor>`: the field is `labelled_by` the label. Returns a newly chosen option.
#[allow(clippy::too_many_arguments)]
fn select<T:Clone+PartialEq>(ui:&mut Ui,t:&Theme,label:&str,id:&str,shown:&str,enabled:bool,hover:&str,current:&T,options:&[(T,String)])->Option<T>{
    // (8 below in CSS; 11 here: egui's label box is shorter than the 19.5-point CSS line.)
    ui.add_space(16.0);
    let label=field_label(ui,t,label);
    ui.add_space(11.0);
    // Debug builds: `NETSEC_DEV_DEMO_OPEN=live-adapter` (or `live-mode`) holds that picker open for screenshots.
    #[cfg(debug_assertions)]
    if std::env::var("NETSEC_DEV_DEMO_OPEN").ok().as_deref()==Some(id){egui::Popup::open_id(ui.ctx(),ui.make_persistent_id(id).with("popup"));}
    let (field,chosen)=evidence::select(ui,t,id,enabled,shown,current,options);
    let _=field.on_hover_text(hover).labelled_by(label.id);
    chosen.filter(|value|value!=current)
}

fn choose(ui:&mut Ui,t:&Theme,state:&mut State,status:&Value,controls:logic::Controls,action:&mut Option<Action>){
    heading(ui,t,"Choose an observation","Passive / local");
    let current=state.adapters.iter().find(|a|a.id==state.adapter).map_or("No network adapters found",|a|a.label.as_str()).to_owned();
    let adapters:Vec<(String,String)>=state.adapters.iter().map(|a|(a.id.clone(),a.label.clone())).collect();
    if let Some(id)=select(ui,t,"Network adapter","live-adapter",&current,controls.adapter,"The network adapter to observe",&state.adapter,&adapters){state.adapter=id;}
    let modes:Vec<(Mode,String)>=Mode::ALL.iter().map(|m|(*m,mode_label(*m))).collect();
    if let Some(mode)=select(ui,t,"Observation mode","live-mode",&mode_label(state.mode),controls.mode,"What the runtime measures once you press Start",&state.mode,&modes){state.mode=mode;}
    ui.add_space(9.0);
    help(ui,t,&logic::availability(status));
    if let Some(setup)=logic::packet_setup(&state.adapters_reply,state.mode){
        ui.add_space(12.0);
        inset_card(ui,t,16,|ui|{
            ui.label(RichText::new(setup.title).family(theme::semibold()).size(13.0).line_height(Some(19.5)).color(t.p.ink));
            ui.add_space(4.0);
            help(ui,t,setup.message.as_str());
            if setup.npcap_link{
                ui.add_space(12.0);
                if button(ui,t,"Open Npcap setup",true,Look::SECONDARY.tall(45.0)).on_hover_text("Opens npcap.com in your browser").clicked(){*action=Some(Action::Npcap);}
            }
        });
    }
    // `.button-row` (20 above) holds the full-width Start (its own 25 above) and, wrapped 12 below it, Stop.
    ui.add_space(46.0);
    let width=ui.available_width();
    if button(ui,t,"Start monitoring",controls.start,Look::PRIMARY.wide(width).arrow()).on_hover_text("Starts passive observation of the chosen adapter").clicked(){*action=Some(Action::Start);}
    ui.add_space(12.0);
    ui.horizontal(|ui|{
        if button(ui,t,"Stop",controls.stop,Look::SECONDARY).clicked(){*action=Some(Action::Stop);}
        if state.gate.pending(){ui.add(egui::Spinner::new().size(18.0).color(t.p.accent));}
    });
    if !state.error.is_empty(){ui.add_space(12.0);widgets::notice(ui,t,Tone::Negative,&state.error);}
    ui.add_space(9.0);
    help(ui,t,"Monitoring starts only when you press Start. Features this PC lacks stay unavailable.");
    ui.add_space(2.0);
}

/// The mode as the old list showed it: "Packet headers · requires Npcap" (the rules write ", ").
fn mode_label(mode:Mode)->String{mode.label().replacen(", "," \u{b7} ",1)}

fn observations(ui:&mut Ui,t:&Theme,status:&Value){
    // The state tag is a plain mini-tag in every state, as in React.
    heading(ui,t,"Current observations",&logic::state_label(status));
    intro(ui,t,&logic::message(status));
    match logic::observation_rows(status){
        // `.evidence-meta`: 18 above.
        Some(rows)=>{ui.add_space(18.0);facts(ui,t,"live-values",&rows);}
        None=>{ui.add_space(15.0);paragraph_text(ui,"No measured observation yet.",15.0,1.5,t.p.ink);}
    }
    // The summary's text sits at the top of its 32-point row (web `summary`), 14 below the block above in the old page.
    // ("Native" is dropped from the old title: everything in this app is native.)
    ui.add_space(14.0);
    spaced(ui,|ui|widgets::json_details(ui,t,"live-details","Observation & capability details",&logic::details(status)));
}

/// `LiveVerdict` (`.result-item`: inset glass r 9, padding 16): the model name (15 px Bold) with its id at the right
/// (10 px upper case), the verdict (21 px Bold), the score line, the raw label, the top classes as soft chips and
/// the provenance note. The model label and provenance note come from the SHA-pinned bundle and are drawn unfiltered.
fn verdict_card(ui:&mut Ui,t:&Theme,value:&Value){
    let card=logic::card(value);
    // A new window's verdict enters with `focus-in` (0.85 s), as `.result-item` does.
    let key=egui::Id::unique(("live-verdict",value["observation_id"].to_string(),card.model_id.as_str()));
    let now=ui.input(|i|i.time);
    enter(ui,t,key,now,FOCUS_IN,|ui|inset_card(ui,t,16,|ui|{
        split_row(ui,19.5,|ui|{ui.label(RichText::new(card.model.as_str()).family(theme::bold()).size(15.0).color(t.p.ink));},|ui|{
            // `.result-status` upper-cases the id with CSS, which leaves its accessible name alone: the id is drawn in
            // capitals and announced as written.
            let galley=egui::WidgetText::from(RichText::new(card.model_id.to_uppercase()).size(10.0).extra_letter_spacing(0.7).color(t.p.ink))
                .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Body);
            let (rect,response)=ui.allocate_exact_size(galley.size(),egui::Sense::hover());
            ui.painter().galley(rect.min,galley,t.p.ink);
            response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,&card.model_id));
        });
        ui.add_space(12.0);
        ui.add(egui::Label::new(RichText::new(card.title.as_str()).family(theme::bold()).size(21.0).line_height(Some(26.25))
            .color(if card.unfamiliar{t.p.warning}else{t.p.ink})).wrap());
        let line=match (&card.detail,&card.score){
            (Some(detail),_)=>Some(detail.clone()),
            (None,Some(score))=>Some(card.score_kind.as_ref().map_or_else(||score.clone(),|kind|format!("{score} \u{b7} {kind}"))),
            (None,None)=>None,
        };
        // The h4's 7 below and the paragraph's 15 above collapse to 15.
        if let Some(line)=line{ui.add_space(15.0);paragraph_text(ui,&line,15.0,1.5,t.p.ink);}
        if let Some(raw)=&card.raw{ui.add_space(15.0);help(ui,t,raw);}
        if !card.alternatives.is_empty(){
            // `.result-alternatives`: soft chips (r 20, padding 5×10, 11 px), 8 apart, 12 above.
            ui.add_space(12.0);
            ui.horizontal_wrapped(|ui|{
                ui.spacing_mut().item_spacing=Vec2::new(8.0,8.0);
                for (label,score) in &card.alternatives{
                    let text=format!("{label} \u{b7} {score}");
                    let galley=ui.painter().layout_job(egui::text::LayoutJob::single_section(text.clone(),egui::TextFormat{font_id:egui::FontId::proportional(11.0),color:t.p.ink,line_height:Some(16.5),..Default::default()}));
                    let (rect,response)=ui.allocate_exact_size(galley.size()+Vec2::new(20.0,10.0),egui::Sense::hover());
                    ui.painter().rect_filled(rect,egui::CornerRadius::same(20),t.p.soft);
                    ui.painter().galley(rect.min+Vec2::new(10.0,5.0),galley,t.p.ink);
                    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,&text));
                }
            });
        }
        if let Some(note)=&card.provenance{ui.add_space(12.0);help(ui,t,note);}
        ui.add_space(5.0);
    }));
}

/// An insight card's title: 22 px Bold in a 33-point line (the old page's plain `h3`).
fn insight_title(ui:&mut Ui,t:&Theme,text:&str){
    ui.label(RichText::new(text).family(theme::bold()).size(22.0).line_height(Some(33.0)).color(t.p.ink));
}

/// "Explainable AI": exact TreeSHAP for the decided class; a merged verdict shows both classes with the merge note.
fn explainable(ui:&mut Ui,t:&Theme,selected:Option<&Value>){
    insight_title(ui,t,"Explainable AI");
    ui.add_space(10.0);
    help(ui,t,&logic::evidence_model(selected).replacen("Exact TreeSHAP, ","Exact TreeSHAP \u{b7} ",1));
    let panel=logic::panel(selected);
    if let Some(empty)=&panel.empty{ui.add_space(14.0);paragraph_text(ui,empty,15.0,1.5,t.p.ink);return;}
    ui.add_space(12.0);
    if let [only]=panel.items.as_slice(){spaced(ui,|ui|evidence::explanation_view(ui,"live-xai",only,t));return;}
    if let Some(note)=&panel.note{help(ui,t,note);}
    if !panel.margins.is_empty(){ui.add_space(18.0);facts(ui,t,"live-merge-margins",&panel.margins);}
    ui.add_space(18.0);
    let items=&panel.items;
    // `.native-insight-grid` of `.result-item` cards: gap 24, stretched to the row's height (a grid row); each enters
    // with `focus-in` for a new window.
    let window=selected.map(|value|value["observation_id"].to_string()).unwrap_or_default();
    let now=ui.input(|i|i.time);
    columns_gap(ui,"live-xai-pair",&vec![1.0;items.len()],820.0,true,24.0,|i,ui,fill|{
        enter(ui,t,egui::Id::unique(("live-xai-card",window.as_str(),i)),now,FOCUS_IN,|ui|{
            inset_card(ui,t,16,|ui|{spaced(ui,|ui|evidence::explanation_view(ui,&format!("live-xai-{i}"),&items[i],t));fill_to(ui,fill)})
        })
    });
}

fn plain_english(ui:&mut Ui,t:&Theme,state:&mut State,selected:Option<&Value>,cx:&mut Cx,action:&mut Option<Action>,spare:f32){
    insight_title(ui,t,"Plain English");
    ui.add_space(15.0);
    paragraph_text(ui,"A local language model explains the selected window in plain English, using only its evidence. Each sentence is checked before it is shown. On a CPU, answers take longer.",15.0,1.5,t.p.ink);
    let opening=state.chat.opening();
    // Full-width buttons, 45 tall, 15 apart (`.insight-card > .primary-button`, `> .secondary-button`).
    let width=ui.available_width();
    ui.add_space(30.0);
    if button(ui,t,"Explain this window in English",logic::explain_enabled(selected,opening,FAILED),Look::PRIMARY.wide(width).tall(46.0).arrow()).clicked(){*action=Some(Action::Explain);}
    ui.add_space(15.0);
    if button(ui,t,logic::discuss_label(opening,state.chat.is_open()),logic::discuss_enabled(selected,opening,FAILED),Look::SECONDARY.wide(width).tall(46.0)).clicked(){*action=Some(Action::Discuss);}
    if !state.chat.error().is_empty(){ui.add_space(12.0);widgets::notice(ui,t,Tone::Negative,state.chat.error());}
    state.chat.show_filling(ui,cx,spare);
}

/// Debug builds: `NETSEC_DEV_DEMO=live-fixture` shows the UI-contract fixture's scored window as if received, so
/// screenshots show a verdict and explanations. No capture is started and no status is polled.
#[cfg(debug_assertions)]
fn demo_status(state:&mut State,cx:&Cx)->bool{
    if std::env::var("NETSEC_DEV_DEMO").ok().as_deref()!=Some("live-fixture"){return false;}
    let path=cx.bridge.app.root.join("rust/netsec/web/tests/fixtures/live77_status.json");
    let Some(fixture)=std::fs::read(&path).ok().and_then(|bytes|serde_json::from_slice::<Value>(&bytes).ok()) else{return false};
    state.status=fixture["scored_recon_scan"].clone();
    true
}

/// Debug builds: `NETSEC_DEV_DEMO=live-npcap` shows packet mode with the adapters reply marked "Npcap not installed",
/// and `live-npcap-broken` marks it "installed but cannot enumerate devices", so both setup panels can be checked on a
/// PC that has a working Npcap. Only the reply already received is rewritten; nothing is captured.
#[cfg(debug_assertions)]
fn demo_npcap(state:&mut State){
    let broken=match std::env::var("NETSEC_DEV_DEMO").ok().as_deref(){Some("live-npcap")=>false,Some("live-npcap-broken")=>true,_=>return};
    state.mode=Mode::Packets;
    if let Some(reply)=state.adapters_reply.as_object_mut(){
        reply.insert("packet_capture_available".into(),json!(false));
        if broken{
            reply.insert("packet_capture_status".into(),json!("unavailable"));
            reply.insert("packet_capture_message".into(),json!("Npcap is installed but could not enumerate capture devices. Check driver and permissions."));
        }else{
            reply.insert("packet_capture_status".into(),json!(logic::NPCAP_NOT_INSTALLED));
            reply.remove("packet_capture_message");
        }
    }
}

#[cfg(test)]mod tests{
    use super::*;
    use egui::accesskit::{NodeId,Role};

    /// React names each `<select>` with `<label htmlFor>`; here each list is `labelled_by` the visible label above it.
    #[test]fn the_adapter_and_mode_lists_are_named_by_the_labels_above_them(){
        let ctx=egui::Context::default();
        theme::install_fonts(&ctx);
        ctx.enable_accesskit();
        let t=Theme::of(&ctx,false,false,0.0);
        let mut state=State{adapters:vec![Adapter{id:"a".into(),label:"Ethernet".into()}],adapter:"a".into(),..State::default()};
        let status=json!({});
        let mut tree=None;
        for _ in 0..2{
            let output=ctx.run_ui(egui::RawInput::default(),|ui|{
                let controls=logic::controls(&status,1,"a",false,false);
                choose(ui,&t,&mut state,&status,controls,&mut None);
            });
            tree=output.platform_output.accesskit_update.clone();
            output.drop_without_applying_deltas();
        }
        let nodes=tree.expect("an accessibility tree").nodes;
        let text=|id:&NodeId|nodes.iter().find(|(node,_)|node==id).and_then(|(_,n)|n.label().or(n.value()).map(str::to_owned));
        // (shown value, names from `labelled_by`) per list; the tree's node order is not the layout order.
        let mut lists:Vec<(String,Vec<String>)>=nodes.iter().filter(|(_,n)|n.role()==Role::ComboBox)
            .map(|(_,n)|(n.value().unwrap_or_default().to_owned(),n.labelled_by().iter().filter_map(text).collect())).collect();
        lists.sort();
        assert_eq!(lists,[("Connections & traffic".to_string(),vec!["Observation mode".to_string()]),("Ethernet".into(),vec!["Network adapter".into()])]);
    }

    /// The verdict shows the model id in capitals (CSS `text-transform`), but assistive technology hears it as written.
    #[test]fn the_verdict_announces_the_model_id_as_written(){
        let ctx=egui::Context::default();
        theme::install_fonts(&ctx);
        ctx.enable_accesskit();
        let t=Theme::of(&ctx,false,false,0.0);
        let value=json!({"model_id":"live77_xgboost","observation_id":"w-0001"});
        let mut tree=None;
        for _ in 0..2{
            let output=ctx.run_ui(egui::RawInput::default(),|ui|verdict_card(ui,&t,&value));
            tree=output.platform_output.accesskit_update.clone();
            output.drop_without_applying_deltas();
        }
        let labels:Vec<String>=tree.expect("an accessibility tree").nodes.iter().filter_map(|(_,n)|n.label().or(n.value()).map(str::to_owned)).collect();
        assert!(labels.iter().any(|l|l=="live77_xgboost"),"{labels:?}");
        assert!(!labels.iter().any(|l|l=="LIVE77_XGBOOST"),"{labels:?}");
    }
}
