//! Settings (port of `Settings.tsx`): the runtime's facts, plus the native app's own settings: the theme, the
//! language pack and the data folder. The launch count stays private and is not shown. Chromium's "Interface
//! graphics" panel has no native counterpart (the window is drawn by wgpu; inference stays on CPU).
//!
//! Layout follows the web build's `.settings-card` panels exactly: CSS has no item spacing, so the page sets egui's
//! vertical item spacing to zero and adds every gap from the stylesheet (heading row, intro 12, facts 18 / 18,
//! summary 32, panels 30 apart).
use super::{Cx,help::{GAP as GRID_GAP,STACK_BELOW,panel,text_block,text_label},home::{columns_gap,fill_to,page_heading,split_row}};
use crate::{bridge::Task,logic::live::metadata_value,pack::{Snapshot,Status},platform,prefs,theme::{self,Theme},widgets::{self,Tone}};
use egui::{Align,Color32,FontId,Layout,Pos2,Rect,RichText,Sense,Shape,Stroke,Ui,UiBuilder,Vec2};
use serde_json::Value;

#[derive(Default)]
pub struct State{started:bool,settings:Option<Value>,task:Option<Task<Value>>,error:String}

/// The gap between panels (web `.settings-card{margin-bottom:30px}`), also kept above the footer's rule.
const PANEL_GAP:f32=30.0;

pub fn show(ui:&mut Ui,state:&mut State,cx:&mut Cx){
    let t=*cx.theme;
    let ctx=ui.ctx().clone();
    if !state.started{state.started=true;refresh(state,cx,&ctx);}
    if let Some(settings)=state.task.as_mut().and_then(Task::poll){state.task=None;state.settings=Some(settings);}
    #[cfg(debug_assertions)]let top=ui.cursor().top();
    // Every vertical gap below is the stylesheet's. The footer follows in this same scope and also lays out its rule
    // and row without item spacing (web `.page-footer`: rule, 27, row, 33), so the spacing is not restored.
    ui.spacing_mut().item_spacing.y=0.0;

    page_heading(ui,&t,"Your workspace","Local settings","Inspect the runtime and capabilities available on this PC.");
    let mut reload=false;
    panel(ui,&t,|ui|{
        heading_row(ui,&t,"Runtime & resources",48.0,|ui|{
            // Never disabled, as in React; a click while a read is in flight is ignored by `refresh`.
            if widgets::secondary(ui,&t,"Refresh status",true).clicked(){reload=true;}
        });
        intro(ui,&t,"Inference stays on CPU. Monitoring and language generation require an explicit request.");
        // Until the first reply React shows the empty `{}`: no facts and an empty details block.
        let empty=Value::Object(Default::default());
        let settings=state.settings.as_ref().unwrap_or(&empty);
        ui.add_space(18.0);
        facts(ui,&t,&scalar_rows(settings));
        ui.add_space(18.0);
        details(ui,&t,"settings-details","Capability configuration",settings);
    });
    if reload{refresh(state,cx,&ctx);}
    ui.add_space(PANEL_GAP);

    let snapshot=cx.pack.map(crate::pack::LanguagePack::snapshot);
    #[cfg(debug_assertions)]let snapshot=demo_pack(snapshot);
    let mut pack_action=None;
    panel(ui,&t,|ui|language_pack(ui,&t,snapshot.as_ref(),&state.error,&mut pack_action));
    match pack_action{
        Some(PackAction::Download)=>{if let Some(pack)=cx.pack{pack.download();}}
        Some(PackAction::Pause)=>{if let Some(pack)=cx.pack{pack.pause();}}
        Some(PackAction::Open)=>{
            if let Some(page)=snapshot.as_ref().and_then(|s|s.release_page.clone()){
                match platform::open_url(&page){Ok(())=>state.error.clear(),Err(error)=>state.error=error}
            }
        }
        None=>{}
    }
    ui.add_space(PANEL_GAP);

    let data_dir=cx.data_dir.display().to_string();
    // Two panels side by side (the help grid's 1fr 1fr with a 22-point gap), stacked below a 900-wide window.
    columns_gap(ui,"settings-app",&[1.0,1.0],STACK_BELOW,true,GRID_GAP,|i,ui,fill|{
        panel(ui,&t,|ui|{
            if i==0{
                heading_row(ui,&t,"Appearance",26.0,|_|{});
                intro(ui,&t,"System follows the Windows app theme.");
                ui.add_space(18.0);
                let mut choice=*cx.theme_preference;
                if widgets::segmented(ui,&t,"settings-theme",&mut choice,&[(prefs::Theme::System,"System"),(prefs::Theme::Light,"Light"),(prefs::Theme::Dark,"Dark")]){
                    *cx.theme_preference=choice;
                }
                ui.add_space(24.0);
                intro(ui,&t,"Modern lets the desktop show through the window. Legacy paints a solid background.");
                ui.add_space(14.0);
                // Unavailable here: the saved choice is kept (and applies again once Windows allows it), and the
                // control shows the look that is actually drawn.
                let blocked=cx.look_blocker.is_some();
                let mut look=if blocked{prefs::Look::Legacy}else{*cx.look};
                ui.add_enabled_ui(!blocked,|ui|{
                    if widgets::segmented(ui,&t,"settings-look",&mut look,&[(prefs::Look::Modern,"Modern"),(prefs::Look::Legacy,"Legacy")]){*cx.look=look;}
                });
                if let Some(reason)=cx.look_blocker{ui.add_space(10.0);intro(ui,&t,&format!("Modern is unavailable. {reason}"));}
                // Modern only: how much of the desktop shows through, at any percentage (owner, 16 Dec). Saved when a
                // drag ends or on each click or key step.
                if look==prefs::Look::Modern{
                    ui.add_space(22.0);
                    let response=widgets::glass_slider(ui,&t,"settings-glass","Glass",cx.glass,&[(0.0,"Clear"),(theme::GLASS_DEFAULT,"Blur"),(1.0,"Matte")]);
                    if response.drag_stopped()||(response.changed()&&!response.dragged()){let _=prefs::save_glass(cx.data_dir,*cx.glass);}
                    ui.add_space(12.0);
                    match cx.blur_failure{
                        Some(reason)=>intro(ui,&t,&format!("The blur is unavailable. {reason} The slider sets the tint only.")),
                        None=>intro(ui,&t,"To blur, NetSec captures the screen behind its window. While the glass is between Clear and Matte, \
                            screenshots, recordings and screen sharing show what is behind NetSec instead of NetSec."),
                    }
                }
            }else{
                heading_row(ui,&t,"Data folder",26.0,|_|{});
                intro(ui,&t,"Your theme and look choices and the language pack's verification record are kept here.");
                ui.add_space(18.0);
                text_label(ui,RichText::new(data_dir.as_str()).family(egui::FontFamily::Monospace).size(12.0).color(t.p.ink),20.4,Some(true));
            }
            fill_to(ui,fill)
        })
    });
    // The footer adds its own space above its rule; the panels end `PANEL_GAP` above it, as on the web.
    ui.add_space(PANEL_GAP-crate::chrome::FOOTER_SPACE);
    #[cfg(debug_assertions)]super::home::dev_scroll(ui,top);
}

pub fn leave(state:&mut State,_cx:&mut Cx){state.task=None;state.started=false;state.error.clear();}
pub fn busy(_state:&State)->bool{false}

/// A panel title (web `.panel-heading h2`: 20 px weight 550, -.6 px, line-height 1.3). Inter Medium with -.75 px
/// tracking gives the measured widths of Chromium's optical-size-20 rendering.
fn panel_title(title:&str,t:&Theme)->RichText{
    RichText::new(title).family(theme::medium()).size(20.0).extra_letter_spacing(-0.75).line_height(Some(26.0)).color(t.p.ink)
}

/// A panel heading row (web `.panel-heading`): the title on the left, `right` (an action or a status tag) at the end,
/// both centred in a row `height` high (48 with a button, the title's own 26 otherwise).
fn heading_row(ui:&mut Ui,t:&Theme,title:&str,height:f32,right:impl FnOnce(&mut Ui)){
    split_row(ui,height,|ui|{ui.label(panel_title(title,t));},right);
}

/// A panel introduction (web `.panel-intro`): 13 px muted, line-height 1.7, 12 points below the heading.
fn intro(ui:&mut Ui,t:&Theme,text:&str){
    ui.add_space(12.0);
    text_block(ui,RichText::new(text).size(13.0).color(t.p.muted),22.1);
}

/// The runtime's facts as the web `dl.evidence-meta`: two columns [minmax(90, .4fr) | 1fr] 9 points apart, 12 px rows
/// 18 high and 9 apart; keys muted, values ink. Values wrap; both stay selectable text.
fn facts(ui:&mut Ui,t:&Theme,rows:&[(String,String)]){
    const GAP:f32=9.0;
    let width=ui.available_width();
    let key_width=((width-GAP)*0.4/1.4).max(90.0).min(width);
    let text=|s:&str,color:Color32|RichText::new(s).size(12.0).line_height(Some(18.0)).color(color);
    for (i,(key,value)) in rows.iter().enumerate(){
        if i>0{ui.add_space(GAP);}
        let top=ui.cursor().min;
        let mut cell=|x:f32,w:f32,content:RichText|{
            let rect=Rect::from_min_size(Pos2::new(top.x+x,top.y),Vec2::new(w.max(1.0),f32::INFINITY));
            let mut cell=ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::top_down(Align::Min)));
            cell.add(egui::Label::new(content).wrap());
            cell.min_rect().bottom()
        };
        let bottom=cell(0.0,key_width,text(key,t.p.muted)).max(cell(key_width+GAP,width-key_width-GAP,text(value,t.p.ink)));
        ui.advance_cursor_after_rect(Rect::from_min_max(top,Pos2::new(top.x+width,bottom)));
    }
}

/// A web `<details>`: the summary row (12 px ink, line-height 1.7, at least 32 high, the whole width clickable) with a
/// small "▶" marker that points down when open (no motion, as in Chromium), then the pretty-printed JSON in a soft
/// block (`pre.evidence-json`: mono 11/1.7, padding 14, radius 8, at most 330 high and scrolling, 11 points of margin).
fn details(ui:&mut Ui,t:&Theme,id:&str,title:&str,value:&Value){
    let id=ui.make_persistent_id(id);
    let mut open=ui.data(|d|d.get_temp::<bool>(id)).unwrap_or_else(details_open_at_first);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(ui.available_width(),32.0),Sense::click());
    if response.clicked(){open=!open;ui.data_mut(|d|d.insert_temp(id,open));}
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::DisclosureTriangle,true,title));
    ui.ctx().accesskit_node_builder(response.id,|node|node.set_expanded(open));
    if ui.is_rect_visible(rect){
        let painter=ui.painter();
        let galley=painter.layout_job(egui::text::LayoutJob::single_section(title.to_string(),{
            let mut f=egui::TextFormat::simple(FontId::proportional(12.0),t.p.ink);f.line_height=Some(20.4);f
        }));
        painter.galley(Pos2::new(rect.left()+13.0,rect.top()),galley,t.p.ink);
        // Chromium's marker: 8 high and 6.5 wide, from one point below the cap height to one above the baseline, its
        // left edge on the content edge (crisp).
        let (x,cy)=(rect.left(),rect.top()+10.0);
        let points=if open{vec![Pos2::new(x,cy-3.0),Pos2::new(x+8.0,cy-3.0),Pos2::new(x+4.0,cy+3.5)]}
            else{vec![Pos2::new(x,cy-4.0),Pos2::new(x+6.5,cy),Pos2::new(x,cy+4.0)]};
        painter.add(Shape::convex_polygon(points,t.p.ink,Stroke::NONE));
        widgets::focus_ring(ui,t,&response,rect,2.0);
    }
    let _=response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if !open{return;}
    ui.add_space(11.0);
    let json=serde_json::to_string_pretty(value).unwrap_or_default();
    egui::Frame::new().fill(t.p.soft).corner_radius(egui::CornerRadius::same(8)).inner_margin(egui::Margin::same(14)).show(ui,|ui|{
        ui.set_width(ui.available_width());
        // Chromium clips `overflow:auto` with no fade; egui's fade would paint the block's fill over itself again in a
        // darker band at the clipped edge.
        ui.spacing_mut().scroll.fade.strength=0.0;
        // 330 high at most including the padding; long JSON scrolls inside that height (not the page's leftover height).
        egui::ScrollArea::vertical().id_salt((id,"scroll")).max_height(330.0-28.0).min_scrolled_height(330.0-28.0).auto_shrink([false,true]).show(ui,|ui|{
            ui.add(egui::Label::new(RichText::new(json).family(egui::FontFamily::Monospace).size(11.0).line_height(Some(18.7)).color(t.p.ink)).selectable(true).wrap());
        });
    });
    ui.add_space(11.0);
}

/// Closed, as a web `<details>` starts. Debug builds: `NETSEC_DEV_DEMO=settings-details` starts it open, so
/// screenshots can check the JSON block.
fn details_open_at_first()->bool{
    #[cfg(debug_assertions)]{std::env::var("NETSEC_DEV_DEMO").ok().as_deref()==Some("settings-details")}
    #[cfg(not(debug_assertions))]{false}
}

fn refresh(state:&mut State,cx:&Cx,ctx:&egui::Context){
    if state.task.is_none(){state.task=Some(cx.bridge.call(ctx,|app|netsec_runtime::service::settings(app)));}
}

/// The settings shown as facts: every value that is not an object, array or null (`typeof value!=='object'`).
pub fn scalar_rows(settings:&Value)->Vec<(String,String)>{
    settings.as_object().map(|map|map.iter().filter(|(_,value)|!matches!(value,Value::Object(_)|Value::Array(_)|Value::Null))
        .map(|(key,value)|(key.clone(),metadata_value(Some(value)))).collect()).unwrap_or_default()
}

#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum PackAction{Download,Pause,Open}

/// The status pill of the language pack.
pub fn pack_status(status:Status)->(&'static str,Tone){
    match status{
        Status::Installed=>("Installed",Tone::Positive),
        Status::Checking|Status::Verifying=>("Checking",Tone::Accent),
        Status::Downloading=>("Downloading",Tone::Accent),
        Status::Retrying=>("Retrying",Tone::Warning),
        Status::Partial|Status::Paused=>("Paused",Tone::Neutral),
        Status::Missing=>("Not installed",Tone::Neutral),
        Status::Damaged=>("Damaged",Tone::Negative),
        Status::Failed=>("Download stopped",Tone::Negative),
        Status::Unavailable=>("Unavailable",Tone::Neutral),
    }
}

/// The main pack button and what it does, when the pack can be downloaded and is not installed or being checked.
pub fn pack_button(pack:&Snapshot)->Option<(&'static str,PackAction)>{
    if !pack.downloadable||matches!(pack.status,Status::Verifying|Status::Installed|Status::Checking){return None;}
    Some(match pack.status{
        Status::Downloading|Status::Retrying=>("Pause",PackAction::Pause),
        Status::Failed=>("Retry download",PackAction::Download),
        Status::Partial|Status::Paused=>("Resume download",PackAction::Download),
        _=>("Download language pack",PackAction::Download),
    })
}

fn gb(bytes:u64)->String{format!("{:.2}",bytes as f64/1e9)}

/// One line of progress or state under the segmented bar.
pub fn pack_line(pack:&Snapshot)->String{
    match pack.status{
        Status::Downloading=>{
            let speed=if pack.speed>0.0{format!(", {:.1} MB/s",pack.speed/1e6)}else{String::new()};
            format!("{} of {} GB downloaded{speed}.",gb(pack.received),gb(pack.total))
        }
        Status::Retrying|Status::Failed if !pack.error.is_empty()=>pack.error.clone(),
        Status::Verifying=>format!("Checked {}% of {} GB.",(pack.verifying*100.0).floor(),gb(pack.total)),
        Status::Partial|Status::Paused|Status::Failed=>format!("{} of {} GB downloaded.",gb(pack.received),gb(pack.total)),
        Status::Installed=>format!("Installed and verified, {} GB.",gb(pack.total)),
        Status::Damaged=>"The language model on this device failed its integrity check and will not be used.".into(),
        // No model is configured, or its description is invalid: the pack's own reason, else the boot screen's words.
        Status::Unavailable if pack.error.is_empty()=>"Not included in this build.".into(),
        Status::Unavailable=>pack.error.clone(),
        Status::Checking=>"Checking the language pack on this device.".into(),
        // A configured model without download parts (no `pack` in model.json) cannot be fetched from GitHub.
        _ if pack.parts.is_empty()=>format!("{} GB. This build does not download it.",gb(pack.total)),
        _=>format!("{} GB from GitHub, in {} parts.",gb(pack.total),pack.parts.len()),
    }
}

/// Whether the card shows the model's name, size and part bar: only when a model is configured.
pub fn pack_described(pack:&Snapshot)->bool{pack.status!=Status::Unavailable&&pack.total>0}

/// A 12-px line (web `.field-help`: muted, line-height 1.75), `top` points below the previous block.
fn help_line(ui:&mut Ui,t:&Theme,top:f32,text:&str){
    ui.add_space(top);
    text_block(ui,RichText::new(text).size(12.0).color(t.p.muted),21.0);
}

/// An inline message as the web `.insight-error` places it: 14 points below the previous block.
fn notice(ui:&mut Ui,t:&Theme,tone:Tone,text:&str){
    if text.is_empty(){return;}
    ui.add_space(14.0);
    widgets::notice(ui,t,tone,text);
}

/// The language pack panel, laid out like the web build's settings panels (the "Interface graphics" card: heading
/// with a mini-tag, intro, facts, then actions in a `.button-row`).
fn language_pack(ui:&mut Ui,t:&Theme,pack:Option<&Snapshot>,error:&str,action:&mut Option<PackAction>){
    let Some(pack)=pack else{
        heading_row(ui,t,"Language pack",26.0,|ui|{widgets::tag(ui,t,"Unavailable",Tone::Neutral);});
        intro(ui,t,"The language pack cannot be checked because the runtime files were not found.");
        notice(ui,t,Tone::Negative,error);
        return;
    };
    let (label,tone)=pack_status(pack.status);
    heading_row(ui,t,"Language pack",26.0,|ui|{widgets::tag(ui,t,label,tone);});
    intro(ui,t,"Plain-English explanations and the evidence chat use this local language model. Detection, live monitoring and XAI evidence all work without it.");
    if pack_described(pack){
        // The model's name and size, then one bar segment per download part (18 below the intro, as the facts).
        ui.add_space(18.0);
        split_row(ui,22.0,|ui|{
            ui.label(RichText::new(pack.name.as_str()).family(theme::medium()).size(13.0).color(t.p.ink));
        },|ui|{
            ui.label(RichText::new(format!("{} GB",gb(pack.total))).size(12.0).color(t.p.muted));
        });
        let filled=match pack.status{Status::Verifying=>(pack.verifying as f64*pack.total as f64) as u64,Status::Installed=>pack.total,_=>pack.received};
        if !pack.parts.is_empty(){ui.add_space(10.0);widgets::segments(ui,t,&pack.parts,filled);}
    }
    let line=pack_line(pack);
    match pack.status{
        Status::Failed=>notice(ui,t,Tone::Negative,&line),
        Status::Retrying=>notice(ui,t,Tone::Warning,&line),
        _=>help_line(ui,t,10.0,&line),
    }
    notice(ui,t,Tone::Negative,error);
    let button=pack_button(pack);
    // No empty button row (an unavailable pack has neither button).
    if button.is_none()&&pack.release_page.is_none(){return;}
    // Web `.button-row`: 20 below, buttons 12 apart.
    ui.add_space(20.0);
    ui.horizontal_wrapped(|ui|{
        ui.spacing_mut().item_spacing=Vec2::new(12.0,12.0);
        if let Some((text,what))=button{if widgets::primary(ui,t,text,true).clicked(){*action=Some(what);}}
        if pack.release_page.is_some()&&widgets::secondary(ui,t,"Open GitHub page",true).on_hover_text("Opens the NetSec release page in your browser").clicked(){*action=Some(PackAction::Open);}
    });
}

/// Debug builds: `NETSEC_DEV_DEMO=settings-pack-unavailable` shows the card as `LanguagePack::inspect` leaves it when
/// the build has no model description, so screenshots can check that state. Display only; the pack is untouched.
#[cfg(debug_assertions)]
fn demo_pack(snapshot:Option<Snapshot>)->Option<Snapshot>{
    if std::env::var("NETSEC_DEV_DEMO").ok().as_deref()!=Some("settings-pack-unavailable"){return snapshot;}
    Some(Snapshot{status:Status::Unavailable,received:0,total:0,speed:0.0,eta:None,error:"This build has no language model configured.".into(),
        verifying:0.0,intent:None,name:String::new(),downloadable:false,release_page:None,parts:Vec::new()})
}

#[cfg(test)]mod tests{
    use super::*;
    use serde_json::json;
    fn pack(status:Status,downloadable:bool)->Snapshot{
        Snapshot{status,received:0,total:2_500_000_000,speed:0.0,eta:None,error:String::new(),verifying:0.0,intent:None,name:"pack".into(),
            downloadable,release_page:None,parts:vec![1_250_000_000,1_250_000_000]}
    }
    #[test]fn runtime_facts_are_the_values_that_are_not_objects(){
        let rows=scalar_rows(&json!({"application":"NetSec","max_rows":500,"offline":true,"language":{"status":"ready"},"limits":[1],"none":null}));
        assert_eq!(rows,[("application".to_string(),"NetSec".to_string()),("max_rows".into(),"500".into()),("offline".into(),"true".into())]);
        assert!(scalar_rows(&json!([])).is_empty());
    }
    #[test]fn the_pack_button_follows_the_pack_state(){
        assert_eq!(pack_button(&pack(Status::Missing,true)),Some(("Download language pack",PackAction::Download)));
        assert_eq!(pack_button(&pack(Status::Damaged,true)),Some(("Download language pack",PackAction::Download)));
        assert_eq!(pack_button(&pack(Status::Downloading,true)),Some(("Pause",PackAction::Pause)));
        assert_eq!(pack_button(&pack(Status::Retrying,true)),Some(("Pause",PackAction::Pause)));
        assert_eq!(pack_button(&pack(Status::Paused,true)),Some(("Resume download",PackAction::Download)));
        assert_eq!(pack_button(&pack(Status::Partial,true)),Some(("Resume download",PackAction::Download)));
        assert_eq!(pack_button(&pack(Status::Failed,true)),Some(("Retry download",PackAction::Download)));
        for status in [Status::Installed,Status::Verifying,Status::Checking]{assert_eq!(pack_button(&pack(status,true)),None,"{status:?}");}
        assert_eq!(pack_button(&pack(Status::Missing,false)),None);
    }
    #[test]fn the_pack_line_reports_progress_in_gb(){
        let mut downloading=pack(Status::Downloading,true);downloading.received=1_000_000_000;downloading.speed=6_400_000.0;
        assert_eq!(pack_line(&downloading),"1.00 of 2.50 GB downloaded, 6.4 MB/s.");
        assert_eq!(pack_line(&pack(Status::Installed,true)),"Installed and verified, 2.50 GB.");
        assert_eq!(pack_line(&pack(Status::Missing,true)),"2.50 GB from GitHub, in 2 parts.");
        let mut failed=pack(Status::Failed,true);failed.error="Not found on GitHub.".into();
        assert_eq!(pack_line(&failed),"Not found on GitHub.");
        assert_eq!(pack_status(Status::Installed),("Installed",Tone::Positive));
        assert_eq!(pack_line(&pack(Status::Checking,true)),"Checking the language pack on this device.");
        let mut manual=pack(Status::Missing,false);manual.parts.clear();
        assert_eq!(pack_line(&manual),"2.50 GB. This build does not download it.");
    }
    /// `LanguagePack::inspect` without a usable `artifacts/llm/model.json`: no name, size or parts, and the reason.
    #[test]fn an_unavailable_pack_shows_its_reason_and_no_size_or_part_bar(){
        let mut unavailable=pack(Status::Unavailable,false);
        unavailable.total=0;unavailable.name.clear();unavailable.parts.clear();unavailable.error="This build has no language model configured.".into();
        assert_eq!(pack_line(&unavailable),"This build has no language model configured.");
        assert!(!pack_described(&unavailable));
        unavailable.error.clear();
        assert_eq!(pack_line(&unavailable),"Not included in this build.");
        assert_eq!(pack_status(Status::Unavailable),("Unavailable",Tone::Neutral));
        assert_eq!(pack_button(&unavailable),None);
        assert!(pack_described(&pack(Status::Missing,true))&&pack_described(&pack(Status::Installed,true)));
    }
    /// A runtime root without `artifacts/llm/model.json` gives the pack's own Unavailable snapshot; the card shows its reason.
    #[test]fn a_runtime_root_without_a_model_description_is_unavailable_with_a_reason(){
        let (root,data)=(tempfile::tempdir().unwrap(),tempfile::tempdir().unwrap());
        let pack=crate::pack::LanguagePack::new(crate::pack::Config::new(root.path().into(),data.path().into()),||{});
        assert_eq!(pack.inspect(),Status::Unavailable);
        let snapshot=pack.snapshot();
        assert!(!pack_described(&snapshot));
        assert_eq!(pack_line(&snapshot),"This build has no language model configured.");
    }
}
