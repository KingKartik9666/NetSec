//! Port of `liveView.ts` and the page-level rules of `Live.tsx` (tests: `web/tests/live.test.mjs`).
//! The live view shows what was measured. Research caveat fields stay in the runtime's evidence but are not
//! displayed here (owner, 1 Nov 2026). The model label, the live model's provenance note and XAI method labels are
//! separate fields and are always shown: they never pass through the caveat filter (owner constraint, 3 Nov 2026).
use serde_json::Value;

/// Below this calibrated confidence the top class is not shown as a verdict (owner, 4 Nov 2026). On the dataset's 10 s
/// assessment windows the median confidence is 0.986 and the 0.6% of windows under 0.2 were all wrong; on this PC's own
/// traffic every scored window fell between 0.09 and 0.16, i.e. traffic unlike the training data.
pub const LOW_CONFIDENCE:f64=0.2;

/// `/unverif|untested|provisional|limitation|caveat|experimental|accuracy_verified|not[ _-]?verified|unvalidated/i`
pub fn is_caveat(text:&str)->bool{
    let lower=text.to_lowercase();
    const WORDS:[&str;8]=["unverif","untested","provisional","limitation","caveat","experimental","accuracy_verified","unvalidated"];
    if WORDS.iter().any(|word|lower.contains(word)){return true;}
    lower.match_indices("not").any(|(at,_)|{
        let rest=&lower[at+3..];
        rest.starts_with("verified")||rest.strip_prefix([' ','_','-']).is_some_and(|tail|tail.starts_with("verified"))
    })
}

/// Drops caveat keys and caveat strings, recursively (`plain`).
pub fn plain(value:&Value)->Value{
    match value{
        Value::Array(items)=>Value::Array(items.iter().filter(|item|!item.as_str().is_some_and(is_caveat)).map(plain).collect()),
        Value::Object(map)=>Value::Object(map.iter().filter(|(key,item)|!is_caveat(key)&&!item.as_str().is_some_and(is_caveat))
            .map(|(key,item)|(key.clone(),plain(item))).collect()),
        other=>other.clone(),
    }
}

/// A status text, unless it is caveat wording (`shown`).
pub fn shown(text:Option<&str>)->Option<&str>{text.filter(|t|!t.is_empty()&&!is_caveat(t))}

/// JavaScript truthiness of a JSON value.
pub fn truthy(value:&Value)->bool{
    match value{Value::Null=>false,Value::Bool(b)=>*b,Value::Number(n)=>n.as_f64().is_some_and(|v|v!=0.0&&!v.is_nan()),Value::String(s)=>!s.is_empty(),_=>true}
}
/// `value.key` as a non-empty string (`value.key||…`).
fn text<'a>(value:&'a Value,key:&str)->Option<&'a str>{value.get(key).and_then(Value::as_str).filter(|s|!s.is_empty())}

/// Only the live77 multiclass verdict is rendered. `binary_prediction` is always null for live77 (no binary calibration
/// exists), so it is never read; 1 - p(benign) is not an attack probability.
pub fn live_prediction(status:&Value)->Option<&Value>{status.get("multiclass_prediction").filter(|v|truthy(v))}

/// A verdict the model actually produced for the current window.
pub fn completed(value:Option<&Value>)->bool{
    value.is_some_and(|v|["available","model_executed","model_id","observation_id"].iter().all(|key|v.get(*key).is_some_and(truthy)))
}

/// Chat and plain English bind only to a completed verdict for the current window; the runtime refuses anything else.
pub fn chat_source(value:Option<&Value>)->Option<Value>{
    let value=value.filter(|v|completed(Some(v)))?;
    Some(serde_json::json!({"observation_id":value["observation_id"],"model_id":value["model_id"]}))
}

pub fn score_kind_label(kind:Option<&str>)->String{
    match kind.filter(|k|!k.is_empty()){
        Some("calibrated_probability_after_class_merge")=>"calibrated probability after class merge".into(),
        Some(kind)=>kind.replace('_'," "),
        None=>"model score".into(),
    }
}

/// `Math.round` for the percentages in copy (half rounds up).
fn js_round(value:f64)->f64{(value+0.5).floor()}

#[derive(Debug,Clone,PartialEq,Default)]
pub struct Verdict{pub model:String,pub title:String,pub score:Option<f64>,pub score_kind:Option<String>,pub detail:Option<String>,
    pub provenance:Option<String>,pub raw:Option<String>,pub unfamiliar:bool}

/// The model label and provenance note are copied unfiltered from the SHA-pinned bundle via the runtime.
pub fn verdict(value:&Value)->Verdict{
    let model=text(value,"model_label").or_else(||text(value,"model_id")).unwrap_or("Live model").to_owned();
    let status=value.get("status").and_then(Value::as_str);
    // A window with no traffic from this device is not scored (owner, 4 Nov 2026), so an idle PC shows no false alert.
    if status==Some("no_traffic"){
        return Verdict{model,title:"No traffic in this window".into(),
            detail:Some(text(value,"message").unwrap_or("No packets from this device in this window, so it was not scored.").into()),..Default::default()};
    }
    if !value.get("available").is_some_and(truthy)||!value.get("model_executed").is_some_and(truthy){
        return Verdict{model,title:if status==Some("skipped"){"Skipped"}else{"Unavailable"}.into(),
            detail:Some(text(value,"error").or_else(||text(value,"reason")).unwrap_or("No verdict for this window; no substitute prediction is shown.").into()),..Default::default()};
    }
    let label=text(value,"label");
    let merge=value.get("class_merge").filter(|m|truthy(m));
    let raw=match (merge,text(value,"raw_label")){
        (Some(merge),Some(raw)) if Some(raw)!=label=>Some(format!("Raw model argmax: {raw}; {} was merged into {}.",
            merge["source_class"].as_str().unwrap_or("undefined"),merge["target_class"].as_str().unwrap_or("undefined"))),
        _=>None,
    };
    let score=value.get("score").and_then(Value::as_f64);
    let score_kind=Some(score_kind_label(value.get("score_kind").and_then(Value::as_str)));
    let provenance=text(value,"provenance_note").map(str::to_owned);
    if let Some(score)=score.filter(|s|*s<LOW_CONFIDENCE){
        return Verdict{model,title:"Unfamiliar traffic".into(),unfamiliar:true,score:Some(score),score_kind,provenance,
            detail:Some(format!("The model isn't confident about this window ({}%): the traffic looks unlike its training data, so no attack label is shown.",js_round(score*100.0))),
            ..Default::default()};
    }
    Verdict{model,title:text(value,"display_label").or(label).unwrap_or_default().to_owned(),score,score_kind,provenance,raw,..Default::default()}
}

#[derive(Debug,Clone,PartialEq,Default)]
pub struct Explanations{pub note:Option<String>,pub items:Vec<Value>}

/// Exact TreeSHAP after the merge: a recon_scan verdict carries both classes, shown side by side with the merge note.
pub fn explanations(value:Option<&Value>)->Explanations{
    let Some(value)=value else{return Explanations::default()};
    let Some(explanation)=value.get("explanation").filter(|e|truthy(e)) else{return Explanations::default()};
    match value.get("merged_source_explanation").filter(|s|truthy(s)){
        Some(side)=>Explanations{note:text(explanation,"merge_note").or_else(||text(side,"merge_note")).map(str::to_owned),items:vec![explanation.clone(),side.clone()]},
        None=>Explanations{note:None,items:vec![explanation.clone()]},
    }
}

/// What the verdict card draws, line by line (`LiveVerdict`).
#[derive(Debug,Clone,PartialEq,Default)]
pub struct Card{pub model:String,pub model_id:String,pub title:String,pub detail:Option<String>,pub score:Option<String>,pub score_kind:Option<String>,
    pub raw:Option<String>,pub alternatives:Vec<(String,String)>,pub provenance:Option<String>,pub unfamiliar:bool}

pub fn card(value:&Value)->Card{
    let view=verdict(value);
    let (score,score_kind)=if view.detail.is_some(){(None,None)}else{(Some(super::format::percent(view.score)),view.score_kind.clone())};
    let alternatives=if completed(Some(value))&&!view.unfamiliar{
        value.get("top_classes").and_then(Value::as_array).map(|items|items.iter().map(|item|{
            (text(item,"display_label").or_else(||text(item,"label")).unwrap_or_default().to_owned(),super::format::percent(item.get("score").and_then(Value::as_f64)))
        }).collect()).unwrap_or_default()
    }else{Vec::new()};
    Card{model:view.model,model_id:text(value,"model_id").unwrap_or("live77").into(),title:view.title,detail:view.detail,score,score_kind,
        raw:view.raw,alternatives,provenance:view.provenance,unfamiliar:view.unfamiliar}
}

/// What the explanation panel draws (`LiveExplanations`).
#[derive(Debug,Clone,PartialEq,Default)]
pub struct Panel{pub empty:Option<String>,pub note:Option<String>,pub margins:Vec<(String,String)>,pub items:Vec<Value>}

pub fn panel(value:Option<&Value>)->Panel{
    let Explanations{note,items}=explanations(value);
    if items.is_empty(){
        let empty=value.and_then(|v|text(v,"explanation_error")).unwrap_or("A completed measured window with supported explanation is required.");
        return Panel{empty:Some(empty.into()),..Default::default()};
    }
    if items.len()==1{return Panel{items,..Default::default()};}
    let margins=value.and_then(|v|v.get("merge_margins")).filter(|m|truthy(m)).map(|margins|{
        let mut rows:Vec<(String,String)>=items.iter().map(|item|{
            let target=text(item,"target_label").unwrap_or_default();
            (format!("{} margin",item.get("target_label").and_then(Value::as_str).unwrap_or("undefined")),metadata_value(margins.get(target)))
        }).collect();
        rows.push(("Margin units".into(),metadata_value(margins.get("units"))));
        rows
    }).unwrap_or_default();
    Panel{empty:None,note,margins,items}
}

/// `Metadata` cell text: objects as compact JSON, everything else as `String(value ?? 'Unavailable')`.
pub fn metadata_value(value:Option<&Value>)->String{
    match value{
        None|Some(Value::Null)=>"Unavailable".into(),
        Some(Value::String(s))=>s.clone(),
        Some(Value::Bool(b))=>b.to_string(),
        Some(Value::Number(n))=>match (n.as_i64(),n.as_u64(),n.as_f64()){
            (Some(i),_,_)=>i.to_string(),(_,Some(u),_)=>u.to_string(),
            (_,_,Some(f)) if f.is_finite()&&f.fract()==0.0&&f.abs()<1e21=>format!("{f:.0}"),
            _=>n.to_string(),
        },
        Some(other)=>other.to_string(),
    }
}

/// One adapter in the Network adapter list: the id sent to Start and the label shown.
#[derive(Debug,Clone,PartialEq)]
pub struct Adapter{pub id:String,pub label:String}

/// The adapters reply as a list (`Array.isArray(result)?result:result.adapters||result.interfaces||[]`).
pub fn adapters(result:&Value)->Vec<Adapter>{
    let list=if let Some(list)=result.as_array(){Some(list)}else{
        result.get("adapters").filter(|v|truthy(v)).or_else(||result.get("interfaces").filter(|v|truthy(v))).and_then(Value::as_array)
    };
    list.map(|items|items.iter().map(|item|{
        let id=text(item,"id").or_else(||text(item,"adapter_id")).or_else(||text(item,"name")).unwrap_or_default().to_owned();
        Adapter{label:text(item,"label").or_else(||text(item,"name")).unwrap_or(&id).to_owned(),id}
    }).collect()).unwrap_or_default()
}

/// The adapter selected when the list arrives: the first one, or none.
pub fn default_adapter(list:&[Adapter])->String{list.first().map(|a|a.id.clone()).unwrap_or_default()}

/// The observation modes the runtime accepts at Start (`<select id="live-mode">`).
#[derive(Clone,Copy,PartialEq,Eq,Debug,Default)]
pub enum Mode{#[default]Connections,Packets}
impl Mode{
    pub const ALL:[Mode;2]=[Mode::Connections,Mode::Packets];
    /// The `mode` sent to Start.
    pub fn id(self)->&'static str{match self{Mode::Connections=>"connections",Mode::Packets=>"packets"}}
    pub fn label(self)->&'static str{match self{Mode::Connections=>"Connections & traffic",Mode::Packets=>"Packet headers, requires Npcap"}}
}

/// Npcap's download page, as linked by the legacy Flask workspace (`templates/index.html`, `#packet-setup`); it is
/// on `platform::EXTERNAL`.
pub const NPCAP_DOWNLOAD:&str="https://npcap.com/#download";

/// The packet-capture setup panel. React's `Live.tsx` has none (its only Npcap copy is the mode option and the
/// availability line); the copy and the npcap.com link come from the legacy Flask workspace's `#packet-setup` panel
/// (`templates/index.html`, `static/app.js`).
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct PacketSetup{pub title:&'static str,pub message:String,pub npcap_link:bool}

/// The runtime's `packet_capture_status` when Npcap is not installed (`CaptureCapability::missing()`).
pub const NPCAP_NOT_INSTALLED:&str="not_installed";

/// Shown for packet mode when the adapters reply says packet capture is unavailable, with the runtime's message.
/// Only a missing Npcap gets the "needs Npcap" title and the npcap.com link; Npcap that is installed but cannot
/// enumerate devices gets a neutral title and the runtime's message alone. `None` when the reply does not say.
pub fn packet_setup(result:&Value,mode:Mode)->Option<PacketSetup>{
    if mode!=Mode::Packets||result.get("packet_capture_available").and_then(Value::as_bool)!=Some(false){return None;}
    // A reply without a status (the legacy shape) is read as the legacy panel read it: Npcap is missing.
    let missing=result.get("packet_capture_status").and_then(Value::as_str).is_none_or(|status|status==NPCAP_NOT_INSTALLED);
    let message=shown(text(result,"packet_capture_message"));
    Some(if missing{
        PacketSetup{title:"Packet capture needs Npcap",npcap_link:true,
            message:message.unwrap_or("Install Npcap to enable packet inspection, then restart the local app.").to_owned()}
    }else{
        PacketSetup{title:"Packet capture unavailable",npcap_link:false,message:message.unwrap_or("Packet capture is not available on this PC.").to_owned()}
    })
}

/// Which observation controls are enabled (the `disabled=` rules of `Live.tsx`).
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Controls{pub adapter:bool,pub mode:bool,pub start:bool,pub stop:bool}

/// `busy` is a Start or Stop in flight; `failed` is the runtime-failed state.
pub fn controls(status:&Value,adapters:usize,adapter:&str,busy:bool,failed:bool)->Controls{
    let (idle,on)=(!busy&&!failed,running(status));
    Controls{adapter:idle&&!on&&adapters>0,mode:idle&&!on,start:idle&&!on&&!adapter.is_empty(),stop:idle&&on}
}

/// The status shown while a command runs (`setStatus({status:'stopping'|'starting',running:true})`).
pub fn pending_status(start:bool)->Value{serde_json::json!({"status":if start{"starting"}else{"stopping"},"running":true})}

/// `statusGeneration` and `commandPending` of `Live.tsx`: status replies are applied only when no command ran since
/// they were requested, and no status is fetched while a command runs.
#[derive(Debug,Default)]
pub struct Gate{generation:u64,pending:bool}
impl Gate{
    /// The ticket for a status request, or `None` while a command runs.
    pub fn ticket(&self)->Option<u64>{(!self.pending).then_some(self.generation)}
    /// Whether a status reply requested with `ticket` may be shown.
    pub fn accepts(&self,ticket:u64)->bool{!self.pending&&ticket==self.generation}
    /// Starts a command; false (and nothing changes) while another runs.
    pub fn begin(&mut self)->bool{
        if self.pending{return false;}
        self.pending=true;self.generation+=1;true
    }
    pub fn end(&mut self){self.generation+=1;self.pending=false;}
    pub fn pending(&self)->bool{self.pending}
}

/// The intro of "Why this window?".
pub fn intro(selected:Option<&Value>)->&'static str{
    if selected.is_some(){"Explanations, plain English and discussion follow the live model that scored the current measured window."}
    else{"No live verdict yet. In packet-header mode the live model scores each completed 10 s window; explanations, plain English and discussion appear here once it does."}
}

/// The line under "Explainable AI" (`Exact TreeSHAP · <model>`).
pub fn evidence_model(selected:Option<&Value>)->String{
    match selected.filter(|v|completed(Some(v))){Some(value)=>format!("Exact TreeSHAP, {}",verdict(value).model),None=>"No completed live window".into()}
}

/// "Explain this window in English": an executed model and an observation id (`chat_busy` is a pending pin).
pub fn explain_enabled(selected:Option<&Value>,chat_busy:bool,failed:bool)->bool{
    !failed&&!chat_busy&&selected.is_some_and(|v|v.get("model_executed").is_some_and(truthy)&&v.get("observation_id").is_some_and(truthy))
}

/// The discussion button: an observation id is enough to enable it; opening still needs `chat_source`.
pub fn discuss_enabled(selected:Option<&Value>,chat_busy:bool,failed:bool)->bool{
    !failed&&!chat_busy&&selected.is_some_and(|v|v.get("observation_id").is_some_and(truthy))
}

pub fn discuss_label(opening:bool,open:bool)->&'static str{
    if opening{"Pinning window…"}else if open{"Discuss the current window"}else{"Discuss this window"}
}

fn session(status:&Value)->Option<&str>{text(status,"status").or_else(||text(status,"state"))}

/// A session is running, starting or stopping.
pub fn running(status:&Value)->bool{
    status.get("running")==Some(&Value::Bool(true))||session(status).is_some_and(|s|["running","starting","stopping"].contains(&s))
}

/// The state tag in sentence case ("Not started", "Running").
pub fn state_label(status:&Value)->String{
    let raw=session(status).unwrap_or("not started").replace('_'," ");
    let mut chars=raw.chars();
    chars.next().map(|first|first.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

pub fn message(status:&Value)->String{
    shown(text(status,"message")).or_else(||shown(text(status,"reason"))).unwrap_or(if running(status){"Inspect current measured observations below."}else{"Monitoring is off."}).to_owned()
}

pub fn availability(status:&Value)->String{
    shown(text(status,"capability_reason")).or_else(||shown(text(status,"reason")))
        .unwrap_or("The runtime checks adapter, permissions and compatible models at Start. Packet capture requires Npcap.").to_owned()
}

/// The first 20 measured observation values, caveats removed; `None` when nothing was measured.
pub fn observation_rows(status:&Value)->Option<Vec<(String,String)>>{
    let source=["observation","observations","snapshot","stats"].iter().filter_map(|key|status.get(*key)).find(|v|truthy(v))?;
    match plain(source){
        Value::Object(map)=>Some(map.iter().take(20).map(|(key,value)|(key.clone(),metadata_value(Some(value)))).collect()),
        Value::Array(items)=>Some(items.iter().take(20).enumerate().map(|(i,value)|(i.to_string(),metadata_value(Some(value)))).collect()),
        _=>None,
    }
}

/// "Native observation & capability details": the status without the prediction slots, caveats removed.
pub fn details(status:&Value)->Value{
    let mut value=status.clone();
    if let Some(map)=value.as_object_mut(){map.remove("multiclass_prediction");map.remove("binary_prediction");}
    plain(&value)
}

#[cfg(test)]
pub(crate) mod tests{
    use super::*;
    use serde_json::json;
    use std::path::{Path,PathBuf};

    /// Finds `relative` under an ancestor of this crate, as `crates/...` (under `rust/netsec`) or `rust/...` (under the
    /// project root), also below `rust/netsec` of each ancestor (a copy elsewhere).
    pub(crate) fn find(relative:&str)->PathBuf{
        let manifest=Path::new(env!("CARGO_MANIFEST_DIR"));
        manifest.ancestors().flat_map(|dir|[dir.join(relative),dir.join("rust/netsec").join(relative)])
            .find(|path|path.is_file()).unwrap_or_else(||panic!("{relative} not found above {}",manifest.display()))
    }
    fn load(relative:&str)->Value{serde_json::from_slice(&std::fs::read(find(relative)).unwrap()).unwrap()}
    /// The live-page UI-contract fixture (moved here from the React renderer's tests when 0.7 removed it).
    fn fixture()->Value{load("crates/desktop/src/logic/testdata/live77_status.json")}
    fn bundle()->Value{
        let manifest=Path::new(env!("CARGO_MANIFEST_DIR"));
        let path=manifest.ancestors().map(|dir|dir.join("artifacts/application/live_models_v1/live77_xgboost/bundle.json")).find(|p|p.is_file()).expect("live77 bundle.json");
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }
    fn merged(base:&Value,patch:Value)->Value{
        let mut out=base.clone();
        for (key,value) in patch.as_object().unwrap(){
            if value.is_null(){out.as_object_mut().unwrap().remove(key);}else{out[key]=value.clone();}
        }
        out
    }

    #[test]fn fixture_uses_the_sha_pinned_bundle_label_provenance_and_runtime_field_names(){
        let (fixture,bundle)=(fixture(),bundle());let prediction=&fixture["scored_recon_scan"]["multiclass_prediction"];
        assert_eq!(prediction["model_label"],bundle["label"]);
        assert_eq!(prediction["provenance_note"],bundle["provenance_note"]);
        assert_eq!(prediction["score_kind"],bundle["output"]["score_kind"]);
        let runtime:String=["crates/runtime/src/live/models.rs","crates/runtime/src/live.rs"].iter().map(|file|std::fs::read_to_string(find(file)).unwrap()).collect::<Vec<_>>().join("\n");
        for key in ["model_label","provenance_note","score_kind","raw_label","class_merge","merged_source_explanation","merge_margins","merge_note","observation_id","binary_prediction","multiclass_prediction"]{
            assert!(runtime.contains(&format!("\"{key}\"")),"{key}");
        }
    }

    #[test]fn only_the_live77_multiclass_verdict_is_read_and_a_null_binary_slot_is_tolerated(){
        let fixture=fixture();
        assert_eq!(live_prediction(&fixture["scored_recon_scan"]).unwrap()["model_id"],"live77_xgboost");
        assert_eq!(live_prediction(&fixture["stopped"]),None);
        assert_eq!(live_prediction(&json!({})),None);
        // Even a stray binary value is never rendered: no live77 binary calibration exists.
        assert_eq!(live_prediction(&json!({"binary_prediction":{"model_id":"live_binary_xgboost","label":"suspicious"}})),None);
    }

    #[test]fn the_provenance_note_and_model_label_survive_the_caveat_filter_and_are_exempt_from_it(){
        let (fixture,bundle)=(fixture(),bundle());let scored=&fixture["scored_recon_scan"]["multiclass_prediction"];
        let kind=score_kind_label(bundle["output"]["score_kind"].as_str());
        for text in [bundle["label"].as_str().unwrap(),bundle["provenance_note"].as_str().unwrap(),kind.as_str(),scored["explanation"]["merge_note"].as_str().unwrap()]{
            assert!(!is_caveat(text),"{text}");
        }
        assert_eq!(plain(&json!({"provenance_note":bundle["provenance_note"]})),json!({"provenance_note":bundle["provenance_note"]}));
        // The note is copied from the prediction, never through `shown`, so even caveat wording would stay visible.
        let caveated="dataset-trained, live accuracy unverified";
        assert_eq!(shown(Some(caveated)),None);
        assert_eq!(verdict(&merged(scored,json!({"provenance_note":caveated}))).provenance.as_deref(),Some(caveated));
    }

    #[test]fn a_completed_verdict_shows_model_label_calibrated_after_merge_score_kind_and_the_merge(){
        let (fixture,bundle)=(fixture(),bundle());let scored=&fixture["scored_recon_scan"]["multiclass_prediction"];
        assert_eq!(verdict(scored),Verdict{model:bundle["label"].as_str().unwrap().into(),title:"recon_scan".into(),score:Some(0.8125),
            score_kind:Some("calibrated probability after class merge".into()),provenance:bundle["provenance_note"].as_str().map(Into::into),
            raw:Some("Raw model argmax: recon_ping-sweep; recon_ping-sweep was merged into recon_scan.".into()),detail:None,unfamiliar:false});
        assert_eq!(verdict(&merged(scored,json!({"raw_label":"recon_scan"}))).raw,None);
        assert_eq!(score_kind_label(None),"model score");
        assert_eq!(chat_source(Some(scored)),Some(json!({"observation_id":"w-0001","model_id":"live77_xgboost"})));
    }

    #[test]fn a_skipped_window_has_no_verdict_no_score_and_no_chat_binding(){
        let fixture=fixture();let skipped=&fixture["skipped"]["multiclass_prediction"];
        let value=verdict(skipped);
        assert_eq!(value.title,"Skipped");
        assert!(value.detail.as_deref().unwrap().contains("Capture loss"));
        assert_eq!(value.score,None);
        assert_eq!(value.provenance,None);
        assert_eq!(chat_source(Some(skipped)),None);
        assert_eq!(verdict(&json!({"available":false,"model_executed":false,"error":"bundle missing"})).title,"Unavailable");
        assert_eq!(chat_source(None),None);
    }

    #[test]fn a_recon_scan_verdict_explains_recon_scan_and_recon_ping_sweep_side_by_side_with_the_merge_note(){
        let fixture=fixture();let scored=&fixture["scored_recon_scan"]["multiclass_prediction"];
        let value=explanations(Some(scored));
        let pairs:Vec<(&str,&str)>=value.items.iter().map(|item|(item["method"].as_str().unwrap(),item["target_label"].as_str().unwrap())).collect();
        assert_eq!(pairs,[("exact_tree_shap","recon_scan"),("exact_tree_shap","recon_ping-sweep")]);
        assert!(value.note.as_deref().unwrap().contains("merged into recon_scan"));
        let mut single=scored.clone();single.as_object_mut().unwrap().remove("merged_source_explanation");single.as_object_mut().unwrap().remove("merge_margins");
        let mut explanation=single["explanation"].clone();explanation["target_label"]=json!("benign");explanation.as_object_mut().unwrap().remove("merge_note");
        let other=explanations(Some(&merged(&single,json!({"label":"benign","explanation":explanation}))));
        assert_eq!((other.note,other.items.len()),(None,1));
        assert!(explanations(Some(&fixture["skipped"]["multiclass_prediction"])).items.is_empty());
    }

    /// `LiveVerdict` and `LiveExplanations` render tests: the page draws exactly these strings.
    #[test]fn the_live_page_renders_the_live77_verdict_with_its_label_provenance_note_and_both_shap_targets(){
        let (fixture,bundle)=(fixture(),bundle());let scored=&fixture["scored_recon_scan"]["multiclass_prediction"];
        let view=card(scored);
        let text=card_text(&view);
        for expected in [bundle["label"].as_str().unwrap(),bundle["provenance_note"].as_str().unwrap(),"recon_scan","81.25%","calibrated probability after class merge","Raw model argmax: recon_ping-sweep"]{
            assert!(text.contains(expected),"{expected} missing from: {text}");
        }
        let lower=text.to_lowercase();assert!(!lower.contains("attack probability")&&!lower.contains("experimental packet-only"),"{text}");
        // The third score is the exact tie 3.125%: React's toFixed shows 3.13%, the shared `format::percent` decides it.
        assert_eq!(view.alternatives,[("recon_scan".to_string(),"81.25%".to_string()),("benign".into(),"6.25%".into()),("ddos_icmp-flood".into(),super::super::format::percent(Some(0.03125)))]);
        let xai=panel(Some(scored));
        assert_eq!(xai.note.as_deref(),scored["explanation"]["merge_note"].as_str());
        assert_eq!(xai.items.iter().filter(|item|item["method"]=="exact_tree_shap").count(),2);
        let margins:String=xai.margins.iter().map(|(k,v)|format!("{k} {v} ")).collect();
        for target in ["recon_scan margin 1.25","recon_ping-sweep margin 1.5","Margin units raw class margin, not probability"]{assert!(margins.contains(target),"{target} in {margins}");}
        let skip=card_text(&card(&fixture["skipped"]["multiclass_prediction"]));
        assert!(skip.contains("Skipped")&&skip.contains("Capture loss"),"{skip}");
        assert!(!skip.contains('%'),"{skip}");
        let empty=panel(Some(&fixture["skipped"]["multiclass_prediction"]));
        assert!(empty.empty.as_deref().unwrap().contains("completed measured window"));
        assert!(empty.items.is_empty());
        assert_eq!(panel(None).empty.as_deref(),Some("A completed measured window with supported explanation is required."));
        assert_eq!(panel(Some(&json!({"explanation_error":"No explanation for this window"}))).empty.as_deref(),Some("No explanation for this window"));
        let one=panel(Some(&merged(scored,json!({"merged_source_explanation":null}))));
        assert_eq!((one.items.len(),one.note,one.margins.len()),(1,None,0));
    }

    #[test]fn the_caveat_pattern_matches_like_the_regex(){
        for text in ["UNVERIFIED","untested","Provisional formula","limitations","a caveat","Experimental packet-only","accuracy_verified","not verified","not_verified","not-verified","notverified","Unvalidated"]{
            assert!(is_caveat(text),"{text}");
        }
        for text in ["verified","not yet validated","nothing verified","validated","Live XGBoost (77-class, 10 s windows)"]{assert!(!is_caveat(text),"{text}");}
        assert_eq!(plain(&json!({"limitations":["x"],"note":"experimental","keep":["ok","untested path",{"caveat":1,"n":2}],"n":1})),json!({"keep":["ok",{"n":2}],"n":1}));
        assert_eq!(shown(Some("")),None);assert_eq!(shown(None),None);assert_eq!(shown(Some("Monitoring is off")),Some("Monitoring is off"));
    }

    #[test]fn the_session_state_message_and_availability_follow_live_tsx(){
        let fixture=fixture();
        assert!(running(&fixture["scored_recon_scan"]));assert!(!running(&fixture["stopped"]));
        assert!(running(&json!({"status":"stopping"})));assert!(running(&json!({"state":"starting"})));assert!(!running(&json!({})));
        assert_eq!(state_label(&json!({})),"Not started");assert_eq!(state_label(&fixture["stopped"]),"Stopped");assert_eq!(state_label(&json!({"state":"running"})),"Running");
        assert_eq!(message(&json!({})),"Monitoring is off.");
        assert_eq!(message(&fixture["scored_recon_scan"]),"Inspect current measured observations below.");
        assert_eq!(message(&json!({"message":"Experimental window","reason":"Stop this session"})),"Stop this session");
        assert_eq!(availability(&json!({})),"The runtime checks adapter, permissions and compatible models at Start. Packet capture requires Npcap.");
        assert_eq!(availability(&json!({"capability_reason":"Adapter is down"})),"Adapter is down");
    }

    #[test]fn adapters_accept_the_list_or_the_runtime_object(){
        let runtime=json!({"adapters":[{"name":"Wi-Fi","id":"{A1}","addresses":["10.0.0.2"]},{"adapter_id":"eth","label":"Ethernet"}],"packet_capture_available":false,
            "packet_capture_message":"Install Npcap and restart the app for packet inspection. Windows may require running the app as Administrator."});
        assert_eq!(adapters(&runtime),[Adapter{id:"{A1}".into(),label:"Wi-Fi".into()},Adapter{id:"eth".into(),label:"Ethernet".into()}]);
        assert_eq!(adapters(&json!([{"name":"Wi-Fi"}])),[Adapter{id:"Wi-Fi".into(),label:"Wi-Fi".into()}]);
        assert_eq!(adapters(&json!({"interfaces":[{"id":"x","name":"X"}]})).len(),1);
        assert!(adapters(&json!({})).is_empty());
        // React selects the first adapter (`values[0]?.id||values[0]?.adapter_id||values[0]?.name||''`).
        assert_eq!(default_adapter(&adapters(&runtime)),"{A1}");
        assert_eq!(default_adapter(&[]),"");
    }

    #[test]fn the_npcap_setup_panel_shows_only_for_packet_mode_when_capture_is_unavailable(){
        let missing=json!({"packet_capture_available":false,"packet_capture_status":"not_installed",
            "packet_capture_message":"Install Npcap and restart the app for packet inspection. Windows may require running the app as Administrator."});
        assert_eq!(packet_setup(&missing,Mode::Connections),None);
        let setup=packet_setup(&missing,Mode::Packets).unwrap();
        assert_eq!((setup.title,setup.npcap_link),("Packet capture needs Npcap",true));
        assert!(setup.message.starts_with("Install Npcap and restart"));
        // The legacy reply shape without a status reads as a missing Npcap, with the legacy fallback message.
        assert_eq!(packet_setup(&json!({"packet_capture_available":false}),Mode::Packets),Some(PacketSetup{title:"Packet capture needs Npcap",npcap_link:true,
            message:"Install Npcap to enable packet inspection, then restart the local app.".into()}));
        assert_eq!(packet_setup(&json!({"packet_capture_available":true,"packet_capture_status":"available_enumeration_only"}),Mode::Packets),None);
        // An adapters reply that does not say (or failed) shows no panel.
        assert_eq!(packet_setup(&json!({}),Mode::Packets),None);
        assert!(crate::platform::external_allowed(NPCAP_DOWNLOAD));
    }

    /// Npcap installed but unable to enumerate devices (`windows_adapter::npcap`) is not "needs Npcap": no npcap.com
    /// link, a neutral title and the runtime's own message.
    #[test]fn installed_npcap_that_cannot_enumerate_devices_shows_the_runtime_message_without_the_npcap_link(){
        let broken=json!({"packet_capture_available":false,"packet_capture_status":"unavailable",
            "packet_capture_message":"Npcap is installed but could not enumerate capture devices. Check driver and permissions."});
        assert_eq!(packet_setup(&broken,Mode::Packets),Some(PacketSetup{title:"Packet capture unavailable",npcap_link:false,
            message:"Npcap is installed but could not enumerate capture devices. Check driver and permissions.".into()}));
        assert_eq!(packet_setup(&json!({"packet_capture_available":false,"packet_capture_status":"unavailable"}),Mode::Packets).map(|s|s.message).as_deref(),
            Some("Packet capture is not available on this PC."));
        // The runtime's missing status is the constant this page keys on.
        let capture=std::fs::read_to_string(find("rust/spikes/capture/src/lib.rs")).unwrap();
        assert!(capture.contains(&format!("status: \"{NPCAP_NOT_INSTALLED}\".into()")),"the capture crate's missing status changed");
    }

    #[test]fn the_mode_choices_keep_the_runtime_ids_and_react_labels(){
        assert_eq!(Mode::default(),Mode::Connections);
        assert_eq!(Mode::ALL.map(Mode::id),["connections","packets"]);
        assert_eq!(Mode::ALL.map(Mode::label),["Connections & traffic","Packet headers, requires Npcap"]);
    }

    #[test]fn the_controls_follow_the_disabled_rules_of_live_tsx(){
        let (off,on)=(json!({}),json!({"status":"running"}));
        // Nothing running and an adapter chosen: choose and Start; Stop is off.
        assert_eq!(controls(&off,1,"{A1}",false,false),Controls{adapter:true,mode:true,start:true,stop:false});
        // No adapters: the adapter list and Start are off; the mode stays choosable.
        assert_eq!(controls(&off,0,"",false,false),Controls{adapter:false,mode:true,start:false,stop:false});
        // Running: only Stop.
        assert_eq!(controls(&on,1,"{A1}",false,false),Controls{adapter:false,mode:false,start:false,stop:true});
        // A command in flight, or a failed runtime, disables everything.
        assert_eq!(controls(&on,1,"{A1}",true,false),Controls{adapter:false,mode:false,start:false,stop:false});
        assert_eq!(controls(&off,1,"{A1}",false,true),Controls{adapter:false,mode:false,start:false,stop:false});
    }

    /// `statusGeneration` and `commandPending`: a status reply requested before or during a command is dropped.
    #[test]fn a_command_drops_status_replies_requested_before_it_and_shows_its_pending_state(){
        let mut gate=Gate::default();
        let before=gate.ticket().expect("idle gate polls");
        assert!(gate.accepts(before));
        assert!(gate.begin());
        assert!(!gate.begin(),"a second command waits for the first");
        assert!(gate.pending());
        assert_eq!(gate.ticket(),None,"no status is fetched while a command runs");
        assert!(!gate.accepts(before),"a reply requested before the command is stale");
        gate.end();
        assert!(!gate.pending());
        assert!(!gate.accepts(before),"still stale after the command");
        let after=gate.ticket().unwrap();
        assert!(gate.accepts(after));
        assert_eq!(pending_status(true),json!({"status":"starting","running":true}));
        assert_eq!(pending_status(false),json!({"status":"stopping","running":true}));
        assert!(running(&pending_status(false))&&running(&pending_status(true)));
    }

    #[test]fn the_explanation_copy_and_plain_english_buttons_follow_the_selected_window(){
        let fixture=fixture();let scored=&fixture["scored_recon_scan"]["multiclass_prediction"];let skipped=&fixture["skipped"]["multiclass_prediction"];
        assert_eq!(intro(Some(scored)),"Explanations, plain English and discussion follow the live model that scored the current measured window.");
        assert!(intro(Some(skipped)).starts_with("Explanations, plain English"));
        assert_eq!(intro(None),"No live verdict yet. In packet-header mode the live model scores each completed 10 s window; explanations, plain English and discussion appear here once it does.");
        assert_eq!(evidence_model(Some(scored)),"Exact TreeSHAP, Live XGBoost (77-class, 10 s windows)");
        assert_eq!(evidence_model(Some(skipped)),"No completed live window");
        assert_eq!(evidence_model(None),"No completed live window");
        // "Explain this window in English" needs an executed model and an observation id.
        assert!(explain_enabled(Some(scored),false,false));
        assert!(!explain_enabled(Some(scored),true,false));
        assert!(!explain_enabled(Some(scored),false,true));
        assert!(!explain_enabled(Some(skipped),false,false));
        assert!(!explain_enabled(None,false,false));
        // The discussion button needs only an observation id; without a completed verdict `chat_source` is None, so opening does nothing.
        assert!(discuss_enabled(Some(skipped),false,false));
        assert_eq!(chat_source(Some(skipped)),None);
        assert!(!discuss_enabled(Some(scored),true,false));
        assert!(!discuss_enabled(Some(scored),false,true));
        assert!(!discuss_enabled(None,false,false));
        assert_eq!(discuss_label(true,true),"Pinning window…");
        assert_eq!(discuss_label(false,true),"Discuss the current window");
        assert_eq!(discuss_label(false,false),"Discuss this window");
    }

    #[test]fn observations_and_details_drop_caveats_and_prediction_slots(){
        let fixture=fixture();
        assert_eq!(observation_rows(&fixture["scored_recon_scan"]),Some(vec![("id".to_string(),"w-0001".to_string())]));
        assert_eq!(observation_rows(&fixture["stopped"]),None);
        let rows=observation_rows(&json!({"observation":{"packets":40.0,"rate":0.5,"flags":{"a":1},"missing":null,"live_validation_caveat":"x","note":"untested"}})).unwrap();
        assert_eq!(rows,[("flags".to_string(),"{\"a\":1}".to_string()),("missing".into(),"Unavailable".into()),("packets".into(),"40".into()),("rate".into(),"0.5".into())]);
        let many:serde_json::Map<String,Value>=(0..30).map(|i|(format!("k{i:02}"),json!(i))).collect();
        assert_eq!(observation_rows(&json!({"stats":many})).unwrap().len(),20);
        let details=details(&fixture["scored_recon_scan"]);
        assert!(details.get("multiclass_prediction").is_none()&&details.get("binary_prediction").is_none());
        assert_eq!(details["mode"],"packets");
    }

    fn card_text(card:&Card)->String{
        let mut parts=vec![card.model.clone(),card.model_id.clone(),card.title.clone()];
        parts.extend(card.detail.clone());parts.extend(card.score.clone());parts.extend(card.score_kind.clone());parts.extend(card.raw.clone());
        for (label,score) in &card.alternatives{parts.push(format!("{label} {score}"));}
        parts.extend(card.provenance.clone());
        parts.join(" ")
    }

    #[test]fn a_verdict_below_the_20_percent_confidence_floor_shows_unfamiliar_traffic_not_an_attack_label(){
        let low=verdict(&json!({"available":true,"model_executed":true,"model_id":"live77_xgboost","observation_id":"w","label":"dos_tcp-flood-port-443","score":0.087,"score_kind":"calibrated_probability_after_class_merge"}));
        assert_eq!(low.title,"Unfamiliar traffic");
        assert!(low.unfamiliar);
        assert!(!low.title.contains("dos")&&low.detail.as_deref().unwrap().contains("9%"));
        let high=verdict(&json!({"available":true,"model_executed":true,"model_id":"live77_xgboost","observation_id":"w","label":"benign","score":0.95}));
        assert_eq!(high.title,"benign");
        assert_eq!(verdict(&json!({"status":"no_traffic","available":false,"model_executed":false})).title,"No traffic in this window");
        // The unfamiliar card shows neither the attack label nor the alternatives.
        let low_card=card(&json!({"available":true,"model_executed":true,"model_id":"live77_xgboost","observation_id":"w","label":"dos_tcp-flood-port-443","score":0.087,
            "top_classes":[{"label":"dos_tcp-flood-port-443","score":0.087}]}));
        assert!(low_card.alternatives.is_empty()&&!card_text(&low_card).contains("dos_"),"{low_card:?}");
    }
}
