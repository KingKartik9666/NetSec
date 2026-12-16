//! Rules of the CSV analysis page: port of `state.ts`, the rules inside `useAnalysis.ts`/`useEvidence.ts`, and the
//! text the page derives in `Analysis.tsx`, `Results.tsx`, `Evidence.tsx` and `presentation.tsx`
//! (tests ported from `web/tests/state.test.mjs`, plus the page rules they rely on).
use crate::{logic::format::{number,percent},screens::InputKind};
use netsec_runtime::service::JobRequest;
use serde_json::{Value,json};
use std::{cmp::Ordering,collections::BTreeSet};

/// One observation in schema order; `None` is a missing measurement (never coerced to zero).
pub type FeatureRow=Vec<Option<f64>>;

/// Job and model states after which nothing changes.
pub const TERMINAL_STATES:[&str;4]=["completed","cancelled","failed","incompatible"];
const UNAVAILABLE_STATES:[&str;6]=["unavailable","incompatible","disabled","failed","missing","error"];
pub fn terminal(status:&str)->bool{TERMINAL_STATES.contains(&status)}

/// "Selected models" or "Extensive, all compatible models".
#[derive(Clone,Copy,PartialEq,Eq,Debug,Default)]
pub enum Mode{#[default]Selected,Extensive}
impl Mode{
    /// The `mode` field of a job request.
    pub fn as_str(self)->&'static str{match self{Mode::Selected=>"selected",Mode::Extensive=>"extensive"}}
}

fn feature_count(schema:&Value)->usize{schema["feature_names"].as_array().map_or(0,Vec::len)}

/// Models that can predict on this schema: prediction capability exactly `true`, not in an unavailable state, and the
/// same number of features as the schema.
pub fn eligible_models<'a>(models:&'a [Value],schema:&Value)->Vec<&'a Value>{
    let columns=feature_count(schema);
    models.iter().filter(|m|m["capabilities"]["prediction"]==Value::Bool(true)
        &&!UNAVAILABLE_STATES.contains(&m["status"].as_str().unwrap_or(""))
        &&m["feature_count"].as_u64()==Some(columns as u64)).collect()
}

/// The model ids a run requests: every eligible model in extensive mode, otherwise the eligible ones selected.
pub fn requested_models(models:&[Value],selected:&BTreeSet<String>,mode:Mode,schema:&Value)->Vec<String>{
    eligible_models(models,schema).into_iter().filter_map(|m|m["id"].as_str())
        .filter(|id|mode==Mode::Extensive||selected.contains(*id)).map(str::to_owned).collect()
}

/// The preselected model: `tabm_xgboost_kan`, else `xgboost`, else the first eligible model.
pub fn default_model(eligible:&[&Value])->Option<String>{
    let id=|m:&&Value|m["id"].as_str().map(str::to_owned);
    ["tabm_xgboost_kan","xgboost"].iter().find_map(|want|eligible.iter().find(|m|m["id"].as_str()==Some(want)).and_then(id))
        .or_else(||eligible.first().and_then(id))
}

/// After a catalog change: keep the selected models that are still eligible; when none remain, select the default.
pub fn reconcile_selection(selected:&BTreeSet<String>,eligible:&[&Value])->BTreeSet<String>{
    let mut kept:BTreeSet<String>=selected.iter().filter(|id|eligible.iter().any(|m|m["id"].as_str()==Some(id.as_str()))).cloned().collect();
    if kept.is_empty(){if let Some(id)=default_model(eligible){kept.insert(id);}}
    kept
}

const FINITE:&str="Feature values must be finite numbers or null for missing measurements.";
const BOUNDS:&str="Supply between one and 500 observations.";

/// One row or a list of rows in schema order; numbers or null only, 1 to 500 rows, at least one measured value each.
pub fn validate_rows(value:&Value,columns:usize)->Result<Vec<FeatureRow>,String>{
    // A flat list is one observation (`[]` too, as in JavaScript, where `value[0]` is then undefined).
    let single=value.as_array().is_some_and(|rows|!rows.first().is_some_and(Value::is_array));
    let wrapped;
    let rows=if single{wrapped=vec![value.clone()];&wrapped}else{value.as_array().ok_or(BOUNDS)?};
    if rows.is_empty()||rows.len()>500{return Err(BOUNDS.into());}
    let mut out=Vec::with_capacity(rows.len());
    for row in rows{
        let Some(cells)=row.as_array().filter(|cells|cells.len()==columns) else{
            return Err(format!("Each observation requires exactly {columns} values in schema order."));
        };
        let mut parsed=Vec::with_capacity(columns);
        for cell in cells{
            match cell{
                Value::Null=>parsed.push(None),
                Value::Number(n)=>parsed.push(Some(n.as_f64().filter(|v|v.is_finite()).ok_or(FINITE)?)),
                _=>return Err(FINITE.into()),
            }
        }
        if parsed.iter().all(Option::is_none){return Err("An observation needs at least one measured value.".into());}
        out.push(parsed);
    }
    Ok(out)
}

/// `validateRows(JSON.parse(text))`. JavaScript reads `1e999` as Infinity and then rejects it as not finite;
/// serde_json refuses it while parsing, so that case gets the same message.
pub fn parse_rows(text:&str,columns:usize)->Result<Vec<FeatureRow>,String>{
    match serde_json::from_str::<Value>(text){
        Ok(value)=>validate_rows(&value,columns),
        Err(error) if error.to_string().starts_with("number out of range")=>Err(FINITE.into()),
        Err(error)=>Err(error.to_string()),
    }
}

/// How many completed models predicted each category for one observation (descriptive only).
#[derive(Clone,PartialEq,Debug,Default)]
pub struct Agreement{pub total:usize,pub leading_count:usize,pub labels:Vec<(String,usize)>,pub ties:bool}

pub fn agreement(models:&[Value],row_index:usize)->Agreement{
    let mut counts:Vec<(String,usize)>=Vec::new();
    for model in models.iter().filter(|m|m["status"]=="completed"){
        if let Some(label)=model["predictions"][row_index]["label"].as_str(){
            match counts.iter_mut().find(|(l,_)|l==label){Some((_,n))=>*n+=1,None=>counts.push((label.to_owned(),1))}
        }
    }
    counts.sort_by(|a,b|b.1.cmp(&a.1).then_with(||locale_compare(&a.0,&b.0)));
    Agreement{total:counts.iter().map(|(_,n)|n).sum(),leading_count:counts.first().map_or(0,|(_,n)|*n),
        ties:counts.len()>1&&counts[0].1==counts[1].1,labels:counts}
}

pub fn agreement_note(tally:&Agreement)->String{
    if tally.total==0{return "Completed model predictions will appear independently.".into();}
    format!("{} of {} completed models share {} leading category. {} distinct categories predicted. Agreement is descriptive; it is not confidence or ground truth.",
        tally.leading_count,tally.total,if tally.ties{"a joint"}else{"the"},tally.labels.len())
}

/// What a prediction's score is (never "confidence" for a vote-correctness estimate).
pub fn score_label(kind:Option<&str>)->String{
    let Some(kind)=kind.filter(|k|!k.is_empty()) else{return "model score".into()};
    match kind{
        "class_probability"=>"class probability","calibrated_probability"=>"calibrated class probability",
        "uncalibrated_probability"=>"uncalibrated model probability",
        "correctness_confidence"|"calibrated_correctness"|"vote_correctness"=>"estimated vote correctness",
        "hard_vote"=>"class vote","uncalibrated"=>"uncalibrated model score",
        other=>return other.replace('_'," "),
    }.into()
}

/// The `limit` strongest finite signed contributions, by absolute size, ties by feature name. The evidence itself is
/// not reordered.
pub fn ranked_features(features:&[Value],limit:usize)->Vec<&Value>{
    let mut ranked:Vec<(&Value,f64)>=features.iter().filter_map(|v|match &v["contribution"]{
        Value::Number(n)=>n.as_f64().filter(|c|c.is_finite()).map(|c|(v,c)),_=>None}).collect();
    ranked.sort_by(|(a,x),(b,y)|y.abs().total_cmp(&x.abs())
        .then_with(||locale_compare(a["feature"].as_str().unwrap_or(""),b["feature"].as_str().unwrap_or(""))));
    ranked.into_iter().take(limit).map(|(v,_)|v).collect()
}

/// `String.prototype.localeCompare` for the ASCII category and feature names NetSec uses: letters compare without
/// case first (punctuation before digits before letters), then lowercase before uppercase.
pub fn locale_compare(a:&str,b:&str)->Ordering{
    fn key(c:char)->(u8,char){(if c.is_alphabetic(){2}else if c.is_numeric(){1}else{0},c.to_lowercase().next().unwrap_or(c))}
    a.chars().map(key).cmp(b.chars().map(key))
        .then_with(||a.chars().map(char::is_uppercase).cmp(b.chars().map(char::is_uppercase)))
        .then_with(||a.cmp(b))
}

/// Invalidates replies when the input or evidence binding changes. Each background call keeps the ticket it was
/// started with; a reply whose ticket is no longer current is dropped. (The React version also aborted its fetches;
/// here the stale call finishes on the worker pool and its result is ignored.)
#[derive(Debug,Default)]
pub struct Generation{value:u64}
impl Generation{
    pub fn value(&self)->u64{self.value}
    pub fn current(&self,ticket:u64)->bool{ticket==self.value}
    pub fn invalidate(&mut self){self.value+=1;}
}

// ---- Page rules (useAnalysis.ts, useEvidence.ts) ----

/// JavaScript truthiness of a JSON value (`||`, `&&` and `?:` in the React sources).
pub fn truthy(value:&Value)->bool{
    match value{Value::Null=>false,Value::Bool(b)=>*b,Value::Number(n)=>n.as_f64().is_some_and(|v|v!=0.0&&!v.is_nan()),Value::String(s)=>!s.is_empty(),_=>true}
}
/// `a || b` for two JSON values.
fn either<'a>(a:&'a Value,b:&'a Value)->&'a Value{if truthy(a){a}else{b}}
/// A value inside a template literal: strings as they are, numbers as `String(number)`, objects as JSON.
fn text(value:&Value)->String{if value.is_null(){"Unavailable".into()}else{metadata_value(value)}}

/// Models of `job` whose prediction for `row` is available.
pub fn completed_models(job:&Value,row:usize)->Vec<&Value>{
    job["models"].as_array().into_iter().flatten().filter(|m|m["status"]=="completed"&&truthy(&m["predictions"][row])).collect()
}

/// `publish(job)`: the observation stays selected when it exists in the job (else the first); the inspected model stays
/// when it completed that observation, else the first completed model, else none.
pub fn focus_after_publish(job:&Value,row_index:usize,evidence_model:&str)->(usize,String){
    let row=if row_index<row_count(job){row_index}else{0};
    let completed=completed_models(job,row);
    let model=if completed.iter().any(|m|m["model_id"].as_str()==Some(evidence_model)){evidence_model.to_owned()}
        else{completed.first().and_then(|m|m["model_id"].as_str()).unwrap_or("").to_owned()};
    (row,model)
}

/// A job that has not reached a terminal state.
pub fn active(job:Option<&Value>)->bool{job.is_some_and(|j|!terminal(j["status"].as_str().unwrap_or("")))}
/// The job to cancel when the input is detached (input change or leaving the page): only an active one.
pub fn detach(job:Option<&Value>)->Option<String>{
    job.filter(|j|active(Some(j))).and_then(|j|j["id"].as_str()).filter(|id|!id.is_empty()).map(str::to_owned)
}
/// `input.row_count || 1`.
pub fn row_count(job:&Value)->usize{job["input"]["row_count"].as_u64().filter(|n|*n>0).map_or(1,|n|n as usize)}
pub fn progress_fraction(job:&Value)->f32{
    let completed=job["progress"]["completed"].as_f64().unwrap_or(0.0);let total=job["progress"]["total"].as_f64().unwrap_or(0.0).max(1.0);
    (completed/total).clamp(0.0,1.0) as f32
}
/// `publish` refuses a reply without an id or a model list.
pub fn check_job(job:&Value)->Result<(),String>{
    if !truthy(&job["id"])||!job["models"].is_array(){return Err("The runtime returned an incomplete analysis job.".into());}
    Ok(())
}
pub fn check_explanation(explanation:&Value)->Result<(),String>{
    if truthy(&explanation["method"]){Ok(())}else{Err("The explanation returned no method evidence.".into())}
}

/// One analysis input; exactly one goes into a job request.
#[derive(Clone,PartialEq,Debug)]
pub enum Input{Sample(String),Csv(String),Rows(Vec<FeatureRow>)}

/// A sample id as the page stores it.
pub fn sample_id(sample:&Value)->String{match &sample["id"]{Value::String(s)=>s.clone(),Value::Null=>String::new(),other=>metadata_value(other)}}

/// `run()`'s checks, in React's order: the chosen input first, then at least one model.
#[allow(clippy::too_many_arguments)]
pub fn prepare_input(kind:InputKind,sample:&str,samples:&Value,csv:&str,csv_loading:bool,rows_text:&str,columns:usize,ids:&[String])->Result<Input,String>{
    let input=match kind{
        InputKind::Sample=>{
            if !samples["samples"].as_array().into_iter().flatten().any(|s|sample_id(s)==sample){return Err("Choose an available validation sample.".into());}
            Input::Sample(sample.to_owned())
        }
        InputKind::Csv=>{if csv.is_empty()||csv_loading{return Err("Choose a prepared CSV first.".into());}Input::Csv(csv.to_owned())}
        InputKind::Rows=>Input::Rows(parse_rows(rows_text,columns)?),
    };
    if ids.is_empty(){return Err("Choose at least one available compatible model.".into());}
    Ok(input)
}
/// `{schema, ...input}`, kept for the export.
pub fn input_snapshot(schema:&Value,input:&Input)->Value{
    match input{
        Input::Sample(id)=>json!({"schema":schema,"sample_id":id}),
        Input::Csv(csv)=>json!({"schema":schema,"csv":csv}),
        Input::Rows(rows)=>json!({"schema":schema,"rows":rows}),
    }
}
pub fn job_request(model_ids:Vec<String>,mode:Mode,input:Input)->JobRequest{
    let mut request=JobRequest{model_ids,mode:mode.as_str().into(),..Default::default()};
    match input{Input::Sample(id)=>request.sample_id=Some(id),Input::Csv(csv)=>request.csv=Some(csv),Input::Rows(rows)=>request.rows=Some(rows)}
    request
}

pub fn run_label(starting:bool,mode:Mode)->&'static str{
    if starting{"Starting…"}else if mode==Mode::Extensive{"Run extensive analysis"}else{"Run selected models"}
}
pub fn chat_button_label(opening:bool,open:bool)->&'static str{
    if opening{"Pinning evidence…"}else if open{"Discuss the current selection"}else{"Discuss this evidence"}
}
pub fn selection_note(count:usize)->String{format!("{count} compatible model(s) selected.")}
pub fn schema_summary(columns:usize)->String{format!("{columns} prepared measurements, 500 rows maximum")}

/// The prediction the evidence panel explains: job, completed model and observation.
#[derive(Clone,PartialEq,Eq,Debug)]
pub struct Binding{pub job_id:String,pub model_id:String,pub row_index:usize}
/// `{...binding, kind:'xai', result}` for the export.
pub fn evidence_record(binding:&Binding,explanation:&Value)->Value{
    json!({"job_id":binding.job_id,"model_id":binding.model_id,"row_index":binding.row_index,"kind":"xai","result":explanation})
}

/// A binding exists only when the inspected model completed the inspected observation.
pub fn binding(job:Option<&Value>,row_index:usize,evidence_model:&str)->Option<Binding>{
    let job=job?;
    if evidence_model.is_empty()||!completed_models(job,row_index).iter().any(|m|m["model_id"].as_str()==Some(evidence_model)){return None;}
    Some(Binding{job_id:job["id"].as_str().unwrap_or("").to_owned(),model_id:evidence_model.to_owned(),row_index})
}

/// The evidence identity: a new key drops the explanation on screen and any reply still on its way.
pub fn evidence_key(binding:Option<&Binding>,method:&str)->String{
    binding.map_or(String::new(),|b|format!("{}:{}:{}:{method}",b.job_id,b.model_id,b.row_index))
}

/// The `chat_create` body; `explanation_id` only from an explanation of this binding.
pub fn chat_source(binding:&Binding,explanation:Option<&Value>)->Value{
    let mut source=json!({"job_id":binding.job_id,"model_id":binding.model_id,"row_index":binding.row_index});
    if let Some(e)=explanation{
        let differs=|key:&str,want:Value|!e[key].is_null()&&e[key]!=want;
        let foreign=differs("job_id",json!(binding.job_id))||differs("model_id",json!(binding.model_id))||differs("row_index",json!(binding.row_index));
        if let Some(id)=e["explanation_id"].as_str().filter(|id|!id.is_empty()&&!foreign){source["explanation_id"]=json!(id);}
    }
    source
}

/// The largest CSV the page reads (10 MB).
pub const MAX_CSV_BYTES:u64=10*1024*1024;
pub fn check_csv_file(name:&str,size:u64)->Result<(),String>{
    if size>MAX_CSV_BYTES||!name.to_lowercase().ends_with(".csv"){return Err("Choose a UTF-8 .csv file no larger than 10 MB.".into());}
    Ok(())
}
/// Strict UTF-8 (a leading byte-order mark is dropped, as `TextDecoder` does).
pub fn decode_csv(bytes:&[u8])->Result<String,String>{
    // Chromium's message without its "Failed to execute 'decode' on 'TextDecoder'" prefix.
    let text=std::str::from_utf8(bytes).map_err(|_|"CSV could not be read as UTF-8: The encoded data was not valid for encoding utf-8".to_string())?;
    Ok(text.strip_prefix('\u{feff}').unwrap_or(text).to_owned())
}
pub fn csv_status(name:&str,size:u64)->String{
    format!("{name}, {} bytes, read locally. The runtime validates columns and rows before model execution.",number(Some(size as f64),0))
}

/// The example CSV for a validation sample: quoted schema names, then the row (missing measurements blank).
pub fn example_csv(feature_names:&Value,row:&Value)->String{
    let names:Vec<String>=feature_names.as_array().into_iter().flatten().map(|n|format!("\"{}\"",n.as_str().unwrap_or("").replace('"',"\"\""))).collect();
    let values:Vec<String>=row.as_array().into_iter().flatten().map(|v|if v.is_null(){String::new()}else{metadata_value(v)}).collect();
    format!("{}\n{}\n",names.join(","),values.join(","))
}
/// `String(number)` in JavaScript.
pub fn js_number(value:f64)->String{
    if value.is_nan(){return "NaN".into();}
    if value.is_infinite(){return if value>0.0{"Infinity"}else{"-Infinity"}.into();}
    if value==0.0{return "0".into();}
    // Rust's `{:e}` gives the shortest round-trip digits, as JavaScript does; only the layout differs.
    let scientific=format!("{:e}",value.abs());
    let (mantissa,exponent)=scientific.split_once('e').unwrap_or((scientific.as_str(),"0"));
    let digits:String=mantissa.chars().filter(|c|*c!='.').collect();
    let (k,n)=(digits.len() as i32,exponent.parse::<i32>().unwrap_or(0)+1);
    let body=if k<=n&&n<=21{format!("{digits}{}","0".repeat((n-k) as usize))}
        else if 0<n&&n<=21{format!("{}.{}",&digits[..n as usize],&digits[n as usize..])}
        else if -6<n&&n<=0{format!("0.{}{digits}","0".repeat((-n) as usize))}
        else{
            let e=n-1;let sign=if e<0{'-'}else{'+'};
            if k==1{format!("{digits}e{sign}{}",e.abs())}else{format!("{}.{}e{sign}{}",&digits[..1],&digits[1..],e.abs())}
        };
    format!("{}{body}",if value<0.0{"-"}else{""})
}
/// The exported session: `{job, input, evidence}`, pretty-printed (two spaces, keys in that order).
pub fn export_json(job:&Value,input:&Value,records:&[Value])->String{
    let pretty=|v:&Value|serde_json::to_string_pretty(v).unwrap_or_else(|_|"null".into()).replace('\n',"\n  ");
    format!("{{\n  \"job\": {},\n  \"input\": {},\n  \"evidence\": {}\n}}",pretty(job),pretty(input),pretty(&Value::Array(records.to_vec())))
}

// ---- Text (Results.tsx, Evidence.tsx, presentation.tsx) ----

pub fn sentence_case(text:&str)->String{
    let mut chars=text.chars();
    chars.next().map_or(String::new(),|first|first.to_uppercase().chain(chars).collect())
}
/// "Benign, observation 3" from the runtime's "Benign · observation 3".
pub fn sample_name(sample:&Value)->String{
    let name=either(&sample["display_name"],&sample["id"]);
    (if name.is_null(){String::new()}else{metadata_value(name)}).replace(" · ",", ")
}
pub fn sample_description(sample:Option<&Value>)->String{
    let label=sample.map(|s|&s["label"]).filter(|l|truthy(l)).map_or("unavailable".to_string(),metadata_value);
    format!("Source label: {label}. Included observations are validation examples, not independent tests or live traffic.")
}
pub fn prediction_title(prediction:&Value)->String{text(either(&prediction["display_label"],&prediction["label"]))}
pub fn score_line(prediction:&Value)->String{
    if prediction["score"].is_null(){return "Class vote, no supported ensemble class probability".into();}
    format!("{}, {}",percent(prediction["score"].as_f64()),score_label(prediction["score_kind"].as_str()))
}
pub fn attack_line(prediction:&Value)->Option<String>{
    (!prediction["attack_probability"].is_null()).then(||format!("{}, calibrated binary attack score",percent(prediction["attack_probability"].as_f64())))
}
pub fn alternatives(prediction:&Value)->Vec<String>{
    prediction["top_classes"].as_array().into_iter().flatten()
        .map(|item|format!("{}, {}",text(either(&item["display_label"],&item["label"])),percent(item["score"].as_f64()))).collect()
}
pub fn model_status_line(model:&Value)->String{
    let seconds=model["elapsed_ms"].as_f64().filter(|v|*v!=0.0&&!v.is_nan()).unwrap_or(0.0)/1000.0;
    format!("{}, {} s",sentence_case(model["status"].as_str().unwrap_or("")),number(Some(seconds),2))
}
pub fn model_message(model:&Value)->String{
    if truthy(&model["error"]){return text(&model["error"]);}
    format!("This operation is {}.",model["status"].as_str().unwrap_or(""))
}
pub fn job_source_line(job:&Value)->String{
    let input=&job["input"];
    format!("Input {}, {} observation(s), {}",text(&input["id"]),text(&input["row_count"]),text(&input["origin"]))
}
pub fn evidence_source(job:Option<&Value>,binding:Option<&Binding>)->String{
    match (job,binding){
        (Some(job),Some(b))=>format!("Input {}, {}, observation {}",text(&job["input"]["id"]),b.model_id,b.row_index+1),
        _=>"Complete a model prediction to inspect its evidence.".into(),
    }
}
pub fn progress_line(job:&Value)->String{
    format!("{} of {} model operations finished",text(&job["progress"]["completed"]),text(&job["progress"]["total"]))
}

/// The six XAI methods: id, label, note.
pub const METHODS:[(&str,&str,&str);6]=[
    ("shap","SHAP","Check the exact explained output and units. Neural and hybrid output explanations are approximate."),
    ("lime","LIME, local surrogate","Native grouped local surrogate; inspect fidelity and the surrogate/model-score gap."),
    ("anchors","Anchors, local rules","Inspect precision, coverage and reference support. Rules do not establish causation."),
    ("counterfactual","Constrained counterfactuals","Valid model probes, not causal remedies or mitigation instructions."),
    ("permutation","Grouped permutation importance","Global reference-data comparison; related measurements are permuted together."),
    ("ale","ALE, accumulated local effects","Reference-range summary. Inspect bins and support before interpreting effects."),
];
pub fn method_label(id:&str)->&'static str{METHODS.iter().find(|(m,_,_)|*m==id).map_or("",|(_,label,_)|label)}
pub fn method_note(id:&str)->&'static str{METHODS.iter().find(|(m,_,_)|*m==id).map_or("",|(_,_,note)|note)}

/// The text shown instead of the plain-English explainer until an XAI explanation exists (`chatStream.ts`).
pub const CHOOSE_XAI:&str="Choose an XAI method and generate its explanation first; the plain-English explainer only explains a selected XAI result.";

pub fn explanation_title(explanation:&Value)->String{text(either(&explanation["method_label"],&explanation["method"]))}
/// Target, Scope and Units, as `Metadata` prints them.
pub fn explanation_metadata(explanation:&Value)->Vec<(String,String)>{
    [("Target","target_label"),("Scope","scope"),("Units","units")].iter()
        .map(|(label,key)|(label.to_string(),metadata_value(&explanation[*key]))).collect()
}
/// `details.state` with underscores as spaces, then `: reason`.
pub fn explanation_state(explanation:&Value)->Option<String>{
    let state=explanation["details"]["state"].as_str().filter(|s|!s.is_empty())?;
    let reason=&explanation["details"]["reason"];
    Some(format!("{}{}",state.replace('_'," "),if truthy(reason){format!(": {}",metadata_value(reason))}else{String::new()}))
}
/// The bars an explanation shows: none for counterfactuals, else the top 20.
pub fn explanation_features(explanation:&Value)->Vec<&Value>{
    if explanation["method"]=="counterfactual"{return Vec::new();}
    explanation["features"].as_array().map_or_else(Vec::new,|features|ranked_features(features,20))
}
pub fn feature_input_line(item:&Value)->String{
    if truthy(&item["is_group"]){
        return format!("Input: {} of {} measurements observed",text(&item["observed_count"]),text(&item["group_size"]));
    }
    if item["value"].is_null(){return "Input: missing measurement".into();}
    format!("Input: {}",number(item["value"].as_f64(),4))
}
pub fn warning_lines(explanation:&Value)->Vec<String>{
    explanation["warnings"].as_array().into_iter().flatten().map(|w|match w{Value::String(s)=>s.clone(),other=>other.to_string()}).collect()
}
/// `String(value ?? 'Unavailable')`, objects as JSON.
pub fn metadata_value(value:&Value)->String{
    match value{
        Value::Null=>"Unavailable".into(),Value::String(s)=>s.clone(),Value::Bool(b)=>b.to_string(),
        Value::Number(n)=>n.as_f64().map_or_else(||n.to_string(),js_number),
        other=>other.to_string(),
    }
}

#[cfg(test)]mod tests{
    use super::*;

    fn schema()->Value{json!({"feature_names":["measured","indicator"]})}
    fn model(id:&str,extra:Value)->Value{
        let mut m=json!({"id":id,"label":id,"status":"ready","feature_count":2,"capabilities":{"prediction":true}});
        if let (Some(m),Some(extra))=(m.as_object_mut(),extra.as_object()){for (k,v) in extra{m.insert(k.clone(),v.clone());}}
        m
    }
    fn ids(models:&[&Value])->Vec<String>{models.iter().map(|m|m["id"].as_str().unwrap().to_owned()).collect()}
    fn set(items:&[&str])->BTreeSet<String>{items.iter().map(|s|s.to_string()).collect()}

    // ---- state.test.mjs ----

    #[test]fn extensive_mode_snapshots_all_available_schema_compatible_models_only(){
        let catalog=[model("a",json!({})),model("b",json!({})),model("missing",json!({"status":"unavailable"})),
            model("live",json!({"feature_count":7})),model("no-predict",json!({"capabilities":{"prediction":false}}))];
        assert_eq!(ids(&eligible_models(&catalog,&schema())),["a","b"]);
        assert_eq!(requested_models(&catalog,&set(&["a"]),Mode::Extensive,&schema()),["a","b"]);
        assert_eq!(requested_models(&catalog,&set(&["b","missing"]),Mode::Selected,&schema()),["b"]);
    }

    #[test]fn input_validation_preserves_measured_zero_and_missing_null_without_coercion(){
        assert_eq!(validate_rows(&json!([0,null]),2).unwrap(),vec![vec![Some(0.0),None]]);
        assert_eq!(validate_rows(&json!([[0,null],[3,1]]),2).unwrap(),vec![vec![Some(0.0),None],vec![Some(3.0),Some(1.0)]]);
        let many=Value::Array((0..501).map(|_|json!([1,0])).collect());
        for input in [json!([true,1]),json!(["0",1]),json!([null,null]),json!([1]),json!([]),many]{
            assert!(validate_rows(&input,2).is_err(),"{input}");
        }
        // JSON.parse turns 1e999 into Infinity, which validateRows rejects; serde_json refuses it while parsing.
        assert!(parse_rows("[1e999, 0]",2).is_err());
    }

    #[test]fn late_asynchronous_responses_are_invalid_after_input_or_model_change(){
        // Native port: a reply carries the ticket it was started with and is dropped once the ticket is stale.
        let mut generation=Generation::default();
        let first=generation.value();
        assert!(generation.current(first));
        generation.invalidate();
        assert!(!generation.current(first));
        let next=generation.value();
        assert!(generation.current(next));
        generation.invalidate();generation.invalidate();
        assert!(!generation.current(next));
        assert!(generation.current(generation.value()));
    }

    #[test]fn agreement_uses_completed_predictions_only_and_does_not_create_confidence(){
        let rows=[
            json!({"status":"completed","predictions":[{"label":"benign"}]}),
            json!({"status":"completed","predictions":[{"label":"attack"}]}),
            json!({"status":"completed","predictions":[{"label":"attack"}]}),
            json!({"status":"failed","predictions":[{"label":"attack"}]}),
            json!({"status":"running"}),
        ];
        assert_eq!(agreement(&rows,0),Agreement{total:3,leading_count:2,labels:vec![("attack".into(),2),("benign".into(),1)],ties:false});
        assert_eq!(agreement(&rows,1).total,0);
        assert!(agreement(&rows[..2],0).ties);
        assert!(score_label(Some("correctness_confidence")).to_lowercase().contains("correctness"));
        assert!(!score_label(Some("correctness_confidence")).to_lowercase().contains("class probability"));
    }

    #[test]fn visible_explanation_ranks_the_strongest_signed_contributions_without_changing_complete_evidence(){
        let evidence=[json!({"feature":"small","contribution":0.1}),json!({"feature":"negative","contribution":-4}),
            json!({"feature":"positive","contribution":2}),json!({"feature":"invalid","contribution":null})];
        let ranked:Vec<&str>=ranked_features(&evidence,2).iter().map(|v|v["feature"].as_str().unwrap()).collect();
        assert_eq!(ranked,["negative","positive"]);
        let all:Vec<&str>=evidence.iter().map(|v|v["feature"].as_str().unwrap()).collect();
        assert_eq!(all,["small","negative","positive","invalid"]);
    }

    // ---- the same rules, in more detail ----

    #[test]fn every_unavailable_state_and_a_missing_capability_are_excluded(){
        let mut catalog:Vec<Value>=UNAVAILABLE_STATES.iter().map(|s|model(s,json!({"status":s}))).collect();
        catalog.push(model("no-capabilities",json!({"capabilities":null})));
        catalog.push(model("truthy-not-true",json!({"capabilities":{"prediction":1}})));
        assert!(eligible_models(&catalog,&schema()).is_empty());
        assert_eq!(Mode::Selected.as_str(),"selected");assert_eq!(Mode::Extensive.as_str(),"extensive");
    }

    #[test]fn default_model_prefers_tabm_xgboost_kan_then_xgboost_then_the_first(){
        let all=[model("a",json!({})),model("xgboost",json!({})),model("tabm_xgboost_kan",json!({}))];
        let eligible=eligible_models(&all,&schema());
        assert_eq!(default_model(&eligible).as_deref(),Some("tabm_xgboost_kan"));
        assert_eq!(default_model(&eligible[..2]).as_deref(),Some("xgboost"));
        assert_eq!(default_model(&eligible[..1]).as_deref(),Some("a"));
        assert_eq!(default_model(&[]),None);
        // A catalog change keeps the still-eligible choices and falls back to the default only when none remain.
        assert_eq!(reconcile_selection(&set(&["a","gone"]),&eligible),set(&["a"]));
        assert_eq!(reconcile_selection(&set(&["gone"]),&eligible),set(&["tabm_xgboost_kan"]));
        assert_eq!(reconcile_selection(&set(&["gone"]),&[]),set(&[]));
    }

    #[test]fn row_validation_messages_match_the_react_page(){
        assert_eq!(validate_rows(&json!([true,1]),2).unwrap_err(),FINITE);
        assert_eq!(validate_rows(&json!(["0",1]),2).unwrap_err(),FINITE);
        assert_eq!(parse_rows("[1e999, 0]",2).unwrap_err(),FINITE);
        assert_eq!(validate_rows(&json!([null,null]),2).unwrap_err(),"An observation needs at least one measured value.");
        assert_eq!(validate_rows(&json!([1]),2).unwrap_err(),"Each observation requires exactly 2 values in schema order.");
        // `[]` becomes one empty observation, as in JavaScript.
        assert_eq!(validate_rows(&json!([]),2).unwrap_err(),"Each observation requires exactly 2 values in schema order.");
        assert_eq!(validate_rows(&json!([[1,0],5]),2).unwrap_err(),"Each observation requires exactly 2 values in schema order.");
        assert_eq!(validate_rows(&Value::Array((0..501).map(|_|json!([1,0])).collect()),2).unwrap_err(),BOUNDS);
        assert_eq!(validate_rows(&json!(5),2).unwrap_err(),BOUNDS);
        assert_eq!(validate_rows(&json!({"rows":[1,0]}),2).unwrap_err(),BOUNDS);
        assert_eq!(validate_rows(&Value::Array((0..500).map(|_|json!([1,0])).collect()),2).unwrap().len(),500);
        assert_eq!(parse_rows(" [[1.5, null]] ",2).unwrap(),vec![vec![Some(1.5),None]]);
        assert!(parse_rows("[1, 0",2).is_err());
        assert_eq!(FINITE,"Feature values must be finite numbers or null for missing measurements.");
        assert_eq!(BOUNDS,"Supply between one and 500 observations.");
    }

    #[test]fn tied_categories_sort_by_name_and_the_note_says_joint(){
        let rows=[json!({"status":"completed","predictions":[{"label":"recon_scan"}]}),json!({"status":"completed","predictions":[{"label":"Benign"}]})];
        let tally=agreement(&rows,0);
        assert_eq!(tally.labels,vec![("Benign".to_string(),1),("recon_scan".to_string(),1)]);
        assert_eq!(agreement_note(&tally),"1 of 2 completed models share a joint leading category. 2 distinct categories predicted. Agreement is descriptive; it is not confidence or ground truth.");
        let rows=[json!({"status":"completed","predictions":[{"label":"ddos"}]}),json!({"status":"completed","predictions":[{"label":"ddos"}]})];
        assert_eq!(agreement_note(&agreement(&rows,0)),"2 of 2 completed models share the leading category. 1 distinct categories predicted. Agreement is descriptive; it is not confidence or ground truth.");
        assert_eq!(agreement_note(&Agreement::default()),"Completed model predictions will appear independently.");
    }

    #[test]fn score_labels_name_what_the_score_is(){
        assert_eq!(score_label(Some("class_probability")),"class probability");
        assert_eq!(score_label(Some("calibrated_probability")),"calibrated class probability");
        assert_eq!(score_label(Some("hard_vote")),"class vote");
        assert_eq!(score_label(Some("vote_correctness")),"estimated vote correctness");
        assert_eq!(score_label(Some("some_new_kind")),"some new kind");
        assert_eq!(score_label(None),"model score");
        assert_eq!(score_label(Some("")),"model score");
    }

    #[test]fn ranking_keeps_the_top_twenty_and_breaks_ties_by_name(){
        let evidence:Vec<Value>=(0..30).map(|i|json!({"feature":format!("f{i:02}"),"contribution":if i%2==0{i as f64}else{-(i as f64)}})).collect();
        let top=ranked_features(&evidence,20);
        assert_eq!(top.len(),20);
        assert_eq!(top[0]["feature"],"f29");assert_eq!(top[19]["feature"],"f10");
        let tied=[json!({"feature":"b","contribution":-1}),json!({"feature":"a","contribution":1}),json!({"feature":"c","contribution":"1"})];
        let names:Vec<&str>=ranked_features(&tied,20).iter().map(|v|v["feature"].as_str().unwrap()).collect();
        assert_eq!(names,["a","b"]);
        assert_eq!(locale_compare("ddos","DDoS"),Ordering::Less);
        assert_eq!(locale_compare("dos_udp","dosa"),Ordering::Less);
        assert_eq!(locale_compare("a","a_b"),Ordering::Less);
    }

    #[test]fn terminal_states_end_polling(){
        for s in ["completed","cancelled","failed","incompatible"]{assert!(terminal(s));}
        for s in ["queued","running",""]{assert!(!terminal(s));}
    }

    // ---- page rules ----

    fn job()->Value{
        json!({"id":"job1","status":"running","input":{"id":"in1","row_count":2,"origin":"validation_sample:6284"},"progress":{"completed":2,"total":3},
            "models":[
                {"model_id":"a","label":"A","status":"completed","elapsed_ms":420,"predictions":[{"label":"ddos","score":0.9,"score_kind":"class_probability"}],"artifact_sha256":"aa"},
                {"model_id":"b","label":"B","status":"failed","elapsed_ms":10,"predictions":[],"error":"missing artifact","artifact_sha256":"bb"},
                {"model_id":"c","label":"C","status":"completed","elapsed_ms":1234,"predictions":[{"label":"ddos"},{"label":"benign"}],"artifact_sha256":"cc"},
                {"model_id":"d","label":"D","status":"running","elapsed_ms":0,"predictions":[],"artifact_sha256":"dd"}]})
    }

    #[test]fn publishing_keeps_the_focus_when_it_is_still_valid(){
        let job=job();
        assert_eq!(completed_models(&job,0).iter().map(|m|m["model_id"].as_str().unwrap()).collect::<Vec<_>>(),["a","c"]);
        assert_eq!(completed_models(&job,1).iter().map(|m|m["model_id"].as_str().unwrap()).collect::<Vec<_>>(),["c"]);
        assert_eq!(focus_after_publish(&job,0,"c"),(0,"c".into()));
        assert_eq!(focus_after_publish(&job,0,""),(0,"a".into()));
        assert_eq!(focus_after_publish(&job,1,"a"),(1,"c".into()));
        assert_eq!(focus_after_publish(&job,7,"a"),(0,"a".into()));
        assert_eq!(focus_after_publish(&json!({"input":{"row_count":1},"models":[]}),0,"a"),(0,String::new()));
    }

    #[test]fn evidence_binds_only_a_completed_prediction(){
        let job=job();
        assert_eq!(binding(Some(&job),0,"a"),Some(Binding{job_id:"job1".into(),model_id:"a".into(),row_index:0}));
        assert_eq!(binding(Some(&job),1,"a"),None);
        assert_eq!(binding(Some(&job),0,"b"),None);
        assert_eq!(binding(Some(&job),0,""),None);
        assert_eq!(binding(None,0,"a"),None);
        let b=binding(Some(&job),0,"a").unwrap();
        assert_eq!(evidence_key(Some(&b),"shap"),"job1:a:0:shap");
        assert_eq!(evidence_key(None,"shap"),"");
        assert_ne!(evidence_key(Some(&b),"shap"),evidence_key(Some(&b),"lime"));
        assert_eq!(chat_source(&b,None),json!({"job_id":"job1","model_id":"a","row_index":0}));
        assert_eq!(chat_source(&b,Some(&json!({"explanation_id":"e1"}))),json!({"job_id":"job1","model_id":"a","row_index":0,"explanation_id":"e1"}));
        assert_eq!(chat_source(&b,Some(&json!({"method":"shap"}))),json!({"job_id":"job1","model_id":"a","row_index":0}));
    }

    #[test]fn generation_invalidates(){
        // Input change or leaving the page: the generation moves on (late replies are dropped) and an active job is
        // detached for cancellation; a finished job needs no cancel.
        let mut generation=Generation::default();
        let ticket=generation.value();
        let running=job();
        assert_eq!(detach(Some(&running)).as_deref(),Some("job1"));
        generation.invalidate();
        assert!(!generation.current(ticket));
        assert_eq!(detach(Some(&json!({"id":"done","status":"completed","models":[]}))),None);
        assert_eq!(detach(Some(&json!({"id":"q","status":"queued","models":[]}))).as_deref(),Some("q"));
        assert_eq!(detach(None),None);
        assert!(active(Some(&running)));assert!(!active(None));
    }

    #[test]fn run_checks_the_input_before_the_models_with_react_messages(){
        let samples=json!({"samples":[{"id":"6284","label":"ddos","row":[1,null]}]});
        let ids=vec!["a".to_string()];
        let sample=|id:&str,ids:&[String]|prepare_input(InputKind::Sample,id,&samples,"",false,"",2,ids);
        assert_eq!(sample("6284",&ids),Ok(Input::Sample("6284".into())));
        assert_eq!(sample("nope",&ids).unwrap_err(),"Choose an available validation sample.");
        assert_eq!(sample("nope",&[]).unwrap_err(),"Choose an available validation sample.");
        assert_eq!(sample("6284",&[]).unwrap_err(),"Choose at least one available compatible model.");
        assert_eq!(prepare_input(InputKind::Csv,"",&samples,"",false,"",2,&ids).unwrap_err(),"Choose a prepared CSV first.");
        assert_eq!(prepare_input(InputKind::Csv,"",&samples,"a,b\n1,2\n",true,"",2,&ids).unwrap_err(),"Choose a prepared CSV first.");
        assert_eq!(prepare_input(InputKind::Csv,"",&samples,"a,b\n1,2\n",false,"",2,&ids),Ok(Input::Csv("a,b\n1,2\n".into())));
        assert_eq!(prepare_input(InputKind::Rows,"",&samples,"",false,"[0, null]",2,&ids),Ok(Input::Rows(vec![vec![Some(0.0),None]])));
        assert_eq!(prepare_input(InputKind::Rows,"",&samples,"",false,"[null, null]",2,&ids).unwrap_err(),"An observation needs at least one measured value.");
        assert!(prepare_input(InputKind::Rows,"",&samples,"",false,"",2,&ids).is_err());
        // The request and the exported snapshot carry exactly one input.
        let schema=json!({"feature_names":["a","b"]});
        assert_eq!(input_snapshot(&schema,&Input::Sample("6284".into())),json!({"schema":schema,"sample_id":"6284"}));
        assert_eq!(input_snapshot(&schema,&Input::Rows(vec![vec![Some(1.0),None]])),json!({"schema":schema,"rows":[[1.0,null]]}));
        let request=job_request(vec!["a".into()],Mode::Extensive,Input::Csv("x".into()));
        assert_eq!((request.model_ids,request.mode.as_str(),request.csv.as_deref(),request.sample_id,request.rows),(vec!["a".to_string()],"extensive",Some("x"),None,None));
    }

    #[test]fn job_replies_are_checked_and_records_carry_the_binding(){
        assert_eq!(check_job(&job()),Ok(()));
        assert_eq!(check_job(&json!({"id":"x"})).unwrap_err(),"The runtime returned an incomplete analysis job.");
        assert_eq!(check_job(&json!({"models":[]})).unwrap_err(),"The runtime returned an incomplete analysis job.");
        let b=Binding{job_id:"job1".into(),model_id:"a".into(),row_index:0};
        assert_eq!(evidence_record(&b,&json!({"method":"shap"})),json!({"job_id":"job1","model_id":"a","row_index":0,"kind":"xai","result":{"method":"shap"}}));
        assert_eq!(check_explanation(&json!({"method":"shap"})),Ok(()));
        assert_eq!(check_explanation(&json!({"method":""})).unwrap_err(),"The explanation returned no method evidence.");
        // An explanation of another prediction never lends its id to the chat.
        assert_eq!(chat_source(&b,Some(&json!({"explanation_id":"e1","job_id":"job1","model_id":"a","row_index":0}))),
            json!({"job_id":"job1","model_id":"a","row_index":0,"explanation_id":"e1"}));
        assert_eq!(chat_source(&b,Some(&json!({"explanation_id":"e1","job_id":"job1","model_id":"c","row_index":0}))),json!({"job_id":"job1","model_id":"a","row_index":0}));
        assert_eq!(chat_source(&b,Some(&json!({"explanation_id":"e1","job_id":"job1","model_id":"a","row_index":1}))),json!({"job_id":"job1","model_id":"a","row_index":0}));
    }

    #[test]fn page_labels_follow_the_react_state(){
        assert_eq!(run_label(true,Mode::Extensive),"Starting…");
        assert_eq!(run_label(false,Mode::Extensive),"Run extensive analysis");
        assert_eq!(run_label(false,Mode::Selected),"Run selected models");
        assert_eq!(chat_button_label(true,true),"Pinning evidence…");
        assert_eq!(chat_button_label(false,true),"Discuss the current selection");
        assert_eq!(chat_button_label(false,false),"Discuss this evidence");
        assert_eq!(selection_note(2),"2 compatible model(s) selected.");
        assert_eq!(schema_summary(445),"445 prepared measurements, 500 rows maximum");
        assert_eq!(progress_fraction(&job()),2.0/3.0);
        assert_eq!(progress_fraction(&json!({"progress":{"completed":0,"total":0}})),0.0);
        assert_eq!(row_count(&job()),2);assert_eq!(row_count(&json!({"input":{"row_count":0}})),1);
    }

    #[test]fn csv_files_are_bounded_and_strict_utf8(){
        let limit="Choose a UTF-8 .csv file no larger than 10 MB.";
        assert_eq!(check_csv_file("flows.CSV",MAX_CSV_BYTES),Ok(()));
        assert_eq!(check_csv_file("flows.csv",MAX_CSV_BYTES+1).unwrap_err(),limit);
        assert_eq!(check_csv_file("flows.txt",10).unwrap_err(),limit);
        assert_eq!(decode_csv("a,b\n1,2\n".as_bytes()).unwrap(),"a,b\n1,2\n");
        assert_eq!(decode_csv(b"\xEF\xBB\xBFa\n").unwrap(),"a\n");
        assert_eq!(decode_csv(b"a,\xFF\n").unwrap_err(),"CSV could not be read as UTF-8: The encoded data was not valid for encoding utf-8");
        assert_eq!(csv_status("flows.csv",1234567),"flows.csv, 1,234,567 bytes, read locally. The runtime validates columns and rows before model execution.");
    }

    #[test]fn example_csv_quotes_names_and_leaves_missing_values_blank(){
        let csv=example_csv(&json!(["a","say \"hi\"","c,d"]),&json!([null,0,1.5]));
        assert_eq!(csv,"\"a\",\"say \"\"hi\"\"\",\"c,d\"\n,0,1.5\n");
        assert_eq!(example_csv(&json!(["x"]),&json!([20.0])),"\"x\"\n20\n");
        assert_eq!(js_number(20.0),"20");assert_eq!(js_number(-0.0),"0");assert_eq!(js_number(0.1+0.2),"0.30000000000000004");
        assert_eq!(js_number(1e21),"1e+21");assert_eq!(js_number(1.5e-7),"1.5e-7");assert_eq!(js_number(123456.75),"123456.75");
        let exported:Value=serde_json::from_str(&export_json(&json!({"id":"j"}),&json!({"sample_id":"1"}),&[json!({"kind":"xai"})])).unwrap();
        assert_eq!(exported,json!({"job":{"id":"j"},"input":{"sample_id":"1"},"evidence":[{"kind":"xai"}]}));
        assert!(export_json(&json!({}),&Value::Null,&[]).contains("\n  \"evidence\""));
    }

    #[test]fn result_text_matches_the_react_results_panel(){
        let job=job();let a=&job["models"][0];let b=&job["models"][1];let c=&job["models"][2];
        assert_eq!(model_status_line(a),"Completed, 0.42 s");
        assert_eq!(model_status_line(c),"Completed, 1.23 s");
        assert_eq!(model_message(b),"missing artifact");
        assert_eq!(model_message(&job["models"][3]),"This operation is running.");
        assert_eq!(job_source_line(&job),"Input in1, 2 observation(s), validation_sample:6284");
        assert_eq!(progress_line(&job),"2 of 3 model operations finished");
        let p=&a["predictions"][0];
        assert_eq!(prediction_title(p),"ddos");
        assert_eq!(prediction_title(&json!({"label":"benign","display_label":"Normal network activity"})),"Normal network activity");
        assert_eq!(score_line(p),"90.00%, class probability");
        assert_eq!(score_line(&json!({"label":"x","score":null})),"Class vote, no supported ensemble class probability");
        assert_eq!(attack_line(&json!({"attack_probability":0.25})).as_deref(),Some("25.00%, calibrated binary attack score"));
        assert_eq!(attack_line(p),None);
        assert_eq!(alternatives(&json!({"top_classes":[{"label":"a","score":0.5},{"label":"b","display_label":"Bee","score":0.25}]})),["a, 50.00%","Bee, 25.00%"]);
        assert!(alternatives(p).is_empty());
        assert_eq!(sentence_case("completed"),"Completed");assert_eq!(sentence_case(""),"");
        let b0=binding(Some(&job),0,"a");
        assert_eq!(evidence_source(Some(&job),b0.as_ref()),"Input in1, a, observation 1");
        assert_eq!(evidence_source(Some(&job),None),"Complete a model prediction to inspect its evidence.");
    }

    #[test]fn samples_read_without_middle_dots(){
        let sample=json!({"id":"6284","display_name":"ddos ack frag flood port 1883 · observation 305","label":"ddos_ack-frag-flood-port-1883"});
        assert_eq!(sample_name(&sample),"ddos ack frag flood port 1883, observation 305");
        assert_eq!(sample_name(&json!({"id":"7"})),"7");
        assert_eq!(sample_description(Some(&sample)),"Source label: ddos_ack-frag-flood-port-1883. Included observations are validation examples, not independent tests or live traffic.");
        assert_eq!(sample_description(None),"Source label: unavailable. Included observations are validation examples, not independent tests or live traffic.");
    }

    #[test]fn explanation_text_matches_the_react_evidence_view(){
        assert_eq!(method_label("lime"),"LIME, local surrogate");
        assert_eq!(method_note("counterfactual"),"Valid model probes, not causal remedies or mitigation instructions.");
        assert_eq!(method_note("unknown"),"");
        let e=json!({"method":"shap","method_label":"Exact native TreeSHAP","target_label":"ddos","scope":"selected_model_raw_class_margin","units":{"kind":"margin"},
            "details":{"state":"partial_support","reason":"few reference rows"},"warnings":["One",{"code":2}],
            "features":[{"feature":"rate","contribution":0.5,"value":12.5},{"feature":"flags","contribution":-0.25,"is_group":true,"observed_count":3,"group_size":5},{"feature":"ttl","contribution":0.1,"value":null}]});
        assert_eq!(explanation_title(&e),"Exact native TreeSHAP");
        assert_eq!(explanation_title(&json!({"method":"lime"})),"lime");
        assert_eq!(explanation_metadata(&e),vec![("Target".into(),"ddos".into()),("Scope".into(),"selected_model_raw_class_margin".into()),("Units".into(),"{\"kind\":\"margin\"}".into())]);
        assert_eq!(explanation_metadata(&json!({"method":"x","units":7})),vec![("Target".into(),"Unavailable".into()),("Scope".into(),"Unavailable".into()),("Units".into(),"7".into())]);
        assert_eq!(explanation_state(&e).as_deref(),Some("partial support: few reference rows"));
        assert_eq!(explanation_state(&json!({"details":{"state":"ok"}})).as_deref(),Some("ok"));
        assert_eq!(explanation_state(&json!({"details":{}})),None);
        let features=explanation_features(&e);
        assert_eq!(features.len(),3);
        assert_eq!(feature_input_line(features[0]),"Input: 12.5");
        assert_eq!(feature_input_line(features[1]),"Input: 3 of 5 measurements observed");
        assert_eq!(feature_input_line(features[2]),"Input: missing measurement");
        assert!(explanation_features(&json!({"method":"counterfactual","features":[{"feature":"a","contribution":1}]})).is_empty());
        assert_eq!(warning_lines(&e),["One","{\"code\":2}"]);
        assert!(warning_lines(&json!({})).is_empty());
        assert_eq!(metadata_value(&json!(true)),"true");assert_eq!(metadata_value(&json!("")),"");
    }
}
