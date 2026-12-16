//! Transport-free application operations. The loopback HTTP adapter (`transport.rs`) and the native desktop
//! app both call these, so request validation, permits and evidence identity live in one place.
use crate::{application::Application,analysis};
use netsec_core::input;
use netsec_explain::{Method,Settings,Evaluation};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::sync::{Arc,atomic::Ordering};

/// A refused or failed operation: an HTTP-style status (400 bad request, 404 unknown, 429 busy, 503 unavailable)
/// and the message shown to the person.
#[derive(Debug,Clone,PartialEq)]
pub struct Failure{pub status:u16,pub message:String}
impl Failure{pub fn new(status:u16,message:impl Into<String>)->Self{Self{status,message:message.into()}}}
impl From<String> for Failure{fn from(message:String)->Self{Self{status:400,message}}}
impl From<&str> for Failure{fn from(message:&str)->Self{Self{status:400,message:message.into()}}}
impl std::fmt::Display for Failure{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{f.write_str(&self.message)}}
fn unavailable(message:String)->Failure{Failure::new(503,message)}

#[derive(Deserialize,Debug,Clone,Default)]
pub struct JobRequest{#[serde(default)]pub model_ids:Vec<String>,#[serde(default)]pub mode:String,pub sample_id:Option<String>,pub rows:Option<Vec<Vec<Option<f64>>>>,pub csv:Option<String>}
#[derive(Deserialize,Debug,Clone,Default)]
pub struct EvidenceRequest{pub job_id:String,pub model_id:String,#[serde(default)]pub row_index:usize,pub method:Option<String>,pub explanation:Option<Value>}
#[derive(Deserialize,Debug,Clone)]
pub struct LiveStart{pub adapter_id:String,pub mode:String}
#[derive(Deserialize,Debug,Clone)]
pub struct LiveEnglish{pub observation_id:String,pub model_id:String}
#[derive(Deserialize,Debug,Clone)]#[serde(deny_unknown_fields)]
pub struct ChatMessage{pub context_id:String,#[serde(default)]pub message:Option<String>,pub revision:u64,#[serde(default)]pub initial:bool}
#[derive(Deserialize,Debug,Clone)]#[serde(deny_unknown_fields)]
pub struct ChatReset{pub context_id:String}

fn view<T:serde::Serialize>(value:T)->Result<Value,Failure>{serde_json::to_value(value).map_err(|e|Failure::from(e.to_string()))}

/// Validates the input and models, creates (or reuses) the job and queues it. Call inside a tokio runtime context.
pub fn create_job(app:&Arc<Application>,request:JobRequest)->Result<Value,Failure>{
    let info=app.catalog.summaries();let schema=&info.first().ok_or("No compatible models")?.feature_names;
    if usize::from(request.sample_id.is_some())+usize::from(request.rows.is_some())+usize::from(request.csv.is_some())!=1{return Err("Supply exactly one sample, prepared row batch or CSV".into());}
    let snapshot=if let Some(id)=request.sample_id {
        let sample=app.samples["rows"].as_array().ok_or("Samples unavailable")?.iter().find(|v|v["id"].as_str()==Some(&id)).ok_or("Sample does not belong to this schema")?;
        let row:Vec<Option<f64>>=serde_json::from_value(sample["values"].clone()).map_err(|e|e.to_string())?;
        input::snapshot(vec![row],schema,&format!("validation_sample:{id}"))?
    }else if let Some(csv)=request.csv {input::parse_csv(&csv,schema)?}else{input::snapshot(request.rows.unwrap_or_default(),schema,"prepared_rows")?};
    let ids=if request.mode=="extensive"{info.iter().map(|v|v.id.clone()).collect::<Vec<_>>()}else if request.mode=="selected"||request.mode.is_empty(){request.model_ids}else{return Err("Unknown analysis mode".into());};
    let mut unique=std::collections::BTreeSet::new();let mut models=Vec::new();
    for id in ids{if !unique.insert(id.clone()){continue;}let model=info.iter().find(|m|m.id==id).ok_or(format!("Unknown visible model {id}"))?;
        models.push((id,model.label.clone(),model.artifact_sha256.clone()));}
    let (job,new)=app.jobs.create(snapshot,models)?;
    if new{analysis::enqueue(app.clone(),job.clone());}
    view(job.view())
}
pub fn job(app:&Application,id:&str)->Result<Value,Failure>{view(app.jobs.get(id)?.view())}
pub fn cancel_job(app:&Application,id:&str)->Result<Value,Failure>{let job=app.jobs.get(id)?;job.cancel();view(job.view())}

/// Computes one XAI explanation for a recorded prediction. Blocking; refuses with 429 while another runs.
pub fn explain(app:&Arc<Application>,request:EvidenceRequest)->Result<Value,Failure>{
    let method=Method::parse(request.method.as_deref().unwrap_or("shap"))?;
    let job=app.jobs.get(&request.job_id)?;let (row,prediction)=job.observation(&request.model_id,request.row_index)?;
    let _permit=app.explanation_slots.clone().try_acquire_owned().map_err(|_|Failure::new(429,"Another explanation is running; predictions remain available"))?;
    let run=||->Result<Value,String>{
        let model=app.catalog.load_model(&request.model_id).map_err(|e|e.to_string())?;
        let target=prediction["class_index"].as_u64().ok_or("Prediction has no target class")? as usize;
        let mut output=if method==Method::Shap {if let Some(tree)=model.tree_explanation(&row,target).map_err(|e|e.to_string())?{
            json!({"method":"shap","method_label":"Exact native TreeSHAP","target_label":model.info().classes[target],"scope":"selected_model_raw_class_margin","units":tree.units,
                "features":tree.contributions.iter().enumerate().map(|(i,v)|json!({"feature":model.info().feature_names[i],"value":row[i].is_finite().then_some(row[i]),"contribution":v})).collect::<Vec<_>>(),
                "quality":{"reconstruction_error":tree.reconstruction_error},"details":{"bias":tree.bias,"margin":tree.margin},
                "warnings":["Contributions reconstruct the selected model's raw class margin, not calibrated probability or causal effects."]})
        }else{generic_explanation(app,&model,method,&row,target,&job.cancelled)?}}else{generic_explanation(app,&model,method,&row,target,&job.cancelled)?};
        if job.cancelled.load(Ordering::Acquire){return Err("Explanation cancelled".into());}
        output["job_id"]=json!(request.job_id);output["input_id"]=json!(job.input.id);output["model_id"]=json!(request.model_id);output["row_index"]=json!(request.row_index);output["artifact_sha256"]=json!(model.info().artifact_sha256);
        let identity=format!("{:x}",Sha256::digest(serde_json::to_vec(&output).map_err(|e|e.to_string())?));output["explanation_id"]=json!(identity);
        let mut saved=app.explanations.lock().map_err(|_|"Explanation store unavailable")?;
        if saved.len()>=64{if let Some(key)=saved.keys().next().cloned(){saved.remove(&key);}}
        saved.insert(identity,output.clone());Ok(output)
    };
    run().map_err(unavailable)
}
fn generic_explanation(app:&Application,model:&netsec_models::LoadedModel,method:Method,row:&[f64],target:usize,cancel:&std::sync::atomic::AtomicBool)->Result<Value,String>{
    let settings=Settings{budget:64,seed:42,target_index:target,target_label:model.info().classes[target].clone(),units:if model.info().kind=="hem"{"class_decision_indicator"}else{"calibrated_class_probability"}.into()};
    let evaluate=|row:&[f64]|{let result=model.predict(row).map_err(|e|e.to_string())?;let score=result.probabilities.as_ref().map(|p|p[target]).unwrap_or_else(||usize::from(result.predicted==target) as f64);Ok(Evaluation{score,class_index:result.predicted})};
    netsec_explain::explain_prediction(method,row,&app.reference,&settings,&evaluate,cancel)
}

/// Plain-English rendering of recorded evidence through the local language model. Blocking.
pub fn english(app:&Arc<Application>,request:EvidenceRequest)->Result<Value,Failure>{
    let job=app.jobs.get(&request.job_id)?;
    let explanation=if let Some(value)=&request.explanation{
        let id=value["explanation_id"].as_str().ok_or("Use an explanation generated by this app session")?;
        let saved=app.explanations.lock().map_err(|_|"Explanation store unavailable")?.get(id).cloned().ok_or("Explanation expired; request it again")?;
        if saved["job_id"]!=request.job_id||saved["model_id"]!=request.model_id||saved["row_index"]!=request.row_index{return Err("Explanation does not belong to this input/model/row".into());}Some(saved)
    }else{None};
    let _permit=app.language_slots.clone().try_acquire_owned().map_err(|_|Failure::new(429,"Local language model is busy"))?;
    crate::language::generate(app,&job,&request.model_id,request.row_index,explanation.as_ref()).map_err(unavailable)
}

/// Plain-English rendering of the current live observation's evidence. Blocking.
pub fn live_english(app:&Arc<Application>,request:LiveEnglish)->Result<Value,Failure>{
    let prediction=app.live.evidence(&request.observation_id,&request.model_id)?;
    let _permit=app.language_slots.clone().try_acquire_owned().map_err(|_|Failure::new(429,"Local language model is busy"))?;
    let label=crate::live::model_label(&request.model_id)?;
    let (class_count,classes,features)=crate::language::live_schema(&prediction);
    let output=crate::language::generate_evidence(app,&prediction,label,prediction.get("explanation"),app.live.cancellation(),
        json!({"observation_id":request.observation_id,"model_id":request.model_id}),class_count,&classes,&features).map_err(unavailable)?;
    app.live.evidence(&request.observation_id,&request.model_id).map_err(|_|unavailable("The live observation changed during generation; request English for the current window".to_owned()))?;
    Ok(output)
}

pub fn live_start(app:&Application,request:LiveStart)->Result<Value,Failure>{Ok(app.live.start(&request.adapter_id,&request.mode)?)}
pub fn live_adapters(app:&Application)->Result<Value,Failure>{app.live.adapters().map_err(unavailable)}

pub fn chat_create(app:&Arc<Application>,request:crate::chat::ContextRequest)->Result<Value,Failure>{Ok(app.chat.create(app,request)?)}
pub fn chat_view(app:&Application,id:&str)->Result<Value,Failure>{app.chat.get(id).map(|c|c.view()).map_err(|e|Failure::new(404,e))}
/// Starts a chat turn and returns the busy view at once; the turn's worker holds the language permit until it ends.
pub fn chat_send(app:&Arc<Application>,request:ChatMessage)->Result<Value,Failure>{
    let context=app.chat.get(&request.context_id)?;
    let permit=app.language_slots.clone().try_acquire_owned().map_err(|_|Failure::new(429,"Local language model is busy; wait for the current answer or clear its chat"))?;
    context.start(app,request.message.as_deref(),request.initial,request.revision,Some(permit)).map_err(unavailable)
}
pub fn chat_reset(app:&Application,request:ChatReset)->Result<Value,Failure>{Ok(app.chat.get(&request.context_id)?.reset())}

pub fn settings(app:&Application)->Value{
    json!({"application":"NetSec","version":env!("CARGO_PKG_VERSION"),"backend":"Rust","python_inference":false,"offline":true,"cpu_only":true,"retained_jobs":16,"max_rows":500,"max_csv_bytes":10485760,"language":app.llm.status(&app.root),"models":app.catalog.summaries().len(),"data_retention":"Session memory only; export is explicit","test_loaded":false})
}

/// Ordered stop: refuse new work, cancel jobs, chat turns and live capture, stop the language server.
pub fn shutdown(app:&Application){
    app.stopping.store(true,Ordering::Release);app.jobs.cancel_all();app.chat.cancel_all();app.live.stop();app.llm.shutdown();app.shutdown.notify_waiters();
}

#[cfg(test)]mod tests{
    use super::*;
    use std::path::PathBuf;
    fn app()->Arc<Application>{
        let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..").canonicalize().unwrap();
        Application::open(root,crate::language::server::LlamaServer::unverified()).unwrap()
    }
    #[test]fn create_job_needs_exactly_one_input(){
        let app=app();
        let none=create_job(&app,JobRequest::default()).unwrap_err();
        assert_eq!(none,Failure::new(400,"Supply exactly one sample, prepared row batch or CSV"));
        let two=create_job(&app,JobRequest{sample_id:Some("x".into()),csv:Some("a".into()),..Default::default()}).unwrap_err();
        assert_eq!(two.status,400);assert_eq!(two.message,"Supply exactly one sample, prepared row batch or CSV");
    }
    #[test]fn unknown_mode_is_rejected(){
        let app=app();let sample=app.samples["rows"][0]["id"].as_str().unwrap().to_owned();
        let error=create_job(&app,JobRequest{sample_id:Some(sample),mode:"everything".into(),..Default::default()}).unwrap_err();
        assert_eq!(error,Failure::new(400,"Unknown analysis mode"));
    }
    #[test]fn settings_reports_native_backend(){
        let value=settings(&app());assert_eq!(value["backend"],"Rust");assert_eq!(value["max_rows"],500);assert_eq!(value["offline"],true);
    }
    #[test]fn unknown_job_and_chat_are_refused(){
        let app=app();assert!(job(&app,"missing").is_err());assert_eq!(chat_view(&app,"missing").unwrap_err().status,404);
    }
}
