//! The language pack: the local language model (GGUF), downloaded in parts from the project's GitHub release.
//! GitHub caps one release file at 2 GiB, so the 2.5 GB model is a separate, optional download. Every part and
//! the joined file are checked against SHA-256 digests pinned in the sealed `artifacts/llm/model.json` before the
//! model is moved into place; the runtime hashes it again before use.
//!
//! Robustness rules:
//! - Bytes go to `<model>.partial` and the intent to `<model>.partial.json`. Closing the app, a crash or a lost
//!   connection keeps both, and the next launch resumes from the last byte written (HTTP Range).
//! - Network errors retry automatically with growing delays; any progress resets the retry budget.
//! - A server that ignores Range restarts only the current part; a part that fails its digest is fetched again.
//! - The finished model is renamed into place in one step, so the runtime never sees a half-written model.
//! - Every address, including each redirect, must be HTTPS on an approved GitHub host before any connection.
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::VecDeque,fs,io::{Read,Seek,SeekFrom,Write},path::{Path,PathBuf},sync::{Arc,Mutex,atomic::{AtomicBool,Ordering}},thread::JoinHandle,time::{Duration,Instant}};

pub const GITHUB_HOSTS:[&str;3]=["github.com","objects.githubusercontent.com","release-assets.githubusercontent.com"];
const RETRY_SECONDS:[u64;6]=[2,5,10,20,30,60];
const MAX_PARTS:usize=16;
const MAX_VERIFY_ROUNDS:usize=3;
const DISK_MARGIN:u64=64*1024*1024;
const MAX_REDIRECTS:usize=8;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum Status{Checking,Verifying,Installed,Missing,Damaged,Partial,Downloading,Retrying,Paused,Failed,Unavailable}

#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="lowercase")]
pub enum Intent{Download,Paused}

/// What the boot screen shows about the pack.
#[derive(Debug,Clone)]
pub struct Snapshot{
    pub status:Status,pub received:u64,pub total:u64,pub speed:f64,pub eta:Option<u64>,pub error:String,
    pub verifying:f32,pub intent:Option<Intent>,pub name:String,pub downloadable:bool,pub release_page:Option<String>,pub parts:Vec<u64>,
}

#[derive(Debug,Clone,PartialEq)]
pub struct Part{pub url:String,pub bytes:u64,pub sha256:String,pub start:u64}

#[derive(Debug,Clone)]
pub struct Manifest{pub file:String,pub bytes:u64,pub sha256:String,pub name:String,pub directory:PathBuf,pub parts:Vec<Part>,pub release_page:Option<String>}

fn is_sha256(value:&str)->bool{value.len()==64&&value.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))}

/// Reads and validates the pack description in `artifacts/llm/model.json`; `Ok(None)` when no model is configured.
pub fn read_manifest(root:&Path,allow_http:bool)->Result<Option<Manifest>,String>{
    let directory=root.join("artifacts").join("llm");
    let Ok(bytes)=fs::read(directory.join("model.json")) else{return Ok(None)};
    if bytes.len()>64*1024{return Err("Language pack description is invalid: too large".into());}
    let Ok(model)=serde_json::from_slice::<Value>(&bytes) else{return Ok(None)};
    let fail=|reason:&str|format!("Language pack description is invalid: {reason}");
    if !model.is_object(){return Err(fail("not an object"));}
    let file=model["file"].as_str().filter(|f|!f.is_empty()&&!f.contains(['/','\\',':'])&&*f!=".."&&f.ends_with(".gguf")).ok_or_else(||fail("file name"))?.to_owned();
    let size=model["bytes"].as_u64().filter(|b|*b>0).ok_or_else(||fail("size"))?;
    let digest=model["sha256"].as_str().filter(|d|is_sha256(d)).ok_or_else(||fail("digest"))?.to_owned();
    let name=model["name"].as_str().filter(|n|!n.is_empty()).unwrap_or(&file).to_owned();
    let pack=&model["pack"];
    if !pack.is_object(){return Ok(Some(Manifest{file,bytes:size,sha256:digest,name,directory,parts:Vec::new(),release_page:None}));}
    let list=pack["parts"].as_array().filter(|p|!p.is_empty()&&p.len()<=MAX_PARTS).ok_or_else(||fail("part list"))?;
    let mut start=0u64;let mut parts=Vec::new();
    for (index,part) in list.iter().enumerate(){
        let url=part["url"].as_str().filter(|u|u.starts_with("https://")||(allow_http&&u.starts_with("http://"))).ok_or_else(||fail(&format!("part {} address",index+1)))?;
        let bytes=part["bytes"].as_u64().filter(|b|*b>0).ok_or_else(||fail(&format!("part {} size",index+1)))?;
        let sha=part["sha256"].as_str().filter(|d|is_sha256(d)).ok_or_else(||fail(&format!("part {} digest",index+1)))?;
        parts.push(Part{url:url.to_owned(),bytes,sha256:sha.to_owned(),start});
        start=start.checked_add(bytes).ok_or_else(||fail("part sizes"))?;
    }
    if start!=size{return Err(fail("the parts do not add up to the model size"));}
    let release_page=pack["release_page"].as_str().filter(|p|p.starts_with("https://github.com/")&&!p.chars().any(char::is_whitespace)).map(str::to_owned);
    Ok(Some(Manifest{file,bytes:size,sha256:digest,name,directory,parts,release_page}))
}

pub struct Digests{pub whole:String,pub parts:Vec<String>,pub bytes:u64}

/// One sequential SHA-256 pass over a file: per-part digests and the whole-file digest, with progress.
/// Returns `Ok(None)` when cancelled.
pub fn digest_file(path:&Path,parts:&[Part],mut progress:impl FnMut(u64),cancel:&AtomicBool)->std::io::Result<Option<Digests>>{
    let mut file=fs::File::open(path)?;let mut whole=Sha256::new();
    let mut hashes:Vec<Sha256>=parts.iter().map(|_|Sha256::new()).collect();
    let mut buffer=vec![0u8;4*1024*1024];let (mut offset,mut part)=(0u64,0usize);
    loop{
        if cancel.load(Ordering::Acquire){return Ok(None);}
        let n=file.read(&mut buffer)?;if n==0{break;}
        let chunk=&buffer[..n];whole.update(chunk);
        let mut at=0usize;
        while at<n&&part<parts.len(){
            let end=parts[part].start+parts[part].bytes;
            let take=((n-at) as u64).min(end.saturating_sub(offset)) as usize;
            hashes[part].update(&chunk[at..at+take]);at+=take;offset+=take as u64;
            if offset>=end{part+=1;}
        }
        offset+=(n-at) as u64;progress(offset);
    }
    Ok(Some(Digests{whole:hex(whole.finalize().as_slice()),parts:hashes.into_iter().map(|h|hex(h.finalize().as_slice())).collect(),bytes:offset}))
}
fn hex(bytes:&[u8])->String{bytes.iter().map(|b|format!("{b:02x}")).collect()}

/// A download failure; `retry` failures are retried automatically with backoff.
#[derive(Debug)]
struct Failure{message:String,retry:bool}
impl Failure{
    fn stop(message:impl Into<String>)->Self{Self{message:message.into(),retry:false}}
    fn retry(message:impl Into<String>)->Self{Self{message:message.into(),retry:true}}
}
fn local(error:std::io::Error)->Failure{
    use std::io::ErrorKind::*;
    match error.kind(){
        PermissionDenied|ReadOnlyFilesystem=>Failure::stop("NetSec cannot write to its install folder. Reinstall NetSec for your own user account, or download the model file from GitHub and place it there yourself."),
        StorageFull=>Failure::stop("The disk is full. Free some space and try again."),
        _ if error.raw_os_error()==Some(112)=>Failure::stop("The disk is full. Free some space and try again."),
        _=>Failure::stop(format!("The download was interrupted: {}",truncate(&error.to_string(),300))),
    }
}
fn truncate(text:&str,limit:usize)->String{text.chars().take(limit).collect()}

pub struct Config{pub runtime_root:PathBuf,pub data_dir:PathBuf,pub allow_http:bool,pub allowed_hosts:Vec<String>,pub retry_delays:Vec<Duration>}
impl Config{
    pub fn new(runtime_root:PathBuf,data_dir:PathBuf)->Self{
        Self{runtime_root,data_dir,allow_http:false,allowed_hosts:GITHUB_HOSTS.iter().map(|h|h.to_string()).collect(),
            retry_delays:RETRY_SECONDS.iter().map(|s|Duration::from_secs(*s)).collect()}
    }
}

struct Files{target:PathBuf,staging:PathBuf,progress:PathBuf,marker:PathBuf}

struct Inner{
    config:Config,manifest:Option<Manifest>,manifest_error:Option<String>,files:Option<Files>,
    state:Mutex<Snapshot>,last_emit:Mutex<Instant>,notify:Box<dyn Fn()+Send+Sync>,
    worker:Mutex<Option<(JoinHandle<()>,Arc<AtomicBool>)>>,agent:ureq::Agent,
}

/// The language pack's state and its download worker. Cloning shares the same pack.
#[derive(Clone)]
pub struct LanguagePack(Arc<Inner>);

impl LanguagePack{
    pub fn new(config:Config,notify:impl Fn()+Send+Sync+'static)->Self{
        let (manifest,manifest_error)=match read_manifest(&config.runtime_root,config.allow_http){Ok(m)=>(m,None),Err(e)=>(None,Some(e))};
        let files=manifest.as_ref().map(|m|{
            let target=m.directory.join(&m.file);
            Files{staging:PathBuf::from(format!("{}.partial",target.display())),progress:PathBuf::from(format!("{}.partial.json",target.display())),
                marker:config.data_dir.join("language-pack.json"),target}
        });
        let state=Snapshot{status:Status::Checking,received:0,total:manifest.as_ref().map_or(0,|m|m.bytes),speed:0.0,eta:None,error:String::new(),
            verifying:0.0,intent:None,name:manifest.as_ref().map_or(String::new(),|m|m.name.clone()),
            downloadable:manifest.as_ref().is_some_and(|m|!m.parts.is_empty()),release_page:manifest.as_ref().and_then(|m|m.release_page.clone()),
            parts:manifest.as_ref().map_or(Vec::new(),|m|m.parts.iter().map(|p|p.bytes).collect())};
        let agent=agent();
        Self(Arc::new(Inner{config,manifest,manifest_error,files,state:Mutex::new(state),last_emit:Mutex::new(Instant::now()),
            notify:Box::new(notify),worker:Mutex::new(None),agent}))
    }

    pub fn snapshot(&self)->Snapshot{self.0.state.lock().unwrap_or_else(|e|e.into_inner()).clone()}
    pub fn release_page(&self)->Option<String>{self.0.manifest.as_ref().and_then(|m|m.release_page.clone())}
    pub fn model_path(&self)->Option<PathBuf>{self.0.files.as_ref().map(|f|f.target.clone())}

    /// True while a download worker is alive (including one that is stopping).
    pub fn running(&self)->bool{
        self.0.worker.lock().unwrap_or_else(|e|e.into_inner()).as_ref().is_some_and(|(handle,_)|!handle.is_finished())
    }

    fn update(&self,force:bool,change:impl FnOnce(&mut Snapshot)){
        change(&mut self.0.state.lock().unwrap_or_else(|e|e.into_inner()));
        let mut last=self.0.last_emit.lock().unwrap_or_else(|e|e.into_inner());
        if force||last.elapsed()>=Duration::from_millis(150){*last=Instant::now();drop(last);(self.0.notify)();}
    }
    /// Worker progress: ignored once the run is cancelled, so a pause is never overwritten by a late update.
    fn progress(&self,cancel:&AtomicBool,force:bool,change:impl FnOnce(&mut Snapshot)){
        if !cancel.load(Ordering::Acquire){self.update(force,change);}
    }

    /// Decides what the boot screen shows: installed, missing, damaged, partial (resumable) or unavailable.
    /// Blocking: hashes the model when it has not been verified on this device before.
    pub fn inspect(&self)->Status{
        let (Some(manifest),Some(files))=(&self.0.manifest,&self.0.files) else{
            let error=self.0.manifest_error.clone().unwrap_or_else(||"This build has no language model configured.".into());
            self.update(true,|s|{s.status=Status::Unavailable;s.error=error;});
            return Status::Unavailable;
        };
        let intent=read_json(&files.progress).filter(|p|p["sha256"]==manifest.sha256.as_str()).and_then(|p|serde_json::from_value::<Intent>(p["intent"].clone()).ok());
        let partial=size(&files.staging);let existing=size(&files.target);
        if let (Some(existing),None)=(existing,partial){
            if existing==manifest.bytes&&self.verified_before(existing){
                self.update(true,|s|{s.status=Status::Installed;s.received=existing;s.error.clear();s.intent=None;});
                return Status::Installed;
            }
            if existing==manifest.bytes&&self.verify_installed(){return Status::Installed;}
            self.forget();
            self.update(true,|s|{s.status=Status::Damaged;s.received=0;s.error="The language pack on this device is damaged or incomplete.".into();s.intent=intent;});
            return Status::Damaged;
        }
        if partial.is_some()||intent.is_some(){
            let received=partial.unwrap_or(0).min(manifest.bytes);
            self.update(true,|s|{s.status=Status::Partial;s.received=received;s.error.clear();s.intent=Some(intent.unwrap_or(Intent::Paused));});
            return Status::Partial;
        }
        self.update(true,|s|{s.status=Status::Missing;s.received=0;s.error.clear();s.intent=None;});
        Status::Missing
    }

    fn verified_before(&self,bytes:u64)->bool{
        let (Some(manifest),Some(files))=(&self.0.manifest,&self.0.files) else{return false};
        let (Some(marker),Some(modified))=(read_json(&files.marker),modified_ms(&files.target)) else{return false};
        marker["path"]==files.target.display().to_string()&&marker["sha256"]==manifest.sha256.as_str()&&marker["bytes"]==bytes
            &&marker["mtimeMs"].as_f64().is_some_and(|m|(m-modified).abs()<1.0)
    }
    fn remember(&self)->std::io::Result<()>{
        let (Some(manifest),Some(files))=(&self.0.manifest,&self.0.files) else{return Ok(())};
        let bytes=fs::metadata(&files.target)?.len();
        let marker=json!({"path":files.target.display().to_string(),"sha256":manifest.sha256,"bytes":bytes,"mtimeMs":modified_ms(&files.target),"verifiedAt":crate::usage::now_iso()});
        crate::paths::write_atomic(&files.marker,marker.to_string().as_bytes())
    }
    fn forget(&self){if let Some(files)=&self.0.files{let _=fs::remove_file(&files.marker);}}

    fn verify_installed(&self)->bool{
        let (Some(manifest),Some(files))=(&self.0.manifest,&self.0.files) else{return false};
        self.update(true,|s|{s.status=Status::Verifying;s.verifying=0.0;});
        let total=manifest.bytes.max(1) as f32;let never=AtomicBool::new(false);
        let digest=digest_file(&files.target,&[],|done|self.update(false,|s|s.verifying=done as f32/total),&never);
        if !matches!(digest,Ok(Some(ref d)) if d.whole==manifest.sha256){return false;}
        let _=self.remember();
        self.update(true,|s|{s.status=Status::Installed;s.received=manifest.bytes;s.verifying=1.0;s.error.clear();s.intent=None;});
        true
    }

    /// Starts or resumes the download on a worker thread; does nothing while one runs.
    pub fn download(&self){
        if !self.0.manifest.as_ref().is_some_and(|m|!m.parts.is_empty()){return;}
        let mut worker=self.0.worker.lock().unwrap_or_else(|e|e.into_inner());
        let previous=match worker.take(){
            Some((handle,cancel)) if !handle.is_finished()&&!cancel.load(Ordering::Acquire)=>{*worker=Some((handle,cancel));return;}
            Some((handle,_))=>Some(handle),
            None=>None,
        };
        let cancel=Arc::new(AtomicBool::new(false));let owned=self.clone();let flag=cancel.clone();
        self.update(true,|s|{s.status=Status::Downloading;s.error.clear();s.intent=Some(Intent::Download);});
        let handle=std::thread::Builder::new().name("netsec-language-pack".into()).spawn(move||{
            // A stopping worker still owns the partial file; wait for it before writing.
            if let Some(previous)=previous{let _=previous.join();}
            owned.run(&flag);
        }).expect("start the language pack worker");
        *worker=Some((handle,cancel));
    }

    /// Stops the download and remembers the choice; the next launch offers Resume instead of resuming by itself.
    pub fn pause(&self){
        self.save_intent(Intent::Paused);
        self.halt();
        if self.snapshot().status!=Status::Installed{
            self.update(true,|s|{s.status=Status::Paused;s.intent=Some(Intent::Paused);s.speed=0.0;s.eta=None;});
        }
    }

    /// Stops the download for app exit but keeps the intent, so the next launch resumes by itself.
    /// Waits up to `limit` for the worker to finish writing.
    pub fn suspend(&self,limit:Duration){
        self.halt();
        let started=Instant::now();
        while self.running()&&started.elapsed()<limit{std::thread::sleep(Duration::from_millis(20));}
    }

    fn halt(&self){if let Some((_,cancel))=self.0.worker.lock().unwrap_or_else(|e|e.into_inner()).as_ref(){cancel.store(true,Ordering::Release);}}

    /// Blocks until the current worker ends; returns the final status (tests and shutdown).
    pub fn wait(&self)->Status{
        let handle=self.0.worker.lock().unwrap_or_else(|e|e.into_inner()).take();
        if let Some((handle,cancel))=handle{let _=handle.join();drop(cancel);}
        self.snapshot().status
    }

    fn save_intent(&self,intent:Intent){
        let (Some(manifest),Some(files))=(&self.0.manifest,&self.0.files) else{return};
        let _=crate::paths::write_atomic(&files.progress,json!({"version":1,"sha256":manifest.sha256,"intent":intent}).to_string().as_bytes());
    }

    fn run(&self,cancel:&AtomicBool){
        let (Some(manifest),Some(files))=(&self.0.manifest,&self.0.files) else{return};
        let result=(||->Result<(),Failure>{
            fs::create_dir_all(&manifest.directory).map_err(local)?;
            self.save_intent(Intent::Download);
            if size(&files.target).is_some(){
                // Only a file already judged damaged reaches here; a verified model never starts a download.
                self.forget();fs::remove_file(&files.target).map_err(local)?;
            }
            for round in 0..MAX_VERIFY_ROUNDS{
                let on_disk=size(&files.staging).unwrap_or(0);
                if on_disk>manifest.bytes{set_len(&files.staging,manifest.bytes)?;}
                let mut received=on_disk.min(manifest.bytes);
                self.check_space(manifest.bytes-received)?;
                self.progress(cancel,true,|s|{s.status=Status::Downloading;s.received=received;s.error.clear();s.intent=Some(Intent::Download);s.speed=0.0;s.eta=None;});
                for part in &manifest.parts{
                    if received>=part.start+part.bytes{continue;}
                    received=self.fetch_part(part,received,cancel)?;
                    if cancel.load(Ordering::Acquire){return Ok(());}
                }
                self.progress(cancel,true,|s|{s.status=Status::Verifying;s.verifying=0.0;s.speed=0.0;s.eta=None;});
                let total=manifest.bytes.max(1) as f32;
                let Some(digest)=digest_file(&files.staging,&manifest.parts,|done|self.progress(cancel,false,|s|s.verifying=done as f32/total),cancel).map_err(local)? else{return Ok(())};
                let bad=manifest.parts.iter().zip(&digest.parts).find(|(part,hash)|part.sha256!=**hash).map(|(part,_)|part.start);
                if bad.is_none()&&digest.whole==manifest.sha256&&digest.bytes==manifest.bytes{
                    crate::paths::replace(&files.staging,&files.target).map_err(local)?;
                    let _=self.remember();let _=fs::remove_file(&files.progress);
                    self.update(true,|s|{s.status=Status::Installed;s.received=manifest.bytes;s.verifying=1.0;s.error.clear();s.intent=None;s.speed=0.0;s.eta=None;});
                    return Ok(());
                }
                if round+1<MAX_VERIFY_ROUNDS{
                    // Keep the parts that passed; fetch the failed part (and everything after it) again.
                    set_len(&files.staging,bad.unwrap_or(0))?;
                }
            }
            Err(Failure::stop("The downloaded language pack failed its integrity check several times. Try again later, or download it from GitHub."))
        })();
        if cancel.load(Ordering::Acquire){return;}
        if let Err(failure)=result{self.update(true,|s|{s.status=Status::Failed;s.error=failure.message;s.speed=0.0;s.eta=None;});}
    }

    fn check_space(&self,needed:u64)->Result<(),Failure>{
        let Some(manifest)=&self.0.manifest else{return Ok(())};
        if needed==0{return Ok(());}
        if let Some(free)=crate::platform::free_space(&manifest.directory){
            if free<needed+DISK_MARGIN{
                let gb=|v:u64|format!("{:.1}",v as f64/1e9);
                return Err(Failure::stop(format!("Not enough disk space: the language pack needs {} GB more, and {} GB is free.",gb(needed+DISK_MARGIN),gb(free))));
            }
        }
        Ok(())
    }

    fn check_address(&self,url:&str)->Result<(),Failure>{
        let refused=|host:&str|Failure::stop(format!("Refusing to download from {host}: not an approved GitHub address."));
        let uri:ureq::http::Uri=url.parse().map_err(|_|Failure::stop("The download address is invalid."))?;
        let host=uri.host().unwrap_or("");
        let secure=match uri.scheme_str(){Some("https")=>true,Some("http")=>self.0.config.allow_http,_=>false};
        if !secure||!self.0.config.allowed_hosts.iter().any(|h|h==host){return Err(refused(host));}
        Ok(())
    }

    /// Downloads one part from `received` onwards, retrying network failures; returns the new byte count.
    fn fetch_part(&self,part:&Part,mut received:u64,cancel:&AtomicBool)->Result<u64,Failure>{
        let files=self.0.files.as_ref().expect("pack files");
        let end=part.start+part.bytes;let delays=&self.0.config.retry_delays;let mut attempt=0usize;
        while received<end{
            if cancel.load(Ordering::Acquire){return Ok(received);}
            let before=received;
            match self.fetch_once(part,received,cancel){
                Ok(next)=>{received=next;if received>before{attempt=0;}}
                Err(failure)=>{
                    // The partial file is the source of truth: bytes written before the failure are resumed.
                    received=size(&files.staging).unwrap_or(part.start).clamp(part.start,end);
                    if cancel.load(Ordering::Acquire){return Ok(received);}
                    if !failure.retry{return Err(failure);}
                    if received>before{attempt=0;}
                    if attempt>=delays.len(){return Err(Failure::stop("The download kept failing. Check your internet connection, then press Retry; it continues from where it stopped."));}
                    let wait=delays[attempt];attempt+=1;
                    let message=format!("Connection lost. Retrying in {} s (attempt {attempt} of {})…",wait.as_secs_f64().round() as u64,delays.len());
                    self.progress(cancel,true,|s|{s.status=Status::Retrying;s.error=message;s.speed=0.0;s.eta=None;s.received=received;});
                    let until=Instant::now()+wait;
                    while Instant::now()<until&&!cancel.load(Ordering::Acquire){std::thread::sleep(Duration::from_millis(20).min(wait));}
                    self.progress(cancel,true,|s|{s.status=Status::Downloading;s.error.clear();});
                }
            }
        }
        Ok(received)
    }

    /// Requests `url`, following redirects only to approved addresses, checked before each connection.
    fn request(&self,url:&str,range:Option<&str>)->Result<ureq::http::Response<ureq::Body>,Failure>{
        let mut url=url.to_owned();
        for _ in 0..=MAX_REDIRECTS{
            self.check_address(&url)?;
            let mut request=self.0.agent.get(&url).header("Cache-Control","no-store");
            if let Some(range)=range{request=request.header("Range",range);}
            let response=request.call().map_err(network)?;
            let status=response.status().as_u16();
            if !matches!(status,301|302|303|307|308){return Ok(response);}
            let location=response.headers().get("location").and_then(|v|v.to_str().ok()).ok_or_else(||Failure::retry("GitHub sent a redirect without an address."))?;
            url=resolve(&url,location)?;
        }
        Err(Failure::stop("GitHub redirected too many times."))
    }

    fn fetch_once(&self,part:&Part,received:u64,cancel:&AtomicBool)->Result<u64,Failure>{
        let files=self.0.files.as_ref().expect("pack files");let manifest=self.0.manifest.as_ref().expect("pack manifest");
        let offset=received-part.start;let end=part.start+part.bytes;
        let range=(offset>0).then(||format!("bytes={offset}-{}",part.bytes-1));
        let response=self.request(&part.url,range.as_deref())?;
        let status=response.status().as_u16();
        let start=match status{
            404|403|410=>return Err(Failure::stop("The language pack was not found on GitHub. Open the GitHub page to download it yourself.")),
            416 if offset>=part.bytes=>return Ok(end),
            408|429=>return Err(Failure::retry(format!("GitHub answered {status}."))),
            s if s>=500=>return Err(Failure::retry(format!("GitHub answered {status}."))),
            206=>{
                let header=response.headers().get("content-range").and_then(|v|v.to_str().ok()).unwrap_or("");
                if content_range_start(header)!=Some(offset){return Err(Failure::retry("GitHub returned an unexpected byte range."));}
                received
            }
            // The server ignored the Range request: restart this part from its first byte.
            200=>part.start,
            s if (400..500).contains(&s)=>return Err(Failure::stop(format!("GitHub answered {status}."))),
            _=>return Err(Failure::retry(format!("GitHub answered {status}."))),
        };
        let mut file=fs::OpenOptions::new().create(true).write(true).truncate(false).open(&files.staging).map_err(local)?;
        file.set_len(start).map_err(local)?;file.seek(SeekFrom::Start(start)).map_err(local)?;
        let mut reader=response.into_body().into_reader();
        let mut buffer=vec![0u8;256*1024];let mut done=start;let mut window:VecDeque<(Instant,u64)>=VecDeque::new();
        loop{
            if cancel.load(Ordering::Acquire){let _=file.flush();return Ok(done);}
            let n=match reader.read(&mut buffer){Ok(n)=>n,Err(_)=>{let _=file.flush();return Err(Failure::retry("Connection lost."));}};
            if n==0{break;}
            if done+n as u64>end{
                drop(file);set_len(&files.staging,part.start)?;
                return Err(Failure::retry("GitHub sent more data than expected; restarting this part."));
            }
            file.write_all(&buffer[..n]).map_err(local)?;done+=n as u64;
            let now=Instant::now();window.push_back((now,done));
            while window.len()>2&&now.duration_since(window[0].0)>Duration::from_secs(5){window.pop_front();}
            let span=now.duration_since(window[0].0).as_secs_f64();
            let previous=self.snapshot().speed;
            let speed=if span>0.5{(done-window[0].1) as f64/span}else{previous};
            let eta=(speed>0.0).then(||((manifest.bytes-done) as f64/speed).round() as u64);
            self.progress(cancel,false,|s|{s.status=Status::Downloading;s.received=done;s.speed=speed;s.eta=eta;s.error.clear();});
        }
        file.flush().map_err(local)?;
        if done<end&&!cancel.load(Ordering::Acquire){return Err(Failure::retry("The connection closed early."));}
        self.progress(cancel,true,|s|s.received=done);
        Ok(done)
    }
}

fn agent()->ureq::Agent{
    use ureq::tls::{RootCerts,TlsConfig,TlsProvider};
    ureq::Agent::config_builder()
        .http_status_as_error(false).max_redirects(0).max_redirects_will_error(false)
        .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build())
        .proxy(ureq::Proxy::try_from_env())
        .timeout_connect(Some(Duration::from_secs(20))).timeout_recv_response(Some(Duration::from_secs(30)))
        // A stalled connection fails after 30 s without data and is retried from the bytes on disk.
        .timeout_per_read(Some(Duration::from_secs(30)))
        .user_agent("NetSec-desktop").build().into()
}

fn network(error:ureq::Error)->Failure{Failure::retry(format!("Connection lost ({}).",truncate(&error.to_string(),200)))}

fn resolve(base:&str,location:&str)->Result<String,Failure>{
    if location.starts_with("https://")||location.starts_with("http://"){return Ok(location.to_owned());}
    let uri:ureq::http::Uri=base.parse().map_err(|_|Failure::stop("The download address is invalid."))?;
    match (uri.scheme_str(),uri.authority(),location.starts_with('/')){
        (Some(scheme),Some(authority),true)=>Ok(format!("{scheme}://{authority}{location}")),
        _=>Err(Failure::stop("GitHub sent a redirect NetSec cannot follow.")),
    }
}

/// The first byte of a `Content-Range: bytes a-b/c` header.
fn content_range_start(header:&str)->Option<u64>{
    let rest=header.strip_prefix("bytes ")?;let (range,_total)=rest.split_once('/')?;let (first,last)=range.split_once('-')?;
    let (first,last)=(first.parse::<u64>().ok()?,last.parse::<u64>().ok()?);(first<=last).then_some(first)
}

fn size(path:&Path)->Option<u64>{fs::metadata(path).ok().filter(|m|m.is_file()).map(|m|m.len())}
fn set_len(path:&Path,length:u64)->Result<(),Failure>{
    match fs::OpenOptions::new().write(true).open(path){Ok(file)=>file.set_len(length).map_err(local),Err(e) if e.kind()==std::io::ErrorKind::NotFound=>Ok(()),Err(e)=>Err(local(e))}
}
fn read_json(path:&Path)->Option<Value>{
    let bytes=fs::read(path).ok()?;if bytes.len()>64*1024{return None;}
    serde_json::from_slice::<Value>(&bytes).ok().filter(Value::is_object)
}
fn modified_ms(path:&Path)->Option<f64>{
    let modified=fs::metadata(path).ok()?.modified().ok()?;
    Some(modified.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs_f64()*1000.0)
}

#[cfg(test)]#[path="pack_tests.rs"]mod tests;
