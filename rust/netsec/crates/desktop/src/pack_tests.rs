//! Language-pack tests against a local stand-in for the GitHub release (ported from the Electron tests).
use super::*;
use std::{io::{BufRead,BufReader},net::{TcpListener,TcpStream},sync::atomic::AtomicUsize};

fn model()->Vec<u8>{
    // Deterministic pseudo-random bytes (xorshift), so failures reproduce.
    let mut x=0x9e37_79b9_7f4a_7c15u64;
    (0..300_000).map(|_|{x^=x<<13;x^=x>>7;x^=x<<17;(x>>24) as u8}).collect()
}
const SPLIT:usize=120_000;
fn sha(bytes:&[u8])->String{hex(Sha256::digest(bytes).as_slice())}

#[derive(Default,Clone)]
struct Plan{status:Option<u16>,corrupt:bool,ignore_range:bool,drop_after:Option<usize>,redirect:Option<String>}
#[derive(Default)]
struct Counts{requests:AtomicUsize,ranged:AtomicUsize}

struct Site{base:String,counts:Arc<Counts>,stop:Arc<AtomicBool>,port:u16}
impl Drop for Site{fn drop(&mut self){self.stop.store(true,Ordering::Release);let _=TcpStream::connect(("127.0.0.1",self.port));}}

type Behave=dyn Fn(usize,Option<&str>,&Counts)->Plan+Send+Sync;

fn server(behave:impl Fn(usize,Option<&str>,&Counts)->Plan+Send+Sync+'static)->Site{
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let port=listener.local_addr().unwrap().port();
    let counts=Arc::new(Counts::default());let stop=Arc::new(AtomicBool::new(false));
    let behave:Arc<Behave>=Arc::new(behave);let data=Arc::new(model());
    let (c,s)=(counts.clone(),stop.clone());
    std::thread::spawn(move||for socket in listener.incoming(){
        if s.load(Ordering::Acquire){return;}
        let Ok(socket)=socket else{continue};
        let (behave,counts,data)=(behave.clone(),c.clone(),data.clone());
        std::thread::spawn(move||{let _=serve(socket,&*behave,&counts,&data);});
    });
    Site{base:format!("http://127.0.0.1:{port}"),counts,stop,port}
}

fn serve(mut socket:TcpStream,behave:&Behave,counts:&Counts,data:&[u8])->std::io::Result<()>{
    let mut reader=BufReader::new(socket.try_clone()?);let mut line=String::new();reader.read_line(&mut line)?;
    let path=line.split_whitespace().nth(1).unwrap_or("/").to_owned();let mut range=None;
    loop{let mut header=String::new();reader.read_line(&mut header)?;let header=header.trim_end();if header.is_empty(){break;}
        if let Some((name,value))=header.split_once(':'){if name.eq_ignore_ascii_case("range"){range=Some(value.trim().to_owned());}}}
    counts.requests.fetch_add(1,Ordering::SeqCst);
    let index=path.strip_prefix("/part").and_then(|v|v.parse::<usize>().ok()).filter(|i|*i<2);
    let Some(index)=index else{return write!(socket,"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");};
    let plan=behave(index,range.as_deref(),counts);
    if let Some(target)=plan.redirect{return write!(socket,"HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");}
    if let Some(status)=plan.status{return write!(socket,"HTTP/1.1 {status} X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");}
    let mut body=if index==0{data[..SPLIT].to_vec()}else{data[SPLIT..].to_vec()};
    if plan.corrupt{body[10]^=0xff;}
    let requested=range.as_deref().and_then(|r|r.strip_prefix("bytes=")).and_then(|r|r.split('-').next()).and_then(|v|v.parse::<usize>().ok());
    let (status,start)=match requested{Some(start) if !plan.ignore_range=>{counts.ranged.fetch_add(1,Ordering::SeqCst);(206,start)},_=>(200,0)};
    let slice=&body[start..];
    let mut head=format!("HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n",slice.len());
    if status==206{head.push_str(&format!("Content-Range: bytes {start}-{}/{}\r\n",body.len()-1,body.len()));}
    head.push_str("\r\n");socket.write_all(head.as_bytes())?;
    if let Some(limit)=plan.drop_after{socket.write_all(&slice[..limit])?;socket.flush()?;std::thread::sleep(Duration::from_millis(20));return Ok(());}
    socket.write_all(slice)
}

/// Writes `artifacts/llm/model.json` pointing at `base`; returns the model path.
fn install(root:&Path,base:&str,extra:Value)->PathBuf{
    let data=model();let directory=root.join("artifacts/llm");fs::create_dir_all(&directory).unwrap();
    let mut description=json!({"name":"test model","file":"m.gguf","bytes":data.len(),"sha256":sha(&data),"prompt_template":"{system}{user}",
        "pack":{"release_page":"https://github.com/example/NetSec/releases/tag/language-pack-1",
            "parts":[{"url":format!("{base}/part0"),"bytes":SPLIT,"sha256":sha(&data[..SPLIT])},{"url":format!("{base}/part1"),"bytes":data.len()-SPLIT,"sha256":sha(&data[SPLIT..])}]}});
    if let (Value::Object(target),Value::Object(extra))=(&mut description,extra){target.extend(extra);}
    fs::write(directory.join("model.json"),description.to_string()).unwrap();
    directory.join("m.gguf")
}

fn pack(root:&Path,data:&Path,delays_ms:&[u64])->LanguagePack{
    LanguagePack::new(Config{runtime_root:root.into(),data_dir:data.into(),allow_http:true,allowed_hosts:vec!["127.0.0.1".into()],
        retry_delays:delays_ms.iter().map(|m|Duration::from_millis(*m)).collect()},||{})
}
fn fast(root:&Path,data:&Path)->LanguagePack{pack(root,data,&[10,10,10])}
fn download(owned:&LanguagePack)->Status{owned.download();owned.wait()}
fn wait_for(owned:&LanguagePack,status:Status){
    let started=Instant::now();
    while owned.snapshot().status!=status{assert!(started.elapsed()<Duration::from_secs(10),"never reached {status:?}: {:?}",owned.snapshot());std::thread::sleep(Duration::from_millis(5));}
}
fn dirs()->(tempfile::TempDir,tempfile::TempDir){(tempfile::tempdir().unwrap(),tempfile::tempdir().unwrap())}
fn partial(target:&Path)->PathBuf{PathBuf::from(format!("{}.partial",target.display()))}

#[test]fn downloads_parts_verifies_and_installs(){
    let site=server(|_,_,_|Plan::default());let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    let owned=fast(root.path(),data.path());
    assert_eq!(owned.inspect(),Status::Missing);
    assert_eq!(download(&owned),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
    assert!(!partial(&target).exists()&&!PathBuf::from(format!("{}.partial.json",target.display())).exists(),"no leftovers");
    assert_eq!(fast(root.path(),data.path()).inspect(),Status::Installed,"the next launch trusts the verified marker");
}

#[test]fn resumes_with_range_after_a_dropped_connection(){
    let dropped=AtomicBool::new(false);
    let site=server(move|index,_,_|if index==1&&!dropped.swap(true,Ordering::SeqCst){Plan{drop_after:Some(50_000),..Default::default()}}else{Plan::default()});
    let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    assert_eq!(download(&fast(root.path(),data.path())),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
    assert_eq!(site.counts.ranged.load(Ordering::SeqCst),1,"the retry asked only for the missing bytes");
}

#[test]fn close_and_resume(){
    let site=server(|index,_,_|if index==1{Plan{drop_after:Some(30_000),..Default::default()}}else{Plan::default()});
    let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    let first=pack(root.path(),data.path(),&[5000]);first.download();
    wait_for(&first,Status::Retrying);
    first.suspend(Duration::from_secs(5)); // the app closes while waiting to retry
    assert!(!first.running());
    let kept=fs::metadata(partial(&target)).unwrap().len();
    assert!((150_000..300_000).contains(&kept),"kept {kept} bytes");
    drop(site);
    let healthy=server(|_,_,_|Plan::default());install(root.path(),&healthy.base,json!({}));
    let second=fast(root.path(),data.path());
    assert_eq!(second.inspect(),Status::Partial);
    assert_eq!(second.snapshot().intent,Some(Intent::Download),"an interrupted download resumes by itself");
    assert_eq!(second.snapshot().received,kept);
    assert_eq!(download(&second),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
}

#[test]fn pause_is_remembered(){
    let site=server(|index,_,_|if index==1{Plan{drop_after:Some(20_000),..Default::default()}}else{Plan::default()});
    let (root,data)=dirs();install(root.path(),&site.base,json!({}));
    let owned=pack(root.path(),data.path(),&[5000]);owned.download();
    wait_for(&owned,Status::Retrying);
    owned.pause();owned.wait();
    assert_eq!(owned.snapshot().status,Status::Paused);
    let next=fast(root.path(),data.path());
    assert_eq!(next.inspect(),Status::Partial);
    assert_eq!(next.snapshot().intent,Some(Intent::Paused));
}

#[test]fn pause_then_resume_finishes(){
    let dropped=AtomicBool::new(false);
    let site=server(move|index,_,_|if index==1&&!dropped.swap(true,Ordering::SeqCst){Plan{drop_after:Some(20_000),..Default::default()}}else{Plan::default()});
    let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    let owned=pack(root.path(),data.path(),&[5000]);owned.download();
    wait_for(&owned,Status::Retrying);owned.pause();
    assert_eq!(owned.snapshot().status,Status::Paused);
    // Resume at once, while the paused worker may still be stopping; the new run waits for it, then continues.
    assert_eq!(download(&owned),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
    assert_eq!(site.counts.ranged.load(Ordering::SeqCst),1,"resumed from the bytes on disk");
}

#[test]fn ignored_range_restarts_part(){
    let dropped=AtomicBool::new(false);
    let site=server(move|index,range,_|{
        if index==1&&!dropped.swap(true,Ordering::SeqCst){return Plan{drop_after:Some(40_000),..Default::default()};}
        Plan{ignore_range:range.is_some(),..Default::default()}
    });
    let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    assert_eq!(download(&fast(root.path(),data.path())),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
}

#[test]fn digest_failure_refetches_part(){
    let corrupted=AtomicBool::new(false);
    let site=server(move|index,_,_|Plan{corrupt:index==1&&!corrupted.swap(true,Ordering::SeqCst),..Default::default()});
    let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    assert_eq!(download(&fast(root.path(),data.path())),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
    assert_eq!(site.counts.requests.load(Ordering::SeqCst),3,"part 1 once, part 2 twice");
}

#[test]fn deleted_and_damaged(){
    let site=server(|_,_,_|Plan::default());let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    assert_eq!(download(&fast(root.path(),data.path())),Status::Installed);
    fs::remove_file(&target).unwrap();
    assert_eq!(fast(root.path(),data.path()).inspect(),Status::Missing,"deleted model");
    let mut damaged=model();damaged[5]^=1;fs::write(&target,&damaged).unwrap();
    assert_eq!(fast(root.path(),data.path()).inspect(),Status::Damaged,"same size, wrong bytes");
    fs::write(&target,&model()[..1000]).unwrap();
    let owned=fast(root.path(),data.path());
    assert_eq!(owned.inspect(),Status::Damaged,"truncated");
    assert!(owned.snapshot().error.contains("damaged"));
    assert_eq!(download(&owned),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
}

#[test]fn edited_after_verification_is_damaged(){
    let site=server(|_,_,_|Plan::default());let (root,data)=dirs();let target=install(root.path(),&site.base,json!({}));
    assert_eq!(download(&fast(root.path(),data.path())),Status::Installed);
    std::thread::sleep(Duration::from_millis(30));
    let mut edited=model();edited[0]^=1;fs::write(&target,&edited).unwrap();
    assert_eq!(fast(root.path(),data.path()).inspect(),Status::Damaged,"the marker no longer matches the file");
}

#[test]fn not_found_and_foreign_host(){
    let site=server(|_,_,_|Plan{status:Some(404),..Default::default()});
    let (root,data)=dirs();install(root.path(),&site.base,json!({}));
    let owned=fast(root.path(),data.path());
    assert_eq!(download(&owned),Status::Failed);
    assert!(owned.snapshot().error.contains("not found on GitHub"),"{}",owned.snapshot().error);
    assert_eq!(site.counts.requests.load(Ordering::SeqCst),1);
    let strict=LanguagePack::new(Config{allow_http:true,retry_delays:vec![Duration::from_millis(10)],..Config::new(root.path().into(),data.path().into())},||{});
    assert_eq!(download(&strict),Status::Failed);
    assert!(strict.snapshot().error.contains("not an approved GitHub address"),"{}",strict.snapshot().error);
}

#[test]fn redirects_are_checked_before_connecting(){
    let site=server(|index,_,_|if index==0{Plan{redirect:Some("http://evil.example/part0".into()),..Default::default()}}else{Plan::default()});
    let (root,data)=dirs();install(root.path(),&site.base,json!({}));
    let owned=fast(root.path(),data.path());
    assert_eq!(download(&owned),Status::Failed);
    assert!(owned.snapshot().error.contains("Refusing to download from evil.example"),"{}",owned.snapshot().error);
    let follow=server(|_,range,counts|if counts.requests.load(Ordering::SeqCst)==1&&range.is_none(){Plan{redirect:Some("/part0".into()),..Default::default()}}else{Plan::default()});
    let (root,data)=dirs();let target=install(root.path(),&follow.base,json!({}));
    assert_eq!(download(&fast(root.path(),data.path())),Status::Installed);
    assert_eq!(fs::read(&target).unwrap(),model());
}

#[test]fn manifest_validation(){
    let root=tempfile::tempdir().unwrap();
    install(root.path(),"https://github.com/example",json!({}));
    assert_eq!(read_manifest(root.path(),false).unwrap().unwrap().parts.len(),2);
    install(root.path(),"https://github.com/example",json!({"bytes":300_001}));
    assert!(read_manifest(root.path(),false).unwrap_err().contains("add up"));
    install(root.path(),"http://github.com/example",json!({}));
    assert!(read_manifest(root.path(),false).unwrap_err().contains("address"));
    install(root.path(),"https://github.com/example",json!({"file":"..\\evil.gguf"}));
    assert!(read_manifest(root.path(),false).unwrap_err().contains("file name"));
    assert!(read_manifest(tempfile::tempdir().unwrap().path(),false).unwrap().is_none(),"no model.json means no pack");
    let unavailable=LanguagePack::new(Config::new(tempfile::tempdir().unwrap().path().into(),tempfile::tempdir().unwrap().path().into()),||{});
    assert_eq!(unavailable.inspect(),Status::Unavailable);
}

#[test]fn the_real_manifest_is_valid(){
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let manifest=read_manifest(&root,false).unwrap().expect("artifacts/llm/model.json");
    assert_eq!(manifest.parts.len(),2);assert!(manifest.release_page.unwrap().starts_with("https://github.com/"));
    for part in &manifest.parts{assert!(part.url.starts_with("https://github.com/"));}
}

/// Live network check, run by hand only: `cargo test -p netsec-desktop github_tls_probe -- --ignored --nocapture`.
/// Exercises SChannel TLS, the system proxy and GitHub's redirect to its asset host (which must pass the host check).
#[test]#[ignore]fn github_tls_probe(){
    let root=crate::paths::runtime_root().expect("development root");let data=tempfile::tempdir().unwrap();
    let pack=LanguagePack::new(Config::new(root.clone(),data.path().to_path_buf()),||{});
    let published="https://github.com/KingKartik9666/NetSec/releases/download/v0.6.2-windows/SHA256SUMS-0.6.2.txt";
    let response=pack.request(published,Some("bytes=0-63")).unwrap_or_else(|e|panic!("published asset: {}",e.message));
    println!("published asset: HTTP {}",response.status());
    assert!(matches!(response.status().as_u16(),200|206),"{}",response.status());
    let manifest=read_manifest(&root,false).unwrap().expect("pack manifest");
    let missing=pack.request(&manifest.parts[0].url,Some("bytes=0-63")).unwrap_or_else(|e|panic!("pack part: {}",e.message));
    println!("pack part 1: HTTP {}",missing.status());
}
