//! Authenticated loopback HTTP adapter. Domain and inference do not depend on axum.
use crate::application::Application;
use axum::{Router,Json,body::Body,extract::{State,Path,Query,DefaultBodyLimit,rejection::JsonRejection},http::{StatusCode,Request,HeaderMap,header},response::{IntoResponse,Response,sse::{Event,KeepAlive,Sse}},routing::{get,post},middleware::{self,Next}};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{path::PathBuf,sync::{Arc,atomic::Ordering},io::{BufRead,Write}};

#[derive(Clone)] struct Server {app:Arc<Application>,token:String,port:u16}
struct ApiError(StatusCode,String);
impl IntoResponse for ApiError{fn into_response(self)->Response{(self.0,Json(json!({"error":self.1,"status":"failed"}))).into_response()}}
impl From<String> for ApiError{fn from(v:String)->Self{Self(StatusCode::BAD_REQUEST,v)}}
fn payload<T>(body:Result<Json<T>,JsonRejection>)->Result<T,ApiError>{body.map(|v|v.0).map_err(|e|ApiError(e.status(),e.body_text()))}
fn equal(a:&str,b:&str)->bool{a.len()==b.len()&&a.as_bytes().iter().zip(b.as_bytes()).fold(0u8,|all,(a,b)|all|(a^b))==0}
fn cookie(headers:&HeaderMap)->Option<&str>{headers.get(header::COOKIE)?.to_str().ok()?.split(';').find_map(|v|v.trim().strip_prefix("netsec_session="))}
async fn protect(State(state):State<Server>,request:Request<Body>,next:Next)->Response{
    let host=request.headers().get(header::HOST).and_then(|v|v.to_str().ok()).unwrap_or("");
    if host!=format!("127.0.0.1:{}",state.port)&&host!=format!("localhost:{}",state.port){return ApiError(StatusCode::FORBIDDEN,"Only the owned loopback host is permitted".into()).into_response();}
    if let Some(origin)=request.headers().get(header::ORIGIN).and_then(|v|v.to_str().ok()){
        if origin!=format!("http://{host}"){return ApiError(StatusCode::FORBIDDEN,"Only requests from this local app are allowed".into()).into_response();}
    }
    if request.headers().get("sec-fetch-site").is_some_and(|v|v=="cross-site") {return ApiError(StatusCode::FORBIDDEN,"Cross-site local requests are refused".into()).into_response();}
    if request.uri().path()!="/bootstrap" {
        let supplied=request.headers().get("x-imdai-session").and_then(|v|v.to_str().ok()).or_else(||cookie(request.headers())).unwrap_or("");
        if !equal(supplied,&state.token){return ApiError(StatusCode::FORBIDDEN,"This analysis service belongs to the current desktop session".into()).into_response();}
    }
    // Consume a bounded rejected body so Windows clients receive the JSON 415
    // response instead of a reset caused by closing a connection with unread data.
    if request.method()==axum::http::Method::POST {
        let kind=request.headers().get(header::CONTENT_TYPE).and_then(|v|v.to_str().ok()).unwrap_or("");
        let mime=kind.split(';').next().unwrap_or("").trim();
        if mime!="application/json" && !(mime.starts_with("application/")&&mime.ends_with("+json")) {
            let status=if axum::body::to_bytes(request.into_body(),12*1024*1024).await.is_ok(){StatusCode::UNSUPPORTED_MEDIA_TYPE}else{StatusCode::PAYLOAD_TOO_LARGE};
            return ApiError(status,"Requests must contain bounded application/json data".into()).into_response();
        }
    }
    // Buffer every accepted POST body before the handler runs. Handlers without a body extractor
    // (job cancel, live stop, window actions) otherwise leave the client's `{}` unread, and Windows
    // resets such a connection before the client reads the response (intermittent WSAECONNABORTED).
    let request=if request.method()==axum::http::Method::POST {
        let (parts,body)=request.into_parts();
        match axum::body::to_bytes(body,12*1024*1024).await{
            Ok(bytes)=>Request::from_parts(parts,Body::from(bytes)),
            Err(_)=>return ApiError(StatusCode::PAYLOAD_TOO_LARGE,"Requests must contain bounded application/json data".into()).into_response(),
        }
    }else{request};
    let mut response=next.run(request).await;
    let headers=response.headers_mut();
    headers.insert("x-content-type-options","nosniff".parse().unwrap());headers.insert(header::CACHE_CONTROL,"no-store".parse().unwrap());
    headers.insert("content-security-policy","default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'".parse().unwrap());
    response
}
#[derive(Deserialize)]struct Bootstrap{session:String}
async fn bootstrap(State(state):State<Server>,Query(query):Query<Bootstrap>)->Response{
    if !equal(&query.session,&state.token){return ApiError(StatusCode::FORBIDDEN,"Invalid desktop bootstrap".into()).into_response();}
    let mut response=StatusCode::SEE_OTHER.into_response();response.headers_mut().insert(header::LOCATION,"/".parse().unwrap());
    response.headers_mut().insert(header::SET_COOKIE,format!("netsec_session={}; HttpOnly; SameSite=Strict; Path=/",state.token).parse().unwrap());response
}
async fn page(State(state):State<Server>)->Result<Response,ApiError>{
    let path=state.app.root.join("rust/netsec/web/dist/index.html");
    let html=std::fs::read_to_string(path).map_err(|e|match e.kind(){
        // The React renderer this page served left the repository in 0.7; the API routes still work.
        std::io::ErrorKind::NotFound=>ApiError(StatusCode::NOT_FOUND,"The browser interface was removed in NetSec 0.7. Use NetSec.exe; this server still answers /api/v1.".into()),
        _=>ApiError(StatusCode::SERVICE_UNAVAILABLE,e.to_string()),
    })?;
    let html=if std::env::var_os("NETSEC_DESKTOP").is_some(){html.replace("class=\"native-app\"","class=\"native-app\" data-desktop=\"true\"")}else{html};
    Ok(([(header::CONTENT_TYPE,"text/html; charset=utf-8")],html).into_response())
}
async fn asset(State(state):State<Server>,Path(name):Path<String>)->Result<Response,ApiError>{
    let path=std::path::Path::new(&name);
    if path.components().any(|v|!matches!(v,std::path::Component::Normal(_))){return Err(ApiError(StatusCode::NOT_FOUND,"Asset not found".into()));}
    let base=state.app.root.join("rust/netsec/web/dist/static").canonicalize().map_err(|e|e.to_string())?;
    let selected=base.join(path).canonicalize().map_err(|_|ApiError(StatusCode::NOT_FOUND,"Asset not found".into()))?;
    if !selected.starts_with(&base){return Err(ApiError(StatusCode::NOT_FOUND,"Asset not found".into()));}
    let mime=match selected.extension().and_then(|v|v.to_str()).unwrap_or(""){
        "css"=>"text/css; charset=utf-8","mjs"|"js"=>"application/javascript; charset=utf-8","svg"=>"image/svg+xml","woff2"=>"font/woff2","png"=>"image/png",_=>return Err(ApiError(StatusCode::NOT_FOUND,"Asset type not served".into()))};
    let bytes=std::fs::read(selected).map_err(|e|e.to_string())?;Ok(([(header::CONTENT_TYPE,mime)],bytes).into_response())
}
use crate::service::{self,Failure,JobRequest,EvidenceRequest,LiveStart,LiveEnglish,ChatMessage,ChatReset};
impl From<Failure> for ApiError{fn from(f:Failure)->Self{Self(StatusCode::from_u16(f.status).unwrap_or(StatusCode::BAD_REQUEST),f.message)}}
fn blocking_failure(e:tokio::task::JoinError)->ApiError{ApiError(StatusCode::SERVICE_UNAVAILABLE,e.to_string())}
async fn create_job(State(state):State<Server>,body:Result<Json<JobRequest>,JsonRejection>)->Result<(StatusCode,Json<Value>),ApiError>{
    Ok((StatusCode::ACCEPTED,Json(service::create_job(&state.app,payload(body)?)?)))
}
async fn get_job(State(state):State<Server>,Path(id):Path<String>)->Result<Json<Value>,ApiError>{Ok(Json(service::job(&state.app,&id)?))}
async fn cancel_job(State(state):State<Server>,Path(id):Path<String>)->Result<Json<Value>,ApiError>{Ok(Json(service::cancel_job(&state.app,&id)?))}
async fn explain(State(state):State<Server>,body:Result<Json<EvidenceRequest>,JsonRejection>)->Result<Json<Value>,ApiError>{
    let request=payload(body)?;let app=state.app.clone();
    Ok(Json(tokio::task::spawn_blocking(move||service::explain(&app,request)).await.map_err(blocking_failure)??))
}
async fn english(State(state):State<Server>,body:Result<Json<EvidenceRequest>,JsonRejection>)->Result<Json<Value>,ApiError>{
    let request=payload(body)?;let app=state.app.clone();
    Ok(Json(tokio::task::spawn_blocking(move||service::english(&app,request)).await.map_err(blocking_failure)??))
}
async fn live_start(State(state):State<Server>,body:Result<Json<LiveStart>,JsonRejection>)->Result<Json<Value>,ApiError>{Ok(Json(service::live_start(&state.app,payload(body)?)?))}
async fn live_english(State(state):State<Server>,body:Result<Json<LiveEnglish>,JsonRejection>)->Result<Json<Value>,ApiError>{
    let request=payload(body)?;let app=state.app.clone();
    Ok(Json(tokio::task::spawn_blocking(move||service::live_english(&app,request)).await.map_err(blocking_failure)??))
}
async fn window_action(Path(action):Path<String>)->Result<Json<Value>,ApiError>{
    if std::env::var_os("NETSEC_DESKTOP").is_none(){return Err("Native window controls require the desktop shell".to_string().into());}
    if !["minimize","toggle_maximize","request_close","cancel_close","confirm_close","start_drag"].contains(&action.as_str()){return Err("Unsupported fixed window action".to_string().into());}
    println!("{}",json!({"type":"window","action":action}));let _=std::io::stdout().flush();
    Ok(Json(json!({"accepted":true})))
}
async fn not_found()->impl IntoResponse{ApiError(StatusCode::NOT_FOUND,"Route not found".into())}

async fn chat_context(State(state):State<Server>,body:Result<Json<crate::chat::ContextRequest>,JsonRejection>)->Result<Json<Value>,ApiError>{Ok(Json(service::chat_create(&state.app,payload(body)?)?))}
/// Returns the context view at once (`busy`, `pending`); the turn's worker holds the `language_slots` permit until it ends.
async fn chat_send(State(state):State<Server>,body:Result<Json<ChatMessage>,JsonRejection>)->Result<Json<Value>,ApiError>{Ok(Json(service::chat_send(&state.app,payload(body)?)?))}
/// Server-sent `view` events for one context while a turn runs (see `chat::events`); `GET /api/v1/chat/contexts/{id}` stays the polling fallback.
async fn chat_events(State(state):State<Server>,Path(id):Path<String>)->Result<Response,ApiError>{
    use futures_util::StreamExt;
    let context=state.app.chat.get(&id).map_err(|e|ApiError(StatusCode::NOT_FOUND,e))?;let app=state.app.clone();
    let stream=crate::chat::events(context,move||app.stopping.load(Ordering::Acquire)).map(|view|Ok::<_,std::convert::Infallible>(Event::default().event("view").data(view.to_string())));
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response())
}
async fn chat_reset(State(state):State<Server>,body:Result<Json<ChatReset>,JsonRejection>)->Result<Json<Value>,ApiError>{Ok(Json(service::chat_reset(&state.app,payload(body)?)?))}

pub async fn serve(root:PathBuf,port:u16,parent_stdin:bool,browser:bool)->Result<(),String>{
    let app=Application::load(root)?;app.llm.verify_soon();let listener=tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST,port)).await.map_err(|e|e.to_string())?;
    let port=listener.local_addr().map_err(|e|e.to_string())?.port();
    let token=if let Ok(token)=std::env::var("IMDAI_SESSION_TOKEN"){
        if token.len()!=64||!token.bytes().all(|v|v.is_ascii_hexdigit()){return Err("Desktop session token must be 64 hexadecimal characters".into());}token
    }else{let mut bytes=[0u8;32];getrandom::fill(&mut bytes).map_err(|e|e.to_string())?;bytes.iter().map(|v|format!("{v:02x}")).collect()};
    let browser_url=browser.then(||format!("http://127.0.0.1:{port}/bootstrap?session={token}"));
    let router=router(Server{app:app.clone(),token,port});
    if parent_stdin{let app=app.clone();std::thread::spawn(move||{
        for line in std::io::stdin().lock().lines(){let Ok(line)=line else{break;};if line=="shutdown"{break;}
            if line.len()<4096{if let Ok(v)=serde_json::from_str::<Value>(&line){if v["type"]=="window_state"{*app.window.lock().unwrap_or_else(|e|e.into_inner())=v["state"].clone();}}}
        }
        service::shutdown(&app);
    });}
    let closing=app.clone();tokio::spawn(async move{let _=tokio::signal::ctrl_c().await;service::shutdown(&closing);});
    println!("{}",json!({"type":"ready","port":port,"pid":std::process::id(),"backend":"rust"}));let _=std::io::stdout().flush();
    if let Some(url)=browser_url{open_browser(&url)?;}
    let shutdown = app.clone();
    axum::serve(listener,router).with_graceful_shutdown(async move {
        let signal = shutdown.shutdown.notified();
        tokio::pin!(signal);
        signal.as_mut().enable();
        // Registration precedes the flag check, covering both early EOF and a
        // notification concurrent with checking the retained stopping state.
        if !shutdown.stopping.load(Ordering::Acquire) { signal.await; }
    }).await.map_err(|e|e.to_string())?;
    app.stopping.store(true,Ordering::Release);app.jobs.cancel_all();app.live.stop();app.llm.shutdown();Ok(())
}
/// Every route behind `protect` (loopback host, origin, session token on all but `/bootstrap`).
fn router(state:Server)->Router{
    let mut router=Router::new().route("/bootstrap",get(bootstrap)).route("/static/{*path}",get(asset))
        .route("/api/v1/catalog",get(|State(s):State<Server>|async move{Json(s.app.catalog_view())}))
        .route("/api/v1/samples",get(|State(s):State<Server>|async move{Json(s.app.samples_view())}))
        .route("/api/v1/jobs",post(create_job)).route("/api/v1/jobs/{id}",get(get_job)).route("/api/v1/jobs/{id}/cancel",post(cancel_job))
        .route("/api/v1/explain",post(explain)).route("/api/v1/english",post(english))
        .route("/api/v1/chat/contexts",get(|State(s):State<Server>|async move{Json(s.app.chat.list())}))
        .route("/api/v1/chat/contexts/{id}",get(|State(s):State<Server>,Path(id):Path<String>|async move{match service::chat_view(&s.app,&id){Ok(v)=>Json(v).into_response(),Err(e)=>ApiError::from(e).into_response()}}))
        .route("/api/v1/chat/contexts/{id}/events",get(chat_events))
        .route("/api/v1/chat/context",post(chat_context)).route("/api/v1/chat",post(chat_send)).route("/api/v1/chat/reset",post(chat_reset))
        .route("/api/v1/live/status",get(|State(s):State<Server>|async move{Json(s.app.live.status())}))
        .route("/api/v1/live/adapters",get(|State(s):State<Server>|async move{match service::live_adapters(&s.app){Ok(v)=>Json(v).into_response(),Err(e)=>ApiError::from(e).into_response()}}))
        .route("/api/v1/live/start",post(live_start)).route("/api/v1/live/stop",post(|State(s):State<Server>|async move{Json(s.app.live.stop())}))
        .route("/api/v1/live/english",post(live_english))
        .route("/api/v1/window",get(|State(s):State<Server>|async move{Json(s.app.window.lock().unwrap_or_else(|e|e.into_inner()).clone())}))
        .route("/api/v1/window/{action}",post(window_action))
        .route("/api/v1/settings",get(|State(s):State<Server>|async move{Json(service::settings(&s.app))}));
    for route in ["/","/models","/samples","/csv","/live","/chat","/settings","/help"]{router=router.route(route,get(page));}
    router.fallback(not_found).layer(DefaultBodyLimit::max(12*1024*1024)).layer(middleware::from_fn_with_state(state.clone(),protect)).with_state(state)
}

#[cfg(windows)]
fn open_browser(url:&str)->Result<(),String>{
    use windows_sys::Win32::UI::{Shell::ShellExecuteW,WindowsAndMessaging::SW_SHOWNORMAL};
    let action="open\0".encode_utf16().collect::<Vec<_>>();let url=url.encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    // SAFETY: both UTF-16 strings are terminated and live through the call; the
    // operating system owns the explicitly requested default browser launch.
    let result=unsafe{ShellExecuteW(std::ptr::null_mut(),action.as_ptr(),url.as_ptr(),std::ptr::null(),std::ptr::null(),SW_SHOWNORMAL)};
    if result as isize<=32{Err("Could not open the default browser".into())}else{Ok(())}
}
#[cfg(not(windows))]
fn open_browser(_url:&str)->Result<(),String>{Err("Automatic browser opening is currently supported on Windows".into())}

#[cfg(test)]mod tests{
    use super::*;
    use std::{io::Read,net::TcpStream,time::Duration};
    /// Task 5 Ruling 1: the SSE route sits behind `protect`, returns 404 for an unknown context and streams `event: view` as text/event-stream.
    #[test]fn events_route_is_protected_and_streams(){
        let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..").canonicalize().unwrap();
        let app=Application::open(root,crate::language::server::LlamaServer::unverified()).unwrap();let id=app.chat.insert_test();
        let runtime=tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
        let listener=runtime.block_on(tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST,0))).unwrap();let port=listener.local_addr().unwrap().port();
        let token="t".repeat(64);let state=Server{app,token:token.clone(),port};runtime.spawn(async move{axum::serve(listener,router(state)).await});
        let get=|path:&str,session:Option<&str>|{
            let mut socket=TcpStream::connect(("127.0.0.1",port)).unwrap();socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let cookie=session.map_or(String::new(),|t|format!("Cookie: netsec_session={t}\r\n"));
            write!(socket,"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{cookie}Connection: close\r\n\r\n").unwrap();
            let mut out=String::new();socket.read_to_string(&mut out).unwrap();out
        };
        let events=format!("/api/v1/chat/contexts/{id}/events");
        for session in [None,Some("wrong")]{let r=get(&events,session);assert!(r.starts_with("HTTP/1.1 403"),"{r}");}
        let r=get("/api/v1/chat/contexts/unknown/events",Some(&token));assert!(r.starts_with("HTTP/1.1 404"),"{r}");
        let r=get(&events,Some(&token));let (head,body)=r.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200")&&head.to_ascii_lowercase().contains("content-type: text/event-stream"),"{head}");
        assert!(body.contains("event: view")&&body.contains(&format!("\"id\":\"{id}\""))&&body.contains("\"busy\":false"),"{body}");
        runtime.shutdown_background();
    }
}
