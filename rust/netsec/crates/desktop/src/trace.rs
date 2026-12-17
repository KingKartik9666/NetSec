//! `NETSEC_TRACE=<file>`: a launch and idle trace for performance work, in release builds too. Each line holds the
//! milliseconds since Windows created the process, what happened, and the private and working-set memory in MB; while
//! frames are painted, about once a second, how many there were and their mean CPU time. A second with no line had no
//! frames. Without the variable the trace costs one environment lookup.
use std::{io::Write,sync::{Mutex,OnceLock},time::{Duration,Instant}};

struct Trace{file:Mutex<std::fs::File>,frames:Mutex<Frames>,once:Mutex<Vec<&'static str>>}
#[derive(Default)]
struct Frames{since:Option<Instant>,count:u32,cpu:f32,first:bool}
static TRACE:OnceLock<Option<Trace>>=OnceLock::new();

fn trace()->Option<&'static Trace>{
    TRACE.get_or_init(||{
        let path=std::env::var_os("NETSEC_TRACE")?;
        let file=std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
        Some(Trace{file:Mutex::new(file),frames:Mutex::new(Frames::default()),once:Mutex::new(Vec::new())})
    }).as_ref()
}

/// Records that `what` just happened.
pub fn mark(what:&str){
    let Some(trace)=trace() else{return};
    let (private,working)=memory();
    if let Ok(mut file)=trace.file.lock(){let _=writeln!(file,"{:.1}\t{what}\t{private:.1}\t{working:.1}",since_start());}
}

/// Records `what` the first time it is reported.
pub fn once(what:&'static str){
    let Some(trace)=trace() else{return};
    let new=trace.once.lock().is_ok_and(|mut seen|if seen.contains(&what){false}else{seen.push(what);true});
    if new{mark(what);}
}

/// Counts a painted frame; `cpu` is eframe's CPU time for the previous frame, in seconds.
pub fn frame(cpu:Option<f32>){
    let Some(trace)=trace() else{return};
    let (first,line)={
        let Ok(mut frames)=trace.frames.lock() else{return};
        let now=Instant::now();
        let first=!std::mem::replace(&mut frames.first,true);
        let since=*frames.since.get_or_insert(now);
        frames.count+=1;frames.cpu+=cpu.unwrap_or(0.0);
        let span=now-since;
        let line=(span>=Duration::from_secs(1)).then(||{
            let line=format!("frames {} in {:.2} s, mean cpu {:.2} ms",frames.count,span.as_secs_f32(),1000.0*frames.cpu/frames.count as f32);
            *frames=Frames{first:true,..Frames::default()};line
        });
        (first,line)
    };
    if first{mark("first frame painted");}
    if let Some(line)=line{mark(&line);}
}

#[cfg(windows)]
fn since_start()->f64{
    use windows_sys::Win32::{Foundation::FILETIME,System::{SystemInformation::GetSystemTimePreciseAsFileTime,Threading::{GetCurrentProcess,GetProcessTimes}}};
    let ticks=|t:FILETIME|((t.dwHighDateTime as u64)<<32|t.dwLowDateTime as u64) as f64;
    let zero=FILETIME{dwLowDateTime:0,dwHighDateTime:0};
    let (mut created,mut exited,mut kernel,mut user,mut now)=(zero,zero,zero,zero,zero);
    // SAFETY: the pseudo-handle of this process and local out-parameters.
    unsafe{
        if GetProcessTimes(GetCurrentProcess(),&mut created,&mut exited,&mut kernel,&mut user)==0{return f64::NAN;}
        GetSystemTimePreciseAsFileTime(&mut now);
    }
    (ticks(now)-ticks(created))/10_000.0
}
#[cfg(not(windows))]
fn since_start()->f64{f64::NAN}

/// Private bytes and working set of this process, in MB.
#[cfg(windows)]
fn memory()->(f64,f64){
    use windows_sys::Win32::System::{ProcessStatus::{K32GetProcessMemoryInfo,PROCESS_MEMORY_COUNTERS,PROCESS_MEMORY_COUNTERS_EX},Threading::GetCurrentProcess};
    // SAFETY: a zeroed plain-data struct whose size is passed alongside it.
    let mut counters:PROCESS_MEMORY_COUNTERS_EX=unsafe{std::mem::zeroed()};
    let size=std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: the EX struct begins with the plain struct, and `size` tells Windows which one it is.
    let ok=unsafe{K32GetProcessMemoryInfo(GetCurrentProcess(),(&mut counters as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>(),size)};
    if ok==0{return (f64::NAN,f64::NAN);}
    let mb=|bytes:usize|bytes as f64/(1024.0*1024.0);
    (mb(counters.PrivateUsage),mb(counters.WorkingSetSize))
}
#[cfg(not(windows))]
fn memory()->(f64,f64){(f64::NAN,f64::NAN)}
