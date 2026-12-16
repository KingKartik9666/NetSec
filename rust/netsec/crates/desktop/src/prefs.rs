//! Saved interface preferences (`preferences.json`, shared with the Electron build): the theme, the window look and
//! Modern's Glass slider.
use serde_json::{Map,Value};
use std::{path::Path,sync::{OnceLock,mpsc},time::Duration};

/// Saving from the UI goes through one background thread, in the order asked: the window never waits for the disk (a
/// write retries for up to two seconds while an indexer or antivirus holds the file), and two quick changes cannot land
/// out of order. Without that thread the save runs at once.
pub fn later(save:impl FnOnce()+Send+'static){
    match queue(){Some(queue)=>{if let Err(mpsc::SendError(job))=queue.send(Job::Save(Box::new(save))){if let Job::Save(save)=job{save();}}},None=>save()}
}

/// Waits up to `limit` for the saves asked so far (on exit).
pub fn flush(limit:Duration){
    let Some(queue)=queue() else{return};
    let (done,finished)=mpsc::channel();
    if queue.send(Job::Flush(done)).is_ok(){let _=finished.recv_timeout(limit);}
}

enum Job{Save(Box<dyn FnOnce()+Send>),Flush(mpsc::Sender<()>)}

fn queue()->Option<&'static mpsc::Sender<Job>>{
    static QUEUE:OnceLock<Option<mpsc::Sender<Job>>>=OnceLock::new();
    QUEUE.get_or_init(||{
        let (send,receive)=mpsc::channel::<Job>();
        std::thread::Builder::new().name("netsec-prefs".into()).spawn(move||{
            for job in receive{match job{Job::Save(save)=>save(),Job::Flush(done)=>{let _=done.send(());}}}
        }).ok().map(|_|send)
    }).as_ref()
}

#[derive(Debug,Clone,Copy,PartialEq,Eq,Default)]
pub enum Theme{#[default]System,Light,Dark}

impl Theme{
    pub fn key(self)->Option<&'static str>{match self{Theme::System=>None,Theme::Light=>Some("light"),Theme::Dark=>Some("dark")}}
}

/// The window look (Settings › Appearance): Modern sees through to the blurred desktop, Legacy paints the page. Until
/// one is chosen the app uses Modern wherever Windows supports it.
#[derive(Debug,Clone,Copy,PartialEq,Eq,Default)]
pub enum Look{#[default]Modern,Legacy}

impl Look{
    pub fn key(self)->&'static str{match self{Look::Modern=>"modern",Look::Legacy=>"legacy"}}
}

fn read(dir:&Path)->Map<String,Value>{stored(dir).unwrap_or_default()}

/// The saved keys: empty when there is no file (or it is not a JSON object), `None` when the file could not be read
/// (a write then would drop the keys it holds).
fn stored(dir:&Path)->Option<Map<String,Value>>{
    match std::fs::read(dir.join("preferences.json")){
        Ok(bytes)=>Some(serde_json::from_slice::<Value>(&bytes).ok().and_then(|v|if let Value::Object(map)=v{Some(map)}else{None}).unwrap_or_default()),
        Err(error) if error.kind()==std::io::ErrorKind::NotFound=>Some(Map::new()),
        Err(_)=>None,
    }
}

/// Sets (or, with `None`, removes) one key and keeps every other; returns whether it will survive a restart. Nothing is
/// written while the file cannot be read.
fn write(dir:&Path,key:&str,value:Option<Value>)->bool{
    let Some(mut map)=stored(dir) else{return false};
    match value{Some(value)=>{map.insert(key.into(),value);},None=>{map.remove(key);}}
    serde_json::to_vec(&Value::Object(map)).ok().is_some_and(|bytes|crate::paths::write_atomic(&dir.join("preferences.json"),&bytes).is_ok())
}

pub fn load(dir:&Path)->Theme{
    match read(dir).get("theme").and_then(Value::as_str){Some("light")=>Theme::Light,Some("dark")=>Theme::Dark,_=>Theme::System}
}

/// Saves the theme and keeps every other key; returns whether it will survive a restart.
pub fn save(dir:&Path,theme:Theme)->bool{write(dir,"theme",theme.key().map(Value::from))}

pub fn load_look(dir:&Path)->Look{
    match read(dir).get("look").and_then(Value::as_str){Some("legacy")=>Look::Legacy,_=>Look::Modern}
}

/// Saves the look and keeps every other key; returns whether it will survive a restart.
pub fn save_look(dir:&Path,look:Look)->bool{write(dir,"look",Some(Value::from(look.key())))}

/// Modern's Glass slider until one is chosen: blurred, at the strongest blur (see `theme::glass_blur`).
pub const GLASS_DEFAULT:f32=0.6;

/// The Glass slider, 0 (Clear) to 1 (Matte), stored as a percentage under `"glass"`.
pub fn load_glass(dir:&Path)->f32{
    read(dir).get("glass").and_then(Value::as_f64).map_or(GLASS_DEFAULT,|v|(v as f32/100.0).clamp(0.0,1.0))
}

/// Saves the Glass slider as a whole percentage and keeps every other key; returns whether it will survive a restart.
pub fn save_glass(dir:&Path,glass:f32)->bool{write(dir,"glass",Some(Value::from((glass.clamp(0.0,1.0)*100.0).round() as u8)))}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn round_trip_keeps_other_keys(){
        let dir=tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("preferences.json"),r#"{"other":3}"#).unwrap();
        assert_eq!(load(dir.path()),Theme::System);
        assert!(save(dir.path(),Theme::Dark));assert_eq!(load(dir.path()),Theme::Dark);
        let raw:Value=serde_json::from_slice(&std::fs::read(dir.path().join("preferences.json")).unwrap()).unwrap();
        assert_eq!(raw["other"],3);
        assert!(save(dir.path(),Theme::System));assert_eq!(load(dir.path()),Theme::System);
    }
    /// The look defaults to Modern, survives a restart, and saving it keeps the theme (and the reverse).
    #[test]fn look_round_trip_keeps_the_theme(){
        let dir=tempfile::tempdir().unwrap();
        assert_eq!(load_look(dir.path()),Look::Modern);
        assert!(save(dir.path(),Theme::Light));
        assert!(save_look(dir.path(),Look::Legacy));
        assert_eq!((load_look(dir.path()),load(dir.path())),(Look::Legacy,Theme::Light));
        assert!(save(dir.path(),Theme::Dark));
        assert_eq!((load_look(dir.path()),load(dir.path())),(Look::Legacy,Theme::Dark));
        assert!(save_look(dir.path(),Look::Modern));assert_eq!(load_look(dir.path()),Look::Modern);
        // An unknown value falls back to the default rather than failing.
        std::fs::write(dir.path().join("preferences.json"),r#"{"look":"glass"}"#).unwrap();
        assert_eq!(load_look(dir.path()),Look::Modern);
    }
    /// The Glass slider is stored as a whole percentage, survives a restart, keeps the other keys, and reads back
    /// out-of-range or malformed values as the nearest end or the default.
    #[test]fn glass_round_trip_keeps_the_look(){
        let dir=tempfile::tempdir().unwrap();
        let near=|a:f32,b:f32|(a-b).abs()<1e-6;
        assert!(near(load_glass(dir.path()),GLASS_DEFAULT));
        assert!(save_look(dir.path(),Look::Legacy));
        assert!(save_glass(dir.path(),0.07));assert!(near(load_glass(dir.path()),0.07));
        assert_eq!(load_look(dir.path()),Look::Legacy);
        let raw:Value=serde_json::from_slice(&std::fs::read(dir.path().join("preferences.json")).unwrap()).unwrap();
        assert_eq!(raw["glass"],7);
        assert!(save_glass(dir.path(),0.0));assert_eq!(load_glass(dir.path()),0.0);
        assert!(save_glass(dir.path(),1.0));assert_eq!(load_glass(dir.path()),1.0);
        for (raw,want) in [(r#"{"glass":250}"#,1.0),(r#"{"glass":-3}"#,0.0),(r#"{"glass":"thick"}"#,GLASS_DEFAULT),(r#"{"glass":42.6}"#,0.426)]{
            std::fs::write(dir.path().join("preferences.json"),raw).unwrap();
            assert!(near(load_glass(dir.path()),want),"{raw}");
        }
    }
}
