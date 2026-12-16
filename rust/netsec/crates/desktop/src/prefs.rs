//! Saved interface preferences (`preferences.json`, shared with the Electron build): the theme and the window look.
use serde_json::{Map,Value};
use std::path::Path;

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

fn read(dir:&Path)->Map<String,Value>{
    std::fs::read(dir.join("preferences.json")).ok().and_then(|b|serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v|if let Value::Object(map)=v{Some(map)}else{None}).unwrap_or_default()
}

/// Sets (or, with `None`, removes) one key and keeps every other; returns whether it will survive a restart.
fn write(dir:&Path,key:&str,value:Option<&str>)->bool{
    let mut map=read(dir);
    match value{Some(value)=>{map.insert(key.into(),Value::from(value));},None=>{map.remove(key);}}
    serde_json::to_vec(&Value::Object(map)).ok().is_some_and(|bytes|crate::paths::write_atomic(&dir.join("preferences.json"),&bytes).is_ok())
}

pub fn load(dir:&Path)->Theme{
    match read(dir).get("theme").and_then(Value::as_str){Some("light")=>Theme::Light,Some("dark")=>Theme::Dark,_=>Theme::System}
}

/// Saves the theme and keeps every other key; returns whether it will survive a restart.
pub fn save(dir:&Path,theme:Theme)->bool{write(dir,"theme",theme.key())}

pub fn load_look(dir:&Path)->Look{
    match read(dir).get("look").and_then(Value::as_str){Some("legacy")=>Look::Legacy,_=>Look::Modern}
}

/// Saves the look and keeps every other key; returns whether it will survive a restart.
pub fn save_look(dir:&Path,look:Look)->bool{write(dir,"look",Some(look.key()))}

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
}
