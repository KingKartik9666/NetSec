//! Saved interface preferences (`preferences.json`, shared with the Electron build).
use serde_json::{Map,Value};
use std::path::Path;

#[derive(Debug,Clone,Copy,PartialEq,Eq,Default)]
pub enum Theme{#[default]System,Light,Dark}

impl Theme{
    pub fn key(self)->Option<&'static str>{match self{Theme::System=>None,Theme::Light=>Some("light"),Theme::Dark=>Some("dark")}}
}

fn read(dir:&Path)->Map<String,Value>{
    std::fs::read(dir.join("preferences.json")).ok().and_then(|b|serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v|if let Value::Object(map)=v{Some(map)}else{None}).unwrap_or_default()
}

pub fn load(dir:&Path)->Theme{
    match read(dir).get("theme").and_then(Value::as_str){Some("light")=>Theme::Light,Some("dark")=>Theme::Dark,_=>Theme::System}
}

/// Saves the theme and keeps every other key; returns whether it will survive a restart.
pub fn save(dir:&Path,theme:Theme)->bool{
    let mut map=read(dir);
    match theme.key(){Some(key)=>{map.insert("theme".into(),Value::from(key));},None=>{map.remove("theme");}}
    serde_json::to_vec(&Value::Object(map)).ok().is_some_and(|bytes|crate::paths::write_atomic(&dir.join("preferences.json"),&bytes).is_ok())
}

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
}
