//! Private launch counter (`usage.json` in the data folder). Never shown or sent anywhere; the boot screen uses
//! it to tell a first launch (welcome and language-pack offer) from later ones.
use serde::{Deserialize,Serialize};
use std::path::Path;

#[derive(Debug,Clone,Default,PartialEq,Serialize,Deserialize)]
pub struct Usage{pub launches:u64,pub first_launch:Option<String>,pub last_launch:Option<String>}

impl Usage{pub fn first(&self)->bool{self.launches<=1}}

pub fn read(dir:&Path)->Usage{
    std::fs::read(dir.join("usage.json")).ok().and_then(|bytes|serde_json::from_slice(&bytes).ok()).unwrap_or_default()
}

/// Counts this launch and returns the record; a write failure never blocks startup.
pub fn record_launch(dir:&Path,now:&str)->Usage{
    let previous=read(dir);
    let next=Usage{launches:previous.launches+1,first_launch:previous.first_launch.or_else(||Some(now.to_owned())),last_launch:Some(now.to_owned())};
    if let Ok(bytes)=serde_json::to_vec(&next){let _=crate::paths::write_atomic(&dir.join("usage.json"),&bytes);}
    next
}

/// Current UTC time as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn now_iso()->String{
    let elapsed=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    iso(elapsed.as_millis() as i64)
}

pub(crate) fn iso(millis:i64)->String{
    let (secs,ms)=(millis.div_euclid(1000),millis.rem_euclid(1000));
    let (days,rest)=(secs.div_euclid(86_400),secs.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z=days+719_468;let era=z.div_euclid(146_097);let doe=z-era*146_097;
    let yoe=(doe-doe/1460+doe/36_524-doe/146_096)/365;let doy=doe-(365*yoe+yoe/4-yoe/100);
    let mp=(5*doy+2)/153;let day=doy-(153*mp+2)/5+1;let month=if mp<10{mp+3}else{mp-9};
    let year=yoe+era*400+i64::from(month<=2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{ms:03}Z",rest/3600,rest%3600/60,rest%60)
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn first_launch_counts_one(){
        let dir=tempfile::tempdir().unwrap();let usage=record_launch(dir.path(),"2026-12-15T00:00:00.000Z");
        assert_eq!(usage.launches,1);assert!(usage.first());assert_eq!(usage.first_launch,usage.last_launch);
    }
    #[test]fn counts_up_and_keeps_first(){
        let dir=tempfile::tempdir().unwrap();record_launch(dir.path(),"a");let usage=record_launch(dir.path(),"b");
        assert_eq!(usage.launches,2);assert!(!usage.first());assert_eq!(usage.first_launch.as_deref(),Some("a"));assert_eq!(usage.last_launch.as_deref(),Some("b"));
        assert_eq!(read(dir.path()),usage);
    }
    #[test]fn corrupt_file_restarts_count(){
        let dir=tempfile::tempdir().unwrap();std::fs::write(dir.path().join("usage.json"),"{not json").unwrap();
        assert_eq!(record_launch(dir.path(),"c").launches,1);
    }
    #[test]fn reads_the_electron_record(){
        let dir=tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("usage.json"),r#"{"launches":7,"first_launch":"x","last_launch":"y"}"#).unwrap();
        assert_eq!(record_launch(dir.path(),"z").launches,8);
    }
    #[test]fn iso_dates(){
        assert_eq!(iso(0),"1970-01-01T00:00:00.000Z");
        assert_eq!(iso(1_797_292_800_123),"2026-12-15T00:00:00.123Z");
        assert_eq!(iso(951_782_400_000),"2000-02-29T00:00:00.000Z");
    }
}
