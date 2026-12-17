//! The release payload: one ZIP of the sealed app package, split into numbered parts on the GitHub release.
//! The description (names, sizes, SHA-256 of every part and of the joined ZIP) is compiled into setup.exe.
use serde_json::Value;

pub const REPOSITORY: &str = "KingKartik9666/NetSec";
const MAX_PARTS: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
    /// Offset of the part's first byte in the joined ZIP.
    pub start: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Payload {
    pub app_version: String,
    pub tag: String,
    pub archive: String,
    pub bytes: u64,
    pub sha256: String,
    pub unpacked_bytes: u64,
    pub files: u64,
    pub parts: Vec<Part>,
}

pub fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn plain_name(value: &str) -> bool {
    !value.is_empty() && value.len() <= 120 && value.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) && !value.starts_with('.')
}

impl Payload {
    /// The description compiled into this setup; `None` in development builds.
    pub fn embedded() -> Result<Option<Payload>, String> {
        Self::parse(include_bytes!(concat!(env!("OUT_DIR"), "/payload.json")))
    }

    /// Parses and validates a description; `Ok(None)` for the empty development placeholder `{}`.
    pub fn parse(bytes: &[u8]) -> Result<Option<Payload>, String> {
        let fail = |reason: &str| format!("The installer's download description is invalid: {reason}.");
        if bytes.len() > 64 * 1024 {
            return Err(fail("too large"));
        }
        let value: Value = serde_json::from_slice(bytes).map_err(|_| fail("not JSON"))?;
        let object = value.as_object().ok_or_else(|| fail("not an object"))?;
        if object.is_empty() {
            return Ok(None);
        }
        if value["version"] != 1 {
            return Err(fail("unsupported version"));
        }
        let text = |key: &str| value[key].as_str().map(str::to_owned).ok_or_else(|| fail(key));
        let app_version = text("app_version")?;
        if app_version.is_empty() || !app_version.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return Err(fail("app version"));
        }
        let tag = text("tag")?;
        if !plain_name(&tag) {
            return Err(fail("tag"));
        }
        if value["repository"] != REPOSITORY {
            return Err(fail("repository"));
        }
        let archive = &value["archive"];
        let name = archive["name"].as_str().filter(|n| plain_name(n) && n.ends_with(".zip")).ok_or_else(|| fail("archive name"))?;
        let bytes = archive["bytes"].as_u64().filter(|b| *b > 0).ok_or_else(|| fail("archive size"))?;
        let sha256 = archive["sha256"].as_str().filter(|d| is_sha256(d)).ok_or_else(|| fail("archive digest"))?;
        let unpacked_bytes = value["unpacked_bytes"].as_u64().filter(|b| *b > 0).ok_or_else(|| fail("unpacked size"))?;
        let files = value["files"].as_u64().filter(|f| *f > 0 && *f <= 4096).ok_or_else(|| fail("file count"))?;
        let list = value["parts"].as_array().filter(|p| !p.is_empty() && p.len() <= MAX_PARTS).ok_or_else(|| fail("part list"))?;
        let mut parts = Vec::with_capacity(list.len());
        let mut start = 0u64;
        for (index, part) in list.iter().enumerate() {
            let which = |what: &str| fail(&format!("part {} {what}", index + 1));
            let part_name = part["name"].as_str().filter(|n| plain_name(n) && n.starts_with(name)).ok_or_else(|| which("name"))?;
            let part_bytes = part["bytes"].as_u64().filter(|b| *b > 0).ok_or_else(|| which("size"))?;
            let digest = part["sha256"].as_str().filter(|d| is_sha256(d)).ok_or_else(|| which("digest"))?;
            parts.push(Part { name: part_name.to_owned(), bytes: part_bytes, sha256: digest.to_owned(), start });
            start = start.checked_add(part_bytes).ok_or_else(|| fail("part sizes"))?;
        }
        if start != bytes {
            return Err(fail("the parts do not add up to the archive size"));
        }
        Ok(Some(Payload { app_version, tag, archive: name.to_owned(), bytes, sha256: sha256.to_owned(), unpacked_bytes, files, parts }))
    }

    pub fn url(&self, part: &Part) -> String {
        format!("https://github.com/{REPOSITORY}/releases/download/{}/{}", self.tag, part.name)
    }

    pub fn release_page(&self) -> String {
        format!("https://github.com/{REPOSITORY}/releases/tag/{}", self.tag)
    }
}

#[cfg(test)]
pub(crate) fn sample(parts: &[(&str, &[u8])]) -> (Payload, Vec<u8>) {
    use sha2::{Digest, Sha256};
    let hex = |b: &[u8]| Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect::<String>();
    let joined: Vec<u8> = parts.iter().flat_map(|(_, b)| b.iter().copied()).collect();
    let list: Vec<Value> = parts.iter().map(|(n, b)| serde_json::json!({"name":n,"bytes":b.len(),"sha256":hex(b)})).collect();
    let json = serde_json::json!({"version":1,"app_version":"0.7.0","tag":"v0.7.0-windows","repository":REPOSITORY,
        "archive":{"name":"NetSec-0.7.0-x64.zip","bytes":joined.len(),"sha256":hex(&joined)},
        "unpacked_bytes":joined.len()*2,"files":3,"parts":list});
    (Payload::parse(json.to_string().as_bytes()).unwrap().unwrap(), joined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn development_placeholder_is_none() {
        assert_eq!(Payload::parse(b"{}"), Ok(None));
    }

    #[test]
    fn parts_get_offsets_and_urls() {
        let (payload, joined) = sample(&[("NetSec-0.7.0-x64.zip.001", b"abc"), ("NetSec-0.7.0-x64.zip.002", b"de")]);
        assert_eq!(payload.bytes, joined.len() as u64);
        assert_eq!(payload.parts[1].start, 3);
        assert_eq!(payload.url(&payload.parts[0]), "https://github.com/KingKartik9666/NetSec/releases/download/v0.7.0-windows/NetSec-0.7.0-x64.zip.001");
    }

    #[test]
    fn rejects_bad_descriptions() {
        let good = serde_json::json!({"version":1,"app_version":"0.7.0","tag":"v0.7.0-windows","repository":REPOSITORY,
            "archive":{"name":"a.zip","bytes":3,"sha256":"0".repeat(64)},"unpacked_bytes":9,"files":1,
            "parts":[{"name":"a.zip.001","bytes":3,"sha256":"1".repeat(64)}]});
        assert!(Payload::parse(good.to_string().as_bytes()).unwrap().is_some());
        let broken = |path: &[&str], value: Value| {
            let mut v = good.clone();
            let mut slot = &mut v;
            for key in path {
                slot = if let Ok(i) = key.parse::<usize>() { &mut slot[i] } else { &mut slot[*key] };
            }
            *slot = value;
            Payload::parse(v.to_string().as_bytes())
        };
        assert!(broken(&["repository"], "someone/else".into()).is_err(), "only the project's repository");
        assert!(broken(&["parts", "0", "name"], "../a.zip.001".into()).is_err(), "no path in a part name");
        assert!(broken(&["parts", "0", "name"], "b.zip.001".into()).is_err(), "parts belong to the archive");
        assert!(broken(&["parts", "0", "bytes"], 4.into()).is_err(), "sizes must add up");
        assert!(broken(&["archive", "sha256"], "XYZ".into()).is_err());
        assert!(broken(&["tag"], "v0.7/../x".into()).is_err());
        assert!(broken(&["version"], 2.into()).is_err());
    }
}
