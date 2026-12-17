//! Compiles the release's payload description into the installer.
//!
//! `NETSEC_SETUP_PAYLOAD` names the `payload.json` written by `tools/pack_native_release.py`. Without it the
//! installer carries an empty description and installs only from a local folder (`--source`), which is how
//! development builds and tests run.
use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=NETSEC_SETUP_PAYLOAD");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("payload.json");
    let bytes = match env::var_os("NETSEC_SETUP_PAYLOAD") {
        Some(path) => {
            println!("cargo:rerun-if-changed={}", PathBuf::from(&path).display());
            fs::read(&path).unwrap_or_else(|e| panic!("NETSEC_SETUP_PAYLOAD {}: {e}", PathBuf::from(&path).display()))
        }
        None => b"{}".to_vec(),
    };
    fs::write(out, bytes).expect("write payload.json");
    // Run as the invoking user: an installer must never trigger Windows' installer-detection elevation.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-bins=/MANIFESTUAC:level='asInvoker' uiAccess='false'");
    }
}
