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
        // The installer is downloaded on its own, so it must start on a PC without the Visual C++ Redistributable:
        // link the vcruntime and the CRT startup statically and keep only the Universal CRT dynamic, which "is now a
        // Windows component, and ships as part of Windows 10 and later versions".
        // https://learn.microsoft.com/en-us/cpp/c-runtime-library/crt-library-features?view=msvc-170
        // (libcmt.lib / libvcruntime.lib are the static /MT libraries; ucrt.lib imports ucrtbase.dll.)
        let crt_static = env::var("CARGO_CFG_TARGET_FEATURE").is_ok_and(|f| f.split(',').any(|x| x == "crt-static"));
        if !crt_static {
            for lib in ["msvcrt.lib", "msvcrtd.lib", "vcruntime.lib", "vcruntimed.lib", "libvcruntimed.lib", "libcmtd.lib", "libucrt.lib", "libucrtd.lib"] {
                println!("cargo:rustc-link-arg-bins=/NODEFAULTLIB:{lib}");
            }
            for lib in ["libcmt.lib", "libvcruntime.lib", "ucrt.lib"] {
                println!("cargo:rustc-link-arg-bins=/DEFAULTLIB:{lib}");
            }
        }
    }
}
