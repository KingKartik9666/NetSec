//! NetSec Setup: a small online installer. It downloads the app from the GitHub release, checks every byte,
//! installs it for the current user (no admin rights), adds shortcuts and an Apps & features entry, and doubles
//! as the uninstaller (`uninstall.exe --uninstall`).
//!
//! Command line:
//!   (none)                    install from the GitHub release named in the compiled-in description
//!   --source <folder>         install from local part files (and `payload.json` in a development build)
//!   --dir <folder>            install folder (or the folder to remove)
//!   --uninstall [--quiet]     remove NetSec; `--quiet` shows no window and keeps settings and history
//!   --quiet                   install without a window (exit code 0 on success); with --log <file> for the outcome
//!   --no-desktop-shortcut     quiet install without a desktop shortcut
#![cfg_attr(not(test), windows_subsystem = "windows")]
mod fetch;
mod install;
mod job;
mod payload;
mod platform;
mod ui;

use std::path::PathBuf;

#[derive(Debug, Default, PartialEq)]
pub struct Args {
    pub source: Option<PathBuf>,
    pub dir: Option<PathBuf>,
    pub uninstall: bool,
    pub quiet: bool,
    pub no_desktop: bool,
    pub log: Option<PathBuf>,
    /// Internal: this copy runs from %TEMP% so it can delete the install folder that held the uninstaller.
    pub from_temp: bool,
}

pub fn parse(args: &[String]) -> Result<Args, String> {
    let mut parsed = Args::default();
    let mut iter = args.iter().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--source" => parsed.source = Some(iter.next().ok_or("--source needs a folder")?.into()),
            "--dir" => parsed.dir = Some(iter.next().ok_or("--dir needs a folder")?.into()),
            "--uninstall" => parsed.uninstall = true,
            "--quiet" => parsed.quiet = true,
            "--no-desktop-shortcut" => parsed.no_desktop = true,
            "--log" => parsed.log = Some(iter.next().ok_or("--log needs a file")?.into()),
            "--from-temp" => parsed.from_temp = true,
            other => return Err(format!("Unknown option {other}")),
        }
    }
    Ok(parsed)
}

fn fatal(message: &str) {
    rfd::MessageDialog::new().set_title("NetSec Setup").set_description(message).set_level(rfd::MessageLevel::Error).show();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let args = match parse(&args) {
        Ok(args) => args,
        Err(message) => return fatal(&message),
    };
    if args.uninstall && !args.from_temp {
        // The uninstaller lives in the folder it removes: rerun a copy from %TEMP% and let this one exit.
        if let Err(message) = ui::relaunch_from_temp(&args) {
            fatal(&message);
        }
        return;
    }
    if args.uninstall && args.quiet {
        ui::quiet_uninstall(&args);
        return;
    }
    if args.quiet {
        std::process::exit(ui::quiet_install(&args));
    }
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../../desktop/assets/icon.png")).ok();
    let mut viewport = egui::ViewportBuilder::default()
        .with_title(if args.uninstall { "Remove NetSec" } else { "NetSec Setup" })
        .with_inner_size([600.0, 470.0])
        .with_resizable(false)
        .with_maximize_button(false);
    if let Some(icon) = icon {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }
    let options = eframe::NativeOptions { viewport, centered: true, wgpu_options: renderer(), ..Default::default() };
    let title = if args.uninstall { "Remove NetSec" } else { "NetSec Setup" };
    if let Err(error) = eframe::run_native(title, options, Box::new(move |cc| Ok(Box::new(ui::SetupApp::new(cc, args))))) {
        fatal(&format!(
            "NetSec Setup could not open its window: {error}\n\nNetSec needs DirectX 12. You can also download the app parts from https://github.com/{}/releases and unpack them with 7-Zip.",
            payload::REPOSITORY
        ));
    }
}

/// DirectX 12 only, as in the app (Windows 10 and 11 always offer it, at worst through the WARP software adapter).
fn renderer() -> eframe::egui_wgpu::WgpuConfiguration {
    use eframe::{egui_wgpu, wgpu};
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = wgpu::Backends::DX12;
    let device = setup.device_descriptor.clone();
    setup.device_descriptor = std::sync::Arc::new(move |adapter| {
        let mut d = device(adapter);
        d.memory_hints = wgpu::MemoryHints::MemoryUsage;
        d.required_limits.max_non_sampler_bindings = 4_096;
        d
    });
    egui_wgpu::WgpuConfiguration { wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup), ..Default::default() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Args, String> {
        let mut all = vec!["setup".to_string()];
        all.extend(list.iter().map(|s| s.to_string()));
        parse(&all)
    }

    #[test]
    fn parses_the_command_line() {
        assert_eq!(args(&[]), Ok(Args::default()));
        let parsed = args(&["--uninstall", "--quiet", "--dir", r"C:\A B\NetSec"]).unwrap();
        assert!(parsed.uninstall && parsed.quiet && !parsed.from_temp);
        assert_eq!(parsed.dir, Some(PathBuf::from(r"C:\A B\NetSec")));
        assert!(args(&["--source"]).is_err());
        assert!(args(&["--bogus"]).is_err());
    }
}
