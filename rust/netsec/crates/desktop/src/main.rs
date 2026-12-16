//! NetSec for Windows: one native executable hosting the analysis runtime in-process.
#![cfg_attr(not(test),windows_subsystem="windows")]
mod app;
mod backdrop;
mod boot;
mod bridge;
mod chrome;
#[cfg(debug_assertions)]mod devshots;
#[cfg(test)]mod e2e;
mod glass;
mod pack;
mod logic;
mod motion;
mod paths;
mod platform;
mod prefs;
mod screens;
mod theme;
mod usage;
mod widgets;

fn main(){
    let args:Vec<String>=std::env::args().collect();
    // The analysis runtime re-runs this executable as an isolated prediction worker; it must never open a window.
    if args.iter().any(|v|v=="--predict-worker"){
        if let Err(error)=netsec_runtime::analysis::worker(&args){eprintln!("{error}");std::process::exit(1)}
        return;
    }
    if let Err(error)=netsec_runtime::process_tree::own_descendants(){
        fatal(&format!("NetSec could not start: {error}"));return;
    }
    if !platform::single_instance(){return;}
    let usage=usage::record_launch(&paths::data_dir(),&usage::now_iso());
    let icon=eframe::icon_data::from_png_bytes(include_bytes!("../../../../../framework/app/desktop/assets/icon.png")).ok();
    let mut viewport=egui::ViewportBuilder::default().with_title("NetSec").with_app_id("NetSec")
        .with_inner_size([1480.0,980.0]).with_min_inner_size([760.0,620.0]).with_decorations(false).with_resizable(true);
    if let Some(icon)=icon{viewport=viewport.with_icon(std::sync::Arc::new(icon));}
    let options=eframe::NativeOptions{viewport,centered:true,..Default::default()};
    if let Err(error)=eframe::run_native("NetSec",options,Box::new(move|cc|Ok(Box::new(app::NetSecApp::new(cc,usage))))){
        fatal(&format!("NetSec could not open its window: {error}"));
    }
}

/// Shows a startup failure in a native message box (there is no console in the windowed build).
fn fatal(message:&str){
    rfd::MessageDialog::new().set_title("Unable to open NetSec").set_description(message).set_level(rfd::MessageLevel::Error).show();
}
