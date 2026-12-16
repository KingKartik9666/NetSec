//! NetSec for Windows: one native executable hosting the analysis runtime in-process.
#![cfg_attr(not(test),windows_subsystem="windows")]
mod app;
mod backdrop;
mod boot;
mod bridge;
mod capture;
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
mod spread;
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
        .with_inner_size([1480.0,980.0]).with_min_inner_size([760.0,620.0]).with_decorations(false).with_resizable(true)
        // Created transparent so the Modern look can switch on live; the Legacy look paints every pixel opaque.
        .with_transparent(true);
    if let Some(icon)=icon{viewport=viewport.with_icon(std::sync::Arc::new(icon));}
    let options=eframe::NativeOptions{viewport,centered:true,wgpu_options:renderer(),..Default::default()};
    if let Err(error)=eframe::run_native("NetSec",options,Box::new(move|cc|Ok(Box::new(app::NetSecApp::new(cc,usage))))){
        fatal(&format!("NetSec could not open its window: {error}"));
    }
}

/// The renderer. DirectX 12 with the DirectComposition swap chain is the one Windows path that presents with alpha,
/// so the see-through Modern look needs it; it is preferred, and any other adapter still runs the app, opaque.
/// (winit allows one event loop per process, so the choice is made here, among all adapters, not by retrying.)
fn renderer()->eframe::egui_wgpu::WgpuConfiguration{
    use eframe::{egui_wgpu,wgpu};
    let mut setup=egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backend_options.dx12.presentation_system=wgpu::Dx12SwapchainKind::DxgiFromVisual;
    setup.native_adapter_selector=Some(std::sync::Arc::new(|adapters:&[wgpu::Adapter],surface:Option<&wgpu::Surface<'_>>|{
        adapters.iter().filter(|a|surface.is_none_or(|s|a.is_surface_supported(s)))
            .max_by_key(|a|{let info=a.get_info();adapter_rank(info.backend,info.device_type)}).cloned()
            .ok_or_else(||"No graphics adapter can draw this window.".to_string())
    }));
    egui_wgpu::WgpuConfiguration{wgpu_setup:egui_wgpu::WgpuSetup::CreateNew(setup),..Default::default()}
}

/// Higher is better: DirectX 12 first, then a discrete GPU, an integrated one, a virtual one, and software last.
fn adapter_rank(backend:eframe::wgpu::Backend,device:eframe::wgpu::DeviceType)->(bool,u8){
    use eframe::wgpu::DeviceType::*;
    (backend==eframe::wgpu::Backend::Dx12,match device{DiscreteGpu=>3,IntegratedGpu=>2,VirtualGpu=>1,Cpu|Other=>0})
}

#[cfg(test)]mod renderer_tests{
    use super::adapter_rank;
    use eframe::wgpu::{Backend::*,DeviceType::*};
    #[test]fn direct3d_12_wins_then_the_faster_gpu(){
        assert!(adapter_rank(Dx12,IntegratedGpu)>adapter_rank(Vulkan,DiscreteGpu),"only DirectX 12 can show the Modern look");
        assert!(adapter_rank(Dx12,DiscreteGpu)>adapter_rank(Dx12,IntegratedGpu));
        assert!(adapter_rank(Vulkan,DiscreteGpu)>adapter_rank(Gl,IntegratedGpu));
        assert!(adapter_rank(Dx12,Cpu)<adapter_rank(Dx12,VirtualGpu));
    }
}

/// Shows a startup failure in a native message box (there is no console in the windowed build).
fn fatal(message:&str){
    rfd::MessageDialog::new().set_title("Unable to open NetSec").set_description(message).set_level(rfd::MessageLevel::Error).show();
}
