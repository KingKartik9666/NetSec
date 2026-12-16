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
mod native_texture;
mod paths;
mod platform;
mod prefs;
mod screens;
mod spread;
mod theme;
mod trace;
mod usage;
mod widgets;

fn main(){
    trace::mark("main");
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
    trace::mark("window and renderer setup begins");
    if let Err(error)=eframe::run_native("NetSec",options,Box::new(move|cc|Ok(Box::new(app::NetSecApp::new(cc,usage))))){
        fatal(&format!("NetSec could not open its window: {error}"));
    }
}

/// The renderer. DirectX 12 with the DirectComposition swap chain is the one Windows path that presents with alpha,
/// so the see-through Modern look needs it. Only DirectX 12 is opened: Windows 10 and 11 always offer it, at worst on
/// the built-in software adapter (WARP), and also starting the Vulkan and OpenGL drivers cost about 0.3 s and 40 MB
/// at every launch for adapters that were never chosen. Only Direct3D 12 is compiled in (desktop Cargo.toml), so
/// `WGPU_BACKEND` can narrow the choice (`dx12`) but cannot bring the others back.
/// (winit allows one event loop per process, so the choice is made here, among all adapters, not by retrying.)
fn renderer()->eframe::egui_wgpu::WgpuConfiguration{
    use eframe::{egui_wgpu,wgpu};
    let mut setup=egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends=wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12);
    setup.instance_descriptor.backend_options.dx12.presentation_system=wgpu::Dx12SwapchainKind::DxgiFromVisual;
    let preferred=default_gpu();
    setup.native_adapter_selector=Some(std::sync::Arc::new(move|adapters:&[wgpu::Adapter],surface:Option<&wgpu::Surface<'_>>|{
        adapters.iter().filter(|a|surface.is_none_or(|s|a.is_surface_supported(s)))
            .max_by_key(|a|{let info=a.get_info();adapter_rank(info.backend,Some((info.vendor,info.device))==preferred,info.device_type)}).cloned()
            .ok_or_else(||"No graphics adapter can draw this window.".to_string())
    }));
    // A window of panels needs a few megabytes of GPU memory. wgpu's default hint reserves memory in 128 MB (GPU) and
    // 64 MB (upload) blocks; the memory hint starts them at 8 MB and 4 MB. Source:
    // https://docs.rs/wgpu/30.0.2/wgpu/enum.MemoryHints.html (block sizes: wgpu-hal 30 AllocationSizes::from_memory_hints).
    // Direct3D 12 also commits its shader-visible descriptor heap up front, sized by `max_non_sampler_bindings`
    // (default 1,000,000 slots, about 30 MB). egui holds one binding per live texture, a few hundred at most.
    // Source: https://docs.rs/wgpu/30.0.2/wgpu/struct.Limits.html#structfield.max_non_sampler_bindings
    let device=setup.device_descriptor.clone();
    setup.device_descriptor=std::sync::Arc::new(move|adapter|{
        let mut d=device(adapter);d.memory_hints=wgpu::MemoryHints::MemoryUsage;d.required_limits.max_non_sampler_bindings=65_536;d
    });
    egui_wgpu::WgpuConfiguration{wgpu_setup:egui_wgpu::WgpuSetup::CreateNew(setup),..Default::default()}
}

/// The PCI vendor and device ids of the GPU Windows hands to this app by default: the first DXGI adapter. On a laptop
/// with two GPUs that is the one driving the built-in display, unless the person chose "High performance" for NetSec
/// in Windows graphics settings (or the driver's profile does), and then it is the fast one. Drawing a GUI there keeps
/// the second GPU asleep and avoids copying every frame between GPUs.
#[cfg(windows)]
fn default_gpu()->Option<(u32,u32)>{
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1,IDXGIFactory1};
    // SAFETY: plain DXGI enumeration; the factory and adapter are released when dropped.
    unsafe{
        let factory:IDXGIFactory1=CreateDXGIFactory1().ok()?;
        let desc=factory.EnumAdapters1(0).ok()?.GetDesc1().ok()?;
        Some((desc.VendorId,desc.DeviceId))
    }
}
#[cfg(not(windows))]
fn default_gpu()->Option<(u32,u32)>{None}

/// Higher is better: DirectX 12 first, then the GPU Windows picks for this app (see `default_gpu`), then a discrete
/// GPU, an integrated one, a virtual one, and software last.
fn adapter_rank(backend:eframe::wgpu::Backend,preferred:bool,device:eframe::wgpu::DeviceType)->(bool,bool,u8){
    use eframe::wgpu::DeviceType::*;
    (backend==eframe::wgpu::Backend::Dx12,preferred&&device!=Cpu,match device{DiscreteGpu=>3,IntegratedGpu=>2,VirtualGpu=>1,Cpu|Other=>0})
}

#[cfg(test)]mod renderer_tests{
    use super::adapter_rank;
    use eframe::wgpu::{Backend::*,DeviceType::*};
    #[test]fn direct3d_12_wins_then_the_windows_default_then_the_faster_gpu(){
        assert!(adapter_rank(Dx12,false,IntegratedGpu)>adapter_rank(Vulkan,true,DiscreteGpu),"only DirectX 12 can show the Modern look");
        assert!(adapter_rank(Dx12,true,IntegratedGpu)>adapter_rank(Dx12,false,DiscreteGpu),"the GPU Windows gives the app wins");
        assert!(adapter_rank(Dx12,false,DiscreteGpu)>adapter_rank(Dx12,false,IntegratedGpu));
        assert!(adapter_rank(Dx12,true,Cpu)<adapter_rank(Dx12,false,VirtualGpu),"software never counts as the default");
        assert!(adapter_rank(Vulkan,false,DiscreteGpu)>adapter_rank(Gl,false,IntegratedGpu));
    }
    /// The display GPU is found on Windows (every Windows 10+ machine has at least one DXGI adapter).
    #[cfg(windows)]#[test]fn windows_names_a_default_gpu(){assert!(super::default_gpu().is_some());}
}

/// Shows a startup failure in a native message box (there is no console in the windowed build).
fn fatal(message:&str){
    rfd::MessageDialog::new().set_title("Unable to open NetSec").set_description(message).set_level(rfd::MessageLevel::Error).show();
}
