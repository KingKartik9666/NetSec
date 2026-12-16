//! Textures uploaded on a worker thread and drawn through egui as native (user) textures.
//!
//! `egui::Context::load_texture` only queues the image: egui-wgpu creates and fills the texture while painting the next
//! frame, on the UI thread. A full-window image there cost 1-2 ms, and over 10 ms the first time the GPU allocator had
//! to reserve a new memory block. Creating the texture on the worker that prepared the image keeps all of that off
//! the frame; only the registration (a bind group) takes egui-wgpu's renderer lock.
//!
//! wgpu's `Device` and `Queue` may be used from any thread. `Queue::write_texture` copies the data into staging memory
//! at once and the GPU copy runs at the next submit (the UI thread's next frame).
//! Source: https://docs.rs/wgpu/30.0.2/wgpu/struct.Queue.html#method.write_buffer (performance considerations, which
//! `write_texture` shares).
use eframe::{egui_wgpu,wgpu};
use egui::mutex::RwLock;
use std::sync::Arc;

/// What a worker thread needs to upload a texture and hand it to egui-wgpu.
#[derive(Clone)]
pub struct Uploader{device:wgpu::Device,queue:wgpu::Queue,renderer:Arc<RwLock<egui_wgpu::Renderer>>}

impl Uploader{
    pub fn new(state:&egui_wgpu::RenderState)->Self{
        Uploader{device:state.device.clone(),queue:state.queue.clone(),renderer:Arc::clone(&state.renderer)}
    }

    /// Uploads `image` and registers it with linear filtering, clamped at the edges: what `TextureOptions::LINEAR`
    /// gives a managed texture, in the same format (premultiplied sRGB bytes in `Rgba8Unorm`), so it draws the same.
    /// `None` for an empty image.
    pub fn upload(&self,image:&egui::ColorImage,label:&str)->Option<Texture>{
        let [w,h]=[image.width(),image.height()];
        if w==0||h==0{return None;}
        let size=wgpu::Extent3d{width:w as u32,height:h as u32,depth_or_array_layers:1};
        let texture=self.device.create_texture(&wgpu::TextureDescriptor{label:Some(label),size,mip_level_count:1,sample_count:1,
            dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8Unorm,
            usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST,view_formats:&[]});
        self.queue.write_texture(wgpu::TexelCopyTextureInfo{texture:&texture,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},
            image.as_raw(),wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(4*w as u32),rows_per_image:Some(h as u32)},size);
        let view=texture.create_view(&wgpu::TextureViewDescriptor::default());
        let id=self.renderer.write().register_native_texture(&self.device,&view,wgpu::FilterMode::Linear);
        Some(Texture{id,renderer:Arc::clone(&self.renderer),_texture:texture})
    }
}

/// A texture registered with egui-wgpu; unregistered when dropped. Drop it outside egui-wgpu's paint (any time during
/// the UI pass): wgpu keeps the GPU memory until frames already submitted are done with it.
pub struct Texture{id:egui::TextureId,renderer:Arc<RwLock<egui_wgpu::Renderer>>,_texture:wgpu::Texture}

impl Texture{
    pub fn id(&self)->egui::TextureId{self.id}
}

impl Drop for Texture{
    fn drop(&mut self){self.renderer.write().free_texture(&self.id);}
}

#[cfg(test)]
mod tests{
    use super::*;

    /// A worker thread uploads the image, egui-wgpu then knows its id, and dropping the texture unregisters it. Runs on
    /// Windows' WARP software adapter (skips without one).
    #[test]fn uploads_on_a_worker_registers_and_frees(){
        let instance=wgpu::Instance::new(wgpu::InstanceDescriptor{backends:wgpu::Backends::DX12,..wgpu::InstanceDescriptor::new_without_display_handle()});
        let Ok(adapter)=pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions{force_fallback_adapter:true,..Default::default()}))
            else{eprintln!("skipped: no DirectX 12 fallback adapter");return};
        let (device,queue)=pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        let renderer=Arc::new(RwLock::new(egui_wgpu::Renderer::new(&device,wgpu::TextureFormat::Bgra8Unorm,egui_wgpu::RendererOptions::default())));
        let uploader=Uploader{device,queue,renderer:Arc::clone(&renderer)};
        let image=egui::ColorImage::new([3,2],vec![egui::Color32::RED;6]);
        let worker=uploader.clone();
        let texture=std::thread::spawn(move||worker.upload(&image,"test")).join().expect("worker").expect("uploaded");
        let id=texture.id();
        assert!(matches!(id,egui::TextureId::User(_)));
        assert!(renderer.read().texture(&id).is_some());
        drop(texture);
        assert!(renderer.read().texture(&id).is_none(),"dropping unregisters");
        assert!(uploader.upload(&egui::ColorImage::new([0,0],vec![]),"empty").is_none());
    }
}
