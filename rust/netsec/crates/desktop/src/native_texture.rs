//! Textures uploaded on a worker thread and drawn through egui as native (user) textures.
//!
//! `egui::Context::load_texture` only queues the image: egui-wgpu creates and fills the texture while painting the next
//! frame, on the UI thread. A full-window image there cost 1-2 ms, and over 10 ms the first time the GPU allocator had
//! to reserve a new memory block. Creating and filling the texture on the worker that prepared the image moves that
//! CPU work off the frame; the registration (a bind group) takes egui-wgpu's renderer lock.
//!
//! The worker does not use `Queue::write_texture`: wgpu-core holds the queue's pending-writes lock while that call
//! allocates its staging buffer and copies the image in, and the UI thread needs the same lock every frame (its
//! `write_buffer_with` and `submit`), so a full-window upload made the frame wait out the copy. [`fill`] copies into
//! a buffer the worker maps itself, with no queue lock held, and submits the buffer-to-texture copy, which takes the
//! lock only briefly. What it cannot avoid: allocating the buffer and texture takes wgpu-hal's allocator lock, which
//! the frame's own small staging buffers also take.
//! wgpu's `Device` and `Queue` may be used from any thread; a submission from the worker happens before the texture
//! is registered, so every frame that draws it is submitted, and runs on the GPU, after the copy.
//! Sources: https://docs.rs/wgpu/30.0.2/wgpu/struct.Buffer.html#mapping-buffers (`mapped_at_creation`),
//! https://docs.rs/wgpu/30.0.2/wgpu/struct.CommandEncoder.html#method.copy_buffer_to_texture and
//! https://docs.rs/wgpu/30.0.2/wgpu/constant.COPY_BYTES_PER_ROW_ALIGNMENT.html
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
        fill(&self.device,&self.queue,&texture,&[(image.as_raw(),w,h)]);
        let view=texture.create_view(&wgpu::TextureViewDescriptor::default());
        let id=self.renderer.write().register_native_texture(&self.device,&view,wgpu::FilterMode::Linear);
        Some(Texture{id,renderer:Arc::clone(&self.renderer),_texture:texture})
    }
}

/// One mip level: tightly packed RGBA rows, its width and its height.
pub type Level<'a>=(&'a [u8],usize,usize);

/// Fills `texture`'s mip levels `0..levels.len()` from `levels` and submits the copy (see the module notes). Falls back
/// to `Queue::write_texture` if the staging buffer cannot be mapped.
pub fn fill(device:&wgpu::Device,queue:&wgpu::Queue,texture:&wgpu::Texture,levels:&[Level<'_>]){
    // Buffer-to-texture copies need each row to start at a multiple of 256 bytes.
    let align=wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let stride=|w:usize|(4*w).div_ceil(align)*align;
    let total:usize=levels.iter().map(|&(_,w,h)|stride(w)*h).sum();
    if total==0{return;}
    let buffer=device.create_buffer(&wgpu::BufferDescriptor{label:Some("netsec-upload"),size:total as u64,
        usage:wgpu::BufferUsages::MAP_WRITE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:true});
    let mapped=buffer.slice(..).get_mapped_range_mut().map(|mut view|{
        let mut at=0;
        for &(data,w,h) in levels{
            let (row,padded)=(4*w,stride(w));
            for (y,source) in data.chunks_exact(row).take(h).enumerate(){view.slice(at+y*padded..at+y*padded+row).copy_from_slice(source);}
            at+=padded*h;
        }
    });
    let place=|level:usize|wgpu::TexelCopyTextureInfo{texture,mip_level:level as u32,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All};
    let extent=|w:usize,h:usize|wgpu::Extent3d{width:w as u32,height:h as u32,depth_or_array_layers:1};
    if mapped.is_err(){
        for (level,&(data,w,h)) in levels.iter().enumerate(){
            queue.write_texture(place(level),data,wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(4*w as u32),rows_per_image:Some(h as u32)},extent(w,h));
        }
        return;
    }
    buffer.unmap();
    let mut encoder=device.create_command_encoder(&wgpu::CommandEncoderDescriptor{label:Some("netsec-upload")});
    let mut at=0;
    for (level,&(_,w,h)) in levels.iter().enumerate(){
        let layout=wgpu::TexelCopyBufferLayout{offset:at as u64,bytes_per_row:Some(stride(w) as u32),rows_per_image:Some(h as u32)};
        encoder.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo{buffer:&buffer,layout},place(level),extent(w,h));
        at+=stride(w)*h;
    }
    queue.submit([encoder.finish()]);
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

    /// `fill` pads each row to 256 bytes and places every mip level where it belongs: each level read back matches.
    #[test]fn fill_places_padded_rows_in_every_level(){
        let instance=wgpu::Instance::new(wgpu::InstanceDescriptor{backends:wgpu::Backends::DX12,..wgpu::InstanceDescriptor::new_without_display_handle()});
        let Ok(adapter)=pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions{force_fallback_adapter:true,..Default::default()}))
            else{eprintln!("skipped: no DirectX 12 fallback adapter");return};
        let (device,queue)=pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        // 37 px rows are 148 bytes (padded to 256); level 1 of a 37x5 texture is 18x2.
        let (w,h,w1,h1)=(37usize,5usize,18usize,2usize);
        let level0:Vec<u8>=(0..w*h*4).map(|i|(i%251) as u8).collect();
        let level1:Vec<u8>=(0..w1*h1*4).map(|i|(i*7%253) as u8).collect();
        let texture=device.create_texture(&wgpu::TextureDescriptor{label:None,size:wgpu::Extent3d{width:w as u32,height:h as u32,depth_or_array_layers:1},mip_level_count:2,
            sample_count:1,dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8Unorm,
            usage:wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC,view_formats:&[]});
        fill(&device,&queue,&texture,&[(&level0,w,h),(&level1,w1,h1)]);
        for (level,(data,w,h)) in [(&level0,w,h),(&level1,w1,h1)].into_iter().enumerate(){
            let row=(4*w).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
            let readback=device.create_buffer(&wgpu::BufferDescriptor{label:None,size:(row*h) as u64,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
            let mut encoder=device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo{texture:&texture,mip_level:level as u32,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},
                wgpu::TexelCopyBufferInfo{buffer:&readback,layout:wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(row as u32),rows_per_image:Some(h as u32)}},
                wgpu::Extent3d{width:w as u32,height:h as u32,depth_or_array_layers:1});
            queue.submit([encoder.finish()]);
            readback.slice(..).map_async(wgpu::MapMode::Read,|r|r.expect("map"));
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let mapped=readback.slice(..).get_mapped_range().expect("mapped");
            for y in 0..h{assert_eq!(&mapped[y*row..y*row+4*w],&data[y*4*w..(y+1)*4*w],"level {level} row {y}");}
        }
    }
}
