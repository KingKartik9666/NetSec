//! The Modern look's theme change (owner, 16 Dec): the new theme spreads from the theme button to the window's
//! borders as a wide, soft gradient, pixel by pixel, while the old theme diffuses as it fades.
//!
//! The old frame (a screenshot taken just before the switch) is drawn over the live new frame by two full-window
//! passes inside egui's own render pass, after everything else:
//! 1. `keep`: the framebuffer is multiplied by `q`, the new theme's share at that pixel (blend Zero, SrcAlpha);
//! 2. `fade_old`: the old frame, blurred by `q × SIGMA` and weighted by `1 − q`, is added (blend One, One).
//!
//! The result is the exact premultiplied mix `q·new + (1 − q)·old` in every channel, alpha included, so a
//! see-through window mixes correctly too (painting the old frame over the new one with alpha would stack their
//! tints). The old frame's blur comes from a mip chain built on the CPU once and a ring of taps per pixel.
use eframe::{egui_wgpu,wgpu};
use egui::{ColorImage,Pos2,Rect};
use std::sync::Arc;

/// How long the spread takes (owner: slow; theme changes are rare). Its eased tail is imperceptible, so the visible
/// sweep from the button to the far corner lasts about 1.2 s.
pub const SPREAD:f64=1.6;
/// The soft band's width, as a share of the distance from the button to the farthest corner.
pub const BAND:f32=0.6;
/// How far the old theme diffuses as it leaves, in points (its Gaussian σ when the new theme has fully arrived).
pub const SIGMA:f32=8.0;
/// Mip levels kept for the blur: σ 8 points at 200 % needs level 4.5.
const LEVELS:usize=6;

const SHADER:&str=r"
struct Spread{origin:vec2<f32>,front:f32,band:f32,sigma:f32,fade:f32,pad:vec2<f32>}
@group(0) @binding(0) var old:texture_2d<f32>;
@group(0) @binding(1) var soft:sampler;
@group(0) @binding(2) var<uniform> u:Spread;

@vertex fn cover(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
    let x=f32((i<<1u)&2u);
    let y=f32(i&2u);
    return vec4<f32>(x*2.0-1.0,1.0-y*2.0,0.0,1.0);
}

// The new theme's share at a pixel: a global fade, or the soft band behind the spreading front.
fn arrived(p:vec2<f32>)->f32{
    if(u.fade>=0.0){return u.fade;}
    return smoothstep(0.0,1.0,(u.front-distance(p,u.origin))/u.band);
}

@fragment fn keep(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32>{
    let q=arrived(p.xy);
    if(q>=1.0){discard;}
    return vec4<f32>(0.0,0.0,0.0,q);
}

// Trilinear level L blurs by about σ 2^(L-1); level log2(σ)+0.5 gives σ/√2, and a ring of eight taps at 1.15σ
// (weight 3/4) adds the rest, so the sum is close to a Gaussian of σ without visible ghost copies.
@fragment fn fade_old(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32>{
    let q=arrived(p.xy);
    if(q>=1.0){discard;}
    let size=vec2<f32>(textureDimensions(old,0));
    let uv=p.xy/size;
    let sigma=u.sigma*q;
    let lod=clamp(log2(max(sigma,1e-3))+0.5,0.0,f32(textureNumLevels(old)-1u));
    let r=1.15*sigma/size;
    var sum=textureSampleLevel(old,soft,uv,lod)*0.25;
    for(var k=0u;k<8u;k++){
        let a=f32(k)*0.7853982;
        sum+=textureSampleLevel(old,soft,uv+vec2<f32>(cos(a),sin(a))*r,lod)*0.09375;
    }
    return sum*(1.0-q);
}
";

/// The pipelines, layout, sampler and uniform buffer, kept in egui-wgpu's callback resources.
pub struct Resources{keep:wgpu::RenderPipeline,fade:wgpu::RenderPipeline,layout:wgpu::BindGroupLayout,sampler:wgpu::Sampler,uniforms:wgpu::Buffer}

/// Creates the spread's GPU resources once, for egui's render target (one sample, no depth: eframe's defaults here).
pub fn install(state:&egui_wgpu::RenderState){
    let device=&state.device;
    let module=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("netsec-theme-spread"),source:wgpu::ShaderSource::Wgsl(SHADER.into())});
    let layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{label:Some("netsec-theme-spread"),entries:&[
        wgpu::BindGroupLayoutEntry{binding:0,visibility:wgpu::ShaderStages::FRAGMENT,count:None,
            ty:wgpu::BindingType::Texture{sample_type:wgpu::TextureSampleType::Float{filterable:true},view_dimension:wgpu::TextureViewDimension::D2,multisampled:false}},
        wgpu::BindGroupLayoutEntry{binding:1,visibility:wgpu::ShaderStages::FRAGMENT,count:None,ty:wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)},
        wgpu::BindGroupLayoutEntry{binding:2,visibility:wgpu::ShaderStages::FRAGMENT,count:None,
            ty:wgpu::BindingType::Buffer{ty:wgpu::BufferBindingType::Uniform,has_dynamic_offset:false,min_binding_size:wgpu::BufferSize::new(UNIFORM_BYTES)}},
    ]});
    let pipeline_layout=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor{label:Some("netsec-theme-spread"),bind_group_layouts:&[Some(&layout)],immediate_size:0});
    let pipeline=|entry:&str,blend:wgpu::BlendComponent|device.create_render_pipeline(&wgpu::RenderPipelineDescriptor{
        label:Some(entry),layout:Some(&pipeline_layout),
        vertex:wgpu::VertexState{module:&module,entry_point:Some("cover"),compilation_options:Default::default(),buffers:&[]},
        primitive:wgpu::PrimitiveState::default(),depth_stencil:None,multisample:wgpu::MultisampleState::default(),
        fragment:Some(wgpu::FragmentState{module:&module,entry_point:Some(entry),compilation_options:Default::default(),
            targets:&[Some(wgpu::ColorTargetState{format:state.target_format,blend:Some(wgpu::BlendState{color:blend,alpha:blend}),write_mask:wgpu::ColorWrites::ALL})]}),
        multiview_mask:None,cache:None});
    let multiply=wgpu::BlendComponent{src_factor:wgpu::BlendFactor::Zero,dst_factor:wgpu::BlendFactor::SrcAlpha,operation:wgpu::BlendOperation::Add};
    let add=wgpu::BlendComponent{src_factor:wgpu::BlendFactor::One,dst_factor:wgpu::BlendFactor::One,operation:wgpu::BlendOperation::Add};
    let resources=Resources{keep:pipeline("keep",multiply),fade:pipeline("fade_old",add),
        sampler:device.create_sampler(&wgpu::SamplerDescriptor{label:Some("netsec-theme-spread"),mag_filter:wgpu::FilterMode::Linear,min_filter:wgpu::FilterMode::Linear,
            mipmap_filter:wgpu::MipmapFilterMode::Linear,..Default::default()}),
        uniforms:device.create_buffer(&wgpu::BufferDescriptor{label:Some("netsec-theme-spread"),size:UNIFORM_BYTES,usage:wgpu::BufferUsages::UNIFORM|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false}),
        layout};
    state.renderer.write().callback_resources.insert(resources);
}

/// The old frame on the GPU, with its blur levels.
#[derive(Clone)]
pub struct Old{bind_group:Arc<wgpu::BindGroup>,size:[u32;2]}
impl Old{
    /// The frame's size in pixels.
    pub fn size(&self)->[u32;2]{self.size}
}

/// Uploads the captured frame (premultiplied, as the framebuffer holds it) with its mip chain. `None` when the
/// resources were never installed or the image is empty.
pub fn upload(state:&egui_wgpu::RenderState,image:&ColorImage)->Option<Old>{
    let (w,h)=(image.width(),image.height());
    if w==0||h==0{return None;}
    let renderer=state.renderer.read();
    let resources=renderer.callback_resources.get::<Resources>()?;
    let chain=mip_chain(image.as_raw(),w,h,LEVELS);
    let extent=|w:usize,h:usize|wgpu::Extent3d{width:w as u32,height:h as u32,depth_or_array_layers:1};
    let texture=state.device.create_texture(&wgpu::TextureDescriptor{label:Some("netsec-theme-spread"),size:extent(w,h),mip_level_count:1+chain.len() as u32,
        sample_count:1,dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8Unorm,
        usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST,view_formats:&[]});
    let levels=std::iter::once((image.as_raw(),w,h)).chain(chain.iter().map(|(data,w,h)|(data.as_slice(),*w,*h)));
    for (level,(data,w,h)) in levels.enumerate(){
        state.queue.write_texture(wgpu::TexelCopyTextureInfo{texture:&texture,mip_level:level as u32,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},data,
            wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(4*w as u32),rows_per_image:Some(h as u32)},extent(w,h));
    }
    let view=texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group=state.device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("netsec-theme-spread"),layout:&resources.layout,entries:&[
        wgpu::BindGroupEntry{binding:0,resource:wgpu::BindingResource::TextureView(&view)},
        wgpu::BindGroupEntry{binding:1,resource:wgpu::BindingResource::Sampler(&resources.sampler)},
        wgpu::BindGroupEntry{binding:2,resource:resources.uniforms.as_entire_binding()},
    ]});
    Some(Old{bind_group:Arc::new(bind_group),size:[w as u32,h as u32]})
}

/// One frame of the change, in points: the front's distance from `origin`, the soft band behind it, the old frame's
/// blur when fully replaced, or a global `fade` (the new theme's share everywhere) instead of the front.
#[derive(Clone,Copy,Debug)]
pub struct Frame{pub origin:Pos2,pub front:f32,pub band:f32,pub sigma:f32,pub fade:Option<f32>}
impl Frame{
    /// The spread at progress `p` (0 to 1) from `origin` across `screen`.
    pub fn spreading(screen:Rect,origin:Pos2,p:f32,sigma:f32)->Self{
        let reach=reach(screen,origin);let band=(BAND*reach).max(1.0);
        Self{origin,front:front(p,reach,band),band,sigma,fade:None}
    }
    /// A plain crossfade: the new theme's share is `arrived` everywhere, with no blur.
    pub fn fading(arrived:f32)->Self{Self{origin:Pos2::ZERO,front:0.0,band:1.0,sigma:0.0,fade:Some(arrived.clamp(0.0,1.0))}}
}

/// The distance from `origin` to the farthest corner of `screen`.
pub fn reach(screen:Rect,origin:Pos2)->f32{
    (origin.x-screen.left()).max(screen.right()-origin.x).hypot((origin.y-screen.top()).max(screen.bottom()-origin.y))
}
/// The front's distance at progress `p`: from the button (nothing changed yet) until the band has passed the
/// farthest corner (everything changed), on CSS `ease` (a prompt start that settles gently at the borders).
pub fn front(p:f32,reach:f32,band:f32)->f32{(reach+band)*crate::motion::css_ease(p.clamp(0.0,1.0))}
/// The shader's `arrived`, for tests: the new theme's share at `distance` from the button.
pub fn arrived(distance:f32,front:f32,band:f32)->f32{
    let x=((front-distance)/band).clamp(0.0,1.0);x*x*(3.0-2.0*x)
}

/// The paint callback for one frame: covers `screen` (the whole window).
pub fn shape(screen:Rect,old:&Old,pixels_per_point:f32,frame:Frame)->egui::Shape{
    let s=pixels_per_point;
    let uniforms=[frame.origin.x*s,frame.origin.y*s,frame.front*s,(frame.band*s).max(1.0),frame.sigma*s,frame.fade.unwrap_or(-1.0),0.0,0.0];
    egui::Shape::Callback(egui_wgpu::Callback::new_paint_callback(screen,Paint{old:old.clone(),uniforms}))
}

const UNIFORM_BYTES:u64=32;
struct Paint{old:Old,uniforms:[f32;8]}
impl egui_wgpu::CallbackTrait for Paint{
    fn prepare(&self,_device:&wgpu::Device,queue:&wgpu::Queue,_screen:&egui_wgpu::ScreenDescriptor,_encoder:&mut wgpu::CommandEncoder,
        resources:&mut egui_wgpu::CallbackResources)->Vec<wgpu::CommandBuffer>{
        if let Some(r)=resources.get::<Resources>(){
            let mut bytes=[0u8;UNIFORM_BYTES as usize];
            for (chunk,v) in bytes.chunks_exact_mut(4).zip(self.uniforms){chunk.copy_from_slice(&v.to_le_bytes());}
            queue.write_buffer(&r.uniforms,0,&bytes);
        }
        Vec::new()
    }
    fn paint(&self,_info:egui::PaintCallbackInfo,pass:&mut wgpu::RenderPass<'static>,resources:&egui_wgpu::CallbackResources){
        let Some(r)=resources.get::<Resources>() else{return};
        pass.set_bind_group(0,&*self.old.bind_group,&[]);
        pass.set_pipeline(&r.keep);pass.draw(0..3,0..1);
        pass.set_pipeline(&r.fade);pass.draw(0..3,0..1);
    }
}

/// Mip levels 1 and up of an RGBA8 image (`levels` in all, level 0 being the image): each the 2×2 box average of
/// the one before, at wgpu's floor sizes (an odd last column or row folds into its neighbour by clamping).
fn mip_chain(rgba:&[u8],w:usize,h:usize,levels:usize)->Vec<(Vec<u8>,usize,usize)>{
    let mut chain:Vec<(Vec<u8>,usize,usize)>=Vec::with_capacity(levels.saturating_sub(1));
    let (mut w,mut h)=(w,h);
    for _ in 1..levels{
        if w==1&&h==1{break;}
        let next=halve(chain.last().map_or(rgba,|(data,_,_)|data.as_slice()),w,h);
        (w,h)=(next.1,next.2);
        chain.push(next);
    }
    chain
}
fn halve(src:&[u8],w:usize,h:usize)->(Vec<u8>,usize,usize){
    let (nw,nh)=((w/2).max(1),(h/2).max(1));
    let mut out=vec![0u8;nw*nh*4];
    for (y,row) in out.chunks_exact_mut(nw*4).enumerate(){
        let (a,b)=((2*y).min(h-1)*w*4,(2*y+1).min(h-1)*w*4);
        let (top,bottom)=(&src[a..a+w*4],&src[b..b+w*4]);
        for (x,px) in row.chunks_exact_mut(4).enumerate(){
            let (l,r)=((2*x).min(w-1)*4,(2*x+1).min(w-1)*4);
            for c in 0..4{
                px[c]=((u16::from(top[l+c])+u16::from(top[r+c])+u16::from(bottom[l+c])+u16::from(bottom[r+c])+2)>>2) as u8;
            }
        }
    }
    (out,nw,nh)
}

#[cfg(test)]
mod tests{
    use super::*;

    #[test]fn mip_sizes_floor_like_wgpu(){
        let image=vec![255u8;5*3*4];
        let sizes:Vec<_>=mip_chain(&image,5,3,6).into_iter().map(|(data,w,h)|{assert_eq!(data.len(),w*h*4);(w,h)}).collect();
        assert_eq!(sizes,[(2,1),(1,1)]);
        assert_eq!(mip_chain(&vec![0u8;64*16*4],64,16,6).len(),5);
    }

    #[test]fn halving_averages_and_keeps_premultiplied(){
        // 2×2: opaque white, transparent, half-white at half alpha, opaque black.
        let src=[255,255,255,255, 0,0,0,0, 128,128,128,128, 0,0,0,255];
        let (out,w,h)=halve(&src,2,2);
        assert_eq!((w,h),(1,1));
        assert_eq!(out,[96,96,96,160]);
        assert!(out[..3].iter().all(|&c|c<=out[3]));
    }

    #[test]fn the_band_moves_from_the_button_to_the_borders(){
        let screen=Rect::from_min_size(Pos2::ZERO,egui::vec2(1200.0,800.0));
        let origin=Pos2::new(1100.0,60.0);
        let start=Frame::spreading(screen,origin,0.0,SIGMA);
        // Nothing has changed yet, even at the button.
        assert_eq!(arrived(0.0,start.front,start.band),0.0);
        let end=Frame::spreading(screen,origin,1.0,SIGMA);
        // Everything has changed, even the farthest corner.
        assert_eq!(arrived(reach(screen,origin),end.front,end.band),1.0);
        // A quarter of the way in, the far corner is untouched; halfway, the button's surroundings are fully new
        // and the share falls with distance through a wide, soft band.
        let share=|p:f32,k:usize|{let f=Frame::spreading(screen,origin,p,SIGMA);arrived(k as f32*0.1*reach(screen,origin),f.front,f.band)};
        assert_eq!(share(0.25,10),0.0);
        let shares:Vec<f32>=(0..=10).map(|k|share(0.5,k)).collect();
        assert!(shares.windows(2).all(|w|w[1]<=w[0]),"{shares:?}");
        assert_eq!(shares[0],1.0);assert!(shares[10]<0.5,"{shares:?}");
        assert!(shares.iter().filter(|&&q|q>0.0&&q<1.0).count()>=4,"the band is wide and soft: {shares:?}");
    }

    #[test]fn the_front_only_advances(){
        let fronts:Vec<f32>=(0..=20).map(|k|front(k as f32/20.0,1000.0,600.0)).collect();
        assert!(fronts.windows(2).all(|w|w[1]>=w[0]));
        assert_eq!(fronts[0],0.0);assert!((fronts[20]-1600.0).abs()<1e-3);
    }

    #[test]fn the_shader_is_valid_wgsl(){
        let module=naga::front::wgsl::parse_str(SHADER).expect("parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::empty()).validate(&module).expect("validates");
        for entry in ["cover","keep","fade_old"]{assert!(module.entry_points.iter().any(|e|e.name==entry),"{entry}");}
    }

    #[test]fn fading_is_global_and_clamped(){
        assert_eq!(Frame::fading(1.4).fade,Some(1.0));
        assert_eq!(Frame::fading(0.3).sigma,0.0);
    }
}
