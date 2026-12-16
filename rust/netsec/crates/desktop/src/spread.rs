//! The Modern look's theme change (owner, 16 Dec): the new theme spreads from the theme button to the window's
//! borders as a wide, soft gradient, pixel by pixel, while the old theme diffuses as it fades.
//!
//! The old frame (a screenshot taken just before the switch) is drawn over the live new frame by two full-window
//! passes inside egui's own render pass, after everything else:
//! 1. `keep`: the framebuffer is multiplied by `q`, the new theme's share at that pixel (blend Zero, SrcAlpha);
//! 2. `fade_old`: the old frame, blurred by `q × σ` and weighted by `1 − q`, is added (blend One, One).
//!
//! The result is the exact premultiplied mix `q·new + (1 − q)·old` in every channel, alpha included, so a
//! see-through window mixes correctly too (painting the old frame over the new one with alpha would stack their
//! tints). The old frame's blur comes from a mip chain built on the CPU once and a ring of taps per pixel.
//!
//! Anything that would move the live frame under the frozen one finishes the change early: `finish` raises every
//! pixel's share to 1 over a short fade, so nothing ghosts and nothing cuts.
use eframe::{egui_wgpu,wgpu};
use egui::{ColorImage,Pos2,Rect};
use std::{borrow::Cow,sync::Arc};

/// How long the spread takes (owner: slow; theme changes are rare). The area round the button turns within about
/// 0.2 s; the band reaches the farthest corner at about 1.2 s, and the rest is an imperceptible tail.
pub const SPREAD:f64=1.6;
/// The soft band's width, as a share of the distance from the button to the farthest corner.
pub const BAND:f32=0.6;
/// How far the old theme diffuses as it leaves, in points (its Gaussian σ when the new theme has fully arrived).
pub const SIGMA:f32=8.0;
/// Mip levels kept for the blur: σ 8 points at 200 % needs level 4.5. A crossfade uses level 0 alone.
pub const LEVELS:usize=6;

/// The blur's weights: the centre tap and each of the eight ring taps (centre + 8 × ring = 1), as in the shader.
#[cfg(test)]const CENTRE:f32=0.25;
#[cfg(test)]const RING:f32=0.09375;

const SHADER:&str=r"
struct Spread{origin:vec2<f32>,front:f32,band:f32,sigma:f32,fade:f32,finish:f32,levels:f32}
@group(0) @binding(0) var old:texture_2d<f32>;
@group(0) @binding(1) var soft:sampler;
@group(0) @binding(2) var<uniform> u:Spread;
const CENTRE:f32=0.25;
const RING:f32=0.09375;

@vertex fn cover(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
    let x=f32((i<<1u)&2u);
    let y=f32(i&2u);
    return vec4<f32>(x*2.0-1.0,1.0-y*2.0,0.0,1.0);
}

// Where the new theme has reached: a global fade, or the soft band behind the spreading front.
fn reached(p:vec2<f32>)->f32{
    if(u.fade>=0.0){return u.fade;}
    return smoothstep(0.0,1.0,(u.front-distance(p,u.origin))/u.band);
}
// The new frame's share: what has been reached, raised to 1 by an early finish.
fn share(reached:f32)->f32{return 1.0-(1.0-reached)*(1.0-u.finish);}

@fragment fn keep(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32>{
    let q=share(reached(p.xy));
    if(q>=1.0){discard;}
    return vec4<f32>(0.0,0.0,0.0,q);
}

// Trilinear level L blurs by about σ 2^(L-1); level log2(σ)+0.5 gives σ/√2, and a ring of eight taps at 1.15σ
// (weight 3/4) adds the rest, so the sum is close to a Gaussian of σ without visible ghost copies. The texture is
// padded to whole level-5 texels, so every level lines up with level 0 at uv = position / size.
@fragment fn fade_old(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32>{
    let r0=reached(p.xy);
    let q=share(r0);
    if(q>=1.0){discard;}
    let size=vec2<f32>(textureDimensions(old,0));
    let uv=p.xy/size;
    if(u.sigma<=0.0){return textureSampleLevel(old,soft,uv,0.0)*(1.0-q);}
    let sigma=u.sigma*r0;
    let lod=clamp(log2(max(sigma,1e-3))+0.5,0.0,u.levels-1.0);
    let r=1.15*sigma/size;
    var sum=textureSampleLevel(old,soft,uv,lod)*CENTRE;
    for(var k=0u;k<8u;k++){
        let a=f32(k)*0.7853982;
        sum+=textureSampleLevel(old,soft,uv+vec2<f32>(cos(a),sin(a))*r,lod)*RING;
    }
    return sum*(1.0-q);
}
";

/// The pipelines, layout, sampler and uniform buffer, kept in egui-wgpu's callback resources.
pub struct Resources{keep:wgpu::RenderPipeline,fade:wgpu::RenderPipeline,layout:wgpu::BindGroupLayout,sampler:wgpu::Sampler,uniforms:wgpu::Buffer}

/// Creates the spread's GPU resources once, for egui's render target. Only the DirectX 12 renderer (the one Modern
/// needs) installs them; without them the theme change falls back to the plain crossfade. Compiling the shader and
/// two pipelines takes tens of milliseconds, so it runs on its own thread instead of delaying the first frame.
pub fn install(state:&egui_wgpu::RenderState){
    let (device,format,renderer)=(state.device.clone(),state.target_format,state.renderer.clone());
    let spawned=std::thread::Builder::new().name("netsec-spread-init".into()).spawn(move||{
        let resources=Resources::new(&device,format);renderer.write().callback_resources.insert(resources);
    });
    // Without a thread the theme change simply keeps the crossfade.
    drop(spawned);
}

/// What putting a captured frame on the GPU needs, cloned out of the renderer (wgpu handles are cheap shared clones)
/// so a worker thread can build the blur levels and upload them without holding the renderer's lock while the UI
/// thread paints. Uploads written there reach the GPU with the UI thread's next submit, before anything samples them.
pub struct Uploader{device:wgpu::Device,queue:wgpu::Queue,layout:wgpu::BindGroupLayout,sampler:wgpu::Sampler,uniforms:wgpu::Buffer}

/// `None` until the resources are installed (see `install`).
pub fn uploader(state:&egui_wgpu::RenderState)->Option<Uploader>{
    let renderer=state.renderer.read();
    let r=renderer.callback_resources.get::<Resources>()?;
    Some(Uploader{device:state.device.clone(),queue:state.queue.clone(),layout:r.layout.clone(),sampler:r.sampler.clone(),uniforms:r.uniforms.clone()})
}

impl Resources{
    /// One sample and no depth: eframe's defaults here (`NativeOptions::multisampling` 0, `depth_buffer` 0).
    pub fn new(device:&wgpu::Device,format:wgpu::TextureFormat)->Self{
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
                targets:&[Some(wgpu::ColorTargetState{format,blend:Some(wgpu::BlendState{color:blend,alpha:blend}),write_mask:wgpu::ColorWrites::ALL})]}),
            multiview_mask:None,cache:None});
        let multiply=wgpu::BlendComponent{src_factor:wgpu::BlendFactor::Zero,dst_factor:wgpu::BlendFactor::SrcAlpha,operation:wgpu::BlendOperation::Add};
        let add=wgpu::BlendComponent{src_factor:wgpu::BlendFactor::One,dst_factor:wgpu::BlendFactor::One,operation:wgpu::BlendOperation::Add};
        Self{keep:pipeline("keep",multiply),fade:pipeline("fade_old",add),
            sampler:device.create_sampler(&wgpu::SamplerDescriptor{label:Some("netsec-theme-spread"),mag_filter:wgpu::FilterMode::Linear,min_filter:wgpu::FilterMode::Linear,
                mipmap_filter:wgpu::MipmapFilterMode::Linear,..Default::default()}),
            uniforms:device.create_buffer(&wgpu::BufferDescriptor{label:Some("netsec-theme-spread"),size:UNIFORM_BYTES,usage:wgpu::BufferUsages::UNIFORM|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false}),
            layout}
    }

    fn write(&self,queue:&wgpu::Queue,uniforms:&[f32;8]){
        let mut bytes=[0u8;UNIFORM_BYTES as usize];
        for (chunk,v) in bytes.chunks_exact_mut(4).zip(uniforms){chunk.copy_from_slice(&v.to_le_bytes());}
        queue.write_buffer(&self.uniforms,0,&bytes);
    }

    fn draw(&self,pass:&mut wgpu::RenderPass<'_>,old:&Old){
        pass.set_bind_group(0,&*old.bind_group,&[]);
        pass.set_pipeline(&self.keep);pass.draw(0..3,0..1);
        pass.set_pipeline(&self.fade);pass.draw(0..3,0..1);
    }
}

impl Uploader{
    /// Uploads the captured frame (premultiplied, as the framebuffer holds it) with `levels` blur levels (1 for a plain
    /// crossfade). `None` when the image is empty.
    pub fn upload(&self,image:&ColorImage,levels:usize)->Option<Old>{
        let Uploader{device,queue,..}=self;
        let (w,h)=(image.width(),image.height());
        if w==0||h==0{return None;}
        let levels=levels.clamp(1,LEVELS);
        let (base,pw,ph)=pad(image.as_raw(),w,h,1<<(levels-1));
        let chain=mip_chain(&base,pw,ph,levels);
        let extent=|w:usize,h:usize|wgpu::Extent3d{width:w as u32,height:h as u32,depth_or_array_layers:1};
        let texture=device.create_texture(&wgpu::TextureDescriptor{label:Some("netsec-theme-spread"),size:extent(pw,ph),mip_level_count:1+chain.len() as u32,
            sample_count:1,dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8Unorm,
            usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST,view_formats:&[]});
        let all=std::iter::once((&*base,pw,ph)).chain(chain.iter().map(|(data,w,h)|(data.as_slice(),*w,*h)));
        for (level,(data,w,h)) in all.enumerate(){
            queue.write_texture(wgpu::TexelCopyTextureInfo{texture:&texture,mip_level:level as u32,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},data,
                wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(4*w as u32),rows_per_image:Some(h as u32)},extent(w,h));
        }
        let view=texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group=device.create_bind_group(&wgpu::BindGroupDescriptor{label:Some("netsec-theme-spread"),layout:&self.layout,entries:&[
            wgpu::BindGroupEntry{binding:0,resource:wgpu::BindingResource::TextureView(&view)},
            wgpu::BindGroupEntry{binding:1,resource:wgpu::BindingResource::Sampler(&self.sampler)},
            wgpu::BindGroupEntry{binding:2,resource:self.uniforms.as_entire_binding()},
        ]});
        Some(Old{bind_group:Arc::new(bind_group),size:[w as u32,h as u32],levels:1+chain.len() as u32})
    }
}

/// The old frame on the GPU, with its blur levels.
#[derive(Clone)]
pub struct Old{bind_group:Arc<wgpu::BindGroup>,size:[u32;2],levels:u32}
impl Old{
    /// The captured frame's size in pixels (before padding).
    pub fn size(&self)->[u32;2]{self.size}
}

/// One frame of the change, in points: the front's distance from `origin`, the soft band behind it, the old frame's
/// blur when fully replaced, a global `fade` (the new theme's share everywhere) instead of the front, and how far an
/// early finish has gone (0 none, 1 done).
#[derive(Clone,Copy,Debug)]
pub struct Frame{pub origin:Pos2,pub front:f32,pub band:f32,pub sigma:f32,pub fade:Option<f32>,pub finish:f32}
impl Frame{
    /// The spread at progress `p` (0 to 1) from `origin` across `screen`.
    pub fn spreading(screen:Rect,origin:Pos2,p:f32,sigma:f32)->Self{
        let reach=reach(screen,origin);let band=(BAND*reach).max(1.0);
        Self{origin,front:front(p,reach,band),band,sigma,fade:None,finish:0.0}
    }
    /// A plain crossfade: the new theme's share is `arrived` everywhere, with no blur.
    pub fn fading(arrived:f32)->Self{Self{origin:Pos2::ZERO,front:0.0,band:1.0,sigma:0.0,fade:Some(arrived.clamp(0.0,1.0)),finish:0.0}}
    /// The same frame with an early finish `f` (0 to 1) applied.
    pub fn finishing(self,f:f32)->Self{Self{finish:f.clamp(0.0,1.0),..self}}
    /// The uniforms in pixels, in the WGSL `Spread` struct's order.
    fn uniforms(&self,pixels_per_point:f32,levels:u32)->[f32;8]{
        let s=pixels_per_point;
        [self.origin.x*s,self.origin.y*s,self.front*s,(self.band*s).max(1.0),self.sigma*s,self.fade.unwrap_or(-1.0),self.finish,levels as f32]
    }
}

/// The distance from `origin` to the farthest corner of `screen`.
pub fn reach(screen:Rect,origin:Pos2)->f32{
    (origin.x-screen.left()).max(screen.right()-origin.x).hypot((origin.y-screen.top()).max(screen.bottom()-origin.y))
}
/// The front's distance at progress `p`: from the button (nothing changed yet) until the band has passed the
/// farthest corner (everything changed). An ease-out with a firm start, so the area round the button answers the
/// click at once (40 % changed at 100 ms) while the band settles gently at the borders.
pub fn front(p:f32,reach:f32,band:f32)->f32{(reach+band)*crate::motion::bezier(0.2,0.5,0.3,1.0,p.clamp(0.0,1.0))}
/// The shader's `reached`, for tests: the new theme's share at `distance` from the button.
#[cfg(test)]fn arrived(distance:f32,front:f32,band:f32)->f32{
    let x=((front-distance)/band).clamp(0.0,1.0);x*x*(3.0-2.0*x)
}

/// The paint callback for one frame: covers `screen` (the whole window).
pub fn shape(screen:Rect,old:&Old,pixels_per_point:f32,frame:Frame)->egui::Shape{
    egui::Shape::Callback(egui_wgpu::Callback::new_paint_callback(screen,Paint{old:old.clone(),uniforms:frame.uniforms(pixels_per_point,old.levels)}))
}

const UNIFORM_BYTES:u64=32;
struct Paint{old:Old,uniforms:[f32;8]}
impl egui_wgpu::CallbackTrait for Paint{
    fn prepare(&self,_device:&wgpu::Device,queue:&wgpu::Queue,_screen:&egui_wgpu::ScreenDescriptor,_encoder:&mut wgpu::CommandEncoder,
        resources:&mut egui_wgpu::CallbackResources)->Vec<wgpu::CommandBuffer>{
        if let Some(r)=resources.get::<Resources>(){r.write(queue,&self.uniforms);}
        Vec::new()
    }
    fn paint(&self,_info:egui::PaintCallbackInfo,pass:&mut wgpu::RenderPass<'static>,resources:&egui_wgpu::CallbackResources){
        if let Some(r)=resources.get::<Resources>(){r.draw(pass,&self.old);}
    }
}

/// The RGBA8 image grown to whole multiples of `multiple` pixels by repeating its last column and row, so that
/// each halving is exact: level L texel i then covers level-0 pixels [i·2^L, (i+1)·2^L), as the shader assumes.
fn pad(rgba:&[u8],w:usize,h:usize,multiple:usize)->(Cow<'_,[u8]>,usize,usize){
    let (pw,ph)=(w.next_multiple_of(multiple),h.next_multiple_of(multiple));
    if (pw,ph)==(w,h){return (Cow::Borrowed(rgba),w,h);}
    let mut out=Vec::with_capacity(pw*ph*4);
    for y in 0..ph{
        let row=&rgba[y.min(h-1)*w*4..(y.min(h-1)+1)*w*4];
        out.extend_from_slice(row);
        let last=&row[(w-1)*4..];
        for _ in w..pw{out.extend_from_slice(last);}
    }
    (Cow::Owned(out),pw,ph)
}

/// Mip levels 1 and up of an RGBA8 image (`levels` in all, level 0 being the image): each the 2×2 box average of
/// the one before, at wgpu's floor sizes. `pad` first, so the sizes halve exactly.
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

    #[test]fn padding_lines_every_level_up_with_the_frame(){
        // 37 × 3 pixels whose red channel is the column: after padding to 4, level 2 texel i must average columns
        // 4i to 4i+3 (the last ones repeating column 36), never a stretched range.
        let (w,h)=(37,3);
        let image:Vec<u8>=(0..h).flat_map(|_|(0..w).flat_map(|x|[x as u8,0,0,255])).collect();
        let (base,pw,ph)=pad(&image,w,h,4);
        assert_eq!((pw,ph),(40,4));
        let chain=mip_chain(&base,pw,ph,3);
        let (level2,w2,_)=&chain[1];
        assert_eq!(*w2,10);
        for i in 0..*w2{
            let columns:Vec<f32>=(4*i..4*i+4).map(|x|x.min(w-1) as f32).collect();
            let expected=columns.iter().sum::<f32>()/4.0;
            assert!((f32::from(level2[i*4])-expected).abs()<=1.0,"texel {i}: {} vs {expected}",level2[i*4]);
        }
        // Already whole multiples: nothing is copied.
        let whole=vec![0u8;36*4*4];
        assert!(matches!(pad(&whole,36,4,4).0,Cow::Borrowed(_)));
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
        let origin=Pos2::new(1133.0,86.0);
        let at=|seconds:f64,k:usize|{let f=Frame::spreading(screen,origin,(seconds/SPREAD) as f32,SIGMA);arrived(k as f32*0.1*reach(screen,origin),f.front,f.band)};
        // Nothing has changed at the click, even at the button.
        assert_eq!(at(0.0,0),0.0);
        // The button's surroundings answer at once (owner: the change starts from the button).
        assert!(at(0.1,0)>=0.3,"{}",at(0.1,0));
        assert!(at(0.25,0)>=0.98);
        // The far corner is untouched early on and fully changed well before the end.
        assert_eq!(at(0.15,10),0.0);
        assert!(at(1.25,10)>=0.98,"{}",at(1.25,10));
        assert_eq!(at(SPREAD,10),1.0);
        // Midway the share falls with distance through a wide, soft band.
        let shares:Vec<f32>=(0..=10).map(|k|at(0.5,k)).collect();
        assert!(shares.windows(2).all(|w|w[1]<=w[0]),"{shares:?}");
        assert!(shares.iter().filter(|&&q|q>0.0&&q<1.0).count()>=4,"the band is wide and soft: {shares:?}");
    }

    #[test]fn the_front_only_advances(){
        let fronts:Vec<f32>=(0..=20).map(|k|front(k as f32/20.0,1000.0,600.0)).collect();
        assert!(fronts.windows(2).all(|w|w[1]>=w[0]));
        assert_eq!(fronts[0],0.0);assert!((fronts[20]-1600.0).abs()<1e-3);
    }

    #[test]fn fading_is_global_and_clamped(){
        assert_eq!(Frame::fading(1.4).fade,Some(1.0));
        assert_eq!(Frame::fading(0.3).sigma,0.0);
        assert_eq!(Frame::fading(0.3).finishing(2.0).finish,1.0);
    }

    #[test]fn the_shader_is_valid_wgsl(){
        let module=naga::front::wgsl::parse_str(SHADER).expect("parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::empty()).validate(&module).expect("validates");
        for entry in ["cover","keep","fade_old"]{assert!(module.entry_points.iter().any(|e|e.name==entry),"{entry}");}
    }

    /// The Rust uniforms land on the WGSL struct's members, and the blur weights agree and sum to one.
    #[test]fn the_uniforms_and_weights_match_the_shader(){
        let module=naga::front::wgsl::parse_str(SHADER).expect("parses");
        let (_,global)=module.global_variables.iter().find(|(_,g)|g.name.as_deref()==Some("u")).expect("uniform u");
        let naga::TypeInner::Struct{members,span}=&module.types[global.ty].inner else{panic!("u is a struct")};
        assert_eq!(u64::from(*span),UNIFORM_BYTES);
        let layout:Vec<(String,u32)>=members.iter().map(|m|(m.name.clone().unwrap_or_default(),m.offset)).collect();
        let expected=[("origin",0),("front",8),("band",12),("sigma",16),("fade",20),("finish",24),("levels",28)];
        assert_eq!(layout,expected.map(|(n,o)|(n.to_owned(),o)));
        let frame=Frame{origin:Pos2::new(1.0,2.0),front:3.0,band:4.0,sigma:5.0,fade:Some(0.5),finish:0.25};
        assert_eq!(frame.uniforms(2.0,6),[2.0,4.0,6.0,8.0,10.0,0.5,0.25,6.0]);
        assert_eq!(Frame::spreading(Rect::from_min_size(Pos2::ZERO,egui::vec2(10.0,10.0)),Pos2::ZERO,0.5,1.0).uniforms(1.0,1)[5],-1.0,"a spread has no global fade");
        let constant=|name:&str|{
            let (_,c)=module.constants.iter().find(|(_,c)|c.name.as_deref()==Some(name)).expect(name);
            match module.global_expressions[c.init]{naga::Expression::Literal(naga::Literal::F32(v))=>v,ref e=>panic!("{name}: {e:?}")}
        };
        assert_eq!((constant("CENTRE"),constant("RING")),(CENTRE,RING));
        assert!((CENTRE+8.0*RING-1.0).abs()<1e-6);
    }

    /// Renders the two passes on a real device (Windows' WARP software adapter, or skips without one) and checks the
    /// composition: the old frame at the start, the new one at the end or after a finish, and the exact mix between.
    #[test]fn the_passes_mix_the_frames_exactly(){
        let instance=wgpu::Instance::new(wgpu::InstanceDescriptor{backends:wgpu::Backends::DX12,..wgpu::InstanceDescriptor::new_without_display_handle()});
        let Ok(adapter)=pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions{force_fallback_adapter:true,..Default::default()}))
            else{eprintln!("skipped: no DirectX 12 fallback adapter");return};
        let (device,queue)=pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        let (w,h)=(64u32,48u32);
        let format=wgpu::TextureFormat::Bgra8Unorm;
        let resources=Resources::new(&device,format);
        // Old frame: a premultiplied gradient. New frame: one flat premultiplied colour (BGRA in the target).
        let old_pixels:Vec<egui::Color32>=(0..h).flat_map(|y|(0..w).map(move|x|egui::Color32::from_rgba_premultiplied((x*3) as u8,(y*4) as u8,90,200))).collect();
        let old_image=ColorImage::new([w as usize,h as usize],old_pixels.clone());
        let new=[30u8,160,220,240];
        let uploader=Uploader{device:device.clone(),queue:queue.clone(),layout:resources.layout.clone(),sampler:resources.sampler.clone(),uniforms:resources.uniforms.clone()};
        let old=uploader.upload(&old_image,1).expect("upload");
        let target=device.create_texture(&wgpu::TextureDescriptor{label:None,size:wgpu::Extent3d{width:w,height:h,depth_or_array_layers:1},mip_level_count:1,sample_count:1,
            dimension:wgpu::TextureDimension::D2,format,usage:wgpu::TextureUsages::RENDER_ATTACHMENT|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC,view_formats:&[]});
        let view=target.create_view(&wgpu::TextureViewDescriptor::default());
        let row=(4*w).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback=device.create_buffer(&wgpu::BufferDescriptor{label:None,size:u64::from(row*h),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
        let render=|frame:Frame|->Vec<[u8;4]>{
            let bgra:Vec<u8>=(0..w*h).flat_map(|_|[new[2],new[1],new[0],new[3]]).collect();
            queue.write_texture(wgpu::TexelCopyTextureInfo{texture:&target,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},&bgra,
                wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(4*w),rows_per_image:Some(h)},wgpu::Extent3d{width:w,height:h,depth_or_array_layers:1});
            resources.write(&queue,&frame.uniforms(1.0,old.levels));
            let mut encoder=device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor{label:None,color_attachments:&[Some(wgpu::RenderPassColorAttachment{view:&view,depth_slice:None,resolve_target:None,
                    ops:wgpu::Operations{load:wgpu::LoadOp::Load,store:wgpu::StoreOp::Store}})],depth_stencil_attachment:None,timestamp_writes:None,occlusion_query_set:None,multiview_mask:None});
                resources.draw(&mut pass,&old);
            }
            encoder.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo{texture:&target,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},
                wgpu::TexelCopyBufferInfo{buffer:&readback,layout:wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(row),rows_per_image:Some(h)}},
                wgpu::Extent3d{width:w,height:h,depth_or_array_layers:1});
            queue.submit([encoder.finish()]);
            readback.slice(..).map_async(wgpu::MapMode::Read,|r|r.expect("map"));
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let pixels={
                let data=readback.slice(..).get_mapped_range().expect("mapped");
                (0..h).flat_map(|y|(0..w).map(move|x|(y*row+4*x) as usize)).map(|i|[data[i+2],data[i+1],data[i],data[i+3]]).collect()
            };
            readback.unmap();
            pixels
        };
        let close=|got:&[[u8;4]],want:&dyn Fn(usize)->[f32;4],label:&str|{
            for (i,px) in got.iter().enumerate(){
                let want=want(i);
                for c in 0..4{assert!((f32::from(px[c])-want[c]).abs()<=1.5,"{label}: pixel {i} channel {c}: {} vs {}",px[c],want[c]);}
            }
        };
        let old_at=|i:usize|old_pixels[i].to_array().map(f32::from);
        let new_f=new.map(f32::from);
        close(&render(Frame::fading(0.0)),&old_at,"start shows the old frame");
        close(&render(Frame::fading(1.0)),&|_|new_f,"end shows the new frame");
        close(&render(Frame::fading(0.0).finishing(1.0)),&|_|new_f,"a finish shows the new frame");
        let mix=|q:f32|move|i:usize|{let o=old_at(i);[0,1,2,3].map(|c|q*new_f[c]+(1.0-q)*o[c])};
        close(&render(Frame::fading(0.25)),&mix(0.25),"a quarter of the way");
        close(&render(Frame::fading(0.5).finishing(0.5)),&mix(0.75),"half way, half finished");
    }
}
