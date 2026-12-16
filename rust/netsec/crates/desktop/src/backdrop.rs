//! The window background (web `.ambient` + `DotField.tsx`): the page colour, three aurora orbs that drift slowly while
//! Home is in front, and a dot field that swells and turns iris around the pointer. Dots are left out from under glass,
//! as the web build's backdrop blur hid them; panels show a faint glow where hot dots sit beneath. In the Modern look
//! the page colour is a tint over the blurred desktop, the orbs are fainter and there is no dot field.
use crate::{glass,motion,theme::Theme};
use egui::{Color32,LayerId,Mesh,Pos2,Rect,Shape,Vec2,epaint::Vertex,layers::ShapeIdx};

const GAP:f32=26.0;
const REACH:f32=160.0;
const BASE_R:f32=0.95;
const PEAK_R:f32=3.6;
/// The longest gap between frames while the orbs drift (see `next_drift_frame`); a longer gap is a pause.
const DRIFT_MAX_GAP:f64=0.5;

/// The three aurora orbs (web `.ambient`): centre, radius and colour. `clock`: seconds of drift, or `None` at rest.
fn orbs(screen:Rect,p:crate::theme::Palette,clock:Option<f64>)->[(Pos2,f32,Color32);3]{
    let (w,h)=(screen.width(),screen.height());let (vw,vh,vmax)=(w/100.0,h/100.0,w.max(h)/100.0);
    // (rest centre, radius, colour, drift translate, drift scale, period)
    [
        (Pos2::new(w-16.0*vmax,4.0*vmax),28.06*vmax,p.orb_iris,Vec2::new(-14.0*vw,18.0*vh),1.12,52.0),
        (Pos2::new(12.0*vmax,h+2.0*vmax),28.96*vmax,p.orb_teal,Vec2::new(22.0*vw,-16.0*vh),0.92,64.0),
        (Pos2::new(36.0*vw+23.0*vmax,34.0*vh+23.0*vmax),19.52*vmax,p.orb_violet,Vec2::new(-26.0*vw,-10.0*vh),1.18,70.0),
    ].map(|(rest,radius,color,travel,scale,period):(Pos2,f32,Color32,Vec2,f32,f64)|{
        let e=clock.map_or(0.0,|clock|{
            let u=(clock%(2.0*period))/period;let p=if u<1.0{u}else{2.0-u};
            motion::bezier(0.42,0.0,0.58,1.0,p as f32)
        });
        (screen.min+rest.to_vec2()+travel*e,radius*(1.0+(scale-1.0)*e),color)
    })
}

/// How far the orbs move, in points, from drift time `a` to `b`: the largest shift of a centre plus its rim.
fn orb_shift(screen:Rect,a:f64,b:f64)->f32{
    let p=crate::theme::Palette::LIGHT;
    orbs(screen,p,Some(a)).iter().zip(&orbs(screen,p,Some(b))).map(|((c0,r0,_),(c1,r1,_))|(*c1-*c0).length()+(r1-r0).abs()).fold(0.0,f32::max)
}

/// How far an orb may move between two frames, in physical pixels. An orb is a linear gradient from at most 30 %
/// colour to nothing over at least 400 pixels, so a 2-pixel step changes each pixel by under a third of one 8-bit
/// colour level: below what the screen can show as a step.
const DRIFT_STEP:f32=2.0;

/// How long until some orb has moved `DRIFT_STEP` physical pixels from where it is at `clock` (its speed measured over
/// the next tenth of a second): between a 30th of a second and `DRIFT_MAX_GAP`.
fn next_drift_frame(screen:Rect,clock:f64,ppp:f32)->std::time::Duration{
    const AHEAD:f64=0.1;
    let speed=(orb_shift(screen,clock,clock+AHEAD)*ppp) as f64/AHEAD;
    std::time::Duration::from_secs_f64(if speed>0.0{(DRIFT_STEP as f64/speed).clamp(1.0/30.0,DRIFT_MAX_GAP)}else{DRIFT_MAX_GAP})
}

#[derive(Default)]
pub struct Backdrop{
    /// Seconds of orb drift (advances only on Home with the window focused; holds otherwise).
    clock:f64,last:Option<f64>,
    /// Smoothed pointer and hover power (web: follow rate 14/s, power 7/s up, 3.2/s down).
    pointer:Option<Pos2>,power:f32,
    /// The last dot field and what it was built from. While none of that changes (the orbs drift, a button animates,
    /// the page is idle) the same mesh is painted again instead of rebuilding about 2 300 dots.
    dots:Option<(DotKey,Shape)>,
}

/// Everything the dot field's mesh depends on.
#[derive(PartialEq)]
struct DotKey{screen:Rect,feather:f32,drift:f32,dot:Color32,hot:Color32,glass:Vec<(Rect,bool)>,pointer:Option<Pos2>,power:f32}

/// Reserved slot in the background layer, filled at the end of the frame.
pub struct Frame{dots:ShapeIdx,drift:f32}

impl Backdrop{
    /// Paints the colour and the orbs, and reserves the dot slot. `home`: the orbs drift only on Home.
    pub fn begin(&mut self,ctx:&egui::Context,t:&Theme,home:bool,scroll:f32)->Frame{
        let now=ctx.input(|i|i.time);
        // While drifting a frame comes at least every DRIFT_MAX_GAP, so a longer gap is a pause (focus left, another
        // page): the orbs carry on from where they were instead of jumping.
        let dt=self.last.map_or(0.0,|l|(now-l).clamp(0.0,DRIFT_MAX_GAP));self.last=Some(now);
        let focused=ctx.input(|i|i.viewport().focused.unwrap_or(true)&&!i.viewport().minimized.unwrap_or(false));
        let drifting=home&&focused&&t.ambient();
        if drifting{
            self.clock+=dt;
            // The orbs move a few points a second, so the next frame is due when one of them has moved one physical
            // pixel (their gradients, hundreds of pixels wide, change by a fraction of a colour level per pixel), not
            // 30 times a second. Anything else that repaints sooner simply comes first.
            ctx.request_repaint_after(next_drift_frame(ctx.content_rect(),self.clock,ctx.pixels_per_point()));
        }
        let painter=ctx.layer_painter(LayerId::background());
        let screen=ctx.content_rect();
        // Legacy: the opaque page; Modern: the tint over the desktop behind the window.
        painter.rect_filled(screen,0.0,t.page());
        for (center,radius,color) in orbs(screen,t.p,t.ambient().then_some(self.clock)){painter.add(radial(center,radius,color));}
        let drift=if t.ambient(){(scroll*0.22)%GAP}else{0.0};
        Frame{dots:painter.add(Shape::Noop),drift}
    }

    /// Paints the dot field into the reserved slot, skipping dots under this frame's glass.
    pub fn end(&mut self,ctx:&egui::Context,t:&Theme,frame:Frame){
        let painter=ctx.layer_painter(LayerId::background());
        let feather=1.0/ctx.pixels_per_point();
        let screen=ctx.content_rect();
        let glass:Vec<(Rect,bool)>=glass::take(ctx).into_iter().map(|(r,p)|(r.expand(1.0),p)).collect();
        // The see-through look has no dot field (the desktop shows there instead): switching looks fades it out over the
        // first half of the ease, and back in over the last half of the return.
        let fade=(1.0-2.0*t.clear).clamp(0.0,1.0);
        if fade<=0.0{self.dots=None;self.pointer=None;self.power=0.0;return;}
        let (dot,hot)=(t.p.dot.gamma_multiply(fade),t.p.dot_hot.gamma_multiply(fade));
        // Pointer smoothing and hover power.
        let (target,dt)=ctx.input(|i|(i.pointer.latest_pos().filter(|p|screen.contains(*p)&&i.viewport().focused.unwrap_or(true)),i.stable_dt.min(0.05)));
        let (rate_pos,rate_up,rate_down)=if t.motion{(14.0,7.0,3.2)}else{(1e6,1e6,1e6)};
        if let Some(target)=target{
            let p=match self.pointer{Some(p) if self.power>0.002=>p+(target-p)*(1.0-(-rate_pos*dt).exp()),_=>target};
            self.pointer=Some(p);
            self.power+=(1.0-self.power)*(1.0-(-rate_up*dt).exp());
        }else{
            self.power+=(0.0-self.power)*(1.0-(-rate_down*dt).exp());
            if self.power<0.002{self.power=0.0;}
        }
        let settled=match (target,self.pointer){(Some(a),Some(b))=>(a-b).length()<0.3&&(1.0-self.power)<0.002,(None,_)=>self.power==0.0,_=>true};
        if !settled{ctx.request_repaint();}
        let pointer=self.pointer.filter(|_|self.power>0.0);
        // Nothing the field depends on moved (the orbs drift, a button animates): the last frame's mesh still holds.
        let key=DotKey{screen,feather,drift:frame.drift,dot,hot,glass,pointer,power:self.power};
        if self.dots.as_ref().is_some_and(|(k,_)|*k==key){
            if let Some((_,shape))=&self.dots{painter.set(frame.dots,shape.clone());}
            return;
        }
        let glass=&key.glass;
        let (w,h)=(screen.width(),screen.height());
        let mut mesh=Mesh::default();
        let mut glow=Vec::new();
        let (cols,rows)=((w/GAP).ceil() as i32+1,(h/GAP).ceil() as i32+2);
        mesh.reserve_triangles((cols*rows) as usize*36);mesh.reserve_vertices((cols*rows) as usize*25);
        for row in 0..rows{
            for col in 0..cols{
                let c=Pos2::new(screen.left()+13.0+col as f32*GAP,screen.top()+13.0+row as f32*GAP-frame.drift);
                let f=pointer.map_or(0.0,|p|{let d=1.0-(p-c).length()/REACH;if d>0.0{d*d*(3.0-2.0*d)*self.power}else{0.0}});
                let under=glass.iter().find(|(r,_)|r.contains(c));
                if let Some((_,panel))=under{
                    if *panel&&f>0.01{glow.push((c,motion::mix(dot,hot,f),f));}
                    continue;
                }
                // Fade toward the edges (web mask: full inside 55 %, down to 35 % at the rim).
                let rho=(((c.x-screen.left()-0.5*w)/(1.2*w)).powi(2)+((c.y-screen.top()-0.4*h)/h).powi(2)).sqrt();
                let m=if rho<=0.55{1.0}else if rho>=1.0{0.35}else{1.0-0.65*(rho-0.55)/0.45};
                let (r,color)=if f>0.01{(BASE_R+(PEAK_R-BASE_R)*f,motion::mix(dot,hot,f))}else{(BASE_R,dot)};
                disc(&mut mesh,c,r,color.gamma_multiply(m),feather);
            }
        }
        let mut shapes=Vec::with_capacity(glow.len()+1);
        for (c,color,_) in glow{shapes.push(radial(c,20.0,color.gamma_multiply(0.09)));}
        shapes.push(Shape::mesh(mesh));
        let shape=Shape::Vec(shapes);
        painter.set(frame.dots,shape.clone());
        self.dots=Some((key,shape));
    }
}

/// `N` unit vectors evenly around the circle from +x.
fn circle<const N:usize>()->[Vec2;N]{std::array::from_fn(|k|Vec2::angled(k as f32/N as f32*std::f32::consts::TAU))}
/// The rays of a dot (12) and of a glow fan (64), computed once instead of a sine and cosine per vertex.
static RAYS_12:std::sync::OnceLock<[Vec2;12]>=std::sync::OnceLock::new();
static RAYS_64:std::sync::OnceLock<[Vec2;64]>=std::sync::OnceLock::new();

/// A radial gradient: `color` at the centre fading linearly to transparent at `radius` (CSS `radial-gradient`).
fn radial(center:Pos2,radius:f32,color:Color32)->Shape{
    const SEGMENTS:u32=64;
    let mut mesh=Mesh::default();
    mesh.vertices.push(Vertex{pos:center,uv:egui::epaint::WHITE_UV,color});
    for ray in RAYS_64.get_or_init(circle::<64>){
        mesh.vertices.push(Vertex{pos:center+*ray*radius,uv:egui::epaint::WHITE_UV,color:Color32::TRANSPARENT});
    }
    for k in 0..SEGMENTS{mesh.add_triangle(0,1+k,1+(k+1)%SEGMENTS);}
    Shape::mesh(mesh)
}

/// An anti-aliased dot whose ink does not depend on where it falls between pixels. (A textured quad did: a dot moving
/// half a pixel doubled its brightness, so the drifting field twinkled while scrolling.) A solid core to r - f/2 and a
/// linear edge out to r + f/2, f = one physical pixel; a dot smaller than that is a cone holding the same ink.
fn disc(mesh:&mut Mesh,c:Pos2,r:f32,color:Color32,feather:f32){
    const N:u32=12;
    let (inner,outer)=(r-feather*0.5,r+feather*0.5);
    let base=mesh.vertices.len() as u32;
    let vertex=|pos:Pos2,color:Color32|Vertex{pos,uv:egui::epaint::WHITE_UV,color};
    let rays=RAYS_12.get_or_init(circle::<12>);
    let ray=|k:u32|rays[k as usize];
    if inner>0.0{
        mesh.vertices.push(vertex(c,color));
        for k in 0..N{mesh.vertices.push(vertex(c+ray(k)*inner,color));mesh.vertices.push(vertex(c+ray(k)*outer,Color32::TRANSPARENT));}
        for k in 0..N{
            let (i0,o0,i1,o1)=(base+1+2*k,base+2+2*k,base+1+2*((k+1)%N),base+2+2*((k+1)%N));
            mesh.add_triangle(base,i0,i1);mesh.add_triangle(i0,o0,i1);mesh.add_triangle(i1,o0,o1);
        }
    }else{
        mesh.vertices.push(vertex(c,color.gamma_multiply((3.0*r*r/(outer*outer)).min(1.0))));
        for k in 0..N{mesh.vertices.push(vertex(c+ray(k)*outer,Color32::TRANSPARENT));}
        for k in 0..N{mesh.add_triangle(base,base+1+k,base+1+(k+1)%N);}
    }
}

#[cfg(test)]mod tests{
    use super::*;
    /// Sums a dot's alpha at pixel centres, interpolating vertex colours the way the GPU does (1 point = 1 pixel).
    fn ink(r:f32,offset:Vec2)->f32{
        let mut mesh=Mesh::default();disc(&mut mesh,Pos2::new(10.0,10.0)+offset,r,Color32::WHITE,1.0);
        let mut total=0.0;
        for py in 0..20{for px in 0..20{
            let p=Pos2::new(px as f32+0.5,py as f32+0.5);
            for tri in mesh.indices.chunks(3){
                let [a,b,c]=[0,1,2].map(|i|mesh.vertices[tri[i] as usize]);
                let det=(b.pos.y-c.pos.y)*(a.pos.x-c.pos.x)+(c.pos.x-b.pos.x)*(a.pos.y-c.pos.y);
                if det.abs()<1e-9{continue;}
                let wa=((b.pos.y-c.pos.y)*(p.x-c.pos.x)+(c.pos.x-b.pos.x)*(p.y-c.pos.y))/det;
                let wb=((c.pos.y-a.pos.y)*(p.x-c.pos.x)+(a.pos.x-c.pos.x)*(p.y-c.pos.y))/det;
                let wc=1.0-wa-wb;
                if wa>=-1e-6&&wb>=-1e-6&&wc>=-1e-6{total+=(wa*a.color.a() as f32+wb*b.color.a() as f32+wc*c.color.a() as f32)/255.0;break;}
            }
        }}
        total
    }
    /// While nothing the field depends on changes, the same mesh is painted again; scrolling (parallax drift) or the
    /// pointer rebuilds it.
    #[test]fn an_unchanged_dot_field_is_reused(){
        let ctx=egui::Context::default();
        let t=Theme{dark:false,p:crate::theme::Palette::LIGHT,motion:true,saver:false,clear:0.0,glass:crate::prefs::GLASS_DEFAULT,behind:false};
        let mut b=Backdrop::default();
        let mut run=|time:f64,scroll:f32|->std::sync::Arc<Mesh>{
            let raw=egui::RawInput{time:Some(time),screen_rect:Some(Rect::from_min_size(Pos2::ZERO,egui::vec2(800.0,600.0))),..Default::default()};
            ctx.run_ui(raw,|ui|{let f=b.begin(ui.ctx(),&t,false,scroll);b.end(ui.ctx(),&t,f);}).drop_without_applying_deltas();
            match &b.dots{Some((_,Shape::Vec(v)))=>match v.last(){Some(Shape::Mesh(m))=>m.clone(),_=>panic!("the dot mesh")},_=>panic!("a dot field")}
        };
        let (a,b2,c)=(run(0.0,0.0),run(0.1,0.0),run(0.2,0.0));
        assert!(std::sync::Arc::ptr_eq(&b2,&c),"an unchanged field was rebuilt");
        assert_eq!(a.vertices.len(),c.vertices.len());
        let d=run(0.3,40.0);
        assert!(!std::sync::Arc::ptr_eq(&c,&d),"a scrolled field must move");
    }
    /// Switching looks fades the dot field over the first half of the ease (Modern has none) instead of cutting it.
    #[test]fn dots_fade_out_as_the_window_turns_see_through(){
        let ctx=egui::Context::default();
        let peak=|clear:f32|->u8{
            let t=Theme{dark:false,p:crate::theme::Palette::LIGHT,motion:true,saver:false,clear,glass:crate::prefs::GLASS_DEFAULT,behind:false};
            let mut b=Backdrop::default();
            let raw=egui::RawInput{time:Some(0.0),screen_rect:Some(Rect::from_min_size(Pos2::ZERO,egui::vec2(800.0,600.0))),..Default::default()};
            ctx.run_ui(raw,|ui|{let f=b.begin(ui.ctx(),&t,false,0.0);b.end(ui.ctx(),&t,f);}).drop_without_applying_deltas();
            match &b.dots{Some((_,Shape::Vec(v)))=>match v.last(){Some(Shape::Mesh(m))=>m.vertices.iter().map(|v|v.color.a()).max().unwrap_or(0),_=>panic!("the dot mesh")},_=>0}
        };
        let (none,quarter,half)=(peak(0.0),peak(0.25),peak(0.5));
        assert!(none>0,"Legacy shows dots");
        assert!(quarter>0&&quarter<none,"a quarter of the way the dots are fainter: {quarter} vs {none}");
        assert_eq!(half,0,"half way the dots are gone");
    }
    /// The drift asks for a frame once an orb has moved about `DRIFT_STEP` physical pixels: a few times a second for a
    /// 1480-point window (the orbs cross a few hundred points in a minute), never faster than 30 fps, never slower than 2.
    #[test]fn the_drift_repaints_per_pixel_moved_not_per_tick(){
        let screen=Rect::from_min_size(Pos2::ZERO,egui::vec2(1480.0,980.0));
        let clocks=(0..1400).map(|k|k as f64*0.1);
        let gaps:Vec<(f64,f64)>=clocks.map(|c|(c,next_drift_frame(screen,c,1.5).as_secs_f64())).collect();
        assert!(gaps.iter().all(|(_,g)|(1.0/30.0-1e-9..=DRIFT_MAX_GAP+1e-9).contains(g)),"gaps stay in range");
        let mean=gaps.iter().map(|(_,g)|g).sum::<f64>()/gaps.len() as f64;
        assert!(mean>0.1,"on average far fewer than 30 frames a second: mean gap {mean:.3} s");
        for (clock,gap) in gaps{
            let moved=orb_shift(screen,clock,clock+gap)*1.5;
            assert!(moved<DRIFT_STEP*1.3||gap<=1.0/30.0+1e-9,"clock {clock}: an orb moved {moved:.2} px in one {gap:.3} s gap");
        }
    }
    #[test]fn dots_keep_their_ink_between_pixels(){
        // A drifting dot must not twinkle: its ink stays within 8 % wherever it falls between pixels, and close to
        // the area of the disc it stands for.
        for r in [BASE_R+0.5,1.5,2.5,PEAK_R+0.5]{
            let inks:Vec<f32>=(0..8).map(|k|ink(r,Vec2::new(k as f32/8.0,k as f32*0.37/8.0))).collect();
            let (lo,hi)=inks.iter().fold((f32::MAX,0.0f32),|(lo,hi),v|(lo.min(*v),hi.max(*v)));
            assert!((hi-lo)/hi<0.08,"r {r}: ink {lo:.2}..{hi:.2}");
            let area=std::f32::consts::PI*r*r;
            assert!((lo/area-1.0).abs()<0.2&&(hi/area-1.0).abs()<0.2,"r {r}: ink {lo:.2}..{hi:.2} vs area {area:.2}");
        }
    }
}
