//! Glass surfaces (the web build's `--panel-glass`, `--glass-*`): a translucent fill over the aurora backdrop, a
//! 150-degree sheen on panels, a hairline border, a top inset highlight and bottom inset shade, and a soft drop shadow.
//! Every glass rectangle is registered for the frame so the backdrop leaves its dots out from under it, the way the web
//! build's `backdrop-filter` blurred them away (panels additionally get a faint glow where hot dots sit beneath).
use crate::{motion,theme::Theme};
use egui::{Color32,CornerRadius,Id,Pos2,Rect,Shape,Stroke,StrokeKind,epaint::{ColorMode,PathShape,PathStroke,RectShape}};
use std::sync::Arc;

#[derive(Clone,Copy,Debug,PartialEq)]
pub enum Depth{
    /// Page panels and Home cards: panel fill with sheen, rims, the glass shadow.
    Panel,
    /// Glass controls sitting on the backdrop (nav tray, theme button): glass fill and rims, no shadow (owner, 16 Dec).
    Control,
    /// Inset glass inside a panel (result cards, chips, secondary buttons, fields): tint fill, top rim, no shadow.
    Inset,
    /// Soft blocks (key/value lists, JSON, bubbles): soft fill only.
    Soft,
}

/// The glass shadow: a 1-px contact shadow plus `0 18px 40px -20px` (light) / `0 22px 48px -20px` (dark).
///
/// CSS draws a box shadow only outside the element's border box, so it never darkens a translucent fill. egui's own
/// shadow is a blurred rectangle that would show through the glass, so this builds a mesh ring from the surface's
/// rounded outline outwards and colours each vertex with the exact intensity of a Gaussian-blurred rectangle
/// (σ = blur / 2, separable in x and y).
pub fn shadow(rect:Rect,radius:f32,t:&Theme,strength:f32)->Vec<Shape>{
    let rect=motion::snap(rect);
    let (y,blur)=if t.dark{(22.0,48.0)}else{(18.0,40.0)};
    let far=Blur{rect:rect.translate(egui::vec2(0.0,y)).shrink(20.0),radius:(radius-20.0).max(0.0),sigma:blur/2.0,color:t.p.shadow.gamma_multiply(strength)};
    let near=Blur{rect:rect.translate(egui::vec2(0.0,1.0)),radius,sigma:0.5,color:t.p.shadow_near.gamma_multiply(strength)};
    vec![outside_mesh(rect,radius,&[far,near],y+1.5*blur)]
}

/// A CSS `box-shadow: x y blur spread color` drawn only outside `rect` (rounded by `radius`).
pub fn drop_shadow(rect:Rect,radius:f32,offset:[f32;2],blur:f32,spread:f32,color:Color32)->Shape{
    let rect=motion::snap(rect);
    let b=Blur{rect:rect.translate(egui::vec2(offset[0],offset[1])).expand(spread),radius:(radius+spread).max(0.0),sigma:blur/2.0,color};
    outside_mesh(rect,radius,&[b],offset[1].abs().max(offset[0].abs())+spread.max(0.0)+1.5*blur)
}

/// A Gaussian-blurred rounded rectangle. `radius` is the shadow shape's own corner radius: as in CSS, the surface's
/// radius plus the spread, never below zero.
struct Blur{rect:Rect,radius:f32,sigma:f32,color:Color32}
impl Blur{
    /// The blurred coverage at `p`: exact (erf) across each row of the shape, summed down the rows. The straight middle
    /// band has full-width rows, so it is separable; the rounded top and bottom bands are summed in slabs at most σ/2
    /// tall, each weighted by the Gaussian's exact mass over the slab. With `radius` 0 this is erf × erf, as before;
    /// rounding matters because a square-cornered blur under a pill or a round button shows as a box around it.
    fn at(&self,p:Pos2)->f32{
        let (left,right,top,bottom)=(self.rect.left(),self.rect.right(),self.rect.top(),self.rect.bottom());
        if left>=right||top>=bottom{return 0.0;}
        let s=self.sigma.max(0.01);let k=1.0/(s*std::f32::consts::SQRT_2);
        let r=self.radius.clamp(0.0,(right-left).min(bottom-top)*0.5);
        let across=|inset:f32|if left+inset>=right-inset{0.0}else{0.5*(erf((p.x-left-inset)*k)-erf((p.x-right+inset)*k))};
        let down=|a:f32,b:f32|if a>=b{0.0}else{0.5*(erf((p.y-a)*k)-erf((p.y-b)*k))};
        let mut sum=across(0.0)*down(top+r,bottom-r);
        if r>0.0{
            for (from,to,centre) in [(top,top+r,top+r),(bottom-r,bottom,bottom-r)]{
                // Rows beyond 4σ carry no visible weight.
                let (a,b)=(from.max(p.y-4.0*s),to.min(p.y+4.0*s));
                if a>=b{continue;}
                let n=((b-a)/(0.5*s)).ceil().clamp(4.0,64.0) as usize;let h=(b-a)/n as f32;
                for i in 0..n{
                    let (y0,y1)=(a+h*i as f32,a+h*(i+1) as f32);
                    let dy=((y0+y1)*0.5-centre).abs().min(r);
                    sum+=across(r-(r*r-dy*dy).max(0.0).sqrt())*down(y0,y1);
                }
            }
        }
        sum
    }
}

fn add(a:Color32,b:Color32)->Color32{
    Color32::from_rgba_premultiplied(a.r().saturating_add(b.r()),a.g().saturating_add(b.g()),a.b().saturating_add(b.b()),a.a().saturating_add(b.a()))
}

/// Abramowitz and Stegun 7.1.26 (error below 1.5e-7).
fn erf(x:f32)->f32{
    let t=1.0/(1.0+0.327_591_1*x.abs());
    let y=1.0-(((((1.061_405_4*t-1.453_152_0)*t)+1.421_413_7)*t-0.284_496_74)*t+0.254_829_6)*t*(-x*x).exp();
    y.copysign(x)
}

/// Vertices along each straight edge of a shadow ring, at most this far apart.
const EDGE_STEP:f32=16.0;

/// A shadow ring without its colours: vertex positions relative to the surface's top-left corner, each shadow's
/// intensity at every vertex, and the triangles. It depends only on the surface's size and corner radius and on where
/// the shadows sit relative to it, so it is built once and reused while a surface keeps its size (scrolling, hover tints
/// and colour changes reuse it; only a change of size or shadow geometry builds a new one).
struct Ring{positions:Vec<egui::Vec2>,weights:Vec<f32>,indices:Vec<u32>}

/// Recently built rings, keyed by quantised geometry. Bounded: cleared when it grows past `RING_CACHE`.
const RING_CACHE:usize=384;
thread_local!{static RINGS:std::cell::RefCell<std::collections::HashMap<Vec<i32>,Arc<Ring>>>=Default::default();}

/// 1/256 point: far below a pixel, coarse enough that a surface's own float noise maps to one key.
fn q(v:f32)->i32{(v*256.0).round() as i32}

/// A ring of rounded outlines from `rect` out to `reach`, coloured by the summed shadows.
fn outside_mesh(rect:Rect,radius:f32,shadows:&[Blur],reach:f32)->Shape{
    let origin=rect.min;
    let mut key=vec![q(rect.width()),q(rect.height()),q(radius),q(reach)];
    for s in shadows{key.extend([q(s.rect.min.x-origin.x),q(s.rect.min.y-origin.y),q(s.rect.width()),q(s.rect.height()),q(s.radius),q(s.sigma)]);}
    let ring=RINGS.with(|cache|{
        let mut cache=cache.borrow_mut();
        if let Some(ring)=cache.get(&key){return ring.clone();}
        // Built in the key's own (quantised) frame, so a cache hit and a fresh build give the same mesh.
        let size=egui::vec2(key[0] as f32,key[1] as f32)/256.0;
        let blurs:Vec<Blur>=key[4..].chunks(6).map(|k|Blur{rect:Rect::from_min_size(Pos2::new(k[0] as f32,k[1] as f32)/256.0,egui::vec2(k[2] as f32,k[3] as f32)/256.0),
            radius:k[4] as f32/256.0,sigma:k[5] as f32/256.0,color:Color32::TRANSPARENT}).collect();
        let ring=Arc::new(build_ring(size,key[2] as f32/256.0,&blurs,key[3] as f32/256.0));
        if cache.len()>=RING_CACHE{cache.clear();}
        cache.insert(key,ring.clone());
        ring
    });
    let n=shadows.len();
    let mut mesh=egui::Mesh::default();
    mesh.vertices.reserve(ring.positions.len());
    for (i,offset) in ring.positions.iter().enumerate(){
        let mut color=Color32::TRANSPARENT;
        for (s,k) in shadows.iter().zip(&ring.weights[i*n..i*n+n]){if *k>0.002{color=add(color,s.color.gamma_multiply(*k));}}
        mesh.colored_vertex(origin+*offset,color);
    }
    mesh.indices=ring.indices.clone();
    Shape::mesh(mesh)
}

/// Builds the ring for a surface of `size` at the origin.
fn build_ring(size:egui::Vec2,radius:f32,shadows:&[Blur],reach:f32)->Ring{
    const CORNER:usize=8;
    let rect=Rect::from_min_size(Pos2::ZERO,size);
    let r=radius.clamp(0.0,rect.width().min(rect.height())/2.0);
    let centres=[Pos2::new(rect.right()-r,rect.top()+r),Pos2::new(rect.right()-r,rect.bottom()-r),Pos2::new(rect.left()+r,rect.bottom()-r),Pos2::new(rect.left()+r,rect.top()+r)];
    // Each corner's quarter arc, then points along the straight edge to the next corner. A shadow pulled in from the
    // corners (the panels' `-20px` spread, the primary button's `-14px`) is strongest mid-edge; with vertices only at
    // the corners, the faint corner value was stretched along the whole edge (a panel's bottom edge got about a third
    // of its shadow).
    let mut outline:Vec<(Pos2,egui::Vec2)>=Vec::new();
    for c in 0..4{
        for i in 0..=CORNER{
            let a=(-90.0+90.0*c as f32+90.0*i as f32/CORNER as f32).to_radians();
            outline.push((centres[c],egui::Vec2::new(a.cos(),a.sin())));
        }
        let (from,to)=(centres[c],centres[(c+1)%4]);
        let normal=egui::Vec2::angled((90.0*c as f32).to_radians());
        let pieces=((to-from).length()/EDGE_STEP).ceil().max(1.0) as usize;
        for s in 1..pieces{outline.push((from+(to-from)*(s as f32/pieces as f32),normal));}
    }
    let steps:Vec<f32>=[0.0f32,1.5,4.0,8.0,13.0,20.0,29.0,40.0,54.0,70.0,90.0,115.0].into_iter().filter(|d|*d<=reach).chain(std::iter::once(reach)).collect();
    let count=outline.len()*steps.len();
    let mut ring=Ring{positions:Vec::with_capacity(count),weights:Vec::with_capacity(count*shadows.len()),indices:Vec::new()};
    for d in &steps{
        for (centre,dir) in &outline{
            let pos=*centre+*dir*(r+d);
            ring.positions.push(pos.to_vec2());
            ring.weights.extend(shadows.iter().map(|s|s.at(pos)));
        }
    }
    let n=outline.len() as u32;
    for k in 0..steps.len() as u32-1{
        for i in 0..n{
            let (a,b)=(k*n+i,k*n+(i+1)%n);
            ring.indices.extend([a,b,b+n,a,b+n,a+n]);
        }
    }
    ring
}

/// The shapes of one glass surface.
pub fn shapes(rect:Rect,radius:f32,t:&Theme,depth:Depth,fill:Option<Color32>)->Shape{
    // On the pixel grid, where the tessellator puts the fill and border anyway, so rims, sheen and shadow line up.
    let rect=motion::snap(rect);
    let p=&t.p;let r=CornerRadius::same(radius.round().clamp(0.0,255.0) as u8);
    let mut shapes=Vec::with_capacity(6);
    if depth==Depth::Panel{shapes.extend(shadow(rect,radius,t,1.0));}
    let base=fill.unwrap_or(match depth{Depth::Panel=>p.panel,Depth::Control=>p.glass,Depth::Inset=>p.tint,Depth::Soft=>p.soft});
    shapes.push(Shape::Rect(RectShape::filled(rect,r,base)));
    if depth==Depth::Panel{
        shapes.push(motion::gradient_rect(rect,radius,150.0,&[(0.0,p.sheen),(p.sheen_end,Color32::TRANSPARENT)]));
    }
    if depth!=Depth::Soft{
        shapes.push(Shape::Rect(RectShape::stroke(rect,r,Stroke::new(1.0,if depth==Depth::Inset{p.line_strong}else{p.glass_line}),StrokeKind::Inside)));
        shapes.push(rims(rect,radius,p.rim,if depth==Depth::Inset{Color32::TRANSPARENT}else{p.rim_low}));
    }
    Shape::Vec(shapes)
}

/// Paints one glass surface now.
pub fn paint(painter:&egui::Painter,rect:Rect,radius:f32,t:&Theme,depth:Depth,fill:Option<Color32>){
    painter.add(shapes(rect,radius,t,depth,fill));
    register(painter.ctx(),rect.intersect(painter.clip_rect()),depth==Depth::Panel);
}

/// Fills a slot reserved (`painter.add(Shape::Noop)`) before the content was laid out, so the glass sits behind it.
pub fn paint_at(painter:&egui::Painter,slot:egui::layers::ShapeIdx,rect:Rect,radius:f32,t:&Theme,depth:Depth,fill:Option<Color32>){
    painter.set(slot,shapes(rect,radius,t,depth,fill));
    register(painter.ctx(),rect.intersect(painter.clip_rect()),depth==Depth::Panel);
}

/// The inset highlights as one 1-px path just inside the border: `top` along the upper edge fading over the corner
/// radius, `bottom` mirrored along the lower edge (CSS `inset 0 1px 0 rim, inset 0 -1px 0 rim-low`).
pub fn rims(rect:Rect,radius:f32,top:Color32,bottom:Color32)->Shape{
    // Snapped like the `RectShape` the rims sit in, so the 1-px line covers one row of pixels instead of blurring
    // across two.
    let inner=motion::snap(rect).shrink(1.5);
    let points=motion::rounded_points(inner,(radius-1.5).max(0.0));
    let (y0,y1,span)=(inner.top(),inner.bottom(),radius.max(6.0));
    let color=ColorMode::UV(Arc::new(move|_bbox:Rect,pos:Pos2|{
        let a=((y0+span-pos.y)/span).clamp(0.0,1.0);let b=((pos.y-(y1-span))/span).clamp(0.0,1.0);
        if a>=b{top.gamma_multiply(a)}else{bottom.gamma_multiply(b)}
    }));
    Shape::Path(PathShape::closed_line(points,PathStroke{width:1.0,color,kind:StrokeKind::Middle}))
}

/// A pill with a fill and an inside border.
pub fn pill(rect:Rect,fill:Color32,stroke:Stroke)->Shape{
    Shape::Rect(RectShape::new(rect,CornerRadius::same(255),fill,stroke,StrokeKind::Inside))
}

fn key()->Id{Id::unique("netsec-glass-rects")}

/// Records a glass rectangle painted this frame (`panel`: blur radius small enough for hot-dot glow to show).
pub fn register(ctx:&egui::Context,rect:Rect,panel:bool){
    if rect.is_positive(){ctx.data_mut(|d|d.get_temp_mut_or_default::<Vec<(Rect,bool)>>(key()).push((rect,panel)));}
}
/// The glass rectangles painted this frame (taken; the list starts empty next frame).
pub fn take(ctx:&egui::Context)->Vec<(Rect,bool)>{ctx.data_mut(|d|std::mem::take(d.get_temp_mut_or_default::<Vec<(Rect,bool)>>(key())))}
/// Debug builds: the panel-kind glass painted so far this frame (the scripted performance run finds Home's route cards).
#[cfg(debug_assertions)]
pub fn panels(ctx:&egui::Context)->Vec<Rect>{
    ctx.data(|d|d.get_temp::<Vec<(Rect,bool)>>(key())).unwrap_or_default().into_iter().filter(|(_,panel)|*panel).map(|(r,_)|r).collect()
}

#[cfg(test)]mod tests{
    use super::*;
    /// A ring comes from the cache whenever a surface of the same size casts the same shadows: it must be exactly the
    /// ring a fresh build gives, moved.
    #[test]fn a_cached_shadow_ring_is_the_same_ring_moved(){
        let a=Rect::from_min_size(Pos2::new(10.0,20.0),egui::vec2(300.0,120.0));
        let shift=egui::vec2(137.25,-41.5);let b=a.translate(shift);
        let blurs=|r:Rect|[Blur{rect:r.translate(egui::vec2(0.0,18.0)).shrink(20.0),radius:0.0,sigma:20.0,color:Color32::from_black_alpha(200)},
            Blur{rect:r.translate(egui::vec2(0.0,1.0)),radius:10.0,sigma:0.5,color:Color32::from_black_alpha(10)}];
        let (Shape::Mesh(ma),Shape::Mesh(mb))=(outside_mesh(a,10.0,&blurs(a),78.0),outside_mesh(b,10.0,&blurs(b),78.0)) else{panic!("meshes")};
        assert_eq!(ma.indices,mb.indices);assert_eq!(ma.vertices.len(),mb.vertices.len());
        for (va,vb) in ma.vertices.iter().zip(&mb.vertices){
            assert!((vb.pos-va.pos-shift).length()<1e-3);assert_eq!(va.color,vb.color);
        }
        // Each vertex carries the exact blurred intensity at its own position.
        let [far,near]=blurs(b);
        for v in mb.vertices.iter().step_by(37){
            let (kf,kn)=(far.at(v.pos),near.at(v.pos));
            let mut expect=Color32::TRANSPARENT;
            if kf>0.002{expect=add(expect,far.color.gamma_multiply(kf));}
            if kn>0.002{expect=add(expect,near.color.gamma_multiply(kn));}
            assert!((expect.a() as i32-v.color.a() as i32).abs()<=1,"{:?} at {:?}, expected {expect:?}",v.color,v.pos);
        }
    }
    /// At a fractional position the rims, sheen and shadow snap to the pixel grid with the fill, so the 1-px rim covers
    /// exactly one row of pixels just inside the border.
    #[test]fn glass_parts_share_the_pixel_grid(){
        let t=crate::theme::Theme{dark:false,p:crate::theme::Palette::LIGHT,motion:true,saver:false,clear:0.0,glass:crate::prefs::GLASS_DEFAULT,behind:false};
        let rect=Rect::from_min_max(Pos2::new(10.3,20.6),Pos2::new(210.3,120.6));
        let Shape::Vec(parts)=shapes(rect,10.0,&t,Depth::Panel,None) else{panic!("a list of shapes")};
        let rim=parts.iter().find_map(|s|if let Shape::Path(p)=s{Some(p)}else{None}).expect("the rims");
        let (left,top)=rim.points.iter().fold((f32::MAX,f32::MAX),|(l,t),p|(l.min(p.x),t.min(p.y)));
        assert!((left-11.5).abs()<1e-4&&(top-22.5).abs()<1e-4,"rims at {left},{top}");
        let fill=parts.iter().find_map(|s|if let Shape::Rect(r)=s{Some(r.rect)}else{None}).expect("the fill");
        assert_eq!(fill,Rect::from_min_max(Pos2::new(10.0,21.0),Pos2::new(210.0,121.0)));
    }
    /// A panel's drop shadow (`0 18px 40px -20px`) is pulled in from the corners, so it is strongest mid-edge. The mesh
    /// must carry the exact value there, not the faint corner value stretched along the edge.
    #[test]fn shadows_follow_the_edge_between_corners(){
        let rect=Rect::from_min_size(Pos2::ZERO,egui::vec2(700.0,400.0));
        let far=Blur{rect:rect.translate(egui::vec2(0.0,18.0)).shrink(20.0),radius:0.0,sigma:20.0,color:Color32::from_black_alpha(255)};
        let probe=Pos2::new(350.0,401.5);
        let exact=far.at(probe);
        assert!(exact>0.4,"the probe should sit in the shadow's strong band: {exact}");
        let Shape::Mesh(mesh)=outside_mesh(rect,10.0,&[far],78.0) else{panic!("the shadow is one mesh")};
        let nearest=mesh.vertices.iter().min_by(|a,b|a.pos.distance(probe).total_cmp(&b.pos.distance(probe))).expect("vertices");
        assert!(nearest.pos.distance(probe)<=EDGE_STEP*0.5+0.5,"no vertex near the bottom edge's middle: {:?}",nearest.pos);
        let got=nearest.color.a() as f32/255.0;
        assert!((got-exact).abs()<0.02,"mid-edge shadow {got}, expected about {exact}");
    }
    /// A shadow follows its surface's rounded corners, as a CSS box-shadow does. Under a circle it is the same all
    /// the way round; a blurred square-cornered rectangle there is visibly darker on the diagonals ("boxy").
    #[test]fn rounded_shadows_have_round_corners(){
        let rect=Rect::from_min_size(Pos2::ZERO,egui::vec2(100.0,100.0));
        let blur=Blur{rect,radius:50.0,sigma:8.0,color:Color32::BLACK};
        let c=rect.center();
        for d in [2.0f32,6.0,12.0,20.0]{
            let side=blur.at(c+egui::vec2(50.0+d,0.0));
            let diagonal=blur.at(c+egui::Vec2::angled(45f32.to_radians())*(50.0+d));
            assert!((diagonal-side).abs()<=0.03*side.max(0.01),"{d} px out: side {side}, diagonal {diagonal}");
        }
        // Inside, far from every edge, the whole mass is there.
        assert!((blur.at(c)-1.0).abs()<1e-3);
    }
    /// With no rounding it is still the exact blurred rectangle (erf across times erf down).
    #[test]fn square_shadows_are_the_separable_blur(){
        let rect=Rect::from_min_max(Pos2::new(10.0,20.0),Pos2::new(90.0,60.0));
        let blur=Blur{rect,radius:0.0,sigma:6.0,color:Color32::BLACK};
        let k=1.0/(6.0*std::f32::consts::SQRT_2);
        let axis=|v:f32,a:f32,b:f32|0.5*(erf((v-a)*k)-erf((v-b)*k));
        for p in [Pos2::new(5.0,15.0),Pos2::new(50.0,64.0),Pos2::new(93.0,40.0),Pos2::new(40.0,30.0)]{
            let expect=axis(p.x,10.0,90.0)*axis(p.y,20.0,60.0);
            assert!((blur.at(p)-expect).abs()<1e-4,"{p:?}: {} vs {expect}",blur.at(p));
        }
    }
    /// Header controls (nav tray, theme button, round icon buttons) cast no shadow (owner, 16 Dec); panels still do.
    #[test]fn controls_cast_no_shadow(){
        let t=crate::theme::Theme{dark:true,p:crate::theme::Palette::DARK,motion:true,saver:false,clear:0.0,glass:crate::prefs::GLASS_DEFAULT,behind:false};
        let rect=Rect::from_min_size(Pos2::new(10.0,10.0),egui::vec2(420.0,54.0));
        let parts=|depth|{let Shape::Vec(parts)=shapes(rect,27.0,&t,depth,None) else{panic!("a list of shapes")};parts};
        assert!(!parts(Depth::Control).iter().any(|s|matches!(s,Shape::Mesh(_))),"a control casts a shadow");
        // A panel's shadow ring comes first, under its fill (its sheen is a mesh too, drawn over the fill).
        assert!(matches!(parts(Depth::Panel).first(),Some(Shape::Mesh(_))),"a panel lost its shadow");
    }
}
