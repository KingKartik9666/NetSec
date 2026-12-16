//! Motion primitives for the glass interface: springs, CSS-style easing curves, gradient meshes and the
//! snapshot-based transitions (page dissolve, theme wave). Every effect has a still fallback when motion is off.
use egui::{Color32,Id,Mesh,Pos2,Rect,Shape,TextureHandle,Ui,Vec2,emath::{GuiRounding,TSTransform},epaint::Vertex,layers::ShapeIdx};
use std::sync::atomic::{AtomicU32,Ordering};

/// Physical pixels per point, published by the window every frame (1.0 until then, as in tests).
static PIXELS_PER_POINT:AtomicU32=AtomicU32::new(0x3f80_0000);
pub fn set_pixels_per_point(ppp:f32){if ppp.is_finite()&&ppp>0.0{PIXELS_PER_POINT.store(ppp.to_bits(),Ordering::Relaxed);}}
pub fn pixels_per_point()->f32{f32::from_bits(PIXELS_PER_POINT.load(Ordering::Relaxed))}
/// `rect` with its edges on the physical pixel grid, exactly where egui's tessellator puts a `RectShape`. Glass draws its
/// fill as a `RectShape` but its rims, sheen and shadow as paths and meshes, which the tessellator leaves where they
/// are; snapping those to the same grid keeps the parts together. Otherwise, at a fractional position (a centred
/// column, every frame of a wheel glide) the rims fall between pixels and blur, and a hairline seam opens or closes
/// between a surface and its shadow; while scrolling, that changes from frame to frame and the edges shimmer.
pub fn snap(rect:Rect)->Rect{rect.round_to_pixels(pixels_per_point())}


/// A damped spring toward `target` (the nav lens, hover lifts). `step` integrates with the frame's `dt`.
#[derive(Clone,Copy,Debug,Default)]
pub struct Spring{pub value:f32,pub velocity:f32,pub target:f32}
impl Spring{
    pub fn new(value:f32)->Self{Self{value,velocity:0.0,target:value}}
    /// Semi-implicit Euler in sub-steps of at most 1/240 s, so large frame gaps stay stable. `eps` is the value's
    /// resolution (1e-3 for a 0..1 progress, 0.05 for points): it snaps to the target once within `eps` and slower than
    /// `eps` per second. Returns true while moving.
    pub fn step_to(&mut self,dt:f32,stiffness:f32,damping:f32,eps:f32)->bool{
        let mut left=dt.clamp(0.0,0.1);
        while left>0.0{
            let h=left.min(1.0/240.0);left-=h;
            let force=stiffness*(self.target-self.value)-damping*self.velocity;
            self.velocity+=force*h;self.value+=self.velocity*h;
        }
        self.settle(eps)
    }
    fn settle(&mut self,eps:f32)->bool{
        let moving=(self.target-self.value).abs()>eps||self.velocity.abs()>eps;
        if !moving{self.value=self.target;self.velocity=0.0;}
        moving
    }
    pub fn snap(&mut self,value:f32){*self=Self::new(value);}
}

/// Critically damped spring constants (Apple's damping ratio 1, no overshoot) for a `response` in seconds:
/// stiffness (2π/R)² and damping 2·(2π/R). The spring settles in about 1.06 R.
pub fn critical(response:f32)->(f32,f32){let w=std::f32::consts::TAU/response;(w*w,2.0*w)}

/// A 0..1 progress that follows `target` on a critically damped spring of `response` seconds, stored under `id` and
/// starting at `from` the first time. It is interruptible: a new target starts from the current value and velocity.
/// `snap` jumps straight to the target (reduced motion). Requests a repaint while moving.
pub fn spring_to(ctx:&egui::Context,id:Id,from:f32,target:f32,response:f32,snap:bool)->f32{spring_eps(ctx,id,from,target,response,snap,1e-3)}

/// [`spring_to`] for a value in points (a sliding thumb): settles within 0.05 points, which no screen shows.
pub fn spring_points(ctx:&egui::Context,id:Id,from:f32,target:f32,response:f32,snap:bool)->f32{spring_eps(ctx,id,from,target,response,snap,0.05)}

fn spring_eps(ctx:&egui::Context,id:Id,from:f32,target:f32,response:f32,snap:bool,eps:f32)->f32{
    let dt=ctx.input(|i|i.stable_dt).min(0.05);
    // Stepped in place: `insert_temp` would box a fresh value on every frame. The repaint is asked for outside the
    // lock (the context's lock is not re-entrant).
    let (value,moving)=ctx.data_mut(|d|{
        let s=d.get_temp_mut_or_insert_with(id,||Spring::new(from));
        s.target=target;
        if snap||response<=0.0{s.snap(target);(s.value,false)}
        else{let (k,c)=critical(response);let moving=s.step_to(dt,k,c,eps);(s.value,moving)}
    });
    if moving{ctx.request_repaint();}
    value
}

/// The motion vocabulary: every duration, curve and spring the interface uses, in one place. Exits are faster than
/// entrances; nothing a user triggers runs longer than 300 ms. The owner's exceptions: the boot and first-entrance
/// timings, and a theme change, which is a deliberate slow moment (the Legacy circle wave and theme-icon morph, 0.8 s;
/// Modern's spreading diffusion).
pub mod tokens{
    /// Hover in or out; a press; its release; a selection; keyboard focus fading out (it appears at once).
    pub const HOVER:f32=0.15;pub const PRESS:f32=0.10;pub const RELEASE:f32=0.20;pub const SELECT:f32=0.20;pub const FOCUS_OUT:f32=0.12;
    /// A hover growth or a glyph's small travel (title-bar buttons); the header band frosting in as the page scrolls.
    pub const GROW:f32=0.20;pub const BAND:f32=0.30;
    /// A popover's pop-in spring response (matches egui's own 0.2 s popup fade) and its fade + diffuse out.
    pub const POPOVER_IN:f32=0.20;pub const POPOVER_OUT:f32=0.15;
    /// The exit dialog: pop-in spring response, and fade + diffuse out.
    pub const MODAL_IN:f32=0.25;pub const MODAL_OUT:f32=0.18;
    /// A page change: the old page fades and diffuses in place, the new one fades in after a short beat.
    pub const PAGE_OUT:f64=0.22;pub const PAGE_DELAY:f64=0.04;pub const PAGE_IN:f64=0.24;
    /// The outgoing page's diffusion at the end of its fade, in points.
    pub const PAGE_BLUR:f32=10.0;
    /// Scroll reveal: fade, rise (12 points) and stagger (capped at 4 items, so the last starts 0.12 s late).
    pub const REVEAL_FADE:f32=0.25;pub const REVEAL_RISE:f32=0.30;pub const REVEAL_LIFT:f32=12.0;pub const STAGGER:f32=0.03;
    /// The segmented thumb's glide (spring response).
    pub const THUMB:f32=0.30;
    /// Where a popover and a modal scale in from (never from nothing).
    pub const POP_FROM:f32=0.96;
    /// A popover's and a modal's diffusion as they fade out, in points.
    pub const POPOVER_DIFFUSE:f32=3.0;pub const MODAL_DIFFUSE:f32=4.0;
}

/// `cubic-bezier(x1,y1,x2,y2)` as CSS evaluates it: solve x(t)=progress for t, return y(t).
pub fn bezier(x1:f32,y1:f32,x2:f32,y2:f32,progress:f32)->f32{
    let x=progress.clamp(0.0,1.0);
    let curve=|a:f32,b:f32,t:f32|{let u=1.0-t;3.0*u*u*t*a+3.0*u*t*t*b+t*t*t};
    let slope=|a:f32,b:f32,t:f32|{let u=1.0-t;3.0*u*u*a+6.0*u*t*(b-a)+3.0*t*t*(1.0-b)};
    let mut t=x;
    for _ in 0..8{
        let error=curve(x1,x2,t)-x;let d=slope(x1,x2,t);
        if error.abs()<1e-5||d.abs()<1e-6{break;}
        t=(t-error/d).clamp(0.0,1.0);
    }
    curve(y1,y2,t)
}
/// The interface's curves. `ease_ui` is the one ease-out for anything entering, leaving or fading (strong, so the
/// change starts at once, where the eye is); `ease_soft` keeps the owner's slower first entrance; nothing uses an
/// ease-in, which starts slowly at the moment the user is watching. `wave` is the theme wave's ease-in-out; `stretch`
/// the lens jelly; `pop` the checkmark (overshoots).
pub fn ease_ui(p:f32)->f32{bezier(0.23,1.0,0.32,1.0,p)}
pub fn ease_soft(p:f32)->f32{bezier(0.2,0.75,0.2,1.0,p)}
pub fn wave(p:f32)->f32{bezier(0.55,0.0,0.2,1.0,p)}
pub fn stretch(p:f32)->f32{bezier(0.3,0.6,0.3,1.0,p)}
pub fn pop(p:f32)->f32{bezier(0.3,1.6,0.5,1.0,p)}
/// CSS's default `ease` (the theme icon's ray fade).
pub fn css_ease(p:f32)->f32{bezier(0.25,0.1,0.25,1.0,p)}

/// CSS keyframes: `keys` are (offset, value); `ease` applies to each segment separately, as CSS does.
pub fn kf(t:f32,keys:&[(f32,f32)],ease:fn(f32)->f32)->f32{
    let t=t.clamp(0.0,1.0);
    for pair in keys.windows(2){
        let ((a,va),(b,vb))=(pair[0],pair[1]);
        if t<=b{let k=if b>a{ease((t-a)/(b-a))}else{1.0};return va+(vb-va)*k;}
    }
    keys.last().map_or(0.0,|k|k.1)
}

/// What a progress ring shows while its real value steps up: it eases toward `target` (rate 5/s, never slower than
/// 0.3/s, so it always arrives), never overshoots and never goes back. Frame-rate independent.
pub fn ease_toward(shown:f32,target:f32,dt:f32)->f32{
    if target<=shown{return shown;}
    let step=((target-shown)*(1.0-(-5.0*dt).exp())).max(0.3*dt);
    (shown+step).min(target)
}

/// Smoothstep: eases a linear 0..1 progress in and out (flat at both ends), clamped.
pub fn smoothstep(x:f32)->f32{let x=x.clamp(0.0,1.0);x*x*(3.0-2.0*x)}

/// Takes a uniform background tint back out of a captured frame, so the frame can be painted over a page that paints
/// the same tint itself. Pixels are premultiplied, and the window composites in gamma space, so a captured pixel is
/// `content + (1 - content alpha) × tint`; that inverts exactly where the background is the tint. Pixels no more
/// opaque than the tint were bare background and become transparent.
pub fn remove_tint(image:&mut egui::ColorImage,tint:Color32){
    let ta=tint.a() as f32/255.0;
    if ta>=1.0{return;}
    // Everything depends on the captured alpha alone, so it is worked out once per alpha level: the content's own
    // alpha (from a = c + (1 - c) × ta; 0 = bare tint) and the tint each channel carries, (1 - c) × tint.
    let mut cap=[0u8;256];let mut sub=[[0i16;3];256];
    for a in 0..256{
        let c=((a as f32/255.0-ta)/(1.0-ta)).clamp(0.0,1.0);
        if c<=0.002{continue;}
        cap[a]=(c*255.0).round() as u8;
        let under=1.0-c;
        sub[a]=[tint.r(),tint.g(),tint.b()].map(|t|(under*t as f32).round() as i16);
    }
    // About 1.4 million pixels at the start of every page change: whole-number arithmetic and two table reads each.
    for px in image.pixels_mut(){
        let [r,g,b,a]=px.to_array();
        let (c,s)=(cap[a as usize],&sub[a as usize]);
        *px=if c==0{Color32::TRANSPARENT}else{
            let channel=|v:u8,s:i16|(v as i16-s).clamp(0,c as i16) as u8;
            Color32::from_rgba_premultiplied(channel(r,s[0]),channel(g,s[1]),channel(b,s[2]),c)
        };
    }
}

/// A retargetable tween stored under `id`: moves toward `target` with rate 5.5/`seconds` (matches the CSS curves within
/// about 2 %); zero seconds snaps. Requests a repaint while moving.
pub fn approach(ctx:&egui::Context,id:Id,target:f32,seconds:f32)->f32{
    let dt=ctx.input(|i|i.stable_dt).min(0.05);
    // Stepped in place (no per-frame allocation); the repaint is asked for outside the lock.
    let (v,moving)=ctx.data_mut(|d|{
        let v=d.get_temp_mut_or_insert_with(id,||target);
        if seconds<=0.0{*v=target;}else{*v+=(target-*v)*(1.0-(-(5.5/seconds)*dt).exp());if (target-*v).abs()<0.002{*v=target;}}
        (*v,*v!=target)
    });
    if moving{ctx.request_repaint();}
    v
}

/// The nav lens glide (LiquidNav.tsx): an underdamped spring (response .62 s) from the lens as shown now to the target
/// tab, with damping chosen so the overshoot is about 24 px (7 px at the first or last tab), plus a jelly stretch.
#[derive(Clone,Copy,Debug)]
pub struct Glide{from:Rect,to:Rect,zeta:f32,p:f32,v:f32,t:f32,stretch:f32}
impl Glide{
    pub fn new(from:Rect,to:Rect,edge:bool)->Self{
        let dist=(to.center()-from.center()).length();
        let overshoot=((if edge{7.0f32}else{24.0})/dist.max(1.0)).min(0.12);
        let ln=overshoot.max(1e-4).ln();
        let zeta=(-ln/(std::f32::consts::PI.powi(2)+ln*ln).sqrt()).clamp(0.52,0.92);
        Self{from,to,zeta,p:0.0,v:0.0,t:0.0,stretch:(dist/1100.0+0.06).min(0.2)}
    }
    /// A glide that starts at the speed the dragged lens was released with (`velocity`, points per second along x),
    /// damped harder until its swing still fits the overshoot cap.
    pub fn thrown(from:Rect,to:Rect,edge:bool,velocity:f32)->Self{
        let mut g=Self::new(from,to,edge);
        let dx=to.center().x-from.center().x;
        g.v=if dx.abs()>1.0{(velocity/dx).clamp(-10.0,10.0)}else{0.0};
        if g.v!=0.0{
            let dist=(to.center()-from.center()).length();
            let cap=1.0+((if edge{7.0f32}else{24.0})/dist.max(1.0)).min(0.12);
            while g.zeta<1.0&&Self::peak(g.zeta,g.v)>cap{g.zeta=(g.zeta+0.04).min(1.0);}
        }
        g
    }
    /// The furthest the spring travels (1 = the target) from rest at 0 with starting speed `v`.
    fn peak(zeta:f32,v:f32)->f32{
        let (k,c)=(102.70f32,2.0*zeta*10.134);let (mut p,mut v,mut top)=(0.0f32,v,0.0f32);
        for _ in 0..480{let h=1.0/240.0;v+=(k*(1.0-p)-c*v)*h;p+=v*h;top=top.max(p);}
        top
    }
    pub fn settled(rect:Rect)->Self{Self{from:rect,to:rect,zeta:1.0,p:1.0,v:0.0,t:9.0,stretch:0.0}}
    pub fn target(&self)->Rect{self.to}
    /// Advances by `dt`; returns true while moving.
    pub fn step(&mut self,dt:f32)->bool{
        if self.done(){return false;}
        let (k,c)=(102.70f32,2.0*self.zeta*10.134);
        let mut left=dt.clamp(0.0,0.05);
        while left>0.0{let h=left.min(1.0/240.0);left-=h;self.v+=(k*(1.0-self.p)-c*self.v)*h;self.p+=self.v*h;self.t+=h;}
        if (self.t>0.1&&(1.0-self.p).abs()<0.001&&self.v.abs()<0.01)||self.t>=3.0{self.p=1.0;self.v=0.0;self.t=self.t.max(0.72);}
        !self.done()
    }
    pub fn done(&self)->bool{self.p==1.0&&self.v==0.0&&self.t>=0.713}
    /// The lens box now, with the jelly stretch (wider and flatter early in the glide).
    pub fn rect(&self)->Rect{
        let l=|a:f32,b:f32|a+(b-a)*self.p;
        let r=Rect::from_min_size(Pos2::new(l(self.from.left(),self.to.left()),l(self.from.top(),self.to.top())),Vec2::new(l(self.from.width(),self.to.width()),l(self.from.height(),self.to.height())));
        let e=stretch((self.t/0.713).clamp(0.0,1.0));
        let k=if e<=0.28{e/0.28}else{1.0-(e-0.28)/0.72};
        let s=self.stretch*k;
        Rect::from_center_size(r.center(),Vec2::new(r.width()*(1.0+s),r.height()*(1.0-0.7*s)))
    }
    /// Whether the glide is still young enough to use the brighter "moving" lens fill (682 ms).
    pub fn moving(&self)->bool{self.t<0.682&&self.stretch>0.0}
}

/// Past the first or last tab a dragged lens moves less and less (Apple's rubber band, 60-point dimension).
pub fn rubberband(over:f32)->f32{over*60.0*0.55/(60.0+0.55*over.abs())}

/// The lens while dragged with its centre at `centre` (LiquidNav.tsx `follow`): over a tab it is that tab; between two
/// it blends their sizes so it glides continuously; past either end it rubber-bands. `slots` are the tabs, left to right.
pub fn lens_follow(slots:&[Rect],centre:f32)->Rect{
    let (Some(first),Some(last))=(slots.first(),slots.last()) else{return Rect::NOTHING};
    let at=|r:&Rect,x:f32|Rect::from_center_size(Pos2::new(x,r.center().y),r.size());
    if centre<=first.center().x{return at(first,first.center().x-rubberband(first.center().x-centre));}
    if centre>=last.center().x{return at(last,last.center().x+rubberband(centre-last.center().x));}
    let i=slots.windows(2).position(|w|centre<=w[1].center().x).unwrap_or(0);
    let (a,b)=(slots[i],slots[i+1]);
    let t=(centre-a.center().x)/(b.center().x-a.center().x);
    let l=|p:f32,q:f32|p+(q-p)*t;
    Rect::from_center_size(Pos2::new(centre,l(a.center().y,b.center().y)),Vec2::new(l(a.width(),b.width()),l(a.height(),b.height())))
}

/// The tab a released lens is thrown to: the one nearest where its momentum points (Apple's scroll projection with a
/// 0.99 deceleration, so a flick carries about a tenth of a second of travel and a slow release lands where let go).
pub fn throw_target(slots:&[Rect],centre:f32,velocity:f32)->usize{
    let aim=centre+velocity/1000.0*0.99/(1.0-0.99);
    slots.iter().enumerate().min_by(|(_,a),(_,b)|(a.center().x-aim).abs().total_cmp(&(b.center().x-aim).abs())).map_or(0,|(i,_)|i)
}

/// Pointer speed along x in points per second from recent `(time, x)` samples; zero when the pointer was held still
/// for 80 ms before `now` (no momentum).
pub fn drag_speed(samples:&[(f64,f32)],now:f64)->f32{
    let (Some(first),Some(last))=(samples.first(),samples.last()) else{return 0.0};
    if samples.len()<2||now-last.0>0.08{return 0.0;}
    (last.1-first.1)/((last.0-first.0).max(0.001) as f32)
}

/// Linear interpolation of premultiplied colours.
pub fn mix(a:Color32,b:Color32,t:f32)->Color32{
    let t=t.clamp(0.0,1.0);let l=|x:u8,y:u8|(x as f32+(y as f32-x as f32)*t).round() as u8;
    Color32::from_rgba_premultiplied(l(a.r(),b.r()),l(a.g(),b.g()),l(a.b(),b.b()),l(a.a(),b.a()))
}

/// Outline of a rounded rectangle, clockwise from the top-left arc.
pub fn rounded_points(rect:Rect,radius:f32)->Vec<Pos2>{rounded_outline(rect,radius).into_iter().map(|(p,_)|p).collect()}

/// Outline points with their outward normals.
fn rounded_outline(rect:Rect,radius:f32)->Vec<(Pos2,Vec2)>{
    let r=radius.min(rect.width()*0.5).min(rect.height()*0.5).max(0.0);
    let mut points=Vec::with_capacity(40);
    let corners=[(rect.left_top()+Vec2::new(r,r),180.0f32),(rect.right_top()+Vec2::new(-r,r),270.0),(rect.right_bottom()+Vec2::new(-r,-r),0.0),(rect.left_bottom()+Vec2::new(r,-r),90.0)];
    let steps=if r<2.0{1}else{8};
    for (center,start) in corners{
        for k in 0..=steps{let a=(start+90.0*k as f32/steps as f32).to_radians();let n=Vec2::new(a.cos(),a.sin());points.push((center+n*r,n));}
    }
    points
}

/// A rounded rectangle filled with a linear gradient, with a one-pixel feathered edge so corners stay smooth.
/// `angle_deg` follows CSS (`150deg` points down-right); `stops` are (offset 0..1 along the gradient line, colour).
pub fn gradient_rect(rect:Rect,radius:f32,angle_deg:f32,stops:&[(f32,Color32)])->Shape{
    // On the pixel grid with the rims and shadow drawn around it (see `snap`).
    let rect=snap(rect);
    let a=angle_deg.to_radians();let dir=Vec2::new(a.sin(),-a.cos());
    // CSS gradient line length: the projection of the box onto the direction.
    let half=(rect.width()*dir.x.abs()+rect.height()*dir.y.abs())*0.5;
    let offset=|p:Pos2|((p-rect.center()).dot(dir)/half.max(1.0))*0.5+0.5;
    const FEATHER:f32=0.6;
    let outline=rounded_outline(rect.shrink(FEATHER*0.5),(radius-FEATHER*0.5).max(0.0));
    // A triangle blends its corners' colours linearly, and the gradient is linear only between two neighbouring stops.
    // The outline therefore gets a point wherever it crosses a stop's line, and the inside is filled band by band (the
    // part of the convex shape between two stop lines is convex), so no triangle spans a stop. (A fan from the centre
    // to the corners lost every stop in between: the primary button's 22 % stop and the panel sheen's end.)
    // Painted every frame for every panel and primary button: the per-edge stop crossings and the band bounds live in
    // fixed arrays on the stack, and the mesh is sized once.
    const MAX_STOPS:usize=8;
    debug_assert!(stops.len()<=MAX_STOPS,"gradient_rect takes at most {MAX_STOPS} stops");
    let stops=&stops[..stops.len().min(MAX_STOPS)];
    let mut ring:Vec<(Pos2,Vec2,f32)>=Vec::with_capacity(outline.len()*(1+stops.len()));
    for (i,(p,n)) in outline.iter().enumerate(){
        let (q,m)=outline[(i+1)%outline.len()];
        let (s0,s1)=(offset(*p),offset(q));
        ring.push((*p,*n,s0));
        let mut hits=[0.0f32;MAX_STOPS];let mut count=0;
        for &(s,_) in stops{if s>s0.min(s1)&&s<s0.max(s1){hits[count]=(s-s0)/(s1-s0);count+=1;}}
        let hits=&mut hits[..count];hits.sort_unstable_by(f32::total_cmp);
        for &f in hits.iter(){ring.push((*p+(q-*p)*f,(*n+(m-*n)*f).normalized(),s0+(s1-s0)*f));}
    }
    // Band bounds: -inf, the distinct stop offsets in order, +inf.
    let mut bounds=[f32::INFINITY;MAX_STOPS+2];bounds[0]=f32::NEG_INFINITY;
    for (slot,&(s,_)) in bounds[1..].iter_mut().zip(stops){*slot=s;}
    bounds[1..=stops.len()].sort_unstable_by(f32::total_cmp);
    let mut len=1;
    for k in 1..=stops.len(){if bounds[k]!=bounds[len-1]{bounds[len]=bounds[k];len+=1;}}
    bounds[len]=f32::INFINITY;let bounds=&bounds[..=len];
    let vertex=|pos:Pos2,color:Color32|Vertex{pos,uv:egui::epaint::WHITE_UV,color};
    let mut mesh=Mesh::default();
    mesh.reserve_vertices(4*ring.len());mesh.reserve_triangles(3*ring.len());
    for band in bounds.windows(2){
        const EPS:f32=1e-4;
        let base=mesh.vertices.len() as u32;
        mesh.vertices.extend(ring.iter().filter(|(_,_,s)|*s>=band[0]-EPS&&*s<=band[1]+EPS).map(|(p,_,s)|vertex(*p,sample(stops,*s))));
        let count=mesh.vertices.len() as u32-base;
        for k in 1..count.saturating_sub(1){mesh.add_triangle(base,base+k,base+k+1);}
    }
    // The one-pixel feather outside the outline.
    let base=mesh.vertices.len() as u32;
    for (p,n,s) in &ring{
        mesh.vertices.push(vertex(*p,sample(stops,*s)));
        mesh.vertices.push(vertex(*p+*n*FEATHER*2.0,Color32::TRANSPARENT));
    }
    let n=ring.len() as u32;
    for i in 0..n{
        let (inner,outer,inner2,outer2)=(base+2*i,base+2*i+1,base+2*((i+1)%n),base+2*((i+1)%n)+1);
        mesh.add_triangle(inner,outer,outer2);mesh.add_triangle(inner,outer2,inner2);
    }
    Shape::mesh(mesh)
}

/// A soft radial glow: `color` at the centre fading to transparent at `radius` (aurora orbs, hover halos).
pub fn radial_glow(center:Pos2,radius:Vec2,color:Color32)->Shape{
    const RINGS:[(f32,f32);6]=[(0.0,1.0),(0.2,0.92),(0.4,0.7),(0.6,0.42),(0.8,0.16),(1.0,0.0)];
    const SEGMENTS:u32=48;
    let mut mesh=Mesh::default();
    for (ring,(r,alpha)) in RINGS.iter().enumerate(){
        for k in 0..SEGMENTS{
            let a=k as f32/SEGMENTS as f32*std::f32::consts::TAU;
            let pos=center+Vec2::new(a.cos()*radius.x,a.sin()*radius.y)*(*r).max(0.0001);
            mesh.vertices.push(Vertex{pos,uv:egui::epaint::WHITE_UV,color:color.gamma_multiply(*alpha)});
        }
        if ring>0{
            let (inner,outer)=((ring as u32-1)*SEGMENTS,ring as u32*SEGMENTS);
            for k in 0..SEGMENTS{
                let k2=(k+1)%SEGMENTS;
                mesh.add_triangle(inner+k,outer+k,outer+k2);mesh.add_triangle(inner+k,outer+k2,inner+k2);
            }
        }
    }
    Shape::mesh(mesh)
}

fn sample(stops:&[(f32,Color32)],s:f32)->Color32{
    let Some(first)=stops.first() else{return Color32::TRANSPARENT};
    if s<=first.0{return first.1;}
    for pair in stops.windows(2){
        let ((a,ca),(b,cb))=(pair[0],pair[1]);
        if s<=b{return mix(ca,cb,if b>a{(s-a)/(b-a)}else{1.0});}
    }
    stops.last().map_or(Color32::TRANSPARENT,|l|l.1)
}

/// Draws `texture` over `rect` everywhere outside the circle (`center`, `radius`): the theme wave shows the old
/// theme outside the growing circle and the new one inside it. The circle's edge fades over one physical pixel: a
/// mesh edge has no anti-aliasing of its own, and a hard stair-stepped edge crawled as the circle grew.
pub fn texture_outside_circle(texture:&TextureHandle,rect:Rect,center:Pos2,radius:f32)->Shape{
    let mut mesh=Mesh::with_texture(texture.id());
    let feather=1.0/pixels_per_point();
    let uv=|p:Pos2|Pos2::new((p.x-rect.left())/rect.width(),(p.y-rect.top())/rect.height());
    // Rays from the centre at even angles plus one through each window corner, so the fan covers the corners.
    let mut angles:Vec<f32>=(0..120).map(|k|k as f32/120.0*std::f32::consts::TAU).collect();
    for corner in [rect.left_top(),rect.right_top(),rect.right_bottom(),rect.left_bottom()]{
        let d=corner-center;if d.length()>0.5{angles.push(d.y.atan2(d.x).rem_euclid(std::f32::consts::TAU));}
    }
    angles.sort_by(f32::total_cmp);
    let far=rect.size().length()*2.0;
    for a in angles.iter().chain(angles.first()){
        let d=Vec2::new(a.cos(),a.sin());
        let outer=clip_ray(rect,center,d,far);
        let reach=(outer-center).length();
        let inner=center+d*(radius-0.5*feather).clamp(0.0,reach);
        let edge=center+d*(radius+0.5*feather).clamp(0.0,reach);
        mesh.vertices.push(Vertex{pos:inner,uv:uv(inner),color:Color32::TRANSPARENT});
        mesh.vertices.push(Vertex{pos:edge,uv:uv(edge),color:Color32::WHITE});
        mesh.vertices.push(Vertex{pos:outer,uv:uv(outer),color:Color32::WHITE});
    }
    for k in 0..angles.len() as u32{
        let (i0,e0,o0,i1,e1,o1)=(3*k,3*k+1,3*k+2,3*k+3,3*k+4,3*k+5);
        mesh.add_triangle(i0,e0,e1);mesh.add_triangle(i0,e1,i1);
        mesh.add_triangle(e0,o0,o1);mesh.add_triangle(e0,o1,e1);
    }
    Shape::mesh(mesh)
}

/// A frozen snapshot that can blur (web `filter: blur()` on the outgoing page): the region `rect` of a screenshot as
/// level 0, then 2×2 box halvings of it. Drawn with linear filtering, level ℓ looks like a Gaussian blur of about
/// 2^(ℓ−1) pixels, so [`blur_levels`] picks the two levels around a σ and [`blur_alphas`] crossfades them. Each
/// level is paired with the texture coordinate where the region ends (an odd size rounds the next level up).
pub struct Pyramid{pub rect:Rect,pub levels:Vec<(egui::ColorImage,Vec2)>}

/// Builds the pyramid for `crop` (points) of `image` (physical pixels at `ppp`), with `halvings` levels below the
/// full-resolution one. The crop is taken on whole pixels and clamped to the image.
pub fn blur_pyramid(image:&egui::ColorImage,crop:Rect,ppp:f32,halvings:usize)->Pyramid{
    let [w,h]=[image.width(),image.height()];
    if w==0||h==0{return Pyramid{rect:crop,levels:vec![(egui::ColorImage::filled([1,1],Color32::TRANSPARENT),Vec2::new(1.0,1.0))]};}
    let px=|v:f32,max:usize|((v*ppp).round().max(0.0) as usize).min(max);
    let (x0,y0)=(px(crop.left(),w-1),px(crop.top(),h-1));
    let (x1,y1)=(px(crop.right(),w).max(x0+1),px(crop.bottom(),h).max(y0+1));
    let base=image.region_by_pixels([x0,y0],[x1-x0,y1-y0]);
    let rect=Rect::from_min_max(Pos2::new(x0 as f32,y0 as f32)/ppp,Pos2::new(x1 as f32,y1 as f32)/ppp);
    let [bw,bh]=[base.width() as f32,base.height() as f32];
    let mut levels=vec![(base,Vec2::new(1.0,1.0))];
    for k in 1..=halvings{
        let last=&levels[levels.len()-1].0;
        if last.width()<=1&&last.height()<=1{break;}
        let next=halve(last);
        let scale=(1u32<<k) as f32;
        let uv=Vec2::new(bw/(next.width() as f32*scale),bh/(next.height() as f32*scale));
        levels.push((next,uv));
    }
    Pyramid{rect,levels}
}

/// One level down: each pixel averages a 2×2 block (an odd last row or column repeats its edge).
pub fn halve(image:&egui::ColorImage)->egui::ColorImage{
    let [w,h]=[image.width(),image.height()];
    let [nw,nh]=[w.div_ceil(2),h.div_ceil(2)];
    let src=image.as_raw();
    let mut raw=vec![0u8;nw*nh*4];
    for y in 0..nh{
        let (r0,r1)=(2*y*w*4,(2*y+1).min(h-1)*w*4);
        for x in 0..nw{
            let (c0,c1)=(2*x*4,(2*x+1).min(w-1)*4);
            let o=(y*nw+x)*4;
            for k in 0..4{
                let sum=src[r0+c0+k] as u32+src[r0+c1+k] as u32+src[r1+c0+k] as u32+src[r1+c1+k] as u32;
                raw[o+k]=((sum+2)/4) as u8;
            }
        }
    }
    egui::ColorImage::from_rgba_premultiplied([nw,nh],&raw)
}

/// The pyramid levels for a blur of `sigma` physical pixels (spec: ℓ = log2(2σ)): the lower level, the upper one and
/// the upper one's share (0 at a level's own σ). Below half a pixel the snapshot stays sharp.
pub fn blur_levels(sigma:f32,top:usize)->(usize,usize,f32){
    let l=(2.0*sigma).max(1.0).log2().clamp(0.0,top as f32);
    let lo=(l.floor() as usize).min(top);let hi=(lo+1).min(top);
    (lo,hi,if hi==lo{0.0}else{l-lo as f32})
}

/// Tints for drawing the lower level and then the upper one over it so that, with ordinary alpha blending, the
/// result is `opacity`·((1−share)·lower + share·upper) over whatever lies beneath.
pub fn blur_alphas(opacity:f32,share:f32)->(f32,f32){
    let (o,f)=(opacity.clamp(0.0,1.0),share.clamp(0.0,1.0));
    let upper=o*f;
    let lower=if 1.0-upper<1e-6{0.0}else{o*(1.0-f)/(1.0-upper)};
    (lower,upper)
}

/// The theme wave's iridescent ring: a soft band just inside the wave front, its alpha profile from the web build
/// (0 at r-110, .3 at r-64, 1 at r-10, .65 at r-3, 0 at r+6, all x .9) and a conic hue that turns 320 degrees.
pub fn wave_ring(center:Pos2,radius:f32,progress:f32)->Shape{
    const STOPS:[(f32,f32);5]=[(-110.0,0.0),(-64.0,0.30),(-10.0,1.0),(-3.0,0.65),(6.0,0.0)];
    const HUES:[(f32,u32);6]=[(0.0,0x5c66f0),(72.0,0x9a6cf2),(144.0,0xd17ad6),(216.0,0x5fb6ef),(288.0,0x4fd1bf),(360.0,0x5c66f0)];
    const SEGMENTS:usize=180;
    let hue=320.0*progress;
    let conic=|deg:f32|->Color32{
        let d=(deg-hue).rem_euclid(360.0);
        for pair in HUES.windows(2){
            let ((a,ca),(b,cb))=(pair[0],pair[1]);
            if d<=b{let c=|v:u32|Color32::from_rgb((v>>16) as u8,(v>>8) as u8,v as u8);return mix(c(ca),c(cb),(d-a)/(b-a));}
        }
        Color32::from_rgb(0x5c,0x66,0xf0)
    };
    let mut mesh=Mesh::default();
    for k in 0..=SEGMENTS{
        let a=k as f32/SEGMENTS as f32*std::f32::consts::TAU;
        // Clockwise from 12 o'clock, as CSS conic gradients measure.
        let deg=(a.to_degrees()+90.0).rem_euclid(360.0);
        let dir=Vec2::angled(a);let base=conic(deg);
        for (offset,alpha) in STOPS{
            let r=(radius+offset).max(0.0);
            mesh.vertices.push(Vertex{pos:center+dir*r,uv:egui::epaint::WHITE_UV,color:base.gamma_multiply(alpha*0.9)});
        }
    }
    let n=STOPS.len() as u32;
    for k in 0..SEGMENTS as u32{
        for j in 0..n-1{
            let (a0,a1,b0,b1)=(k*n+j,k*n+j+1,(k+1)*n+j,(k+1)*n+j+1);
            mesh.add_triangle(a0,b0,b1);mesh.add_triangle(a0,b1,a1);
        }
    }
    Shape::mesh(mesh)
}

/// Where the ray from `origin` along `dir` leaves `rect` (or `origin + dir*far` when it starts outside).
fn clip_ray(rect:Rect,origin:Pos2,dir:Vec2,far:f32)->Pos2{
    let mut t=far;
    if dir.x>1e-6{t=t.min((rect.right()-origin.x)/dir.x);}else if dir.x< -1e-6{t=t.min((rect.left()-origin.x)/dir.x);}
    if dir.y>1e-6{t=t.min((rect.bottom()-origin.y)/dir.y);}else if dir.y< -1e-6{t=t.min((rect.top()-origin.y)/dir.y);}
    origin+dir*t.max(0.0)
}

/// Shapes painted by `add` are moved by `offset` and drawn at `opacity` (page transitions, scroll reveals).
///
/// The move is applied after tessellation (`transform_after_rounding`): the content is tessellated and snapped to the
/// pixel grid where the layout put it, then moved as one piece, the way a browser moves a composited layer. Moving the
/// shapes first (as this did) let egui snap text and rectangles in the moved position while rims, sheens and shadows
/// stayed between pixels, so during motion they slid against each other by up to half a pixel (shimmer), every text
/// galley was copied each frame, and the last frame jumped to a different rounding. The offset is rounded to whole
/// physical pixels, so content resting at an offset (a lifted card) stays as crisp as content at rest.
pub fn shifted<R>(ui:&mut Ui,opacity:f32,offset:Vec2,add:impl FnOnce(&mut Ui)->R)->R{
    // Always one child scope, so widget ids stay the same whether or not the content is moving.
    let ppp=ui.ctx().pixels_per_point();
    let offset=offset.round_to_pixels(ppp);
    if opacity>=0.999&&offset==Vec2::ZERO{return ui.scope(add).inner;}
    let layer=ui.layer_id();
    let start=ui.ctx().graphics(|g|g.get(layer).map_or(0,|l|l.next_idx().0));
    let result=ui.scope(|ui|{ui.multiply_opacity(opacity.clamp(0.0,1.0));add(ui)}).inner;
    if offset!=Vec2::ZERO{move_after_rounding(ui,layer,start,TSTransform::from_translation(offset));}
    result
}

/// Moves the shapes painted on `layer` since `start` by `transform`, after they are tessellated and pixel-snapped.
fn move_after_rounding(ui:&Ui,layer:egui::LayerId,start:usize,transform:TSTransform){
    ui.ctx().graphics_mut(|g|{let list=g.entry(layer);let end=list.next_idx();list.transform_after_rounding_range(ShapeIdx(start),end,transform);});
}

/// The transform [`shifted_scaled`] applies: `scale` about `center`, then `offset`. With no scale it is a plain move by
/// whole physical pixels; with neither it is the identity, which [`shifted_scaled`] skips.
pub fn shift_scale_transform(center:Pos2,offset:Vec2,scale:f32,ppp:f32)->TSTransform{
    if scale==1.0{return TSTransform::from_translation(offset.round_to_pixels(ppp));}
    let c=center.to_vec2();
    TSTransform::from_translation(c+offset)*TSTransform::from_scaling(scale)*TSTransform::from_translation(-c)
}

#[derive(Clone,Default)]
struct RevealBook{entered:f64,seen:std::collections::HashMap<Id,f64>,batch_frame:u64,batch:u32}
fn reveal_key()->Id{Id::unique("netsec-reveal-book")}

/// The page scroll state, published by the window each frame for reveals and scroll-linked drift.
#[derive(Clone,Copy,Debug)]
pub struct Scroll{pub offset:f32,pub max:f32,pub viewport:Rect}
impl Default for Scroll{fn default()->Self{Self{offset:0.0,max:0.0,viewport:Rect::NOTHING}}}
fn scroll_key()->Id{Id::unique("netsec-page-scroll")}
pub fn set_scroll(ctx:&egui::Context,scroll:Scroll){ctx.data_mut(|d|d.insert_temp(scroll_key(),scroll));}
pub fn scroll(ctx:&egui::Context)->Scroll{ctx.data(|d|d.get_temp::<Scroll>(scroll_key())).unwrap_or_default()}

/// The page's wheel glide (web `smoothScroll.ts`): each wheel step moves a target, and the offset follows it at
/// 8/s, so a 100-point notch settles in about 0.66 s. Scrollbar, keyboard and programmatic scrolling stay instant:
/// an offset more than 2 points from the one the glide last wrote ends the glide.
#[derive(Clone,Copy,Debug,Default)]
pub struct WheelGlide{target:Option<f32>,written:f32}
impl WheelGlide{
    const EASE:f32=8.0;
    /// `present` is the offset shown this frame, `step` the wheel points left over by nested areas (positive moves
    /// down the page). Returns the offset to show next frame, or `None` when there is no glide.
    pub fn update(&mut self,present:f32,max:f32,step:f32,dt:f32)->Option<f32>{
        if self.target.is_some()&&(present-self.written).abs()>2.0{self.target=None;}
        if step!=0.0{self.target=Some((self.target.unwrap_or(present)+step).clamp(0.0,max.max(0.0)));}
        let target=self.target?;
        let mut next=present+(target-present)*(1.0-(-Self::EASE*dt).exp());
        if (target-next).abs()<0.5{next=target;self.target=None;}
        self.written=next;
        Some(next)
    }
    pub fn stop(&mut self){self.target=None;}
    /// [`Self::update`] for a page drawn on whole physical pixels: returns the offset rounded to the pixel grid, while the
    /// glide itself keeps its exact position. (Fed back the rounded offset, the glide would stall: near the target a
    /// frame's step is under half a pixel, so it rounds back to where it was, short of the target and never settling.)
    pub fn update_snapped(&mut self,present:f32,max:f32,step:f32,dt:f32,ppp:f32)->Option<f32>{
        let snap=|v:f32|(v*ppp).round()/ppp;
        let base=if self.target.is_some()&&(present-snap(self.written)).abs()<1e-3{self.written}else{present};
        self.update(base,max,step,dt).map(snap)
    }
}

/// Scroll-linked heading drift (web `heading-drift`): 0 at the top, 1 after scrolling 70 % of the viewport.
pub fn drift(ctx:&egui::Context)->f32{let s=scroll(ctx);(s.offset/(0.7*s.viewport.height().max(1.0))).clamp(0.0,1.0)}

/// Starts a new page visit: content already in view now appears with the page; content further down reveals
/// itself when it first scrolls into view.
pub fn new_visit(ctx:&egui::Context){
    let now=ctx.input(|i|i.time);
    ctx.data_mut(|d|d.insert_temp(reveal_key(),RevealBook{entered:now,..Default::default()}));
}

/// Scroll reveal: content first laid out below 93 % of the viewport waits hidden, then fades in over 0.25 s and rises
/// 12 points (scale .99 to 1) over 0.3 s once it crosses that line; items triggering together stagger by 30 ms (at
/// most four steps). It runs on every page scrolled, so it stays short and small. Content in view when the page opens
/// shows at once. Without `moves` (power saver) it only fades; without `motion` it shows at once.
pub fn reveal<R>(ui:&mut Ui,motion:bool,moves:bool,add:impl FnOnce(&mut Ui)->R)->R{
    if !motion{return ui.scope(add).inner;}
    let id=ui.next_auto_id().with("reveal");
    let ctx=ui.ctx().clone();
    let (now,frame)=(ui.input(|i|i.time),ctx.cumulative_frame_nr());
    let view=ui.clip_rect();let top=ui.cursor().top();
    let line=view.top()+0.93*view.height();
    let at_end={let s=scroll(&ctx);s.max>0.0&&s.offset>=s.max-2.0};
    let start=ctx.data_mut(|d|{
        let book=d.get_temp_mut_or_default::<RevealBook>(reveal_key());
        if let Some(start)=book.seen.get(&id){return Some(*start);}
        if now-book.entered<0.35&&top<line{book.seen.insert(id,f64::NEG_INFINITY);return Some(f64::NEG_INFINITY);}
        if top<line||at_end{
            if book.batch_frame!=frame{book.batch_frame=frame;book.batch=0;}
            let start=now+(tokens::STAGGER*book.batch.min(4) as f32) as f64;book.batch+=1;
            book.seen.insert(id,start);Some(start)
        }else{None}
    });
    let elapsed=start.map_or(0.0,|s|(now-s).max(0.0)) as f32;
    let span=if moves{tokens::REVEAL_RISE}else{tokens::REVEAL_FADE};
    if start.is_some_and(|s|s==f64::NEG_INFINITY)||elapsed>=span{return ui.scope(add).inner;}
    // Only a reveal under way needs the next frame. One still waiting below the fold is re-checked whenever a frame
    // runs anyway: it can only start after a scroll or a layout change, and both repaint. (Asking for a repaint while
    // waiting kept the window drawing at the full refresh rate on every page with unrevealed content.)
    if start.is_some(){ctx.request_repaint();}
    let (o,m)=if start.is_some(){(ease_ui(elapsed/tokens::REVEAL_FADE),ease_ui(elapsed/tokens::REVEAL_RISE))}else{(0.0,0.0)};
    if !moves{return shifted(ui,o,Vec2::ZERO,add);}
    shifted_scaled(ui,o,Vec2::new(0.0,tokens::REVEAL_LIFT*(1.0-m)),0.99+0.01*m,add)
}

/// Like [`shifted_scaled`], but scaling about `pivot` (the visible viewport's centre for a page taller than the
/// window, so its visible top does not drift by a page-length-dependent amount).
pub fn shifted_scaled_about<R>(ui:&mut Ui,pivot:Pos2,opacity:f32,offset:Vec2,scale:f32,add:impl FnOnce(&mut Ui)->R)->R{
    let layer=ui.layer_id();
    let start=ui.ctx().graphics(|g|g.get(layer).map_or(0,|l|l.next_idx().0));
    let inner=ui.scope(|ui|{ui.multiply_opacity(opacity.clamp(0.0,1.0));add(ui)});
    let transform=shift_scale_transform(pivot,offset,scale,ui.ctx().pixels_per_point());
    if transform!=TSTransform::IDENTITY{move_after_rounding(ui,layer,start,transform);}
    inner.inner
}

/// The eight directions of a diffusion ring (unit vectors at 45-degree steps).
const RING:[Vec2;8]={const D:f32=std::f32::consts::FRAC_1_SQRT_2;
    [Vec2::new(1.0,0.0),Vec2::new(D,D),Vec2::new(0.0,1.0),Vec2::new(-D,D),Vec2::new(-1.0,0.0),Vec2::new(-D,-D),Vec2::new(0.0,-1.0),Vec2::new(D,-D)]};

/// The per-copy alpha that makes `n` overlapping copies cover `opacity` where they all overlap (alpha blending
/// stacks as 1 − (1 − a)ⁿ).
pub fn tap_alpha(opacity:f32,n:usize)->f32{1.0-(1.0-opacity.clamp(0.0,1.0)).powf(1.0/n.max(1) as f32)}

/// Fades `shape` to `alpha` of itself without cloning text galleys (text carries its own opacity factor).
fn fade_shape(shape:&mut Shape,alpha:f32){
    match shape{
        Shape::Text(text)=>text.opacity_factor*=alpha,
        Shape::Vec(shapes)=>for s in shapes{fade_shape(s,alpha);},
        Shape::Noop=>{},
        _=>egui::epaint::shape_transform::adjust_colors(shape,move|c|if *c!=Color32::PLACEHOLDER{*c=c.gamma_multiply(alpha);}),
    }
}

/// Fade + diffuse in place (an exit that dissolves where it is, with no movement and so no motion blur): `shapes` at
/// `opacity`, drawn as one copy in place plus eight on a ring `radius` points out, so their edges soften into the
/// page as they fade. Nothing moves: the copies spread symmetrically about where the content was.
pub fn diffused(shapes:&[egui::epaint::ClippedShape],radius:f32,opacity:f32)->Vec<egui::epaint::ClippedShape>{
    let opacity=opacity.clamp(0.0,1.0);
    if opacity<=0.0{return Vec::new();}
    let mut offsets=[Vec2::ZERO;1+RING.len()];
    let n=if radius<0.25{1}else{for (o,d) in offsets[1..].iter_mut().zip(RING){*o=d*radius;}offsets.len()};
    let alpha=tap_alpha(opacity,n);
    let mut out=Vec::with_capacity(shapes.len()*n);
    for offset in &offsets[..n]{
        // The offset rides on the copy's after-tessellation transform (applied before the shape's own): no shape is
        // rewritten (translating text would deep-copy its galley) and the ring stays sub-pixel smooth as it grows.
        let shift=TSTransform::from_translation(*offset);
        for clipped in shapes{
            let mut shape=clipped.shape.clone();
            if alpha<1.0{fade_shape(&mut shape,alpha);}
            out.push(egui::epaint::ClippedShape{clip_rect:clipped.clip_rect.expand(radius),shape,transform_after_tessellation:clipped.transform_after_tessellation*shift});
        }
    }
    out
}

/// Replaces what was painted on `layer` since shape `start` by its fade + diffuse ([`diffused`]): the exit of the boot
/// column and of the exit dialog.
pub fn diffuse_since(ctx:&egui::Context,layer:egui::LayerId,start:usize,radius:f32,opacity:f32){
    ctx.graphics_mut(|g|{
        let list=g.entry(layer);let end=list.next_idx().0;
        if end<=start{return;}
        let shapes:Vec<egui::epaint::ClippedShape>=list.all_entries().skip(start).take(end-start).cloned().collect();
        for i in start..end{list.reset_shape(ShapeIdx(i));}
        for s in diffused(&shapes,radius,opacity){push(list,s);}
    });
}

/// The index the next shape painted on `layer` will get (where a later [`diffuse_since`] or transform starts).
pub fn next_shape(ctx:&egui::Context,layer:egui::LayerId)->usize{ctx.graphics(|g|g.get(layer).map_or(0,|l|l.next_idx().0))}

/// Everything painted on `layer` so far this frame: a popover's last open frame, kept so it can leave in place.
pub fn snapshot(ctx:&egui::Context,layer:egui::LayerId)->Vec<egui::epaint::ClippedShape>{
    ctx.graphics(|g|g.get(layer).map(|l|l.all_entries().cloned().collect()).unwrap_or_default())
}

/// Paints `shapes` on `layer` at `opacity`, diffused over `radius` points: a popover fading out in place.
pub fn replay(ctx:&egui::Context,layer:egui::LayerId,shapes:&[egui::epaint::ClippedShape],radius:f32,opacity:f32){
    let copies=diffused(shapes,radius,opacity);
    if copies.is_empty(){return;}
    ctx.graphics_mut(|g|{let list=g.entry(layer);for c in copies{push(list,c);}});
}

/// Adds a whole [`ClippedShape`], keeping its after-tessellation transform (`PaintList::add` takes only the clip and
/// the shape).
fn push(list:&mut egui::layers::PaintList,shape:egui::epaint::ClippedShape){
    let idx=list.add(shape.clip_rect,Shape::Noop);
    list.mutate_shape(idx,|slot|*slot=shape);
}

/// Scales what was painted on `layer` since `start` by `scale` about `origin`, after tessellation (a pop-in).
pub fn scale_since(ctx:&egui::Context,layer:egui::LayerId,start:usize,origin:Pos2,scale:f32){
    if scale==1.0{return;}
    let c=origin.to_vec2();
    let transform=TSTransform::from_translation(c)*TSTransform::from_scaling(scale)*TSTransform::from_translation(-c);
    ctx.graphics_mut(|g|{let list=g.entry(layer);let end=list.next_idx();list.transform_after_rounding_range(ShapeIdx(start),end,transform);});
}

/// Like [`shifted`], also scaling the content about its centre. At rest (no offset, scale 1) nothing is transformed,
/// so the page and its headings, which pass through here every frame, cost nothing extra once their motion ends and
/// end exactly as they are laid out.
pub fn shifted_scaled<R>(ui:&mut Ui,opacity:f32,offset:Vec2,scale:f32,add:impl FnOnce(&mut Ui)->R)->R{
    let layer=ui.layer_id();
    let start=ui.ctx().graphics(|g|g.get(layer).map_or(0,|l|l.next_idx().0));
    let inner=ui.scope(|ui|{ui.multiply_opacity(opacity.clamp(0.0,1.0));add(ui)});
    let transform=shift_scale_transform(inner.response.rect.center(),offset,scale,ui.ctx().pixels_per_point());
    if transform!=TSTransform::IDENTITY{move_after_rounding(ui,layer,start,transform);}
    inner.inner
}

#[cfg(test)]mod tests{
    use super::*;
    /// Nine copies at `tap_alpha` stack back to the requested opacity where they all overlap, and full opacity needs
    /// no fading at all.
    #[test]fn diffusion_copies_stack_to_the_requested_opacity(){
        for n in [1usize,9]{for o in [0.0f32,0.1,0.5,0.9,1.0]{
            let a=tap_alpha(o,n);
            assert!((1.0-(1.0-a).powi(n as i32)-o).abs()<1e-5,"{n} copies at {o}");
        }}
        assert_eq!(tap_alpha(1.0,9),1.0);
    }
    /// A diffused exit never moves: the copies sit symmetrically about the original (their mean offset is zero), keep
    /// its transform (the ring offset is applied before it, in the shape's own space), leave the shape itself
    /// untouched, and an exit at zero opacity paints nothing.
    #[test]fn diffused_copies_spread_symmetrically_in_place(){
        let rect=Rect::from_min_size(Pos2::new(10.0,20.0),Vec2::splat(30.0));
        let transform=TSTransform::from_scaling(0.98);
        let original=egui::epaint::ClippedShape{clip_rect:rect,shape:Shape::rect_filled(rect,0.0,Color32::WHITE),transform_after_tessellation:transform};
        let copies=diffused(std::slice::from_ref(&original),3.0,0.6);
        assert_eq!(copies.len(),9);
        let shown=|c:&egui::epaint::ClippedShape|(c.transform_after_tessellation*c.shape.visual_bounding_rect().center()).to_vec2();
        let mean=copies.iter().map(shown).fold(Vec2::ZERO,|a,b|a+b)/9.0;
        assert!((mean-(transform*rect.center()).to_vec2()).length()<1e-4,"mean centre {mean:?}");
        assert!(copies.iter().all(|c|c.transform_after_tessellation.scaling==transform.scaling&&c.clip_rect==rect.expand(3.0)));
        assert!(copies.iter().all(|c|c.shape.visual_bounding_rect()==rect),"the shapes themselves are not moved");
        // Eight ring copies, each 3 points out in the shape's space.
        assert_eq!(copies.iter().filter(|c|(((c.transform_after_tessellation.translation-transform.translation)/0.98).length()-3.0).abs()<1e-4).count(),8);
        assert!(diffused(std::slice::from_ref(&original),3.0,0.0).is_empty());
        assert_eq!(diffused(std::slice::from_ref(&original),0.0,1.0).len(),1);
    }
    /// A critically damped spring reaches its target without overshoot and settles in about its response time.
    #[test]fn critical_springs_settle_without_overshoot(){
        let (k,c)=critical(0.2);
        let mut s=Spring::new(0.0);s.target=1.0;
        let (mut t,mut peak)=(0.0f32,0.0f32);
        let mut at_response=0.0;
        while s.step_to(1.0/60.0,k,c,1e-3){
            t+=1.0/60.0;peak=peak.max(s.value);
            if at_response==0.0&&t>=0.2*1.06{at_response=s.value;}
            assert!(t<1.0,"still moving after 1 s");
        }
        assert!(peak<=1.0+1e-3,"overshoot to {peak}");
        // Within 2 % at 1.06 x the response (the exact solution is within 1 %; the sub-stepped integration lags slightly).
        assert!(at_response>0.98,"only {at_response} of the way at 1.06 x the response");
        assert_eq!((s.value,s.velocity),(1.0,0.0));
    }
    /// A frame captured over the tint gives back the content painted on it: opaque content unchanged, translucent
    /// content with its own colour and alpha, bare tint transparent.
    #[test]fn remove_tint_recovers_what_was_painted_over_it(){
        let tint=Color32::from_rgba_unmultiplied(10,12,17,179);
        let glass=Color32::from_rgba_unmultiplied(28,32,44,107);
        let captured=[Color32::from_rgb(200,40,90),tint,tint.blend(glass)];
        let mut image=egui::ColorImage::new([3,1],captured.to_vec());
        remove_tint(&mut image,tint);
        assert_eq!(image.pixels()[0],Color32::from_rgb(200,40,90),"opaque content stays");
        assert_eq!(image.pixels()[1],Color32::TRANSPARENT,"bare tint goes");
        let back=image.pixels()[2];
        assert!((back.a() as i32-glass.a() as i32).abs()<=2,"alpha {} vs {}",back.a(),glass.a());
        for (x,y) in [(back.r(),glass.r()),(back.g(),glass.g()),(back.b(),glass.b())]{assert!((x as i32-y as i32).abs()<=2,"{back:?} vs {glass:?}");}
        // Painting the recovered pixel over the tint again gives the capture back.
        assert!(tint.blend(back).to_array().iter().zip(captured[2].to_array()).all(|(a,b)|(*a as i32-b as i32).abs()<=2));
    }
    /// The fast table-driven removal agrees with the exact formula, within one level, at every alpha.
    #[test]fn remove_tint_matches_the_exact_formula(){
        for tint in [Color32::from_rgba_unmultiplied(10,12,17,204),Color32::from_rgba_unmultiplied(236,238,244,199)]{
            let ta=tint.a() as f32/255.0;
            let mut captured=Vec::new();
            for a in 0..=255u8{for v in [0u8,37,128,201,255]{let v=v.min(a);captured.push(Color32::from_rgba_premultiplied(v,v/2,a,a));}}
            let mut image=egui::ColorImage::new([captured.len(),1],captured.clone());
            remove_tint(&mut image,tint);
            for (got,px) in image.pixels().iter().zip(&captured){
                let a=px.a() as f32/255.0;
                let c=((a-ta)/(1.0-ta)).clamp(0.0,1.0);
                if c<=0.002{assert_eq!(*got,Color32::TRANSPARENT,"{px:?}");continue;}
                let exact=|v:u8,t:u8|(v as f32-(1.0-c)*t as f32).round().clamp(0.0,c*255.0);
                let want=[exact(px.r(),tint.r()),exact(px.g(),tint.g()),exact(px.b(),tint.b()),(c*255.0).round()];
                for (g,w) in got.to_array().iter().zip(want){assert!((*g as f32-w).abs()<=1.0,"{px:?} -> {got:?}, want {want:?}");}
            }
        }
    }
    fn tabs()->Vec<Rect>{
        let mut x=0.0;[60.0,110.0,100.0,70.0,50.0].iter().map(|w|{let r=Rect::from_min_size(Pos2::new(x,0.0),Vec2::new(*w,44.0));x+=w+2.0;r}).collect()
    }
    /// Dragging the lens (LiquidNav.tsx `follow`): over a tab it is that tab; between two it blends their widths, so it
    /// glides under the pointer; past either end it rubber-bands instead of leaving the tray.
    #[test]fn a_dragged_lens_follows_blends_and_rubber_bands(){
        let s=tabs();
        let on=lens_follow(&s,s[1].center().x);assert!((on.width()-s[1].width()).abs()<1e-3&&(on.center().x-s[1].center().x).abs()<1e-3);
        let half=(s[1].center().x+s[2].center().x)/2.0;let between=lens_follow(&s,half);
        assert!((between.width()-(s[1].width()+s[2].width())/2.0).abs()<1e-3&&(between.center().x-half).abs()<1e-3,"{between:?}");
        let past=lens_follow(&s,s[4].center().x+200.0);
        assert!(past.center().x>s[4].center().x&&past.center().x<s[4].center().x+40.0,"rubber band: {past:?}");
        let before=lens_follow(&s,s[0].center().x-200.0);assert!(before.center().x<s[0].center().x&&before.center().x>s[0].center().x-40.0);
    }
    /// A slow release lands on the nearest tab; a flick carries the lens on (Apple's projection, about 0.1 s of travel).
    #[test]fn a_released_lens_lands_where_its_momentum_points(){
        let s=tabs();
        assert_eq!(throw_target(&s,s[1].center().x+20.0,0.0),1);
        assert_eq!(throw_target(&s,s[1].center().x+20.0,1200.0),2,"a flick right moves on a tab");
        assert_eq!(throw_target(&s,s[1].center().x,-1500.0),0);
        assert_eq!(throw_target(&s,s[4].center().x,5000.0),4,"never past the last tab");
    }
    /// A thrown lens leaves at the release speed (moving the right way at once) and still settles on the tab with its
    /// swing capped.
    #[test]fn a_thrown_glide_keeps_its_speed_and_settles(){
        let (from,to)=(Rect::from_min_size(Pos2::new(100.0,0.0),Vec2::new(80.0,44.0)),Rect::from_min_size(Pos2::new(300.0,0.0),Vec2::new(80.0,44.0)));
        let mut g=Glide::thrown(from,to,false,900.0);
        g.step(1.0/120.0);assert!(g.rect().center().x>from.center().x+4.0,"leaves at speed: {:?}",g.rect());
        let mut top=0.0f32;for _ in 0..600{g.step(1.0/120.0);top=top.max(g.rect().center().x);}
        assert!(g.done()&&(g.rect().center().x-to.center().x).abs()<0.5);
        assert!(top<=to.center().x+24.0+1.0,"swing {top}");
    }
    #[test]fn smoothstep_is_flat_at_both_ends(){
        assert_eq!((smoothstep(-1.0),smoothstep(0.0),smoothstep(1.0),smoothstep(2.0)),(0.0,0.0,1.0,1.0));
        assert!((smoothstep(0.5)-0.5).abs()<1e-6&&smoothstep(0.05)<0.05&&smoothstep(0.95)>0.95);
    }
    #[test]fn bezier_endpoints_and_monotonic(){
        assert!(ease_soft(0.0).abs()<1e-4&&(ease_soft(1.0)-1.0).abs()<1e-4);
        let mut last=0.0;for i in 1..=20{let v=ease_ui(i as f32/20.0);assert!(v>=last-1e-4);last=v;}
        // Linear curve stays linear.
        assert!((bezier(0.0,0.0,1.0,1.0,0.37)-0.37).abs()<1e-3);
    }
    #[test]fn spring_settles_on_target(){
        let mut s=Spring::new(0.0);s.target=100.0;
        for _ in 0..240{s.step_to(1.0/60.0,420.0,38.0,0.05);}
        assert_eq!(s.value,100.0);
    }
    #[test]fn wheel_glide_eases_to_target_and_stops(){
        let mut g=WheelGlide::default();
        // One notch (100 points) from the top: the first frame moves 1-exp(-8/60) of the way.
        let first=g.update(0.0,1000.0,100.0,1.0/60.0).expect("a glide starts");
        assert!((first-100.0*(1.0-(-8.0f32/60.0).exp())).abs()<1e-3,"{first}");
        let (mut at,mut frames)=(first,1);
        while let Some(next)=g.update(at,1000.0,0.0,1.0/60.0){at=next;frames+=1;assert!(frames<200,"never settles");}
        assert_eq!(at,100.0,"ends exactly on the target");
        assert!((35..=45).contains(&frames),"100 points settle in about 0.66 s, took {frames} frames");
    }
    #[test]fn wheel_glide_accumulates_and_clamps(){
        let mut g=WheelGlide::default();
        let a=g.update(50.0,120.0,100.0,1.0/60.0).unwrap();
        // A second notch extends the same target (50+100+100), clamped to the end of the page.
        let mut at=g.update(a,120.0,100.0,1.0/60.0).unwrap();
        while let Some(next)=g.update(at,120.0,0.0,1.0/60.0){at=next;}
        assert_eq!(at,120.0);
        // Up past the top clamps at 0.
        let mut at=g.update(at,120.0,-500.0,1.0/60.0).unwrap();
        while let Some(next)=g.update(at,120.0,0.0,1.0/60.0){at=next;}
        assert_eq!(at,0.0);
    }
    #[test]fn wheel_glide_yields_to_other_scrolling(){
        let mut g=WheelGlide::default();
        let a=g.update(0.0,1000.0,300.0,1.0/60.0).unwrap();
        // The scrollbar or keyboard moved the page more than 2 points away from what the glide wrote: stop.
        assert_eq!(g.update(a+40.0,1000.0,0.0,1.0/60.0),None);
        // Nothing to do without a wheel step.
        assert_eq!(WheelGlide::default().update(10.0,1000.0,0.0,1.0/60.0),None);
    }
    #[test]fn snapped_wheel_glide_settles_on_the_target_in_whole_pixels(){
        // At 144 Hz a frame's step near the target is a fraction of a pixel; fed back rounded offsets, the glide used
        // to stall about 9 pixels short and repaint forever.
        for ppp in [1.0f32,1.25,1.5,2.0]{
            let mut g=WheelGlide::default();
            let (mut at,mut frames,mut step)=(0.0f32,0,100.0f32);
            while let Some(next)=g.update_snapped(at,1000.0,std::mem::take(&mut step),1.0/144.0,ppp){
                assert!((next*ppp-(next*ppp).round()).abs()<1e-3,"{next} is off the pixel grid at {ppp}");
                assert!(next>=at,"the glide went back from {at} to {next}");
                at=next;frames+=1;assert!(frames<400,"never settles at {ppp} (stuck at {at})");
            }
            assert_eq!(at,(100.0*ppp).round()/ppp,"ends on the target at {ppp}");
            assert!((80..=110).contains(&frames),"100 points settle in about 0.66 s, took {frames} frames at {ppp}");
        }
        // Moved by the scrollbar (more than 2 points away from what it wrote), it still yields.
        let mut g=WheelGlide::default();
        let a=g.update_snapped(0.0,1000.0,300.0,1.0/144.0,1.0).unwrap();
        assert_eq!(g.update_snapped(a+40.0,1000.0,0.0,1.0/144.0,1.0),None);
    }
    #[test]fn moves_rest_on_whole_pixels_and_the_rest_state_is_the_identity(){
        let c=Pos2::new(300.0,200.0);
        assert_eq!(shift_scale_transform(c,Vec2::ZERO,1.0,1.25),TSTransform::IDENTITY);
        assert_eq!(shift_scale_transform(c,Vec2::new(0.3,-4.6),1.0,1.0),TSTransform::from_translation(Vec2::new(0.0,-5.0)));
        // 1.25 pixels per point: a pixel is 0.8 points.
        let t=shift_scale_transform(c,Vec2::new(0.5,-5.0),1.0,1.25);
        assert!((t.translation-Vec2::new(0.8,-4.8)).length()<1e-5,"{:?}",t.translation);
        // With a scale the centre only moves by the offset (the page condensing in about its centre).
        let t=shift_scale_transform(c,Vec2::new(10.0,0.0),1.02,1.0);
        assert!(((t*c)-(c+Vec2::new(10.0,0.0))).length()<1e-3);
    }
    /// One frame of a bare context at `time`; returns how soon it asked to be drawn again.
    fn frame(ctx:&egui::Context,time:f64,add:impl FnMut(&mut Ui))->std::time::Duration{
        let raw=egui::RawInput{time:Some(time),screen_rect:Some(Rect::from_min_size(Pos2::ZERO,Vec2::new(800.0,600.0))),..Default::default()};
        let out=ctx.run_ui(raw,add);
        let delay=out.viewport_output.get(&egui::ViewportId::ROOT).map_or(std::time::Duration::MAX,|v|v.repaint_delay);
        out.drop_without_applying_deltas();
        delay
    }
    #[test]fn reveals_waiting_below_the_fold_let_the_window_rest(){
        let ctx=egui::Context::default();
        let below=|ui:&mut Ui|{ui.add_space(2000.0);reveal(ui,true,true,|ui|{ui.label("below the fold");});};
        frame(&ctx,0.0,|_|{});new_visit(&ctx);
        let mut delay=std::time::Duration::ZERO;
        for k in 1..6{delay=frame(&ctx,1.0+k as f64*0.1,below);}
        assert!(delay>std::time::Duration::from_secs(1),"a waiting reveal asked to be redrawn after {delay:?}");
        // One that has started animating keeps the frames coming until it ends.
        let ctx=egui::Context::default();
        let near=|ui:&mut Ui|{reveal(ui,true,true,|ui|{ui.label("in view");});};
        frame(&ctx,0.0,|_|{});new_visit(&ctx);
        assert_eq!(frame(&ctx,1.0,near),std::time::Duration::ZERO,"a reveal under way must ask for the next frame");
        for k in 1..20{frame(&ctx,1.0+k as f64*0.1,near);}
        assert!(frame(&ctx,3.5,near)>std::time::Duration::from_secs(1),"a finished reveal must let the window rest");
    }
    #[test]fn the_wave_edge_fades_over_one_pixel(){
        let ctx=egui::Context::default();
        let texture=ctx.load_texture("t",egui::ColorImage::filled([4,4],Color32::WHITE),egui::TextureOptions::LINEAR);
        let rect=Rect::from_min_size(Pos2::ZERO,Vec2::new(800.0,600.0));let c=Pos2::new(400.0,300.0);
        let Shape::Mesh(mesh)=texture_outside_circle(&texture,rect,c,100.0) else{panic!("one mesh")};
        for v in &mesh.vertices{
            let d=(v.pos-c).length();
            if d<99.4{assert_eq!(v.color.a(),0,"inside the circle at {d}");}
            if d>100.6{assert_eq!(v.color.a(),255,"outside the circle at {d}");}
        }
        assert!(mesh.vertices.iter().any(|v|v.color.a()==0)&&mesh.vertices.iter().any(|v|((v.pos-c).length()-100.5).abs()<0.01));
    }
    #[test]fn a_blur_pyramid_halves_its_crop_and_averages_blocks(){
        // A 10×8 screenshot at 2 pixels per point; the crop (1,1)-(4,4) points is pixels (2,2)-(8,8).
        let pixels=(0..80).map(|i|Color32::from_gray((i%10*20+i/10) as u8)).collect();
        let image=egui::ColorImage::new([10,8],pixels);
        let crop=Rect::from_min_max(Pos2::new(1.0,1.0),Pos2::new(4.0,4.0));
        let p=blur_pyramid(&image,crop,2.0,5);
        assert_eq!(p.rect,crop);
        let sizes:Vec<[usize;2]>=p.levels.iter().map(|l|[l.0.width(),l.0.height()]).collect();
        assert_eq!(sizes,vec![[6,6],[3,3],[2,2],[1,1]],"halvings stop at one pixel");
        assert_eq!(p.levels[0].0[(0,0)],image[(2,2)],"level 0 is the crop itself");
        // The first block of level 1 averages crop pixels (0..2, 0..2) = image (2..4, 2..4).
        let avg=[(2,2),(3,2),(2,3),(3,3)].iter().map(|&xy|image[xy].r() as u32).sum::<u32>() as f32/4.0;
        assert!((p.levels[1].0[(0,0)].r() as f32-avg).abs()<=0.5);
        // 3 pixels halve to 2, which cover 4: the region ends three quarters of the way along.
        assert_eq!(p.levels[2].1,Vec2::new(0.75,0.75));
        assert_eq!(p.levels[1].1,Vec2::new(1.0,1.0));
    }
    #[test]fn a_flat_image_stays_flat_down_the_pyramid(){
        let image=egui::ColorImage::filled([33,17],Color32::from_rgb(40,90,200));
        let p=blur_pyramid(&image,Rect::from_min_size(Pos2::ZERO,Vec2::new(33.0,17.0)),1.0,5);
        assert_eq!(p.levels.len(),6);
        for (level,_) in &p.levels{assert!(level.pixels().iter().all(|&c|c==Color32::from_rgb(40,90,200)),"edges must not darken");}
    }
    #[test]fn blur_levels_follow_sigma_continuously(){
        assert_eq!(blur_levels(0.0,5),(0,1,0.0));
        assert_eq!(blur_levels(0.5,5),(0,1,0.0),"half a pixel is still sharp");
        assert_eq!(blur_levels(1.0,5),(1,2,0.0));
        assert_eq!(blur_levels(6.0,5).0,3,"σ 6 sits between 1/8 and 1/16");
        assert_eq!(blur_levels(64.0,5),(5,5,0.0),"beyond the last level it stays there");
        // The mix moves without jumps as σ grows.
        let mut last=0.0;
        for k in 0..=2000{
            let (lo,hi,f)=blur_levels(k as f32*0.01,5);
            let level=lo as f32+(hi-lo) as f32*f;
            assert!(level>=last-1e-4&&level-last<0.05,"σ {} jumped from level {last} to {level}",k as f32*0.01);
            last=level;
        }
    }
    #[test]fn blur_alphas_composite_to_the_intended_mix(){
        for &(o,f) in &[(1.0,0.0),(1.0,0.5),(1.0,1.0),(0.6,0.3),(0.2,0.9),(0.0,0.4)]{
            let (lower,upper)=blur_alphas(o,f);
            // Lower level value 1, upper 0, background 0.5: blended "over" in order.
            let after_lower=lower*1.0+(1.0-lower)*0.5;
            let result=upper*0.0+(1.0-upper)*after_lower;
            let want=o*((1.0-f)*1.0+f*0.0)+(1.0-o)*0.5;
            assert!((result-want).abs()<1e-5,"opacity {o}, share {f}: {result} vs {want}");
        }
    }
    /// The boot ring glides between step values instead of jumping, arrives, never overshoots or goes back, and looks
    /// the same at 60 and 144 frames a second.
    #[test]fn progress_eases_toward_its_target(){
        let run=|hz:f32,seconds:f32,target:f32|{let dt=1.0/hz;let mut v=0.1;let mut last=v;
            for _ in 0..(seconds*hz).round() as usize{v=ease_toward(v,target,dt);assert!(v>=last&&v<=target);last=v;}v};
        let first_frame=ease_toward(0.1,0.3,1.0/144.0);
        assert!(first_frame>0.1&&first_frame<0.12,"no jump: {first_frame}");
        assert!((run(144.0,0.28,0.3)-run(60.0,0.28,0.3)).abs()<0.005,"frame-rate independent");
        assert!(run(144.0,0.28,0.3)>0.24,"most of a step within one step's time");
        assert_eq!(run(144.0,3.0,1.0),1.0,"it arrives");
        assert_eq!(ease_toward(0.6,0.4,0.016),0.6,"never backwards");
    }
    #[test]fn gradient_samples_between_stops(){
        let c=sample(&[(0.0,Color32::BLACK),(1.0,Color32::WHITE)],0.5);
        assert!((c.r() as i32-128).abs()<=1);
    }
    /// The mesh, blended as the GPU blends it (linearly inside each triangle), shows the CSS gradient everywhere inside
    /// the shape: the primary button's 22 % stop and a sheen that ends part-way across. (Whole-pixel rects, so the
    /// pixel snap leaves them where they are.)
    #[test]fn gradient_mesh_keeps_every_stop(){
        let primary=[(0.0,Color32::from_rgb(0x69,0x6f,0xdb)),(0.22,Color32::from_rgb(0x4c,0x54,0xd4)),(1.0,Color32::from_rgb(0x41,0x45,0xb3))];
        let sheen=[(0.0,Color32::from_white_alpha(102)),(0.42,Color32::TRANSPARENT)];
        let cases:[(Rect,f32,f32,&[(f32,Color32)]);3]=[
            (Rect::from_min_size(Pos2::new(77.0,628.0),Vec2::new(521.0,48.0)),6.0,135.0,&primary),
            (Rect::from_min_size(Pos2::new(48.0,297.0),Vec2::new(578.0,499.0)),10.0,150.0,&sheen),
            (Rect::from_min_size(Pos2::new(0.0,0.0),Vec2::new(300.0,200.0)),0.0,105.0,&[(0.4,Color32::TRANSPARENT),(0.5,Color32::WHITE),(0.6,Color32::TRANSPARENT)]),
        ];
        for (rect,radius,angle,stops) in cases{
            let Shape::Mesh(mesh)=gradient_rect(rect,radius,angle,stops) else{panic!("a mesh")};
            let a=angle.to_radians();let dir=Vec2::new(a.sin(),-a.cos());
            let half=(rect.width()*dir.x.abs()+rect.height()*dir.y.abs())*0.5;
            let inside=rect.shrink(radius.max(2.0));
            for i in 0..=24{for j in 0..=12{
                let p=Pos2::new(inside.left()+inside.width()*i as f32/24.0,inside.top()+inside.height()*j as f32/12.0);
                let want=sample(stops,((p-rect.center()).dot(dir)/half)*0.5+0.5);
                // Blend inside the first triangle that holds the point (barycentric weights).
                let got=mesh.indices.chunks_exact(3).find_map(|t|{
                    let [v0,v1,v2]=[t[0],t[1],t[2]].map(|i|mesh.vertices[i as usize]);
                    let (e1,e2,e)=(v1.pos-v0.pos,v2.pos-v0.pos,p-v0.pos);
                    let d=e1.x*e2.y-e1.y*e2.x;
                    if d.abs()<1e-6{return None;}
                    let (u,v)=((e.x*e2.y-e.y*e2.x)/d,(e1.x*e.y-e1.y*e.x)/d);
                    (u>=-1e-4&&v>=-1e-4&&u+v<=1.0+1e-4).then(||{
                        let c=|k:usize|v0.color[k] as f32*(1.0-u-v)+v1.color[k] as f32*u+v2.color[k] as f32*v;
                        [c(0),c(1),c(2),c(3)]
                    })
                }).unwrap_or_else(||panic!("no triangle covers {p:?}"));
                for k in 0..4{assert!((got[k]-want[k] as f32).abs()<=1.5,"{angle} deg at {p:?}: mesh {got:?}, CSS {want:?}");}
            }}
        }
    }
}
