//! Window chrome for the frameless window (web `Chrome.tsx`, `LiquidNav.tsx`, `ThemeToggle.tsx`): the title bar with
//! its drawn glyphs and hue-tinted hover pills, resize edges, the floating header (wordmark, glass navigation tray with
//! a springy lens, "Local / CPU", theme button) that frosts into a band once the page scrolls, and the footer.
use crate::{glass::{self,Depth},motion::{self,Glide},screens::{Go,Page},theme::{self,Theme,radius,space}};
use egui::{Color32,CursorIcon,FontId,Id,Order,Pos2,Rect,ResizeDirection,Sense,Shape,Stroke,Ui,Vec2,ViewportCommand,epaint::CubicBezierShape};

pub const TITLE_BAR:f32=36.0;
/// Header box height (24-px padding around the 52-px tray).
pub const HEADER:f32=100.0;
/// The header content tucks up by this much as the page scrolls, then sticks.
pub const TUCK:f32=18.0;
const EDGE:f32=5.0;

/// The order of the navigation tray.
pub const NAV_ORDER:[Page;5]=[Page::Home,Page::Live,Page::Analysis,Page::Settings,Page::Help];

/// The custom title bar across the top of the window.
pub fn title_bar(ui:&mut Ui,t:&Theme){
    let ctx=ui.ctx().clone();
    let rect=ui.max_rect();
    let painter=ui.painter().clone();
    painter.rect_filled(rect,0.0,t.p.glass_strong);
    painter.hline(rect.x_range(),rect.bottom()-0.5,Stroke::new(1.0,t.p.glass_line));
    glass::register(&ctx,rect,false);
    let mut job=egui::text::LayoutJob::default();
    let mut brand=egui::TextFormat::simple(FontId::new(13.0,theme::bold()),t.p.ink);brand.extra_letter_spacing=-0.5;
    job.append("NetSec",0.0,brand.clone());brand.color=t.p.accent;job.append(".",0.0,brand);
    let mut caption=egui::TextFormat::simple(FontId::proportional(9.5),t.p.muted);caption.extra_letter_spacing=1.0;caption.valign=egui::Align::Center;
    job.append("Local security workspace",14.0,caption);
    let galley=painter.layout_job(job);
    painter.galley(Pos2::new(rect.left()+space::L,rect.center().y-galley.size().y*0.5),galley,t.p.ink);
    let maximized=ctx.input(|i|i.viewport().maximized.unwrap_or(false));
    // Flush with the window's right edge: the close pill then sits XS inside the window corner and shares its centre.
    const BUTTON_W:f32=44.0;const BUTTON_GAP:f32=2.0;
    let buttons_left=rect.right()-3.0*BUTTON_W-2.0*BUTTON_GAP;
    // Clicks and drags only: the drag region is not a keyboard stop (Enter there would do nothing).
    let drag=ui.interact(Rect::from_min_max(rect.min,Pos2::new(buttons_left,rect.bottom())),Id::unique("netsec-title-drag"),Sense::CLICK|Sense::DRAG);
    if drag.double_clicked(){ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));}
    else if drag.drag_started_by(egui::PointerButton::Primary){ctx.send_viewport_cmd(ViewportCommand::StartDrag);}
    let controls=[(0,"Minimize window",t.p.wc_min),(1,if maximized{"Restore window"}else{"Maximize window"},t.p.wc_max),(2,"Close NetSec",t.p.wc_close_a)];
    for (i,(kind,tip,hue)) in controls.into_iter().enumerate(){
        let r=Rect::from_min_size(Pos2::new(buttons_left+(BUTTON_W+BUTTON_GAP)*i as f32,rect.top()),Vec2::new(BUTTON_W,rect.height()-1.0));
        // The close button reaches the window's right edge, where the resize band starts: it hands that strip to
        // resizing (cursor and press agree) unless the window is maximized and cannot be resized.
        let hit=if kind==2&&!maximized{r.with_max_x(r.max.x-EDGE)}else{r};
        let response=ui.interact(hit,Id::unique(("netsec-window-button",kind)),Sense::click());
        response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,true,tip));
        // Hover answers within the hover token: the pill and its colours fade in, the pill grows and the glyph moves a
        // little more slowly (GROW); a press shrinks the pill. Each is its own retargetable ease-out. Reduced motion and
        // power saver keep the fades only, and do not run the movement tweens at all.
        let over=if response.hovered(){1.0}else{0.0};let down=response.is_pointer_button_down_on();
        let hover=motion::approach(&ctx,response.id.with("hover"),over,t.tween(motion::tokens::HOVER));
        let tint=motion::approach(&ctx,response.id.with("tint"),over,t.tween(motion::tokens::HOVER));
        let (grow,press,e)=if t.moves(){(
            motion::approach(&ctx,response.id.with("grow"),over,motion::tokens::GROW),
            motion::approach(&ctx,response.id.with("press"),if down{1.0}else{0.0},if down{motion::tokens::PRESS}else{motion::tokens::RELEASE}),
            motion::approach(&ctx,response.id.with("glyph"),over,motion::tokens::GROW),
        )}else{(1.0,0.0,0.0)};
        let mut bg=t.p.bg.blend(t.p.glass_strong);
        if hover>0.0{
            // XS inside the button on every side; at the window corner that makes it concentric with the window.
            let pill=Rect::from_center_size(r.center(),r.shrink(space::XS).size()*(0.82+0.18*grow)*(1.0-0.1*press));
            let corner=radius::nested(radius::WINDOW,space::XS);
            if kind==2{
                // A soft red bloom under the close pill: centred, no offset, so it never reads as a dropped box.
                painter.add(egui::Shadow{offset:[0,0],blur:16,spread:0,color:t.p.wc_close_b.gamma_multiply(0.45*hover)}.as_shape(pill.shrink(space::XS),radius::cr(corner-space::XS)));
                painter.add(motion::gradient_rect(pill,corner,135.0,&[(0.0,t.p.wc_close_a.gamma_multiply(hover)),(1.0,t.p.wc_close_b.gamma_multiply(hover))]));
                bg=motion::mix(bg,motion::mix(t.p.wc_close_a,t.p.wc_close_b,0.5),hover);
            }else{
                painter.rect(pill,radius::cr(corner),hue.gamma_multiply(0.16*hover),Stroke::new(1.0,hue.gamma_multiply(0.28*hover)),egui::StrokeKind::Inside);
            }
            painter.add(glass::rims(pill,corner,Color32::from_white_alpha((90.0*hover) as u8),Color32::TRANSPARENT));
        }
        crate::widgets::focus_ring(ui,t,&response,r.shrink(space::XS),radius::nested(radius::WINDOW,space::XS));
        let ink=if kind==2{motion::mix(t.p.ink.gamma_multiply(0.7),Color32::WHITE,tint)}else{motion::mix(t.p.ink.gamma_multiply(0.7),hue,tint)};
        let glyph=Rect::from_center_size(r.center(),Vec2::splat(17.0));
        match kind{
            0=>minimize_glyph(&painter,glyph.translate(Vec2::new(0.0,1.5*e)),ink),
            1=>arch_glyph(&painter,Rect::from_center_size(glyph.center(),glyph.size()*(1.0+0.1*e)),ink,maximized),
            _=>close_glyph(&painter,glyph,ink,bg,std::f32::consts::FRAC_PI_2*e,1.0+0.05*e),
        }
        if response.clicked(){
            ctx.send_viewport_cmd(match kind{0=>ViewportCommand::Minimized(true),1=>ViewportCommand::Maximized(!maximized),_=>ViewportCommand::Close});
        }
        response.on_hover_text(tip);
    }
}

/// Maps the 20-unit glyph box onto `rect`.
fn unit(rect:Rect)->impl Fn(f32,f32)->Pos2{move|x,y|rect.min+Vec2::new(x,y)*(rect.width()/20.0)}
fn curve(p:&impl Fn(f32,f32)->Pos2,pts:[(f32,f32);4])->Vec<Pos2>{
    CubicBezierShape::from_points_stroke(pts.map(|(x,y)|p(x,y)),false,Color32::TRANSPARENT,Stroke::NONE).flatten(Some(0.1))
}
fn lozenge(p:&impl Fn(f32,f32)->Pos2,x:f32,y:f32,r:f32,color:Color32)->Shape{
    Shape::convex_polygon(vec![p(x,y-r),p(x+r,y),p(x,y+r),p(x-r,y)],color,Stroke::NONE)
}
fn minimize_glyph(painter:&egui::Painter,rect:Rect,color:Color32){
    let p=unit(rect);
    let mut outline=curve(&p,[(3.9,12.0),(7.3,10.3),(12.7,10.3),(16.1,12.0)]);
    outline.extend(curve(&p,[(16.1,12.0),(12.7,13.7),(7.3,13.7),(3.9,12.0)]));
    painter.add(Shape::convex_polygon(outline,color,Stroke::NONE));
    painter.add(lozenge(&p,2.5,12.0,1.2,color));painter.add(lozenge(&p,17.5,12.0,1.2,color));
}
fn arch_glyph(painter:&egui::Painter,rect:Rect,color:Color32,restore:bool){
    let p=unit(rect);let s=Stroke::new(1.35*rect.width()/20.0,color);
    let arch=|x0:f32,x1:f32,top:f32,spring:f32,bottom:f32|->Vec<Pos2>{
        let mid=(x0+x1)*0.5;let w=x1-x0;
        let mut v=vec![p(x0,bottom),p(x0,spring)];
        v.extend(curve(&p,[(x0,spring),(x0,spring-2.8),(x0+w*0.205,spring-4.8),(mid,top)]));
        v.extend(curve(&p,[(mid,top),(x1-w*0.205,spring-4.8),(x1,spring-2.8),(x1,spring)]));
        v.push(p(x1,bottom));v
    };
    if restore{
        painter.add(Shape::line(arch(4.2,11.4,6.3,11.1,17.2),s));painter.line_segment([p(4.2,17.2),p(11.4,17.2)],s);
        painter.add(Shape::line(vec![p(8.2,5.3),p(9.2,4.1),p(10.4,3.3),p(12.0,2.6),p(14.3,3.6),p(15.8,5.5),p(15.8,8.0),p(15.8,14.2),p(13.2,14.2)],s));
        painter.add(lozenge(&p,7.8,10.6,0.95,color));
    }else{
        painter.add(Shape::line(arch(5.6,14.4,3.4,9.4,16.6),s));
        painter.line_segment([p(3.8,16.6),p(16.2,16.6)],s);
        painter.add(lozenge(&p,10.0,8.6,1.05,color));
    }
}
fn close_glyph(painter:&egui::Painter,rect:Rect,color:Color32,bg:Color32,rotation:f32,scale:f32){
    let c=rect.center();
    let base=unit(Rect::from_center_size(c,rect.size()*scale));
    let p=move|x:f32,y:f32|{let q=base(x,y)-c;let (s,k)=rotation.sin_cos();c+Vec2::new(q.x*k-q.y*s,q.x*s+q.y*k)};
    for mirror in [false,true]{
        let m=|x:f32,y:f32|if mirror{p(20.0-x,y)}else{p(x,y)};
        let mut blade=curve(&m,[(3.7,3.2),(7.3,5.1),(9.2,7.4),(11.3,8.9)]);
        blade.extend(curve(&m,[(11.3,8.9),(12.8,10.9),(14.6,13.6),(16.3,16.8)]));
        blade.extend(curve(&m,[(16.3,16.8),(12.7,14.9),(10.8,12.6),(8.7,11.1)]));
        blade.extend(curve(&m,[(8.7,11.1),(7.2,9.1),(5.4,6.4),(3.7,3.2)]));
        painter.add(Shape::convex_polygon(blade,color,Stroke::NONE));
    }
    // The blades stop short of a lozenge gap so the centre jewel stays legible.
    painter.add(lozenge(&p,10.0,10.0,2.9,bg));
    for (x,y,r) in [(2.9,2.5,1.15),(17.1,2.5,1.15),(2.9,17.5,1.15),(17.1,17.5,1.15),(10.0,10.0,1.7)]{painter.add(lozenge(&p,x,y,r,color));}
}

/// Resize from the window edges (the frameless window has no system border to grab).
pub fn resize_edges(ctx:&egui::Context){
    if ctx.input(|i|i.viewport().maximized.unwrap_or(false)||i.viewport().fullscreen.unwrap_or(false)){return;}
    let screen=ctx.content_rect();
    let Some(pos)=ctx.input(|i|i.pointer.hover_pos()) else{return};
    let near=|d:f32|d<EDGE;let corner=|d:f32|d<EDGE*3.0;
    let (l,r,top,b)=(pos.x-screen.left(),screen.right()-pos.x,pos.y-screen.top(),screen.bottom()-pos.y);
    let any=near(l)||near(r)||near(top)||near(b);
    if !any{return;}
    let (direction,cursor)=match (corner(l),corner(r),corner(top),corner(b)){
        (true,_,true,_)=>(ResizeDirection::NorthWest,CursorIcon::ResizeNorthWest),(_,true,true,_)=>(ResizeDirection::NorthEast,CursorIcon::ResizeNorthEast),
        (true,_,_,true)=>(ResizeDirection::SouthWest,CursorIcon::ResizeSouthWest),(_,true,_,true)=>(ResizeDirection::SouthEast,CursorIcon::ResizeSouthEast),
        _ if near(top)=>(ResizeDirection::North,CursorIcon::ResizeNorth),_ if near(b)=>(ResizeDirection::South,CursorIcon::ResizeSouth),
        _ if near(l)=>(ResizeDirection::West,CursorIcon::ResizeWest),_=>(ResizeDirection::East,CursorIcon::ResizeEast),
    };
    ctx.set_cursor_icon(cursor);
    if ctx.input(|i|i.pointer.primary_pressed()){ctx.send_viewport_cmd(ViewportCommand::BeginResize(direction));}
}

/// The navigation lens and theme-icon state; `drag` while the selected tab's lens is dragged, and the speed it was
/// thrown with until the glide to the new page takes it.
#[derive(Default)]
pub struct Nav{glide:Option<Glide>,shown:Option<Page>,icon:Option<IconTween>,drag:Option<NavDrag>,thrown:f32}

/// A press-and-drag of the selected tab's lens (LiquidNav.tsx): where on the lens it was grabbed, its centre now, the
/// pointer's recent `(time, x)` samples (for the release speed), and the speed stretch.
#[derive(Clone,Debug,Default)]
struct NavDrag{grab:f32,centre:f32,samples:Vec<(f64,f32)>,stretch:f32}

/// The theme icon's morph (web `ThemeToggle`): the shape moves over .8 s on the UI ease-out and the rays fade over .5 s `ease`.
/// A flip mid-way restarts both from where they are, as a CSS transition does.
#[derive(Clone,Copy,Debug)]
struct IconTween{from:f32,to:f32,rays_from:f32,started:f64}
impl IconTween{
    const MORPH:f64=0.8;const RAYS:f64=0.5;
    fn at_rest(to:f32)->Self{Self{from:to,to,rays_from:1.0-to,started:f64::NEG_INFINITY}}
    /// 0 = sun, 1 = moon; exactly the target once the morph ends.
    fn moon(&self,now:f64)->f32{
        let p=((now-self.started)/Self::MORPH).clamp(0.0,1.0) as f32;
        if p>=1.0{self.to}else{self.from+(self.to-self.from)*motion::ease_ui(p)}
    }
    fn rays(&self,now:f64)->f32{
        let p=((now-self.started)/Self::RAYS).clamp(0.0,1.0) as f32;
        if p>=1.0{1.0-self.to}else{self.rays_from+((1.0-self.to)-self.rays_from)*motion::css_ease(p)}
    }
    fn retarget(&mut self,to:f32,now:f64){if to!=self.to{*self=Self{from:self.moon(now),to,rays_from:self.rays(now),started:now};}}
    fn moving(&self,now:f64)->bool{now-self.started<Self::MORPH}
}

/// What the header asked for this frame.
#[derive(Default)]
pub struct HeaderOutput{pub go:Option<Go>,pub toggle_theme:Option<Pos2>,pub bottom:f32}

/// The floating header. `scroll` is the page offset (the content tucks up 18 points, then the frosted band fades in
/// past 12 points); `busy` switches the tray to its denser fill during a page change.
/// `opacity` fades the whole header (its first entrance after the boot screen).
pub fn header(ctx:&egui::Context,t:&Theme,nav:&mut Nav,page:Page,scroll:f32,top:f32,busy:bool,opacity:f32)->HeaderOutput{
    let mut out=HeaderOutput::default();
    let screen=ctx.content_rect();
    let tuck=scroll.clamp(0.0,TUCK);
    let band=motion::approach(ctx,Id::unique("netsec-header-band"),if scroll>12.0{1.0}else{0.0},t.tween(motion::tokens::BAND));
    let rect=Rect::from_min_size(Pos2::new(screen.left(),top-tuck),Vec2::new(screen.width(),HEADER));
    out.bottom=rect.bottom();
    egui::Area::new(Id::unique("netsec-header")).order(Order::Middle).fixed_pos(Pos2::new(screen.left(),top)).sense(Sense::hover()).show(ctx,|ui|{
        let visible=Rect::from_min_max(Pos2::new(screen.left(),top),Pos2::new(screen.right(),rect.bottom()));
        ui.set_min_size(visible.size());ui.set_max_size(visible.size());
        ui.multiply_opacity(opacity.clamp(0.0,1.0));
        let painter=ui.painter().with_clip_rect(visible);
        if band>0.005{
            painter.with_clip_rect(screen).add(glass::drop_shadow(visible,0.0,[0.0,10.0],30.0,-22.0,Color32::from_black_alpha((0.35*255.0*band) as u8)));
            painter.rect_filled(visible,0.0,t.p.glass_strong.gamma_multiply(band));
            painter.hline(visible.x_range(),visible.bottom()-0.5,Stroke::new(1.0,t.p.glass_line.gamma_multiply(band)));
            if band>0.5{glass::register(ctx,visible,false);}
        }
        let (left,right)=content_span(screen);
        let content=Rect::from_x_y_ranges(left..=right,rect.y_range());
        let mid=content.center().y;
        // Wordmark (click: Home).
        let galley=painter.layout_job(wordmark(t,37.0));
        let brand=Rect::from_min_size(Pos2::new(content.left(),mid-galley.size().y*0.5),galley.size());
        let response=ui.interact(brand,Id::unique("netsec-brand"),Sense::click());
        response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Link,true,"NetSec home"));
        painter.galley(brand.min,galley,t.p.ink);
        crate::widgets::focus_ring(ui,t,&response,brand,radius::CONTROL);
        if response.on_hover_text("Home").on_hover_cursor(CursorIcon::PointingHand).clicked(){out.go=Some(Go::to(Page::Home));}
        // Navigation tray.
        let items:Vec<(Page,f32)>=NAV_ORDER.iter().map(|p|(*p,painter.layout_no_wrap(p.label().into(),FontId::new(12.0,theme::semibold()),t.p.ink).size().x+26.0)).collect();
        let tray=Rect::from_center_size(Pos2::new(content.center().x,mid),Vec2::new(items.iter().map(|i|i.1).sum::<f32>()+2.0*(items.len()-1) as f32+10.0,54.0));
        painter.add(glass::shapes(tray,27.0,t,Depth::Control,busy.then_some(t.p.nav_busy)));
        glass::register(ctx,tray,false);
        let mut x=tray.left()+5.0;let mut slots=Vec::new();let mut target=None;
        for (p,w) in &items{
            let r=Rect::from_min_size(Pos2::new(x,tray.top()+5.0),Vec2::new(*w,tray.height()-10.0));x+=w+2.0;
            if *p==page{target=Some(r);}
            slots.push((*p,r));
        }
        let mut responses=Vec::new();
        for (p,r) in &slots{
            // The selected tab's lens can be pressed and dragged to another tab, as in the web build.
            let sense=if *p==page{Sense::click_and_drag()}else{Sense::click()};
            let response=ui.interact(*r,Id::unique(("netsec-nav",*p as u8)),sense);
            let hover=motion::approach(ctx,response.id.with("hover"),if response.hovered()&&*p!=page{1.0}else{0.0},t.tween(motion::tokens::HOVER));
            if hover>0.0{painter.add(glass::pill(*r,t.p.hover_tint.gamma_multiply(hover),Stroke::NONE));}
            responses.push((*p,*r,response,hover));
        }
        let mut lens=None;
        if let Some(target)=target{
            let dt=ctx.input(|i|i.stable_dt);
            let edge=page==NAV_ORDER[0]||page==NAV_ORDER[NAV_ORDER.len()-1];
            let glide=nav.glide.get_or_insert_with(||Glide::settled(target));
            if nav.shown!=Some(page)||glide.target()!=target{
                let thrown=std::mem::take(&mut nav.thrown);
                *glide=if t.moves()&&nav.shown.is_some()&&nav.shown!=Some(page){Glide::thrown(glide.rect(),target,edge,thrown)}else{Glide::settled(target)};
                nav.shown=Some(page);
            }
            let rects:Vec<Rect>=slots.iter().map(|(_,r)|*r).collect();
            let dragged=drag_lens(ctx,t,nav,&responses,page,target,&rects,&mut out);
            let glide=nav.glide.get_or_insert_with(||Glide::settled(target));
            // On the pixel grid: egui snaps the lens body (a rounded rectangle) there anyway, and its rims and shadows
            // have to land on the same pixels or they slide against it during the glide.
            let r=match dragged{
                Some(r)=>motion::snap(r),
                None=>{if glide.step(dt){ctx.request_repaint();}motion::snap(glide.rect())}
            };
            crate::widgets::lens_shape(&painter,t,r,dragged.is_some()||glide.moving());
            lens=Some(r);
        }
        for (p,r,response,hover) in responses{
            let current=p==page;
            // egui maps `WidgetInfo::selected` to accesskit "toggled" (a checkbox state); a tab announces "selected".
            response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Tab,true,p.label()));
            ctx.accesskit_node_builder(response.id,|node|node.set_selected(current));
            let family=if current{theme::semibold()}else{theme::medium()};
            // Resting tabs use the palette's rest alpha (1.0 in Modern light: body text stays black there).
            let ink=if current{t.p.ink}else{motion::mix(t.p.ink.gamma_multiply(t.p.rest),t.p.ink,hover)};
            let galley=painter.layout_no_wrap(p.label().into(),FontId::new(12.0,family),ink);
            painter.galley(r.center()-galley.size()*0.5,galley,ink);
            let ring=crate::widgets::focus_alpha(ctx,t,&response);
            if ring>0.0{painter.rect_stroke(r.expand(3.0),radius::cr(radius::pill(r.height()+6.0)),Stroke::new(2.0,t.p.accent.gamma_multiply(ring)),egui::StrokeKind::Outside);}
            let cursor=if !current{CursorIcon::PointingHand}else if nav.drag.is_some(){CursorIcon::Grabbing}else{CursorIcon::Grab};
            if response.on_hover_cursor(cursor).clicked()&&!current{out.go=Some(Go::to(p));}
        }
        if let Some(r)=lens{crate::widgets::lens_rims(&painter,t,r);}
        // Right: theme button, then the "Local / CPU" status.
        let button=Rect::from_center_size(Pos2::new(theme_button_x(screen),mid),Vec2::splat(38.0));
        let response=ui.interact(button,Id::unique("netsec-theme-toggle"),Sense::click());
        let label=if t.dark{"Switch to the light theme"}else{"Switch to the dark theme"};
        response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,true,label));
        let hover=motion::approach(ctx,response.id.with("hover"),if response.hovered()||response.has_focus(){1.0}else{0.0},t.tween(motion::tokens::HOVER));
        let down=response.is_pointer_button_down_on();
        let press=motion::approach(ctx,response.id.with("press"),if down{1.0}else{0.0},t.tween(if down{motion::tokens::PRESS}else{motion::tokens::RELEASE}));
        let grow=if t.moves(){0.06*hover-0.08*press}else{0.0};
        let r=Rect::from_center_size(button.center(),button.size()*(1.0+grow));
        painter.add(glass::shapes(r,r.width()*0.5,t,Depth::Control,None));
        // Without movement the button still answers: hover and press tint it in place.
        if !t.moves(){let lit=hover.max(press);if lit>0.0{painter.circle_filled(r.center(),r.width()*0.5-1.0,t.p.hover_tint.gamma_multiply(lit));}}
        glass::register(ctx,r,false);
        // The icon morphs over .8 s (rays over .5 s); reduced motion switches it at once.
        let moon=icon_moon(t.dark);let now=ctx.input(|i|i.time);
        let icon=nav.icon.get_or_insert(IconTween::at_rest(moon));
        if t.moves(){icon.retarget(moon,now);if icon.moving(now){ctx.request_repaint();}}else{*icon=IconTween::at_rest(moon);}
        let turn=if t.moves(){(-12.0f32*hover).to_radians()}else{0.0};
        theme_icon(&painter,r.center(),20.0,icon.moon(now),icon.rays(now),turn,t.p.ink);
        let ring=crate::widgets::focus_alpha(ctx,t,&response);
        if ring>0.0{painter.circle_stroke(r.center(),r.width()*0.5+3.0,Stroke::new(2.0,t.p.accent.gamma_multiply(ring)));}
        if response.on_hover_text(label).clicked(){out.toggle_theme=Some(button.center());}
        let mut f=egui::TextFormat::simple(FontId::proportional(10.0),t.p.muted);f.extra_letter_spacing=0.7;
        let mut job=egui::text::LayoutJob::default();job.append("LOCAL / CPU",0.0,f);
        let status=painter.layout_job(job);
        let at=Pos2::new(button.left()-space::XL-status.size().x,mid-status.size().y*0.5);
        let dot=Pos2::new(at.x-space::S-6.0,mid);
        painter.circle_filled(dot,6.0,t.p.teal.gamma_multiply(0.22));painter.circle_filled(dot,3.0,t.p.teal);
        let status_rect=Rect::from_min_size(at,status.size()).union(Rect::from_center_size(dot,Vec2::splat(12.0)));
        painter.galley(at,status,t.p.muted);
        ui.interact(status_rect,Id::unique("netsec-local-cpu"),Sense::hover()).on_hover_text("Inference runs on this computer's processor; nothing is sent anywhere.");
    });
    out
}

/// The header's content edges: the page's side margin, and no wider than the page column (`space::MAX_WIDTH`,
/// centred), so the wordmark and the theme button line up with the cards below on any window width.
pub fn content_span(screen:Rect)->(f32,f32){
    let w=(screen.width()-2.0*space::page_side(screen.width())).min(space::MAX_WIDTH).max(0.0);
    (screen.center().x-0.5*w,screen.center().x+0.5*w)
}
/// The theme button's centre x (where a theme change spreads from).
pub fn theme_button_x(screen:Rect)->f32{content_span(screen).1-19.0}

/// Where the theme icon settles (0 = sun, 1 = moon). It shows the current theme, as the web button's `data-mode` does:
/// a sun in the light theme, a moon in the dark one. (The old light-theme screenshots show a moon only because their
/// capture switched the theme without the button, leaving its state at dark; after a real click they show the sun.)
/// Carries a drag of the selected tab's lens (LiquidNav.tsx `down`, `move`, `up`): the lens stays under the pointer at
/// the point it was grabbed, follows it across the tray (blending tab sizes, rubber-banding past either end,
/// stretching with speed), and on release is thrown to the tab its momentum points at. Returns the lens while dragged.
fn drag_lens(ctx:&egui::Context,t:&Theme,nav:&mut Nav,responses:&[(Page,Rect,egui::Response,f32)],page:Page,target:Rect,slots:&[Rect],out:&mut HeaderOutput)->Option<Rect>{
    let response=&responses.iter().find(|(p,..)|*p==page)?.2;
    let (now,dt)=ctx.input(|i|(i.time,i.stable_dt.min(0.05)));
    if response.drag_started_by(egui::PointerButton::Primary){
        let origin=ctx.input(|i|i.pointer.press_origin()).unwrap_or(target.center());
        let grab=(origin.x-target.center().x).clamp(-0.5*target.width(),0.5*target.width());
        nav.drag=Some(NavDrag{grab,centre:target.center().x,samples:Vec::new(),stretch:0.0});
    }
    let drag=nav.drag.as_mut()?;
    if response.drag_stopped()||!response.dragged(){
        let velocity=motion::drag_speed(&drag.samples,now);
        let at=motion::lens_follow(slots,drag.centre);
        let landing=motion::throw_target(slots,drag.centre,velocity);
        nav.drag=None;
        let edge=landing==0||landing+1==slots.len();
        if NAV_ORDER[landing]==page{
            nav.glide=Some(if t.moves(){Glide::thrown(at,target,edge,velocity)}else{Glide::settled(target)});
        }else{
            // The glide to the new tab starts where the lens was let go, at the speed it was thrown.
            nav.glide=Some(Glide::settled(at));nav.thrown=velocity;
            out.go=Some(Go::to(NAV_ORDER[landing]));
        }
        ctx.request_repaint();
        return None;
    }
    if let Some(pointer)=ctx.input(|i|i.pointer.latest_pos()){
        drag.centre=pointer.x-drag.grab;
        drag.samples.push((now,pointer.x));
        while drag.samples.len()>2&&now-drag.samples[0].0>0.1{drag.samples.remove(0);}
    }
    // Speed shows as stretch, relaxing like jelly when the pointer slows.
    let speed=motion::drag_speed(&drag.samples,now).abs();
    let goal=if t.moves(){(speed/5000.0).min(0.16)}else{0.0};
    drag.stretch+=(goal-drag.stretch)*(1.0-(-12.0*dt).exp());
    ctx.request_repaint();
    let r=motion::lens_follow(slots,drag.centre);let s=drag.stretch;
    Some(Rect::from_center_size(r.center(),Vec2::new(r.width()*(1.0+s),r.height()*(1.0-0.7*s))))
}

fn icon_moon(dark:bool)->f32{if dark{1.0}else{0.0}}

/// The theme icon (a 24-unit box): `moon` 0 = sun (core r 5, eight rays), 1 = moon (core r 7.75 with a bite, rays
/// faded, turned -60 degrees and shrunk). `rays` is the rays' opacity, which the web fades on its own, shorter curve.
/// `turn` rotates the whole icon (hover).
pub fn theme_icon(painter:&egui::Painter,center:Pos2,size_px:f32,moon:f32,rays:f32,turn:f32,color:Color32){
    for shape in theme_icon_shapes(center,size_px,moon,rays,turn,color){painter.add(shape);}
}

fn theme_icon_shapes(center:Pos2,size_px:f32,moon:f32,rays:f32,turn:f32,color:Color32)->Vec<Shape>{
    // `moon` already follows the .8 s ease-out (the header's tween); easing it again made the morph finish in about a
    // fifth of the time.
    let u=size_px/24.0;let m=moon.clamp(0.0,1.0);
    let rot=|v:Vec2,a:f32|{let (s,c)=a.sin_cos();Vec2::new(v.x*c-v.y*s,v.x*s+v.y*c)};
    let s=1.0+0.55*m;
    let core=5.0*s*u;
    let sun_bite=Vec2::new(14.0,-14.0);let moon_bite=Vec2::new(6.2,-6.2);
    let bite_center=rot((sun_bite+(moon_bite-sun_bite)*m)*u,turn);
    let bite_r=6.0*s*u;
    let d=bite_center.length();
    let mut shapes=Vec::with_capacity(9);
    if d<core+bite_r-0.01&&d>(core-bite_r).abs(){shapes.push(open_outlines(crate::widgets::crescent(center,core,bite_center,bite_r,color)));}
    else{shapes.push(Shape::circle_filled(center,core,color));}
    let rays=rays.clamp(0.0,1.0);
    if rays>0.01{
        let stroke=Stroke::new(2.0*u,color.gamma_multiply(rays));
        let scale=1.0-0.6*m;let spin=turn-(60.0f32*m).to_radians();
        for k in 0..8{
            let a=k as f32*std::f32::consts::TAU/8.0+spin;
            let (p0,p1)=(rot(Vec2::new(0.0,-9.5)*u*scale,a),rot(Vec2::new(0.0,-7.5)*u*scale,a));
            shapes.push(Shape::line_segment([center+p0,center+p1],stroke));
        }
    }
    shapes
}

/// Strokes closed outlines as open lines that start and end at the same point. egui joins the corners of a closed
/// stroke with unbounded miters; while the bite slides into the sun, the crescent's horns are nearly flat, and their
/// miters shot hair-thin spikes tens of pixels out of the icon. An open line bevels sharp corners instead.
fn open_outlines(shape:Shape)->Shape{
    match shape{
        Shape::Vec(shapes)=>Shape::Vec(shapes.into_iter().map(open_outlines).collect()),
        Shape::Path(mut path) if path.closed&&path.points.len()>2=>{
            path.closed=false;let first=path.points[0];path.points.push(first);Shape::Path(path)
        }
        other=>other,
    }
}

/// The space between the page's last block and the footer rule: one step above the page gutter, the same on every
/// page (pages add nothing of their own before the footer).
pub const FOOTER_SPACE:f32=space::FOOTER_GAP;

/// The page footer: wordmark, the line "Local inference. Human judgement." and a link to Help. Returns true when the
/// link was clicked.
///
/// The rule sits `FOOTER_SPACE` below the page's content: item spacing egui left after the page's last widget is taken
/// back first (CSS has none), while space the page added itself is kept.
pub fn footer(ui:&mut Ui,t:&Theme)->bool{
    let trailing=(ui.cursor().top()-ui.min_rect().bottom()).max(0.0);
    ui.add_space(FOOTER_SPACE-trailing);
    // No item spacing: the rule, a gutter, the row and the same gutter below it are exact. (A scope, so the page's
    // spacing is left as it was.)
    ui.scope(|ui|{ui.spacing_mut().item_spacing.y=0.0;footer_row(ui,t)}).inner
}

fn footer_row(ui:&mut Ui,t:&Theme)->bool{
    crate::widgets::rule_colored(ui,t.p.glass_line);
    ui.add_space(space::GUTTER);
    let (rect,_)=ui.allocate_exact_size(Vec2::new(ui.available_width(),40.0),Sense::hover());
    let painter=ui.painter();
    // `.footer-brand`: 26 px, weight 650, -1.1 px. Chromium draws it at optical size 26; Inter Display SemiBold gives
    // the old shots' 86 × 19 points (the text cut measured 89 × 20).
    let mut job=egui::text::LayoutJob::default();
    let mut f=egui::TextFormat::simple(FontId::new(26.0,theme::display()),t.p.ink);f.extra_letter_spacing=-1.1;
    job.append("NetSec.",0.0,f);
    let mark=painter.layout_job(job);
    let mark_width=mark.size().x;
    painter.galley(Pos2::new(rect.left(),rect.center().y-mark.size().y*0.5),mark,t.p.ink);
    let mut job=egui::text::LayoutJob::default();
    let mut f=egui::TextFormat::simple(FontId::proportional(11.0),t.p.muted);f.extra_letter_spacing=0.3;
    job.append("Local inference. Human judgement.",0.0,f.clone());
    let line=painter.layout_job(job);
    // The link ends in Inter's own "↗" (7 × 6 points), as the web text does; the accessible name stays the words.
    let mut job=egui::text::LayoutJob::default();job.append("Understand the evidence \u{2197}",0.0,f);
    let link=painter.layout_job(job);
    let link_rect=Rect::from_min_size(Pos2::new(rect.right()-link.size().x,rect.center().y-18.0),Vec2::new(link.size().x,36.0));
    // `.page-footer` spaces its three items evenly (`justify-content: space-between`): the line sits midway between the
    // wordmark and the link, not at the centre.
    let free=(link_rect.left()-rect.left()-mark_width-line.size().x).max(0.0);
    painter.galley(Pos2::new(rect.left()+mark_width+free*0.5,rect.center().y-line.size().y*0.5),line,t.p.muted);
    let response=ui.interact(link_rect,ui.scope_id().with("footer-help"),Sense::click());
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Link,true,"Understand the evidence"));
    // Where muted already equals ink (Modern light: black text), the colour cannot signal hover, so an underline fades in.
    let hover=motion::approach(ui.ctx(),response.id.with("hover"),if response.hovered()||response.has_focus(){1.0}else{0.0},t.tween(motion::tokens::HOVER));
    let ink=motion::mix(t.p.muted,t.p.ink,hover);
    let text_at=Pos2::new(link_rect.left(),link_rect.center().y-link.size().y*0.5);
    let text=Rect::from_min_size(text_at,link.size());
    ui.painter().galley_with_override_text_color(text_at,link,ink);
    if hover>0.0{ui.painter().hline(text.x_range(),text.bottom()-1.5,Stroke::new(1.0,ink.gamma_multiply(hover)));}
    crate::widgets::focus_ring(ui,t,&response,text.expand2(Vec2::new(space::XS,1.0)),radius::CONTROL);
    let clicked=response.on_hover_text("Open Help").on_hover_cursor(CursorIcon::PointingHand).clicked();
    ui.add_space(space::GUTTER);
    clicked
}

/// A small "↗" drawn as vectors.
pub fn arrow_up_right(painter:&egui::Painter,c:Pos2,r:f32,color:Color32){
    let s=Stroke::new(1.3,color);
    painter.line_segment([c+Vec2::new(-r,r),c+Vec2::new(r,-r)],s);
    painter.add(Shape::line(vec![c+Vec2::new(-r*0.4,-r),c+Vec2::new(r,-r),c+Vec2::new(r,r*0.4)],s));
}

/// "NetSec." with the full stop in the accent colour (header: Inter Display Bold, -2 px tracking).
pub fn wordmark(t:&Theme,size_px:f32)->egui::text::LayoutJob{
    let mut job=egui::text::LayoutJob::default();
    let family=if size_px>=24.0{theme::display_bold()}else{theme::bold()};
    let spacing=if size_px>=24.0{-2.0*size_px/37.0}else{-0.5};
    let fmt=|color:Color32|{let mut f=egui::TextFormat::simple(FontId::new(size_px,family.clone()),color);f.extra_letter_spacing=spacing;f};
    job.append("NetSec",0.0,fmt(t.p.ink));
    job.append(".",0.0,fmt(t.p.accent));
    job
}

#[cfg(test)]mod tests{
    use super::*;
    /// Tessellates the icon the way egui draws it and returns how far its pixels reach from the centre.
    fn icon_reach(moon:f32,rays:f32,turn:f32)->f32{
        let mut tess=egui::epaint::Tessellator::new(1.0,Default::default(),[1,1],vec![]);
        let mut mesh=egui::Mesh::default();
        for shape in theme_icon_shapes(Pos2::new(100.0,100.0),20.0,moon,rays,turn,Color32::WHITE){tess.tessellate_shape(shape,&mut mesh);}
        mesh.vertices.iter().map(|v|(v.pos-Pos2::new(100.0,100.0)).length()).fold(0.0,f32::max)
    }
    /// The moon's core is 6.5 px: no frame of the morph may draw outside the 38-px button (a spike once did).
    #[test]fn the_theme_icon_stays_inside_its_button_through_the_morph(){
        for k in 0..=2000{
            let m=k as f32/2000.0;
            for turn in [0.0,(-12.0f32*0.5).to_radians(),(-12.0f32).to_radians()]{
                let reach=icon_reach(m,1.0-m,turn);
                assert!(reach<12.0,"moon {m}, turn {turn}: the icon reaches {reach} px from its centre");
            }
        }
    }
    #[test]fn the_theme_icon_morph_follows_the_web_timing(){
        let mut icon=IconTween::at_rest(0.0);
        assert_eq!((icon.moon(5.0),icon.rays(5.0)),(0.0,1.0));
        icon.retarget(1.0,10.0);
        // The rays are gone at .5 s while the shape still moves until .8 s, then rests exactly on the moon.
        assert!(icon.rays(10.5)==0.0&&icon.moon(10.5)<1.0&&icon.moving(10.5));
        assert!((icon.moon(10.4)-motion::ease_ui(0.5)).abs()<1e-6);
        assert_eq!((icon.moon(10.8),icon.rays(10.8)),(1.0,0.0));
        assert!(!icon.moving(10.8));
        // Flipping back mid-way starts from where it is: no jump.
        let mut back=icon;let (m,r)=(icon.moon(10.2),icon.rays(10.2));
        back.retarget(0.0,10.2);
        assert_eq!((back.moon(10.2),back.rays(10.2)),(m,r));
        assert_eq!((back.moon(11.0),back.rays(11.0)),(0.0,1.0));
    }
    #[test]fn the_theme_icon_shows_the_current_theme(){
        assert_eq!(icon_moon(false),0.0);
        assert_eq!(icon_moon(true),1.0);
    }
}
