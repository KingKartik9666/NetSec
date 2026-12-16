//! Shared building blocks in the glass style: cards, tags, buttons, segmented pills, chips, page headers, notices,
//! key/value lists, JSON details, evidence bars and the boot visuals (orbit, progress ring, segmented bar).
use crate::{glass::{self,Depth},motion::{self,tokens},theme::{self,Theme,size,radius,space}};
use egui::{Align,Align2,Color32,FontId,Frame,Layout,Margin,Pos2,Rect,Response,RichText,Sense,Shape,Stroke,Ui,Vec2,epaint::PathShape};
use serde_json::Value;

#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Tone{Neutral,Accent,Positive,Negative,Warning}

/// (fill, border, text) for a tone.
fn tone_colors(t:&Theme,tone:Tone)->(Color32,Color32,Color32){
    let p=&t.p;
    match tone{
        Tone::Neutral=>(p.tint,p.glass_line,p.muted),Tone::Accent=>(p.chip_on,p.accent.gamma_multiply(0.4),p.accent),
        Tone::Positive=>(p.tint,p.positive.gamma_multiply(0.35),p.positive),Tone::Negative=>(p.err_fill,p.err_line,p.err_ink),
        Tone::Warning=>(p.warning_bg,p.warning.gamma_multiply(0.4),p.warning),
    }
}

/// A glass panel for one group of content: the window's corner (`radius::BOX`) and `space::CARD` from its outer edge
/// to its content on every side. It reveals itself the first time it scrolls into view.
pub fn card<R>(ui:&mut Ui,t:&Theme,add:impl FnOnce(&mut Ui)->R)->R{glass_card(ui,t,None,add)}

/// A glass panel with a custom base fill.
pub fn card_tinted<R>(ui:&mut Ui,t:&Theme,fill:Color32,add:impl FnOnce(&mut Ui)->R)->R{glass_card(ui,t,Some(fill),add)}

/// The space from a card's outer edge to its content.
pub const CARD_PAD:f32=space::CARD;

fn glass_card<R>(ui:&mut Ui,t:&Theme,fill:Option<Color32>,add:impl FnOnce(&mut Ui)->R)->R{
    motion::reveal(ui,t.motion,t.moves(),|ui|{
        let slot=ui.painter().add(Shape::Noop);
        let inner=Frame::new().inner_margin(Margin::same(CARD_PAD as i8)).show(ui,|ui|{ui.set_width(ui.available_width());add(ui)});
        glass::paint_at(ui.painter(),slot,inner.response.rect,radius::BOX,t,Depth::Panel,fill);
        inner.inner
    })
}

/// Inset glass inside a panel (the boot failure message): tint fill, strong hairline, top rim; the box shape, with
/// `space::INSET_S` padding.
pub fn inset<R>(ui:&mut Ui,t:&Theme,add:impl FnOnce(&mut Ui)->R)->R{
    let slot=ui.painter().add(Shape::Noop);
    let inner=Frame::new().inner_margin(Margin::same(space::INSET_S as i8)).show(ui,|ui|{ui.set_width(ui.available_width());add(ui)});
    glass::paint_at(ui.painter(),slot,inner.response.rect,radius::BOX,t,Depth::Inset,None);
    inner.inner
}

/// An inset glass card (result and insight cards): `fill`, a 1-px `border` and the top rim, the box shape. `pad` runs
/// from the outer edge (border included) to the content, the same on every side. The one painter for these cards.
pub fn inset_card<R>(ui:&mut Ui,t:&Theme,pad:f32,fill:Color32,border:Color32,add:impl FnOnce(&mut Ui)->R)->R{
    let slot=ui.painter().add(Shape::Noop);
    let inner=Frame::new().inner_margin(Margin::same(pad as i8)).show(ui,|ui|{ui.set_width(ui.available_width());add(ui)});
    let rect=inner.response.rect;
    ui.painter().set(slot,Shape::Vec(vec![
        Shape::Rect(egui::epaint::RectShape::new(rect,radius::cr(radius::BOX),fill,Stroke::new(1.0,border),egui::StrokeKind::Inside)),
        glass::rims(rect,radius::BOX,t.p.rim,Color32::TRANSPARENT),
    ]));
    inner.inner
}

/// A soft block (key/value groups, JSON, notes): soft fill, the box shape, `space::BLOCK` on every side.
pub fn soft<R>(ui:&mut Ui,t:&Theme,add:impl FnOnce(&mut Ui)->R)->R{
    Frame::new().fill(t.p.soft).corner_radius(radius::cr(radius::BOX)).inner_margin(Margin::same(space::BLOCK as i8))
        .show(ui,|ui|{ui.set_width(ui.available_width());add(ui)}).inner
}

/// A panel heading: the step number in a small tinted disc ("01"), then the title (20 px Medium). The numbers mark the
/// analysis sequence.
pub fn step_heading(ui:&mut Ui,t:&Theme,number:&str,title:&str,note:Option<&str>){
    ui.horizontal(|ui|{
        ui.spacing_mut().item_spacing.x=10.0;
        if !number.is_empty(){
            let (rect,badge)=ui.allocate_exact_size(Vec2::splat(27.0),Sense::hover());
            // The step number is text in the old page's DOM: screen readers still hear it.
            badge.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,number));
            ui.painter().circle_filled(rect.center(),13.5,t.p.tint);
            ui.painter().text(rect.center(),Align2::CENTER_CENTER,number,FontId::proportional(11.0),t.p.muted);
        }
        ui.label(RichText::new(title).family(theme::medium()).size(20.0).extra_letter_spacing(-0.6).color(t.p.ink));
    });
    if let Some(note)=note{ui.add_space(4.0);ui.label(RichText::new(note).size(13.0).line_height(Some(22.0)).color(t.p.muted));}
    ui.add_space(8.0);
}

/// A small status tag (web mini-tag): the control radius, padding 4 × 8, 9 px upper case with .5 tracking in a 13.5
/// line. It is painted at exactly that size: a `Frame` stretched to the height of a centred heading row (about 34
/// points).
pub fn tag(ui:&mut Ui,t:&Theme,text:&str,tone:Tone)->Response{
    let (fill,border,ink)=tone_colors(t,tone);
    // Neutral tags are the web mini-tag: tint fill, no border. Toned tags add a 1-px border outside the padding.
    let line=if tone==Tone::Neutral{0.0}else{1.0};
    let galley=egui::WidgetText::from(RichText::new(text.to_uppercase()).size(9.0).extra_letter_spacing(0.5).line_height(Some(13.5)).color(ink))
        .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Small);
    let (rect,response)=ui.allocate_exact_size(galley.size()+Vec2::new(2.0*space::S,space::S)+Vec2::splat(2.0*line),Sense::hover());
    if ui.is_rect_visible(rect){
        ui.painter().rect(rect,radius::cr(radius::CONTROL),fill,Stroke::new(line,border),egui::StrokeKind::Inside);
        ui.painter().galley(rect.min+Vec2::new(space::S,space::XS)+Vec2::splat(line),galley,ink);
    }
    // The original text, not the upper-cased one drawn (CSS `text-transform` leaves the accessible name alone).
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,text));
    response
}

/// Hover and press for anything pressable: hover eases in and out over 0.15 s, a press lands in 0.10 s and lets go
/// in 0.20 s. Keyboard focus shows at once (tabbing through controls never waits on a tween).
pub fn press_state(ui:&Ui,t:&Theme,response:&Response,enabled:bool)->(f32,f32){
    let keyboard=response.has_focus()&&!response.hovered();
    let hover=motion::approach(ui.ctx(),response.id.with("hover"),if enabled&&(response.hovered()||response.has_focus()){1.0}else{0.0},
        if keyboard{0.0}else{t.tween(tokens::HOVER)});
    let down=enabled&&response.is_pointer_button_down_on();
    let press=motion::approach(ui.ctx(),response.id.with("press"),if down{1.0}else{0.0},t.tween(if down{tokens::PRESS}else{tokens::RELEASE}));
    (hover,press)
}

/// How a glass button is drawn. `primary`: the iris gradient, white SemiBold text and an accent glow; otherwise clear
/// glass (tint fill, strong hairline, top rim). `width` fixes the width (full-width buttons); otherwise the label plus
/// `pad` on each side (plus the 1-px border), at least `min_width`. `arrow` draws the label's trailing "↗"; the
/// accessible name stays the label without it. `lift`: hover raises it 1 point (buttons; not the suggestion chips).
/// `inset`: it sits on an inset card rather than on the panel (what a disabled primary's faded label shows through).
#[derive(Clone,Copy,Debug)]
pub struct Look{pub primary:bool,pub font:f32,pub height:f32,pub pad:f32,pub radius:f32,pub width:Option<f32>,pub min_width:f32,pub center:bool,pub arrow:bool,pub lift:bool,pub inset:bool}
impl Look{
    /// The one strong call to action in a group: the control radius, 48 tall, the label 16 in from the outer edge,
    /// 13 px SemiBold, left-aligned.
    pub const PRIMARY:Look=Look{primary:true,font:13.0,height:space::CONTROL_H,pad:space::CONTROL_X-1.0,radius:radius::CONTROL,width:None,min_width:0.0,center:false,arrow:false,lift:true,inset:false};
    /// Every other action: the control radius, 48 tall, 16 either side of the label, 13 px Regular, centred.
    pub const SECONDARY:Look=Look{primary:false,font:13.0,height:space::CONTROL_H,pad:space::CONTROL_X-1.0,radius:radius::CONTROL,width:None,min_width:0.0,center:true,arrow:false,lift:true,inset:false};
    pub const fn wide(self,width:f32)->Look{Look{width:Some(width),..self}}
    pub const fn tall(self,height:f32)->Look{Look{height,..self}}
    pub const fn arrow(self)->Look{Look{arrow:true,..self}}
    pub const fn on_inset(self)->Look{Look{inset:true,..self}}
}

/// The surface under a button as the palette composes it: the page colour, the glass panel and, on an inset card, its
/// tint. A disabled primary is faded as one layer, so this is what its label shows through. (The aurora under the glass
/// tints the real surface a little; it has no single colour to take.)
fn surface(t:&Theme,inset:bool)->Color32{
    let over=|below:Color32,above:Color32|{let [r,g,b,a]=above.to_srgba_unmultiplied();below.lerp_to_gamma(Color32::from_rgb(r,g,b),a as f32/255.0)};
    let panel=over(t.p.bg,t.p.panel);
    if inset{over(panel,t.p.tint)}else{panel}
}

/// A CSS `box-shadow: x y blur spread color` drawn only outside `rect` (rounded by `radius`), as `glass::drop_shadow`
/// does, but with vertices every 16 points along the straight edges as well as round the corners. A wide button's
/// glow (spread −14) fades out towards its corners; with vertices only there, the faint corner value would be
/// stretched along the whole bottom edge.
fn outer_shadow(rect:Rect,radius:f32,offset:Vec2,blur:f32,spread:f32,color:Color32)->Shape{
    fn erf(x:f32)->f32{
        // Abramowitz and Stegun 7.1.26 (error below 1.5e-7).
        let t=1.0/(1.0+0.327_591_1*x.abs());
        let y=1.0-(((((1.061_405_4*t-1.453_152_0)*t)+1.421_413_7)*t-0.284_496_74)*t+0.254_829_6)*t*(-x*x).exp();
        y.copysign(x)
    }
    const RINGS:[f32;10]=[0.0,1.5,4.0,8.0,13.0,20.0,29.0,40.0,54.0,70.0];
    let shadow=rect.translate(offset).expand(spread);
    let k=1.0/((blur/2.0).max(0.01)*std::f32::consts::SQRT_2);
    let axis=|v:f32,a:f32,b:f32|if a>=b{0.0}else{0.5*(erf((v-a)*k)-erf((v-b)*k))};
    let strength=|p:Pos2|axis(p.x,shadow.left(),shadow.right())*axis(p.y,shadow.top(),shadow.bottom());
    let reach=offset.x.abs().max(offset.y.abs())+spread.max(0.0)+1.5*blur;
    let r=radius.clamp(0.0,rect.width().min(rect.height())/2.0);
    let inner=rect.shrink(r);
    // The outline as (point on the inner rect, outward direction): each corner's quarter arc, then the straight edge
    // to the next corner.
    let corners=[(inner.right_top(),-90.0f32),(inner.right_bottom(),0.0),(inner.left_bottom(),90.0),(inner.left_top(),180.0)];
    let mut outline=Vec::with_capacity(36+((inner.width()+inner.height())/8.0) as usize);
    for (i,(centre,start)) in corners.iter().enumerate(){
        let dir=|degrees:f32|Vec2::angled(degrees.to_radians());
        for s in 0..=8{outline.push((*centre,dir(start+90.0*s as f32/8.0)));}
        let next=corners[(i+1)%4].0;
        let pieces=((next-*centre).length()/16.0).ceil().max(1.0) as usize;
        for s in 1..pieces{outline.push((*centre+(next-*centre)*(s as f32/pieces as f32),dir(start+90.0)));}
    }
    let steps=RINGS.iter().copied().filter(|d|*d<reach).chain(std::iter::once(reach));
    let ring=outline.len() as u32;
    let mut mesh=egui::Mesh::default();
    mesh.reserve_vertices(outline.len()*(RINGS.len()+1));
    for d in steps{
        for (base,dir) in &outline{let pos=*base+*dir*(r+d);mesh.colored_vertex(pos,color.gamma_multiply(strength(pos)));}
    }
    let rings=mesh.vertices.len() as u32/ring.max(1);
    mesh.reserve_triangles((rings.saturating_sub(1)*ring*2) as usize);
    for step in 0..rings.saturating_sub(1){
        for i in 0..ring{
            let (a,b)=(step*ring+i,step*ring+(i+1)%ring);
            mesh.add_triangle(a,b,b+ring);mesh.add_triangle(a,b+ring,a+ring);
        }
    }
    Shape::mesh(mesh)
}

/// One glass button, the only button painter. Hover lifts it 1 point and brightens it; a press scales it to .975
/// (without movement under reduced motion or power saver, only the colour change); disabled draws it faded.
pub fn button(ui:&mut Ui,t:&Theme,text:&str,enabled:bool,look:Look)->Response{
    let family=if look.primary{theme::semibold()}else{egui::FontFamily::Proportional};
    let shown=if look.arrow{format!("{text} \u{2197}")}else{text.to_owned()};
    // The colour is set on the text itself: a galley laid out without one takes the theme's ink, which `galley`'s
    // fallback colour does not override. The 1.5 line box is the CSS one, so the label centres as it did there.
    let galley=egui::WidgetText::from(RichText::new(shown).family(family).size(look.font).line_height(Some(look.font*1.5)).color(if look.primary{Color32::WHITE}else{t.p.ink}))
        .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Button);
    let width=look.width.unwrap_or((galley.size().x+2.0*look.pad+2.0).ceil().max(look.min_width));
    let (rect,response)=ui.allocate_exact_size(Vec2::new(width,look.height),if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,enabled,text));
    if ui.is_rect_visible(rect){
        let (hover,press)=press_state(ui,t,&response,enabled);
        let moves=t.moves();
        let lift=if look.lift&&moves{hover}else{0.0};
        let r=Rect::from_center_size(rect.center()-Vec2::new(0.0,lift),rect.size()*if moves{1.0-0.025*press}else{1.0});
        let mut painter=ui.painter().clone();
        if !enabled{painter.multiply_opacity(theme::DISABLED);}
        let radius=look.radius;
        if look.primary{
            // `0 12px 26px -14px accent@.8`, on hover `0 16px 32px -14px accent@.9`: drawn outside the button only.
            painter.add(outer_shadow(r,radius,Vec2::new(0.0,12.0+4.0*hover),26.0+6.0*hover,-14.0,t.p.accent_strong.gamma_multiply(0.8+0.1*hover)));
            let mut stops=[(0.0,Color32::TRANSPARENT);3];
            for (stop,((a,ca),(b,cb))) in stops.iter_mut().zip(theme::PRIMARY.iter().zip(theme::PRIMARY_HOVER.iter())){*stop=(a+(b-a)*hover,motion::mix(*ca,*cb,hover));}
            painter.add(motion::gradient_rect(r,radius,135.0,&stops));
            // The hover state drops the bottom shade (CSS swaps the inset shadow for the brighter rim alone).
            painter.add(glass::rims(r,radius,Color32::from_white_alpha((76.0+13.0*hover) as u8),Color32::from_black_alpha((38.0*(1.0-hover)) as u8)));
        }else{
            painter.rect(r,radius::cr(radius),motion::mix(t.p.tint,t.p.tint_hover,hover),
                Stroke::new(1.0,motion::mix(t.p.line_strong,t.p.accent.gamma_multiply(0.4),hover)),egui::StrokeKind::Inside);
            painter.add(glass::rims(r,radius,t.p.rim.gamma_multiply(1.0-hover),Color32::TRANSPARENT));
            glass::register(ui.ctx(),r,false);
        }
        let x=if look.center{r.center().x-galley.size().x*0.5}else{r.left()+1.0+look.pad};
        // Chrome sets button text about 2 points higher than egui centres the same line box (measured on the old
        // screenshots at 46 and 48 points tall).
        let at=Pos2::new(x,r.center().y-galley.size().y*0.5-(look.font*0.15).round());
        if look.primary{
            // White on the iris: egui's light-theme glyph atlas maps coverage to alpha linearly, which leaves light text
            // on a dark fill thin (the dark theme uses 2c − c²). Two passes give 2c − c² in the light theme too.
            let passes=if t.dark{1}else{2};
            if enabled{for _ in 0..passes{painter.galley(at,galley.clone(),Color32::WHITE);}}
            else{
                // CSS fades the button as one layer, so its white text lands on the surface below at the disabled
                // strength, not on the faded fill.
                let ink=surface(t,look.inset).lerp_to_gamma(Color32::WHITE,theme::DISABLED);
                for _ in 0..passes{ui.painter().galley_with_override_text_color(at,galley.clone(),ink);}
            }
        }else{painter.galley(at,galley,t.p.ink);}
        focus_ring(ui,t,&response,r,radius);
    }
    response
}

/// The one strong call to action in a group, fitted to its label.
pub fn primary(ui:&mut Ui,t:&Theme,text:&str,enabled:bool)->Response{button(ui,t,text,enabled,Look::PRIMARY)}

/// Every other action, fitted to its label.
pub fn secondary(ui:&mut Ui,t:&Theme,text:&str,enabled:bool)->Response{button(ui,t,text,enabled,Look::SECONDARY)}

/// The label of a [`text_link`]: the words and the trailing glyph, as the web text has them.
pub fn text_link_galley(ui:&Ui,t:&Theme,text:&str,glyph:char)->std::sync::Arc<egui::Galley>{
    ui.painter().layout_no_wrap(format!("{text} {glyph}"),FontId::proportional(12.0),t.p.ink)
}

/// A web text link (`.text-button`, Home's `.home-principle a`): no box, 12 px ink ending in a glyph, underlined 4
/// points below the baseline, `height` tall. The glyph is part of the drawing only; `info` names the control for
/// assistive technology.
pub fn text_link(ui:&mut Ui,t:&Theme,text:&str,glyph:char,height:f32,enabled:bool,info:egui::WidgetInfo)->Response{
    let galley=text_link_galley(ui,t,text,glyph);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(galley.size().x,height),if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||info.clone());
    if ui.is_rect_visible(rect){
        let mut painter=ui.painter().clone();
        if !enabled{painter.multiply_opacity(theme::DISABLED);}
        let pos=Pos2::new(rect.left(),rect.center().y-galley.size().y*0.5-1.0);
        let baseline=galley.rows.first().and_then(|row|row.row.glyphs.first().map(|g|row.pos.y+g.pos.y)).unwrap_or(galley.size().y*0.8);
        let y=(pos.y+baseline+4.0).round()+0.5;
        painter.line_segment([Pos2::new(rect.left(),y),Pos2::new(rect.right(),y)],Stroke::new(1.0,t.p.ink));
        painter.galley(pos,galley,t.p.ink);
        // The ring hugs the text: 28 points tall whatever the hit height.
        focus_ring(ui,t,&response,rect.shrink2(Vec2::new(0.0,((height-28.0)*0.5).max(0.0))),radius::CONTROL);
    }
    if enabled{response.on_hover_cursor(egui::CursorIcon::PointingHand)}else{response}
}

/// The gap between a control and its keyboard focus ring.
const RING_GAP:f32=3.0;

/// Keyboard focus: a 2-px ring 3 points outside the control, concentric with it (its radius plus the gap). It shows
/// at once (tabbing is repeated many times a day) and fades out over `FOCUS_OUT` as focus moves on.
pub fn focus_ring(ui:&Ui,t:&Theme,response:&Response,rect:Rect,radius:f32){
    let a=focus_alpha(ui.ctx(),t,response);
    if a>0.0{
        ui.painter().rect_stroke(rect.expand(RING_GAP),radius::cr(radius+RING_GAP),Stroke::new(2.0,t.p.accent.gamma_multiply(a)),egui::StrokeKind::Outside);
    }
}

/// How much of a control's keyboard focus ring shows: 1 at once while focused, then fading out over `FOCUS_OUT`.
/// Controls never focused (or long since faded) store nothing and cost one lookup.
pub fn focus_alpha(ctx:&egui::Context,t:&Theme,response:&Response)->f32{
    let id=response.id.with("focus-ring");
    let focused=response.has_focus();
    if !focused&&ctx.data(|d|d.get_temp::<f32>(id)).is_none_or(|a|a<=0.0){return 0.0;}
    motion::approach(ctx,id,if focused{1.0}else{0.0},if focused{0.0}else{t.tween(motion::tokens::FOCUS_OUT)})
}

/// An inline message; errors explain what happened and what to do. The box shape, a 1-px border and `space::BLOCK`
/// from the outer edge to the text on every side.
pub fn notice(ui:&mut Ui,t:&Theme,tone:Tone,text:&str){
    if text.is_empty(){return;}
    let (fill,border,ink)=tone_colors(t,tone);
    let fill=if tone==Tone::Neutral{t.p.soft}else{fill};
    Frame::new().fill(fill).stroke(Stroke::new(1.0,border)).corner_radius(radius::cr(radius::BOX)).inner_margin(Margin::same((space::BLOCK-1.0) as i8))
        .show(ui,|ui|{ui.set_width(ui.available_width());ui.label(RichText::new(text).size(12.0).line_height(Some(20.0)).color(ink));});
}

/// A page's opening: eyebrow, a large title ending in an accent full stop, a lead paragraph on the right (max 370
/// wide), and a rule. It fades as the page scrolls, and drifts up with it unless motion is reduced.
pub fn page_header(ui:&mut Ui,t:&Theme,eyebrow:&str,title:&str,lead:&str){
    let q=if t.motion{motion::drift(ui.ctx())}else{0.0};
    let m=if t.moves(){q}else{0.0};
    let lead_text=||RichText::new(lead).size(13.0).line_height(Some(22.75)).color(t.p.muted);
    // CSS has no item spacing: every gap below is exact.
    let spacing=ui.spacing().item_spacing.y;
    ui.spacing_mut().item_spacing.y=0.0;
    motion::shifted_scaled(ui,1.0-0.7*q,Vec2::new(0.0,-64.0*m),1.0-0.015*m,|ui|{
        // The old pages put the eyebrow's capitals at y 169, the title at 201 and the rule at 276 (all four workspace
        // pages): 29 of padding, then the eyebrow in its CSS line box (11 px × 1.5), 12 to the title. The eyebrow box
        // starts a point higher, with the point given back below it: egui sets Inter about a point lower in a line box
        // than the browser does.
        ui.add_space(28.0);
        let wide=ui.available_width()>=900.0&&!lead.is_empty();
        const LEAD:f32=370.0;
        let top=ui.cursor().min;let width=ui.available_width();
        let left=ui.allocate_ui_with_layout(Vec2::new(if wide{width-LEAD-24.0}else{width},0.0),Layout::top_down(Align::Min),|ui|{
            ui.label(theme::eyebrow(eyebrow,t).line_height(Some(16.5)));
            ui.add_space(13.0);
            ui.label(headline(t,title,size::PAGE,true));
        }).response.rect;
        if wide{
            // The lead sits on the right, at most 370 wide, bottom-aligned with the title and flush with the rule's
            // right end (the same edge the panels below end on).
            let column=Rect::from_min_max(Pos2::new(top.x+width-LEAD,top.y),Pos2::new(top.x+width,left.bottom()));
            // The block is placed at the right; its lines stay left-aligned (a label takes the layout's cross alignment
            // for its rows unless told otherwise).
            ui.new_child(egui::UiBuilder::new().max_rect(column).layout(Layout::bottom_up(Align::Max))).add(egui::Label::new(lead_text()).halign(Align::Min));
        }else if !lead.is_empty(){ui.add_space(8.0);ui.label(lead_text());}
        ui.add_space(26.0);
    });
    rule(ui,t);
    // The page gutter, as between the panels below. egui adds item spacing after a widget, not before the next one,
    // and `add_space` adds none, so the page's own spacing does not add to this.
    ui.add_space(space::GUTTER);
    ui.spacing_mut().item_spacing.y=spacing;
}

/// A display headline; with `stop`, the trailing full stop is drawn in the accent colour.
pub fn headline(t:&Theme,text:&str,size_px:f32,stop:bool)->egui::text::LayoutJob{
    let mut job=egui::text::LayoutJob::default();
    let font=FontId::new(size_px,if size_px>=32.0{theme::display()}else{theme::medium()});
    let format=|color:Color32|{let mut f=egui::TextFormat::simple(font.clone(),color);f.extra_letter_spacing=theme::tracking(size_px);f.line_height=Some(size_px*if size_px>=32.0{1.0}else{1.25});f};
    let body=text.strip_suffix('.').unwrap_or(text);
    job.append(body,0.0,format(t.p.ink));
    if stop{job.append(".",0.0,format(t.p.accent));}else if body.len()!=text.len(){job.append(".",0.0,format(t.p.ink));}
    job
}

/// A hairline across the content column (the page heading rule).
pub fn rule(ui:&mut Ui,t:&Theme){rule_colored(ui,t.p.rule);}
pub fn rule_colored(ui:&mut Ui,color:Color32){
    let (rect,_)=ui.allocate_exact_size(Vec2::new(ui.available_width(),1.0),Sense::hover());
    ui.painter().hline(rect.x_range(),rect.center().y,Stroke::new(1.0,color));
}

/// The segmented pill's geometry: 44 tall, the options 4 in from the outer edge (border included) and 4 apart, so the
/// thumb's pill is concentric with the track's.
const SEG_H:f32=44.0;const SEG_INSET:f32=space::XS;const SEG_GAP:f32=space::XS;

/// A segmented glass pill (analysis mode, input source). One thumb (the iris-tinted fill, an inner accent ring and a
/// soft drop) glides to the checked option on a critically damped spring, so it shows where the choice went and can be
/// redirected mid-glide; with reduced motion it fades in place instead. Returns true when the choice changed.
pub fn segmented<T:PartialEq+Copy>(ui:&mut Ui,t:&Theme,id:&str,value:&mut T,options:&[(T,&str)])->bool{
    let mut changed=false;
    let option_h=SEG_H-2.0*SEG_INSET;
    // Each option is as wide as its SemiBold label, so the row keeps its layout whichever option is checked. The label
    // has a placeholder colour, so `painter.galley` below can blend it (a fixed colour set at layout would win).
    let font=|on:bool|FontId::new(13.0,if on{theme::semibold()}else{theme::medium()});
    let widths:Vec<f32>=options.iter().map(|(_,label)|ui.painter().layout_no_wrap(label.to_string(),font(true),Color32::PLACEHOLDER).size().x+2.0*space::L).collect();
    let total=Vec2::new(widths.iter().sum::<f32>()+SEG_GAP*(options.len().saturating_sub(1)) as f32+2.0*SEG_INSET,SEG_H);
    let (outer,_)=ui.allocate_exact_size(total,Sense::hover());
    let control=ui.scope_id().with(id);
    let painter=ui.painter().clone();
    painter.add(glass::pill(outer,t.p.tint,Stroke::new(1.0,t.p.glass_line)));
    painter.add(glass::rims(outer,radius::pill(SEG_H),t.p.rim,Color32::TRANSPARENT));
    // The option rects, and the checked one (after this frame's click).
    let mut rects=Vec::with_capacity(options.len());
    let mut x=outer.left()+SEG_INSET;
    for w in &widths{rects.push(Rect::from_min_size(Pos2::new(x,outer.top()+SEG_INSET),Vec2::new(*w,option_h)));x+=w+SEG_GAP;}
    let responses:Vec<Response>=rects.iter().enumerate().map(|(i,rect)|ui.interact(*rect,control.with(i),Sense::click())).collect();
    for (response,(option,_)) in responses.iter().zip(options){if response.clicked()&&*value!=*option{*value=*option;changed=true;}}
    let checked=options.iter().position(|(option,_)|*value==*option);
    // Hover: the nav tray's own hover pill. Where muted and ink are the same colour (Modern light), it is the only cue.
    let hover_pill=t.p.muted==t.p.ink;
    for (i,response) in responses.iter().enumerate(){
        if !hover_pill||Some(i)==checked{continue;}
        let h=motion::approach(ui.ctx(),response.id.with("hover"),if response.hovered(){1.0}else{0.0},t.tween(tokens::HOVER));
        if h>0.0{painter.add(glass::pill(rects[i],t.p.hover_tint.gamma_multiply(h),Stroke::NONE));}
    }
    // The thumb: its offset in the track and its width each on a spring in points, retargeted from where they are (in
    // the track, so scrolling or resizing moves it with the control at once). Without movement (reduced motion, power
    // saver) it fades out where it was and in where it goes, and the springs wait on the checked option.
    let mut thumbs:Vec<(Rect,f32)>=Vec::with_capacity(2);
    if let Some(i)=checked{
        let target=rects[i];let snap=!t.moves();
        let dx=target.left()-outer.left();
        let x=motion::spring_points(ui.ctx(),control.with("thumb_x"),dx,dx,tokens::THUMB,snap);
        let w=motion::spring_points(ui.ctx(),control.with("thumb_w"),target.width(),target.width(),tokens::THUMB,snap);
        if !snap{thumbs.push((Rect::from_min_size(Pos2::new(outer.left()+x,target.top()),Vec2::new(w,option_h)),1.0));}
    }
    if !t.moves(){
        for (i,rect) in rects.iter().enumerate(){
            let on=motion::approach(ui.ctx(),control.with(("thumb_on",i)),if Some(i)==checked{1.0}else{0.0},t.tween(tokens::SELECT));
            if on>0.0{thumbs.push((*rect,on));}
        }
    }
    let r=radius::pill(option_h);
    for (rect,on) in &thumbs{
        let (rect,on)=(*rect,*on);
        painter.add(glass::drop_shadow(rect,r,[0.0,6.0],16.0,-8.0,Color32::from_rgba_unmultiplied(30,34,90,(0.35*255.0*on) as u8)));
        painter.add(glass::pill(rect,t.p.seg_checked.gamma_multiply(on),Stroke::new(1.0,t.p.accent.gamma_multiply(0.65*on))));
        painter.add(glass::rims(rect,r,t.p.rim.gamma_multiply(on),Color32::TRANSPARENT));
    }
    for (i,((_,label),response)) in options.iter().zip(&responses).enumerate(){
        let rect=rects[i];let selected=Some(i)==checked;
        response.widget_info(||egui::WidgetInfo::selected(egui::Role::RadioButton,true,selected,*label));
        // The label's ink follows how much of a thumb covers it, so it brightens as the thumb arrives.
        let cover=thumbs.iter().map(|(th,on)|on*(th.intersect(rect).width().max(0.0)/rect.width())).fold(0.0f32,f32::max);
        let ink=motion::mix(t.p.muted,t.p.ink,cover.max(if response.hovered(){1.0}else{0.0}));
        let galley=ui.painter().layout_no_wrap(label.to_string(),font(selected),Color32::PLACEHOLDER);
        painter.galley(rect.center()-galley.size()*0.5,galley,ink);
        focus_ring(ui,t,response,rect,radius::pill(option_h));
    }
    changed
}

/// The slider thumb's radius; the track runs between the thumb's centres at either end.
pub const THUMB:f32=11.0;

/// A whole percent from 0 to 1 (never -0, never NaN: a NaN keeps `current`).
pub fn whole_percent(v:f32,current:f32)->f32{if v.is_finite(){((v*100.0).round()/100.0).clamp(0.0,1.0)+0.0}else{current}}

/// A continuous glass slider (Settings › Appearance › Glass): any whole percent from 0 to 100, like a volume control,
/// with no stops. Press or drag anywhere on the track; arrows step 1 %, Shift+arrows and Page Up/Down 10 %, Home and
/// End go to the ends. The value is always the whole percent the label shows, so what reads 0 % or 100 % is exactly
/// Clear or Matte. `marks` name points under the track (position 0..1, text). The response is marked changed whenever
/// the value moves; `drag_stopped()` marks the end of a drag.
pub fn glass_slider(ui:&mut Ui,t:&Theme,id:&str,label:&str,value:&mut f32,marks:&[(f32,&str)])->Response{
    let enabled=ui.is_enabled();
    let width=ui.available_width().min(420.0);
    // Label row 20, 10 to the 28-tall track row, 6 to the marks (16).
    let (outer,_)=ui.allocate_exact_size(Vec2::new(width,80.0),Sense::hover());
    let hit=Rect::from_min_size(Pos2::new(outer.left(),outer.top()+30.0),Vec2::new(width,28.0));
    let track=Rect::from_center_size(hit.center(),Vec2::new(width-2.0*THUMB,8.0));
    let mut response=ui.interact(hit,ui.scope_id().with(id),Sense::click_and_drag());
    let before=*value;
    let percent=|v:f32,current:f32|whole_percent(v,current);
    if let Some(pos)=response.interact_pointer_pos(){
        *value=percent((pos.x-track.left())/track.width(),*value);
    }
    if response.drag_started()||response.clicked(){response.request_focus();}
    if response.has_focus(){
        ui.memory_mut(|m|m.set_focus_lock_filter(response.id,egui::EventFilter{horizontal_arrows:true,vertical_arrows:true,..Default::default()}));
        let (delta,home,end)=ui.input(|i|{
            let step=if i.modifiers.shift{0.10}else{0.01};
            let up=(i.num_presses(egui::Key::ArrowRight)+i.num_presses(egui::Key::ArrowUp)) as f32;
            let down=(i.num_presses(egui::Key::ArrowLeft)+i.num_presses(egui::Key::ArrowDown)) as f32;
            ((up-down)*step+(i.num_presses(egui::Key::PageUp) as f32-i.num_presses(egui::Key::PageDown) as f32)*0.10,
                i.key_pressed(egui::Key::Home),i.key_pressed(egui::Key::End))
        });
        if delta!=0.0{*value=percent(*value+delta,*value);}
        if home{*value=0.0;}
        if end{*value=1.0;}
    }
    // Screen readers see and set a percentage.
    {
        use egui::accesskit::{Action,ActionData};
        let (requested,steps)=ui.input(|i|{
            let set=i.accesskit_action_requests(response.id,Action::SetValue).filter_map(|r|match r.data{Some(ActionData::NumericValue(v))=>Some(v),_=>None}).last();
            (set,i.num_accesskit_action_requests(response.id,Action::Increment) as f32-i.num_accesskit_action_requests(response.id,Action::Decrement) as f32)
        });
        if let Some(v)=requested{*value=percent(v as f32/100.0,*value);}
        if steps!=0.0{*value=percent(*value+0.01*steps,*value);}
        ui.ctx().accesskit_node_builder(response.id,|node|{
            node.set_min_numeric_value(0.0);node.set_max_numeric_value(100.0);node.set_numeric_value_step(1.0);
            for action in [Action::SetValue,Action::Increment,Action::Decrement]{node.add_action(action);}
        });
    }
    if *value!=before{response.mark_changed();}
    let shown=(*value*100.0).round();
    response.widget_info(||egui::WidgetInfo::slider(enabled,shown as f64,label));

    let painter=ui.painter().clone();
    let fade=|c:Color32|if enabled{c}else{c.gamma_multiply(0.45)};
    let row=Rect::from_min_size(outer.min,Vec2::new(width,20.0));
    painter.text(row.left_center(),Align2::LEFT_CENTER,label,FontId::new(13.0,theme::medium()),fade(t.p.ink));
    painter.text(row.right_center(),Align2::RIGHT_CENTER,format!("{shown:.0}%"),FontId::new(13.0,theme::medium()),fade(t.p.muted));
    let x=track.left()+track.width()**value;
    // The empty track keeps a visible edge (WCAG 1.4.11 asks 3:1 of control boundaries; the thumb carries that here).
    painter.add(glass::pill(track,fade(t.p.tint),Stroke::new(1.0,fade(t.p.rule_strong.gamma_multiply(0.55)))));
    // The fill starts with the track's own rounded end (at least a circle there, which the thumb covers at 0 %).
    let fill=Rect::from_min_max(track.left_top(),Pos2::new(x.max(track.left()+track.height()),track.bottom()));
    painter.add(glass::pill(fill,fade(t.p.accent.gamma_multiply(0.85)),Stroke::NONE));
    for (at,text) in marks{
        let mx=track.left()+track.width()*at.clamp(0.0,1.0);
        let align=if *at<=0.0{Align2::LEFT_TOP}else if *at>=1.0{Align2::RIGHT_TOP}else{Align2::CENTER_TOP};
        let ax=if *at<=0.0{hit.left()}else if *at>=1.0{hit.right()}else{mx};
        painter.text(Pos2::new(ax,hit.bottom()+6.0),align,*text,FontId::new(12.0,theme::medium()),fade(t.p.muted));
        if *at>0.0&&*at<1.0{painter.vline(mx,track.bottom()+3.0..=track.bottom()+7.0,Stroke::new(1.0,fade(t.p.rule_strong)));}
    }
    // The thumb grows a point under the pointer; without movement it keeps its size (the cursor still changes).
    let lift=if t.moves(){motion::approach(ui.ctx(),response.id.with("lift"),if response.dragged()||response.hovered(){1.0}else{0.0},t.tween(tokens::HOVER))}else{0.0};
    let thumb=Rect::from_center_size(Pos2::new(x,track.center().y),Vec2::splat(2.0*(THUMB+lift)));
    painter.add(glass::pill(thumb,fade(t.p.popup),Stroke::new(1.5,fade(t.p.accent))));
    if enabled{lens_rims(&painter,t,thumb);}
    focus_ring(ui,t,&response,thumb,THUMB+lift);
    if enabled&&(response.hovered()||response.dragged()){
        ui.ctx().set_cursor_icon(if response.dragged(){egui::CursorIcon::Grabbing}else{egui::CursorIcon::Grab});
    }
    response
}

/// The raised "lens" pill marking the current navigation item.
pub fn lens_shape(painter:&egui::Painter,t:&Theme,rect:Rect,moving:bool){
    // No drop shadow under the lens (owner, 16 Dec): the rims alone lift it.
    painter.add(glass::pill(rect,if moving{t.p.lens_moving}else{t.p.lens},Stroke::NONE));
}

/// The lens rims, drawn over the label: a bright top edge, a faint shaded bottom, light sides and a 115-degree
/// specular ring (bright top-left and bottom-right).
pub fn lens_rims(painter:&egui::Painter,t:&Theme,rect:Rect){
    let inner=rect.shrink(0.5);let radius=inner.height()*0.5;
    let points=motion::rounded_points(inner,radius);
    let (top,bb)=(t.p.lens_rim,inner);
    let rim=egui::epaint::ColorMode::UV(std::sync::Arc::new(move|_:Rect,p:Pos2|{
        let (u,v)=((p.x-bb.left())/bb.width(),(p.y-bb.top())/bb.height());
        let a=[top.a() as f32/255.0*(1.0-v/0.35).max(0.0),0.10*((v-0.65)/0.35).max(0.0),0.35*(1.0-u/0.15).max(0.0),0.20*((u-0.85)/0.15).max(0.0)];
        let i=(0..4).max_by(|x,y|a[*x].total_cmp(&a[*y])).unwrap_or(0);
        if i==1{Color32::from_black_alpha((a[1]*255.0) as u8)}else{Color32::from_white_alpha((a[i]*255.0) as u8)}
    }));
    painter.add(Shape::Path(PathShape::closed_line(points.clone(),egui::epaint::PathStroke{width:1.0,color:rim,kind:egui::StrokeKind::Middle})));
    let a=115f32.to_radians();let dir=Vec2::new(a.sin(),-a.cos());let half=(bb.width()*dir.x.abs()+bb.height()*dir.y.abs())*0.5;let c=bb.center();
    let spec=egui::epaint::ColorMode::UV(std::sync::Arc::new(move|_:Rect,p:Pos2|{
        let s=((p-c).dot(dir)/half)*0.5+0.5;
        let a=if s<0.34{0.9*(1.0-s/0.34)}else if s>0.66{0.55*(s-0.66)/0.34}else{0.0};
        Color32::from_white_alpha((a*255.0) as u8)
    }));
    painter.add(Shape::Path(PathShape::closed_line(points,egui::epaint::PathStroke{width:1.0,color:spec,kind:egui::StrokeKind::Middle})));
}

/// A model chip: an inset glass pill with a round check. Hover lifts it 2 points; checked shows the iris fill,
/// an accent border and glow, and a white tick that pops in. Returns the click response.
pub fn chip(ui:&mut Ui,t:&Theme,label:&str,selected:bool,enabled:bool)->Response{
    let galley=egui::WidgetText::from(RichText::new(label).family(theme::semibold()).size(13.5).extra_letter_spacing(-0.135)).into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::TextStyle::Button);
    // `.model-choice`: a 1-px border outside `padding: 9px 18px 9px 11px`, the 18-px check, a 10 gap, the label.
    const EDGE:f32=1.0+11.0;
    let size=Vec2::new(EDGE+18.0+10.0+galley.size().x+18.0+1.0,40.0);
    let (rect,response)=ui.allocate_exact_size(size,if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||egui::WidgetInfo::selected(egui::Role::CheckBox,enabled,selected,label));
    if ui.is_rect_visible(rect){
        let (hover,_)=press_state(ui,t,&response,enabled);
        let on=motion::approach(ui.ctx(),response.id.with("on"),if selected{1.0}else{0.0},t.tween(tokens::SELECT));
        // The tick pops in (a slight overshoot and a small turn); it leaves by fading in place, faster, and without
        // movement it only fades either way.
        let tick=motion::approach(ui.ctx(),response.id.with("tick"),if selected{1.0}else{0.0},t.tween(if selected{0.3}else{tokens::HOVER}));
        let popping=selected&&t.moves();
        let r=rect.translate(Vec2::new(0.0,if t.moves(){-2.0*hover}else{0.0}));
        let pill_r=radius::pill(r.height());
        let mut painter=ui.painter().clone();
        if !enabled{painter.multiply_opacity(theme::DISABLED);}
        if on>0.0{painter.add(glass::drop_shadow(r,pill_r,[0.0,14.0],30.0,-18.0,t.p.accent_strong.gamma_multiply(0.7*on*if t.dark{0.6}else{1.0})));}
        let fill=motion::mix(motion::mix(t.p.tint,t.p.tint_hover,hover),motion::mix(t.p.chip_on,t.p.chip_hover,hover),on);
        let border=motion::mix(motion::mix(t.p.glass_line,t.p.accent.gamma_multiply(0.4),hover),t.p.accent.gamma_multiply(0.55+0.05*hover),on);
        painter.add(glass::pill(r,fill,Stroke::new(1.0,border)));
        if on>0.0{painter.add(glass::pill(r.shrink(1.0),Color32::TRANSPARENT,Stroke::new(1.0,t.p.accent.gamma_multiply(0.4*on))));}
        painter.add(glass::rims(r,pill_r,t.p.rim,Color32::TRANSPARENT));
        let mark=Pos2::new(r.left()+EDGE+9.0,r.center().y);
        if on<1.0{
            // CSS: 18 across including its 1.5-px border, which Chromium snaps to one device pixel. egui centres a
            // stroke on the radius, so 8.5 with a 1-point stroke ends 9 out.
            painter.circle(mark,8.5,t.p.tint.gamma_multiply(1.0-on),Stroke::new(1.0,t.p.ink.gamma_multiply(0.45*(1.0-on))));
        }
        if on>0.0{
            painter.circle_filled(mark,13.0,t.p.accent.gamma_multiply(0.18*on));
            painter.add(motion::gradient_rect(Rect::from_center_size(mark,Vec2::splat(18.0)),9.0,135.0,&[(0.0,Color32::from_rgb(0x70,0x76,0xdd).gamma_multiply(on)),(1.0,t.p.accent_strong.gamma_multiply(on))]));
            let k=if popping{motion::pop(tick)}else{1.0};
            if k>0.0&&tick>0.0{
                let s=10.0*k;let rot=if popping{(-20.0f32*(1.0-tick)).to_radians()}else{0.0};
                let pts:Vec<Pos2>=[(14.0,52.0),(0.0,66.0),(38.0,100.0),(100.0,26.0),(86.0,12.0),(37.0,72.0)].iter().map(|(x,y)|{
                    let v=Vec2::new((x/100.0-0.5)*s,(y/100.0-0.56)*s);mark+Vec2::new(v.x*rot.cos()-v.y*rot.sin(),v.x*rot.sin()+v.y*rot.cos())
                }).collect();
                painter.add(tick_shape(pts,Color32::WHITE.gamma_multiply(if popping{1.0}else{tick})));
            }
        }
        // Disabled is the opacity alone (the label keeps its ink, as every disabled control does).
        painter.galley(Pos2::new(r.left()+EDGE+18.0+10.0,r.center().y-galley.size().y*0.5),galley,t.p.ink);
        focus_ring(ui,t,&response,r,pill_r);
    }
    response
}

/// The chip tick as two convex quads (the CSS polygon is a concave check mark).
fn tick_shape(p:Vec<Pos2>,white:Color32)->Shape{
    Shape::Vec(vec![
        Shape::convex_polygon(vec![p[0],p[1],p[2],p[5]],white,Stroke::NONE),
        Shape::convex_polygon(vec![p[5],p[2],p[3],p[4]],white,Stroke::NONE),
    ])
}

/// A two-column list of facts (12 px; keys muted, values ink).
pub fn key_values(ui:&mut Ui,t:&Theme,id:&str,rows:&[(String,String)]){
    let key_width=(ui.available_width()*0.28).max(90.0);
    // `.evidence-meta`: 12-px rows (line 20.4) 9 apart. The Grid's default minimum row is the 36-point control height,
    // which spread the rows about 45 apart.
    egui::Grid::new(id).num_columns(2).spacing([16.0,9.0]).min_col_width(key_width).min_row_height(20.4).striped(false).show(ui,|ui|{
        for (key,value) in rows{ui.label(RichText::new(key.as_str()).size(12.0).color(t.p.muted));ui.label(RichText::new(value.as_str()).size(12.0).color(t.p.ink));ui.end_row();}
    });
}

/// A collapsed section showing pretty-printed JSON (selectable, monospace) in a soft block, laid out as the web
/// `<details>`: the summary row (12 px, line 1.7, at least 32 tall; the whole row toggles it) has the "▶" marker (6.5 ×
/// 8 points; "▼" while open) at the content edge and the title 13 to its right. It is exposed as egui's
/// `CollapsingHeader` exposes its header: a disclosure triangle, expanded or not.
pub fn json_details(ui:&mut Ui,t:&Theme,id:&str,title:&str,value:&Value){
    // The id comes from the caller's ui (a scope has its own), as `CollapsingHeader::id_salt` made it.
    let id=ui.make_persistent_id(id);
    // The parts sit exactly (summary, 4, the JSON block) whatever item spacing the caller uses.
    ui.scope(|ui|{ui.spacing_mut().item_spacing.y=0.0;json_details_exact(ui,t,id,title,value)});
}
fn json_details_exact(ui:&mut Ui,t:&Theme,id:egui::Id,title:&str,value:&Value){
    const LINE:f32=12.0*1.7;const MARKER:f32=13.0;
    let width=ui.available_width();
    let label=egui::WidgetText::from(RichText::new(title).size(12.0).line_height(Some(LINE)).color(t.p.ink))
        .into_galley(ui,Some(egui::TextWrapMode::Wrap),(width-MARKER).max(40.0),egui::TextStyle::Body);
    let mut state=egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(),id,false);
    let (_,rect)=ui.allocate_space(Vec2::new(width,label.size().y.max(32.0)));
    let response=ui.interact(rect,id,Sense::click());
    if response.clicked(){state.toggle(ui);}
    let open=state.is_open();
    state.store(ui.ctx());
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::DisclosureTriangle,true,title));
    ui.ctx().accesskit_node_builder(id,|node|node.set_expanded(open));
    if ui.is_rect_visible(rect){
        // Chromium's marker (as Settings draws it): 8 high and 6.5 wide on the first line, from about one point below
        // the cap height to one above the baseline, its left edge on the content edge; 8 wide and 6.5 high when open.
        let (x,cy)=(rect.left(),rect.top()+10.0);
        let marker=if open{vec![Pos2::new(x,cy-3.0),Pos2::new(x+8.0,cy-3.0),Pos2::new(x+4.0,cy+3.5)]}
            else{vec![Pos2::new(x,cy-4.0),Pos2::new(x+6.5,cy),Pos2::new(x,cy+4.0)]};
        ui.painter().add(Shape::convex_polygon(marker,t.p.ink,Stroke::NONE));
        ui.painter().galley(Pos2::new(rect.left()+MARKER,rect.top()),label,t.p.ink);
        focus_ring(ui,t,&response,rect,radius::CONTROL);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if open{
        let mut text=serde_json::to_string_pretty(value).unwrap_or_default();
        ui.add_space(4.0);
        soft(ui,t,|ui|{
            egui::ScrollArea::vertical().id_salt((id,"scroll")).max_height(320.0).show(ui,|ui|{
                ui.add(egui::TextEdit::multiline(&mut text).font(egui::FontId::monospace(11.0)).desired_width(f32::INFINITY).interactive(true).frame(Frame::NONE).code_editor());
            });
        });
    }
}

/// One evidence bar (web feature bars): name and signed value on one line, a 5-px track with the bar's length
/// proportional to |value| / scale (green when it lowers the attack score direction as React colours it, red
/// otherwise), then the detail line.
pub fn signed_bar(ui:&mut Ui,t:&Theme,label:&str,detail:&str,value:f64,scale:f64){
    ui.add_space(2.0);
    let width=ui.available_width();
    ui.horizontal(|ui|{
        ui.add_sized([width*0.7,18.0],egui::Label::new(RichText::new(label).size(11.5).color(t.p.ink)).truncate()).on_hover_text(label);
        ui.with_layout(Layout::right_to_left(Align::Center),|ui|{ui.label(RichText::new(format!("{value:+.4}")).size(11.5).color(t.p.muted));});
    });
    let (rect,response)=ui.allocate_exact_size(Vec2::new(width,5.0),Sense::hover());
    let painter=ui.painter();
    let round=radius::cr(radius::pill(rect.height()));
    painter.rect_filled(rect,round,t.p.soft);
    let share=if scale>0.0{(value.abs()/scale).clamp(0.0,1.0) as f32}else{0.0};
    let color=if value>=0.0{t.p.positive}else{t.p.negative};
    if share>0.0{painter.rect_filled(Rect::from_min_size(rect.min,Vec2::new((rect.width()*share).max(rect.height()),rect.height())),round,color);}
    response.on_hover_text(format!("{label}: {value:+.6}"));
    if !detail.is_empty(){ui.label(RichText::new(detail).size(11.5).color(t.p.muted));}
    ui.add_space(4.0);
}

/// The orbit motif: tilted rings with travelling dots. `time` drives motion; still when motion is off.
pub fn orbit(painter:&egui::Painter,center:Pos2,radius:f32,time:f64,t:&Theme){
    let colors=[t.p.accent,t.p.teal,t.p.violet];
    for (i,color) in colors.iter().enumerate(){
        let tilt=(i as f32)*1.05+0.35;let (rx,ry)=(radius*(0.98-i as f32*0.16),radius*(0.38+i as f32*0.05));
        let points:Vec<Pos2>=(0..=96).map(|k|{let a=k as f32/96.0*std::f32::consts::TAU;rotate(center,rx*a.cos(),ry*a.sin(),tilt)}).collect();
        painter.add(Shape::Path(PathShape::line(points,Stroke::new(1.2,color.gamma_multiply(0.45)))));
        let speed=[0.42,-0.31,0.24][i];
        let a=(if t.moves(){time*speed}else{0.6*i as f64}) as f32*std::f32::consts::TAU+i as f32;
        let dot=rotate(center,rx*a.cos(),ry*a.sin(),tilt);
        painter.circle_filled(dot,4.0,*color);
        painter.circle_filled(dot,9.0,color.gamma_multiply(0.18));
    }
    painter.circle_filled(center,radius*0.16,t.p.accent.gamma_multiply(0.16));
    painter.circle_filled(center,radius*0.07,t.p.accent);
}
fn rotate(c:Pos2,x:f32,y:f32,angle:f32)->Pos2{let (s,k)=angle.sin_cos();Pos2::new(c.x+x*k-y*s,c.y+x*s+y*k)}

/// A thin circular progress meter starting at twelve o'clock.
pub fn progress_ring(painter:&egui::Painter,center:Pos2,radius:f32,fraction:f32,t:&Theme){
    painter.circle_stroke(center,radius,Stroke::new(3.0,t.p.soft.gamma_multiply(2.0)));
    let fraction=fraction.clamp(0.0,1.0);
    if fraction<=0.003{return;}
    let steps=(fraction*180.0).ceil() as usize+1;
    let points:Vec<Pos2>=(0..=steps).map(|k|{let a=-std::f32::consts::FRAC_PI_2+fraction*std::f32::consts::TAU*k as f32/steps as f32;Pos2::new(center.x+radius*a.cos(),center.y+radius*a.sin())}).collect();
    painter.add(Shape::Path(PathShape::line(points,Stroke::new(4.0,t.p.accent))));
}

/// A bar split into one segment per download part, each filled by its share of `filled` bytes.
pub fn segments(ui:&mut Ui,t:&Theme,parts:&[u64],filled:u64){
    let total:u64=parts.iter().sum::<u64>().max(1);
    let (rect,_)=ui.allocate_exact_size(Vec2::new(ui.available_width(),10.0),Sense::hover());
    let painter=ui.painter_at(rect);let gap=6.0;
    let usable=rect.width()-gap*(parts.len().saturating_sub(1)) as f32;
    let (mut x,mut start)=(rect.left(),0u64);
    for bytes in parts{
        let w=usable*(*bytes as f32/total as f32);
        let segment=Rect::from_min_size(Pos2::new(x,rect.top()),Vec2::new(w,rect.height()));
        let round=radius::cr(radius::pill(segment.height()));
        painter.rect_filled(segment,round,t.p.soft.gamma_multiply(1.6));
        let share=((filled.saturating_sub(start)) as f32/(*bytes).max(1) as f32).clamp(0.0,1.0);
        if share>0.0{painter.rect_filled(Rect::from_min_size(segment.min,Vec2::new((w*share).max(segment.height()).min(w),segment.height())),round,t.p.accent);}
        x+=w+gap;start+=bytes;
    }
}

/// Icons drawn as vectors, so they never depend on a font having the glyph.
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Icon{Check,Dash,Dot,Cross,Ring,Sun,Moon}

/// `bg` is the colour behind the icon (the moon's cut-out).
pub fn paint_icon(painter:&egui::Painter,rect:Rect,icon:Icon,color:Color32,bg:Color32){
    let c=rect.center();let r=rect.width().min(rect.height())*0.5;let line=Stroke::new((r*0.2).max(1.6),color);
    match icon{
        Icon::Check=>{painter.add(Shape::Path(PathShape::line(vec![c+Vec2::new(-0.55*r,0.02*r),c+Vec2::new(-0.15*r,0.42*r),c+Vec2::new(0.6*r,-0.45*r)],line)));}
        Icon::Dash=>{painter.line_segment([c+Vec2::new(-0.45*r,0.0),c+Vec2::new(0.45*r,0.0)],line);}
        Icon::Dot=>{painter.circle_filled(c,r*0.38,color);painter.circle_filled(c,r*0.75,color.gamma_multiply(0.18));}
        Icon::Cross=>{let d=0.42*r;painter.line_segment([c+Vec2::new(-d,-d),c+Vec2::new(d,d)],line);painter.line_segment([c+Vec2::new(-d,d),c+Vec2::new(d,-d)],line);}
        Icon::Ring=>{painter.circle_stroke(c,r*0.42,Stroke::new(1.4,color));}
        Icon::Sun=>{
            painter.circle_stroke(c,r*0.36,Stroke::new(1.6,color));
            for k in 0..8{let a=k as f32*std::f32::consts::TAU/8.0;let v=Vec2::angled(a);painter.line_segment([c+v*r*0.6,c+v*r*0.85],Stroke::new(1.6,color));}
        }
        Icon::Moon=>{painter.add(crescent(c,r*0.72,Vec2::new(r*0.42,-r*0.34),r*0.6,color));let _=bg;}
    }
}

/// A filled crescent: the disc (`c`, `big`) minus the disc (`c+offset`, `small`), as a triangle strip between the
/// two arcs that join the circles' intersection points (no cut-out colour, so it works over any background).
pub fn crescent(c:Pos2,big:f32,offset:Vec2,small:f32,color:Color32)->Shape{
    let d=offset.length();let u=offset/d;let perp=Vec2::new(-u.y,u.x);
    let a=(big*big-small*small+d*d)/(2.0*d);let h=(big*big-a*a).max(0.0).sqrt();
    let (tip1,tip2)=(c+u*a+perp*h,c+u*a-perp*h);
    let away=(-u).angle();
    let arc=|center:Pos2,radius:f32,from:Pos2,to:Pos2|->Vec<Pos2>{
        let (a0,a1)=((from-center).angle(),(to-center).angle());
        let tau=std::f32::consts::TAU;
        let ccw=(a1-a0).rem_euclid(tau);let through=(away-a0).rem_euclid(tau);
        let sweep=if through<=ccw{ccw}else{ccw-tau};
        (0..=24).map(|k|center+Vec2::angled(a0+sweep*k as f32/24.0)*radius).collect()
    };
    let (outer,inner)=(arc(c,big,tip1,tip2),arc(c+offset,small,tip1,tip2));
    let mut mesh=egui::Mesh::default();
    for (o,i) in outer.iter().zip(&inner){
        mesh.vertices.push(egui::epaint::Vertex{pos:*o,uv:egui::epaint::WHITE_UV,color});
        mesh.vertices.push(egui::epaint::Vertex{pos:*i,uv:egui::epaint::WHITE_UV,color});
    }
    for k in 0..24u32{let (o0,i0,o1,i1)=(2*k,2*k+1,2*k+2,2*k+3);mesh.add_triangle(o0,i0,o1);mesh.add_triangle(i0,i1,o1);}
    let outline:Vec<Pos2>=outer.iter().copied().chain(inner.iter().rev().copied()).collect();
    Shape::Vec(vec![Shape::mesh(mesh),Shape::Path(PathShape::closed_line(outline,Stroke::new(0.8,color)))])
}

/// A round glass icon button with a tooltip (38 px; on hover it grows to 1.06, a press takes it to .98).
pub fn icon_button(ui:&mut Ui,t:&Theme,icon:Icon,tooltip:&str)->Response{
    let (rect,response)=ui.allocate_exact_size(Vec2::splat(38.0),Sense::click());
    // The tooltip doubles as the accessible name, since the button has no visible text.
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,true,tooltip));
    if ui.is_rect_visible(rect){
        let (hover,press)=press_state(ui,t,&response,true);
        let grow=if t.moves(){1.0+0.06*hover-0.08*press}else{1.0};
        let r=Rect::from_center_size(rect.center(),rect.size()*grow);
        ui.painter().add(glass::shapes(r,r.width()*0.5,t,Depth::Control,None));
        glass::register(ui.ctx(),r,false);
        paint_icon(ui.painter(),Rect::from_center_size(r.center(),Vec2::splat(20.0)),icon,t.p.ink,Color32::TRANSPARENT);
        focus_ring(ui,t,&response,r,19.0);
    }
    response.on_hover_text(tooltip)
}

/// Centered text drawn by a painter (for visuals that are not widgets).
pub fn painter_text(painter:&egui::Painter,pos:Pos2,text:&str,size_px:f32,color:Color32,strong:bool){
    let font=if strong{FontId::new(size_px,theme::semibold())}else{FontId::proportional(size_px)};
    painter.text(pos,Align2::CENTER_CENTER,text,font,color);
}

/// "12.3%" from a 0..1 share.
pub fn percent(share:f64)->String{format!("{:.1}%",share*100.0)}

#[cfg(test)]mod tests{
    use super::*;
    use egui_kittest::{Harness,kittest::{NodeT,Queryable}};

    fn slider<'a>(start:f32)->Harness<'a,f32>{
        Harness::builder().with_size([600.0,200.0]).with_context_setup(|ctx|theme::install_fonts(ctx))
            .build_ui_state(|ui,value:&mut f32|{
                let t=Theme{dark:false,p:theme::Palette::LIGHT,motion:false,saver:false,clear:0.0,glass:theme::GLASS_DEFAULT,behind:false};
                glass_slider(ui,&t,"glass","Glass",value,&[(0.0,"Clear"),(0.6,"Blur"),(1.0,"Matte")]);
            },start)
    }
    fn near(a:f32,b:f32)->bool{(a-b).abs()<1e-4}

    /// Arrows step 1 %, Shift+arrows and Page keys 10 %, Home and End go to the ends; steps never pass the ends.
    #[test]fn the_glass_slider_steps_from_the_keyboard(){
        let mut h=slider(0.6);
        h.get_by_label("Glass").focus();h.run();
        let press=|h:&mut Harness<f32>,key:egui::Key,shift:bool|{
            if shift{h.key_press_modifiers(egui::Modifiers::SHIFT,key)}else{h.key_press(key)}
            h.run();*h.state()
        };
        assert!(near(press(&mut h,egui::Key::ArrowRight,false),0.61));
        assert!(near(press(&mut h,egui::Key::ArrowLeft,true),0.51));
        assert!(near(press(&mut h,egui::Key::PageUp,false),0.61));
        assert!(near(press(&mut h,egui::Key::ArrowDown,false),0.60));
        assert_eq!(press(&mut h,egui::Key::Home,false),0.0);
        assert_eq!(press(&mut h,egui::Key::ArrowLeft,false),0.0);
        assert_eq!(press(&mut h,egui::Key::End,false),1.0);
        assert_eq!(press(&mut h,egui::Key::ArrowUp,true),1.0);
    }

    /// Like a volume control: a press lands where it is (to the whole percent the label shows), with no stops, and a
    /// drag follows the pointer.
    #[test]fn the_glass_slider_follows_the_pointer_without_stops(){
        let mut h=slider(0.6);
        let rect=h.get_by_label("Glass").rect();
        let at=|v:f32|Pos2::new(rect.left()+THUMB+v*(rect.width()-2.0*THUMB),rect.center().y);
        let button=|pos:Pos2,pressed:bool|egui::Event::PointerButton{pos,button:egui::PointerButton::Primary,pressed,modifiers:egui::Modifiers::NONE};
        h.event(egui::Event::PointerMoved(at(0.237)));h.event(button(at(0.237),true));h.run();
        assert_eq!(*h.state(),0.24,"{}",h.state());
        for v in [0.3,0.45,0.873]{h.event(egui::Event::PointerMoved(at(v)));h.run();}
        assert_eq!(*h.state(),0.87,"{}",h.state());
        // Just short of the end reads 100 % and is exactly Matte (no capture left running behind a "100 %").
        h.event(egui::Event::PointerMoved(at(0.997)));h.run();
        assert_eq!(*h.state(),1.0);
        h.event(egui::Event::PointerMoved(Pos2::new(rect.right()+80.0,rect.center().y)));h.run();
        assert_eq!(*h.state(),1.0,"past the end clamps");
        h.event(button(Pos2::new(rect.right()+80.0,rect.center().y),false));h.run();
        assert_eq!(*h.state(),1.0);
    }

    /// Whole percents never come out as "-0 %" or NaN (a screen reader can send any number).
    #[test]fn whole_percents_are_clean(){
        assert!(whole_percent(-0.003,0.5).is_sign_positive()&&whole_percent(-0.003,0.5)==0.0);
        assert_eq!(whole_percent(f32::NAN,0.42),0.42);
        assert_eq!(whole_percent(f32::INFINITY,0.42),0.42);
        assert_eq!((whole_percent(0.004,0.0),whole_percent(0.996,0.0),whole_percent(7.0,0.0)),(0.0,1.0,1.0));
    }

    /// Screen readers hear the percentage and can set it or step it.
    #[test]fn the_glass_slider_speaks_and_takes_percentages(){
        let mut h=slider(0.6);
        assert_eq!(h.get_by_label("Glass").accesskit_node().numeric_value(),Some(60.0));
        h.get_by_label("Glass").set_value_accesskit(37.0);h.run();
        assert!(near(*h.state(),0.37));
        h.get_by_label("Glass").increment_accesskit();h.run();
        assert!(near(*h.state(),0.38));
        h.get_by_label("Glass").decrement_accesskit();h.get_by_label("Glass").decrement_accesskit();h.run();
        assert!(near(*h.state(),0.36));
    }
}