//! Home (port of `Home.tsx`): the hero ("Your network. In focus."), the chapter line, the two workspace cards and
//! the principle. Copy is Home.tsx verbatim except all-caps labels, which are drawn as tracked uppercase text.
//! Also holds the page-layout helpers that Live screening, Settings and Help share (page heading, panel heading,
//! proportional columns whose cards end on one line).
use super::{Cx,Go,InputKind,Page};
use crate::{chrome,glass::{self,Depth},motion,theme::{self,Theme,radius,size,space},widgets};
use egui::{Align,Color32,CursorIcon,FontId,Layout,Mesh,Pos2,Rect,RichText,Sense,Shape,Stroke,StrokeKind,Ui,UiBuilder,Vec2,
    epaint::{TextShape,Tessellator,TessellationOptions}};

#[derive(Default)]
pub struct State{
    /// When the headline started racking into focus (once per visit to Home).
    shown:Option<f64>,
    /// The hero copy's height last frame, for centring it in the hero section.
    hero_copy:f32,
}

/// The headline racks into focus over this long (web 1.8 s; slowed a little at the owner's request, 16 Dec).
const RACK:f64=2.1;
/// A workspace card's hover lift, in and out.
const CARD_HOVER:f32=0.25;

pub fn show(ui:&mut Ui,state:&mut State,cx:&mut Cx){
    let t=*cx.theme;
    #[cfg(debug_assertions)]let page_top=ui.cursor().top();
    let now=ui.input(|i|i.time);
    let started=*state.shown.get_or_insert(now+0.1);
    let screen=ui.ctx().content_rect();
    // CSS has no item spacing: every gap on Home is a web margin or padding. (The footer, drawn after Home in this ui,
    // sets its own space.)
    ui.spacing_mut().item_spacing.y=0.0;
    // Hero (`.page-heading`): at least half the window tall (340 to 560), padding 30 top and 48 bottom, with the copy
    // (`.heading-copy`, padding 8 above and below) centred in what is left.
    const COPY_PAD:f32=8.0;
    let section=(screen.height()*0.5).clamp(340.0,560.0).max(state.hero_copy+2.0*COPY_PAD+78.0);
    let top=ui.cursor().top();
    ui.add_space(30.0+COPY_PAD+((section-78.0-2.0*COPY_PAD-state.hero_copy)/2.0).max(0.0));
    let copy_top=ui.cursor().top();
    // The copy fades in over 1.3 s in place, the lead 160 ms behind the heading (owner's timing, 16 Dec). Nothing moves
    // while the headline is blurred: the rack into focus happens where the headline rests.
    let since=(now-started+0.1) as f32;
    let rise=|delay:f32|if t.motion{motion::ease_soft(((since-delay)/1.3).clamp(0.0,1.0))}else{1.0};
    let (head,lead)=(rise(0.0),rise(0.16));
    if head<1.0||lead<1.0{ui.ctx().request_repaint();}
    let q=if t.motion{motion::drift(ui.ctx())}else{0.0};
    let m=if t.moves(){q}else{0.0};
    let mut scroll=false;
    motion::shifted_scaled(ui,1.0-0.7*q,Vec2::new(0.0,-64.0*m),1.0-0.015*m,|ui|{
        motion::shifted(ui,head,Vec2::ZERO,|ui|{
            // `.eyebrow`: one 16.5-px line (11 px × 1.5), the 7-px dot 9 before the text.
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(),16.5),Layout::left_to_right(Align::Center),|ui|{
                ui.spacing_mut().item_spacing.x=9.0;
                let (dot,_)=ui.allocate_exact_size(Vec2::new(7.0,14.0),Sense::hover());
                ui.painter().circle_filled(dot.center(),3.5,t.p.accent);
                ui.label(theme::eyebrow("Less guesswork. More context.",&t));
            });
            ui.add_space(27.0);
            let headline_size=(screen.width()*0.08).clamp(60.0,128.0);
            // The rack focus is offset copies (a diffusion): power saver and reduced motion get the plain fade.
            let progress=if t.moves(){((now-started)/RACK) as f32}else{1.0};
            hero_headline(ui,&t,headline_size,progress);
            if progress<1.0{ui.ctx().request_repaint();}
        });
        ui.add_space(28.0);
        motion::shifted(ui,lead,Vec2::ZERO,|ui|{
            let row=ui.available_width().min(650.0);
            ui.allocate_ui_with_layout(Vec2::new(row,52.0),Layout::left_to_right(Align::Center),|ui|{
                ui.set_width(row);
                ui.label(RichText::new("A closer look at your traffic.\nCompare the signals. Understand the evidence.").size(size::LEAD).line_height(Some(24.0)).color(t.p.muted));
                ui.with_layout(Layout::right_to_left(Align::Center),|ui|{scroll=scroll_button(ui,&t);});
            });
        });
    });
    let copy=ui.cursor().top()-copy_top;
    if (copy-state.hero_copy).abs()>0.5{state.hero_copy=copy;ui.ctx().request_repaint();}
    let used=ui.cursor().top()-top;
    if used<section{ui.add_space(section-used);}

    // Chapter line.
    motion::reveal(ui,t.motion,t.moves(),|ui|{
        widgets::rule_colored(ui,t.p.rule_strong);
        ui.add_space(16.0);
        let label=|text:&str|RichText::new(text.to_uppercase()).size(10.0).extra_letter_spacing(0.9).color(t.p.muted);
        split_row(ui,15.0,|ui|{ui.label(label("Intrusion analysis, with perspective."));},|ui|{
            ui.spacing_mut().item_spacing.x=12.0;
            for word in ["03 / Understand","02 / Explain","01 / Observe"]{ui.label(label(word));}
        });
        ui.add_space(16.0);
        widgets::rule_colored(ui,t.p.rule_strong);
    });

    // Workspaces (`.workspace-title`, padding 30 above and 20 below).
    ui.add_space(30.0);
    let heading=motion::reveal(ui,t.motion,t.moves(),|ui|{
        let block=ui.vertical(|ui|{
            // The 10-px eyebrow sits on the baseline of the block's first line (15-px text, 22.5 tall): 7 points below
            // the line's top. The title's 36.25-px line (29 px × 1.25) follows 7 below that line.
            const LINE:f32=22.5;const DROP:f32=7.0;
            ui.add_space(DROP);
            let eyebrow=ui.label(theme::eyebrow("One input. More perspective.",&t).size(10.0).extra_letter_spacing(1.6));
            ui.add_space((LINE-DROP-eyebrow.rect.height()).max(0.0)+7.0);
            ui.label(theme::title("Where do we begin?",29.0).line_height(Some(29.0*1.25)).extra_letter_spacing(-1.1));
        }).response;
        // The caption sits on the right, aligned with the heading's bottom.
        let row=Rect::from_min_max(Pos2::new(block.rect.left(),block.rect.top()),Pos2::new(ui.max_rect().right(),block.rect.bottom()-4.0));
        ui.new_child(UiBuilder::new().max_rect(row).layout(Layout::right_to_left(Align::Max))).label(RichText::new(model_count(cx.catalog)).size(12.0).color(t.p.muted));
        block
    });
    if scroll{heading.scroll_to_me(Some(Align::Min));}
    ui.add_space(20.0);
    let mut go=None;
    columns_gap(ui,"home-routes",&[1.0,1.0],900.0,true,space::GUTTER,|i,ui,fill|{
        let route=&ROUTES[i];
        motion::reveal(ui,t.motion,t.moves(),|ui|{
            let (clicked,used)=route_card(ui,&t,i,route,fill,started);
            if clicked{go=Some(Go::to(route.page));}
            used
        })
    });

    // Principle (`.home-principle`, padding 32 above and below): 32 below the cards, not 32 after the item spacing.
    let pending=(ui.cursor().top()-ui.min_rect().bottom()).max(0.0);
    ui.add_space((PRINCIPLE_PAD-pending).max(0.0));
    // The footer keeps `space::FOOTER_GAP` (the principle's own padding) below it.
    motion::reveal(ui,t.motion,t.moves(),|ui|{
        if principle(ui,&t){go=Some(Go{page:Page::Analysis,input:Some(InputKind::Sample)});}
    });
    if go.is_some(){*cx.go=go;}
    #[cfg(debug_assertions)]dev_scroll(ui,page_top);
}

/// `.home-principle`'s padding above and below its row (below it, the footer's own gap).
const PRINCIPLE_PAD:f32=space::FOOTER_GAP;

/// `.home-principle`: the eyebrow, the two lines of text (the web copy breaks after "decision.") and the link in one
/// flex row, gaps of 30, all centred on one another. The row is 44 tall: the link's min-height (the two 21-px lines
/// are 42). Where the three do not fit (the text needs 260), the row wraps as flex-wrap does, 18 between rows.
/// Returns whether the link was clicked.
fn principle(ui:&mut Ui,t:&Theme)->bool{
    const GAP:f32=30.0;const ROW_GAP:f32=18.0;const LINK_HEIGHT:f32=44.0;const TEXT_MIN:f32=260.0;
    const LINK:&str="Explore a validation example";
    ui.spacing_mut().item_spacing=Vec2::ZERO;
    let width=ui.available_width();
    let eyebrow=egui::WidgetText::from(theme::eyebrow("Evidence over assumptions.",t).size(9.0).extra_letter_spacing(1.44))
        .into_galley(ui,Some(egui::TextWrapMode::Extend),f32::INFINITY,egui::FontSelection::Default);
    let link_width=widgets::text_link_galley(ui,t,LINK,'\u{2197}').size().x;
    let one_row=eyebrow.size().x+GAP+TEXT_MIN+GAP+link_width<=width;
    let beside=eyebrow.size().x+GAP+TEXT_MIN<=width;
    let text_width=if one_row{width-eyebrow.size().x-link_width-2.0*GAP}else if beside{width-eyebrow.size().x-GAP}else{width};
    let text=egui::WidgetText::from(RichText::new("Detection finds the signal. XAI explains a model\u{2019}s decision.\nThe local assistant puts measured evidence into English.")
        .size(14.0).line_height(Some(21.0)).color(t.p.muted))
        .into_galley(ui,Some(egui::TextWrapMode::Wrap),text_width,egui::FontSelection::Default);
    let link=|ui:&mut Ui|{
        let info=egui::WidgetInfo::labeled(egui::Role::Link,true,LINK);
        widgets::text_link(ui,t,LINK,'\u{2197}',LINK_HEIGHT,true,info).on_hover_text("Opens CSV analysis with an included validation sample").clicked()
    };
    let mut clicked=false;
    if one_row{
        ui.allocate_ui_with_layout(Vec2::new(width,LINK_HEIGHT.max(text.size().y)),Layout::left_to_right(Align::Center),|ui|{
            ui.spacing_mut().item_spacing.x=GAP;
            ui.add(egui::Label::new(eyebrow));
            ui.add(egui::Label::new(text));
            ui.with_layout(Layout::right_to_left(Align::Center),|ui|clicked=link(ui));
        });
    }else{
        if beside{
            ui.allocate_ui_with_layout(Vec2::new(width,eyebrow.size().y.max(text.size().y)),Layout::left_to_right(Align::Center),|ui|{
                ui.spacing_mut().item_spacing.x=GAP;
                ui.add(egui::Label::new(eyebrow));
                ui.add(egui::Label::new(text));
            });
        }else{
            ui.add(egui::Label::new(eyebrow));
            ui.add_space(ROW_GAP);
            ui.add(egui::Label::new(text));
        }
        ui.add_space(ROW_GAP);
        clicked=link(ui);
    }
    clicked
}

pub fn leave(state:&mut State,_cx:&mut Cx){state.shown=None;}
/// The first visit after the boot screen: the hero starts its entrance at `at` (when the page becomes visible), not on
/// the first frame drawn.
pub fn arrive(state:&mut State,at:f64){state.shown=Some(at+0.1);}
pub fn busy(_state:&State)->bool{false}

struct Route{kicker:&'static str,title:&'static str,text:&'static str,footer:&'static str,page:Page}
const ROUTES:[Route;2]=[
    Route{kicker:"Your data",title:"CSV analysis",text:"Choose several saved models or run extensive mode, then supply a CSV, an included sample or feature rows. Follow every result, disagreement and explanation.",
        footer:"Local saved-model inference",page:Page::Analysis},
    Route{kicker:"This PC",title:"Live screening",text:"Start observations explicitly. Model availability follows the measurements this input can actually provide.",
        footer:"Compatible inputs only",page:Page::Live},
];

/// `{count} compatible models available`: the models whose prediction capability is ready. Until the catalog has
/// loaded (it carries a `runtime` block once it has) the caption says availability is being checked.
pub fn model_count(catalog:&serde_json::Value)->String{
    if catalog.get("runtime").is_none(){return "Checking model availability\u{2026}".into();}
    let count=catalog["models"].as_array().map_or(0,|models|models.iter().filter(|m|m["capabilities"]["prediction"]==true).count());
    format!("{count} compatible models available, local inference")
}

/// "Your network. / In focus." in Inter Display SemiBold with the web build's tracking and its vertical ink gradient
/// (full ink down to 35 % of the height, 58 % ink at the bottom). It racks into focus in place: a soft blur settles
/// over [`RACK`] seconds while it fades in. The letters keep their final spacing throughout, so nothing moves while it
/// is blurred.
fn hero_headline(ui:&mut Ui,t:&Theme,size_px:f32,progress:f32){
    let p=motion::ease_soft(progress.clamp(0.0,1.0));
    // The web keyframes: blur 16 px and opacity 0.15 at the start, blur 2 px and opacity 0.9 at 60 %.
    let (blur,opacity)=if p<0.6{let k=p/0.6;(16.0+(2.0-16.0)*k,0.15+(0.9-0.15)*k)}else{let k=(p-0.6)/0.4;(2.0*(1.0-k),0.9+0.1*k)};
    let tracking=size_px*-0.055;
    let mut job=egui::text::LayoutJob::default();
    let font=FontId::new(size_px,theme::display());
    let fmt=|color:Color32|{let mut f=egui::TextFormat::simple(font.clone(),color);f.extra_letter_spacing=tracking;f.line_height=Some(size_px*0.96);f};
    job.append("Your network.\nIn focus.",0.0,fmt(t.p.ink));
    let galley=ui.painter().layout_job(job);
    // Reserve the settled width so the layout does not jump while the tracking tightens.
    let (rect,_)=ui.allocate_exact_size(Vec2::new(galley.size().x.max(size_px*6.0),galley.size().y),Sense::hover());
    if !ui.is_rect_visible(rect){return;}
    let ppp=ui.ctx().pixels_per_point();
    let atlas=ui.ctx().fonts(|f|f.font_image_resolution());
    let mut tess=Tessellator::new(ppp,TessellationOptions::default(),atlas,vec![]);
    let mut base=Mesh::default();
    tess.tessellate_text(&TextShape::new(rect.min,galley,t.p.ink),&mut base);
    // Vertical ink gradient.
    let (y0,h)=(rect.top(),rect.height().max(1.0));
    for v in &mut base.vertices{
        let s=((v.pos.y-y0)/h).clamp(0.0,1.0);
        let fade=if s<=0.35{1.0}else{1.0-0.42*((s-0.35)/0.65)};
        v.color=v.color.gamma_multiply(fade);
    }
    // CSS sets the first baseline 0.843 em below the top of the .96 line box (negative half-leading), and egui centres
    // the glyphs in `line_height` the same way, so they stay where the layout put them (see the test below).
    let painter=ui.painter();
    if blur<0.25{
        painter.add(Shape::mesh(tint(base,opacity)));
        return;
    }
    // A cheap lens blur: the glyphs drawn in a ring of offsets, each faint.
    let taps:Vec<Vec2>=std::iter::once(Vec2::ZERO).chain((0..10).map(|k|Vec2::angled(k as f32/10.0*std::f32::consts::TAU)*blur*0.55))
        .chain((0..6).map(|k|Vec2::angled((k as f32+0.5)/6.0*std::f32::consts::TAU)*blur*0.25)).collect();
    let share=(opacity/(taps.len() as f32).sqrt()).min(1.0);
    let mut out=Mesh::with_texture(base.texture_id);
    for offset in taps{
        let mut copy=tint(base.clone(),share);
        copy.translate(offset);
        out.append(copy);
    }
    painter.add(Shape::mesh(out));
}

fn tint(mut mesh:Mesh,opacity:f32)->Mesh{
    if opacity<0.999{for v in &mut mesh.vertices{v.color=v.color.gamma_multiply(opacity);}}
    mesh
}

/// The round glass "explore" button that scrolls to the workspaces.
fn scroll_button(ui:&mut Ui,t:&Theme)->bool{
    let (rect,response)=ui.allocate_exact_size(Vec2::splat(52.0),Sense::click());
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Button,true,"Explore NetSec workspaces"));
    let (hover,_)=widgets::press_state(ui,t,&response,true);
    let r=rect.translate(Vec2::new(0.0,if t.moves(){3.0*hover}else{0.0}));
    let painter=ui.painter();
    painter.add(glass::shapes(r,26.0,t,Depth::Inset,None));
    if hover>0.0{painter.circle_filled(r.center(),25.5,t.p.accent_strong.gamma_multiply(hover));}
    let ink=motion::mix(t.p.ink,Color32::WHITE,hover);
    let c=r.center();let s=Stroke::new(1.5,ink);
    painter.line_segment([c+Vec2::new(0.0,-7.0),c+Vec2::new(0.0,7.0)],s);
    painter.add(Shape::line(vec![c+Vec2::new(-5.0,2.0),c+Vec2::new(0.0,7.0),c+Vec2::new(5.0,2.0)],s));
    response.on_hover_text("Explore NetSec workspaces").clicked()
}

/// One workspace card: glass panel material (the aurora shows through as its tint), the box shape, padding 28. The
/// whole card opens the workspace. On hover it lifts 5 points (0.25 s, eased both ways; a colour change only when
/// motion is reduced), its border turns accent and its shadow deepens; the first hover of a visit also sweeps a sheen
/// across. The footer sits on the bottom edge so the cards of a row end alike. Returns (clicked, natural height).
fn route_card(ui:&mut Ui,t:&Theme,index:usize,route:&Route,fill:f32,visit:f64)->(bool,f32){
    let id=ui.scope_id().with(("home-route",index));
    let hover_id=id.with("hover");
    let footer_key=id.with("footer");
    let ctx=ui.ctx().clone();
    let now=ui.input(|i|i.time);
    let hovered=ctx.data(|d|d.get_temp::<bool>(hover_id)).unwrap_or(false);
    let lift=motion::approach(&ctx,hover_id.with("lift"),if hovered{1.0}else{0.0},t.tween(CARD_HOVER));
    let rise=if t.moves(){lift}else{0.0};
    // The sheen sweeps once per visit to Home, on the first hover (a decoration, not feedback: repeated on every pass
    // of the pointer it would only get in the way).
    let entered_key=id.with(("entered",visit.to_bits()));
    let entered:f64=ctx.data(|d|d.get_temp(entered_key)).unwrap_or(f64::NEG_INFINITY);
    // The padding from the outer edge: the card's, a little less on narrower windows.
    let pad=if ui.available_width()<500.0{20.0}else if ctx.content_rect().width()<=1200.0{space::XL}else{space::CARD};
    let width=ui.available_width();
    let mut natural=0.0;let mut clicked=false;
    motion::shifted(ui,1.0,Vec2::new(0.0,-5.0*rise),|ui|{
        let painter=ui.painter().clone();
        let slot=painter.add(Shape::Noop);
        let start=ui.cursor().min;
        let inner=Rect::from_min_size(start+Vec2::splat(pad),Vec2::new(width-2.0*pad,f32::INFINITY));
        let mut content=ui.new_child(UiBuilder::new().id_salt(("route",index)).max_rect(inner).layout(Layout::top_down(Align::Min)));
        content.set_width(inner.width());
        // CSS has no item spacing: every gap below is the web margin or padding.
        content.spacing_mut().item_spacing.y=0.0;
        // `.route-card-top`: the 10-px number beside the 15-px "↗" line box (22.5 tall), centred on each other.
        content.allocate_ui_with_layout(Vec2::new(inner.width(),22.5),Layout::left_to_right(Align::Center),|ui|{
            ui.label(RichText::new(route.kicker).size(10.0).extra_letter_spacing(0.5).color(t.p.muted));
            ui.with_layout(Layout::right_to_left(Align::Center),|ui|{
                let (r,_)=ui.allocate_exact_size(Vec2::splat(14.0),Sense::hover());
                chrome::arrow_up_right(ui.painter(),r.center(),4.5,motion::mix(t.p.ink,t.p.accent,lift));
            });
        });
        content.add_space(if ctx.content_rect().width()<=900.0{30.0}else{37.0});
        let h3=if ctx.content_rect().width()<=900.0{22.0}else if ctx.content_rect().width()<=1200.0{24.0}else{26.0};
        content.label(RichText::new(route.title).family(theme::medium()).size(h3).line_height(Some(h3*1.2)).extra_letter_spacing(-0.9).color(t.p.ink));
        content.add_space(16.0);
        content.label(RichText::new(route.text).size(13.0).line_height(Some(22.75)).color(t.p.muted));
        content.add_space(27.0);
        let body=content.cursor().top()-inner.top();
        let footer:f32=ctx.data(|d|d.get_temp(footer_key)).unwrap_or(0.0);
        let spacer=(fill-2.0*pad-body-footer).max(0.0);
        if spacer>0.0{content.add_space(spacer);}
        let footer_start=content.cursor().top();
        widgets::rule_colored(&mut content,t.p.rule);
        content.add_space(16.0);
        // `.route-card-bottom`: one 15-px line of 10-px ink text (the card is a link, so both sides inherit the ink).
        content.allocate_ui_with_layout(Vec2::new(inner.width(),15.0),Layout::left_to_right(Align::Center),|ui|{
            ui.label(RichText::new(route.footer).size(10.0).color(t.p.ink));
            ui.with_layout(Layout::right_to_left(Align::Center),|ui|{
                ui.spacing_mut().item_spacing.x=0.0;
                // "Open workspace →" with Inter's own arrow, which nudges 2 points right as the card lifts.
                let arrow=ui.painter().layout_no_wrap(" \u{2192}".to_owned(),FontId::proportional(10.0),t.p.ink);
                let (r,_)=ui.allocate_exact_size(arrow.size(),Sense::hover());
                ui.painter().galley(r.min+Vec2::new(2.0*rise,0.0),arrow,t.p.ink);
                ui.label(RichText::new("Open workspace").size(10.0).color(t.p.ink));
            });
        });
        let footer_now=content.min_rect().bottom()-footer_start;
        if (footer_now-footer).abs()>0.5{ctx.data_mut(|d|d.insert_temp(footer_key,footer_now));ctx.request_repaint();}
        natural=body+footer_now+2.0*pad;
        let card=Rect::from_min_size(start,Vec2::new(width,(content.min_rect().bottom()+pad-start.y).max(fill)));
        ui.advance_cursor_after_rect(card);
        // Glass behind the content, plus the hover shadow, border and sheen.
        let mut shapes=Vec::new();
        if lift>0.01{shapes.push(glass::drop_shadow(card,radius::BOX,[0.0,26.0],50.0,-24.0,Color32::from_rgba_unmultiplied(30,34,90,(0.45*255.0*lift) as u8)));}
        shapes.push(glass::shapes(card,radius::BOX,t,Depth::Panel,None));
        if lift>0.01{shapes.push(Shape::Rect(egui::epaint::RectShape::stroke(card,radius::cr(radius::BOX),Stroke::new(1.0,t.p.accent.gamma_multiply(0.35*lift)),StrokeKind::Inside)));}
        painter.set(slot,Shape::Vec(shapes));
        glass::register(&ctx,card.intersect(ui.clip_rect()),true);
        let sweep=((now-entered)/1.6).clamp(0.0,1.0) as f32;
        if hovered&&t.moves()&&sweep<1.0{
            let fade=((now-entered)/0.3).clamp(0.0,1.0) as f32;
            let x=card.center().x+card.width()*(-0.4+0.8*motion::ease_ui(sweep));
            let band=Rect::from_center_size(Pos2::new(x,card.center().y),Vec2::new(card.width()*2.2,card.height()*1.8));
            let glow=Color32::from_white_alpha(((if t.dark{0.07}else{0.38})*255.0*fade) as u8);
            painter.with_clip_rect(card.intersect(ui.clip_rect())).add(motion::gradient_rect(band,0.0,105.0,&[(0.4,Color32::TRANSPARENT),(0.5,glow),(0.6,Color32::TRANSPARENT)]));
            ctx.request_repaint();
        }
        let response=ui.interact(card,id,Sense::click());
        let title=route.title;
        response.widget_info(||egui::WidgetInfo::labeled(egui::Role::Link,true,format!("{title}: open workspace")));
        if response.hovered()&&!hovered&&entered==f64::NEG_INFINITY{ctx.data_mut(|d|d.insert_temp(entered_key,now));}
        ctx.data_mut(|d|d.insert_temp(hover_id,response.hovered()));
        widgets::focus_ring(ui,t,&response,card,radius::BOX);
        clicked=response.on_hover_cursor(CursorIcon::PointingHand).clicked();
    });
    (clicked,natural)
}

// ----- Layout helpers shared by Live screening, Settings and Help -----

/// One row of `height` with `left` content at the start and `right` content packed against the end (laid out right
/// to left). Unlike `with_layout(right_to_left)` inside a horizontal row, the row does not grow to the remaining height.
pub(crate) fn split_row(ui:&mut Ui,height:f32,left:impl FnOnce(&mut Ui),right:impl FnOnce(&mut Ui)){
    let rect=Rect::from_min_size(ui.cursor().min,Vec2::new(ui.available_width(),height));
    let mut l=ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)));left(&mut l);
    let mut r=ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::right_to_left(Align::Center)));right(&mut r);
    let used=l.min_rect().union(r.min_rect());
    ui.advance_cursor_after_rect(rect.union(used));
}

/// A small tracked uppercase label above a heading (the web build's eyebrow).
pub(crate) fn eyebrow(text:&str,t:&Theme)->RichText{theme::eyebrow(text,t)}

/// A thin horizontal rule.
pub(crate) fn rule(ui:&mut Ui,t:&Theme){widgets::rule(ui,t);}

/// The page heading of Live screening, Settings and Help: eyebrow, title with the accent full stop, lead, rule
/// (drifting away as the page scrolls).
pub(crate) fn page_heading(ui:&mut Ui,t:&Theme,label:&str,title:&str,lead:&str){widgets::page_header(ui,t,label,title,lead);}

/// A panel title with an optional status pill on the right.
pub(crate) fn panel_heading(ui:&mut Ui,t:&Theme,title:&str,tag:Option<(&str,widgets::Tone)>){
    ui.horizontal(|ui|{
        ui.label(theme::title(title,20.0));
        if let Some((text,tone))=tag{ui.with_layout(Layout::right_to_left(Align::Center),|ui|{widgets::tag(ui,t,text,tone);});}
    });
}

/// A field label above a control. Pass its `id` to the control's `Response::labelled_by`, so screen readers name the
/// control by it (`<label htmlFor>`).
pub(crate) fn field_label(ui:&mut Ui,t:&Theme,text:&str)->egui::Response{
    ui.label(RichText::new(text).family(theme::medium()).size(13.0).color(t.p.ink))
}

/// Lays cells side by side in proportion to `shares`, or stacks them when narrower than `stack_below`.
/// `cell(i, ui, fill)` draws one cell and returns its natural content height (`fill_to` does both). With `equal`,
/// `fill` is the tallest cell's content height from the last frame, so the cards of a row end on one line.
pub(crate) fn columns(ui:&mut Ui,id:&str,shares:&[f32],stack_below:f32,equal:bool,cell:impl FnMut(usize,&mut Ui,f32)->f32){
    columns_gap(ui,id,shares,stack_below,equal,space::GUTTER,cell);
}
/// `columns` with a chosen gap.
pub(crate) fn columns_gap(ui:&mut Ui,id:&str,shares:&[f32],stack_below:f32,equal:bool,gap:f32,mut cell:impl FnMut(usize,&mut Ui,f32)->f32){
    #[allow(non_snake_case)]let GAP=gap;
    let width=ui.available_width();
    if width<stack_below||shares.len()<2{
        for i in 0..shares.len(){
            if i>0{ui.add_space((GAP-ui.spacing().item_spacing.y).max(0.0));}
            cell(i,ui,0.0);
        }
        return;
    }
    let key=ui.scope_id().with(("netsec-columns",id));
    let tallest:f32=if equal{ui.data(|d|d.get_temp(key)).unwrap_or(0.0)}else{0.0};
    let total:f32=shares.iter().sum();
    let usable=width-GAP*(shares.len()-1) as f32;
    let top=ui.cursor().min;
    let (mut x,mut bottom,mut measured)=(top.x,top.y,0.0f32);
    for (i,share) in shares.iter().enumerate(){
        let w=usable*share/total;
        let rect=Rect::from_min_max(Pos2::new(x,top.y),Pos2::new(x+w,ui.max_rect().bottom().max(top.y+1.0)));
        let mut child=ui.new_child(UiBuilder::new().id_salt((id,i)).max_rect(rect).layout(Layout::top_down(Align::Min)));
        child.set_width(w);
        measured=measured.max(cell(i,&mut child,tallest));
        bottom=bottom.max(child.min_rect().bottom());
        x+=w+GAP;
    }
    ui.advance_cursor_after_rect(Rect::from_min_max(top,Pos2::new(top.x+width,bottom)));
    if equal&&(measured-tallest).abs()>0.5{ui.data_mut(|d|d.insert_temp(key,measured));ui.ctx().request_repaint();}
}

/// Debug builds: `NETSEC_DEV_SCROLL=<points>` (or `bottom`) scrolls the page so screenshots can show what lies
/// below the first screen. `top` is the page's first y position.
#[cfg(debug_assertions)]
pub(crate) fn dev_scroll(ui:&mut Ui,top:f32){
    let Ok(value)=std::env::var("NETSEC_DEV_SCROLL") else{return};
    if value=="bottom"{ui.scroll_to_cursor(Some(Align::BOTTOM));return;}
    if let Ok(offset)=value.parse::<f32>(){
        let x=ui.min_rect().left();
        ui.scroll_to_rect(Rect::from_min_size(Pos2::new(x,top+offset),egui::vec2(1.0,1.0)),Some(Align::TOP));
    }
}

/// Call last inside a `columns` cell's frame: stretches the content to `fill` and returns its natural height.
pub(crate) fn fill_to(ui:&mut Ui,fill:f32)->f32{
    let rect=ui.min_rect();
    // `set_min_height` would add the height below the cursor; extend from the content's top instead.
    if rect.height()<fill{ui.expand_to_include_y(rect.top()+fill);}
    rect.height()
}

#[cfg(test)]mod tests{
    use super::*;
    use serde_json::json;
    #[test]fn the_model_count_counts_ready_models_once_the_catalog_has_loaded(){
        assert_eq!(model_count(&json!({"models":[],"schema":{"feature_names":[]}})),"Checking model availability…");
        let catalog=json!({"runtime":{},"models":[{"capabilities":{"prediction":true}},{"capabilities":{"prediction":false}},{"capabilities":{"prediction":true}}]});
        assert_eq!(model_count(&catalog),"2 compatible models available, local inference");
        assert_eq!(model_count(&json!({"runtime":{},"models":[]})),"0 compatible models available, local inference");
    }

    /// The hero headline's .96 line box: CSS puts the first baseline 0.843 em below its top (negative half-leading),
    /// and egui centres the glyphs in `line_height` the same way, so the glyphs need no correction.
    #[test]fn the_headline_baseline_sits_where_css_puts_it(){
        let ctx=egui::Context::default();
        theme::install_fonts(&ctx);
        let size_px=118.4;
        let mut job=egui::text::LayoutJob::default();
        let mut format=egui::TextFormat::simple(FontId::new(size_px,theme::display()),Color32::BLACK);format.line_height=Some(size_px*0.96);
        job.append("Your network.\nIn focus.",0.0,format);
        let mut galley=None;
        for _ in 0..2{
            let output=ctx.run_ui(egui::RawInput::default(),|ui|{galley=Some(ui.painter().layout_job(job.clone()));});
            output.drop_without_applying_deltas();
        }
        let galley=galley.expect("a galley");
        let baseline=galley.rows[0].pos.y+galley.rows[0].row.glyphs[0].pos.y;
        let css=0.96*0.5-1.2109*0.5+0.96875;
        assert!((baseline/size_px-css).abs()<0.01,"baseline {baseline} is {} em, CSS {css}",baseline/size_px);
        assert!((galley.rows[1].pos.y-galley.rows[0].pos.y-size_px*0.96).abs()<1.0);
    }
}
