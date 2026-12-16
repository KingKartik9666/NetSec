//! The explanation view shared by CSV analysis and Live screening: port of `ExplanationView` (`Evidence.tsx`) with
//! the `Metadata`, `Details` and `Warnings` helpers of `presentation.tsx`, drawn as the web build's glass UI draws them
//! (`native.css`, `glass.css`). It also holds the form pieces the CSV analysis panels share with it: help text, the
//! disclosure row and the glass select. Text rules live in `logic::analysis`.
use crate::{glass,logic::{analysis as rules,format::number},motion::{self,tokens},theme::{self,Theme,radius,space},widgets};
use egui::{Align,Color32,FontId,Frame,Layout,Margin,Pos2,Rect,Response,RichText,Sense,Shape,Stroke,StrokeKind,Ui,UiBuilder,Vec2,
    emath::TSTransform,epaint::RectShape,text::{LayoutJob,TextWrapping}};
use serde_json::Value;

const fn rgb(v:u32)->Color32{Color32::from_rgb((v>>16) as u8,(v>>8) as u8,v as u8)}

/// Draws one explanation (`POST /api/v1/explain` result or a live explanation): method, metadata, the top-20
/// contribution bars with their inputs, quality, warnings and the full JSON. `id` keeps the disclosures of two views
/// apart.
pub fn explanation_view(ui:&mut Ui,id:&str,explanation:&Value,theme:&Theme){
    let t=theme;
    exact(ui,|ui|{
        // h4 (15 px Bold), then the metadata list (margin 18; the h4's own margin wins).
        ui.label(RichText::new(rules::explanation_title(explanation)).family(theme::bold()).size(15.0).line_height(Some(19.5)).color(t.p.ink));
        ui.add_space(22.0);
        metadata(ui,t,&rules::explanation_metadata(explanation));
        if let Some(state)=rules::explanation_state(explanation){ui.add_space(9.0);help(ui,t,&state);}
        let features=rules::explanation_features(explanation);
        ui.add_space(18.0);
        if !features.is_empty(){
            // Bars share one scale: the largest absolute contribution shown (never zero).
            let maximum=features.iter().filter_map(|item|item["contribution"].as_f64()).map(f64::abs).fold(f64::EPSILON,f64::max);
            for item in &features{
                let contribution=item["contribution"].as_f64().unwrap_or(0.0);
                feature_bar(ui,t,item["feature"].as_str().unwrap_or(""),contribution,maximum,&rules::feature_input_line(item));
            }
            ui.add_space(18.0);
        }
        if rules::truthy(&explanation["quality"]){
            json_details(ui,t,&format!("{id}-quality"),"Quality checks & method settings",&explanation["quality"]);
        }
        warnings(ui,t,&rules::warning_lines(explanation));
        json_details(ui,t,&format!("{id}-json"),"Explanation evidence & provenance",explanation);
    });
}

/// Target, scope and units (web `.evidence-meta`): two columns, the key column `minmax(90, .4fr)`, gap 9, 12 px; keys
/// muted, values ink.
fn metadata(ui:&mut Ui,t:&Theme,rows:&[(String,String)]){
    const GAP:f32=9.0;
    let width=ui.available_width();
    let key=((width-GAP)*0.4/1.4).max(90.0).min(width*0.5);
    for (i,(name,value)) in rows.iter().enumerate(){
        if i>0{ui.add_space(GAP);}
        let top=ui.cursor().min;
        let text=|s:&str,color:Color32|RichText::new(s).size(12.0).line_height(Some(18.0)).color(color);
        let left=ui.new_child(UiBuilder::new().max_rect(Rect::from_min_size(top,Vec2::new(key,f32::INFINITY))).layout(Layout::top_down(Align::Min)));
        let mut left=left;left.label(text(name,t.p.muted));
        let mut right=ui.new_child(UiBuilder::new().max_rect(Rect::from_min_size(top+Vec2::new(key+GAP,0.0),Vec2::new(width-key-GAP,f32::INFINITY))).layout(Layout::top_down(Align::Min)));
        right.add(egui::Label::new(text(value,t.p.ink)).wrap());
        ui.advance_cursor_after_rect(left.min_rect().union(right.min_rect()));
    }
}

/// The bar colours of the web build (`.xai-bar`): green for a positive contribution, red for a negative one.
fn bar_color(t:&Theme,negative:bool)->Color32{
    match (t.dark,negative){(false,false)=>rgb(0x35744f),(false,true)=>rgb(0xc35d45),(true,false)=>rgb(0x73b68c),(true,true)=>rgb(0xf08066)}
}

/// One feature as React lists it: a hairline, the name (wrapping) with its signed contribution on the right, a 5-pt
/// track whose bar grows from the left in proportion to |contribution| / `scale`, then the input line.
fn feature_bar(ui:&mut Ui,t:&Theme,feature:&str,contribution:f64,scale:f64,input:&str){
    let width=ui.available_width();
    widgets::rule_colored(ui,t.p.line);
    ui.add_space(9.0);
    let value=number(Some(contribution),6);
    let format=|color:Color32|{let mut f=egui::TextFormat::simple(FontId::proportional(11.0),color);f.line_height=Some(16.5);f};
    let value_galley=ui.painter().layout_job(LayoutJob::single_section(value.clone(),format(t.p.ink)));
    let mut name_job=LayoutJob::single_section(feature.to_owned(),format(t.p.ink));
    name_job.wrap=TextWrapping{max_width:(width-value_galley.size().x-12.0).max(60.0),..Default::default()};
    let name=ui.painter().layout_job(name_job);
    let (row,label)=ui.allocate_exact_size(Vec2::new(width,name.size().y.max(value_galley.size().y)),Sense::hover());
    ui.painter().galley(row.min,name,t.p.ink);
    ui.painter().galley(Pos2::new(row.right()-value_galley.size().x,row.top()),value_galley,t.p.ink);
    label.widget_info(||egui::WidgetInfo::labeled(egui::Role::Label,true,format!("{feature}: {value}")));
    ui.add_space(6.0);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(width,5.0),Sense::hover());
    let painter=ui.painter();
    let round=radius::cr(radius::pill(rect.height()));
    painter.rect_filled(rect,round,t.p.soft);
    let share=if scale>0.0{(contribution.abs()/scale).clamp(0.0,1.0) as f32}else{0.0};
    if share>0.0{
        painter.rect_filled(Rect::from_min_size(rect.min,Vec2::new((rect.width()*share).max(1.0),rect.height())),round,bar_color(t,contribution<0.0));
    }
    response.on_hover_text(format!("{feature}: {value} ({})",if contribution>=0.0{"positive contribution"}else{"negative contribution"}));
    ui.add_space(9.0);
    help(ui,t,input);
    ui.add_space(10.0);
}

/// The method's warnings (web `.warning-list`): a bulleted list, 12 px, line height 1.8, in the warning ink.
fn warnings(ui:&mut Ui,t:&Theme,lines:&[String]){
    if lines.is_empty(){return;}
    let ink=if t.dark{rgb(0xdc8d79)}else{rgb(0x7c3a29)};
    ui.add_space(12.0);
    for line in lines{
        ui.horizontal_top(|ui|{
            ui.spacing_mut().item_spacing.x=0.0;
            let (bullet,_)=ui.allocate_exact_size(Vec2::new(20.0,21.6),Sense::hover());
            ui.painter().circle_filled(Pos2::new(bullet.left()+8.0,bullet.center().y),2.2,ink);
            ui.add(egui::Label::new(RichText::new(line).size(12.0).line_height(Some(21.6)).color(ink)).wrap());
        });
    }
    ui.add_space(12.0);
}

/// A collapsed section (web `<details>`) showing pretty-printed JSON, selectable, in a soft block.
fn json_details(ui:&mut Ui,t:&Theme,id:&str,title:&str,value:&Value){
    details(ui,t,id,title,|ui|{
        let mut text=serde_json::to_string_pretty(value).unwrap_or_default();
        Frame::new().fill(t.p.soft).corner_radius(radius::cr(radius::BOX)).inner_margin(Margin::same(space::BLOCK as i8)).show(ui,|ui|{
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical().id_salt((id,"scroll")).max_height(330.0).show(ui,|ui|{
                ui.add(egui::TextEdit::multiline(&mut text).font(FontId::monospace(11.0)).desired_width(f32::INFINITY).interactive(true).frame(Frame::NONE).code_editor());
            });
        });
        ui.add_space(8.0);
    });
}

// ---- Form pieces shared with the CSV analysis panels ----

/// Runs `add` with no vertical item spacing, as CSS lays out blocks: every gap is an explicit `add_space`.
pub(super) fn exact<R>(ui:&mut Ui,add:impl FnOnce(&mut Ui)->R)->R{
    let spacing=ui.spacing().item_spacing.y;
    ui.spacing_mut().item_spacing.y=0.0;
    let inner=add(ui);
    ui.spacing_mut().item_spacing.y=spacing;
    inner
}

/// Field help (web `.field-help`): 12 px, line height 1.75, muted.
pub(super) fn help(ui:&mut Ui,t:&Theme,text:&str)->Response{
    ui.add(egui::Label::new(RichText::new(text).size(12.0).line_height(Some(21.0)).color(t.p.muted)).wrap())
}

/// A disclosure (web `<details>`): a summary row at least 32 tall, "▶" and the title in 12 px ink ("▼" when open);
/// the body follows, unindented, while it is open.
pub(super) fn details(ui:&mut Ui,t:&Theme,id:&str,title:&str,body:impl FnOnce(&mut Ui)){
    let id=ui.make_persistent_id(id);
    let mut state=egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(),id,false);
    let galley=ui.painter().layout_job(LayoutJob::single_section(title.to_owned(),{
        let mut f=egui::TextFormat::simple(FontId::proportional(12.0),t.p.ink);f.line_height=Some(20.4);f
    }));
    let (row,_)=ui.allocate_exact_size(Vec2::new(ui.available_width(),32.0),Sense::hover());
    let hit=Rect::from_min_size(row.min,Vec2::new(13.0+galley.size().x+4.0,32.0));
    let response=ui.interact(hit,id.with("summary"),Sense::click());
    let open=state.is_open();
    // Named and exposed as egui's `CollapsingHeader` exposes its header.
    response.widget_info(||egui::WidgetInfo::labeled(egui::Role::DisclosureTriangle,true,title));
    ui.ctx().accesskit_node_builder(response.id,|node|node.set_expanded(open));
    let painter=ui.painter();
    let c=Pos2::new(row.left()+3.0,row.top()+10.2);
    let mark=if open{vec![c+Vec2::new(-3.5,-2.5),c+Vec2::new(3.5,-2.5),c+Vec2::new(0.0,3.5)]}else{vec![c+Vec2::new(-2.5,-4.0),c+Vec2::new(3.5,0.0),c+Vec2::new(-2.5,4.0)]};
    painter.add(Shape::convex_polygon(mark,t.p.ink,Stroke::NONE));
    painter.galley(Pos2::new(row.left()+13.0,row.top()),galley,t.p.ink);
    widgets::focus_ring(ui,t,&response,hit.shrink2(Vec2::new(0.0,4.0)),radius::CONTROL);
    if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked(){state.toggle(ui);}
    // egui glides the body's height over its global animation time whatever the motion settings; without movement the
    // body simply appears and goes.
    if t.moves(){state.show_body_unindented(ui,|ui|body(ui));}else{state.store(ui.ctx());if state.is_open(){body(ui);}}
}

/// The glass select: a field at the control height and radius, the text 16 in, 13 px; tint fill and the strong
/// hairline, brightening with an iris border on hover; open or focused, the border turns accent with a 4-pt ring (at
/// once; it fades out in 0.12 s). The caret turns over while the picker is open. The picker opens 6 points from the
/// field: it pops in from the field's edge (scale .96 → 1 on a critically damped spring, with egui's own 0.2 s fade),
/// and leaves in place, fading and diffusing over 0.15 s. Its options are concentric with it and their text lines up
/// with the field's. Returns the field response (a combo box named by `shown`) and the option chosen this frame.
pub(super) fn select<T:Clone+PartialEq>(ui:&mut Ui,t:&Theme,id:&str,enabled:bool,shown:&str,current:&T,options:&[(T,String)])->(Response,Option<T>){
    let field_id=ui.make_persistent_id(id);
    let width=ui.available_width();
    let (rect,_)=ui.allocate_exact_size(Vec2::new(width,space::CONTROL_H),Sense::hover());
    let response=ui.interact(rect,field_id,if enabled{Sense::click()}else{Sense::hover()});
    response.widget_info(||{let mut info=egui::WidgetInfo::new(egui::Role::ComboBox);info.enabled=enabled;info.current_text_value=Some(shown.to_owned());info});
    let popup_id=field_id.with("popup");
    let open=enabled&&egui::Popup::is_id_open(ui.ctx(),popup_id);
    let ctx=ui.ctx().clone();
    let hover=motion::approach(&ctx,field_id.with("hover"),if enabled&&(response.hovered()||open){1.0}else{0.0},t.tween(tokens::HOVER));
    let lit=open||(enabled&&response.has_focus());
    let ring=motion::approach(&ctx,field_id.with("ring"),if lit{1.0}else{0.0},if lit{0.0}else{t.tween(tokens::FOCUS_OUT)});
    let turn=motion::approach(&ctx,field_id.with("turn"),if open{1.0}else{0.0},if t.moves(){t.tween(tokens::POPOVER_IN)}else{0.0});
    if ui.is_rect_visible(rect){
        let mut painter=ui.painter().clone();
        if !enabled{painter.multiply_opacity(theme::DISABLED);}
        let round=radius::cr(radius::CONTROL);
        if ring>0.0{painter.add(RectShape::stroke(rect,round,Stroke::new(4.0,t.p.accent.gamma_multiply(0.22*ring)),StrokeKind::Outside));}
        let border=motion::mix(motion::mix(t.p.line_strong,t.p.accent.gamma_multiply(0.4),hover),t.p.accent.gamma_multiply(0.7),ring);
        painter.add(RectShape::new(rect,round,motion::mix(t.p.tint,t.p.tint_hover,hover),Stroke::new(1.0,border),StrokeKind::Inside));
        let mut job=LayoutJob::single_section(shown.to_owned(),egui::TextFormat::simple(FontId::proportional(13.0),t.p.ink));
        job.wrap=TextWrapping::truncate_at_width((width-2.0*space::CONTROL_X-24.0).max(20.0));
        let galley=painter.layout_job(job);
        // One point above the geometric centre: egui sets Inter about a point lower in its line box than the browser.
        painter.galley(Pos2::new(rect.left()+space::CONTROL_X,rect.center().y-galley.size().y*0.5-1.0),galley,t.p.ink);
        // The caret: a filled triangle 9 wide, pointing down; it turns half a revolution while the picker is open.
        let c=Pos2::new(rect.right()-19.0,rect.center().y);
        // `turn` is already an ease-out tween in both directions; easing it again would make the return start slowly.
        let angle=std::f32::consts::PI*turn;
        let (s,k)=angle.sin_cos();
        let caret:Vec<Pos2>=[(-4.5,-3.0),(4.5,-3.0),(0.0,3.5)].iter().map(|(x,y)|c+Vec2::new(x*k-y*s,x*s+y*k)).collect();
        painter.add(Shape::convex_polygon(caret,t.p.muted,Stroke::NONE));
    }
    let mut chosen=None;
    const GAP:f32=6.0;
    let pop_key=popup_id.with("pop");let last_key=popup_id.with("last");let exit_key=popup_id.with("exit");
    let max_height=(ctx.content_rect().height()*0.6).min(420.0);
    // The frosted picker: CSS blurs what lies behind it; egui cannot, and through 92 % glass the text below showed
    // through the options. The glass is laid over the page colour instead and drawn opaque.
    let [r,g,b,a]=t.p.glass_solid.to_srgba_unmultiplied();
    let fill=t.p.bg.lerp_to_gamma(Color32::from_rgb(r,g,b),a as f32/255.0);
    // The frame's padding with its stroke is `space::POPUP`, smaller than the box radius, so the options inside are
    // concentric with it.
    let shown_popup=egui::Popup::menu(&response).id(popup_id).width(width).gap(GAP)
        .frame(Frame::new().fill(fill).stroke(Stroke::new(1.0,t.p.glass_line)).corner_radius(radius::cr(radius::BOX)).inner_margin(Margin::same((space::POPUP-1.0) as i8)))
        .close_behavior(egui::PopupCloseBehavior::CloseOnClick)
        .show(|ui|{
            ui.set_min_width(width-2.0*space::POPUP);
            egui::ScrollArea::vertical().max_height(max_height).show(ui,|ui|{
                ui.spacing_mut().item_spacing.y=0.0;
                for (value,label) in options{
                    if option(ui,t,label,value==current).clicked(){chosen=Some(value.clone());}
                }
            });
            // The glass edge: the top rim and the soft drop shadow outside the frame.
            let frame=ui.min_rect().expand(space::POPUP);
            ui.painter().extend(glass::shadow(frame,radius::BOX,t,0.8));
            ui.painter().add(glass::rims(frame,radius::BOX,t.p.rim,Color32::TRANSPARENT));
        });
    let exit_layer=egui::LayerId::new(egui::Order::Foreground,exit_key);
    if let Some(inner)=&shown_popup{
        ctx.accesskit_node_builder(popup_id,|node|node.set_role(egui::accesskit::Role::ListBox));
        ctx.data_mut(|d|d.remove::<(f64,Vec<egui::epaint::ClippedShape>)>(exit_key));
        let layer=inner.response.layer_id;
        // Pop in from the field's edge (the picker may open above the field when there is no room below).
        let x=motion::spring_to(&ctx,pop_key,0.0,1.0,tokens::POPOVER_IN,!t.moves());
        if x<1.0{
            let pr=inner.response.rect;
            let origin=if pr.center().y>=rect.center().y{Pos2::new(rect.center().x,pr.top())}else{Pos2::new(rect.center().x,pr.bottom())};
            let scale=tokens::POP_FROM+(1.0-tokens::POP_FROM)*x;
            ctx.transform_layer_shapes_after_rounding(layer,TSTransform::new(origin.to_vec2()*(1.0-scale),scale));
        }
        // This frame exactly as shown, pop-in scale included: if the picker closes, it leaves from here.
        let shapes=motion::snapshot(&ctx,layer);
        ctx.data_mut(|d|d.insert_temp(last_key,shapes));
    }else{
        ctx.data_mut(|d|d.remove::<motion::Spring>(pop_key));
        // Closed this frame: leave in place, fading (and diffusing unless motion is reduced).
        let now=ctx.input(|i|i.time);
        if let Some(last)=ctx.data_mut(|d|d.remove_temp::<Vec<egui::epaint::ClippedShape>>(last_key)){
            ctx.data_mut(|d|d.insert_temp(exit_key,(now,last)));
        }
        if let Some((start,last))=ctx.data(|d|d.get_temp::<(f64,Vec<egui::epaint::ClippedShape>)>(exit_key)){
            let seconds=if t.motion{tokens::POPOVER_OUT}else{tokens::FOCUS_OUT};
            let p=((now-start)/f64::from(seconds)).clamp(0.0,1.0) as f32;
            if p>=1.0{ctx.data_mut(|d|d.remove::<(f64,Vec<egui::epaint::ClippedShape>)>(exit_key));}
            else{
                let e=motion::ease_ui(p);
                motion::replay(&ctx,exit_layer,&last,if t.moves(){tokens::POPOVER_DIFFUSE*e}else{0.0},1.0-e);
                ctx.request_repaint();
            }
        }
    }
    (response,chosen)
}

/// One option in the picker: padding 8 × 12, concentric with the picker (its radius less the picker's padding), 13 px
/// ink, the text 16 from the picker's edge as in the field; hover tint; the chosen one with an accent wash, SemiBold and
/// an accent check on the right.
fn option(ui:&mut Ui,t:&Theme,label:&str,selected:bool)->Response{
    let width=ui.available_width();
    let family=if selected{theme::semibold()}else{egui::FontFamily::Proportional};
    let mut job=LayoutJob::single_section(label.to_owned(),egui::TextFormat::simple(FontId::new(13.0,family),t.p.ink));
    job.wrap=TextWrapping{max_width:(width-2.0*(space::CONTROL_X-space::POPUP)-22.0).max(40.0),..Default::default()};
    let galley=ui.painter().layout_job(job);
    let (rect,response)=ui.allocate_exact_size(Vec2::new(width,(galley.size().y+16.0).max(35.5)),Sense::click());
    response.widget_info(||egui::WidgetInfo::selected(egui::Role::Button,true,selected,label));
    if ui.is_rect_visible(rect){
        let hot=response.hovered()||response.has_focus();
        let painter=ui.painter();
        let round=radius::cr(radius::nested(radius::BOX,space::POPUP));
        if selected{painter.rect_filled(rect,round,t.p.accent.gamma_multiply(0.14));}
        if hot{painter.rect_filled(rect,round,t.p.hover_tint);}
        painter.galley(Pos2::new(rect.left()+space::CONTROL_X-space::POPUP,rect.center().y-galley.size().y*0.5),galley,t.p.ink);
        if selected{
            widgets::paint_icon(painter,Rect::from_center_size(Pos2::new(rect.right()-20.0,rect.center().y),Vec2::splat(14.0)),widgets::Icon::Check,t.p.accent,Color32::TRANSPARENT);
        }
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}
