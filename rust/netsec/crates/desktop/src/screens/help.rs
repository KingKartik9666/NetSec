//! Help (port of `Help.tsx`): what each result means, what it can explain and what to check next.
//!
//! Layout follows the web build's `.help-grid` exactly: two columns 22 apart (one below a 900-wide window), glass
//! panels with padding 28 whose rows end on one line, h2 24 px Bold, paragraphs and method descriptions 13 px muted
//! with line-height 1.9, method names 13 px Bold ink. CSS has no item spacing, so the page sets egui's vertical item
//! spacing to zero and adds every gap from the stylesheet (collapsed block margins).
use super::{Cx,home::{columns_gap,fill_to,page_heading}};
use crate::{theme::{self,Theme},widgets};
use egui::{Galley,Rect,RichText,Ui};
use std::sync::Arc;

#[derive(Default)]
pub struct State;

/// The grid gap (web `.help-grid{gap:22px}`), between columns and rows.
pub(super) const GAP:f32=22.0;
/// The grid's bottom margin (web `.help-grid{margin-bottom:30px}`), kept above the footer's rule.
const GRID_MARGIN:f32=30.0;
/// Below this content width the grid stacks (the web build's 900-px window breakpoint, less the side margins).
pub(super) const STACK_BELOW:f32=805.0;

pub fn show(ui:&mut Ui,_state:&mut State,cx:&mut Cx){
    let t=*cx.theme;
    #[cfg(debug_assertions)]let top=ui.cursor().top();
    // Every vertical gap below is the stylesheet's. The footer follows in this same scope and also lays out its rule
    // and row without item spacing (web `.page-footer`: rule, 27, row, 33), so the spacing is not restored.
    ui.spacing_mut().item_spacing.y=0.0;
    page_heading(ui,&t,"Read the evidence","A clearer picture","What each result means, what it can explain and what to check next.");
    for (row,pair) in [[0usize,1],[2,3]].iter().enumerate(){
        if row>0{ui.add_space(GAP);}
        columns_gap(ui,&format!("help-row-{row}"),&[1.0,1.0],STACK_BELOW,true,GAP,|i,ui,fill|{
            panel(ui,&t,|ui|{article(ui,&t,pair[i]);fill_to(ui,fill)})
        });
    }
    // The footer adds its own space above its rule; the grid ends `GRID_MARGIN` above it, as on the web.
    ui.add_space(GRID_MARGIN-crate::chrome::FOOTER_SPACE);
    #[cfg(debug_assertions)]super::home::dev_scroll(ui,top);
}
pub fn leave(_state:&mut State,_cx:&mut Cx){}
pub fn busy(_state:&State)->bool{false}

/// The six explanation methods and what to check for each.
pub const METHODS:[(&str,&str);6]=[
    ("SHAP","Signed contributions to a stated model output. Check units and reconstruction; a branch explanation does not explain an entire hybrid."),
    ("LIME","A local surrogate from synthetic perturbations. Check fidelity and its gap from the actual model score."),
    ("Anchors","Local rules with measured precision and coverage under a specified reference distribution."),
    ("Constrained counterfactuals","Valid model probes showing alternative inputs. They are not causal remedies or mitigation instructions."),
    ("Grouped permutation","Global changes after jointly permuting related measurements in approved reference data."),
    ("ALE","Accumulated local effects over supported reference ranges, with bins and support counts."),
];

/// A glass panel as the web lays it out: `widgets::card`, whose content starts 29 in (CSS padding 28 inside the 1-px
/// border).
pub(super) fn panel<R>(ui:&mut Ui,t:&Theme,add:impl FnOnce(&mut Ui)->R)->R{widgets::card(ui,t,add)}

/// Wrapped text with a CSS line height. egui lays a galley's rows a whole number of pixels apart (24.7 becomes 25), so
/// the lines of a long paragraph would drift down by a third of a point each. The rows are put back where the browser
/// puts them, `line_height` apart with each line snapped to a pixel, and the space after the block gives back egui's
/// rounding of the last row: the next block starts where the browser would start it.
pub(super) fn text_block(ui:&mut Ui,text:RichText,line_height:f32){text_label(ui,text,line_height,None);}
/// `text_block` that sets whether the text is selectable (`None` keeps egui's default for labels).
pub(super) fn text_label(ui:&mut Ui,text:RichText,line_height:f32,selectable:Option<bool>){
    let galley=egui::WidgetText::from(text.line_height(Some(line_height)))
        .into_galley(ui,Some(egui::TextWrapMode::Wrap),ui.available_width(),egui::TextStyle::Body);
    let galley=css_rows(galley,ui.cursor().top(),line_height,ui.ctx().pixels_per_point());
    let rows=galley.rows.len() as f32;
    let mut label=egui::Label::new(galley);
    if let Some(selectable)=selectable{label=label.selectable(selectable);}
    let height=ui.add(label).rect.height();
    ui.add_space(rows*line_height-height);
}

/// Places the rows of `galley` (laid out at `top`) `line_height` apart, each line box snapped to a pixel; egui then
/// rounds only the galley's own position. (Measured on the Help cards against the old shots: every line within about
/// one point, with no drift down long paragraphs.)
fn css_rows(mut galley:Arc<Galley>,top:f32,line_height:f32,pixels_per_point:f32)->Arc<Galley>{
    if galley.rows.len()<2{return galley;}
    let snap=|y:f32|(y*pixels_per_point).round()/pixels_per_point;
    let g=Arc::make_mut(&mut galley);
    let (mut rect,mut mesh_bounds)=(Rect::ZERO,Rect::NOTHING);
    for (i,row) in g.rows.iter_mut().enumerate(){
        row.pos.y=snap(top+i as f32*line_height)-snap(top);
        rect|=row.rect();
        mesh_bounds|=row.visuals.mesh_bounds.translate(row.pos.to_vec2());
    }
    (g.rect,g.mesh_bounds)=(rect,mesh_bounds);
    galley
}

/// Block margins of the web article, collapsed as CSS collapses them: h2 bottom .83em (19.92), p 1em (13),
/// dl 1em of the 15-px body (15), dt top 15, dd top 5.
mod gap{
    pub const AFTER_TITLE:f32=19.92;
    pub const PARAGRAPH:f32=13.0;
    pub const LIST:f32=15.0;
    pub const TERM:f32=15.0;
    pub const DESCRIPTION:f32=5.0;
}

/// The panel title (web `.help-grid h2`: 24 px Bold, -.7 px). Chromium draws Inter at optical size 24: Inter Display
/// Bold has its letterforms, and -.4 px tracking gives its measured widths (the display cut is a little narrower).
/// Chromium puts the baseline 26 below the top of the 36-point line box where egui would put it 27, and the blocks
/// below sit one point higher than egui's sum of the margins: a 34-point box plus 1 matches both (`article` gives the
/// point back at the bottom, so the panel keeps the web height).
fn title(ui:&mut Ui,t:&Theme,text:&str){
    text_block(ui,RichText::new(text).family(theme::display_bold()).size(24.0).extra_letter_spacing(-0.4).color(t.p.ink),34.0);
    ui.add_space(1.0);
}
/// A paragraph or method description (13 px muted, line-height 1.9).
fn paragraph(ui:&mut Ui,t:&Theme,text:&str){
    text_block(ui,RichText::new(text).size(13.0).color(t.p.muted),24.7);
}
/// A method name (web `.help-methods dt`: 13 px weight 650, ink, line-height 1.5). Chromium sets its baseline one point
/// higher in the 19.5-point box than egui centres it, so it is laid out in 17.5 points plus 2.
fn term(ui:&mut Ui,t:&Theme,text:&str){
    text_block(ui,RichText::new(text).family(theme::bold()).size(13.0).color(t.p.ink),17.5);
    ui.add_space(2.0);
}

fn article(ui:&mut Ui,t:&Theme,index:usize){
    article_blocks(ui,t,index);
    // The point `title` took back.
    ui.add_space(1.0);
}

fn article_blocks(ui:&mut Ui,t:&Theme,index:usize){
    // Paragraphs after the title, 13 apart; the last keeps its 13-point bottom margin inside the panel.
    let paragraphs=|ui:&mut Ui,texts:&[&str]|{
        for (i,text) in texts.iter().enumerate(){
            ui.add_space(if i==0{gap::AFTER_TITLE}else{gap::PARAGRAPH});
            paragraph(ui,t,text);
        }
        ui.add_space(gap::PARAGRAPH);
    };
    match index{
        0=>{
            title(ui,t,"Models & extensive mode");
            paragraphs(ui,&["Select one or several models. Extensive mode snapshots all available models compatible with the current input schema. Results appear independently; a model failure does not erase completed predictions. Cancel stops remaining work. Agreement describes these predictions, never independent confidence or ground truth."]);
        }
        1=>{
            title(ui,t,"Inputs & samples");
            paragraphs(ui,&["Use the prepared feature names and order displayed in the analysis workspace. Genuine zeros and missing measurements differ. Included examples come from source validation; their supplied labels are shown without filtering wrong predictions. Validation reuse and a locked held-out test limit research claims.",
                "CSV files allow at most 500 rows and 10 MB. Labels, identifiers and timestamps must never become detector features. Live windows cannot supply the full sensor/log schema of CSV models."]);
        }
        2=>{
            title(ui,t,"Six explanation methods");
            // dl.help-methods: the first term's margin collapses into the title's.
            for (i,(name,text)) in METHODS.iter().enumerate(){
                ui.add_space(if i==0{gap::AFTER_TITLE}else{gap::TERM});
                term(ui,t,name);
                ui.add_space(gap::DESCRIPTION);
                paragraph(ui,t,text);
            }
            ui.add_space(gap::LIST);
            paragraph(ui,t,"Methods remain unavailable when the model, reference data or constraints cannot support them. None establishes causation.");
            ui.add_space(gap::PARAGRAPH);
        }
        _=>{
            title(ui,t,"English & provenance");
            paragraphs(ui,&["The local language model runs offline and only after you request an explanation, on the GPU when one is free and otherwise on the CPU, where answers are slower. It sees only the selected result and its XAI evidence. NetSec checks every sentence against that evidence before showing it; a sentence that fails, or a model that is unavailable, is replaced by NetSec template text, and each sentence is labelled Model or Template. Generated wording requires human verification.",
                "Export JSON preserves input identity, model versions, the models that actually ran, failures, explanation units and generated wording. No automatic mitigation is performed."]);
        }
    }
}
