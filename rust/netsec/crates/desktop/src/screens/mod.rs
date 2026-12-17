//! The five pages (Home, CSV analysis, Live screening, Settings, Help) and the panels they share
//! (evidence view, evidence chat). Each page module exposes:
//!   `#[derive(Default)] pub struct State`, `pub fn show(ui, &mut State, &mut Cx)`,
//!   `pub fn leave(&mut State, &mut Cx)` (cancel work when the page is left) and `pub fn busy(&State) -> bool`.
pub mod analysis;
pub mod chat;
pub mod evidence;
pub mod help;
pub mod home;
pub mod live;
pub mod settings;

use crate::{bridge::Bridge,pack::LanguagePack,prefs,theme::Theme};
use serde_json::Value;

#[derive(Clone,Copy,PartialEq,Eq,Debug,Default)]
pub enum Page{#[default]Home,Analysis,Live,Settings,Help}

impl Page{
    pub const ALL:[Page;5]=[Page::Home,Page::Analysis,Page::Live,Page::Settings,Page::Help];
    pub fn label(self)->&'static str{
        match self{Page::Home=>"Home",Page::Analysis=>"CSV analysis",Page::Live=>"Live screening",Page::Settings=>"Settings",Page::Help=>"Help"}
    }
}

/// Which input the CSV analysis page opens with (Home's "validation-sample example" link opens `Sample`).
#[derive(Clone,Copy,PartialEq,Eq,Debug,Default)]
pub enum InputKind{#[default]Csv,Sample,Rows}

/// A navigation request from a page.
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub struct Go{pub page:Page,pub input:Option<InputKind>}
impl Go{pub fn to(page:Page)->Self{Self{page,input:None}}}

/// Everything a page may use while drawing.
pub struct Cx<'a>{
    pub bridge:&'a Bridge,
    pub theme:&'a Theme,
    /// Set to navigate after this frame.
    pub go:&'a mut Option<Go>,
    /// `GET /api/v1/catalog` shape (models, schema, runtime, language).
    pub catalog:&'a Value,
    /// `GET /api/v1/samples` shape (`{samples:[{id,display_name,label,origin,row}]}`).
    pub samples:&'a Value,
    /// Set to reload catalog and samples ("Refresh availability").
    pub refresh_catalog:&'a mut bool,
    /// Battery saver: no ambient motion, slower polling.
    pub power_saver:bool,
    /// The window has focus (polling slows when it does not).
    pub focused:bool,
    pub data_dir:&'a std::path::Path,
    pub theme_preference:&'a mut prefs::Theme,
    /// The saved window look, and why Modern cannot be shown here (`None` when it can).
    pub look:&'a mut prefs::Look,
    pub look_blocker:Option<&'static str>,
    /// Modern's Glass slider, 0 (Clear) to 1 (Matte); the page that changes it also saves it.
    pub glass:&'a mut f32,
    /// Why Modern's blur is off this session (the slider then sets the tint only).
    pub blur_failure:Option<&'a str>,
    pub pack:Option<&'a LanguagePack>,
}

impl Cx<'_>{
    /// Polling interval: `active` when the window has focus, `idle` otherwise.
    pub fn poll_every(&self,active:std::time::Duration,idle:std::time::Duration)->std::time::Duration{if self.focused&&!self.power_saver{active}else{idle}}
}
