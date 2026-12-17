//! NetSec's look: the "Graphite & Iris" glass palette of the web build, Inter type (bundled), and egui styling.
use egui::{Color32,FontData,FontDefinitions,FontFamily,FontId,Margin,RichText,Shadow,Stroke,TextStyle,ThemePreference};
use std::sync::Arc;
pub use crate::prefs::GLASS_DEFAULT;

#[derive(Clone,Copy,Debug)]
pub struct Palette{
    pub bg:Color32,pub surface:Color32,pub raised:Color32,pub line:Color32,
    pub ink:Color32,pub muted:Color32,pub quiet:Color32,
    /// Placeholder text (egui 0.38 paints every TextEdit hint in `weak_text_color`), and the strength of resting nav
    /// labels: placeholders and resting tabs are states, not body text, so they stay distinct when body text is black.
    pub placeholder:Color32,pub rest:f32,
    pub accent:Color32,pub on_accent:Color32,pub accent_soft:Color32,
    pub teal:Color32,pub violet:Color32,pub positive:Color32,pub negative:Color32,
    pub warning:Color32,pub warning_bg:Color32,pub danger_bg:Color32,
    /// Glass materials (web `--glass-*`): nav tray / toggle fill, chrome / header band / dialog fill, the opaque
    /// fallback, the panel base fill and its 150-degree sheen, inset tint (fields, secondary buttons) and its hover.
    pub glass:Color32,pub glass_strong:Color32,pub glass_solid:Color32,pub panel:Color32,pub sheen:Color32,pub sheen_end:f32,
    pub tint:Color32,pub tint_hover:Color32,
    /// Edges: the top inset highlight, the bottom inset shade, hairline and strong borders.
    pub rim:Color32,pub rim_low:Color32,pub glass_line:Color32,pub line_strong:Color32,
    /// Shadows: the far soft drop and the 1-px near contact shadow.
    pub shadow:Color32,pub shadow_near:Color32,
    /// Quiet fills: soft blocks (key/value, JSON, chips, bubbles) and hover tint.
    pub soft:Color32,pub hover_tint:Color32,
    /// The nav lens fill (resting / gliding) and its top rim.
    pub lens:Color32,pub lens_moving:Color32,pub lens_rim:Color32,
    /// Segmented checked fill, chip checked / hover fills, nav tray during a page change.
    pub seg_checked:Color32,pub chip_on:Color32,pub chip_hover:Color32,pub nav_busy:Color32,
    /// Accent for filled controls (#4c54d4 in both themes) and rules (page heading, Home chapter line).
    pub accent_strong:Color32,pub rule:Color32,pub rule_strong:Color32,
    /// Error notice: border, fill, text.
    pub err_line:Color32,pub err_fill:Color32,pub err_ink:Color32,
    /// Window controls: minimise / maximise hues and the close gradient.
    pub wc_min:Color32,pub wc_max:Color32,pub wc_close_a:Color32,pub wc_close_b:Color32,
    /// Background: aurora orbs, the dot field, and dots lit by the pointer.
    pub orb_iris:Color32,pub orb_teal:Color32,pub orb_violet:Color32,pub dot:Color32,pub dot_hot:Color32,
    /// Fields and popups (aliases kept for egui visuals).
    pub field:Color32,pub popup:Color32,
}

const fn hex(v:u32)->Color32{Color32::from_rgb((v>>16) as u8,(v>>8) as u8,v as u8)}
/// `rgba(r,g,b,alpha)` as CSS writes it (unmultiplied).
const fn rgba(v:u32,alpha:f32)->Color32{Color32::from_rgba_unmultiplied_const((v>>16) as u8,(v>>8) as u8,v as u8,(alpha*255.0+0.5) as u8)}

/// The primary button's 135-degree gradient (both themes) and its hover variant: (offset, colour).
pub const PRIMARY:[(f32,Color32);3]=[(0.0,hex(0x696fdb)),(0.22,hex(0x4c54d4)),(1.0,hex(0x4145b3))];
pub const PRIMARY_HOVER:[(f32,Color32);3]=[(0.0,hex(0x7379dd)),(0.26,hex(0x4c54d4)),(1.0,hex(0x454abf))];

impl Palette{
    pub const LIGHT:Palette=Palette{bg:hex(0xeceef4),surface:hex(0xf7f8fb),raised:hex(0xffffff),line:rgba(0x141828,0.09),
        ink:hex(0x14161d),muted:hex(0x5a6072),quiet:hex(0x5e6476),placeholder:hex(0x5a6072),rest:0.74,accent:hex(0x4c54d4),on_accent:hex(0xffffff),accent_soft:hex(0xe2e4fb),
        teal:hex(0x2a9d93),violet:hex(0x7a5cf0),positive:hex(0x35744f),negative:hex(0xad4933),warning:hex(0x8a5a12),warning_bg:hex(0xfff2ea),danger_bg:hex(0xfbe9e4),
        glass:rgba(0xffffff,0.46),glass_strong:rgba(0xffffff,0.60),glass_solid:rgba(0xf9fafd,0.92),panel:rgba(0xffffff,0.46),sheen:rgba(0xffffff,0.40),sheen_end:0.42,
        tint:rgba(0xffffff,0.36),tint_hover:rgba(0xffffff,0.58),
        rim:rgba(0xffffff,0.90),rim_low:rgba(0x141828,0.06),glass_line:rgba(0x141828,0.09),line_strong:rgba(0x141828,0.15),
        shadow:rgba(0x1e2246,0.30),shadow_near:rgba(0x141828,0.04),soft:rgba(0x141828,0.04),hover_tint:rgba(0x141828,0.05),
        lens:rgba(0xffffff,0.60),lens_moving:rgba(0xffffff,0.66),lens_rim:rgba(0xffffff,0.95),
        seg_checked:rgba(0xd1d3f4,0.86),chip_on:rgba(0xd5d7f5,0.42),chip_hover:rgba(0xd8daf6,0.64),nav_busy:rgba(0xfafbfd,0.78),
        accent_strong:hex(0x4c54d4),rule:hex(0xc5c8d0),rule_strong:hex(0xb7bac1),
        err_line:hex(0xddb798),err_fill:hex(0xfff0e2),err_ink:hex(0x884d2d),
        wc_min:hex(0x2a8d84),wc_max:hex(0x5a5fd6),wc_close_a:hex(0xe0566f),wc_close_b:hex(0x9d2f63),
        orb_iris:rgba(0x5c66f0,0.30),orb_teal:rgba(0x3cbeaf,0.22),orb_violet:rgba(0xaa78f0,0.22),dot:rgba(0x181c2c,0.17),dot_hot:rgba(0x4c54d4,0.80),
        field:rgba(0xffffff,0.36),popup:rgba(0xf9fafd,0.97)};
    /// Legacy dark keeps its design (aurora, dot field, iris accent, text), on the same titanium grey-black as Modern
    /// dark in place of the old blue-black (owner, 16 Dec: "just change blue to same black"): page, surfaces, glass,
    /// lens, popups and rules.
    pub const DARK:Palette=Palette{bg:hex(0x131416),surface:hex(0x1c1d1f),raised:hex(0x232427),line:rgba(0xffffff,0.08),
        ink:hex(0xe8eaf1),muted:hex(0x9da3b4),quiet:hex(0x9298aa),placeholder:hex(0x9da3b4),rest:0.74,accent:hex(0x9ea5ff),on_accent:hex(0x131416),accent_soft:hex(0x1d2140),
        teal:hex(0x5fd3c6),violet:hex(0xb49bff),positive:hex(0x73b68c),negative:hex(0xf08067),warning:hex(0xf0b45e),warning_bg:hex(0x27160a),danger_bg:hex(0x2c1713),
        glass:rgba(0x242528,0.42),glass_strong:rgba(0x1f2023,0.58),glass_solid:rgba(0x1b1c1f,0.94),panel:rgba(0x1d1e21,0.44),sheen:rgba(0xffffff,0.075),sheen_end:0.40,
        tint:rgba(0xffffff,0.035),tint_hover:rgba(0xffffff,0.07),
        rim:rgba(0xffffff,0.12),rim_low:rgba(0x000000,0.45),glass_line:rgba(0xffffff,0.075),line_strong:rgba(0xffffff,0.13),
        shadow:rgba(0x000000,0.80),shadow_near:rgba(0x000000,0.40),soft:rgba(0xffffff,0.045),hover_tint:rgba(0xffffff,0.06),
        lens:rgba(0xd4d6d9,0.11),lens_moving:rgba(0xd4d6d9,0.14),lens_rim:rgba(0xffffff,0.36),
        seg_checked:rgba(0xb5bbff,0.29),chip_on:rgba(0x777dde,0.13),chip_hover:rgba(0x8287e1,0.20),nav_busy:rgba(0x1b1c1f,0.78),
        accent_strong:hex(0x4c54d4),rule:hex(0x333436),rule_strong:hex(0x76777a),
        err_line:hex(0xdeb796),err_fill:hex(0x261708),err_ink:hex(0xd6926f),
        wc_min:hex(0x6fd6ca),wc_max:hex(0xa3a9ff),wc_close_a:hex(0xff7d93),wc_close_b:hex(0xc84a8a),
        orb_iris:rgba(0x5c66f0,0.24),orb_teal:rgba(0x28aaa0,0.13),orb_violet:rgba(0x965ae6,0.16),dot:rgba(0xc8cee8,0.11),dot_hot:rgba(0x9ea5ff,0.90),
        field:rgba(0xffffff,0.035),popup:rgba(0x1b1c1f,0.97)};
    /// The Modern look (see-through window): the page is a tint over the desktop behind the window, which may be anything
    /// from pure white to pure black. Text colours are strengthened until every one keeps the 4.5:1 rule over the worst
    /// case (white behind the dark theme, black behind the light one; `contrast_ok_over_any_desktop`). The aurora is
    /// kept at 60 % and the dot field is dropped; the glass keeps its alpha. Light's page is a slightly deeper grey than
    /// Legacy's, and lets a little more through, so the desktop behind is not washed out (owner, 16 Dec).
    /// Running text is pure black (owner, 16 Dec: "normal text should be black"); headings keep their own colours and
    /// the accent and status colours stay. Hierarchy comes from size and weight. Only placeholders stay grey (a state),
    /// and ink, muted and quiet are set here so that a later Legacy edit cannot change Modern.
    pub const MODERN_LIGHT:Palette=Palette{bg:hex(0xe1e4ea),ink:hex(0x000000),muted:hex(0x000000),quiet:hex(0x000000),
        placeholder:hex(0x363a46),rest:1.0,accent:hex(0x2e3486),
        positive:hex(0x1f4630),negative:hex(0x672b1f),warning:hex(0x55370a),
        orb_iris:rgba(0x5c66f0,0.18),orb_teal:rgba(0x3cbeaf,0.13),orb_violet:rgba(0xaa78f0,0.13),dot:Color32::TRANSPARENT,dot_hot:Color32::TRANSPARENT,
        ..Palette::LIGHT};
    /// Modern dark is titanium grey-black (owner, 16 Dec): neutral page, surfaces, glass and popups (Legacy dark now shares
    /// them; they are repeated here so a later Legacy edit cannot change Modern), and a faint silver sheen in place of the
    /// iris and violet aurora. The iris accent stays.
    pub const MODERN_DARK:Palette=Palette{bg:hex(0x131416),surface:hex(0x1c1d1f),raised:hex(0x232427),
        ink:hex(0xebecee),muted:hex(0xc3c5c9),quiet:hex(0xc2c4c8),placeholder:hex(0xc3c5c9),accent:hex(0xbdc1ff),on_accent:hex(0x131416),
        positive:hex(0x9fd2b2),negative:hex(0xf9b7a8),warning:hex(0xf5c072),
        glass:rgba(0x242528,0.42),glass_strong:rgba(0x1f2023,0.58),glass_solid:rgba(0x1b1c1f,0.94),panel:rgba(0x1d1e21,0.44),
        lens:rgba(0xd4d6d9,0.11),lens_moving:rgba(0xd4d6d9,0.14),nav_busy:rgba(0x1b1c1f,0.78),popup:rgba(0x1b1c1f,0.97),
        seg_checked:rgba(0xc8cbd0,0.20),
        rule:hex(0x333436),rule_strong:hex(0x76777a),
        orb_iris:rgba(0xaeb0b3,0.07),orb_teal:rgba(0x8f9391,0.05),orb_violet:rgba(0x9c9a9f,0.05),dot:Color32::TRANSPARENT,dot_hot:Color32::TRANSPARENT,
        ..Palette::DARK};
    pub fn of(dark:bool,modern:bool)->Palette{
        match (dark,modern){(false,false)=>Palette::LIGHT,(true,false)=>Palette::DARK,(false,true)=>Palette::MODERN_LIGHT,(true,true)=>Palette::MODERN_DARK}
    }
}

/// The Modern page tint's opacity over the desktop at the default glass setting (the page colour at this alpha).
pub const TINT_DARK:f32=0.80;
pub const TINT_LIGHT:f32=0.74;
/// The tint at Clear (glass 0): most of the desktop shows through, unblurred.
pub const CLEAR_DARK:f32=0.40;
pub const CLEAR_LIGHT:f32=0.36;
/// The strongest blur of the desktop behind the window, in points (the Fluent acrylic recipe's 30), reached at the
/// default glass setting.
pub const BLUR_MAX:f32=30.0;

/// The page tint's opacity at glass amount `s` (0 Clear, 1 Matte): from the Clear tint to the default tint at
/// `GLASS_DEFAULT`, then on to opaque. Continuous, never thinning as `s` rises.
pub fn glass_tint(dark:bool,s:f32)->f32{
    let s=s.clamp(0.0,1.0);
    let (clear,tint)=if dark{(CLEAR_DARK,TINT_DARK)}else{(CLEAR_LIGHT,TINT_LIGHT)};
    if s>=GLASS_DEFAULT{tint+(1.0-tint)*(s-GLASS_DEFAULT)/(1.0-GLASS_DEFAULT)}else{clear+(tint-clear)*s/GLASS_DEFAULT}
}

/// The blur of the desktop behind the window at glass amount `s`, in points: none at Clear, rising (gently at first,
/// where small radii show most) to `BLUR_MAX` at the default, then held while the tint thickens toward Matte.
pub fn glass_blur(s:f32)->f32{
    let x=(s/GLASS_DEFAULT).clamp(0.0,1.0);
    BLUR_MAX*x*x.sqrt()
}

/// The active look, handed to every screen. `motion` is false when Windows asks for reduced motion (no tweens,
/// reveals or transitions); `saver` is true on battery (ambient motion such as the aurora drift and dot parallax stops,
/// but transitions still run, as in the web build).
///
/// `clear` is how far the page sees through to the desktop: 0 is the Legacy look (an opaque painted page), 1 the Modern
/// look (a tint over the desktop behind the window); it eases between the two when the look changes. The palette is Modern's
/// from halfway. `glass` is Modern's Glass slider, 0 (Clear) to 1 (Matte). `behind` is true while the blurred capture
/// of the screen behind the window is drawn fully under the page (see `capture`): the window is then opaque.
#[derive(Clone,Copy,Debug)]
pub struct Theme{pub dark:bool,pub p:Palette,pub motion:bool,pub saver:bool,pub clear:f32,pub glass:f32,pub behind:bool}

impl Theme{
    pub fn of(ctx:&egui::Context,motion:bool,saver:bool,clear:f32)->Self{
        let dark=ctx.theme()==egui::Theme::Dark;
        Self{dark,p:Palette::of(dark,clear>=0.5),motion,saver,clear,glass:GLASS_DEFAULT,behind:false}
    }
    /// The desktop itself shows through the window (Modern without the blur and short of Matte, or a change of look
    /// in progress).
    pub fn see_through(&self)->bool{self.clear>0.0&&self.page().a()<255&&!self.behind}
    /// The page colour the backdrop paints: opaque in Legacy, the theme tint over the desktop in Modern.
    pub fn page(&self)->Color32{page(self.dark,self.clear,self.glass)}
    /// Ambient motion (orb drift, parallax): only with motion allowed and not on battery.
    pub fn ambient(&self)->bool{self.motion&&!self.saver}
    /// Movement (offsets, scales, slides, lifts): only with motion allowed and not on battery. Without it, changes
    /// still cross-fade (`tween`), so feedback stays visible but nothing travels.
    pub fn moves(&self)->bool{self.motion&&!self.saver}
    /// Seconds for an opacity or colour tween: as asked with motion allowed, at most 0.15 s when motion is reduced
    /// (reduced motion means gentler, not none).
    pub fn tween(&self,seconds:f32)->f32{if self.motion{seconds}else{seconds.min(0.15)}}
}

/// Corner radii. Every box has the window's shape (Windows 11 rounds windows to 8 px), nothing is rounder than the
/// box that holds it, and where a shape sits closer to its container's edge than the container's radius, it is
/// concentric with it (inner radius = outer radius - inset).
pub mod radius{
    /// The Windows 11 window corner (DWMWCP_ROUND, platform.rs).
    pub const WINDOW:f32=8.0;
    /// Every box: cards, panels, insets, soft blocks, notices, dialogs, popups and tooltips.
    pub const BOX:f32=WINDOW;
    /// Every rectangular control (buttons, fields, selects, tags), and the floor for nested shapes.
    pub const CONTROL:f32=4.0;
    /// A capsule of height `h`.
    pub const fn pill(h:f32)->f32{h*0.5}
    /// The radius concentric with `outer` at `inset` from its edge, never below `CONTROL`.
    pub fn nested(outer:f32,inset:f32)->f32{(outer-inset).max(CONTROL)}
    /// `r` as egui's corner radius.
    pub fn cr(r:f32)->egui::CornerRadius{egui::CornerRadius::same(r.round().clamp(0.0,255.0) as u8)}
}

/// Spacing on a 4-pt grid. Paddings run from a box's outer edge (border included) to its content.
pub mod space{
    pub const XS:f32=4.0;pub const S:f32=8.0;pub const M:f32=12.0;pub const L:f32=16.0;pub const XL:f32=24.0;pub const XXL:f32=32.0;
    /// The page's side margin: 48, or 64 on a window at least 1500 wide (twice the gutter, or more).
    pub fn page_side(width:f32)->f32{if width>=1500.0{64.0}else{48.0}}
    /// The widest the content column grows.
    pub const MAX_WIDTH:f32=1600.0;
    /// Between sibling cards, and from the page header's rule to the first card.
    pub const GUTTER:f32=XL;
    /// From the last card to the footer rule.
    pub const FOOTER_GAP:f32=XXL;
    /// Card padding.
    pub const CARD:f32=28.0;
    /// Inset cards, and small inset cards.
    pub const INSET:f32=XL;pub const INSET_S:f32=L;
    /// Soft blocks and notices.
    pub const BLOCK:f32=M;
    /// Dialog padding.
    pub const DIALOG:f32=XL;
    /// A popup's padding around its options (border included).
    pub const POPUP:f32=XS;
    /// Text inset inside controls, and control heights.
    pub const CONTROL_X:f32=L;pub const CONTROL_H:f32=48.0;pub const CONTROL_H_COMPACT:f32=40.0;
    /// Between stacked controls.
    pub const STACK:f32=L;
}

/// The one fade for disabled controls (Apple dims disabled labels by alpha; WCAG 1.4.3 exempts inactive controls).
pub const DISABLED:f32=0.48;

/// Type scale (about 1.25 per step for running text; the display sizes follow the web build).
pub mod size{
    pub const SMALL:f32=12.0;pub const BODY:f32=13.5;pub const LEAD:f32=15.0;pub const H3:f32=20.0;pub const H2:f32=24.0;pub const H1:f32=34.0;pub const DISPLAY:f32=46.0;
    /// Page titles ("CSV analysis.").
    pub const PAGE:f32=56.0;
}

pub fn medium()->FontFamily{FontFamily::Name("medium".into())}
pub fn semibold()->FontFamily{FontFamily::Name("semibold".into())}
pub fn bold()->FontFamily{FontFamily::Name("bold".into())}
/// Inter Display (optical size 32) for headings.
pub fn display()->FontFamily{FontFamily::Name("display".into())}
pub fn display_bold()->FontFamily{FontFamily::Name("display-bold".into())}
pub fn display_heavy()->FontFamily{FontFamily::Name("display-heavy".into())}

/// Inter (bundled, SIL OFL; static instances of the web build's variable font), then Segoe UI and egui's fonts for
/// any glyph Inter lacks. Monospace: Consolas or Cascadia Mono.
pub fn install_fonts(ctx:&egui::Context){
    let mut fonts=FontDefinitions::default();
    let fallback=fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let mut add=|name:&str,bytes:&'static [u8]|{fonts.font_data.insert(name.into(),Arc::new(FontData::from_static(bytes)));};
    add("inter",include_bytes!("../assets/fonts/Inter-Regular.ttf"));
    add("inter-medium",include_bytes!("../assets/fonts/Inter-Medium.ttf"));
    add("inter-semibold",include_bytes!("../assets/fonts/Inter-SemiBold.ttf"));
    add("inter-bold",include_bytes!("../assets/fonts/Inter-Bold.ttf"));
    add("inter-display",include_bytes!("../assets/fonts/InterDisplay-SemiBold.ttf"));
    add("inter-display-bold",include_bytes!("../assets/fonts/InterDisplay-Bold.ttf"));
    add("inter-display-heavy",include_bytes!("../assets/fonts/InterDisplay-ExtraBold.ttf"));
    let windows=std::env::var_os("WINDIR").map(std::path::PathBuf::from).unwrap_or_else(||"C:\\Windows".into()).join("Fonts");
    let load=|name:&str|std::fs::read(windows.join(name)).ok();
    let mut tail=Vec::new();
    if let Some(bytes)=load("segoeui.ttf"){fonts.font_data.insert("segoe".into(),Arc::new(FontData::from_owned(bytes)));tail.push("segoe".to_string());}
    if let Some(bytes)=load("seguisym.ttf"){fonts.font_data.insert("segoe-symbol".into(),Arc::new(FontData::from_owned(bytes)));tail.push("segoe-symbol".to_string());}
    tail.extend(fallback);
    let chain=|first:&str|->Vec<String>{let mut v=vec![first.to_string()];v.extend(tail.iter().cloned());v};
    fonts.families.insert(FontFamily::Proportional,chain("inter"));
    fonts.families.insert(medium(),chain("inter-medium"));
    fonts.families.insert(semibold(),chain("inter-semibold"));
    fonts.families.insert(bold(),chain("inter-bold"));
    fonts.families.insert(display(),chain("inter-display"));
    fonts.families.insert(display_bold(),chain("inter-display-bold"));
    fonts.families.insert(display_heavy(),chain("inter-display-heavy"));
    // Consolas first: the web build's `ui-monospace, monospace` resolves to it in Chromium on Windows (0.55 em wide;
    // Cascadia Mono is 0.586 em and heavier).
    for name in ["consola.ttf","CascadiaMono.ttf"]{
        if let Some(bytes)=load(name){
            fonts.font_data.insert("mono".into(),Arc::new(FontData::from_owned(bytes)));
            fonts.families.entry(FontFamily::Monospace).or_default().insert(0,"mono".into());break;
        }
    }
    ctx.set_fonts(fonts);
}

/// The page colour at see-through amount `clear` (0 opaque, 1 the Modern tint for glass amount `glass`).
/// The colour moves from Legacy's page colour to Modern's as the alpha moves to the tint.
pub fn page(dark:bool,clear:f32,glass:f32)->Color32{
    let clear=clear.clamp(0.0,1.0);
    let (from,to,tint)=(Palette::of(dark,false).bg,Palette::of(dark,true).bg,glass_tint(dark,glass));
    let mix=|a:u8,b:u8|(a as f32+(b as f32-a as f32)*clear).round() as u8;
    let alpha=1.0-(1.0-tint)*clear;
    Color32::from_rgba_unmultiplied(mix(from.r(),to.r()),mix(from.g(),to.g()),mix(from.b(),to.b()),(alpha*255.0).round() as u8)
}

/// Applies the palette (Modern's when `modern`) to both egui themes and selects the saved preference.
pub fn apply(ctx:&egui::Context,preference:crate::prefs::Theme,modern:bool){
    for (theme,dark) in [(egui::Theme::Light,false),(egui::Theme::Dark,true)]{
        ctx.style_mut_of(theme,|style|style_for(style,Palette::of(dark,modern),dark));
    }
    ctx.set_theme(match preference{crate::prefs::Theme::System=>ThemePreference::System,crate::prefs::Theme::Light=>ThemePreference::Light,crate::prefs::Theme::Dark=>ThemePreference::Dark});
}

/// The egui theme a preference resolves to right now.
pub fn resolves_dark(ctx:&egui::Context,preference:crate::prefs::Theme)->bool{
    match preference{crate::prefs::Theme::Light=>false,crate::prefs::Theme::Dark=>true,
        crate::prefs::Theme::System=>ctx.system_theme().map_or(ctx.theme()==egui::Theme::Dark,|t|t==egui::Theme::Dark)}
}

fn style_for(style:&mut egui::Style,p:Palette,dark:bool){
    use TextStyle::*;
    style.text_styles=[(Small,FontId::proportional(size::SMALL)),(Body,FontId::proportional(size::BODY)),(Button,FontId::new(size::BODY,medium())),
        (Heading,FontId::new(size::H2,display())),(Monospace,FontId::monospace(13.0))].into();
    style.spacing.item_spacing=egui::vec2(10.0,10.0);
    style.spacing.button_padding=egui::vec2(14.0,10.0);
    style.spacing.interact_size.y=36.0;
    style.spacing.combo_height=320.0;
    // 7 + the 1-px stroke = 8 from a popup's edge to its content.
    style.spacing.menu_margin=Margin::same(7);
    style.spacing.scroll=egui::style::ScrollStyle{bar_width:8.0,floating:true,..egui::style::ScrollStyle::floating()};
    let v=&mut style.visuals;
    *v=if dark{egui::Visuals::dark()}else{egui::Visuals::light()};
    v.dark_mode=dark;
    v.panel_fill=p.bg;v.window_fill=p.popup;v.extreme_bg_color=p.tint;v.faint_bg_color=p.soft;
    v.text_edit_bg_color=Some(p.tint);
    v.override_text_color=Some(p.ink);v.weak_text_color=Some(p.placeholder);v.disabled_alpha=DISABLED;
    v.hyperlink_color=p.accent;v.warn_fg_color=p.warning;v.error_fg_color=p.negative;
    v.selection.bg_fill=if dark{rgba(0x7882ff,0.34)}else{rgba(0x5c66f0,0.22)};v.selection.stroke=Stroke::new(1.5,p.accent);
    v.window_corner_radius=radius::cr(radius::BOX);v.menu_corner_radius=radius::cr(radius::BOX);
    v.window_stroke=Stroke::new(1.0,p.glass_line);
    v.window_shadow=Shadow{offset:[0,18],blur:40,spread:0,color:p.shadow.gamma_multiply(0.5)};
    v.popup_shadow=Shadow{offset:[0,12],blur:30,spread:0,color:p.shadow.gamma_multiply(0.45)};
    v.collapsing_header_frame=false;
    let radius=radius::cr(radius::CONTROL);
    let w=&mut v.widgets;
    w.noninteractive.bg_fill=p.soft;w.noninteractive.weak_bg_fill=p.soft;w.noninteractive.bg_stroke=Stroke::new(1.0,p.glass_line);
    w.noninteractive.fg_stroke=Stroke::new(1.0,p.ink);w.noninteractive.corner_radius=radius;
    for (state,fill,stroke) in [(&mut w.inactive,p.tint,p.line_strong),(&mut w.hovered,p.tint_hover,p.accent.gamma_multiply(0.4)),(&mut w.active,p.tint_hover,p.accent.gamma_multiply(0.7)),(&mut w.open,p.tint_hover,p.accent.gamma_multiply(0.7))]{
        state.bg_fill=fill;state.weak_bg_fill=fill;state.bg_stroke=Stroke::new(1.0,stroke);state.fg_stroke=Stroke::new(1.4,p.ink);state.corner_radius=radius;state.expansion=0.0;
    }
    v.text_cursor.stroke=Stroke::new(2.0,p.accent);
}

/// Text helpers so screens share one type scale. Headings use Inter Display with the web build's tight tracking.
/// A heading: Medium weight with tight tracking below 32 px (panel titles, card titles), Inter Display SemiBold above.
pub fn title(text:impl Into<String>,size:f32)->RichText{
    let family=if size>=32.0{display()}else{medium()};
    RichText::new(text).family(family).size(size).extra_letter_spacing(tracking(size))
}
/// Letter spacing (the web build: -.045em page titles, about -.03em for 20-30 px headings).
pub fn tracking(size:f32)->f32{
    if size>=size::PAGE{-0.045*size}else if size>=19.0{-0.032*size}else if size>=16.0{-0.018*size}else{0.0}
}
/// A small uppercase label with .16em tracking (the web build's eyebrows: "COMPARE / EXPLAIN / UNDERSTAND").
pub fn eyebrow(text:&str,t:&Theme)->RichText{
    RichText::new(text.to_uppercase()).family(bold()).size(11.0).extra_letter_spacing(11.0*0.16).color(t.p.muted)
}
pub fn body(text:impl Into<String>)->RichText{RichText::new(text).size(size::BODY)}
pub fn lead(text:impl Into<String>,t:&Theme)->RichText{RichText::new(text).size(size::LEAD).color(t.p.muted)}
pub fn muted(text:impl Into<String>,t:&Theme)->RichText{RichText::new(text).size(size::BODY).color(t.p.muted)}
pub fn small(text:impl Into<String>,t:&Theme)->RichText{RichText::new(text).size(size::SMALL).color(t.p.quiet)}
pub fn mono(text:impl Into<String>,t:&Theme)->RichText{RichText::new(text).monospace().size(12.5).color(t.p.muted)}

/// The page's content margins for a window `width` wide: the side margin on both sides (shared with the header, so the
/// wordmark, the nav and the cards keep one edge) and a gutter below the footer.
pub fn page_margin(width:f32)->Margin{
    let side=space::page_side(width) as i8;
    Margin{left:side,right:side,top:0,bottom:space::GUTTER as i8}
}

/// WCAG relative-luminance contrast ratio.
pub fn contrast(a:Color32,b:Color32)->f32{
    fn lum(c:Color32)->f32{
        let ch=|v:u8|{let s=v as f32/255.0;if s<=0.03928{s/12.92}else{((s+0.055)/1.055).powf(2.4)}};
        0.2126*ch(c.r())+0.7152*ch(c.g())+0.0722*ch(c.b())
    }
    let (x,y)=(lum(a),lum(b));(x.max(y)+0.05)/(x.min(y)+0.05)
}

#[cfg(test)]mod tests{
    use super::*;
    /// Text must stay legible where it is actually drawn: every text colour on the page, panels (with their sheen,
    /// also over the aurora at half strength), glass, insets and tints; ink on the selected nav lens, segment and chip;
    /// ink and muted on bare aurora. The accent is used on the bare aurora only for large text and glyphs (3:1).
    #[test]fn contrast_ok(){
        for p in [Palette::LIGHT,Palette::DARK]{
            let orb=p.bg.blend(p.orb_iris.gamma_multiply(0.5));
            let on=|base:Color32,layers:&[Color32]|layers.iter().fold(base,|c,l|c.blend(*l));
            let content=[p.bg,p.surface,p.raised,on(p.bg,&[p.panel,p.sheen]),on(orb,&[p.panel,p.sheen]),on(p.bg,&[p.glass]),on(orb,&[p.glass]),
                on(p.bg,&[p.glass_strong]),on(p.bg,&[p.tint]),on(p.bg,&[p.tint_hover]),on(p.bg,&[p.panel,p.tint])];
            for bg in content{
                for (name,fg) in [("ink",p.ink),("muted",p.muted),("quiet",p.quiet),("placeholder",p.placeholder),("accent",p.accent),("positive",p.positive),("negative",p.negative)]{
                    assert!(contrast(fg,bg)>=4.5,"{name} on {bg:?}: {:.2}",contrast(fg,bg));
                }
            }
            for (name,fg) in [("ink",p.ink),("muted",p.muted)]{assert!(contrast(fg,orb)>=4.5,"{name} on the aurora: {:.2}",contrast(fg,orb));}
            assert!(contrast(p.accent,orb)>=3.0);
            for bg in [on(p.bg,&[p.tint,p.seg_checked]),on(p.bg,&[p.panel,p.chip_on]),on(p.bg,&[p.tint,p.lens]),on(orb,&[p.tint,p.lens])]{
                assert!(contrast(p.ink,bg)>=4.5,"ink on {bg:?}: {:.2}",contrast(p.ink,bg));
            }
            assert!(contrast(p.on_accent,p.accent)>=4.5);
            // The 135-degree gradient's pale first stop is a corner highlight: with the label padded in from the left
            // edge, the earliest glyph sits at about 10 % along the gradient.
            for g in [PRIMARY,PRIMARY_HOVER]{
                let (a,b)=(g[0],g[1]);let k=(0.1-a.0)/(b.0-a.0);
                let lerp=|x:u8,y:u8|(x as f32+(y as f32-x as f32)*k).round() as u8;
                let first=Color32::from_rgb(lerp(a.1.r(),b.1.r()),lerp(a.1.g(),b.1.g()),lerp(a.1.b(),b.1.b()));
                for stop in [first,g[1].1,g[2].1]{assert!(contrast(Color32::WHITE,stop)>=4.5,"white on {stop:?}: {:.2}",contrast(Color32::WHITE,stop));}
            }
            assert!(contrast(p.err_ink,p.err_fill)>=4.5);
            assert!(contrast(p.warning,p.warning_bg)>=4.5);
        }
    }
    /// The Modern look keeps the same rules with the desktop showing through: the page is the tint over the worst case
    /// behind the window (pure white under the dark theme, pure black under the light one), the aurora at its Modern
    /// strength, and every surface built on that. It holds from the default glass setting up to Matte (blurring a
    /// plain white or black screen leaves it white or black, so the blur gives no credit).
    #[test]fn contrast_ok_over_any_desktop(){
        for (dark,p,worst,glass) in [false,true].into_iter().flat_map(|dark|[GLASS_DEFAULT,0.7,0.85,1.0].map(move|g|(dark,g)))
            .map(|(dark,g)|if dark{(true,Palette::MODERN_DARK,Color32::WHITE,g)}else{(false,Palette::MODERN_LIGHT,Color32::BLACK,g)}){
            let on=|base:Color32,layers:&[Color32]|layers.iter().fold(base,|c,l|c.blend(*l));
            let bare=worst.blend(page(dark,1.0,glass));
            assert_eq!(page(dark,0.0,glass),Palette::of(dark,false).bg,"Legacy's page is its opaque page colour");
            let [r,g,b,_]=page(dark,1.0,glass).to_srgba_unmultiplied();
            assert!([(r,p.bg.r()),(g,p.bg.g()),(b,p.bg.b())].iter().all(|(x,y)|(*x as i32-*y as i32).abs()<=1),"Modern's page is its own page colour, as a tint");
            // The aurora at its full strength: the centre of an orb, where it is densest.
            let orb=bare.blend(p.orb_iris);
            let content=[bare,on(bare,&[p.panel,p.sheen]),on(orb,&[p.panel,p.sheen]),on(bare,&[p.glass]),on(orb,&[p.glass]),
                on(bare,&[p.glass_strong]),on(bare,&[p.tint]),on(bare,&[p.tint_hover]),on(bare,&[p.panel,p.tint])];
            for bg in content{
                for (name,fg) in [("ink",p.ink),("muted",p.muted),("quiet",p.quiet),("placeholder",p.placeholder),("accent",p.accent),("positive",p.positive),("negative",p.negative),("warning",p.warning)]{
                    assert!(contrast(fg,bg)>=4.5,"dark {dark} glass {glass}: {name} on {bg:?}: {:.2}",contrast(fg,bg));
                }
            }
            for (name,fg) in [("ink",p.ink),("muted",p.muted)]{assert!(contrast(fg,orb)>=4.5,"dark {dark} glass {glass}: {name} on the aurora: {:.2}",contrast(fg,orb));}
            for bg in [on(bare,&[p.tint,p.seg_checked]),on(bare,&[p.panel,p.chip_on]),on(bare,&[p.tint,p.lens]),on(orb,&[p.tint,p.lens])]{
                assert!(contrast(p.ink,bg)>=4.5,"dark {dark} glass {glass}: ink on {bg:?}: {:.2}",contrast(p.ink,bg));
            }
        }
    }
    /// Modern light's running text is pure black (owner, 16 Dec); placeholders stay distinct from typed text; Legacy and
    /// both dark palettes are untouched.
    #[test]fn modern_light_text_is_black(){
        let p=Palette::MODERN_LIGHT;
        for (name,c) in [("ink",p.ink),("muted",p.muted),("quiet",p.quiet)]{assert_eq!(c,Color32::BLACK,"{name}");}
        assert_eq!(p.rest,1.0,"resting nav labels are full strength");
        assert!(contrast(p.placeholder,p.ink)>=1.5,"placeholders stay distinct from typed text: {:.2}",contrast(p.placeholder,p.ink));
        assert_eq!((Palette::LIGHT.ink,Palette::LIGHT.muted,Palette::LIGHT.quiet),(hex(0x14161d),hex(0x5a6072),hex(0x5e6476)),"Legacy light unchanged");
        for q in [Palette::LIGHT,Palette::DARK,Palette::MODERN_DARK]{assert_eq!(q.placeholder,q.muted);assert_eq!(q.rest,0.74);}
        // The accent and status colours are theme colours, not running text, and stay coloured.
        for c in [p.accent,p.positive,p.negative,p.warning]{assert_ne!(c,Color32::BLACK);}
    }
    /// The geometry tokens: a 4-pt grid, every box the window's shape, and the concentric pairs hold.
    #[test]fn geometry_tokens_are_consistent(){
        for v in [space::XS,space::S,space::M,space::L,space::XL,space::XXL,space::GUTTER,space::FOOTER_GAP,space::CARD,space::INSET,
            space::INSET_S,space::BLOCK,space::DIALOG,space::POPUP,space::CONTROL_X,space::CONTROL_H,space::CONTROL_H_COMPACT,space::STACK,
            radius::WINDOW,radius::BOX,radius::CONTROL]{
            assert_eq!(v%4.0,0.0,"{v} is off the 4-pt grid");
        }
        assert_eq!(radius::BOX,radius::WINDOW,"every box has the window's corner");
        assert_eq!(radius::nested(radius::BOX,space::POPUP),radius::CONTROL,"popup options are concentric with the popup");
        assert_eq!(radius::nested(radius::WINDOW,space::XS),radius::CONTROL,"title-bar pills are concentric with the window corner");
        assert_eq!(radius::nested(radius::BOX,space::CARD),radius::CONTROL,"a deep inset never goes below the control radius");
        assert!(radius::CONTROL<=radius::BOX);
        assert_eq!(space::page_side(1499.0),2.0*space::GUTTER);assert_eq!(space::page_side(1500.0),64.0);
    }
    /// Reduced motion keeps short cross-fades and drops movement; power saver drops movement too.
    #[test]fn reduced_motion_fades_without_moving(){
        let t=|motion:bool,saver:bool|Theme{dark:false,p:Palette::LIGHT,motion,saver,clear:0.0,glass:GLASS_DEFAULT,behind:false};
        assert_eq!(t(true,false).tween(0.35),0.35);assert!(t(true,false).moves());
        assert_eq!(t(false,false).tween(0.35),0.15);assert_eq!(t(false,false).tween(0.1),0.1);assert!(!t(false,false).moves());
        assert!(!t(true,true).moves(),"power saver stops movement");
    }
    /// Dark is titanium grey-black in both looks (owner, 16 Dec): Modern's page, surfaces, glass and popups carry no blue
    /// cast, and Legacy dark shares them.
    #[test]fn dark_is_neutral_titanium(){
        let p=Palette::MODERN_DARK;
        for (name,c) in [("bg",p.bg),("surface",p.surface),("raised",p.raised),("glass",p.glass),("glass_strong",p.glass_strong),("glass_solid",p.glass_solid),
            ("panel",p.panel),("popup",p.popup),("nav_busy",p.nav_busy),("lens",p.lens),("ink",p.ink),("muted",p.muted),("rule",p.rule),
            ("orb_iris",p.orb_iris),("orb_teal",p.orb_teal),("orb_violet",p.orb_violet)]{
            // Faint colours are stored premultiplied, so their recovered hue is only as exact as 255 / alpha.
            let [r,g,b,a]=c.to_srgba_unmultiplied();let slack=6+255/a.max(1) as i32;
            assert!(b as i32-r as i32<=slack&&(r as i32-g as i32).abs()<=slack&&(g as i32-b as i32).abs()<=slack,"{name} {c:?} is tinted");
        }
        // Legacy dark sits on the same titanium black (owner, 16 Dec), keeping its own text, accent and aurora.
        let (l,m)=(Palette::DARK,Palette::MODERN_DARK);
        for (name,a,b) in [("bg",l.bg,m.bg),("surface",l.surface,m.surface),("raised",l.raised,m.raised),("glass",l.glass,m.glass),
            ("glass_strong",l.glass_strong,m.glass_strong),("glass_solid",l.glass_solid,m.glass_solid),("panel",l.panel,m.panel),
            ("popup",l.popup,m.popup),("nav_busy",l.nav_busy,m.nav_busy),("lens",l.lens,m.lens),("rule",l.rule,m.rule)]{
            assert_eq!(a,b,"Legacy dark {name} is Modern's titanium");
        }
        assert_eq!(l.orb_iris,rgba(0x5c66f0,0.24),"Legacy keeps its aurora");
    }
    /// The look eases: the page's alpha moves monotonically from opaque to the tint.
    #[test]fn page_eases_from_opaque_to_the_tint(){
        for dark in [false,true]{
            for glass in [0.0,GLASS_DEFAULT,1.0]{
                let alphas:Vec<u8>=(0..=10).map(|k|page(dark,k as f32/10.0,glass).a()).collect();
                assert_eq!(alphas[0],255);assert!(alphas.windows(2).all(|w|w[1]<=w[0]));
                assert_eq!(alphas[10],(glass_tint(dark,glass)*255.0).round() as u8);
            }
            assert_eq!(page(dark,1.0,GLASS_DEFAULT).a(),((if dark{TINT_DARK}else{TINT_LIGHT})*255.0).round() as u8);
        }
    }
    /// The Glass slider (owner, 16 Dec): Clear, through Blur, to Matte, at any percentage. The tint never thins as the
    /// slider rises and has no jumps; the blur grows to its maximum at the default and holds there.
    #[test]fn glass_runs_from_clear_through_blur_to_matte(){
        for dark in [false,true]{
            let tint=|s:f32|glass_tint(dark,s);
            assert_eq!(tint(0.0),if dark{CLEAR_DARK}else{CLEAR_LIGHT});
            assert_eq!(tint(GLASS_DEFAULT),if dark{TINT_DARK}else{TINT_LIGHT});
            assert_eq!(tint(1.0),1.0);
            assert_eq!((tint(-1.0),tint(2.0)),(tint(0.0),1.0),"out of range clamps");
            let steps:Vec<f32>=(0..=1000).map(|k|tint(k as f32/1000.0)).collect();
            assert!(steps.windows(2).all(|w|w[1]>=w[0]&&w[1]-w[0]<0.002),"monotonic and continuous");
        }
        assert_eq!(glass_blur(0.0),0.0);
        assert_eq!((glass_blur(GLASS_DEFAULT),glass_blur(0.8),glass_blur(1.0)),(BLUR_MAX,BLUR_MAX,BLUR_MAX));
        let steps:Vec<f32>=(0..=1000).map(|k|glass_blur(k as f32/1000.0)).collect();
        assert!(steps.windows(2).all(|w|w[1]>=w[0]&&w[1]-w[0]<0.1),"monotonic and continuous");
        // Matte shows nothing through; Clear and the default do.
        let t=|clear:f32,glass:f32|Theme{dark:true,p:Palette::MODERN_DARK,motion:true,saver:false,clear,glass,behind:false};
        assert!(!t(1.0,1.0).see_through());assert!(t(1.0,0.0).see_through());assert!(t(1.0,GLASS_DEFAULT).see_through());
        assert!(!t(0.0,GLASS_DEFAULT).see_through(),"Legacy");
        assert!(!Theme{behind:true,..t(1.0,GLASS_DEFAULT)}.see_through(),"the blurred capture makes the window opaque");
    }
}
