//! The setup window: Welcome → Progress → Done (or a plain-language error with Retry), and the uninstall pages.
use crate::fetch::{Config, Failure, Fetcher, Source};
use crate::install::{self, OldInstall, Plan, Report};
use crate::job::{Job, Stage};
use crate::payload::Payload;
use crate::platform::{self, Folder, Windows};
use crate::Args;
use egui::{Align, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Layout, RichText, Stroke, Vec2};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

struct Palette {
    bg: Color32,
    surface: Color32,
    line: Color32,
    ink: Color32,
    muted: Color32,
    accent: Color32,
    on_accent: Color32,
    negative: Color32,
}

// The app's colours (crates/desktop/src/theme.rs): light page and iris accent; titanium dark.
const LIGHT: Palette = Palette {
    bg: Color32::from_rgb(0xec, 0xee, 0xf4),
    surface: Color32::from_rgb(0xf9, 0xfa, 0xfd),
    line: Color32::from_rgb(0xd5, 0xd8, 0xe0),
    ink: Color32::from_rgb(0x00, 0x00, 0x00),
    muted: Color32::from_rgb(0x3d, 0x41, 0x4d),
    accent: Color32::from_rgb(0x4c, 0x54, 0xd4),
    on_accent: Color32::WHITE,
    negative: Color32::from_rgb(0xad, 0x49, 0x33),
};
const DARK: Palette = Palette {
    bg: Color32::from_rgb(0x13, 0x14, 0x16),
    surface: Color32::from_rgb(0x1c, 0x1d, 0x1f),
    line: Color32::from_rgb(0x33, 0x34, 0x36),
    ink: Color32::from_rgb(0xeb, 0xec, 0xee),
    muted: Color32::from_rgb(0xc3, 0xc5, 0xc9),
    accent: Color32::from_rgb(0xbd, 0xc1, 0xff),
    on_accent: Color32::from_rgb(0x13, 0x14, 0x16),
    negative: Color32::from_rgb(0xf9, 0xb7, 0xa8),
};

enum Outcome {
    Installed(Report),
    Removed,
    Failed(Failure),
}

#[derive(Clone, Copy, PartialEq)]
enum Halt {
    None,
    Pause,
    Stop,
}

enum Page {
    Welcome,
    Working,
    Paused,
    Stopped,
    Done(Report),
    Failed(String),
    Fatal(String),
    Confirm,
    Removed,
}

pub struct SetupApp {
    args: Args,
    payload: Option<Payload>,
    source: Source,
    page: Page,
    dir_text: String,
    desktop: bool,
    remove_data: bool,
    old: Option<OldInstall>,
    current: Option<(PathBuf, String)>,
    cache: PathBuf,
    job: Option<Job>,
    halt: Halt,
    outcome: Arc<Mutex<Option<Outcome>>>,
}

fn fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let add = |fonts: &mut FontDefinitions, name: &str, bytes: &'static [u8]| {
        fonts.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
    };
    add(&mut fonts, "Inter", include_bytes!("../../desktop/assets/fonts/Inter-Regular.ttf"));
    add(&mut fonts, "InterSemi", include_bytes!("../../desktop/assets/fonts/Inter-SemiBold.ttf"));
    add(&mut fonts, "InterDisplay", include_bytes!("../../desktop/assets/fonts/InterDisplay-Bold.ttf"));
    fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "Inter".into());
    fonts.families.insert(FontFamily::Name("semi".into()), vec!["InterSemi".into(), "Inter".into()]);
    fonts.families.insert(FontFamily::Name("display".into()), vec!["InterDisplay".into(), "Inter".into()]);
    ctx.set_fonts(fonts);
}

fn visuals(dark: bool) -> egui::Visuals {
    let p = if dark { &DARK } else { &LIGHT };
    let mut v = if dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.panel_fill = p.bg;
    v.window_fill = p.surface;
    v.extreme_bg_color = p.surface;
    v.override_text_color = Some(p.ink);
    v.hyperlink_color = p.accent;
    v.selection.bg_fill = p.accent;
    v.selection.stroke = Stroke::new(1.0, p.on_accent);
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.noninteractive] {
        w.corner_radius = CornerRadius::same(8);
    }
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, p.line);
    v.widgets.inactive.weak_bg_fill = p.surface;
    v.widgets.inactive.bg_fill = p.surface;
    v.widgets.hovered.weak_bg_fill = p.surface;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    v
}

fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.0} KB", (b / 1e3).max(1.0))
    }
}

fn time_left(seconds: u64) -> String {
    match seconds {
        0..=59 => format!("about {seconds} s left"),
        60..=3599 => format!("about {} min left", seconds.div_ceil(60)),
        _ => format!("about {:.1} h left", seconds as f64 / 3600.0),
    }
}

fn same_drive(a: &Path, b: &Path) -> bool {
    let root = |p: &Path| p.components().next().map(|c| c.as_os_str().to_string_lossy().to_lowercase());
    root(a) == root(b)
}

const NO_PAYLOAD: &str = "This copy of setup was built without a download description. Run it with --source <folder holding the parts and payload.json>.";

/// The compiled-in description, or in a development build `payload.json` from the `--source` folder.
fn resolve_payload(args: &Args) -> Result<Option<Payload>, String> {
    if let Some(payload) = Payload::embedded()? {
        return Ok(Some(payload));
    }
    let Some(folder) = &args.source else { return Ok(None) };
    let file = folder.join("payload.json");
    fs::read(&file).map_err(|e| e.to_string()).and_then(|b| Payload::parse(&b)).map_err(|e| format!("{}: {e}", file.display()))
}

fn local_app_data() -> PathBuf {
    platform::known_folder(Folder::LocalAppData).unwrap_or_else(std::env::temp_dir)
}

fn default_dir(args: &Args, current: Option<&(PathBuf, String)>) -> PathBuf {
    args.dir.clone().or_else(|| current.map(|(d, _)| d.clone())).unwrap_or_else(|| local_app_data().join("Programs").join("NetSec"))
}

fn cache_dir(payload: Option<&Payload>) -> PathBuf {
    local_app_data().join("NetSec").join("Setup").join(payload.map_or("dev", |p| p.app_version.as_str()))
}

/// `--quiet` install: no window; returns the process exit code and writes the outcome to `--log` if given.
pub fn quiet_install(args: &Args) -> i32 {
    let result = (|| -> Result<Report, String> {
        let payload = resolve_payload(args)?.ok_or(NO_PAYLOAD)?;
        let current = platform::current_install();
        let dir = default_dir(args, current.as_ref());
        let source = args.source.clone().map(Source::Folder).unwrap_or(Source::GitHub);
        let old = platform::old_installs().into_iter().next();
        match run_install(&payload, source, &dir, old, !args.no_desktop, &cache_dir(Some(&payload)), &Job::detached()) {
            Outcome::Installed(report) => Ok(report),
            Outcome::Failed(failure) => Err(failure.message()),
            Outcome::Removed => Err("unexpected outcome".into()),
        }
    })();
    let (code, text) = match result {
        Ok(report) => (0, format!("installed{}\n{}", if report.model_kept.is_some() { " (language model kept)" } else { "" }, report.notes.join("\n"))),
        Err(message) => (1, format!("failed: {message}\n")),
    };
    if let Some(log) = &args.log {
        let _ = fs::write(log, text);
    }
    code
}

fn data_dir() -> Option<PathBuf> {
    platform::known_folder(Folder::RoamingAppData).map(|p| p.join("NetSec"))
}

impl SetupApp {
    pub fn new(cc: &eframe::CreationContext<'_>, args: Args) -> Self {
        fonts(&cc.egui_ctx);
        cc.egui_ctx.set_visuals_of(egui::Theme::Dark, visuals(true));
        cc.egui_ctx.set_visuals_of(egui::Theme::Light, visuals(false));
        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            cc.egui_ctx.style_mut_of(theme, |s| {
                s.spacing.item_spacing = Vec2::new(10.0, 10.0);
                s.spacing.button_padding = Vec2::new(16.0, 8.0);
                s.spacing.interact_size.y = 32.0;
            });
        }
        let mut page = Page::Welcome;
        let source = args.source.clone().map(Source::Folder).unwrap_or(Source::GitHub);
        let payload = match resolve_payload(&args) {
            Ok(payload) => payload,
            Err(message) => {
                page = Page::Fatal(message);
                None
            }
        };
        if payload.is_none() && !args.uninstall && matches!(page, Page::Welcome) {
            page = Page::Fatal(NO_PAYLOAD.into());
        }
        let current = platform::current_install();
        let old = platform::old_installs().into_iter().next();
        let dir = default_dir(&args, current.as_ref());
        let cache = cache_dir(payload.as_ref());
        if args.uninstall {
            page = Page::Confirm;
        }
        Self {
            args,
            payload,
            source,
            page,
            dir_text: dir.display().to_string(),
            desktop: true,
            remove_data: false,
            old,
            current,
            cache,
            job: None,
            halt: Halt::None,
            outcome: Arc::new(Mutex::new(None)),
        }
    }

    fn dir(&self) -> PathBuf {
        PathBuf::from(self.dir_text.trim())
    }

    fn start(&mut self, ctx: &egui::Context, uninstall: bool) {
        let repaint = ctx.clone();
        let job = Job::new(move || repaint.request_repaint());
        self.job = Some(job.clone());
        self.halt = Halt::None;
        self.page = Page::Working;
        let out = self.outcome.clone();
        let wake = ctx.clone();
        let dir = self.dir();
        if uninstall {
            let remove_data = self.remove_data;
            std::thread::Builder::new()
                .name("netsec-uninstall".into())
                .spawn(move || {
                    let outcome = run_uninstall(&dir, remove_data, &job);
                    *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
                    wake.request_repaint();
                })
                .expect("start the uninstall worker");
            return;
        }
        let Some(payload) = self.payload.clone() else { return };
        let (source, old, desktop, cache) = (self.source.clone(), self.old.clone(), self.desktop, self.cache.clone());
        std::thread::Builder::new()
            .name("netsec-setup".into())
            .spawn(move || {
                let outcome = run_install(&payload, source, &dir, old, desktop, &cache, &job);
                *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
                wake.request_repaint();
            })
            .expect("start the setup worker");
    }

    fn collect(&mut self) {
        let Some(outcome) = self.outcome.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
        self.job = None;
        self.page = match (outcome, self.halt) {
            (Outcome::Installed(report), _) => Page::Done(report),
            (Outcome::Removed, _) => Page::Removed,
            (Outcome::Failed(Failure::Cancelled), Halt::Pause) => Page::Paused,
            (Outcome::Failed(Failure::Cancelled), _) => Page::Stopped,
            (Outcome::Failed(failure), _) => Page::Failed(failure.message()),
        };
    }

    fn busy_with_swap(&self) -> bool {
        matches!(&self.page, Page::Working) && self.job.as_ref().is_some_and(|j| matches!(j.status().stage, Stage::Replacing | Stage::Finishing | Stage::Removing))
    }
}

fn heading(ui: &mut egui::Ui, p: &Palette, title: &str, subtitle: &str) {
    ui.label(RichText::new(title).font(FontId::new(28.0, FontFamily::Name("display".into()))).color(p.ink));
    if !subtitle.is_empty() {
        ui.label(RichText::new(subtitle).size(14.5).color(p.muted));
    }
    ui.add_space(14.0);
}

fn primary(ui: &mut egui::Ui, p: &Palette, text: &str, enabled: bool) -> bool {
    let button = egui::Button::new(RichText::new(text).font(FontId::new(14.5, FontFamily::Name("semi".into()))).color(p.on_accent)).fill(p.accent).min_size(Vec2::new(128.0, 36.0));
    ui.add_enabled(enabled, button).clicked()
}

fn secondary(ui: &mut egui::Ui, text: &str) -> bool {
    ui.add(egui::Button::new(RichText::new(text).size(14.5)).min_size(Vec2::new(96.0, 36.0))).clicked()
}

fn card(ui: &mut egui::Ui, p: &Palette, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().fill(p.surface).stroke(Stroke::new(1.0, p.line)).corner_radius(CornerRadius::same(10)).inner_margin(16).show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui)
    });
}

impl eframe::App for SetupApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        self.collect();
        if ctx.input(|i| i.viewport().close_requested()) {
            if self.busy_with_swap() {
                // Replacing folders and writing shortcuts takes seconds; stopping halfway helps nobody.
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            } else if let Some(job) = &self.job {
                job.cancel();
            }
        }
        let dark = ui.visuals().dark_mode;
        let p = if dark { &DARK } else { &LIGHT };
        let mut action: Option<Box<dyn FnOnce(&mut SetupApp, &egui::Context)>> = None;
        egui::Panel::bottom("buttons").frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin { left: 28, right: 28, top: 8, bottom: 22 })).show_separator_line(false).show(ui, |ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| match &self.page {
                Page::Welcome => {
                    let refused = install::refuse_target(&self.dir(), self.old.as_ref());
                    let enough = self.space_problem().is_none();
                    let verb = if self.current.is_some() { "Update" } else { "Install" };
                    if primary(ui, p, verb, refused.is_none() && enough) {
                        action = Some(Box::new(|app, ctx| app.start(ctx, false)));
                    }
                    if secondary(ui, "Cancel") {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                Page::Working => {
                    let stage = self.job.as_ref().map(|j| j.status().stage).unwrap_or_default();
                    let can_stop = !matches!(stage, Stage::Replacing | Stage::Finishing | Stage::Removing);
                    if ui.add_enabled(can_stop, egui::Button::new(RichText::new("Cancel").size(14.5)).min_size(Vec2::new(96.0, 36.0))).clicked() {
                        action = Some(Box::new(|app, _| {
                            app.halt = Halt::Stop;
                            if let Some(job) = &app.job {
                                job.cancel();
                            }
                        }));
                    }
                    if matches!(stage, Stage::Downloading) && secondary(ui, "Pause") {
                        action = Some(Box::new(|app, _| {
                            app.halt = Halt::Pause;
                            if let Some(job) = &app.job {
                                job.cancel();
                            }
                        }));
                    }
                }
                Page::Paused => {
                    if primary(ui, p, "Resume", true) {
                        action = Some(Box::new(|app, ctx| app.start(ctx, false)));
                    }
                    if secondary(ui, "Close") {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                Page::Stopped => {
                    if secondary(ui, "Close") {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    if self.cache.exists() && secondary(ui, "Delete downloaded files") {
                        action = Some(Box::new(|app, _| {
                            let _ = fs::remove_dir_all(&app.cache);
                        }));
                    }
                    if secondary(ui, "Back") {
                        action = Some(Box::new(|app, _| app.page = Page::Welcome));
                    }
                }
                Page::Done(_) => {
                    if primary(ui, p, "Start NetSec", true) {
                        let dir = self.dir();
                        action = Some(Box::new(move |_, ctx| {
                            let _ = platform::launch(&dir);
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }));
                    }
                    if secondary(ui, "Close") {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                Page::Failed(_) => {
                    let uninstall = self.args.uninstall;
                    if primary(ui, p, "Retry", true) {
                        action = Some(Box::new(move |app, ctx| app.start(ctx, uninstall)));
                    }
                    if secondary(ui, "Close") {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                Page::Fatal(_) | Page::Removed => {
                    if primary(ui, p, "Close", true) {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                Page::Confirm => {
                    if primary(ui, p, "Remove", true) {
                        action = Some(Box::new(|app, ctx| app.start(ctx, true)));
                    }
                    if secondary(ui, "Cancel") {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            });
        });
        egui::CentralPanel::default().frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin { left: 28, right: 28, top: 26, bottom: 8 })).show(ui, |ui| {
            let version = self.payload.as_ref().map(|p| p.app_version.clone()).unwrap_or_default();
            match &self.page {
                Page::Welcome => self.welcome(ui, p, &version),
                Page::Working => self.working(ui, p),
                Page::Paused => {
                    heading(ui, p, "Download paused", "Setup continues from where it stopped.");
                    if let Some(payload) = &self.payload {
                        let fetcher = Fetcher::new(payload, self.source.clone(), Config::default(), &self.cache);
                        let done = fetcher.cached();
                        ui.add(egui::ProgressBar::new(done as f32 / payload.bytes.max(1) as f32).desired_height(8.0).fill(p.accent));
                        ui.label(RichText::new(format!("{} of {}", size(done), size(payload.bytes))).color(p.muted));
                    }
                }
                Page::Stopped => {
                    heading(ui, p, "Setup stopped", "Nothing was installed or changed.");
                    if self.cache.exists() {
                        ui.label("What was already downloaded is kept, so running setup again continues from there.");
                    }
                }
                Page::Done(report) => {
                    heading(ui, p, &format!("NetSec {version} is installed"), "Find it in the Start menu, or start it now.");
                    card(ui, p, |ui| {
                        ui.label(format!("Installed in {}", self.dir_text));
                        if report.model_kept.is_some() {
                            ui.label("The language model you had already downloaded was kept.");
                        } else {
                            ui.label("NetSec offers the optional 2.5 GB language model for written explanations when it first starts.");
                        }
                        for note in &report.notes {
                            ui.label(RichText::new(note).color(p.negative));
                        }
                    });
                }
                Page::Failed(message) => {
                    heading(ui, p, if self.args.uninstall { "NetSec could not be removed" } else { "Setup did not finish" }, "");
                    card(ui, p, |ui| {
                        ui.label(message.as_str());
                    });
                    if let Some(payload) = &self.payload {
                        ui.add_space(6.0);
                        ui.hyperlink_to("Open the release page on GitHub", payload.release_page());
                    }
                }
                Page::Fatal(message) => {
                    heading(ui, p, "Setup cannot continue", "");
                    card(ui, p, |ui| {
                        ui.label(message.as_str());
                    });
                }
                Page::Confirm => self.confirm(ui, p),
                Page::Removed => {
                    heading(ui, p, "NetSec was removed", "");
                    if self.remove_data {
                        ui.label("Your settings and history were removed too.");
                    } else if let Some(data) = data_dir() {
                        ui.label(format!("Your settings and history are still in {}.", data.display()));
                    }
                }
            }
        });
        if let Some(action) = action {
            action(self, ctx);
        }
    }
}

impl SetupApp {
    /// Why the install cannot start for lack of disk space, if it cannot.
    fn space_problem(&self) -> Option<String> {
        let payload = self.payload.as_ref()?;
        let dir = self.dir();
        let download = payload.bytes.saturating_sub(Fetcher::new(payload, self.source.clone(), Config::default(), &self.cache).cached());
        let margin = 64 * 1024 * 1024;
        let check = |path: &Path, needed: u64| -> Option<String> {
            let free = platform::free_space(path)?;
            (free < needed + margin).then(|| format!("Not enough free space: {} needed on {}, {} free.", size(needed + margin), path.components().next().map(|c| c.as_os_str().to_string_lossy().into_owned()).unwrap_or_default(), size(free)))
        };
        if same_drive(&dir, &self.cache) {
            check(&dir, download + payload.unpacked_bytes)
        } else {
            check(&self.cache, download).or_else(|| check(&dir, payload.unpacked_bytes))
        }
    }

    fn welcome(&mut self, ui: &mut egui::Ui, p: &Palette, version: &str) {
        let subtitle = match &self.current {
            Some((_, v)) if !v.is_empty() => format!("Update NetSec {v} to {version}."),
            _ => format!("Network security analysis with explanations · version {version}"),
        };
        heading(ui, p, "NetSec", &subtitle);
        ui.label(RichText::new("Install folder").font(FontId::new(14.0, FontFamily::Name("semi".into()))));
        ui.horizontal(|ui| {
            let edit = egui::TextEdit::singleline(&mut self.dir_text).desired_width(ui.available_width() - 110.0).margin(Vec2::new(8.0, 7.0));
            ui.add(edit);
            if ui.add(egui::Button::new("Change…").min_size(Vec2::new(100.0, 32.0))).clicked() {
                let start = self.dir();
                let mut dialog = rfd::FileDialog::new().set_title("Choose where to install NetSec");
                if let Some(parent) = start.parent().filter(|p| p.is_dir()) {
                    dialog = dialog.set_directory(parent);
                }
                if let Some(mut picked) = dialog.pick_folder() {
                    let named = picked.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("NetSec"));
                    if !named && !install::is_ours(&picked) {
                        picked.push("NetSec");
                    }
                    self.dir_text = picked.display().to_string();
                }
            }
        });
        if let Some(reason) = install::refuse_target(&self.dir(), self.old.as_ref()) {
            ui.label(RichText::new(reason).color(p.negative));
        }
        ui.checkbox(&mut self.desktop, "Add a desktop shortcut");
        ui.add_space(6.0);
        if let Some(payload) = &self.payload {
            card(ui, p, |ui| {
                ui.label(format!("Download: {}   ·   Space needed: {}", size(payload.bytes), size(payload.bytes + payload.unpacked_bytes)));
                ui.label(RichText::new("The optional 2.5 GB language model for written explanations is offered when NetSec first starts.").color(p.muted));
                if let Some(old) = &self.old {
                    ui.label(format!("{} {} is installed. Setup replaces it and keeps your settings, history and downloaded language model.", old.name, old.version));
                }
                if let Source::Folder(folder) = &self.source {
                    ui.label(RichText::new(format!("Installing from {}", folder.display())).color(p.muted));
                }
            });
            if let Some(problem) = self.space_problem() {
                ui.label(RichText::new(problem).color(p.negative));
            }
        }
    }

    fn working(&self, ui: &mut egui::Ui, p: &Palette) {
        let status = self.job.as_ref().map(|j| j.status()).unwrap_or_default();
        heading(ui, p, status.stage.label(), "");
        let fraction = if status.total > 0 { status.done as f32 / status.total as f32 } else { 0.0 };
        let mut bar = egui::ProgressBar::new(fraction.clamp(0.0, 1.0)).desired_height(8.0).fill(p.accent);
        if status.total == 0 {
            bar = bar.animate(true);
        }
        ui.add(bar);
        let detail = match status.stage {
            Stage::Downloading => {
                let mut text = format!("{} of {}", size(status.done), size(status.total));
                if status.speed > 0.0 {
                    text.push_str(&format!("   ·   {}/s", size(status.speed as u64)));
                }
                if let Some(eta) = status.eta {
                    text.push_str(&format!("   ·   {}", time_left(eta)));
                }
                text
            }
            Stage::Verifying | Stage::Unpacking if status.total > 0 => format!("{} of {}", size(status.done), size(status.total)),
            Stage::Checking if status.total > 0 => format!("{} of {} files", status.done, status.total),
            _ => String::new(),
        };
        if !detail.is_empty() {
            ui.label(RichText::new(detail).color(p.muted));
        }
        if !status.note.is_empty() {
            ui.label(status.note.as_str());
        }
    }

    fn confirm(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let dir = self.dir();
        let version = self.current.as_ref().map(|(_, v)| v.clone()).unwrap_or_default();
        heading(ui, p, &format!("Remove NetSec {version}?"), "");
        card(ui, p, |ui| {
            ui.label(format!("This removes {} with its shortcuts, including the language model if it was downloaded.", dir.display()));
        });
        if let Some(data) = data_dir() {
            ui.checkbox(&mut self.remove_data, format!("Also remove my settings and history ({})", data.display()));
        }
    }
}

fn run_install(payload: &Payload, source: Source, dir: &Path, old: Option<OldInstall>, desktop: bool, cache: &Path, job: &Job) -> Outcome {
    job.stage(Stage::Preparing, 0);
    let zip = match Fetcher::new(payload, source, Config::default(), cache).run(job) {
        Ok(zip) => zip,
        Err(failure) => return Outcome::Failed(failure),
    };
    let setup_exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return Outcome::Failed(Failure::Stop(format!("Setup could not find its own file: {e}"))),
    };
    let plan = Plan { dir: dir.to_path_buf(), old, setup_exe };
    let mut report = match install::install(payload, &zip, &plan, &Windows, job) {
        Ok(report) => report,
        Err(failure) => return Outcome::Failed(failure),
    };
    job.stage(Stage::Finishing, 0);
    let app = dir.join("bin").join("NetSec.exe");
    let mut links = Vec::new();
    links.extend(platform::start_menu_link());
    if desktop {
        links.extend(platform::desktop_link());
    }
    for link in links {
        if let Err(problem) = platform::shortcut(&link, &app, "NetSec: network security analysis with explanations") {
            report.notes.push(format!("The shortcut {} could not be created ({problem}).", link.display()));
        }
    }
    let model = report.model_kept.as_ref().and_then(|m| fs::metadata(m).ok()).map_or(0, |m| m.len());
    if let Err(problem) = platform::register(dir, &payload.app_version, payload.unpacked_bytes + model, &platform::today()) {
        report.notes.push(format!("NetSec could not be added to Apps & features ({problem}); uninstall.exe in its folder still removes it."));
    }
    // The download is no longer needed once installed; empty parent folders go too.
    let _ = fs::remove_dir_all(cache);
    for parent in cache.ancestors().skip(1).take(2) {
        let _ = fs::remove_dir(parent);
    }
    Outcome::Installed(report)
}

fn run_uninstall(dir: &Path, remove_data: bool, job: &Job) -> Outcome {
    if let Err(failure) = install::uninstall_folder(dir, &Windows, job) {
        return Outcome::Failed(failure);
    }
    let target = dir.join("bin").join("NetSec.exe");
    for link in [platform::start_menu_link(), platform::desktop_link()].into_iter().flatten() {
        if link.is_file() && link_points_to(&link, &target) {
            let _ = fs::remove_file(&link);
        }
    }
    if platform::current_install().is_some_and(|(location, _)| install::same_path(&location, dir)) {
        platform::unregister();
    }
    if remove_data {
        if let Some(data) = data_dir() {
            let _ = fs::remove_dir_all(data);
        }
    }
    Outcome::Removed
}

/// Setup's shortcuts store the app's path as their icon location (UTF-16, at an even or odd offset); finding it
/// is enough to avoid deleting someone else's `NetSec.lnk`.
fn link_points_to(link: &Path, target: &Path) -> bool {
    let Ok(bytes) = fs::read(link) else { return false };
    let wanted = target.to_string_lossy().to_lowercase();
    (0..2.min(bytes.len())).any(|start| {
        let units: Vec<u16> = bytes[start..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        String::from_utf16_lossy(&units).to_lowercase().contains(&wanted)
    })
}

/// The uninstaller cannot delete the folder it runs from: copy it to %TEMP% and run that copy instead.
pub fn relaunch_from_temp(args: &Args) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = args.dir.clone().or_else(|| exe.parent().map(Path::to_path_buf)).ok_or("No install folder")?;
    let temp = std::env::temp_dir().join(format!("NetSec-Uninstall-{}", std::process::id()));
    fs::create_dir_all(&temp).map_err(|e| e.to_string())?;
    let copy = temp.join("NetSec-Setup.exe");
    fs::copy(&exe, &copy).map_err(|e| format!("Could not prepare the uninstaller: {e}"))?;
    let mut command = std::process::Command::new(&copy);
    command.arg("--uninstall").arg("--from-temp").arg("--dir").arg(&dir);
    if args.quiet {
        command.arg("--quiet");
    }
    command.spawn().map(|_| ()).map_err(|e| format!("Could not start the uninstaller: {e}"))
}

/// `--uninstall --quiet`: no window; settings and history are kept.
pub fn quiet_uninstall(args: &Args) {
    if let Some(dir) = args.dir.clone() {
        let _ = run_uninstall(&dir, false, &Job::detached());
    }
    remove_own_temp_copy(args);
}

/// When this process is the %TEMP% copy, delete that copy's folder after exit.
pub fn remove_own_temp_copy(args: &Args) {
    if !args.from_temp {
        return;
    }
    if let Some(folder) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let named = folder.file_name().is_some_and(|n| n.to_string_lossy().starts_with("NetSec-Uninstall-"));
        if named && folder.starts_with(std::env::temp_dir()) {
            platform::delete_after_exit(&folder);
        }
    }
}

impl Drop for SetupApp {
    fn drop(&mut self) {
        remove_own_temp_copy(&self.args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_times_read_naturally() {
        assert_eq!(size(905_000_000), "905 MB");
        assert_eq!(size(2_300_000_000), "2.30 GB");
        assert_eq!(time_left(43), "about 43 s left");
        assert_eq!(time_left(170), "about 3 min left");
    }

    #[test]
    fn finds_the_target_inside_a_shortcut() {
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("NetSec.lnk");
        let target = PathBuf::from(r"C:\Users\A\AppData\Local\Programs\NetSec\bin\NetSec.exe");
        let mut bytes = b"LNK header ".to_vec();
        bytes.extend(r"C:\USERS\A\AppData\Local\Programs\NetSec\bin\NetSec.exe".encode_utf16().flat_map(|u| u.to_le_bytes()));
        fs::write(&link, &bytes).unwrap();
        assert!(link_points_to(&link, &target));
        assert!(!link_points_to(&link, Path::new(r"C:\Other\NetSec.exe")));
    }
}
