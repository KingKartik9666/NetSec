//! End-to-end checks of the real window with egui_kittest: boot with the real runtime, navigation, every page,
//! and egui's accessibility check (every input control has a name). They boot the full runtime, so they run
//! only on request: `cargo test -p netsec-desktop e2e -- --ignored --nocapture --test-threads 1`.
use crate::app::NetSecApp;
use egui_kittest::{Harness,kittest::{NodeT,Queryable}};
use std::time::{Duration,Instant};

/// A data folder under the build directory: the verified-model marker survives between runs, and the real
/// `%APPDATA%\NetSec` is never touched.
fn data_dir()->std::path::PathBuf{
    let exe=std::env::current_exe().expect("test executable");
    exe.parent().and_then(|p|p.parent()).expect("target folder").join("netsec-e2e-data")
}

pub fn harness()->Harness<'static,NetSecApp>{
    let data=data_dir();std::fs::create_dir_all(&data).expect("e2e data folder");
    // Tests in this module run one at a time (--test-threads 1), so setting the variable is not racy.
    std::env::set_var("NETSEC_DATA_DIR",&data);
    let usage=crate::usage::record_launch(&data,&crate::usage::now_iso());
    let mut h=Harness::builder().with_size([1480.0,980.0]).with_max_steps(100_000).build_eframe(move|cc|NetSecApp::new(cc,usage));
    // egui_kittest sets its own theme (dark unless told otherwise) after the app is created, over the saved preference
    // `NetSecApp::new` applied. The app then shows one theme while it holds the other as its preference, and the theme
    // button (which asks for the theme it does not show) asks for the preference it already has: a no-op. Give the app
    // its own theme back, as a real start has it.
    crate::theme::apply(&h.ctx,crate::prefs::load(&data),false);
    h.step();
    h
}

/// Steps the window in real time until `label` is on screen.
pub fn wait_for(h:&mut Harness<'static,NetSecApp>,label:&str,limit:Duration){
    let start=Instant::now();
    loop{
        h.step();
        // Any match: the header tab and Home's route card share labels, and fade in together on the first entrance.
        if h.query_all_by_label(label).next().is_some(){return;}
        assert!(start.elapsed()<limit,"{label:?} did not appear within {limit:?}");
        std::thread::sleep(Duration::from_millis(30));
    }
}

/// Steps frames in real time so background replies can land, and for at least `frames` frames so that
/// app-clock animations (page haze 1.1 s, theme wave 1.6 s, screenshot fallbacks) finish.
pub fn settle(h:&mut Harness<'static,NetSecApp>,time:Duration){settle_frames(h,time,0);}
pub fn settle_frames(h:&mut Harness<'static,NetSecApp>,time:Duration,frames:u32){
    let start=Instant::now();let mut n=0;
    while start.elapsed()<time||n<frames{h.step();n+=1;std::thread::sleep(Duration::from_millis(10));}
}

#[test]#[ignore]fn e2e_boot_and_every_page(){
    let mut h=harness();
    // The navigation appears once the runtime is ready (a fresh data folder verifies the language model first).
    wait_for(&mut h,"Live screening",Duration::from_secs(180));
    // The floating header is an egui Area: its first frame is a sizing pass, which is invisible to accessibility.
    settle_frames(&mut h,Duration::from_millis(100),5);
    // One wheel notch on Home glides (web smoothScroll): part of the way after a few frames, the whole notch later.
    let notch=100.0*crate::platform::wheel_lines() as f32/3.0;
    h.hover_at(egui::pos2(740.0,600.0));
    h.event(egui::Event::MouseWheel{unit:egui::MouseWheelUnit::Line,delta:egui::vec2(0.0,-1.0),phase:egui::TouchPhase::Move,
        source:egui::MouseWheelSource::Wheel,modifiers:Default::default()});
    // kittest frames are 0.25 s (the app caps dt at 0.1 s): egui's own step would be about 90 % of the notch after two
    // frames, the glide about 50 % (it writes the offset one frame later).
    for _ in 0..2{h.step();}
    let early=crate::motion::scroll(&h.ctx).offset;
    assert!(early>0.3*notch&&early<0.7*notch,"after 2 frames the page should be part-way, at {early} of {notch}");
    for _ in 0..150{h.step();}
    let late=crate::motion::scroll(&h.ctx).offset;
    assert!((late-notch).abs()<1.0,"the notch should settle on {notch}, at {late}");
    println!("wheel: {early:.1} after 2 frames, {late:.1} settled");
    // Navigation tabs by role: page content can repeat a page name (Home's workspace cards).
    for page in ["CSV analysis","Live screening","Settings","Help","Home"]{
        h.get_by_role_and_label(egui::accesskit::Role::Tab,page).click();settle_frames(&mut h,Duration::from_millis(400),150);
        assert_eq!(h.get_by_role_and_label(egui::accesskit::Role::Tab,page).accesskit_node().is_selected(),Some(true),"{page} did not open");
        h.check_accessibility();
        println!("{page}: ok");
    }
    // The selected tab's lens drags (web LiquidNav): press Home's lens, carry it to CSV analysis, let go there; then a
    // drag that comes back to its own tab stays put.
    let drag=|h:&mut Harness<'static,NetSecApp>,from:&str,to:&str|{
        let a=h.get_by_role_and_label(egui::accesskit::Role::Tab,from).rect().center();
        let b=h.get_by_role_and_label(egui::accesskit::Role::Tab,to).rect().center();
        h.event(egui::Event::PointerMoved(a));h.step();
        h.event(egui::Event::PointerButton{pos:a,button:egui::PointerButton::Primary,pressed:true,modifiers:Default::default()});h.step();
        for k in 1..=10{h.event(egui::Event::PointerMoved(a+(b-a)*(k as f32/10.0)));h.step();}
        h.event(egui::Event::PointerButton{pos:b,button:egui::PointerButton::Primary,pressed:false,modifiers:Default::default()});
        settle_frames(h,Duration::from_millis(400),150);
    };
    drag(&mut h,"Home","CSV analysis");
    assert_eq!(h.get_by_role_and_label(egui::accesskit::Role::Tab,"CSV analysis").accesskit_node().is_selected(),Some(true),"dragging the lens did not open CSV analysis");
    drag(&mut h,"CSV analysis","CSV analysis");
    assert_eq!(h.get_by_role_and_label(egui::accesskit::Role::Tab,"CSV analysis").accesskit_node().is_selected(),Some(true),"a drag back to its own tab moved");
    println!("lens drag: ok");
    // The theme button switches both ways, so a run leaves the saved preference as it found it. (The wave waits for a
    // screenshot, which this harness does not take; the switch falls back to a plain one after half a second.)
    for _ in 0..2{
        let toggle=if h.query_by_label("Switch to the dark theme").is_some(){"Switch to the dark theme"}else{"Switch to the light theme"};
        h.get_by_label(toggle).click();settle_frames(&mut h,Duration::from_millis(200),150);
        assert!(h.query_by_label(toggle).is_none(),"theme toggle did not switch ({toggle:?} is still offered)");
        h.check_accessibility();
        println!("theme toggle: {toggle:?} ok");
    }
}
