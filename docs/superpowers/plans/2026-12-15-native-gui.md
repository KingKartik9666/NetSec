# NetSec native Windows app Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Electron shell and React UI with one native Rust executable (`NetSec.exe`, egui) that hosts the NetSec runtime in-process, keeps every page, and adds the boot screen with the resumable language-pack download.

**Architecture:** `netsec-runtime` gains a transport-free `service` module; `transport.rs` and the new `netsec-desktop` crate both call it. The desktop crate owns a tokio runtime, runs runtime calls on worker threads, and draws every screen with egui. The language-pack downloader is a Rust port of `framework/app/desktop/language-pack.cjs`.

**Tech Stack:** Rust 1.99 MSVC, eframe/egui 0.38 (wgpu), ureq 3 (HTTPS), rfd 0.18 (file dialogs), sha2, serde_json, windows-sys 0.59.

**Spec:** `docs/superpowers/specs/2026-12-15-native-gui-design.md`

**Execution note:** No Git at the project root, so "commit" steps are replaced by "run the crate's tests". Build with `. .tools\msvc-env.ps1` then `& $cargo ...` from `rust/netsec` (sets MSVC and `CARGO_HOME=.tools\cargo`).

## Global Constraints

- No Node, Electron, Chromium, WebView2 or HTML at run time.
- Downloads and caches stay inside `K:\IMDAI Project` (`CARGO_HOME=.tools\cargo`).
- The executable handles `--predict-worker` before any window, single-instance or job-object code (`analysis.rs` re-runs `current_exe()`).
- Data folder `%APPDATA%\NetSec`: `usage.json`, `preferences.json`, `language-pack.json` (same names and shapes as Electron).
- Copy, labels and caveats come verbatim from the React sources; owner rules: monitoring never starts on page load, no substitute prediction is shown, caveat filter with model label and provenance exempt, 0.2 "Unfamiliar traffic" floor, XAI required before plain English, chat and jobs cancelled when the user leaves.
- Language-pack hosts: `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`; retry delays 2, 5, 10, 20, 30, 60 s; at most 16 parts; 3 verify rounds; 64 MiB disk margin.
- Boot steps in order: `workspace` Workspace settings, `runtime` Runtime files, `pack` Language pack, `engine` Analysis engine, `interface` Workspace interface; minimum 1200 ms.
- Window 1480×980, minimum 740×620; colours: light background `#eceef4`, dark `#0a0c11`, accent `#5c64e0`, positive `#35744f`, negative `#c35d45`.

## Review Focus

- App closed or killed mid-download → next launch resumes from the bytes on disk (pack test `close_and_resume`).
- Model file deleted or edited after a verified install → boot shows "missing"/"damaged" with Download and the GitHub link (pack test `deleted_and_damaged`).
- Runtime fails to load (missing runtime files) → error screen with the reason and Try again, never a blank window (boot test `missing_runtime_reports_error`).
- Input changes or the page is left while a job runs → the job is cancelled and stale replies are dropped (analysis logic test `generation_invalidates`).
- Second launch while running → focuses the first window, no second runtime (manual check in Task 8).

---

### Task 1: Runtime service layer

**Files:**
- Create: `rust/netsec/crates/runtime/src/service.rs`
- Modify: `rust/netsec/crates/runtime/src/lib.rs` (add `pub mod service;`), `transport.rs` (handlers delegate)

**Interfaces:**
- Produces (all `pub`, in `netsec_runtime::service`):
  - `struct Failure { pub status: u16, pub message: String }`, `impl From<String> for Failure` (status 400).
  - Request types moved from transport with `pub` fields and the same serde attributes: `JobRequest`, `EvidenceRequest`, `LiveStart`, `LiveEnglish`, `ChatMessage`, `ChatReset`.
  - `fn create_job(app:&Arc<Application>, r:JobRequest)->Result<Value,Failure>` (must run inside a tokio runtime context; enqueues).
  - `fn job(app:&Application,id:&str)->Result<Value,Failure>`, `fn cancel_job(...)`.
  - `fn explain(app:&Arc<Application>, r:EvidenceRequest)->Result<Value,Failure>` (blocking; takes the explanation permit itself, 429 when busy).
  - `fn english(app:&Arc<Application>, r:EvidenceRequest)->Result<Value,Failure>`, `fn live_english(app:&Arc<Application>, r:LiveEnglish)->Result<Value,Failure>` (blocking).
  - `fn chat_create(app:&Arc<Application>, r:chat::ContextRequest)->Result<Value,Failure>`, `fn chat_send(app:&Arc<Application>, r:ChatMessage)->Result<Value,Failure>`, `fn chat_reset(app:&Application, r:ChatReset)->Result<Value,Failure>`, `fn chat_view(app:&Application,id:&str)->Result<Value,Failure>`.
  - `fn settings(app:&Application)->Value`, `fn shutdown(app:&Application)` (stopping flag, cancel jobs, chat, live, llm, notify).

- [ ] Step 1: tests in `service.rs`: `create_job_needs_exactly_one_input` (no input and two inputs → status 400, message "Supply exactly one sample, prepared row batch or CSV"); `unknown_mode_is_rejected` ("Unknown analysis mode"); `settings_reports_native_backend` (`settings(&app)["backend"]=="Rust"`, `["max_rows"]==500`). Use `Application::open(root, LlamaServer::unverified())` as the transport test does.
- [ ] Step 2: run `cargo test -p netsec-runtime --lib service::` → fails (module missing).
- [ ] Step 3: move the handler bodies into `service.rs`; transport handlers become `payload → service::fn → Json` (`explain`/`english`/`live_english` wrapped in `spawn_blocking`). HTTP status from `Failure.status`.
- [ ] Step 4: `cargo test -p netsec-runtime --lib` → all pass (including `transport::tests::events_route_is_protected_and_streams`).

### Task 2: Desktop crate skeleton, paths, launch counter, preferences

**Files:**
- Create: `rust/netsec/crates/desktop/Cargo.toml` (package `netsec-desktop`, bin name `NetSec`), `src/main.rs`, `src/paths.rs`, `src/usage.rs`, `src/prefs.rs`, `src/platform.rs`

**Interfaces:**
- `paths::runtime_root()->Result<PathBuf,String>`: `NETSEC_ROOT`, else parent of the exe's `bin` folder when it holds `runtime_assets.json`, else the first ancestor of the exe holding `runtime_assets.json` and `rust/netsec`.
- `paths::data_dir()->PathBuf`: `%APPDATA%\NetSec`.
- `usage::Usage{launches:u64, first_launch:Option<String>, last_launch:Option<String>}` (serde, same JSON keys); `usage::read(dir)->Usage`; `usage::record_launch(dir, now:&str)->Usage` (never fails).
- `prefs::Theme{System,Light,Dark}`; `prefs::load(dir)->Theme`; `prefs::save(dir,Theme)->bool` (keeps other keys, atomic).
- `platform::single_instance()->bool` (named mutex `Local\NetSec.Desktop`; false when another instance holds it, after finding and restoring its window by title "NetSec"); `platform::on_battery()->bool`; `platform::animations_enabled()->bool` (`SPI_GETCLIENTAREAANIMATION`); `platform::open_url(url)` only for `https://github.com/` and `https://npcap.com/` prefixes.
- `main`: `--predict-worker` → `netsec_runtime::analysis::worker`; then `process_tree::own_descendants()`; then single instance; then eframe.

- [ ] Step 1: tests: `usage::first_launch_counts_one` (fresh dir → launches 1, first==last), `usage::counts_up_and_keeps_first`, `usage::corrupt_file_restarts_count`; `prefs::round_trip_keeps_other_keys`; `paths::bin_parent_is_root` (temp dir with `bin/` and `runtime_assets.json`).
- [ ] Step 2: run → fail. Step 3: implement. Step 4: `cargo test -p netsec-desktop` → pass; `cargo build -p netsec-desktop` links.

### Task 3: Language pack (port of `language-pack.cjs`)

**Files:** Create `rust/netsec/crates/desktop/src/pack.rs` (+ `src/pack/tests.rs` with a test HTTP server).

**Interfaces:**
- `Status{Checking,Verifying,Installed,Missing,Damaged,Partial,Downloading,Retrying,Paused,Failed,Unavailable}`, `Intent{Download,Paused}`.
- `Snapshot{status,received:u64,total:u64,speed:f64,eta:Option<u64>,error:String,verifying:f32,intent:Option<Intent>,name:String,downloadable:bool,release_page:Option<String>,parts:Vec<u64>}`.
- `Config{runtime_root,data_dir,allow_http:bool,allowed_hosts:Vec<String>,retry_delays:Vec<Duration>}`; `Config::new(root,data)` uses the GitHub hosts and production delays.
- `LanguagePack::new(Config, notify: impl Fn()+Send+Sync+'static)`; `snapshot()`, `inspect()->Status` (blocking), `download()` (starts a worker thread unless running), `pause()`, `suspend()`, `running()->bool`.
- Files: `<model>.partial`, `<model>.partial.json` `{version:1,sha256,intent}`, marker `language-pack.json` `{path,sha256,bytes,mtime_ms,verified_at}`.
- Rules exactly as the spec's "Language pack rules".

- [ ] Step 1: port the ten Node tests (`E/tests/language-pack.test.cjs`) as Rust tests with the same names in snake_case: downloads_parts, resumes_with_range, close_and_resume, pause_is_remembered, ignored_range_restarts_part, digest_failure_refetches_part, deleted_and_damaged, not_found_and_foreign_host, manifest_validation; the counter test already lives in Task 2.
- [ ] Step 2: run → fail. Step 3: implement with `ureq` (redirects followed, final URL host checked), `sha2`, `GetDiskFreeSpaceExW`. Step 4: `cargo test -p netsec-desktop pack` → pass.

### Task 4: Shell: theme, bridge, boot screen, error and exit screens, navigation

**Files:** Create `src/app.rs`, `src/theme.rs`, `src/bridge.rs`, `src/boot.rs`, `src/widgets.rs`, `src/screens/mod.rs` (+ stub `home.rs`, `analysis.rs`, `live.rs`, `chat.rs`, `evidence.rs`, `settings.rs`, `help.rs`).

**Interfaces:**
- `bridge::Bridge{pub app:Arc<Application>, rt:Arc<tokio::runtime::Runtime>}` with `call<T:Send+'static>(&self, ctx:&egui::Context, f:impl FnOnce(&Arc<Application>)->T+Send+'static)->Task<T>`; `Task<T>::poll(&mut self)->Option<T>` (result once; repaint requested on completion). Calls run on the tokio runtime's blocking pool inside its context.
- `screens::Cx<'a>{pub bridge:&'a Bridge, pub theme:&'a Theme, pub nav:&'a mut Option<Page>, pub catalog:&'a Value, pub samples:&'a Value, pub power_saver:bool}`; `Page{Home,Analysis,Live,Settings,Help}`.
- Each page module: `#[derive(Default)] pub struct State`; `pub fn show(ui:&mut egui::Ui, state:&mut State, cx:&mut Cx)`; `pub fn leave(state:&mut State, cx:&mut Cx)` (cancel work).
- `evidence::explanation_view(ui, explanation:&Value, theme:&Theme)`; `chat::ChatPanel::new(binding:Value)`, `ChatPanel::show(&mut self, ui, cx)->bool` (false when closed), `ChatPanel::close(&mut self, cx)`.
- `boot::Boot` state machine per the spec; `boot::Outcome{Ready(Bridge), Failed(String)}`.

- [ ] Step 1: tests: `boot::missing_runtime_reports_error` (empty temp root → Failed with "runtime files are missing"), `boot::steps_in_order`, `theme::contrast_ok` (text on background ≥ 4.5:1 both themes).
- [ ] Step 2: run → fail. Step 3: implement; boot visuals: orbit, progress ring with percent, step list, pack panel (segment per part, GB, MB/s, ETA, Download/Pause/Resume/Retry/Continue without assistant/Open GitHub), rotating tips, error screen "A pause in the signal." with Try again, exit confirmation while work runs. Step 4: tests pass; `cargo run -p netsec-desktop` shows boot then the Home stub.

### Task 5: CSV analysis page (perspective, input, results, evidence)

**Files:** `src/screens/analysis.rs`, `src/screens/evidence.rs`, `src/logic/analysis.rs` (port of `state.ts`, `presentation.tsx`, `useAnalysis.ts` rules).

- [ ] Port `W/tests/state.test.mjs` cases to `logic::analysis` tests (eligible models, validate_rows bounds/messages, agreement ties, score_label, ranked_features top 20, generation_invalidates). Implement page per recon §1 "CSV analysis"; CSV via rfd (10 MB, UTF-8), example CSV and Export JSON via rfd save dialog; jobs polled every 1.5 s. Tests pass; manual run on the four samples.

### Task 6: Evidence chat panel

**Files:** `src/screens/chat.rs`, `src/logic/chat.rs` (port of `chatStream.ts`, `chatNavigation.ts`).

- [ ] Port `W/tests/chat-stream.test.mjs` (merge_pending, badges, reveal by code points, split_footer, reply_meta, xai_required) to Rust tests; implement panel per recon §1 "EvidenceChat" with view polling every 300 ms (90 s cap), 300-char composer, Enter sends, Shift+Enter newline, reset on close.

### Task 7: Live screening, Home, Settings, Help

**Files:** `src/screens/live.rs`, `src/logic/live.rs` (port of `liveView.ts`), `home.rs`, `settings.rs`, `help.rs`.

- [ ] Port `W/tests/live.test.mjs` logic cases (caveat filter, 0.2 floor, merged explanations, verdict mapping) against `W/tests/fixtures/live77_status.json`; implement pages; status polled 3 s (8 s when unfocused); never starts monitoring on load. Settings shows runtime facts, theme, data folder, launch count is not shown (private).

### Task 8: Staging, build, verification

**Files:** `tools/stage_native_app.py`.

- [ ] Stage `rust/netsec/target/release/NetSec.exe` as `bin/NetSec.exe`; drop `web/dist` and react licences; `VCREDIST_ROOT` from `.tools\BuildTools\VC\Redist\MSVC\<ver>\x64\Microsoft.VC143.CRT`.
- [ ] `cargo test --workspace`, release build, stage, run `package_root\bin\NetSec.exe`: boot, pack panel with the model absent, Home, four samples through analysis, evidence, Settings; second launch focuses the first window; close during a job asks for confirmation.
- [ ] Project checks: default demo, four samples, `.venv/Scripts/python.exe -m pytest evaluation -v`; explainer safety tests (runtime `language::` tests, red-team replay).
- [ ] Review workflow over the new code (correctness, security of the downloader and external links, accessibility).
