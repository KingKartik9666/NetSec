# NetSec native Windows app (Electron and React retired) — design

Date: 15 December 2026. Status: owner said "build first, optimize later" and is away until after 12 pm, so the
how-it-gets-made calls below are mine and are marked as such. The project root has no Git repository, so this
document is saved here, not committed.

## Intent

The owner wants NetSec to be a complete native Rust application for Windows: no Electron, no Chromium, no web UI
(WebView2 was explicitly rejected). Reasons the owner has given across the session: the Electron build is large,
the 2.5 GB language model does not fit in an installer, and the owner wants a game-style first launch that offers
the model as a separate download pack from the project's GitHub. The Electron 0.6.3 release is skipped; GitHub
0.6.2 stays as it is until the native build is ready.

## Goals

- One native executable (`NetSec.exe`) plus the sealed `runtime/` folder. No Node, Electron, Chromium, HTML, CSS or
  JavaScript at run time.
- Every screen of the current app: Home, Analysis (samples, CSV, model choice), Results, Evidence (XAI methods),
  Live, Chat, Settings, Help.
- A game-style boot screen on every launch ("initialising resources"): ordered steps, progress, the language-pack
  panel.
- The language pack: resumable, verified download from GitHub in SHA-256-pinned parts; survives pause, failure,
  app close and crash; detects a deleted or damaged model on every launch and offers the download again, with a
  link to the GitHub release page.
- A private launch counter: the first launch shows the welcome and download offer.
- The app starts and analyses without the language model; only the English explanations and chat need it.

## Non-goals (for this build)

- Visual parity pixel for pixel with the React glass design. The brand (name, palette, orbit motif) carries over;
  the layout follows native conventions.
- Linux and macOS builds.
- The installer and the GitHub release. Both come after the native app works, and both need the owner's approval.

## Anti-goals

- A web view in disguise (WebView2, a bundled browser, an HTML renderer).
- Weakening the runtime's integrity checks, the held-out-test lock, the offline default or the labelling rules
  (real HEM vs adaptations, exact vs approximate XAI, template vs real LLM, synthetic observations).
- Losing work: Electron and React stay in the tree until the native app is verified and the owner agrees to remove
  them.

## Constraints

- Tools and caches stay inside `K:\IMDAI Project` (`.tools\`). New crates download into
  `.tools\cargo` (`CARGO_HOME`); MSVC Build Tools are in `.tools\BuildTools`.
- Rust 1.99 (MSVC), workspace `rust/netsec`. The runtime crate already separates domain logic
  (`application::Application`) from HTTP (`transport.rs`).
- The analysis worker is the running executable started again with `--predict-worker`
  (`analysis.rs` uses `current_exe()`), so the GUI executable must keep that entry point.
- After changes: default demo, four samples, `pytest evaluation`, and the explainer safety tests.

## Approaches considered

1. **egui/eframe, runtime in-process (chosen; my call).** Immediate-mode GUI in Rust, GPU-drawn (wgpu),
   AccessKit screen-reader support, custom painting for the orbit, rings and charts, `egui_plot` for evidence
   charts. The GUI links `netsec-runtime` and calls `Application` directly: no port, no token, no HTTP. Fastest
   way to a complete working app, which is what "build first" asks for.
2. **Slint.** Declarative markup with native-looking widgets and good accessibility; charts and the boot visuals
   would be hand-drawn anyway, and the markup language plus its licence terms add friction. Slower to a full app.
3. **iced or WinUI through windows-rs.** iced has weaker text input and accessibility today; WinUI from Rust is
   heavy and poorly supported. Both slower.

Within approach 1, the GUI could instead keep the HTTP server and act as a client. Rejected: it keeps the token,
port and loopback attack surface for no benefit. Crash isolation is unchanged because prediction already runs in a
worker process and the language model runs in `llama-server.exe`.

## Design

### Crates

- `crates/runtime` (existing): gains `service.rs`, the transport-free operations that `transport.rs` handlers do
  today (create job, get/cancel job, explain, English, live English, chat context/send/reset). `transport.rs`
  becomes a thin adapter over it, so browser mode and the existing tests keep working.
  Also carries the already-written fix: a missing GGUF no longer fails startup (`assets.rs`), and the language
  status reports `not_installed` instead of an integrity failure (`language/server.rs`).
- `crates/desktop` (new, binary `NetSec.exe`, `windows_subsystem = "windows"`):
  - `main.rs` — `--predict-worker` passthrough, single-instance mutex, process-tree ownership, window creation.
  - `paths.rs` — runtime root (`<exe dir>\runtime`, or `NETSEC_ROOT`, or the project root in development) and the
    data folder (`%APPDATA%\NetSec`, the same folder Electron used, so the launch count, theme and the verified
    model marker carry over).
  - `usage.rs` — launch counter (`usage.json`), port of `usage.cjs`.
  - `prefs.rs` — theme (`preferences.json`, light/dark/system).
  - `pack.rs` — language pack, port of `language-pack.cjs` (rules below), with its tests.
  - `boot.rs` — the boot sequence state machine and screen.
  - `bridge.rs` — runs service calls on worker threads and returns results to the UI through channels; owns the
    tokio runtime.
  - `theme.rs` — palette, type scale, spacing, widget styling, reduced motion, battery saver.
  - `screens/` — one file per screen; `widgets/` — orbit, progress ring, cards, bars.

### Boot sequence (every launch)

Steps: Workspace settings → Runtime files → Language pack → Analysis engine → Workspace interface. Minimum 1.2 s so
the sequence is readable; slow steps are never padded. The language-pack step pauses the sequence to show the pack
panel when the pack is missing, damaged or unfinished and the user has not chosen to continue without it. An
interrupted download (closed app, crash, lost connection) resumes by itself; a paused one waits for Resume. A
failed runtime start shows "A pause in the signal" with the reason and a Retry button.

### Language pack rules (unchanged from the Electron version)

- Parts and digests come from the sealed `artifacts/llm/model.json` (`pack.parts`, at most 16, sizes add up to the
  model size; HTTPS only; hosts github.com, objects.githubusercontent.com, release-assets.githubusercontent.com,
  checked after redirects).
- Bytes go to `<model>.partial`, intent to `<model>.partial.json` (`download` resumes automatically, `paused` waits).
- HTTP Range resume; a 200 reply to a Range request restarts only that part; 404/403/410 means "not found on
  GitHub" with the release link; 5xx/429/408 and network errors retry after 2, 5, 10, 20, 30, 60 s, and progress
  resets the retry budget.
- One SHA-256 pass yields per-part and whole-file digests; a failed part (and what follows) is fetched again, up
  to three rounds. Disk space is checked first (64 MB margin).
- Atomic rename into place; a marker in the data folder (path, size, modified time, digest) skips re-hashing on
  later launches. A deleted model reports "missing", a wrong one "damaged".

### Screens (ported from `rust/netsec/web/src`)

The React app has five pages; Results, Evidence and Chat are panels, not pages. The native app keeps that:
Home, CSV analysis (01 Choose your perspective, 02 Add an observation, 03 Follow the evidence, 04 Why this result?
with the evidence chat inline), Live screening (controls, observations, verdict and explanations, chat inline),
Settings, Help. Navigation is a top bar with the NetSec. wordmark, the five pages and the theme toggle. Each
screen keeps the current wording, labels and caveats, and the business rules that live in TypeScript today move
to Rust with their tests: `state.ts` (eligible models, default model, row validation, agreement, score labels,
top-20 ranking, cancelling the job when the input changes), `chatStream.ts` (pending-sentence merge, badges,
footer, reply meta, XAI-required gate), `liveView.ts` (caveat filter, 0.2 "Unfamiliar traffic" floor, verdict).
Long work (jobs, explanations, chat turns, live start/stop) never blocks the UI thread; jobs, chat and live status
are polled from the runtime at the React app's intervals; the UI repaints on events, not continuously, except while
an animation or a stream is active. XAI bars are drawn directly (no chart library), positive `#35744f`, negative
`#c35d45`.

### Packaging layout

`package_root` becomes the installed folder: `bin\NetSec.exe` (with the MSVC runtime DLLs already staged in
`bin\`), and the sealed runtime beside it; `NetSec.exe` finds the root as the parent of `bin\`, or `NETSEC_ROOT`,
or, in development, the project root. `tools/stage_native_app.py` stages `NetSec.exe` instead of
`netsec-runtime.exe` and drops `web/dist` and the React licences. The GGUF stays out of the package.

### Window and system behaviour

- Native Windows title bar (my call for the first build: keeps Snap, resize borders and accessibility). The
  close button asks for confirmation while work is running and suspends a download so it resumes next time.
- Single instance: a second launch focuses the first window.
- Theme follows the saved choice or Windows; battery power and Windows' "show animations" setting switch to the
  low-motion presentation.
- External links: only the GitHub release page and npcap.com, opened in the default browser.
- File dialogs (CSV open, report export) through the native Windows dialogs.

## Left to the builder

Exact layout of each screen, chart styling, keyboard shortcuts beyond Tab/Enter/Escape, the font fallback when
Segoe UI is missing, and the packaging script for the portable folder.

## Later, with the owner's approval

Installer (NSIS or Inno Setup into `.tools`), uploading the language-pack parts, publishing the native release,
removing `framework/app/desktop` and `rust/netsec/web`, custom title bar polish, performance tuning.
