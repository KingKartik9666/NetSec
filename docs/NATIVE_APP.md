# NetSec native desktop architecture

The application is **`NetSec.exe`, one native Rust executable** (eframe/egui on
wgpu) that draws its own window and hosts the analysis runtime in-process. The
**Electron shell and the React/TypeScript renderer were removed in NetSec 0.7**
(owner decision, 16 December 2026). They had been the desktop since NetSec 0.4,
following the owner's 24 October 2026 correction, and remain in the Git history.
Tauri was retired before that.

## Boundaries

- `rust/netsec/crates/desktop`: the Windows app (`NetSec.exe`): window, screens,
  frameless chrome, themes and the per-user data folder. It calls the runtime
  directly; there is no web view, Node.js or Electron.
- `rust/netsec/crates/runtime`: input snapshots, cancellable jobs, native workers,
  explanations, explicit monitoring and local language execution, through the
  transport-free service layer (`service.rs`). Its loopback HTTP adapter
  (`transport.rs`, `netsec-runtime.exe`) remains for the verification tools.
- `rust/netsec/crates/models` and `explain`: existing native model and explanation
  implementations. These remain unchanged by the shell/renderer migration.
- Python remains for research, approved model export and development verification.
  No Python interpreter or Python prediction process is packaged.

The ten visible full-schema models are Random Forest, XGBoost, KAN, HEM-derived,
TabM-NE, TabM-Hier, TabM-Hier-NE, TabM + XGBoost, TabM + XGBoost + KAN and
TabPack + XGBoost. TabPack's auxiliary branch is internal, not an eleventh choice.
Separate partial-input/binary live models do not make full-schema models live
compatible. HEM-derived remains explicitly distinct from real HEM.

### Model bundle: 77 classes (since 31 October 2026)

`artifacts/application/native_models_v1` now holds the cascade v3 models
(`artifacts/training/cascade_v3_20261030_v1`, exported by
`tools/native_export/export_v3.py`). They use 445 CSV v3 features and 77 classes,
and the eight nmap recon subtypes form one class, `recon_scan`. CSV input must use
the 445 v3 columns. An old 655-column file is rejected with an error that names
the first missing v3 column, and extra columns are ignored. The default selection is TabM + XGBoost + KAN, the tuning-role pick at
94.82% assessment-role accuracy. That is validation evidence only; the held-out
test was never scored.

Calibration was fitted on the calibration role and adopted only if tuning-role
Brier dropped:
- class probabilities use temperature, vector or identity calibration with
  smoothing α;
- the binary attack score uses a new Platt map. TabPack and TabPack + XGBoost
  keep the raw `1 − p(benign)`;
- HEM has a new vote-correctness map.

Native parity matched the Python oracle on 128 validation rows: 0 changed
decisions, maximum difference 3.1e-6. The former 84-class bundle is archived
under `artifacts/application/archive/native_models_v1_84class_wrapup_20261023/`.

All six explanation methods retain their specific output units and limitations.
Native TreeSHAP is exact for supported trees; neural/hybrid SHAP is approximate,
and the native LIME-style grouped surrogate is not the Python LIME package.
The local language model (Qwen3-4B-Instruct-2507 Q4_K_M, pinned by
`artifacts/llm/model.json`) writes plain English through one loopback llama.cpp
b11564 `llama-server` child, GPU first with the CPU build as fallback; detectors
stay on the CPU. Every sentence is verified against the server-owned evidence
before it is shown and labelled **Model**; failed or missing output is replaced by
labelled NetSec template sentences. No template or synthetic detector replaces
real inference. See [XAI chat](XAI_CHAT.md). Analysis and live discussions pin
immutable evidence; the assistant has no general-purpose tools or authority to
change results.

## Build and run

Build prerequisites: Windows x64, the Rust MSVC toolchain pinned in
`rust/netsec/rust-toolchain.toml`, Microsoft C++ build tools/redistributable files,
the project Python environment, and the already-approved native model/LLM assets.
Node.js is no longer needed: the Electron shell and React renderer, with their npm
and pnpm lockfiles, were removed in 0.7.
Source checkout alone deliberately does not contain model weights or datasets.

Build and seal the native development/staging resources:

```powershell
.\.venv\Scripts\python.exe tools/build_native_desktop.py
.\.venv\Scripts\python.exe run_desktop.py
```

Build the release and its online installer after verification:

```powershell
.\.venv\Scripts\python.exe tools/build_native_desktop.py --installer
```

This stages the app (`artifacts/application/package_root`), then
`tools/pack_native_release.py` packs it, without the optional language model,
into a deterministic ZIP split into parts of at most 512 MiB. It describes the
parts in `payload.json`, which the `netsec-setup` crate embeds at build time.
Output, in `artifacts/desktop/releases/<version>/`:

- `NetSec-Setup-<version>.exe`: the installer people download (about 14 MB);
- `NetSec-<version>-x64.zip.001`, `.002`, ...: the payload parts, uploaded to the
  same GitHub release (tag `v<version>-windows`);
- `SHA256SUMS-<version>.txt`.

The installer is per-user and needs no administrator rights. It downloads the
parts from that release over HTTPS (or reads them from a folder with
`--source <dir>`), resumes interrupted downloads, and checks every part and the
joined ZIP against the hashes embedded at build time, then every unpacked file
against the package's seal (`runtime_assets.json`). It installs to
`%LOCALAPPDATA%\Programs\NetSec` by default with a folder swap that is retried
while a file is briefly locked and rolled back on failure. It keeps an already
downloaded language model (copied when the old install is on another drive; never
deleted on failure: it goes back, or waits in `<folder>.model` for the next try).
It finds an old Electron install (0.6.x) registered for the current user (HKCU)
and removes it through its own quiet uninstaller, after the new version is in
place unless both share one folder. It adds a Start-menu shortcut (Desktop
optional) and an Apps & features entry. `uninstall.exe --uninstall` removes it
again; settings in `%APPDATA%\NetSec` stay unless the person ticks the box to
remove them. The installer links the vcruntime statically (only the Windows UCRT
is imported), so it needs no Visual C++ Redistributable. Unattended use:
`--quiet`, `--dir <path>`, `--no-desktop-shortcut`, `--log <file>`. Design:
`docs/superpowers/specs/2026-12-17-setup-bootstrapper-design.md`.

The installed application does not require Node, Python, Rust or credentials.
`experiment.build_desktop` is the legacy Python freeze path, not this release's
build command. No Npcap redistributable is bundled; packet capture remains an
optional explicit driver-dependent capability. The ordinary app starts offline;
detectors run on the CPU and only the language server uses a free GPU. The
installer is not code-signed, so Windows SmartScreen may warn before it runs.

## Verification

```powershell
.\.venv\Scripts\python.exe -m tools.verify_native_app --phases models,xai,english,partial,live77
.\.venv\Scripts\python.exe -m tools.verify_native_chat --output artifacts/locked_explainer_20261031/verification/chat
.\.venv\Scripts\python.exe tools/eval_explainer.py
.\.venv\Scripts\python.exe -m tools.verify_native_ownership --output artifacts/native-ownership-check
.\.venv\Scripts\python.exe run_demo.py
.\.venv\Scripts\python.exe run_demo.py --sample benign
.\.venv\Scripts\python.exe run_demo.py --sample ddos
.\.venv\Scripts\python.exe run_demo.py --sample scan
.\.venv\Scripts\python.exe run_demo.py --sample unknown
.\.venv\Scripts\python.exe -m pytest evaluation -v
```

Run `cargo test --workspace` inside `rust/netsec`. Runtime checks never train,
load locked held-out tests or start packet capture. The state race tests in
`crates/desktop/src/logic` are regression evidence, not detector accuracy evidence.

The React renderer's and the Electron shell's Node test suites, and
`tools/verify_native_desktop.py`, which drove the Electron window, were removed
with them in 0.7. The React rules and their test cases live on as Rust tests in
`crates/desktop/src/logic`. Open item: the `http` and `browser` phases of
`tools.verify_native_app` and `tools.verify_native_chat --browser` still load the
web pages that `netsec-runtime.exe` served from the renderer's build output, so
in a clean checkout they have nothing to load.

## Native window (egui, since 15 December 2026)

The fully native Windows app lives in `rust/netsec/crates/desktop` (binary `NetSec.exe`, eframe/egui 0.38 on wgpu).
It hosts `netsec-runtime` in-process through `crates/runtime/src/service.rs`; there is no web view, Node or loopback
HTTP in this path. The Electron shell and the React renderer were removed in 0.7 (owner decision, 16 December 2026);
the window icon now lives in `crates/desktop/assets` (`icon.png`, `icon.ico`).

```powershell
. .\.tools\msvc-env.ps1            # local VS Build Tools; sets $cargo
cd rust\netsec
& $cargo test -p netsec-desktop    # unit tests
& $cargo test -p netsec-desktop e2e -- --ignored --test-threads 1   # whole-window run; needs the local dev runtime
& $cargo build -p netsec-desktop --release
```

Debug builds only: `NETSEC_DEV_SHOTS=<dir>` (with `NETSEC_DEV_SHOTS_ONLY=<name>`) saves screenshots of every screen;
`NETSEC_DEV_SLOWMO=<factor>` slows the app clock; `NETSEC_DEV_FRAMETIMES=<file.csv>` logs frame times and, with
`NETSEC_DEV_PERF=1`, a scripted pass over every page; `NETSEC_DATA_DIR` and `NETSEC_INSTANCE` keep test runs apart.

Boot pacing: the boot checklist lasts at least 2 s, and each step shows as active for at least 280 ms (slow steps are
never padded). The ring eases between steps, and the orbit repaints at the display's refresh rate. When the runtime
is ready, the ring finishes and the boot column fades away. The workspace then enters gently: 150 ms hidden, so its
heavy first frame is unseen, then a 1.2 s fade and rise, header included.

CI (`.github/workflows/ci.yml` in the delivery checkout) builds the desktop and installer crates and runs every test
that does not need local-only artifacts. `release.yml` builds `NetSec.exe` as a workflow artifact only: it publishes
no GitHub release. The installer is built on the build PC, where the local-only package it describes exists.

## Ownership and packaging

`NetSec.exe` hosts the runtime in-process, so there is no loopback session to
authenticate and no renderer process. Windows job ownership retires native
descendants (prediction workers and `llama-server`) even on a forced exit.
The Electron shell's token bootstrap, preload bridge and navigation guards went
with it in 0.7. `netsec-runtime.exe`, the HTTP adapter kept for the verification
tools, still requires its per-launch 256-bit session token (header or HttpOnly,
SameSite cookie) and stops on parent-stdin EOF or explicit shutdown.

Staging seals the native executable (`bin/NetSec.exe`), approved native model
exports, the language model and its license, and license notices. For both llama
folders (`native-b11564` CPU and `native-b11564-cuda`) it stages exactly the files
the runtime pins: `llama-server.exe`, every DLL except the other llama.cpp tools'
entry DLLs, and the folder's license files (`tools/stage_native_app.py`
`closure_names`, mirrored from `language/server.rs` `closure()`). The VC runtime
DLLs are copied beside the native executable and both llama servers. Build
validation rejects changed or unsealed files. The runtime verifies shared assets
at startup and model bytes on model loading; the 2.5 GB GGUF and the CUDA files are
size-checked at startup and hashed by a background pass before the language
server first starts.

Migration evidence and recoverable source snapshot:
`artifacts/app_electron_react_20261024/`. The retired Tauri tree is retained there
for recovery and excluded from source delivery. Existing research artifacts are
unchanged. Direct installation verification on this PC is distinct from clean-VM
qualification, signing and Microsoft Store certification; those are separate gates.

Historical (24 October 2026): the removed renderer's tooling was checked against
[React build tooling](https://react.dev/learn/build-a-react-app-from-scratch) and
[Vite setup and Node requirements](https://vite.dev/guide/); its versions were
pinned in the renderer and Electron lockfiles, which left with them in 0.7.
