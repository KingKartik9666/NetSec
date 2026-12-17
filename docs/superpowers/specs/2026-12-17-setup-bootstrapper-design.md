# NetSec 0.7 online installer (setup.exe): design

Date: 17 December 2026. Status: owner-approved direction (16 Dec: "Build setup.exe first", "like a setup.exe
that downloads everything like popular games"); the calls below are mine and open to correction.

## Intent

One small `NetSec-Setup-0.7.0.exe` on the GitHub release. The user runs it, it downloads the app from the same
release, checks every byte, installs per user without admin rights, adds shortcuts and an Apps & features entry,
and starts NetSec. It replaces the 0.6.2 Electron installer (923 MB NSIS file).

Goals: no manual unzipping; resumable downloads; nothing runs that has not been verified; clean uninstall; an
existing 0.6.2 install is replaced without losing settings or the 2.5 GB language model already downloaded.

Non-goals: code signing (no certificate; SmartScreen will warn, the release notes say so); machine-wide installs;
auto-update of an installed app; Windows on ARM.

Anti-goals: an installer that needs admin, leaves a half-installed app after a failure, or downloads from any
host other than GitHub.

## Approaches considered

1. **Online bootstrapper + split ZIP payload on the release (chosen).** Setup is ~10 MB; the payload is a standard
   ZIP of the sealed package, split into numbered parts below GitHub's 2 GiB asset limit. Parts are verified one by
   one, so a damaged part is fetched again alone. 7-Zip opens the split set directly, so a manual install still works.
2. Offline single installer (NSIS or a self-extracting exe with everything inside). Simple, but a 1 GB+ download
   that restarts from zero on failure, and not what the owner asked for.
3. Per-file downloads (one release asset per packaged file). Finest-grained resume, but ~150 flat asset names on
   the release page and ~150 HTTP round trips.

## Decisions

- **Payload**: everything `tools/stage_native_app.py` stages except the language model (GGUF). The app already
  downloads the model from `language-pack-1` on first launch, and its runtime treats it as optional. The CUDA
  runtime is included because startup size-checks it.
- **Release assets** (`v0.7.0-windows`): `NetSec-Setup-0.7.0.exe`, `NetSec-0.7.0-x64.zip.001` … `.00N`
  (parts of at most 512 MiB), `SHA256SUMS-0.7.0.txt`.
- **Trust**: the payload description (part names, sizes, SHA-256 of each part and of the joined ZIP) is compiled
  into setup.exe at build time. HTTPS only, GitHub hosts only, every redirect checked before connecting (same rules
  as the language pack). After extraction every file is checked against the package's own `runtime_assets.json`.
- **Location**: `%LOCALAPPDATA%\Programs\NetSec` (per user, no elevation), changeable. Download cache:
  `%LOCALAPPDATA%\NetSec\Setup\0.7.0`, kept across runs for resume, deleted after success.
- **Atomic install**: extract to `<dir>.installing`, verify, move the old folder aside, move the new one in, then
  delete the old one. Any failure rolls back; a running NetSec blocks the swap with a "close NetSec" message.
- **Upgrade from 0.6.2 (Electron)**: detected through its Apps & features entry. Before removal, a language model
  in the old install whose size matches the expected model is moved into the new install (the app re-hashes it
  before use). The old version is then removed with its own quiet uninstaller; it keeps `%APPDATA%\NetSec`, which
  the native app uses for settings and history.
- **Shortcuts and registration**: Start menu shortcut (always), Desktop shortcut (option, on), HKCU Uninstall
  entry `NetSec` with version, size, icon, quiet uninstall string.
- **Uninstall**: setup copies itself to `<dir>\uninstall.exe`. Uninstall asks once, removes the install folder
  (including any downloaded language model), shortcuts and the registry entry. Settings and history in
  `%APPDATA%\NetSec` stay unless the user ticks the box to remove them.
- **UI**: a small egui window in the app's titanium/light palette (same stack as the app, so no new GUI
  dependency): Welcome (folder, options, sizes) → Progress (bytes, speed, time left, Pause/Cancel) → Done
  (Start NetSec) or a plain-language error with Retry.
- **Local test mode**: `--source <folder>` installs from local parts (used by the release check before publishing).

## Left to the builder

Exact window layout and wording; part size tuning; ZIP compression level.
