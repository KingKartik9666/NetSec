# egui-wgpu 0.38.0, patched for NetSec

Source: the published crate `egui-wgpu` 0.38.0 from crates.io (https://crates.io/crates/egui-wgpu/0.38.0), licensed
MIT OR Apache-2.0: `LICENSE-MIT` and `LICENSE-APACHE` here are the texts from the egui repository at tag 0.38.0. Upstream: https://github.com/emilk/egui. Used through `[patch.crates-io]` in
`rust/netsec/Cargo.toml`. Each changed function or block carries a `NetSec patch` comment, and the files and items
named below are the complete list; all other files are byte-for-byte 0.38.0.

NetSec takes a screenshot of its own window (`ViewportCommand::Screenshot`) at every page change and every Modern
theme change. The outgoing page fades over the new one, and the theme spreads out from the button. These patches
take the work of a capture and of large texture updates off the render thread. Rendering is unchanged.

## Patches

1. **Screenshot readback buffer reused** (`src/capture.rs`: `CaptureState::spare`, `lent`, `copy_textures`). Every
   capture used to allocate a buffer the size of the window, about 6 MB at 1480 x 980. The last buffer is now kept and
   reused once its pixels have been read.
   - An `AtomicBool` marks a buffer as in use until it is read.
   - A capture that finds the buffer busy, or the wrong size, allocates a new one.
   - A buffer whose mapping failed is never reused.
   - Cost: the kept buffer holds about 6 MB of host-visible memory after the first capture.
2. **Screenshot pixels converted on a worker thread** (`src/capture.rs`: `read_screen_rgba`, `read_mapped`,
   `take_and_run`).
   - The `map_async` callback runs inside `Queue::submit` or `Device::poll` on the render thread. Converting a
     window of pixels there took 2-3.5 ms per capture.
   - eframe counts that time as "vsync", so it did not show in `frame.info().cpu_usage`.
   - The conversion now runs on a short-lived thread named `egui-wgpu-capture`, falling back to inline if the thread
     cannot start. wasm32 still converts inline.
   - The swizzle has one loop per surface layout (RGBA, BGRA) with literal channel positions in `chunks_exact(4)`,
     so it needs no bounds checks. (An earlier version passed the positions as runtime indices, which did not
     vectorize.)
3. **Same-size full texture updates written in place** (`src/renderer.rs`, `update_texture`). A full `ImageDelta`
   the same size, with the same options, as the existing texture is written into that texture. Upstream allocated a
   new one each time.
   - A new allocation took up to 15 ms when the GPU allocator had to reserve a new block.
   - It is independent of the vendored epaint: epaint's patch 6 sends partial deltas, which upstream already writes
     into the existing texture.
4. **Capture pipeline built ahead of time** (`src/winit.rs`, `Painter::capture_warm`). The screenshot render pipeline
   (shader compilation) was built on the first capture and stalled that frame by about 8 ms. It is now built on a
   thread, `egui-wgpu-capture-init`, when the device is created. The first capture takes it, if it targets the same
   format.

## Measurements

Conditions:
- Release build with the app crate's debug assertions on.
- RTX 4050 Laptop GPU, Direct3D 12, 1480 x 980 window, 144 Hz.
- Timings come from temporary probes, since removed.
- The scripted run is `.tools/wip/polish/motion/perf.ps1`.

| What | Before | After |
|---|---|---|
| Pixel conversion per capture, on the render thread | 2.3-3.5 ms | 0 (1.8-3.8 ms on the worker) |
| First capture, pipeline creation | about 8 ms | 0 |
| Readback buffer per capture | new 5.8 MB buffer | reused |
| Full re-upload of an existing same-size texture | new texture, 2-15 ms | write only |

Together with the app's own changes, the worst CPU frame of a page change dropped. These are eframe's
`frame.info().cpu_usage`, which leaves out time spent waiting inside `Queue::submit` (eframe counts it as vsync), so
they do not show waits on locks a worker thread holds:

| Page change | Before | After |
|---|---|---|
| Live | 16-24 ms | 6-7 ms |
| Settings | 10.6-11.1 ms | about 4 ms |
| Help | 8-9.5 ms | about 3.6 ms |
| Theme change | about 12 ms | 7-8 ms |

The app's own changes are background page snapshots and native textures in `crates/desktop`.

## Upgrading egui

On an egui upgrade, check each item in the new egui-wgpu:
- 1 and 2: the buffer in `CaptureState::copy_textures` and the work in the `map_async` callback.
- 3: whether `Renderer::update_texture` still allocates on every full delta.
- 4: whether `CaptureState` is still created on the first capture.

Copy the new crate here and re-apply only the patches that are still needed. Then check, in the running app, page
changes, the Modern theme spread and the Legacy cross-fade (`--devshots`). If none are needed, delete this folder and
its `[patch.crates-io]` line. The vendored epaint can be upgraded separately.
