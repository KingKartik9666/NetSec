# epaint 0.38.0, patched for NetSec

Source: the published crate `epaint` 0.38.0 from crates.io (https://crates.io/crates/epaint/0.38.0), licensed
MIT OR Apache-2.0: `LICENSE-MIT` and `LICENSE-APACHE` here are the texts from the egui repository at tag 0.38.0. Upstream: https://github.com/emilk/egui. Used through `[patch.crates-io]` in
`rust/netsec/Cargo.toml`. Each changed function or block carries a `NetSec patch` comment, and the files and items
named below are the complete list; all other files are byte-for-byte 0.38.0.

The patches remove stalls in the first frame of a page and after a theme change. In both, egui rasterizes a few
hundred glyphs and uploads the font atlas. They change no rendering: glyph bitmaps, hinting and the atlas contents
are the same as upstream's.

## Patches

1. **Hinting instances kept per size** (`src/text/font_face.rs`, `hinting_instance`, `MAX_HINTING_INSTANCES`).
   Upstream keeps one `skrifa` `HintingInstance` per face. It reconfigures that instance whenever the text size
   changes, which runs the font's control-value program (about 0.1 ms). One page mixes several sizes, so this ran for
   nearly every new glyph. The patch keeps up to 8 configured instances per face, most recently used first.
   - When a font's hinting program fails at a size, the glyph is drawn unhinted, as upstream does: a reused instance
     is kept after a failed `reconfigure` (skrifa leaves it at the new size with hinting off), and if a new instance
     cannot be created the glyph is drawn with `DrawSettings::unhinted`.
2. **Hinting instances survive an options change** (`src/text/font_face.rs`, `set_options`). A theme change changes
   `TextOptions`, and upstream rebuilt the instances. They depend only on outlines, size, location and target, so
   they are kept while hinting stays on.
3. **One `vello_cpu` render context per thread** (`src/text/font_face.rs`, `RASTERIZER`). Upstream built a new context,
   with its tile and strip buffers, for every glyph. The patch resets and resizes one thread-local context
   (`RenderContext::reset_and_resize`).
4. **Font atlas image shared, not copied** (`src/texture_atlas.rs`, `image: Arc<ColorImage>`). A full delta used to
   clone the whole image: 4 to 8 MB at 8192 x 128 to 256. Now it shares it. Writes go through `Arc::make_mut`, which
   copies only if a delta is still alive.
5. **Atlas starts at 128 rows and is renewed at the height it used** (`src/text/glyph_atlas.rs`: `new`,
   `with_height`, `renewed`, `RENEWED_MAX_ROWS`, `clear`; `src/texture_atlas.rs`: `used_rows`; `src/text/fonts.rs`:
   `set_options`).
   - The home page alone grows a 32-row atlas to 128. Each step re-uploaded the whole texture into a new GPU
     allocation.
   - Upstream started a new 32-row atlas after a theme change, so it grew back step by step. The patch sizes the new
     atlas for the rows the old one used, rounded up to a power of two, between 128 and 512 rows (8192 x 512 RGBA is
     16 MiB). The usual result is the old height, which lets patch 6 reuse the texture.
   - The cap keeps a one-off spike (a zoom, a high-DPI monitor) from being carried through the session and re-filled
     at every theme change.
   - `clear()` (the atlas is full, so it is mostly churn) starts again at 128 rows.
6. **A renewed atlas reuses the painter's texture** (`src/texture_atlas.rs`: `clean_rows`, `reuse_texture_of`,
   `take_delta`).
   - When the renewed atlas has the same size and the painter already holds the old one, the first delta is a
     partial one: the rows in use, full width, down to the padding row under the lowest glyph. It is not the whole
     image.
   - Rows not yet sent go whole, so linear filtering never samples what the old atlas left there.
   - If the old atlas was never sent, or the size differs, the first delta stays full.
   - Unit tests are in `texture_atlas::tests` and `text::glyph_atlas::tests`.

A harfrust `ShapePlan` cache was also tried. It was dropped: no measurable gain once patches 1 and 3 were in.

## Measurements

Conditions:
- Release build with the app crate's debug assertions on.
- RTX 4050 Laptop GPU, Direct3D 12, 1480 x 980 window, 144 Hz.
- Timings come from temporary probes, since removed.
- The scripted run is `.tools/wip/polish/motion/perf.ps1`.

| What | Before | After |
|---|---|---|
| Hint reconfiguration, first home frame after a theme change | 1.3 ms | 0.01 ms |
| `vello_cpu` work per page (first frame) | 1.45 ms | 0.95 ms |
| Home page, first frame layout | 6.3-7.4 ms | 4.1-5.9 ms (2.7-3.9 after a theme change) |
| CSV page, first frame layout | 10-11 ms | 5-7 ms |
| Atlas upload on a theme change | full 8192 x 256, 0.7-15 ms | 8192 x 88 rows, 0.23-0.26 ms |

**Still open:** the first visit to the CSV page grows the atlas from 128 to 256 rows. That is one new texture
(about 1.4 ms) plus an 8 MB upload (3-8 ms), once per session. Starting at 256 rows would avoid it, at 4 MB more
CPU and 4 MB more GPU memory in every session. That trade was not taken.

## Upgrading egui

On an egui upgrade, check whether the new epaint fixed each item:
- 1 and 2: the hinting instance in `font_face.rs`.
- 3: the render context in `rasterize_glyph`.
- 4: `ImageDelta::full` in `TextureAtlas::take_delta`.
- 5 and 6: `GlyphAtlas::new`, `Fonts::set_options` and the atlas.

Copy the new crate here and re-apply only the patches that are still needed. Run `texture_atlas::tests`,
`text::glyph_atlas::tests` and the `perf.ps1` scenarios. If none are needed, delete this folder and its
`[patch.crates-io]` line.

Patch 6 does not depend on the vendored egui-wgpu: its first delta is a partial one (`pos` set), and upstream
egui-wgpu already writes partial deltas into the existing texture. egui-wgpu's patch 3 only covers full deltas, so
the two can be upgraded separately.
