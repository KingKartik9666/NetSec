# Look: Modern | Legacy (native desktop app) — short design

Date: 16 December 2026. Owner request: "make 2 settings, modern look vs legacy look, previous design in legacy and
the newer idea complete transparent look in modern". The owner accepted the proposed design (reply "also …").

## Intent
Legacy keeps today's Graphite & Iris look: an opaque painted page with aurora and dot field, under glass panels.
Modern makes the whole window see-through. The Windows 11 Acrylic blur of the desktop shows behind a theme tint,
and the glass cards, sliders, menus and navigation are kept.

## Decisions
- **Settings → Appearance:** a "Look: Modern | Legacy" control under Theme. It switches live, with no restart.
- **Default:** Modern on Windows 11 build 22621 or later, with Transparency effects on, DirectX 12 available and
  high contrast off. Otherwise the control is disabled, with the reason shown, and the app draws Legacy. A saved
  "modern" choice is kept and applies again once the conditions hold.
- **Stored** in `preferences.json` as `"look": "modern" | "legacy"`; other keys are kept. If the key is absent,
  the default above applies.
- **Modern backdrop:** a theme tint (dark 0.80, light 0.78 alpha; the lowest that keeps the dark theme's status colours distinct) over Acrylic, the aurora at 60 %, and no dot
  field. Glass keeps its current alpha.
- **Legibility:** every text colour must keep the same 4.5:1 rule, tested against the worst case behind the window
  (pure white for dark, pure black for light). Modern uses stronger muted, quiet, accent and status colours to
  meet it. The test is the contract.
- **Transitions:** the tint eases between 1.0 and the Modern value (0.35 s) when the look changes. In Modern a
  theme change crossfades: the circular wave can't hide the new page behind a translucent old frame. The page
  haze removes the known tint from its screenshot, so it does not stack.

## Window mechanics (spike, `.tools/wip/spike-acrylic`)
- wgpu DX12 with the DirectComposition swap chain (`DxgiFromVisual`); the window is created transparent; the
  clear colour is transparent.
- winit's GDI redirection surface is opaque white under the swap chain. Set the class brush to `BLACK_BRUSH`,
  fill once, then invalidate: under blur-behind, GDI black is alpha 0.
- Modern: `DWMWA_SYSTEMBACKDROP_TYPE` = 3 (transient/Acrylic) and `DwmExtendFrameIntoClientArea` with margins
  (0,0,0,10000). Margins of -1 make DWM draw its own caption buttons. Legacy: backdrop type 1 (none) and today's
  margins (top 1).
- If the DX12 renderer can't start, the app restarts its window on the default renderer, opaque, with Modern
  unavailable.

## Approaches considered
1. **System Acrylic via DWM (chosen):** real blur of the desktop, system-managed, and cheap for the app.
2. Undocumented `SetWindowCompositionAttribute` Acrylic: unsupported API, and no better result on Windows 11.
3. A fake blur from a wallpaper screenshot: wrong when windows overlap, and costly.

## Non-goals
Per-window transparency sliders, Mica, Windows 10 blur, and changes to Legacy's appearance.
