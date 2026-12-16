# Look: Modern | Legacy (native desktop app) — design

Date: 16 December 2026. Owner request: "make 2 settings, modern look vs legacy look, previous design in legacy and
the newer idea complete transparent look in modern". Revised the same day by the owner (see "Revision, 16 Dec").

## Intent
Legacy keeps today's Graphite & Iris look: an opaque painted page with aurora and dot field, under glass panels. It
is a single, fixed option. Modern makes the whole window see-through, with the app's own effects (not Windows
Acrylic), and keeps the glass cards, sliders, menus and navigation. One Modern slider runs smoothly from Clear
through Blur to Matte, at any percentage, like a volume slider.

## Revision, 16 Dec (owner)
- "dont need windows acrylic, custom transparency effects, that show background": Acrylic is dropped.
- "in dark theme instead of dark blue make it a titanium grey-black": Modern dark is titanium grey-black. Legacy
  keeps its blue-black.
- "more transparent like with blur, not windows acrylic and a slider": the Modern blur is the app's own.
- "from clear to blur then matte in modern, for legacy a single option for previous design".
- "the slider shouldnt snap in 3 stages, it should be like as much as we want like volume slider".
- Asked whether to depend on Windows: the app can only blur what is behind it after capturing the screen there.
  The owner chose "a complete transparent window like glass and we post process blurs and settings into app
  window", which is the capture route below.
- "the light theme makes it background dulled out": Modern light's page is a slightly deeper grey and lets a
  little more through.

## Decisions
- **Settings → Appearance:** "Look: Modern | Legacy" under Theme switches live. In Modern, a "Glass" slider
  (0–100 %, any step) sits under it, labelled Clear at 0 and Matte at 100.
- **Default:** Modern on Windows 11 build 22621 or later, with Transparency effects on, DirectX 12 available and
  high contrast off; otherwise the control is disabled with the reason, and the app draws Legacy. A saved "modern"
  is kept. Glass default: 60 % (the strongest blur, at the tint the contrast contract was set for).
- **Stored** in `preferences.json`: `"look": "modern" | "legacy"` and `"glass": 0..100`; other keys kept.
- **Glass mapping** (s = slider / 100): the blur grows from none at 0 to its maximum (σ 30 points, the Fluent
  acrylic recipe's) at 0.6, as (s / 0.6)^1.5, and holds there. The page tint's opacity rises linearly from its Clear
  value (0.40 dark, 0.36 light) to the default tint (0.80 dark, 0.74 light) at 0.6, then to 1.0 at Matte. Both are
  continuous; no stops. Keyboard: arrows 1 %, Shift+arrows and Page Up/Down 10 %, Home/End; screen readers get the
  percentage. Saved when a drag ends and on each click or key step.
- **How it is drawn:**
  - At exactly 0 (Clear): no capture. The window's own per-pixel transparency shows the desktop behind the tint.
    NetSec appears in screenshots.
  - Between 0 and 100: the app captures the monitor behind its window (Windows Graphics Capture), blurs it, and
    draws it as its background under the tint. Windows only allows that capture with NetSec left out of screen
    capture (`WDA_EXCLUDEFROMCAPTURE`), so NetSec does not appear in screenshots, recordings or screen sharing
    while the slider is in this range. This is the owner's choice; the Settings copy says it plainly.
  - At exactly 100 (Matte): opaque, no capture, NetSec appears in screenshots. Legacy never captures.
- **Palettes:** Modern dark is titanium grey-black (#131416 page, neutral surfaces and glass, silver sheen instead of
  the iris and violet aurora, the iris accent kept, a silver checked segment). Modern light is #e1e4ea. No dot field.
- **Legibility:** every text colour keeps 4.5:1 against the worst case behind the window (pure white for dark, pure
  black for light) at the default glass setting; `contrast_ok_over_any_desktop` is the contract. Closer to Clear,
  text over a busy background is harder to read, by the owner's choice.
- **Transitions:** a look change eases the page between opaque and the Modern tint (0.35 s). In Modern without the
  blur, a theme change crossfades, and a page change fades the outgoing page instead of laying a tint sheet over the
  desktop. While the blur is drawn the window is opaque, so the theme wave runs as in Legacy, and the outgoing page
  stays in place (no drift or scale) and blurs no more than the background already is: its snapshot holds the
  background, which must not visibly move.
- **If the blur is refused** (exclusion or capture fails) it stays off for the session, Settings says why, and the
  slider sets the tint only. Capturing without the exclusion is never done (the window would blur into itself).

## Measured (16 Dec, RTX 4050 laptop, 1920×1080, perf build)
- Spike: WGC with `WDA_EXCLUDEFROMCAPTURE` shows what is behind the window (GDI grabs too); borderless capture is
  granted without a prompt; full-size readback 1.7 ms, mip chain plus a small level 0.2 ms.
- App: with the blur on, the window's affinity is 0x11 and a normal screen grab shows the test bands behind NetSec;
  at Clear and in Legacy it is 0 and NetSec is visible. Whole-process CPU over 5 s: 5 % of a core with a still
  background, 17.5 % with a background animating at 30 fps (each new capture repaints the window), 7 % at Clear,
  9 % in Legacy. Capture rate: at most 30/s, 15/s unfocused, 10/s on battery.

## Window mechanics
- wgpu DX12 with the DirectComposition swap chain (`DxgiFromVisual`); the window is created transparent; the clear
  colour is transparent. winit's GDI redirection surface starts opaque white: set the class brush to `BLACK_BRUSH`,
  fill once, invalidate (under winit's blur-behind, GDI black is alpha 0).
- No system backdrop in either look (`DWMSBT_NONE`, top margin 1 for the shadow).
- Capture (`capture.rs`): a background thread owns a D3D11 device and a WGC session for the monitor holding the
  window (borderless, no cursor, 33 ms minimum interval). It keeps the newest frame with a generated mip chain, reads
  back the smallest level that leaves at least 1.5 px of blur, finishes the blur on the CPU (three box passes each
  way), and hands the image to the UI, which maps it to the window's position on the monitor every frame. A slider
  change re-blurs the kept frame, since a still desktop sends no new frames. The session starts 60 ms after the
  exclusion is set, so the first frame already leaves the window out.
- wgpu creates the window's only DirectComposition target, so the blur cannot be a separate layer under the app; it
  is drawn first in the app's own frame.

## Approaches considered
1. **App-drawn blur from a capture of the screen behind the window (chosen):** the only way to a smooth blur
   amount. Costs: NetSec is left out of screen capture while blurred, and a continuous capture uses some GPU and
   battery.
2. Windows' own blur (Acrylic, or the undocumented blur-behind accent): fixed strength, so the slider would jump
   from sharp to blurred at one point. Acrylic was also rejected by the owner.
3. Capturing each window behind separately and compositing them: no exclusion needed, but fragile (z-order,
   minimised windows, one capture per window).

## Non-goals
Per-monitor blur when the window spans two monitors (the second monitor's part gets the tint only), Mica, Windows 10,
and changes to Legacy's appearance.
