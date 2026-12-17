# What's new in NetSec 0.7.0

NetSec is now a native Windows app, and it installs from a small online installer.

- **A native app.** NetSec.exe draws its own window (Rust with egui on DirectX 12). The Electron shell and its built-in browser are gone. On the build PC (RTX 4050 laptop), the first frame appears 0.8 s after launch, and the idle app uses about 200 MB of private memory.
- **Two looks.** Choose in Settings › Appearance:
  - **Modern**: the window shows the blurred desktop behind it. The Glass slider goes smoothly from clear to blur to matte, and a theme change spreads out from the button.
  - **Legacy**: the painted background of earlier versions.

  The dark theme is now a titanium grey-black in both looks.
- **Smoother page and theme changes.** The slowest frame of a page change dropped from 16-24 ms to about 7 ms (Live page) and from about 11 ms to about 4 ms (Settings). A theme change dropped from about 12 ms to 7-8 ms. These figures are CPU time per frame on the build PC.
- **An online installer.** Download only `NetSec-Setup-0.7.0.exe` (14 MB). It works like this:
  - It downloads the app (837 MB in two parts) from this release, and resumes if the connection drops.
  - It checks every part and every installed file against fingerprints built into the installer.
  - It installs for your Windows account only, so it needs no administrator rights. The default folder is `%LOCALAPPDATA%\Programs\NetSec`.
  - It adds a Start menu shortcut (a desktop shortcut is optional) and an entry in Settings › Apps, where you can uninstall NetSec again.
- **Upgrading from 0.6.x.** The installer finds the old version, keeps its language model (so there is no 2.3 GB download again) and removes the old version with its own uninstaller. Your settings and history in `%APPDATA%\NetSec` stay.
- **The language model is downloaded separately.** It is not part of the installer. On first start, NetSec offers to download it (2.3 GB, from the `language-pack-1` release). Without it, written explanations use labelled templates.

To install without the installer downloading anything, put `NetSec-Setup-0.7.0.exe` and both `NetSec-0.7.0-x64.zip.00*` parts in one folder. Then run `NetSec-Setup-0.7.0.exe --source "<that folder>"`.

Known limits:
- The installer and the app are not code-signed. Windows SmartScreen may say "Windows protected your PC". Choose **More info**, then **Run anyway**. You can compare the files with `SHA256SUMS-0.7.0.txt`.
- Windows 10 or 11, 64-bit, is required.
- The live model's limits from 0.6.2 still apply. It was trained on recordings from an IoT test lab and has not been validated on real traffic from this PC. Treat any live verdict as a hint to look closer, not a detection.
