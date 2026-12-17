# What's new in NetSec 0.7.0

NetSec is now a native Windows app, and it installs from a small online installer.

- **A native app.** NetSec.exe draws its own window (Rust with egui on DirectX 12). The Electron shell and its built-in browser are gone. On the build PC (RTX 4050 laptop), the first frame appears 0.8 s after launch. Idle on Home, the app uses about 200 MB of private memory, or about 250 MB while the language-model offer is showing.
- **Two looks.** Choose in Settings › Appearance:
  - **Modern**: the window shows the blurred desktop behind it. The Glass slider goes smoothly from clear to blur to matte. Modern needs Windows 11 version 22H2 or later, with Transparency effects on and no contrast theme; on other PCs NetSec uses Legacy.
  - **Legacy**: the painted background of earlier versions.

  The dark theme is now a titanium grey-black in both looks. A theme change spreads out from the theme button: as a soft gradient in Modern, as a circle in Legacy.
- **Smoother page and theme changes.** The slowest frame when opening a page dropped from 16-24 ms to about 6.4 ms (Live) and from about 11 ms to about 4.4 ms (Settings). A theme change dropped from about 12 ms to 6-7 ms. These figures are CPU time per frame on the build PC, measured with the same scripted run before and after.
- **An online installer.** Download only `NetSec-Setup-0.7.0.exe` (14 MB). It works like this:
  - It downloads the app (878 MB in two parts) from this release, and resumes if the connection drops.
  - It checks each part and the whole download against SHA-256 values built into the installer. It then checks every unpacked file against the package's sealed file list.
  - It installs for your Windows account only, so it needs no administrator rights. The default folder is `%LOCALAPPDATA%\Programs\NetSec`.
  - It adds a Start menu shortcut (a desktop shortcut is optional) and an entry in Settings › Apps, where you can uninstall NetSec again.
  - It does not need the Visual C++ Redistributable.
- **Upgrading from 0.6.x.** The installer finds a 0.6.x installed for your Windows account. It keeps that version's language model, so you do not download 2.5 GB again. It then removes the old version with its own uninstaller. Your settings in `%APPDATA%\NetSec` stay. If 0.6.x was installed for all users, uninstall it in Settings › Apps first.
- **The language model is downloaded separately.** It is not part of the installer. On first start, NetSec offers to download it (2.5 GB, from the `language-pack-1` release). Without it, written explanations use labelled templates.

To install without the installer downloading anything, put `NetSec-Setup-0.7.0.exe` and both `NetSec-0.7.0-x64.zip.00*` parts in one folder. Then run `NetSec-Setup-0.7.0.exe --source "<that folder>"`. The parts are still checked against the built-in SHA-256 values.

Known limits:
- The installer and the app are not code-signed. Windows SmartScreen may say "Windows protected your PC". Choose **More info**, then **Run anyway**. On PCs with Smart App Control turned on, Windows may block the installer. You can compare the files with `SHA256SUMS-0.7.0.txt`.
- Windows 10 or 11, 64-bit, is required.
- In Modern, while the Glass slider is between Clear and Matte (the default), NetSec leaves its own window out of screen capture. Screenshots, recordings and screen sharing then show what is behind NetSec. Before sharing your screen, set Glass to Clear or Matte, or choose Legacy.
- The installer no longer offers to download Npcap. For live packet-header mode, install Npcap yourself; the Live page links to npcap.com.
- Behind a proxy that uses an automatic configuration script, set `HTTPS_PROXY`. Or download the two parts in a browser and use `--source` as above.
- The live model's limits from 0.6.2 still apply. It was trained on recordings from an IoT test lab and has not been validated on real traffic from this PC. Treat any live verdict as a hint to look closer, not a detection.
