# Kinema — AI Depth, Lighting & Optical Finishing Suite (OpenFX)

**Kinema** (*from Greek κίνημα, "motion / cinema"*) is a standalone, open-source Linux OpenFX plugin suite designed to bring **3D depth-aware optics, atmospheric light scattering, virtual 3D relighting, and filmic highlight behavior** to non-linear editors — built and tested primarily for **Lightworks 2026** and compatible with other Linux OpenFX hosts.

> **Philosophy:** Kinema is **not** a replacement for your editor's color grading suite. It is a **companion cinema-simulation toolset** meant to be paired directly with your host application's native Color Correction, Curves, and LUT tools (such as Lightworks' color grading workflow). Real cinema footage looks "cinematic" not just because of color palettes, but because of **3D light falloff, lens optics, atmospheric scattering, and film halation** — Kinema brings those physical optical layers to ordinary digital video using local AI 3D depth estimation.

*(While modern depth-assisted finishing tools across the industry — including tools found in suites like DaVinci Resolve — helped spark the initial idea, Kinema is built from scratch as an independent, lightweight, open-source OpenFX architecture with its own shared neural cache and optical rendering pipeline.)*

---

## Included Effects (`VFX → Kinema`)

All **8 plugins** live inside **one single `Kinema.ofx.bundle`** and share **one ONNX Runtime GPU engine + one cross-plugin frame cache**. Stacking multiple Kinema effects on the same clip computes the AI 3D Depth Map **only once per frame** — and once happy with your mask or depth map, you can **Bake it to disk and turn AI completely OFF** for locked real-time editing playback.

| Plugin | Role | Default AI Model |
|---|---|---|
| **`Kinema Look`** *(Flagship)* | Highlight-safe filmic **`Exposure`**, optical cinema **`White Balance` / `WB Tint`**, AI 3D Depth atmospheric light scattering, 3-scale optical highlight bloom, 35mm warm halation, **Medium Format 3D presence & lens character** (`Edge Softness`, $\cos^4$ `Vignette`, `Dye Density`), and **analog celluloid** (multi-scale chroma grain, `Print Toe`, `Gate Weave`, `Flicker`, `Dust`) with Format Presets, optional AI People protection, **Zero-AI auto-bypass** when depth sliders are 0, and **Bake AI Pass**. | AI 3D Depth Map *(auto-skipped if unused)* |
| **`Kinema Color Checker`** | **24-patch ColorChecker Classic camera color matching** for **Log** (S-Log3, C-Log2, V-Log, F-Log2, Universal Log auto-fit), **RAW / Linear**, **Rec.709**, **Rec.2020**, and **HLG**. Features automatic chart detection, 4 interactive corner pins with live split-swatch ΔE overlay, **3×3 Cinema Matrix** and **3×6 Root-Polynomial** solvers, **Keep Source Log (Pre-LUT)** mode, persistent export calibration, and **`33³ .cube` LUT export**. | None *(Real-time CPU)* |
| **`Kinema Color Punch`** | **Log-respecting pre-LUT color puncher**: makes footage pop with perceptual Oklab vibrance, photochemical subtractive dye density, glossy **Wetness** sheen, halo-free tactile **Grit**, and **Sweet Glow ↔ Moody Slate** toning while guarding skin tones and Log highlights cleanly *before* downstream color LUTs. | None *(Real-time CPU)* |
| **`Kinema Palette`** | Reference color-match & look-transfer tool (**Oklab IDT**, **MKL**, or **Split-Tone Zones**) **plus universal Fitzpatrick I–VI Cinema & Print Skin Tone Perfector** (luminance-relative chroma detection works cleanly across light, medium, and deep shaded dark skin tones without affecting neutral dark clothing — standalone or paired with a reference still) and 1-click **`.cube` 3D LUT export**. | None *(optional AI People skin protect)* |
| **`Kinema 3D Relight`** | Computes 3D surface normals directly from the AI Depth Map to cast virtual **Directional Key**, **3D Point**, or **Rim / Backlight** illumination with soft half-Lambert wrap, specular sheen, sculpted shadows, and **Bake 3D Depth**. | AI 3D Depth Map |
| **`Kinema Lens DOF`** | Metric-depth optical bokeh and keyframeable **Rack Focus**, with depth-ordered foreground/background occlusion protection, specular bokeh highlight bloom, anamorphic oval squeeze, anti-hunt Focus Point lock, and **Bake 3D Depth**. | AI 3D Depth Map |
| **`Kinema Subject Accent`** | Subtle figure-ground separation: gently lift, warm, and add clarity to foreground subjects while darkening, cooling, desaturating, or softening the background, with **Bake Mask/Depth**. | AI 3D Depth Map *(or AI People / Subject)* |
| **`Kinema Mask & Depth`** | Utility node outputting clean 3D Depth Maps, Subject Cutouts, or Panoptic People/Sky/Object mattes as **RGBA Cutout** or **B&W Matte** for your NLE's Masked Blend & compositing, with **Bake AI Mask / 3D Depth**. | AI 3D Depth Map |

---

## Key Architecture Highlights

- **Bring-Your-Own Models (Zero Lock-In, Zero Duplicates):** Use the built-in **Browse Models Folder…** or **Browse .onnx File…** buttons in the plugin UI to point Kinema to *any* directory where your `.onnx` models live. Share one models folder across multiple apps without duplicating gigabytes of weights.
- **Standalone GPU Runtime (`Auto: CUDA → WebGPU → CPU`):** Dynamically loads `libonnxruntime.so` (+ `libwebgpu_dawn.so` for cross-vendor Vulkan GPU acceleration on **NVIDIA, AMD, and Intel**) directly from inside `Kinema.ofx.bundle`. Automatically accelerates with **CUDA** if a CUDA-enabled ONNX Runtime provider + cuDNN 9 are present, and falls back gracefully to CPU if needed.
- **Bake AI Mask / 3D Depth (`Turn AI Off`):** Available across all 5 AI plugins (`Mask & Depth`, `Lens DOF`, `Subject Accent`, `3D Relight`, `Look`). Once your mask or 3D depth looks right, click **Bake AI Mask / 3D Depth…** to precompute a 16-bit lossless zlib-compressed `.kbm` sequence into a dedicated clip folder (with a native progress dialog, ETA, and Cancel) and **unload the AI model completely** for ~0.2 ms/frame real-time playback. Clicking **Clear Baked Mask (Re-Enable AI)** deletes the baked files and turns live AI back on.
- **RAM-First Performance & SSD-Safe Caching:** All interactive caches (800-frame shared LRU AI cache, instant per-instance refined depth/matte/3D-normals/bloom-pyramid/grain caches, and 5s model-path cache) live **100% in RAM with zero disk writes** while editing or dragging sliders. Paired with **He & Sun Fast Guided Filter**, **O(1) frame hashing**, optional **Disk Cache** (off by default), and a shared process-wide ONNX Runtime / WebGPU bridge for safe coexistence alongside `AIMaskDepthOFX` and `LightFlow Stabilizer`.
- **Clean Collapsible UI:** Organized with concise 1–2 word labels and folded OFX parameter groups (`Atmosphere`, `Bloom & Halation`, `Medium Format & Film`, `Skin Tone`, `Bake AI Pass`, `AI & Cache`) so only essential controls stay visible until needed.
- **Full Precision Pipeline:** Native support for **32-bit float**, **16-bit**, and **8-bit** OpenFX RGBA buffers (recommended: set Lightworks GPU precision to **16-bit or 32-bit float**).

---

## Compatible ONNX Models

Place any of these `.onnx` models in a folder of your choice (up to 2 subfolder levels deep are scanned automatically) and select that folder via **Browse Models Folder…**:

1. **AI 3D Depth Map *(Recommended / Default for all 5 effects)*:**
   - **Depth Anything 3 Metric Large** (`*da3*metric*.onnx`) — best quality, includes dedicated sky score for clean horizon/sky depth.
   - Also auto-detects **Depth Anything V2** (`*depth_anything*.onnx`) or any single-input depth `.onnx`.
2. **AI Panoptic People / Sky / Objects *(Optional — used by `Kinema Look` People Protect, `Subject Accent`, and `Mask & Depth`)*:**
   - **EoMT-S COCO Panoptic 640** (`*eomt*panoptic*.onnx`) — fast (~47 ms on GPU), cleanly separates People, Sky, Vehicles, Animals, Foliage, and Background.
3. **AI Subject Cutout *(Optional — crisp foreground silhouettes)*:**
   - **BiRefNet Lite FP16/FP32** (`*birefnet*.onnx`), **RMBG** (`*rmbg*.onnx`), **IS-Net** (`*isnet*.onnx`), or **U2-Net** (`*u2net*.onnx`).

---

## Building & Installing (Linux)

### Dependencies
- CMake ≥ 3.16, C++17 compiler (GCC / Clang)
- OpenCV development headers (`core`, `imgproc` — e.g. `sudo apt install libopencv-dev`)
- `zlib1g-dev`
- `kdialog` or `zenity` (for the native folder/file browse buttons in the UI)
- Prebuilt ONNX Runtime (`libonnxruntime.so` + `libwebgpu_dawn.so` for WebGPU GPU acceleration, or CUDA-enabled ONNX Runtime for NVIDIA CUDA)

### Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
chmod +x install.sh
```

### Install Into `/usr/OFX/Plugins/`
```bash
# Local install (symlinks an existing libonnxruntime.so -> 0 extra MB on disk):
./install.sh --ort-dir=/path/to/onnxruntime/lib

# Self-contained shareable bundle (copies libonnxruntime.so + libwebgpu_dawn.so into bundle):
./install.sh --bundle-runtime --ort-dir=/path/to/onnxruntime/lib
```

Restart Lightworks and open **VFX → Kinema**.

---

## Documentation
- Read the complete **[Kinema User Guide & Cinema Recipes](USER_GUIDE.md)** for recommended Lightworks node-routing orders, pairing **Kinema 3D Relight + Kinema Look + Color Grading**, manual rack-focus workflows, and playback performance tips.

## Contributing
Contributions, bug reports, new optical effects, performance improvements, and platform ports are warmly welcome! Feel free to open an issue or submit a pull request.

## Support This Project

Kinema is completely free and open-source. Building, testing, and refining these plugins takes meaningful time and resources — if this suite helps your editing workflow and you would like to support ongoing development, any contribution via **[PayPal](https://paypal.me/DanasAnis)** is deeply appreciated. Thank you!

## License & Third-Party Notices
- Kinema Effects Suite source code is licensed under the **[MIT License](LICENSE)**.
- OpenFX API headers in `third_party/openfx/include/` are licensed under the **[BSD-3-Clause License](third_party/openfx/LICENSE)** by the OpenFX project.
- Uses **OpenCV** (Apache-2.0), **zlib** (zlib License), **stb_image** (MIT / Public Domain), and dynamically loads **ONNX Runtime** (MIT) and **Dawn WebGPU** (BSD-3-Clause) at runtime.
- Individual `.onnx` model weights brought by the user remain subject to their respective authors' licenses.

## Disclaimer

> This project was created with AI assistance (Google Gemini) to solve my own video-editing workflow needs and is shared publicly in the hope that others find it useful and may want to improve it. All code and tools are provided "as is" under the MIT License, without warranty of any kind. Use at your own risk — please back up important projects before testing.
