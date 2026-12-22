# Kinema — AI Depth, Lighting & Optical Finishing Suite (OpenFX)

**Kinema** (*from Greek κίνημα, "motion / cinema"*) is a standalone, open-source Linux OpenFX plugin suite designed to bring **3D depth-aware optics, atmospheric light scattering, virtual 3D relighting, and filmic highlight behavior** to non-linear editors — built and tested primarily for **Lightworks 2026** and compatible with other Linux OpenFX hosts.

> **Philosophy:** Kinema is **not** a replacement for your editor's color grading suite. It is a **companion cinema-simulation toolset** meant to be paired directly with your host application's native Color Correction, Curves, and LUT tools (such as Lightworks' color grading workflow). Real cinema footage looks "cinematic" not just because of color palettes, but because of **3D light falloff, lens optics, atmospheric scattering, and film halation** — Kinema brings those physical optical layers to ordinary digital video using local AI 3D depth estimation.

*(While modern depth-assisted finishing tools across the industry — including tools found in suites like DaVinci Resolve — helped spark the initial idea, Kinema is built from scratch as an independent, lightweight, open-source OpenFX architecture with its own shared neural cache and optical rendering pipeline.)*

---

## Included Effects (`VFX → Kinema`)

All **10 plugins** live inside **one single `Kinema.ofx.bundle`** and share **one ONNX Runtime GPU engine, one dedicated headless OpenGL 3.3 GPU renderer (`KinemaGL`), and one cross-plugin frame cache**. Stacking multiple Kinema effects computes AI masks/depth **only once per frame** — and for maximum 4K speed inside Lightworks, **`Kinema Studio`** chains `Beauty → Look → Color Punch → Palette` back-to-back inside VRAM in `<1 ms` with a single host transfer!

| Plugin | Role | Default AI Model |
|---|---|---|
| **`Kinema Studio`** *(All-in-One GPU Hub)* | **1-Pass VRAM Master Pipeline** chaining **`0. Kinema Beauty` → `1. Kinema Look` → `2. Kinema Color Punch` → `3. Kinema Palette & Skin`** back-to-back inside GPU memory (`~0.4–0.9 ms` shader time at 4K 16-bit, **~25–43 fps** with live AI!). Each stage has its own Enable toggle (`0 ms` when off) and eliminates redundant host OpenCL↔CPU transfers on long 4K edits. | `3D Depth (Cinema Planes)` + `RVM 384px` + `Face468` *(only when enabled)* |
| **`Kinema Beauty`** *(Anatomical Retouch)* | **Cinema skin & face retouching** (GPU-accelerated `~0.4 ms` shader at 4K!): 3-band edge-preserving Frequency Separation (`Skin Even` + natural `Pore Keep`), **GPU 8-tap Ring Spot-Outlier `Blemish` healer**, **infraorbital `Under-Eye` bag & dark-circle flattener**, blotchy `Tone Even`, and `Soft Glow` across **all Fitzpatrick I–VI skin tones**. Pairs with lightweight `2.6 MB` **YuNet + 468-point MediaPipe FaceMesh** models so eyes, eyelids, lashes, eyebrows, nostrils, and lips stay **100% untouched** (`0.000` change) with color-coded mask preview and graceful pure-GPU fallback. | `Face468` (`2.6 MB`) + optional `RVM 384px` |
| **`Kinema Look`** *(Flagship)* | Highlight-safe filmic **`Exposure`**, optical cinema **`White Balance` / `WB Tint`**, selectable **`Mask / Depth`** (`3D Depth (Cinema Planes)`, `3D Depth (Full)`, `AI People (Fast Video)`, `AI Subject`, or `Off (Optics & Film Only)`), atmospheric light scattering, 3-scale optical highlight bloom, 35mm warm halation, **Medium Format 3D presence & lens character**, and **analog celluloid** (multi-scale chroma grain, `Print Toe`, `Gate Weave`, `Flicker`, `Dust`) with Format Presets, headless GPU acceleration (`<1 ms` shader), SIMD `FastCPU` fallback, instant pass-through, and **Bake AI Pass**. | `3D Depth (Cinema Planes)` *(or Fast Video People / Off)* |
| **`Kinema Color Checker`** | **24-patch ColorChecker Classic camera color matching** for **Log** (S-Log3, C-Log2, V-Log, F-Log2, Universal Log auto-fit), **RAW / Linear**, **Rec.709**, **Rec.2020**, and **HLG**. Features automatic chart detection, 4 interactive corner pins with live split-swatch ΔE overlay, **3×3 Cinema Matrix** and **3×6 Root-Polynomial** solvers, **Keep Source Log (Pre-LUT)** mode, persistent export calibration, and **`33³ .cube` LUT export**. | None *(Real-time CPU)* |
| **`Kinema Color Punch`** | **Log-respecting pre-LUT color puncher** (GPU-accelerated `<0.4 ms` at 4K!): makes footage pop with perceptual Oklab vibrance, photochemical subtractive dye density, glossy **Wetness** sheen, halo-free tactile **Grit**, and **Sweet Glow ↔ Moody Slate** toning while guarding skin tones and Log highlights cleanly *before* downstream color LUTs. | None *(GPU Accelerated)* |
| **`Kinema Palette`** | Reference color-match & look-transfer tool (**Oklab IDT**, **MKL**, or **Split-Tone Zones**) **plus universal Fitzpatrick I–VI Cinema & Print Skin Tone Perfector** (GPU-accelerated `17³` hardware 3D LUT + fast `384px` RVM people protection + dual-LUT `FastCPU` fallback) and 1-click **`.cube` 3D LUT export**. | None *(optional fast `384px` AI People protect)* |
| **`Kinema 3D Relight`** | Computes 3D surface normals directly from the AI Depth Map (`Cinema Planes` or `Full`) to cast virtual **Directional Key**, **3D Point**, or **Rim / Backlight** illumination with soft half-Lambert wrap, specular sheen, sculpted shadows, and **Bake 3D Depth**. | `3D Depth (Cinema Planes)` |
| **`Kinema Lens DOF`** | Optical bokeh and keyframeable **Rack Focus** with selectable **`Mask / Depth`** (`Cinema Planes`, `Full 3D Depth`, `AI People (Fast Video)` instant portrait bokeh, or `AI Subject`), specular highlight bloom, anamorphic oval squeeze, anti-hunt Focus Point lock, and **Bake 3D Depth**. | `3D Depth (Cinema Planes)` *(or Fast Video People)* |
| **`Kinema Subject Accent`** | Subtle figure-ground separation: gently lift, warm, and add clarity to foreground subjects while darkening, cooling, desaturating, or softening the background, with **Bake Mask/Depth**. | AI 3D Depth *(or Fast Video People / Subject)* |
| **`Kinema Mask & Depth`** | Utility node outputting clean 3D Depth Maps, **Video Human (RVM Fast)**, Subject Cutouts, or Panoptic People/Sky/Object mattes as **RGBA Cutout** or **B&W Matte** for your NLE's Masked Blend & compositing, with **Bake AI Mask / 3D Depth**. | AI 3D Depth *(or RVM / EoMT-S / BiRefNet)* |

---

## Key Architecture Highlights

- **Bring-Your-Own Models (Zero Lock-In, Zero Duplicates):** Use the built-in **Browse Models Folder…** or **Browse .onnx File…** buttons in the plugin UI to point Kinema to *any* directory where your `.onnx` models live. Share one models folder across multiple apps without duplicating gigabytes of weights.
- **Headless Hardware GPU Engine (`KinemaGL` via Dynamic EGL + OpenGL 3.3 Core):** Even inside OpenFX hosts that only pass CPU buffers (such as Lightworks 2026), Kinema spawns a dedicated persistent headless EGL GPU worker thread (`dlopen("libEGL.so.1")` — zero extra shared-library dependencies) with a 2-slot VRAM texture pool so AI inference and GPU rendering overlap concurrently. Automatically selects discrete NVIDIA / AMD / Intel hardware GPUs (skipping software `llvmpipe`), runs `Kinema Studio` / `Beauty` / `Look` / `Color Punch` / `Palette` shaders in **`~0.2–0.9 ms` at 4K 16-bit**, and seamlessly supports native OpenFX OpenGL render hosts (e.g. Resolve / Natron / Nuke).
- **Portable SIMD `FastCPU` Fallback:** On systems without a hardware GPU (or when `CPU Only` is selected), `Kinema Look`, `Kinema Palette`, and `Kinema Beauty` drop cleanly to portable CPU renderers (with zero-copy scanline-tiled SoA SIMD `target_clones` kernels for `SSE2` / `AVX2+FMA` / `AVX-512` and dual pre-baked `17³` LUTs) — fast and portable from older Intel laptops up to modern Ryzen 9 workstations.
- **Standalone AI GPU Runtime (`Auto: CUDA → WebGPU → CPU`):** Dynamically loads `libonnxruntime.so` (+ `libwebgpu_dawn.so` for cross-vendor Vulkan GPU acceleration on **NVIDIA, AMD, and Intel**) directly from inside `Kinema.ofx.bundle`. Automatically accelerates with **CUDA** if a CUDA-enabled ONNX Runtime provider + cuDNN 9 are present, and falls back gracefully to CPU if needed.
- **Bake AI Mask / 3D Depth (`Turn AI Off`):** Available across all 5 AI plugins (`Mask & Depth`, `Lens DOF`, `Subject Accent`, `3D Relight`, `Look`). Once your mask or 3D depth looks right, click **Bake AI Mask / 3D Depth…** to precompute a 16-bit lossless zlib-compressed `.kbm` sequence into a dedicated clip folder (with a native progress dialog, ETA, and Cancel) and **unload the AI model completely** for ~0.2 ms/frame real-time playback. Clicking **Clear Baked Mask (Re-Enable AI)** deletes the baked files and turns live AI back on.
- **Video-First Anti-Flicker 3D Depth (`Cinema Planes` + Video-Motion EMA):** Uses temporally locked 5%–95% depth normalization with automatic scene-cut resets, a **video-luma-motion-gated running EMA** (locking static walls and floors rock-solid while moving subjects stay ghost-free), and a dedicated **`3D Depth (Cinema Planes)`** mode that keeps foreground subjects crisp while smoothing noisy far-background chatter.
- **RAM-First Performance & SSD-Safe Caching:** All interactive caches (800-frame shared LRU AI cache, 256-frame anatomical face-mask cache, 6-session warm model pool, instant per-instance refined depth/matte/3D-normals/compact-bloom/grain caches, and 5s model-path cache) live **100% in RAM with zero disk writes** while editing or dragging sliders. Paired with **<= 640px Fast Guided Filter** (zero full-res intermediate allocations), **instant zero-copy pass-through** when neutral, **O(1) frame hashing**, optional **Disk Cache** (off by default), and a shared process-wide ONNX Runtime / WebGPU bridge for safe coexistence alongside `AIMaskDepthOFX` and `LightFlow Stabilizer`.
- **Clean Collapsible UI:** Organized with concise 1–2 word labels and folded OFX parameter groups (`Atmosphere`, `Bloom & Halation`, `Medium Format & Film`, `Skin Tone`, `Bake AI Pass`, `AI & Cache`) so only essential controls stay visible until needed.
- **Full Precision Pipeline:** Native support for **32-bit float**, **16-bit**, and **8-bit** OpenFX RGBA buffers (recommended: set Lightworks GPU precision to **16-bit or 32-bit float**).

---

## Compatible ONNX Models (Lightweight & Fast Video Recommended)

Place any of these `.onnx` models in a folder of your choice (up to 2 subfolder levels deep are scanned automatically) and select that folder via **Browse Models…**:

1. **AI 3D Depth Map *(Recommended Fast Default for Video)*:**
   - **Depth Anything V2 Small FP16** (`onnx-community/depth-anything-v2-small`, `onnx/model_fp16.onnx`, **~48 MB**) — **~10× faster** than ViT-Large (~10 ms/frame on GPU via WebGPU, lightweight enough for modest laptops/iGPUs); automatically prioritized & polarity-matched.
   - **Depth Anything 3 Small** (`*da3*small*.onnx`) — lightweight metric depth alternative.
   - **Depth Anything 3 Metric Large** (`*da3*metric*.onnx`, ~1.3 GB) — highest single-frame detail with dedicated sky score (selectable anytime via `Custom Model` if you also keep V2 Small installed).
2. **AI People / Video Human Matting *(Fastest Zero-Flicker Human Cutout)*:**
   - **Robust Video Matting — RVM MobileNetV3 FP32** (`PeterL1n/RobustVideoMatting` v1.0.0 `rvm_mobilenetv3_fp32.onnx`, **~15 MB**) — recurrent **video-native** human matting (~22–26 ms on CPU, zero VRAM, automatic recurrent memory across frames, cleanly ignores painted posters/murals). Used automatically for **`AI People (Fast Video)`** across `Kinema Look`, `Lens DOF`, `Subject Accent`, `Palette`, and `Mask & Depth`.
3. **AI Panoptic Categories *(Optional — Sky, Vehicles, Animals, Foliage, Objects, or fallback for People)*:**
   - **EoMT-S COCO Panoptic 640** (`*eomt*panoptic*.onnx`, ~92 MB) — cleanly separates People, Sky, Vehicles, Animals, Foliage, and Background (~45 ms on GPU).
4. **AI General Subject Cutout *(Optional — any non-human object silhouette)*:**
   - **BiRefNet Lite FP16/FP32** (`*birefnet*.onnx`), **RMBG** (`*rmbg*.onnx`), **IS-Net** (`*isnet*.onnx`), or **U2-Net** (`*u2net*.onnx`).
5. **AI Anatomical Face Landmarks *(Recommended for `Kinema Beauty` & `Kinema Studio` — `2.6 MB` total!)*:**
   - **OpenCV Zoo YuNet Face Detector** (`face_detection_yunet_2023mar.onnx`, **228 KB**) + **MediaPipe 468-Point Face Mesh** (`face_landmarks_mediapipe.onnx` / `face_mesh.onnx`, **2.4 MB**).
   - Place both inside your models folder (e.g. `models/face-beauty/`) — Kinema auto-detects them to strictly exclude eyes, eyelids, lashes, eyebrows, nostrils, and lips while locking **`Under-Eye`** onto the exact anatomical infraorbital crescents (supports up to 4 faces per frame with temporal landmark stabilization; falls back cleanly to pure-GPU retouching if omitted).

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
