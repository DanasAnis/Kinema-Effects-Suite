# Kinema User Guide & Cinema Finishing Workflows

This guide covers how to get the cleanest, most filmic results from the **Kinema** OpenFX bundle inside **Lightworks** (and other OpenFX hosts).

---

## 1. Core Setup Checklist (Lightworks)

1. **Set GPU Precision to 16-bit or 32-bit Float:**
   Go to **Project (top-left) → Video → Output → GPU precision → 16-bit floating point** (or **32-bit floating point**). This preserves smooth highlight roll-off, atmospheric gradients, and subtle shadow separation between Kinema and your color grade.
2. **Point Kinema to Your Models Folder Once:**
   Apply any Kinema effect, open **`AI & Cache`**, click **Browse Models…**, and select the folder containing your `.onnx` files. For the fastest real-time video workflow, we strongly recommend **`depth_anything_v2_small_fp16.onnx`** (48 MB, ~10 ms/frame) + **`rvm_mobilenetv3_fp32.onnx`** (15 MB, ~24 ms/frame on CPU, zero VRAM), optionally alongside `eomt-s-coco-640.onnx`, `da3-metric-large.onnx`, and `birefnet`.
3. **Always Pair Kinema With Your Host's Color Grading Tools:**
   Kinema creates *physical 3D lighting, optical depth, atmosphere, and highlight behavior* — your Lightworks **Colour Correction / Curves / LUT** nodes supply the creative color palette, contrast, and shot-to-shot matching.

---

## 2. Recommended Node Routing Recipes

### Recipe 0 — Fastest 4K All-in-One Workflow (`Kinema Studio` 1-Pass VRAM Pipeline)
When combining **Beauty + Look + Color Punch + Palette & Skin** on 4K timelines or long-form projects, use **`VFX → Kinema → Kinema Studio`** as a single node:
```text
Source Clip
  → Kinema Studio  (0. Beauty → 1. Look → 2. Color Punch → 3. Palette & Skin chained in VRAM!)
  → Lightworks Colour Correction / LUT (optional final polish)
```
- **Why it is 2×–4× faster than stacking separate OFX nodes in Lightworks:** Every separate OFX plugin requires Lightworks to transfer a full 4K frame between its OpenCL pipeline and CPU RAM. `Kinema Studio` transfers the 4K frame **once**, runs all enabled stages back-to-back inside GPU VRAM in **`~0.4–0.9 ms`** (running Beauty first on clean camera skin *before* film grain, bloom, and grading!), and hands the finished frame straight back (**~25–43 fps at 4K 16-bit**!).
- Toggle **`0. Enable Beauty`**, **`1. Enable Look`**, **`2. Enable Color Punch`**, and **`3. Enable Palette`** independently per clip (disabled stages cost `0.0 ms` and skip their AI models automatically).
- On long 4K exports, set **`AI Stride`** → **`Every 2nd Frame (2x Faster AI)`** inside `4. AI & Engine` — our GPU Fast Guided Filter still snaps depth and people edges razor-sharp to every single 4K frame!

---

### Recipe A — The Signature Cinema Look (`3D Relight` + `Kinema Look` + Lightworks Grade)
```text
Source Clip
  → (Optional: Color Debanding if 8-bit footage)
  → Kinema 3D Relight         (sculpt subtle directional or rim light)
  → Kinema Look               (3D depth atmosphere + highlight bloom + 35mm halation)
  → Lightworks Colour / LUT   (final contrast, hue balance, film print palette)
```
**Why this order works so well:**
- **`Kinema 3D Relight`** adds subtle 3D key/rim wrap onto real geometry *before* atmosphere and grading — try `Directional` or `Rim / Backlight` at modest `Light Intensity (0.35–0.75)` with high `Surface Wrap Softness (0.60–0.85)` so it feels like a soft studio source rather than a harsh spotlight.
- **`Kinema Look`** builds naturally on top of the relit scene:
  - Use the top-level highlight-safe **`Exposure`** (`-2.5..+2.5 EV` photographic Möbius curve — lifts dark shadows and balances midtones cleanly without blowing out bright skies/highlights) and optical **`White Balance` / `WB Tint`** (CTO/CTB printer-light balance with highlight-white protection) right before optics so exposure and warmth feed Bloom & Halation organically.
  - Inside **`Atmosphere`**, keep `Near Clear` around `0.15–0.30` so foreground subjects stay crisp, and balance `Haze (0.20–0.45)` + `Scatter (0.45–0.75)` so bright windows and practical lamps glow through the air.
  - Inside **`Bloom & Halation`**, pair `Bloom (0.35–0.70)` with **`Halation (0.15–0.40)`** and `Roll-Off (0.60–0.80)`.
  - Turn on **`Protect People`** when you want heavier haze or darker background exposure behind a talking subject while keeping skin and clothing clean.
  - Pick your **`Mask / Depth`** mode right at the top: **`3D Depth (Cinema Planes)`** *(default — keeps foreground subjects sharp, anchors the floor, and smooths noisy background depth chatter)*, **`3D Depth (Full)`** *(maximum spatial detail)*, **`AI People (Fast Video)`** *(uses recurrent RVM / EoMT-S for crisp person-vs-background separation with zero depth fluctuation)*, **`AI Subject (BiRefNet)`**, or **`Off (Optics & Film Only)`** *(guaranteed zero AI)*.
  - *Zero-AI Fast Tip:* Choosing **`Mask / Depth → Off`** (or setting `Haze`, `Soften`, `Bg EV`, and `3D Pop` to `0.0`) bypasses AI completely — and setting all sliders to `0` (or `Mix = 0`) triggers an instant zero-copy pass-through!
- **Lightworks Colour Correction / LUT** at the end ties the sculpted light, atmospheric depth, and highlight glow into one cohesive graded image.
- *Bonus:* Because `Kinema 3D Relight` and `Kinema Look` share the same `KinemaCore` depth cache, **Depth Anything 3 runs only once per frame** for the whole stack!

---

### Recipe B — Subtle Figure-Ground Separation (`Kinema Subject Accent`)
Sharp binary cutouts on video can reveal slight outline seams on hair or fast motion — **subtlety is the secret** to making `Kinema Subject Accent` invisible and cinematic:
- Leave **`Subject Detection`** on **`AI 3D Depth (Near = Subject)`** (default) for the smoothest, most natural spatial rolloff without hard silhouette edges, or switch to **`AI People (EoMT-S)`** when you need strict person isolation against a close wall.
- Keep **`Edge Feather`** at **`4–10 px`** and **`Guided Edge Snap`** at **`0.60–0.75`**.
- Use gentle separation values:
  - `Subject Exposure`: `+0.10 to +0.25 EV`, `Subject Warmth`: `+0.05 to +0.12`, `Subject Clarity`: `0.10 to 0.25`
  - `Background Exposure`: `-0.35 to -0.80 EV`, `Background Temperature`: `-0.15 to -0.35` (cooler background makes warm skin pop effortlessly!), `Background Saturation`: `0.75 to 0.90`.
- Use **`View Mode → Split Before / After`** to verify it looks like natural lighting rather than a cutout.

---

### Recipe C — Cinema Rack Focus & Shallow Depth of Field (`Kinema Lens DOF`)
- **Fastest Portrait Bokeh (`Mask / Depth → AI People (Fast Video)`):** For interviews, gym/fitness clips, or handheld shots where you want the person 100% razor-sharp and the entire background softly blurred with zero focus hunting, switch **`Mask / Depth`** to **`AI People (Fast Video)`** — uses recurrent RVM MobileNetV3 (or EoMT-S fallback) for rock-solid portrait separation.
- **Manual Focus Distance (Recommended for 3D Rack Focus):**
  1. Switch **`View Mode`** → **`Focus Plane Overlay (Green = Sharp)`**.
  2. Drag **`Focus Distance (0=Near, 1=Far)`** until your subject glows green.
  3. Adjust **`Depth of Field Width`** so the whole face/body stays cleanly inside the green zone (avoid making the slice too thin, which exaggerates depth edges).
  4. Enable keyframes on **`Focus Distance`** to animate silky, zero-hunting **Rack Focus** pulls between foreground and background!
  5. Switch back to **`Final Optical DOF`**, set **`Aperture Blur (px)`** (`10–24 px`), add **`Bokeh Specular Bloom (0.5–1.0)`** for glowing background highlights, or set **`Anamorphic Oval Squeeze`** to `0.60–0.75` for classic anamorphic oval bokeh.
- **Auto-Focus Point Mode:**
  - Best for slow-moving subjects where you want the focus plane to track a point (`Focus Point X/Y`).
  - Raise **`Auto-Focus Anti-Hunt Smooth`** (`0.80–0.92`) to prevent focus breathing if the reticle crosses a silhouette edge, and check the yellow focus reticle inside **`Focus Plane Overlay`**.

---

### Recipe D — Medium Format Sensor & Analog Celluloid Character (`Kinema Look`)
`Kinema Look` includes a **Format & Film Preset** dropdown that auto-populates physical optics and film imperfections (all default to `0.0` so clean projects have zero extra cost):
- **`65mm Medium Format Cinema`**: Combines depth-weighted **`Medium Format 3D Pop`** (halo-free sculptural micro-presence on foreground/mid planes with silky background texture falloff), subtle **`Lens Edge Softness & CA`**, natural $\cos^4$ **`Optical Lens Vignette`**, photochemical **`Film Dye Density`**, and fine `0.85` grain clumps.
- **`35mm Kodak Motion Picture`** & **`16mm Indie Celluloid`**: Layer multi-scale dye-cloud **`Organic Celluloid Grain`** (`Grain Clump Size`, `Grain Dye Chroma`), **`Analog Print Toe Lift`**, deterministic **`Analog Gate Weave`**, **`Shutter / Lamp Flicker`**, and optional **`Archival Dust & Fibers`**.

---

### Recipe E — Reference Color Match & `.cube` LUT Export (`Kinema Palette`)
1. Drop **`Kinema Palette`** onto your clip and click **`Browse Reference Image…`** to select any `PNG`/`JPG`/`BMP`/`TGA`/`HDR` movie still or photo (or wire a second clip into the optional **`Reference`** input in Lightworks' FX routing graph).
2. Choose a **Transfer Engine**:
   - **`Optimal Transport 3D LUT (IDT)`** *(default)* — captures full nonlinear tone curves, film contrast, and split-toning.
   - **`Linear Optimal Transport (MKL)`** — ultra-clean 3×3 Oklab covariance transfer for subtle, naturalistic shot matching.
   - **`Split-Tone Palette Zones`** — maps shadow/midtone/highlight palette mood cleanly across 5 tonal zones.
3. Keep **`Lock Source Stats (Flicker-Free Video)`** enabled so camera motion never causes color flicker; scrub to a representative hero frame and click **`Resample Current Frame`** if the shot opens on a fade/black frame.
4. Balance **`Tone & Contrast Match`** and **`Color & Palette Match`** independently, and raise **`Protect People Skin (AI EoMT-S)`** if a heavily stylized still shifts actors' skin tones.
5. Click **`Export .cube 3D LUT…`** anytime to save the matched grade as a standalone `.cube` file for Lightworks' built-in 3D LUT effect.

---

### Recipe F — Universal Cinema & Print Skin Tone Perfector (`Kinema Palette`)
Built directly into **`Kinema Palette → Skin Tone`**, the Skin Tone Perfector works **completely standalone** (no Reference Image required!) or combined with a reference look — and uses **luminance-relative Oklab chroma detection** so it responds naturally across **all Fitzpatrick I–VI skin tones (from fair to deep shaded dark skin)** while leaving neutral dark clothing and backgrounds untouched:
1. Drop **`Kinema Palette`** onto your clip and switch **`View`** → **`Skin Mask`** briefly to verify skin coverage on every face.
2. Raise **`Tone Line`** (`0.35–0.75`) to pull yellow, greenish, or magenta camera skin casts smoothly onto the ideal cinema/print skin hue locus.
3. Fine-tune **`Gold / Rosy`** (positive shifts toward healthy rosy peach on light skin or rich warm mahogany-rose on deep skin; negative shifts toward warm sunlit golden-bronze), **`Richness`**, **`Uniformity`**, and **`Face Lift`**.
4. Optional: enable **`AI People Only`** if warm wood furniture, leather, or yellow walls share the exact hue of skin in your shot.

---

### Recipe G — Log-Safe Pre-LUT Pop, Wetness & Grit (`Kinema Color Punch`)
Place **`Kinema Color Punch`** **before** your camera or creative LUT to add rich, tactile color density without breaking Log highlight headroom:
```text
Source Log Clip
  → Kinema Color Checker (optional camera match in "Keep Source Log")
  → Kinema Color Punch   (Input Signal = "Log / Flat (Pre-LUT Safe)")
  → Lightworks 3D LUT / Colour Correction
```
- Pick a one-click **`Look Preset`** (`Sweet & Lush Pop`, `Wet & Glossy Cinema`, `Gritty & Wet (Tactile Noir)`, or `Pre-LUT Log Density Boost`) or dial in **`Color Punch (Vibrance)`**, **`Subtractive Density`** (photochemical dye depth instead of neon digital saturation), **`Wetness / Gloss Sheen`**, **`Grit / Tactile Micro-Contrast`**, and **`Moody Slate ↔ Sweet Glow`**.
- **`Protect Skin Tones`** and **`Log / Highlight Rolloff Guard`** keep faces natural and highlights strictly legal for downstream LUTs.

---

### Recipe H — 24-Patch ColorChecker Camera Matching (`Kinema Color Checker`)
Designed for standard 24-patch **ColorChecker Classic** (`4×6` grid: Dark Skin top-left → Black bottom-right) across **Log, RAW/Linear, Rec.709, Rec.2020, and HLG**:
1. Park the playhead on the frame where your talent/AC holds the ColorChecker card.
2. Set **`Source Camera Space`** (`Rec.709`, `Rec.2020`, `HLG`, `Linear / RAW`, `Sony S-Log3`, `Canon C-Log2`, `Panasonic V-Log`, `Fujifilm F-Log2`, or **`Universal Log / Flat (Auto-Fit)`** if your camera's Log profile isn't listed) and **`Target Output Space`** (choose **`Keep Source Log (Pre-LUT Match)`** to match multi-cam Log clips before grading!).
3. Click **`1. Auto-Detect ColorChecker`** (or drag the 4 on-screen **Corner TL / TR / BR / BL** pins onto the chart's outer corners; adjust **`Chart Orientation`** if held sideways or upside down).
4. Click **`2. Sample & Calibrate Chart`**. Inspect the split measured/reference swatches and ΔE readout in **Calibration Status**, then uncheck **`Show 24-Patch Grid Overlay`**.
5. Switching **`Target Output Space`**, **`Color Solver`** (`3×3 Cinema Matrix` vs `3×6 Root-Polynomial`), or **`Matrix Smoothness`** re-solves immediately on your sampled chart without scrubbing back. Click **`Export .cube 3D LUT (33×33×33)…`** to reuse the camera calibration across other clips or apps.

---

### Recipe I — Anatomical Skin & Face Retouching (`Kinema Beauty` / `Kinema Studio` Stage 0)
Always place **`Kinema Beauty`** **first** in your chain (or enable **`0. Enable Beauty`** inside `Kinema Studio`) so skin smoothing and blemish healing happen on clean footage *before* film grain, bloom, or heavy contrast grading:
1. *(Recommended)* Place the lightweight `2.6 MB` face landmark pair (`face_detection_yunet_2023mar.onnx` + `face_landmarks_mediapipe.onnx`) inside your models folder (e.g. `models/face-beauty/`). Engine Status will confirm **`Face468:<count>`** when active.
2. Switch **`View`** → **`Skin & Retouch Mask`** for a second to inspect targeting:
   - **Warm Peach**: Retouchable skin (forehead, cheeks, chin, neck — zero jawline seam!).
   - **Bright Cyan**: Exact anatomical **Under-Eye Crescents** strictly below both lower lash lines.
   - **Dark Gray**: Strictly excluded eyes, upper eyelids, eyelashes, eyebrows, nostrils, lips, hair, and background (`0.000` change).
3. Switch back to **`Final Output`** and pick a **`Preset`** (`Subtle Natural`, `Editorial Clean`, `Under-Eye Refresh`, `Smooth Texture`) or dial sliders directly:
   - **`Skin Even`** (`20–55%`) + **`Pore Keep`** (`60–80%`): Smooths wrinkles and rough mid-frequency skin texture while preserving natural pores so faces never look plastic.
   - **`Blemish`** (`30–75%`): GPU 8-tap ring spot-outlier healer that erases localized pimples, acne, and dark/red spots cleanly without touching eye contours.
   - **`Under-Eye`** (`25–85%`): Flattens puffy under-eye bag contours and lifts dark tear-trough shadows toward the clean upper-cheek tone strictly inside the cyan infraorbital crescents.
   - **`Tone Even`** (`15–40%`) & **`Soft Glow`** (`0–15%`): Evens patchy redness/yellowing and adds subtle cinema optical skin sheen.
   - Keep **`AI People`** enabled (`RVM 384px`) whenever warm wood, leather, or tan walls appear behind your talent.

---

## 3. Performance & Real-Time Editing Workflow (Bake AI Mask / 3D Depth)

AI depth and segmentation models are computationally heavy during live playback — **baking** solves that cleanly:

1. **Bake AI Pass (`Bake AI Pass` Drawer) — Fastest Real-Time Playback:**
   - Dial in your model choice, resolution, and frame stride on a hero frame first.
   - Open **`Bake AI Pass`** and click **`Bake …`** (available on all 5 AI plugins) to precompute compact 16-bit lossless `.kbm` files into a dedicated folder, then **unload the AI model completely**. Playback runs at **~0.2 ms/frame** with full-resolution Fast Guided Edge Snapping still live!
   - Need to re-run AI on new footage? Click **`Clear Bake`** to remove the baked sequence and re-enable live AI immediately.
2. **RAM-First Interactive Caching (SSD-Safe):**
   - Dragging sliders on a paused frame uses **100% RAM caches** (refined depth, 3D surface normals, bloom pyramid, grain field, and model-path lookup) with **zero disk writes**. **`AI & Cache → Disk Cache`** is **Off by default** and only writes compact masks once per unique frame if explicitly enabled.
3. **Fastest Export & Editing Settings (Works Great on Modest Laptops Too):**
   - Use lightweight video models (**`Depth Anything V2 Small FP16`** 48 MB + **`RVM MobileNetV3 FP32`** 15 MB) instead of 1.3 GB still-photo depth models.
   - Inside **`AI & Cache`**, keep **`Depth Quality`** on **`Fast (364px)`** (default) or **`Ultra Fast (252px)`** for soft atmospheric haze, keep **`Temporal`** around **`0.55–0.75`** for video-motion-gated anti-flicker, and try **`Frame Stride → Every 2nd (2x)`** or **`Every 3rd (3x)`** (Fast Guided Edge Snapping still locks edges cleanly to every full-res frame!).
   - In **`Kinema Look`**, set **`Mask / Depth → Off (Optics & Film Only)`** on clips where you only need Exposure, White Balance, Bloom, Halation, or Analog Film.
4. **Before Final Export:**
   - For hero shots needing extra micro-depth detail, switch **`Depth Quality`** to **`Balanced (504px)`** or **`High (644px)`** (or pick `da3-metric-large.onnx` via `Custom Model` and **Bake** it once).
5. **Optional NVIDIA CUDA Speedup:**
   - Kinema ships ready for **WebGPU (Vulkan)** across NVIDIA, AMD, and Intel GPUs. If you have an NVIDIA GPU with CUDA + cuDNN 9 and drop CUDA-enabled `libonnxruntime.so` + `libonnxruntime_providers_cuda.so` into `Kinema.ofx.bundle/Contents/Linux-x86-64/`, `Acceleration = Auto` will automatically pick **CUDA**.

---

## 4. Troubleshooting

- **"No matching .onnx model found" in Status:** Click **Browse Models Folder…** and select the directory containing your `.onnx` files (or click **Browse .onnx File…** to pick a specific model file directly).
- **Upside-down matte or depth map:** Toggle **`Vertical Flip Fix (Host Y)`** (should stay **On** for Lightworks and standard bottom-up OpenFX hosts).
- **Stale frames after replacing footage:** Click **`Clear Shared AI Cache`** in `Kinema Mask & Depth` (or delete `~/.cache/kinema/masks`).
