# Kinema User Guide & Cinema Finishing Workflows

This guide covers how to get the cleanest, most filmic results from the **Kinema** OpenFX bundle inside **Lightworks** (and other OpenFX hosts).

---

## 1. Core Setup Checklist (Lightworks)

1. **Set GPU Precision to 16-bit or 32-bit Float:**
   Go to **Project (top-left) → Video → Output → GPU precision → 16-bit floating point** (or **32-bit floating point**). This preserves smooth highlight roll-off, atmospheric gradients, and subtle shadow separation between Kinema and your color grade.
2. **Point Kinema to Your Models Folder Once:**
   Apply any Kinema effect, click **Browse Models Folder…**, and select the folder containing your `.onnx` files (e.g. `da3-metric-large.onnx`, `eomt-s-coco-panoptic-640.onnx`, `birefnet`).
3. **Always Pair Kinema With Your Host's Color Grading Tools:**
   Kinema creates *physical 3D lighting, optical depth, atmosphere, and highlight behavior* — your Lightworks **Colour Correction / Curves / LUT** nodes supply the creative color palette, contrast, and shot-to-shot matching.

---

## 2. Recommended Node Routing Recipes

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
  - Keep `Near Clear Zone` around `0.15–0.30` so your foreground subject stays crisp and contrasty.
  - Use `Haze Density (0.20–0.45)` + `Light Scatter Mix (0.45–0.75)` so bright windows, practical lamps, and skies glow organically through the air.
  - Pair `Highlight Bloom (0.35–0.70)` with **`35mm Warm Halation (0.15–0.40)`** and `Filmic Highlight Roll-Off (0.60–0.80)` to soften harsh digital highlights into an organic cinema shoulder.
  - Turn on **`Protect People (AI EoMT-S)`** when you want heavier fog or darker background exposure behind a talking subject while keeping skin and clothing clean.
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
- **Manual Focus Distance (Recommended for Precision & Smoothness):**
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

### Recipe F — Cinema & Print Skin Tone Perfector (`Kinema Palette`)
Built directly into **`Kinema Palette`**, the Skin Tone Perfector works **completely standalone** (no Reference Image required!) or combined with a reference look — and bakes cleanly into exported `.cube` LUTs:
1. Drop **`Kinema Palette`** onto your clip and switch **`View Mode`** → **`Skin Mask Preview`** briefly to verify only skin tones are targeted.
2. Raise **`Skin: Tone Correct (I-Line)`** (`0.35–0.75`) to pull yellow, greenish, or magenta camera skin casts smoothly onto the ideal cinema/print skin hue locus without touching skies, foliage, or neutral backgrounds.
3. Fine-tune **`Skin: Golden ↔ Rosy Peach`** (`+0.15 to +0.35` fixes yellow-tinted digital cameras toward healthy filmic peach; negative shifts toward sunlit bronze), **`Skin: Richness / Fullness`**, **`Skin: De-Blotch Uniformity`**, and **`Skin: Face Light Lift`**.
4. Optional: enable **`Skin: Restrict to AI People Mask`** if warm wood furniture or yellow walls share the exact hue of skin in your shot.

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

## 3. Performance & Real-Time Editing Workflow (Bake AI Mask / 3D Depth)

AI depth and segmentation models are computationally heavy during live playback — **baking** solves that cleanly:

1. **Bake AI Mask / 3D Depth (`Turn AI Off`) — Fastest Real-Time Playback:**
   - Dial in your model choice, resolution, and frame stride on a hero frame first.
   - Click **`Bake AI Mask / 3D Depth (Turn AI Off)…`** (available on all 5 AI plugins) and pick a dedicated folder for that clip.
   - Kinema precomputes every frame (with a native progress bar, ETA, and Cancel button) into compact 16-bit lossless `.kbm` files, then **unloads the AI model completely**. Playback reads directly from the baked folder at **~0.2 ms/frame** with full-resolution Guided Edge Snapping still live!
   - Need to change the AI model or re-run on new footage? Click **`Clear Baked Mask (Re-Enable AI)`** to remove the baked sequence and turn live AI back on immediately.
2. **While Rough-Editing / Before Baking:**
   - Set **`Depth Resolution`** → **`Fast (364px)`** (guided edge snapping still locks depth boundaries to full 1080p/4K edges!).
   - Set **`AI Frame Stride`** → **`Every 2nd Frame`** (2× faster) or **`Every 3rd Frame`** (3× faster) — baked sequences also interpolate skipped stride frames automatically!
   - Enable **`Persistent Disk Cache (~/.cache/kinema)`** so cached frames load in **< 1 ms** even after closing and reopening Lightworks.
3. **Before Final Export:**
   - Bake (or render) at **`Balanced (504px)`** or **`High (644px)`** with **`AI Frame Stride`** set to **`Every Frame`** for maximum final quality.
4. **Optional NVIDIA CUDA Speedup:**
   - Kinema ships ready for **WebGPU (Vulkan)** across NVIDIA, AMD, and Intel GPUs. If you have an NVIDIA GPU with CUDA + cuDNN 9 and drop CUDA-enabled `libonnxruntime.so` + `libonnxruntime_providers_cuda.so` into `Kinema.ofx.bundle/Contents/Linux-x86-64/`, `Compute Backend = Auto` will automatically pick **CUDA**.

---

## 4. Troubleshooting

- **"No matching .onnx model found" in Status:** Click **Browse Models Folder…** and select the directory containing your `.onnx` files (or click **Browse .onnx File…** to pick a specific model file directly).
- **Upside-down matte or depth map:** Toggle **`Vertical Flip Fix (Host Y)`** (should stay **On** for Lightworks and standard bottom-up OpenFX hosts).
- **Stale frames after replacing footage:** Click **`Clear Shared AI Cache`** in `Kinema Mask & Depth` (or delete `~/.cache/kinema/masks`).
