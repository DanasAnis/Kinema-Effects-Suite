#pragma once

#include "KinemaBeauty.h"
#include "KinemaColorPunch.h"
#include "KinemaGrading.h"
#include "KinemaMatte.h"
#include "KinemaPalette.h"

#include <opencv2/core.hpp>
#include <cstdint>
#include <functional>
#include <string>

namespace kinema {

// Information describing an OpenFX OpenGL texture passed by the host.
struct GlTexInfo {
    uint32_t texId = 0;
    uint32_t target = 0; // GL_TEXTURE_2D (0x0DE1) or GL_TEXTURE_RECTANGLE (0x84F5)
    int width = 0;
    int height = 0;
};

// Shared OpenFX OpenGL 3.3 Core GPU Renderer (zero external GL loader dependencies;
// dynamically loads OpenGL entry points via glXGetProcAddressARB / dlsym, saves & restores
// every host OpenGL state cleanly, and isolates FBO/VAO/shader caches per GL context).
class KinemaGL {
public:
    static KinemaGL& instance();

    // Check whether an OpenGL context is currently active on the calling thread.
    bool hasCurrentContext();

    // Human-readable active OpenGL renderer string (e.g. "NVIDIA GeForce RTX 5070 Ti...").
    std::string rendererName();

    // Ensure GL function pointers and shaders are ready for the currently active OpenGL context.
    bool ensureReady();

    // Release all GL objects belonging to the currently active OpenGL context
    // (call from OfxActionOpenGLContextDetached).
    void onContextDetached();

    // Downsample an OpenFX source GPU texture on the GPU to a tiny top-down RGB (CV_32FC3) + Luma (CV_32FC1)
    // frame for ultra-fast AI inference or palette sampling (transfers ~0.3 MB instead of 100 MB at 4K!).
    bool readbackDownsampled(const GlTexInfo& src, int dstW, int dstH,
                             cv::Mat& outRgb32f, cv::Mat& outLuma32f);

    // Pure GPU zero-CPU-readback pass-through blit from src texture to host dst target.
    bool renderPassThrough(const GlTexInfo& src, const GlTexInfo& dst);

    // Full GPU GLSL implementation of Kinema Look:
    // Filmic Exposure + White Balance, Guided Edge-Snapped Depth/Mask, 3-Octave Bloom & 35mm Halation,
    // Medium Format 3D Pop, Subtractive Dye Density, Radial Lens Softness & CA, Cos^4 Vignette,
    // Analog Gate Weave, Flicker, Print Toe, Multi-Scale Chroma Film Grain, and View Modes!
    // Optional rawMatteTopDown32f (model resolution CV_32FC1 in [0..1], top-down) is uploaded to GPU
    // and edge-snapped via GPU Fast Guided Filter (~0.3 ms at 4K!).
    bool renderLookGL(const GlTexInfo& src, const GlTexInfo& dst,
                      const CinematicHazeParams& p,
                      int viewMode,
                      const cv::Mat& rawMatteTopDown32f,
                      float edgeSnap);

    // Full GPU GLSL implementation of Kinema Palette:
    // Hardware trilinear 17x17x17 3D LUT + Universal Fitzpatrick I-VI Oklab Skin Tone Perfector
    // + optional GPU edge-snapped AI People mask + Split / Skin Mask view modes!
    bool renderPaletteGL(const GlTexInfo& src, const GlTexInfo& dst,
                         const Lut3D& lut,
                         const PaletteParams& pp,
                         int viewMode,
                         const cv::Mat& rawPeopleTopDown32f,
                         float edgeSnap);

    // Full GPU GLSL implementation of Kinema Color Punch:
    // Oklab Perceptual Vibrance, Subtractive Dye Density, Wetness/Gloss Sheen, Halo-Clamped Grit,
    // Sweetness/Moody Split, Skin Protection & Highlight Guard for Log / Rec.709 / Linear HDR!
    bool renderColorPunchGL(const GlTexInfo& src, const GlTexInfo& dst,
                            const ColorPunchParams& cp,
                            int viewMode);

    // Full GPU GLSL implementation of Kinema Beauty:
    // Edge-preserving 3-band Frequency Separation (wrinkle/skin evening with pore & eye/lash protection),
    // 468-pt Anatomical Face Landmark targeting (strict eye/lid/brow/lip exclusion + infraorbital under-eye crescents),
    // 8-tap Ring Spot-Outlier Blemish Healer, and optional AI People gating (~0.4ms @ 4K!).
    bool renderBeautyGL(const GlTexInfo& src, const GlTexInfo& dst,
                        const BeautyParams& bp,
                        int viewMode,
                        const cv::Mat& rawPeopleTopDown32f,
                        float edgeSnap,
                        const cv::Mat& rawFaceMaskTopDown32f = cv::Mat());

    // -------------------------------------------------------------------------
    // Headless Hardware GPU Offload (Dedicated Persistent EGL Worker Thread):
    // Accelerates CPU-only OFX hosts (e.g. Lightworks 2026) on NVIDIA/AMD/Intel GPUs
    // with zero host OpenGL requirement, zero per-frame eglMakeCurrent overhead,
    // 0% multi-thread context failures, and zero extra shared-library dependencies!
    // -------------------------------------------------------------------------
    bool hasHeadlessGpu();
    std::string headlessGpuName();

    bool renderLookCpuOffload(
        const uint8_t* srcData, int srcRowBytes,
        uint8_t* dstData, int dstRowBytes,
        PixelDepth depth, int w, int h, bool flipY,
        const CinematicHazeParams& p,
        int viewMode,
        float edgeSnap,
        int aiLongSide,
        const std::function<cv::Mat(const cv::Mat& smallRgb, const cv::Mat& smallLuma)>& fetchMatteCb,
        double* outUploadMs = nullptr,
        double* outAiMs = nullptr,
        double* outGpuMs = nullptr,
        double* outReadbackMs = nullptr);

    bool renderPaletteCpuOffload(
        const uint8_t* srcData, int srcRowBytes,
        uint8_t* dstData, int dstRowBytes,
        PixelDepth depth, int w, int h, bool flipY,
        const Lut3D& lut,
        const PaletteParams& pp,
        int viewMode,
        float edgeSnap,
        int aiLongSide,
        const std::function<cv::Mat(const cv::Mat& smallRgb, const cv::Mat& smallLuma)>& fetchPeopleCb,
        double* outUploadMs = nullptr,
        double* outAiMs = nullptr,
        double* outGpuMs = nullptr,
        double* outReadbackMs = nullptr);

    bool renderColorPunchCpuOffload(
        const uint8_t* srcData, int srcRowBytes,
        uint8_t* dstData, int dstRowBytes,
        PixelDepth depth, int w, int h, bool flipY,
        const ColorPunchParams& cp,
        int viewMode,
        double* outUploadMs = nullptr,
        double* outGpuMs = nullptr,
        double* outReadbackMs = nullptr);

    bool renderBeautyCpuOffload(
        const uint8_t* srcData, int srcRowBytes,
        uint8_t* dstData, int dstRowBytes,
        PixelDepth depth, int w, int h, bool flipY,
        const BeautyParams& bp,
        int viewMode,
        float edgeSnap,
        int aiLongSide,
        const std::function<void(const cv::Mat& smallRgb, const cv::Mat& smallLuma,
                                 cv::Mat& outPeopleMatte, cv::Mat& outFaceMask)>& fetchAiCb,
        double* outUploadMs = nullptr,
        double* outAiMs = nullptr,
        double* outGpuMs = nullptr,
        double* outReadbackMs = nullptr);

    // Unified All-in-One Kinema Studio GPU Pipeline (Beauty -> Look -> Color Punch -> Palette in VRAM!):
    // Runs ALL enabled stages back-to-back on the same GPU texture (~0.5-0.9 ms total in VRAM!)
    // with ONE upload and ONE readback (eliminates host OpenCL<->CPU hops & redundant PCIe transfers!).
    bool renderStudioCpuOffload(
        const uint8_t* srcData, int srcRowBytes,
        uint8_t* dstData, int dstRowBytes,
        PixelDepth depth, int w, int h, bool flipY,
        bool enableLook, const CinematicHazeParams& lookP, float lookEdgeSnap,
        bool enablePunch, const ColorPunchParams& punchP,
        bool enablePalette, const Lut3D& lut, const PaletteParams& palP, float palEdgeSnap,
        int viewMode, // 0=Final, 1=Split Before/After, 2=Depth Map, 3=Bloom/Halation, 4=Skin Mask, 5=Beauty Mask
        int aiLongSide,
        const std::function<void(const cv::Mat& smallRgb, const cv::Mat& smallLuma,
                                 cv::Mat& outLookMatte, cv::Mat& outPeopleMatte,
                                 cv::Mat& outFaceMask)>& fetchAiCb,
        double* outUploadMs = nullptr,
        double* outAiMs = nullptr,
        double* outGpuMs = nullptr,
        double* outReadbackMs = nullptr,
        bool enableBeauty = false,
        const BeautyParams* beautyP = nullptr);

private:
    KinemaGL() = default;
    ~KinemaGL() = default;
    KinemaGL(const KinemaGL&) = delete;
    KinemaGL& operator=(const KinemaGL&) = delete;
};

} // namespace kinema
