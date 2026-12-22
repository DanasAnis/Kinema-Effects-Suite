#pragma once

#include "KinemaMatte.h"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace kinema {

enum class PaletteMethod : int {
    OptimalTransportIDT = 0, // Pitié, Kokaram & Dahyot Iterative Sliced Optimal Transport (3D LUT)
    LinearMKL           = 1, // Monge-Kantorovich Linear Optimal Transport (3x3 Oklab covariance)
    SplitToneZones      = 2  // 5-zone luminance-stratified palette & tone curve transfer
};

struct SkinToneParams {
    float toneCorrect  = 0.0f; // [0..1] Pull yellow/green/magenta camera skin casts onto ideal I-Line (~44.5 deg Oklab)
    float warmthRosy   = 0.0f; // [-1..+1] -1 = Golden Bronze, +1 = Rosy Peach (counteracts yellow skin)
    float richness     = 0.0f; // [-1..+1] Skin color fullness / saturation with subtractive film protection
    float uniformity   = 0.0f; // [0..1] Smooth patchy red/yellow skin blotches toward unified print tone
    float lumaLift     = 0.0f; // [-0.5..+0.5] Subtle cinema face dodge/burn with highlight roll-off
    bool  aiPeopleOnly = false; // If true (and AI people matte provided), restrict skin tone refinement to detected people

    bool isActive() const {
        return toneCorrect > 0.001f || std::abs(warmthRosy) > 0.001f ||
               std::abs(richness) > 0.001f || uniformity > 0.001f || std::abs(lumaLift) > 0.001f;
    }
};

struct PaletteParams {
    PaletteMethod method = PaletteMethod::OptimalTransportIDT;
    float lumaStrength   = 0.75f; // [0..1] tone & contrast match strength (Oklab L)
    float chromaStrength = 0.85f; // [0..1] hue & color palette match strength (Oklab a, b)
    float gamutGuard     = 0.50f; // [0..1] LUT smoothness & out-of-gamut protection
    float protectPeople  = 0.0f;  // [0..1] dial back chroma shift on AI People mask
    float masterMix      = 1.0f;  // [0..1] overall wet/dry mix
    SkinToneParams skin;
};

struct Lut3D {
    int size = 17; // 17x17x17 = 4913 entries, indexed [b * N*N + g * N + r] (Adobe .cube order)
    std::vector<cv::Vec3f> data;
    std::vector<cv::Vec3f> refSwatches; // 5 tonal swatches (deep shadow -> highlight) in sRGB [0..1]

    bool valid() const {
        return size >= 2 && data.size() == static_cast<size_t>(size * size * size);
    }
};

// Load PNG/JPG/BMP/TGA/HDR reference still via stb_image (resizes to maxLongEdge for fast analysis).
// Returns CV_32FC3 in sRGB [0..1] (RGB channel order). Empty Mat on error.
cv::Mat loadReferenceImage(const std::string& path, int maxLongEdge = 512, std::string* outErr = nullptr);

// Solve a smooth 17^3 3D LUT transferring color & tone from refRgb32f onto srcRgb32f in Oklab.
Lut3D solvePaletteLut(const cv::Mat& srcRgb32f, const cv::Mat& refRgb32f,
                      PaletteMethod method, float gamutGuard = 0.5f, int lutSize = 17);

// Build an identity 17^3 3D LUT (allows Skin Tone Perfector to run standalone with no reference image!).
Lut3D buildIdentityLut(int lutSize = 17);

// Apply solved 3D LUT (and/or Skin Tone Perfector) to an RGB32F frame.
cv::Mat applyPaletteLut(const cv::Mat& srcRgb32f, const Lut3D& lut,
                        const PaletteParams& p, const cv::Mat& peopleMatte32f = cv::Mat());

// Zero-copy direct single-pass OpenFX CPU renderer for Kinema Palette (~5x faster at 4K!):
// Reads directly from srcData -> trilinear baked 17^3 LUT (+ optional inline people matte) -> dstData.
void applyPaletteDirectOfx(const uint8_t* srcData, int srcRowBytes,
                           uint8_t* dstData, int dstRowBytes,
                           PixelDepth depth, int w, int h, bool flipY,
                           const Lut3D& lut, const PaletteParams& p,
                           int viewMode,
                           const GuidedCoeffs* guidedPeople = nullptr);

// Render visual preview of the detected Oklab skin probability mask (optionally gated by AI people matte).
cv::Mat renderSkinMaskPreview(const cv::Mat& srcRgb32f, const SkinToneParams& sp,
                              const cv::Mat& peopleMatte32f = cv::Mat());

// Bake Tone/Color/Mix controls into a standalone Adobe/Resolve/Lightworks .cube 3D LUT file.
bool exportCubeLut(const std::string& outPath, const Lut3D& lut, const PaletteParams& p,
                   const std::string& title = "Kinema Palette Match", std::string* outErr = nullptr);

// Draw optional Reference PiP preview or 5-swatch palette strip onto output RGB32F image.
void drawReferencePiP(cv::Mat& dstRgb32f, const cv::Mat& refRgb32f);
void drawPaletteSwatches(cv::Mat& dstRgb32f, const std::vector<cv::Vec3f>& swatches);

} // namespace kinema
