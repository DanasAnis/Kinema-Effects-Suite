#pragma once

#include <opencv2/core.hpp>

namespace kinema {

enum class InputSignalMode : int {
    LogPreLut  = 0, // Universal Log (S-Log3 / C-Log / V-Log / F-Log / N-Log / DI) - safe before LUTs!
    Rec709     = 1, // Standard Rec.709 / sRGB display-referred footage
    LinearHDR  = 2  // Scene-referred Linear float (preserves HDR > 1.0)
};

struct ColorPunchParams {
    InputSignalMode inputSpace = InputSignalMode::LogPreLut;
    float colorPunch      = 0.45f; // [0..1.5] Perceptual Oklab vibrance / color pop (never clips vivid hues)
    float subDensity      = 0.35f; // [0..1]   Photochemical subtractive dye density (deep, rich, non-neon hues)
    float wetness         = 0.25f; // [0..1]   Velvety deep shadow ink + glistening specular highlight sheen
    float grit            = 0.0f;  // [0..1]   Tactile edge-preserving micro-contrast (gritty & wet texture)
    float sweetness       = 0.15f; // [-1..+1] +1 = Sweet warm honey/lush pop, -1 = Moody cool wet slate
    float highlightGuard  = 0.80f; // [0..1]   Log/highlight toe & shoulder guard for downstream LUT safety
    float protectSkin     = 0.55f; // [0..1]   Oklab skin-locus guard so faces stay natural under heavy punch
    float masterMix       = 1.0f;  // [0..1]   Overall wet/dry blend
};

// Apply Log-aware Color Punch ("pop & sweet", "wet & glossy", or "gritty & wet") preserving
// legal Log toes/shoulders when placed before downstream technical or creative LUTs.
cv::Mat renderColorPunch(const cv::Mat& rgb32f, const ColorPunchParams& p);

} // namespace kinema
