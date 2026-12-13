#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <string>
#include <vector>

namespace kinema {

enum class CheckerSourceSpace : int {
    Rec709         = 0, // Standard Rec.709 / sRGB (Gamma 2.4)
    Rec2020        = 1, // Rec.2020 SDR (Gamma 2.4)
    HLG_Rec2020    = 2, // HLG (ARIB STD-B67 / Rec.2100 BT.2020)
    Linear_Rec709  = 3, // Scene-referred Linear / RAW (Rec.709 primaries)
    Linear_Rec2020 = 4, // Scene-referred Linear / RAW (Rec.2020 primaries)
    SLog3_SGamut3  = 5, // Sony S-Log3 / S-Gamut3.Cine
    CLog2_Cinema   = 6, // Canon C-Log2 / Cinema Gamut
    VLog_VGamut    = 7, // Panasonic V-Log / V-Gamut
    FLog2_FGamut   = 8, // Fujifilm F-Log2 / F-Gamut
    UniversalLog   = 9  // Unknown Log/Flat: auto-fits monotone tone curve from the 6 neutral patches
};

enum class CheckerTargetSpace : int {
    Rec709         = 0, // Rec.709 / sRGB Delivery
    Rec2020        = 1, // Rec.2020 SDR Delivery
    HLG_Rec2020    = 2, // HLG (Rec.2100 BT.2020 HDR)
    Linear_Rec709  = 3, // Scene-referred Linear (Rec.709)
    KeepSourceLog  = 4  // Calibrated in linear light, re-encoded to exact source Log curve (Pre-LUT!)
};

enum class CheckerSolveMode : int {
    Matrix3x3      = 0, // Broadcast/Cinema 3x3 linear matrix + white balance (ultra-clean, zero artifacts)
    RootPoly3x6    = 1  // Finlayson scale-invariant 3x6 root-polynomial (higher color accuracy on tricky LEDs)
};

struct ColorCheckerCalibration {
    bool valid = false;
    CheckerSourceSpace sourceSpace = CheckerSourceSpace::Rec709;
    CheckerTargetSpace targetSpace = CheckerTargetSpace::Rec709;
    CheckerSolveMode   solveMode   = CheckerSolveMode::Matrix3x3;

    // White balance + exposure gain in source linear space
    cv::Vec3f wbGain{1.0f, 1.0f, 1.0f};
    float exposureGain = 1.0f;

    // 3x6 root-polynomial matrix [R, G, B, sqrt(R*G), sqrt(G*B), sqrt(R*B)] in linear light
    // (When solveMode == Matrix3x3, columns 3..5 are 0.0)
    float mat3x6[3][6] = {
        {1,0,0, 0,0,0},
        {0,1,0, 0,0,0},
        {0,0,1, 0,0,0}
    };

    // Optional 6-point monotone tone curve (for UniversalLog auto-fit: log code -> linear reflectance)
    bool useAutoToneCurve = false;
    std::array<float, 6> curveX{0.05f, 0.20f, 0.35f, 0.50f, 0.68f, 0.88f}; // Black -> White measured
    std::array<float, 6> curveY{0.031f, 0.090f, 0.198f, 0.362f, 0.591f, 0.900f}; // Reference linear reflectance

    // Diagnostics & preview swatches (24 patches in display sRGB)
    std::array<cv::Vec3f, 24> measuredDisplay{};
    std::array<cv::Vec3f, 24> correctedDisplay{};
    float deltaEBefore = 0.0f;
    float deltaEAfter  = 0.0f;
};

struct ColorCheckerApplyParams {
    float strength       = 1.0f; // [0..1] Blend calibration strength
    float wbStrength     = 1.0f; // [0..1] White balance correction weight
    float exposureMatch  = 1.0f; // [0..1] Exposure match weight (0 = keep original exposure, 1 = match N5 grey)
    float exposureTrimEV = 0.0f; // [-3..+3] Manual exposure trim in stops (linear light!)
    float highlightRoll  = 0.5f; // [0..1] Filmic shoulder roll-off when converting wide Log/HDR -> SDR
};

// Exact 24-patch ColorChecker Classic (4 rows x 6 cols, row-major: 0=DarkSkin .. 18=White .. 23=Black)
// in linear Rec.709 / sRGB (D65) reflectance [0..1].
const std::array<cv::Vec3f, 24>& getColorCheckerRefLinear709();
const std::array<cv::Vec3f, 24>& getColorCheckerRefSrgb();

// Sample 24 patches from rgb32f using the 4 normalized chart corners [TL, TR, BR, BL] in [0..1] (top-down y).
// Uses trimmed median inside the central 44% of each patch to reject specular glare & borders.
std::array<cv::Vec3f, 24> sampleCheckerPatches(const cv::Mat& rgb32f,
                                               const std::array<cv::Point2f, 4>& cornersNorm,
                                               int rotationQuarterTurns = 0);

// Attempt automatic detection of a 24-patch ColorChecker Classic card in rgb32f.
// Returns true and writes [TL, TR, BR, BL] normalized [0..1] corners if found with high confidence.
bool autoDetectColorChecker(const cv::Mat& rgb32f,
                            CheckerSourceSpace sourceSpace,
                            std::array<cv::Point2f, 4>& outCornersNorm);

// Solve full ColorChecker calibration (white balance, exposure, 3x3 or 3x6 root-polynomial color matrix,
// and optional UniversalLog neutral tone curve) with CIE/Oklab Delta-E diagnostics.
ColorCheckerCalibration solveColorChecker(const std::array<cv::Vec3f, 24>& sampledRaw,
                                          CheckerSourceSpace sourceSpace,
                                          CheckerTargetSpace targetSpace,
                                          CheckerSolveMode solveMode,
                                          float regularization = 0.25f);

// Apply solved ColorChecker calibration across full 32-bit float RGB frame (fast multi-core!).
cv::Mat applyColorChecker(const cv::Mat& rgb32f,
                          const ColorCheckerCalibration& cal,
                          const ColorCheckerApplyParams& p);

// Draw interactive 4x6 perspective sampling overlay onto rgb32f (shows borders, corner labels,
// and when calibrated, split measured/reference diagnostic swatches inside each patch).
void drawColorCheckerOverlay(cv::Mat& rgb32f,
                             const std::array<cv::Point2f, 4>& cornersNorm,
                             const ColorCheckerCalibration* cal = nullptr,
                             int rotationQuarterTurns = 0);

// Export solved calibration as a standalone 33x33x33 Adobe/Resolve/Lightworks .cube 3D LUT.
bool exportColorCheckerCubeLut(const std::string& outPath,
                               const ColorCheckerCalibration& cal,
                               const ColorCheckerApplyParams& p,
                               const std::string& title = "Kinema Color Checker",
                               std::string* outErr = nullptr);

// Compact ASCII serialization for persistent OpenFX string param (survives project save & Export clones!).
std::string serializeCalibration(const ColorCheckerCalibration& cal);
bool deserializeCalibration(const std::string& text, ColorCheckerCalibration& outCal);

} // namespace kinema
