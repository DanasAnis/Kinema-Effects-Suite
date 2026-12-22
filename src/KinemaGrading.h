#pragma once

#include "KinemaMatte.h"
#include <opencv2/core.hpp>

namespace kinema {

// --- 1. Subject Accent (Figure-Ground Pop) ---
struct SubjectAccentParams {
    // Subject (foreground, matte = 1)
    float subExposureEV = 0.20f;   // [-2..+2]
    float subContrast = 1.06f;     // [0.5..1.8]
    float subClarity = 0.20f;      // [0..1] micro-contrast punch
    float subTemp = 0.08f;         // [-1..+1] cool..warm
    float subSat = 1.06f;          // [0..2]

    // Background (matte = 0)
    float bgExposureEV = -0.65f;   // [-3..+2]
    float bgContrast = 0.88f;      // [0.4..1.8]
    float bgTemp = -0.25f;         // [-1..+1] cool..warm
    float bgTint = 0.0f;           // [-1..+1] green..magenta
    float bgSat = 0.78f;           // [0..2]
    float bgSoftenPx = 2.0f;       // [0..24] subtle background optical soften
    float bgAtmosphere = 0.12f;    // [0..0.7] subtle atmospheric separation veil
    cv::Vec3f bgAtmoColor{0.62f, 0.74f, 0.88f};

    float masterMix = 1.0f;
};

cv::Mat renderSubjectAccent(const cv::Mat& rgb32f, const cv::Mat& subjectMatte32f, const SubjectAccentParams& p);

// --- 2. 3D Relight (Surface Normals from AI Depth) ---
enum class RelightType : int {
    Directional = 0,
    Point3D = 1,
    RimWrap = 2
};

struct Relight3DParams {
    RelightType type = RelightType::Directional;
    float azimuthDeg = -45.0f;     // [-180..+180] horizontal light direction
    float elevationDeg = 30.0f;    // [-85..+85] vertical light angle
    float lightX = 0.25f;          // [0..1] for Point3D (top-down normalized)
    float lightY = 0.25f;          // [0..1]
    float lightZ = 0.20f;          // [-0.3..1.2] depth plane of point light (0=near, 1=far)
    float pointFalloff = 1.5f;     // [0.2..5.0] distance attenuation
    float intensity = 0.85f;       // [0..3.0]
    float wrapSoftness = 0.55f;    // [0..1] half-Lambert wrap softness (higher = softer studio key)
    float specular = 0.20f;        // [0..1] glossy sheen on bright angles
    float shadowDarken = 0.35f;    // [0..1] darken unlit/back-facing surfaces for drama
    float normalStrength = 2.2f;   // [0.3..6.0] 3D relief depth scale
    float normalSmoothPx = 4.0f;   // [0..16] smooth depth before normals (prevents noisy shading)
    cv::Vec3f lightColor{1.0f, 0.93f, 0.82f};
    float masterMix = 1.0f;
};

// Compute 3D unit surface normal map (CV_32FC3 in [-1..+1]) from AI depth map.
cv::Mat computeDepthNormals(const cv::Mat& depth32f, float normalStrength, float smoothPx);

// Render 3D relighting; optionally accepts precomputed normals & outputs light/normals maps.
cv::Mat renderRelight3D(const cv::Mat& rgb32f, const cv::Mat& depth32f, const Relight3DParams& p,
                        cv::Mat* outNormalsVis = nullptr, cv::Mat* outLightOnly = nullptr,
                        const cv::Mat* precomputedNormals = nullptr);

// --- 3. AI Cinematic Haze, Filmic Exposure/White Balance, Medium Format & Analog Film ---
struct CinematicHazeParams {
    // Filmic Cinema Exposure & White Balance (highlight-safe Möbius exposure + CTO/CTB printer lights)
    float exposureEV = 0.0f;        // [-2.5..+2.5] highlight-safe filmic exposure (lifts shadows & balances mids without blowing highlights)
    float wbTemp = 0.0f;            // [-1..+1] -1 = cool CTB tungsten/moonlight, +1 = warm CTO golden cinema
    float wbTint = 0.0f;            // [-1..+1] -1 = film green, +1 = rosy magenta

    float depthNear = 0.15f;        // [0..1] clear foreground zone
    float depthFar = 0.90f;         // [0.05..1.5] full haze depth
    float hazeDensity = 0.38f;      // [0..1] Beer-Lambert optical density
    float sceneScatter = 0.55f;     // [0..1] bright-window/lamp adaptive haze illumination
    cv::Vec3f hazeColor{0.76f, 0.84f, 0.93f};
    float contrastSoften = 0.25f;   // [0..1] atmospheric distant contrast compression
    float bgExposureEV = -0.25f;    // [-3..+2] background exposure shift

    // Multi-scale optical bloom & 35mm film halation
    float bloomAmount = 0.55f;      // [0..2]
    float bloomThresh = 0.68f;      // [0.2..0.98]
    float bloomSpread = 1.0f;       // [0.25..2.5] scales 3-octave pyramid
    float halationAmount = 0.25f;   // [0..1.5] warm 35mm red-orange edge halation
    float filmicRolloff = 0.65f;    // [0..1] soft filmic highlight shoulder

    // Medium Format / Cinema Optics Character
    float mediumFormatPop = 0.0f;    // [0..1] depth-weighted sculptural micro-presence & silky bg falloff
    float subtractiveDensity = 0.0f; // [0..1] photochemical dye density (deepens saturated colors naturally)
    float lensSoftness = 0.0f;       // [0..1] subtle radial corner softness & lateral micro-CA
    float lensVignette = 0.0f;       // [0..1] natural cos^4 optical light falloff

    // Analog Celluloid Nature & Imperfections
    float printToe = 0.0f;           // [0..1] soft analog matte black toe lift
    float filmGrain = 0.0f;          // [0..0.06] organic multi-scale celluloid grain amount
    float grainSize = 1.25f;         // [0.75..2.5] clump size (0.8=65mm MF, 1.25=35mm, 2.1=16mm)
    float grainChroma = 0.35f;       // [0..1] 0=monochrome silver, 0.35=35mm color neg, 1=vivid dye clouds
    float gateWeave = 0.0f;          // [0..1] deterministic mechanical film gate micro-drift
    float filmFlicker = 0.0f;        // [0..1] subtle deterministic shutter/lamp exposure breathing
    float filmDust = 0.0f;           // [0..1] sparse 1-frame archival dust specks & micro-fibers
    int frameSeed = 0;

    float masterMix = 1.0f;
};

// Fast check: returns true if all visual effects in Kinema Look are neutral/off (allows instant zero-copy pass-through!)
bool isCinematicHazeNoOp(const CinematicHazeParams& p);

// Optional per-instance cache so dragging Look sliders reuses Bloom Pyramid, MF Low-Pass & Grain in 0ms!
struct CinematicHazeCache {
    uint64_t bloomKey = 0;
    int bloomW = 0, bloomH = 0;
    cv::Mat sTight, sMed, sWide; // Compact low-res pyramid levels (saves ~300 MB at 4K!)

    uint64_t mfKey = 0;
    int mfW = 0, mfH = 0;
    cv::Mat mfLowPass;           // Compact half/quarter-res low-pass (sampled bilinearly!)

    uint64_t grainKey = 0;
    int grainW = 0, grainH = 0;
    cv::Mat grainSmall;          // Compact grain lattice (sampled bilinearly -> saves 100 MB at 4K!)
    float grainVarComp = 1.0f;
};

cv::Mat renderCinematicHaze(const cv::Mat& rgb32f, const cv::Mat& effectiveDepth32f,
                            const CinematicHazeParams& p, cv::Mat* outBloomOnly = nullptr,
                            CinematicHazeCache* cache = nullptr, uint64_t frameHash = 0);

// Zero-copy direct single-pass OpenFX CPU renderer for Kinema Look:
// Reads directly from srcData and writes directly to dstData (eliminates ~400 MB of 4K float allocations!),
// builds Bloom/Halation/MF pyramids directly from the compact <=960px baseRgb, and evaluates Fast Guided
// Depth inline per pixel! Handles View Modes 0 (Final), 1 (Depth), 2 (Bloom), and 3 (Split).
void renderCinematicHazeDirectOfx(const uint8_t* srcData, int srcRowBytes,
                                  uint8_t* dstData, int dstRowBytes,
                                  PixelDepth depth, int w, int h, bool flipY,
                                  const cv::Mat& baseRgb32f,
                                  const GuidedCoeffs* guidedDepth,
                                  const CinematicHazeParams& p,
                                  int viewMode,
                                  CinematicHazeCache* cache = nullptr,
                                  uint64_t frameHash = 0);

} // namespace kinema
