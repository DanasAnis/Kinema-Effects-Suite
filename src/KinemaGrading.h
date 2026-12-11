#pragma once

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

// Render 3D relighting; optionally outputs light contribution map if outLightOnly != nullptr.
cv::Mat renderRelight3D(const cv::Mat& rgb32f, const cv::Mat& depth32f, const Relight3DParams& p,
                        cv::Mat* outNormalsVis = nullptr, cv::Mat* outLightOnly = nullptr);

// --- 3. AI Cinematic Haze & Filmic Halation ---
struct CinematicHazeParams {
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
    float filmGrain = 0.0f;         // [0..0.05] optional subtle organic grain
    int frameSeed = 0;

    float masterMix = 1.0f;
};

cv::Mat renderCinematicHaze(const cv::Mat& rgb32f, const cv::Mat& effectiveDepth32f,
                            const CinematicHazeParams& p, cv::Mat* outBloomOnly = nullptr);

} // namespace kinema
