#pragma once

#include <opencv2/core.hpp>

namespace kinema {

// Cinema-Grade Edge-Preserving Skin & Face Retouch Parameters
// Universal Fitzpatrick I-VI Oklab skin mask + 3-band Frequency Separation + Blemish & Under-Eye Trough Healing
struct BeautyParams {
    float skinEven    = 0.35f; // [0..1] Smooth wrinkles & uneven mid-frequency skin texture (preserves eyes/lashes/pores)
    float blemishHeal = 0.30f; // [0..1] Heal localized red/dark spots, acne & blemishes toward surrounding skin
    float underEye    = 0.25f; // [0..1] Soften under-eye bag creases, hollows & cool/dark shadow circles
    float toneEven    = 0.20f; // [0..1] Even out blotchy red/yellow patchy skin tone variation
    float poreKeep    = 0.65f; // [0..1] Preserve fine natural skin pore texture (prevents plastic/wax look!)
    float softGlow    = 0.0f;  // [0..1] Subtle cinema beauty soft-light optical diffusion on skin highlights
    bool  aiPeopleOnly = true; // Gate retouching to RVM AI-detected people (prevents touching wood/walls/fabric!)
    float masterMix   = 1.0f;  // [0..1] Overall wet/dry mix

    bool isNoOp() const {
        if (masterMix <= 0.001f) return true;
        return skinEven <= 0.001f && blemishHeal <= 0.001f && underEye <= 0.001f &&
               toneEven <= 0.001f && softGlow <= 0.001f;
    }
};

// Portable CPU reference renderer for Kinema Beauty (matches KinemaGL GPU shader!).
// viewMode: 0 = Final Output, 1 = Split Before / After, 2 = Skin & Retouch Mask preview.
// Optional faceMask32f: top-down CV_32FC3 (R=featureKeep, G=underEyeMask, B=faceZone) from 468-pt FaceMesh.
cv::Mat renderBeauty(const cv::Mat& rgb32f, const BeautyParams& p,
                     int viewMode = 0, const cv::Mat& peopleMatte32f = cv::Mat(),
                     const cv::Mat& faceMask32f = cv::Mat());

} // namespace kinema
