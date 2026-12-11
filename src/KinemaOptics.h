#pragma once

#include <opencv2/core.hpp>

namespace kinema {

struct LensDofParams {
    float focusDepth = 0.35f;      // [0..1] 0=near, 1=far
    float focusRange = 0.14f;      // [0.01..0.6] in-focus slab width
    float maxBlurPx = 18.0f;       // [0..48] max bokeh radius in pixels
    float nearBlurScale = 1.0f;    // [0..2] foreground blur multiplier
    float farBlurScale = 1.0f;     // [0..2] background blur multiplier
    float highlightBoost = 0.65f;  // [0..2] optical specular bokeh highlight boost
    float highlightThresh = 0.72f; // [0.4..0.98] luminance threshold for bokeh bloom
    float aspectRatio = 1.0f;      // [0.5..2.0] anamorphic bokeh squeeze (1.0 = spherical, 0.6 = anamorphic oval)
    int sampleCount = 24;          // 16 (Fast) or 28 (High Quality)
};

// Sample robust near-biased focus depth (25th percentile in reticle) so edges don't jump to background.
float sampleFocusDepthAtPoint(const cv::Mat& depth32f, float fx, float fy, float reticleRadiusNorm = 0.035f);

// Compute Circle of Confusion map (CV_32FC1 in pixels, signed: negative=near/fg, positive=far/bg, 0=in-focus).
cv::Mat computeSignedCoC(const cv::Mat& depth32f, const LensDofParams& p);

// Render physically-inspired variable-CoC circular/anamorphic optical bokeh with highlight boost,
// depth-ordered foreground occlusion protection, and automatic half-res fast path for large blur radii.
cv::Mat renderOpticalDOF(const cv::Mat& rgb32f, const cv::Mat& depth32f, const LensDofParams& p, bool fastHalfRes = true);

} // namespace kinema
