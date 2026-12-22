#pragma once

#include <opencv2/core.hpp>
#include <cstdint>

namespace kinema {

enum class PixelDepth { Byte8, Short16, Float32, Unknown };

struct MatteShapeParams {
    float nearCut = 0.0f;
    float farCut = 1.0f;
    float gamma = 1.0f;
    float edgeSnap = 0.6f;
    float choke = 0.0f;
    float feather = 0.0f;
    bool invert = false;
};

PixelDepth parsePixelDepth(const char* depthStr);

// Convert OpenFX RGBA image to top-down RGB (CV_32FC3 in [0..1]) + Luma (CV_32FC1 in [0..1]) + Alpha (CV_32FC1).
void ofxToFloatFrames(const uint8_t* srcData, int srcRowBytes, PixelDepth depth,
                      int w, int h, bool flipY,
                      cv::Mat& outRgb32f, cv::Mat& outLuma32f, cv::Mat& outAlpha32f);

// Write top-down RGB (CV_32FC3) + Alpha (CV_32FC1) back to OpenFX RGBA image.
void floatFramesToOfx(const cv::Mat& rgb32f, const cv::Mat& alpha32f,
                      uint8_t* dstData, int dstRowBytes, PixelDepth depth,
                      int w, int h, bool flipY);

// Copy OpenFX RGBA frame untouched.
void copyOfxPassThrough(const uint8_t* srcData, int srcRowBytes,
                        uint8_t* dstData, int dstRowBytes, PixelDepth depth,
                        int w, int h);

// Fast direct downsample straight from OpenFX RGBA buffer to a compact top-down working base
// (e.g. <= 960px long side -> ~1.5 ms at 4K instead of allocating 166 MB full-res float frames!).
void downsampleOfxToBase(const uint8_t* srcData, int srcRowBytes, PixelDepth depth,
                         int srcW, int srcH, bool flipY, int maxLongSide,
                         cv::Mat& outRgb32f, cv::Mat& outLuma32f);

// Compact low-res He & Sun (2015) Fast Guided Filter linear coefficients (<= 640px).
// Evaluates pixel-sharp full-res depth INLINE inside fused shaders with ZERO full-res 4K depth buffer!
struct GuidedCoeffs {
    cv::Mat rawMatte; // model-res CV_32FC1
    cv::Mat meanA;    // <= 640px CV_32FC1
    cv::Mat meanB;    // <= 640px CV_32FC1
    float snap = 0.0f;
    bool valid() const { return !rawMatte.empty(); }
};

GuidedCoeffs computeGuidedCoeffs(const cv::Mat& rawMatte32f, const cv::Mat& baseLuma32f, float edgeSnap);

// Guided-filter edge-aware upsampling of model-res matte to full video resolution.
cv::Mat refineMatteWithGuide(const cv::Mat& rawMatte32f, const cv::Mat& lumaGuide32f, float edgeSnap);

// Simplify a 3D depth map into calm, low-flicker Cinema Planes: keeps foreground subjects crisp,
// anchors the floor smoothly, and suppresses high-frequency background depth chatter.
cv::Mat simplifyDepthCinemaPlanes(const cv::Mat& depth32f);

// Apply cutoff, gamma, choke/grow, feather, and invert.
cv::Mat shapeMatte(const cv::Mat& matte32f, const MatteShapeParams& p);

} // namespace kinema
