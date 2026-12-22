#include "KinemaMatte.h"
#include "ofxImageEffect.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace kinema {

namespace {
inline const uint8_t* rowPtrC(const uint8_t* base, int rowIdx, int rowBytes) {
    return base + static_cast<ptrdiff_t>(rowIdx) * static_cast<ptrdiff_t>(rowBytes);
}
inline uint8_t* rowPtrM(uint8_t* base, int rowIdx, int rowBytes) {
    return base + static_cast<ptrdiff_t>(rowIdx) * static_cast<ptrdiff_t>(rowBytes);
}
} // namespace

PixelDepth parsePixelDepth(const char* depthStr) {
    if (!depthStr) return PixelDepth::Unknown;
    if (std::strcmp(depthStr, kOfxBitDepthFloat) == 0) return PixelDepth::Float32;
    if (std::strcmp(depthStr, kOfxBitDepthShort) == 0) return PixelDepth::Short16;
    if (std::strcmp(depthStr, kOfxBitDepthByte) == 0)  return PixelDepth::Byte8;
    return PixelDepth::Unknown;
}

void ofxToFloatFrames(const uint8_t* srcData, int srcRowBytes, PixelDepth depth,
                      int w, int h, bool flipY,
                      cv::Mat& outRgb32f, cv::Mat& outLuma32f, cv::Mat& outAlpha32f) {
    outRgb32f.create(h, w, CV_32FC3);
    outLuma32f.create(h, w, CV_32FC1);
    outAlpha32f.create(h, w, CV_32FC1);

    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const int srcY = flipY ? (h - 1 - y) : y;
            const uint8_t* sRow = rowPtrC(srcData, srcY, srcRowBytes);
            cv::Vec3f* rgbRow = outRgb32f.ptr<cv::Vec3f>(y);
            float* lumRow = outLuma32f.ptr<float>(y);
            float* alpRow = outAlpha32f.ptr<float>(y);

            if (depth == PixelDepth::Float32) {
                const float* pf = reinterpret_cast<const float*>(sRow);
                for (int x = 0; x < w; ++x) {
                    float r = pf[x * 4 + 0];
                    float g = pf[x * 4 + 1];
                    float b = pf[x * 4 + 2];
                    float a = pf[x * 4 + 3];
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    float rc = std::max(0.0f, std::min(1.0f, r));
                    float gc = std::max(0.0f, std::min(1.0f, g));
                    float bc = std::max(0.0f, std::min(1.0f, b));
                    lumRow[x] = 0.2126f * rc + 0.7152f * gc + 0.0722f * bc;
                    alpRow[x] = a;
                }
            } else if (depth == PixelDepth::Short16) {
                const uint16_t* ps = reinterpret_cast<const uint16_t*>(sRow);
                constexpr float inv = 1.0f / 65535.0f;
                for (int x = 0; x < w; ++x) {
                    float r = ps[x * 4 + 0] * inv;
                    float g = ps[x * 4 + 1] * inv;
                    float b = ps[x * 4 + 2] * inv;
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    alpRow[x] = ps[x * 4 + 3] * inv;
                }
            } else {
                constexpr float inv = 1.0f / 255.0f;
                for (int x = 0; x < w; ++x) {
                    float r = sRow[x * 4 + 0] * inv;
                    float g = sRow[x * 4 + 1] * inv;
                    float b = sRow[x * 4 + 2] * inv;
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    alpRow[x] = sRow[x * 4 + 3] * inv;
                }
            }
        }
    });
}

void floatFramesToOfx(const cv::Mat& rgb32f, const cv::Mat& alpha32f,
                      uint8_t* dstData, int dstRowBytes, PixelDepth depth,
                      int w, int h, bool flipY) {
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int ofxY = range.start; ofxY < range.end; ++ofxY) {
            const int srcY = flipY ? (h - 1 - ofxY) : ofxY;
            const cv::Vec3f* rgbRow = rgb32f.ptr<cv::Vec3f>(srcY);
            const float* alpRow = alpha32f.empty() ? nullptr : alpha32f.ptr<float>(srcY);
            uint8_t* dRow = rowPtrM(dstData, ofxY, dstRowBytes);

            if (depth == PixelDepth::Float32) {
                float* dp = reinterpret_cast<float*>(dRow);
                for (int x = 0; x < w; ++x) {
                    dp[x * 4 + 0] = rgbRow[x][0];
                    dp[x * 4 + 1] = rgbRow[x][1];
                    dp[x * 4 + 2] = rgbRow[x][2];
                    dp[x * 4 + 3] = alpRow ? alpRow[x] : 1.0f;
                }
            } else if (depth == PixelDepth::Short16) {
                uint16_t* dp = reinterpret_cast<uint16_t*>(dRow);
                auto to16 = [](float v) -> uint16_t {
                    float c = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
                    return static_cast<uint16_t>(c * 65535.0f + 0.5f);
                };
                for (int x = 0; x < w; ++x) {
                    dp[x * 4 + 0] = to16(rgbRow[x][0]);
                    dp[x * 4 + 1] = to16(rgbRow[x][1]);
                    dp[x * 4 + 2] = to16(rgbRow[x][2]);
                    dp[x * 4 + 3] = to16(alpRow ? alpRow[x] : 1.0f);
                }
            } else {
                auto to8 = [](float v) -> uint8_t {
                    float c = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
                    return static_cast<uint8_t>(c * 255.0f + 0.5f);
                };
                for (int x = 0; x < w; ++x) {
                    dRow[x * 4 + 0] = to8(rgbRow[x][0]);
                    dRow[x * 4 + 1] = to8(rgbRow[x][1]);
                    dRow[x * 4 + 2] = to8(rgbRow[x][2]);
                    dRow[x * 4 + 3] = to8(alpRow ? alpRow[x] : 1.0f);
                }
            }
        }
    });
}

void copyOfxPassThrough(const uint8_t* srcData, int srcRowBytes,
                        uint8_t* dstData, int dstRowBytes, PixelDepth depth,
                        int w, int h) {
    const size_t bytesPerPx = (depth == PixelDepth::Float32) ? 16 : (depth == PixelDepth::Short16 ? 8 : 4);
    const size_t copyBytes = static_cast<size_t>(w) * bytesPerPx;
    for (int y = 0; y < h; ++y) {
        std::memcpy(rowPtrM(dstData, y, dstRowBytes), rowPtrC(srcData, y, srcRowBytes), copyBytes);
    }
}

void downsampleOfxToBase(const uint8_t* srcData, int srcRowBytes, PixelDepth depth,
                         int srcW, int srcH, bool flipY, int maxLongSide,
                         cv::Mat& outRgb32f, cv::Mat& outLuma32f) {
    const int longSide = std::max(srcW, srcH);
    int dstW = srcW, dstH = srcH;
    if (longSide > maxLongSide && maxLongSide >= 64) {
        const float sc = static_cast<float>(maxLongSide) / static_cast<float>(longSide);
        dstW = std::max(32, static_cast<int>(std::lround(srcW * sc)));
        dstH = std::max(32, static_cast<int>(std::lround(srcH * sc)));
    }
    outRgb32f.create(dstH, dstW, CV_32FC3);
    outLuma32f.create(dstH, dstW, CV_32FC1);

    const float scaleX = static_cast<float>(srcW) / static_cast<float>(dstW);
    const float scaleY = static_cast<float>(srcH) / static_cast<float>(dstH);
    const bool box2x2 = (scaleX >= 1.75f && scaleY >= 1.75f);

    std::vector<int> sx0(dstW), sx1(dstW);
    for (int x = 0; x < dstW; ++x) {
        int a = static_cast<int>(x * scaleX);
        int b = std::min(srcW - 1, static_cast<int>((x + 0.5f) * scaleX));
        sx0[x] = std::min(srcW - 1, a);
        sx1[x] = b;
    }

    cv::parallel_for_(cv::Range(0, dstH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            int syA = std::min(srcH - 1, static_cast<int>(y * scaleY));
            int syB = box2x2 ? std::min(srcH - 1, static_cast<int>((y + 0.5f) * scaleY)) : syA;
            int rowIdxA = flipY ? (srcH - 1 - syA) : syA;
            int rowIdxB = flipY ? (srcH - 1 - syB) : syB;
            const uint8_t* rA = rowPtrC(srcData, rowIdxA, srcRowBytes);
            const uint8_t* rB = rowPtrC(srcData, rowIdxB, srcRowBytes);
            cv::Vec3f* rgbRow = outRgb32f.ptr<cv::Vec3f>(y);
            float* lumRow     = outLuma32f.ptr<float>(y);

            if (depth == PixelDepth::Float32) {
                const float* fA = reinterpret_cast<const float*>(rA);
                const float* fB = reinterpret_cast<const float*>(rB);
                for (int x = 0; x < dstW; ++x) {
                    float r, g, b;
                    int x0 = sx0[x] * 4;
                    if (box2x2) {
                        int x1 = sx1[x] * 4;
                        r = 0.25f * (fA[x0]     + fA[x1]     + fB[x0]     + fB[x1]);
                        g = 0.25f * (fA[x0 + 1] + fA[x1 + 1] + fB[x0 + 1] + fB[x1 + 1]);
                        b = 0.25f * (fA[x0 + 2] + fA[x1 + 2] + fB[x0 + 2] + fB[x1 + 2]);
                    } else {
                        r = fA[x0]; g = fA[x0 + 1]; b = fA[x0 + 2];
                    }
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    float rc = (r < 0.0f) ? 0.0f : ((r > 1.0f) ? 1.0f : r);
                    float gc = (g < 0.0f) ? 0.0f : ((g > 1.0f) ? 1.0f : g);
                    float bc = (b < 0.0f) ? 0.0f : ((b > 1.0f) ? 1.0f : b);
                    lumRow[x] = 0.2126f * rc + 0.7152f * gc + 0.0722f * bc;
                }
            } else if (depth == PixelDepth::Short16) {
                const uint16_t* sA = reinterpret_cast<const uint16_t*>(rA);
                const uint16_t* sB = reinterpret_cast<const uint16_t*>(rB);
                constexpr float inv1 = 1.0f / 65535.0f;
                constexpr float inv4 = 0.25f / 65535.0f;
                for (int x = 0; x < dstW; ++x) {
                    float r, g, b;
                    int x0 = sx0[x] * 4;
                    if (box2x2) {
                        int x1 = sx1[x] * 4;
                        r = (static_cast<float>(sA[x0])     + sA[x1]     + sB[x0]     + sB[x1])     * inv4;
                        g = (static_cast<float>(sA[x0 + 1]) + sA[x1 + 1] + sB[x0 + 1] + sB[x1 + 1]) * inv4;
                        b = (static_cast<float>(sA[x0 + 2]) + sA[x1 + 2] + sB[x0 + 2] + sB[x1 + 2]) * inv4;
                    } else {
                        r = sA[x0] * inv1; g = sA[x0 + 1] * inv1; b = sA[x0 + 2] * inv1;
                    }
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                }
            } else {
                constexpr float inv1 = 1.0f / 255.0f;
                constexpr float inv4 = 0.25f / 255.0f;
                for (int x = 0; x < dstW; ++x) {
                    float r, g, b;
                    int x0 = sx0[x] * 4;
                    if (box2x2) {
                        int x1 = sx1[x] * 4;
                        r = (static_cast<float>(rA[x0])     + rA[x1]     + rB[x0]     + rB[x1])     * inv4;
                        g = (static_cast<float>(rA[x0 + 1]) + rA[x1 + 1] + rB[x0 + 1] + rB[x1 + 1]) * inv4;
                        b = (static_cast<float>(rA[x0 + 2]) + rA[x1 + 2] + rB[x0 + 2] + rB[x1 + 2]) * inv4;
                    } else {
                        r = rA[x0] * inv1; g = rA[x0 + 1] * inv1; b = rA[x0 + 2] * inv1;
                    }
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                }
            }
        }
    });
}

GuidedCoeffs computeGuidedCoeffs(const cv::Mat& rawMatte32f, const cv::Mat& baseLuma32f, float edgeSnap) {
    GuidedCoeffs gc;
    if (rawMatte32f.empty()) return gc;
    gc.rawMatte = rawMatte32f;
    gc.snap = std::max(0.0f, std::min(1.0f, edgeSnap));
    if (gc.snap <= 0.005f || baseLuma32f.empty()) return gc;

    const int fullW = baseLuma32f.cols;
    const int fullH = baseLuma32f.rows;
    const int longSide = std::max(fullW, fullH);
    int subW = fullW, subH = fullH;
    if (longSide > 640) {
        const float sc = 640.0f / static_cast<float>(longSide);
        subW = std::max(32, static_cast<int>(std::lround(fullW * sc)));
        subH = std::max(32, static_cast<int>(std::lround(fullH * sc)));
    }

    cv::Mat guideW = baseLuma32f;
    if (subW != fullW || subH != fullH) {
        cv::resize(baseLuma32f, guideW, cv::Size(subW, subH), 0.0, 0.0, cv::INTER_AREA);
    }

    cv::Mat matteW;
    if (rawMatte32f.cols == subW && rawMatte32f.rows == subH) {
        matteW = rawMatte32f;
    } else {
        int interp = (subW < rawMatte32f.cols || subH < rawMatte32f.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(rawMatte32f, matteW, cv::Size(subW, subH), 0.0, 0.0, interp);
    }

    const int workLong = std::max(subW, subH);
    int r = std::max(2, std::min(12, static_cast<int>(std::lround(workLong * (0.005f + 0.007f * gc.snap)))));
    const cv::Size ksize(2 * r + 1, 2 * r + 1);
    const float eps = 0.012f * (1.0f - gc.snap) + 0.0008f * gc.snap;

    cv::Mat meanI, meanP, corrI, corrIP;
    cv::boxFilter(guideW, meanI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(matteW, meanP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat II = guideW.mul(guideW);
    cv::Mat IP = guideW.mul(matteW);
    cv::boxFilter(II, corrI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(IP, corrIP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat varI = corrI - meanI.mul(meanI);
    cv::Mat covIP = corrIP - meanI.mul(meanP);

    cv::Mat a = covIP / (varI + eps);
    cv::Mat b = meanP - a.mul(meanI);

    cv::boxFilter(a, gc.meanA, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(b, gc.meanB, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    return gc;
}

cv::Mat simplifyDepthCinemaPlanes(const cv::Mat& depth32f) {
    if (depth32f.empty()) return depth32f;
    const int w = depth32f.cols;
    const int h = depth32f.rows;

    // 1. Strongly smooth noisy background micro-detail (gym racks, mirrors, foliage, wires)
    //    using a wide spatial Gaussian while keeping foreground subject sharp!
    const double bgSig = std::max(3.5, static_cast<double>(std::max(w, h)) * 0.042);
    cv::Mat bgSmooth;
    cv::GaussianBlur(depth32f, bgSmooth, cv::Size(0, 0), bgSig, bgSig, cv::BORDER_REPLICATE);

    // 2. Mildly calm foreground micro-noise (keeps subject silhouette crisp without surface ripple)
    const double fgSig = std::max(1.0, static_cast<double>(std::max(w, h)) * 0.006);
    cv::Mat fgCalm;
    cv::GaussianBlur(depth32f, fgCalm, cv::Size(0, 0), fgSig, fgSig, cv::BORDER_REPLICATE);

    // 3. Horizontal floor-plane stabilizer (bottom 30% gets wider horizontal smoothing for steady ground)
    const double flSigX = std::max(4.0, static_cast<double>(w) * 0.055);
    const double flSigY = std::max(1.5, static_cast<double>(h) * 0.015);
    cv::Mat floorSmooth;
    cv::GaussianBlur(depth32f, floorSmooth, cv::Size(0, 0), flSigX, flSigY, cv::BORDER_REPLICATE);

    cv::Mat out(h, w, CV_32FC1);
    const float invH = 1.0f / static_cast<float>(std::max(1, h - 1));
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* fgRow = fgCalm.ptr<float>(y);
            const float* bgRow = bgSmooth.ptr<float>(y);
            const float* flRow = floorSmooth.ptr<float>(y);
            float* oRow        = out.ptr<float>(y);
            const float ny = static_cast<float>(y) * invH; // 0 = top, 1 = bottom
            float floorT = std::max(0.0f, std::min(1.0f, (ny - 0.68f) * (1.0f / 0.28f)));
            floorT = floorT * floorT * (3.0f - 2.0f * floorT);

            for (int x = 0; x < w; ++x) {
                float dFg = fgRow[x];
                float dBg = bgRow[x];
                // Smooth weight: 0 in foreground subject (<0.38), 1 in far background (>0.65)
                float bt = std::max(0.0f, std::min(1.0f, (dFg - 0.36f) * (1.0f / 0.30f)));
                float bgW = bt * bt * (3.0f - 2.0f * bt);

                // Blend crisp foreground with calm simplified background
                float d = dFg * (1.0f - bgW * 0.85f) + dBg * (bgW * 0.85f);

                // Anchor ground/floor smoothly in bottom third (without blurring foreground shoes!)
                if (floorT > 0.001f && d > 0.25f) {
                    float fw = floorT * 0.45f * std::min(1.0f, (d - 0.25f) * 3.0f);
                    d = d * (1.0f - fw) + flRow[x] * fw;
                }

                // Soft cinema plane separation curve: gently deepens foreground/background separation
                // while compressing noisy far-background fluctuations into a smooth haze plane.
                float s = d * d * (3.0f - 2.0f * d);
                d = d * 0.65f + s * 0.35f;
                oRow[x] = (d < 0.0f) ? 0.0f : ((d > 1.0f) ? 1.0f : d);
            }
        }
    });
    return out;
}

cv::Mat refineMatteWithGuide(const cv::Mat& rawMatte32f, const cv::Mat& lumaGuide32f, float edgeSnap) {
    const float snap = std::max(0.0f, std::min(1.0f, edgeSnap));
    if (snap <= 0.005f || lumaGuide32f.empty()) {
        if (rawMatte32f.size() == lumaGuide32f.size() || lumaGuide32f.empty()) return rawMatte32f.clone();
        cv::Mat up;
        cv::resize(rawMatte32f, up, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);
        return up;
    }

    // Ultra-fast He & Sun (2015) Fast Guided Filter:
    // Compute smooth linear model (meanA, meanB) at <= 640px long-side (~9x faster at 4K!)
    // and evaluate directly against FULL-RES lumaGuide32f in ONE fused pass with ZERO full-res
    // intermediate buffer allocations! Edges stay 100% pixel-sharp at 4K/8K.
    const int fullW = lumaGuide32f.cols;
    const int fullH = lumaGuide32f.rows;
    const int longSide = std::max(fullW, fullH);

    int subW = fullW;
    int subH = fullH;
    if (longSide > 640) {
        const float sc = 640.0f / static_cast<float>(longSide);
        subW = std::max(32, static_cast<int>(std::lround(fullW * sc)));
        subH = std::max(32, static_cast<int>(std::lround(fullH * sc)));
    }

    cv::Mat guideW = lumaGuide32f;
    if (subW != fullW || subH != fullH) {
        cv::resize(lumaGuide32f, guideW, cv::Size(subW, subH), 0.0, 0.0, cv::INTER_AREA);
    }

    cv::Mat matteW;
    if (rawMatte32f.cols == subW && rawMatte32f.rows == subH) {
        matteW = rawMatte32f;
    } else {
        int interp = (subW < rawMatte32f.cols || subH < rawMatte32f.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(rawMatte32f, matteW, cv::Size(subW, subH), 0.0, 0.0, interp);
    }

    const int workLong = std::max(subW, subH);
    int r = std::max(2, std::min(12, static_cast<int>(std::lround(workLong * (0.005f + 0.007f * snap)))));
    const cv::Size ksize(2 * r + 1, 2 * r + 1);
    const float eps = 0.012f * (1.0f - snap) + 0.0008f * snap;

    cv::Mat meanI, meanP, corrI, corrIP;
    cv::boxFilter(guideW, meanI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(matteW, meanP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat II = guideW.mul(guideW);
    cv::Mat IP = guideW.mul(matteW);
    cv::boxFilter(II, corrI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(IP, corrIP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat varI = corrI - meanI.mul(meanI);
    cv::Mat covIP = corrIP - meanI.mul(meanP);

    cv::Mat a = covIP / (varI + eps);
    cv::Mat b = meanP - a.mul(meanI);

    cv::Mat meanA, meanB;
    cv::boxFilter(a, meanA, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(b, meanB, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    // Precompute X bilinear interpolation tables for (subW) and (rawW) -> zero division in inner loop!
    const int rawW = rawMatte32f.cols;
    const int rawH = rawMatte32f.rows;
    std::vector<int> sx0(fullW), sx1(fullW), rx0(fullW), rx1(fullW);
    std::vector<float> sfx(fullW), rfx(fullW);
    const float scaleSubX = static_cast<float>(subW) / static_cast<float>(fullW);
    const float scaleRawX = static_cast<float>(rawW) / static_cast<float>(fullW);
    for (int x = 0; x < fullW; ++x) {
        float fx = std::max(0.0f, std::min(static_cast<float>(subW - 1), (x + 0.5f) * scaleSubX - 0.5f));
        int x0 = static_cast<int>(fx);
        sx0[x] = x0;
        sx1[x] = std::min(subW - 1, x0 + 1);
        sfx[x] = fx - static_cast<float>(x0);

        float rfxv = std::max(0.0f, std::min(static_cast<float>(rawW - 1), (x + 0.5f) * scaleRawX - 0.5f));
        int rx = static_cast<int>(rfxv);
        rx0[x] = rx;
        rx1[x] = std::min(rawW - 1, rx + 1);
        rfx[x] = rfxv - static_cast<float>(rx);
    }

    const float scaleSubY = static_cast<float>(subH) / static_cast<float>(fullH);
    const float scaleRawY = static_cast<float>(rawH) / static_cast<float>(fullH);

    // Fused final pass: out = clamp01((1-snap)*bilinear(rawMatte) + snap*(bilinear(meanA)*luma + bilinear(meanB)))
    cv::Mat out(fullH, fullW, CV_32FC1);
    const float invSnap = 1.0f - snap;
    cv::parallel_for_(cv::Range(0, fullH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            float fy = std::max(0.0f, std::min(static_cast<float>(subH - 1), (y + 0.5f) * scaleSubY - 0.5f));
            int sy0 = static_cast<int>(fy);
            int sy1 = std::min(subH - 1, sy0 + 1);
            float sfy = fy - static_cast<float>(sy0);
            float sfy1 = 1.0f - sfy;

            float rfyv = std::max(0.0f, std::min(static_cast<float>(rawH - 1), (y + 0.5f) * scaleRawY - 0.5f));
            int ry0 = static_cast<int>(rfyv);
            int ry1 = std::min(rawH - 1, ry0 + 1);
            float rfy = rfyv - static_cast<float>(ry0);
            float rfy1 = 1.0f - rfy;

            const float* aR0 = meanA.ptr<float>(sy0);
            const float* aR1 = meanA.ptr<float>(sy1);
            const float* bR0 = meanB.ptr<float>(sy0);
            const float* bR1 = meanB.ptr<float>(sy1);
            const float* mR0 = rawMatte32f.ptr<float>(ry0);
            const float* mR1 = rawMatte32f.ptr<float>(ry1);
            const float* iRow = lumaGuide32f.ptr<float>(y);
            float* oRow = out.ptr<float>(y);

            for (int x = 0; x < fullW; ++x) {
                int x0 = sx0[x], x1 = sx1[x];
                float tx = sfx[x], tx1 = 1.0f - tx;
                float av = (aR0[x0] * tx1 + aR0[x1] * tx) * sfy1 + (aR1[x0] * tx1 + aR1[x1] * tx) * sfy;
                float bv = (bR0[x0] * tx1 + bR0[x1] * tx) * sfy1 + (bR1[x0] * tx1 + bR1[x1] * tx) * sfy;

                int mx0 = rx0[x], mx1 = rx1[x];
                float mtx = rfx[x], mtx1 = 1.0f - mtx;
                float uv = (mR0[mx0] * mtx1 + mR0[mx1] * mtx) * rfy1 + (mR1[mx0] * mtx1 + mR1[mx1] * mtx) * rfy;

                float g = av * iRow[x] + bv;
                float v = uv * invSnap + g * snap;
                oRow[x] = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
            }
        }
    });
    return out;
}

cv::Mat shapeMatte(const cv::Mat& matte32f, const MatteShapeParams& p) {
    cv::Mat out = matte32f.clone();
    const float lo = std::max(0.0f, std::min(0.99f, p.nearCut));
    const float hi = std::max(lo + 0.01f, std::min(1.0f, p.farCut));
    const float invSpan = 1.0f / (hi - lo);
    const float invGamma = 1.0f / std::max(0.15f, std::min(5.0f, p.gamma));
    const bool useGamma = (std::abs(invGamma - 1.0f) > 0.001f);

    if (lo > 0.0001f || hi < 0.9999f || useGamma) {
        // 1024-entry LUT eliminates millions of per-pixel std::pow calls!
        constexpr int kLutN = 1024;
        float lut[kLutN + 1];
        if (useGamma) {
            for (int i = 0; i <= kLutN; ++i) {
                lut[i] = std::pow(static_cast<float>(i) / static_cast<float>(kLutN), invGamma);
            }
        }
        const int h = out.rows;
        const int w = out.cols;
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                float* row = out.ptr<float>(y);
                for (int x = 0; x < w; ++x) {
                    float v = (row[x] - lo) * invSpan;
                    v = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
                    if (useGamma) {
                        float f = v * static_cast<float>(kLutN);
                        int i0 = static_cast<int>(f);
                        int i1 = (i0 < kLutN) ? (i0 + 1) : kLutN;
                        float t = f - static_cast<float>(i0);
                        v = lut[i0] * (1.0f - t) + lut[i1] * t;
                    }
                    row[x] = v;
                }
            }
        });
    }

    if (std::abs(p.choke) > 0.25f) {
        int rad = std::max(1, std::min(25, static_cast<int>(std::lround(std::abs(p.choke)))));
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * rad + 1, 2 * rad + 1));
        cv::Mat morphed;
        if (p.choke < 0.0f) cv::erode(out, morphed, kernel, cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
        else cv::dilate(out, morphed, kernel, cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
        cv::GaussianBlur(morphed, out, cv::Size(3, 3), 0.75, 0.75, cv::BORDER_REPLICATE);
    }

    if (p.feather > 0.25f) {
        double sigma = std::max(0.3, static_cast<double>(p.feather) * 0.5);
        int k = std::min(81, std::max(3, static_cast<int>(std::ceil(sigma * 3.0)) * 2 + 1));
        cv::GaussianBlur(out, out, cv::Size(k, k), sigma, sigma, cv::BORDER_REPLICATE);
    }

    if (p.invert) out = 1.0f - out;
    cv::threshold(out, out, 1.0, 1.0, cv::THRESH_TRUNC);
    cv::max(out, 0.0f, out);
    return out;
}

} // namespace kinema
