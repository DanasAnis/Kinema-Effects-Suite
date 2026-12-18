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
                    return static_cast<uint16_t>(std::lround(std::max(0.0f, std::min(1.0f, v)) * 65535.0f));
                };
                for (int x = 0; x < w; ++x) {
                    dp[x * 4 + 0] = to16(rgbRow[x][0]);
                    dp[x * 4 + 1] = to16(rgbRow[x][1]);
                    dp[x * 4 + 2] = to16(rgbRow[x][2]);
                    dp[x * 4 + 3] = to16(alpRow ? alpRow[x] : 1.0f);
                }
            } else {
                auto to8 = [](float v) -> uint8_t {
                    return static_cast<uint8_t>(std::lround(std::max(0.0f, std::min(1.0f, v)) * 255.0f));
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

cv::Mat refineMatteWithGuide(const cv::Mat& rawMatte32f, const cv::Mat& lumaGuide32f, float edgeSnap) {
    cv::Mat upsampled;
    if (rawMatte32f.size() == lumaGuide32f.size()) upsampled = rawMatte32f.clone();
    else cv::resize(rawMatte32f, upsampled, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);

    const float snap = std::max(0.0f, std::min(1.0f, edgeSnap));
    if (snap <= 0.005f || lumaGuide32f.empty()) return upsampled;

    // He & Sun (2015) Fast Guided Filter: compute box-filter linear model (meanA, meanB) at 0.5x
    // when working at >= 720p (~3.5-4x faster!) while applying against FULL-RES lumaGuide32f
    // so edges stay 100% pixel-sharp!
    const int fullW = lumaGuide32f.cols;
    const int fullH = lumaGuide32f.rows;
    const int longSide = std::max(fullW, fullH);
    const bool useSub = (longSide >= 960);

    cv::Mat guideW = lumaGuide32f;
    cv::Mat matteW = upsampled;
    if (useSub) {
        const cv::Size subSz(std::max(16, fullW / 2), std::max(16, fullH / 2));
        cv::resize(lumaGuide32f, guideW, subSz, 0.0, 0.0, cv::INTER_AREA);
        cv::resize(upsampled, matteW, subSz, 0.0, 0.0, cv::INTER_AREA);
    }

    const int workLong = std::max(guideW.cols, guideW.rows);
    int r = std::max(2, std::min(14, static_cast<int>(std::lround(workLong * (0.004f + 0.006f * snap)))));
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

    if (useSub) {
        cv::Mat upA, upB;
        cv::resize(meanA, upA, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);
        cv::resize(meanB, upB, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);
        meanA = std::move(upA);
        meanB = std::move(upB);
    }

    // Fused final pass: out = clamp01((1-snap)*upsampled + snap*(meanA*luma + meanB))
    cv::Mat out(fullH, fullW, CV_32FC1);
    const float invSnap = 1.0f - snap;
    cv::parallel_for_(cv::Range(0, fullH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* uRow = upsampled.ptr<float>(y);
            const float* iRow = lumaGuide32f.ptr<float>(y);
            const float* aRow = meanA.ptr<float>(y);
            const float* bRow = meanB.ptr<float>(y);
            float* oRow = out.ptr<float>(y);
            for (int x = 0; x < fullW; ++x) {
                float g = aRow[x] * iRow[x] + bRow[x];
                float v = uRow[x] * invSnap + g * snap;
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
