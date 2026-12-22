#include "KinemaOptics.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace kinema {

namespace {

struct TrigLut256 {
    float c[256];
    float s[256];
    TrigLut256() {
        for (int i = 0; i < 256; ++i) {
            float a = static_cast<float>(i) * (6.283185307f / 256.0f);
            c[i] = std::cos(a);
            s[i] = std::sin(a);
        }
    }
};

inline void ignCosSin(int x, int y, float& outCos, float& outSin) {
    static const TrigLut256 kLut;
    // Branchless Interleaved Gradient Noise without slow std::fmod / cos / sin per pixel
    float v = 0.06711056f * static_cast<float>(x) + 0.00583715f * static_cast<float>(y);
    v -= std::floor(v);
    float n = 52.9829189f * v;
    n -= std::floor(n);
    int idx = static_cast<int>(n * 256.0f) & 255;
    outCos = kLut.c[idx];
    outSin = kLut.s[idx];
}

inline cv::Vec3f sampleBilinearRGB(const cv::Mat& img, float x, float y) {
    const int w = img.cols;
    const int h = img.rows;
    x = std::max(0.0f, std::min(static_cast<float>(w - 1), x));
    y = std::max(0.0f, std::min(static_cast<float>(h - 1), y));
    int x0 = static_cast<int>(x);
    int y0 = static_cast<int>(y);
    int x1 = std::min(w - 1, x0 + 1);
    int y1 = std::min(h - 1, y0 + 1);
    float fx = x - x0;
    float fy = y - y0;

    const cv::Vec3f* r0 = img.ptr<cv::Vec3f>(y0);
    const cv::Vec3f* r1 = img.ptr<cv::Vec3f>(y1);
    const cv::Vec3f top = r0[x0] * (1.0f - fx) + r0[x1] * fx;
    const cv::Vec3f bot = r1[x0] * (1.0f - fx) + r1[x1] * fx;
    return top * (1.0f - fy) + bot * fy;
}

} // namespace

float sampleFocusDepthAtPoint(const cv::Mat& depth32f, float fx, float fy, float reticleRadiusNorm) {
    if (depth32f.empty()) return 0.35f;
    const int cx = std::max(0, std::min(depth32f.cols - 1, static_cast<int>(std::lround(fx * (depth32f.cols - 1)))));
    const int cy = std::max(0, std::min(depth32f.rows - 1, static_cast<int>(std::lround(fy * (depth32f.rows - 1)))));
    const int minDim = std::min(depth32f.cols, depth32f.rows);
    const int r = std::max(6, std::min(64, static_cast<int>(std::lround(minDim * std::max(0.01f, reticleRadiusNorm)))));
    const int step = std::max(1, r / 12);

    std::vector<float> vals;
    vals.reserve(600);
    for (int y = std::max(0, cy - r); y <= std::min(depth32f.rows - 1, cy + r); y += step) {
        const float* row = depth32f.ptr<float>(y);
        for (int x = std::max(0, cx - r); x <= std::min(depth32f.cols - 1, cx + r); x += step) {
            int dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy <= r * r) {
                vals.push_back(row[x]);
            }
        }
    }
    if (vals.empty()) return 0.35f;
    // 25th percentile prefers the foreground subject inside the focus reticle rather than slipping to background
    const size_t idx = vals.size() / 4;
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    return vals[idx];
}

cv::Mat computeSignedCoC(const cv::Mat& depth32f, const LensDofParams& p) {
    cv::Mat coc(depth32f.rows, depth32f.cols, CV_32FC1);
    const float fDepth = std::max(0.0f, std::min(1.0f, p.focusDepth));
    const float halfRange = std::max(0.005f, p.focusRange * 0.5f);
    const float maxR = std::max(0.0f, std::min(64.0f, p.maxBlurPx));
    const float nearScale = std::max(0.0f, std::min(2.5f, p.nearBlurScale));
    const float farScale = std::max(0.0f, std::min(2.5f, p.farBlurScale));

    // Smooth optical CoC ramp outside focal slab
    const float normDiv = std::max(0.12f, 0.55f - halfRange * 0.4f);

    cv::parallel_for_(cv::Range(0, depth32f.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* dRow = depth32f.ptr<float>(y);
            float* cRow = coc.ptr<float>(y);
            for (int x = 0; x < depth32f.cols; ++x) {
                float delta = dRow[x] - fDepth;
                float ad = std::abs(delta);
                if (ad <= halfRange) {
                    cRow[x] = 0.0f;
                } else {
                    float excess = std::min(1.0f, (ad - halfRange) / normDiv);
                    // Smooth optical curve (gentle transition leaving focal plane)
                    float curve = excess * (0.45f + 0.55f * excess);
                    float scale = (delta < 0.0f) ? nearScale : farScale;
                    float rad = std::min(maxR, curve * maxR * scale);
                    cRow[x] = (delta < 0.0f) ? -rad : rad;
                }
            }
        }
    });
    return coc;
}

cv::Mat renderOpticalDOF(const cv::Mat& rgb32f, const cv::Mat& depth32f, const LensDofParams& p, bool fastHalfRes) {
    if (rgb32f.empty() || depth32f.empty() || p.maxBlurPx <= 0.25f) {
        return rgb32f.clone();
    }

    // Fast reduced-resolution bokeh pass: computes the blurry out-of-focus layer at 0.5x (1080p)
    // or 1/3x (4K -> ~1280x720, ~4x faster!) while preserving 100% full-resolution sharpness on the in-focus subject!
    if (fastHalfRes && rgb32f.cols >= 960 && rgb32f.rows >= 540 && p.maxBlurPx >= 5.0f) {
        const float div = (rgb32f.cols >= 2560) ? 3.0f : 2.0f;
        const int hw = std::max(64, static_cast<int>(std::lround(rgb32f.cols / div)));
        const int hh = std::max(64, static_cast<int>(std::lround(rgb32f.rows / div)));
        cv::Mat halfRgb, halfDepth;
        cv::resize(rgb32f, halfRgb, cv::Size(hw, hh), 0.0, 0.0, cv::INTER_AREA);
        cv::resize(depth32f, halfDepth, cv::Size(hw, hh), 0.0, 0.0, cv::INTER_AREA);

        LensDofParams hp = p;
        hp.maxBlurPx = p.maxBlurPx / div;
        cv::Mat halfBokeh = renderOpticalDOF(halfRgb, halfDepth, hp, false);

        cv::Mat upBokeh;
        cv::resize(halfBokeh, upBokeh, rgb32f.size(), 0.0, 0.0, cv::INTER_LINEAR);

        // Blend sharp full-res original with upsampled bokeh strictly according to full-res CoC!
        cv::Mat fullCoC = computeSignedCoC(depth32f, p);
        double minCoC = 0.0;
        cv::minMaxLoc(fullCoC, &minCoC, nullptr);
        cv::Mat fgDil;
        if (minCoC < -0.35) {
            cv::Mat fgNear(rgb32f.rows, rgb32f.cols, CV_32FC1);
            cv::parallel_for_(cv::Range(0, rgb32f.rows), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    const float* c = fullCoC.ptr<float>(y);
                    float* f = fgNear.ptr<float>(y);
                    for (int x = 0; x < rgb32f.cols; ++x) f[x] = (c[x] < 0.0f) ? -c[x] : 0.0f;
                }
            });
            int dr = std::max(1, std::min(12, static_cast<int>(std::lround(p.maxBlurPx * 0.30f))));
            cv::dilate(fgNear, fgDil, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * dr + 1, 2 * dr + 1)));
        }

        cv::Mat out(rgb32f.rows, rgb32f.cols, CV_32FC3);
        cv::parallel_for_(cv::Range(0, rgb32f.rows), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* s = rgb32f.ptr<cv::Vec3f>(y);
                const cv::Vec3f* b = upBokeh.ptr<cv::Vec3f>(y);
                const float* c = fullCoC.ptr<float>(y);
                const float* fg = fgDil.empty() ? nullptr : fgDil.ptr<float>(y);
                cv::Vec3f* d = out.ptr<cv::Vec3f>(y);
                for (int x = 0; x < rgb32f.cols; ++x) {
                    float r = fg ? std::max(std::abs(c[x]), fg[x]) : std::abs(c[x]);
                    float alpha = std::max(0.0f, std::min(1.0f, (r - 0.6f) / 2.2f));
                    d[x] = s[x] * (1.0f - alpha) + b[x] * alpha;
                }
            }
        });
        return out;
    }

    const int w = rgb32f.cols;
    const int h = rgb32f.rows;
    cv::Mat cocMap = computeSignedCoC(depth32f, p);

    // Pre-boost bright specular highlights in a working buffer so bokeh balls bloom authentically!
    const float hiBoost = std::max(0.0f, std::min(3.0f, p.highlightBoost));
    const float hiThresh = std::max(0.3f, std::min(0.98f, p.highlightThresh));
    cv::Mat bokehSrc(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            cv::Vec3f* dRow = bokehSrc.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) {
                cv::Vec3f c = sRow[x];
                if (hiBoost > 0.001f) {
                    float lum = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                    if (lum > hiThresh) {
                        float t = (lum - hiThresh) / std::max(0.05f, 1.0f - hiThresh);
                        float gain = 1.0f + hiBoost * 2.2f * t * t;
                        c *= gain;
                    }
                }
                dRow[x] = c;
            }
        }
    });

    // Dilate foreground (near) negative CoC only when near-blur actually exists in the frame
    double minCoC = 0.0;
    cv::minMaxLoc(cocMap, &minCoC, nullptr);
    cv::Mat fgDilated;
    if (minCoC < -0.35) {
        cv::Mat fgNearMask(h, w, CV_32FC1);
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const float* cRow = cocMap.ptr<float>(y);
                float* fRow = fgNearMask.ptr<float>(y);
                for (int x = 0; x < w; ++x) fRow[x] = (cRow[x] < 0.0f) ? -cRow[x] : 0.0f;
            }
        });
        int fgDilRad = std::max(1, std::min(14, static_cast<int>(std::lround(p.maxBlurPx * 0.35f))));
        cv::dilate(fgNearMask, fgDilated,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * fgDilRad + 1, 2 * fgDilRad + 1)));
    }

    // Precompute Vogel spiral unit-disc sample offsets (uniform area density = true cinema circular bokeh!)
    const int N = std::max(12, std::min(36, p.sampleCount));
    constexpr float kGoldenAngle = 2.39996323f;
    std::vector<float> tapR(N), tapCos(N), tapSin(N);
    for (int i = 0; i < N; ++i) {
        float r = std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(N));
        float a = static_cast<float>(i) * kGoldenAngle;
        tapR[i] = r;
        tapCos[i] = std::cos(a);
        tapSin[i] = std::sin(a);
    }

    const float anamX = std::max(0.45f, std::min(1.6f, p.aspectRatio));

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* srcRow = rgb32f.ptr<cv::Vec3f>(y);
            const cv::Vec3f* bkRow  = bokehSrc.ptr<cv::Vec3f>(y);
            const float* dRow       = depth32f.ptr<float>(y);
            const float* cRow       = cocMap.ptr<float>(y);
            const float* fgRow      = fgDilated.empty() ? nullptr : fgDilated.ptr<float>(y);
            cv::Vec3f* dstRow       = out.ptr<cv::Vec3f>(y);

            for (int x = 0; x < w; ++x) {
                const float cSigned = cRow[x];
                const float cAbs = std::abs(cSigned);
                const float fgSpread = fgRow ? fgRow[x] : 0.0f;
                const float gatherR = std::max(cAbs, fgSpread);

                // Pixel is completely in focus and has no blurry foreground overlapping it -> exact sharp pass-through!
                if (gatherR < 0.45f) {
                    dstRow[x] = srcRow[x];
                    continue;
                }

                const float cDepth = dRow[x];
                float rc = 1.0f, rs = 0.0f;
                ignCosSin(x, y, rc, rs);

                // Center contribution
                float wCenter = (cAbs < 0.5f) ? 1.5f : 1.0f;
                cv::Vec3f acc = bkRow[x] * wCenter;
                float wSum = wCenter;

                for (int i = 0; i < N; ++i) {
                    // Rotate Vogel spiral tap by pixel's static IGN angle
                    const float ux = tapCos[i] * rc - tapSin[i] * rs;
                    const float uy = tapCos[i] * rs + tapSin[i] * rc;
                    const float dist = tapR[i] * gatherR;
                    const float sx = static_cast<float>(x) + ux * dist * anamX;
                    const float sy = static_cast<float>(y) + uy * dist;

                    const int ix = std::max(0, std::min(w - 1, static_cast<int>(sx + 0.5f)));
                    const int iy = std::max(0, std::min(h - 1, static_cast<int>(sy + 0.5f)));

                    const float sSigned = cocMap.ptr<float>(iy)[ix];
                    const float sAbs = std::abs(sSigned);
                    const float sDepth = depth32f.ptr<float>(iy)[ix];

                    // Depth-ordered optical occlusion weight:
                    // 1) If sample is in FRONT of center (sDepth < cDepth), it can scatter over center ONLY if its own CoC reaches center!
                    // 2) If sample is BEHIND center (sDepth >= cDepth), center gathers it only within center's own CoC!
                    float wTap = 0.0f;
                    if (sDepth + 0.025f < cDepth) {
                        // Sample is closer to camera than center: scatter if sample's disc covers dist
                        if (sAbs >= dist * 0.85f && sAbs > 0.6f) {
                            wTap = std::min(1.0f, (sAbs - dist * 0.70f) / std::max(1.0f, sAbs * 0.45f));
                        }
                    } else {
                        // Sample is at same depth or behind center: valid if within center's own CoC
                        if (cAbs >= dist * 0.90f) {
                            wTap = 1.0f;
                        }
                    }

                    if (wTap > 0.001f) {
                        cv::Vec3f col = sampleBilinearRGB(bokehSrc, sx, sy);
                        acc += col * wTap;
                        wSum += wTap;
                    }
                }

                cv::Vec3f blurred = acc * (1.0f / std::max(1e-4f, wSum));

                // Softly compress highlight-boosted bokeh back to natural range (filmic shoulder)
                if (hiBoost > 0.001f) {
                    for (int ch = 0; ch < 3; ++ch) {
                        if (blurred[ch] > 0.85f) {
                            float over = blurred[ch] - 0.85f;
                            blurred[ch] = 0.85f + 0.15f * (over / (over + 0.15f));
                        }
                    }
                }

                // Smooth transition out of focus plane (0.45..1.5px)
                float blend = std::max(0.0f, std::min(1.0f, (gatherR - 0.45f) / 1.05f));
                dstRow[x] = srcRow[x] * (1.0f - blend) + blurred * blend;
            }
        }
    });

    return out;
}

} // namespace kinema
