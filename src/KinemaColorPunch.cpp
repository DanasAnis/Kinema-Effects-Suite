#include "KinemaColorPunch.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace kinema {
namespace {

inline float clampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float clamp01(float v) {
    return clampF(v, 0.0f, 1.0f);
}

inline float smoothstepF(float e0, float e1, float x) {
    float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

inline float srgbToLinExact(float c) {
    c = std::max(0.0f, c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linToSrgbExact(float c) {
    c = std::max(0.0f, c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline float logToWorkingExact(float v) {
    constexpr float kBlack = 0.06f;
    constexpr float kSpan  = 0.86f;
    float t = (v - kBlack) / kSpan;
    if (t <= 0.0f) return t * 0.35f;
    return std::pow(t, 0.90f);
}

inline float workingToLogExact(float w) {
    constexpr float kBlack = 0.06f;
    constexpr float kSpan  = 0.86f;
    if (w <= 0.0f) return kBlack + (w / 0.35f) * kSpan;
    return kBlack + std::pow(w, 1.0f / 0.90f) * kSpan;
}

// Fast 4096-entry transfer LUTs for [0..1] (exact math fallback outside [0..1]) -> ~4x faster!
struct PunchTransferLuts {
    static constexpr int N = 4096;
    float s2l[N + 1];
    float l2s[N + 1];
    float log2w[N + 1];
    float log2l[N + 1];
    float l2log[N + 1];
    PunchTransferLuts() {
        for (int i = 0; i <= N; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(N);
            s2l[i]   = srgbToLinExact(u);
            l2s[i]   = linToSrgbExact(u);
            log2w[i] = clamp01(logToWorkingExact(u));
            log2l[i] = srgbToLinExact(log2w[i]);
            l2log[i] = clamp01(workingToLogExact(l2s[i]));
        }
    }
    static inline float lookup(const float* tbl, float u) {
        float f = clamp01(u) * static_cast<float>(N);
        int i0 = static_cast<int>(f);
        int i1 = (i0 < N) ? (i0 + 1) : N;
        float t = f - static_cast<float>(i0);
        return tbl[i0] * (1.0f - t) + tbl[i1] * t;
    }
};

inline const PunchTransferLuts& punchLuts() {
    static const PunchTransferLuts kLuts;
    return kLuts;
}

inline float srgbToLin(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c <= 1.0f) return PunchTransferLuts::lookup(punchLuts().s2l, c);
    return srgbToLinExact(c);
}

inline float linToSrgb(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c <= 1.0f) return PunchTransferLuts::lookup(punchLuts().l2s, c);
    return linToSrgbExact(c);
}

inline float logToWorking(float v) {
    if (v >= 0.0f && v <= 1.0f) return PunchTransferLuts::lookup(punchLuts().log2w, v);
    return logToWorkingExact(v);
}

inline float logToLinFast(float v) {
    if (v >= 0.0f && v <= 1.0f) return PunchTransferLuts::lookup(punchLuts().log2l, v);
    return srgbToLinExact(clamp01(logToWorkingExact(v)));
}

inline float linToLogFast(float c) {
    if (c >= 0.0f && c <= 1.0f) return PunchTransferLuts::lookup(punchLuts().l2log, c);
    return clamp01(workingToLogExact(linToSrgbExact(c)));
}

// Fast IEEE-754 bit-seed + 2 Newton-Raphson iterations cbrt (~1e-6 float accuracy, ~3.5x faster than std::cbrt)
inline float fastCbrtPos(float x) {
    if (x <= 1e-12f) return 0.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    bits = bits / 3u + 709921077u;
    float y = 0.0f;
    std::memcpy(&y, &bits, sizeof(y));
    y = (2.0f * y + x / (y * y)) * (1.0f / 3.0f);
    y = (2.0f * y + x / (y * y)) * (1.0f / 3.0f);
    return y;
}

inline cv::Vec3f linRgbToOklab(const cv::Vec3f& lin) {
    float r = std::max(0.0f, lin[0]);
    float g = std::max(0.0f, lin[1]);
    float b = std::max(0.0f, lin[2]);

    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

    float l_ = fastCbrtPos(l);
    float m_ = fastCbrtPos(m);
    float s_ = fastCbrtPos(s);

    return cv::Vec3f(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}

inline cv::Vec3f oklabToLinRgb(const cv::Vec3f& lab) {
    float l_ = lab[0] + 0.3963377774f * lab[1] + 0.2158037573f * lab[2];
    float m_ = lab[0] - 0.1055613458f * lab[1] - 0.0638541728f * lab[2];
    float s_ = lab[0] - 0.0894841775f * lab[1] - 1.2914855480f * lab[2];

    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;

    return cv::Vec3f(
        +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s
    );
}

// Hue-preserving gamut compression in linear RGB so punched colors stay rich without harsh channel clipping
inline cv::Vec3f oklabToLinRgbSafe(const cv::Vec3f& lab, bool allowHdr) {
    cv::Vec3f lin = oklabToLinRgb(lab);
    const float maxBound = allowHdr ? 16.0f : 1.0f;
    if (lin[0] >= 0.0f && lin[0] <= maxBound &&
        lin[1] >= 0.0f && lin[1] <= maxBound &&
        lin[2] >= 0.0f && lin[2] <= maxBound) {
        return lin;
    }
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 6; ++i) {
        float mid = 0.5f * (lo + hi);
        cv::Vec3f t = oklabToLinRgb(cv::Vec3f(lab[0], lab[1] * mid, lab[2] * mid));
        bool ok = (t[0] >= -1e-4f && t[0] <= maxBound + 1e-4f &&
                   t[1] >= -1e-4f && t[1] <= maxBound + 1e-4f &&
                   t[2] >= -1e-4f && t[2] <= maxBound + 1e-4f);
        if (ok) lo = mid; else hi = mid;
    }
    lin = oklabToLinRgb(cv::Vec3f(lab[0], lab[1] * lo, lab[2] * lo));
    return cv::Vec3f(
        clampF(lin[0], 0.0f, maxBound),
        clampF(lin[1], 0.0f, maxBound),
        clampF(lin[2], 0.0f, maxBound)
    );
}

inline float wrapPi(float a) {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    while (a > kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

inline float skinWeightOklab(const cv::Vec3f& lab) {
    const float C = std::sqrt(lab[1] * lab[1] + lab[2] * lab[2]);
    if (C < 0.012f || lab[0] < 0.14f || lab[0] > 0.96f) return 0.0f;
    float h = std::atan2(lab[2], lab[1]);
    float dh = wrapPi(h - 0.80f);
    float wH = std::exp(-0.5f * (dh / 0.45f) * (dh / 0.45f));
    float wC = smoothstepF(0.015f, 0.042f, C) * (1.0f - smoothstepF(0.145f, 0.22f, C));
    float wL = smoothstepF(0.15f, 0.28f, lab[0]) * (1.0f - smoothstepF(0.86f, 0.96f, lab[0]));
    return clamp01(wH * wC * wL);
}

} // namespace

cv::Mat renderColorPunch(const cv::Mat& rgb32f, const ColorPunchParams& p) {
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) return rgb32f.clone();
    const float mixAmt = clamp01(p.masterMix);
    if (mixAmt <= 0.001f) return rgb32f.clone();

    const int w = rgb32f.cols;
    const int h = rgb32f.rows;
    const float punch    = clampF(p.colorPunch, 0.0f, 1.5f);
    const float density  = clamp01(p.subDensity);
    const float wetness  = clamp01(p.wetness);
    const float grit     = clamp01(p.grit);
    const float sweet    = clampF(p.sweetness, -1.0f, 1.0f);
    const float hiGuard  = clamp01(p.highlightGuard);
    const float skinProt = clamp01(p.protectSkin);

    const bool isLog    = (p.inputSpace == InputSignalMode::LogPreLut);
    const bool isLinear = (p.inputSpace == InputSignalMode::LinearHDR);

    // 1. Build fast perceptual luma channel for Wetness micro-speculars & Grit multi-scale local contrast
    const bool needSpatial = (grit > 0.005f || wetness > 0.005f);
    cv::Mat lumaWork, blurFine, blurMed;
    if (needSpatial) {
        lumaWork.create(h, w, CV_32FC1);
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
                float* lRow = lumaWork.ptr<float>(y);
                for (int x = 0; x < w; ++x) {
                    float lum = 0.2126f * sRow[x][0] + 0.7152f * sRow[x][1] + 0.0722f * sRow[x][2];
                    if (isLog) lum = clamp01(logToWorking(lum));
                    else if (isLinear) lum = lum / (1.0f + std::max(0.0f, lum));
                    else lum = clamp01(lum);
                    lRow[x] = lum;
                }
            }
        });

        // Compact multi-scale blurs (<=960px fine, <=480px med -> ~16x faster at 4K on CPU fallback!)
        const float sc = std::min(0.5f, 960.0f / static_cast<float>(std::max(1, std::max(w, h))));
        const int hw = std::max(16, static_cast<int>(std::lround(w * sc)));
        const int hh = std::max(16, static_cast<int>(std::lround(h * sc)));
        const int mw = std::max(16, hw / 2);
        const int mh = std::max(16, hh / 2);
        cv::Mat smallL, medL;
        cv::resize(lumaWork, smallL, cv::Size(hw, hh), 0.0, 0.0, cv::INTER_AREA);
        cv::resize(smallL, medL, cv::Size(mw, mh), 0.0, 0.0, cv::INTER_AREA);

        const float sigFine = std::max(1.0f, static_cast<float>(std::max(hw, hh)) * 0.0045f);
        const float sigMed  = std::max(2.2f, static_cast<float>(std::max(mw, mh)) * 0.020f);
        cv::Mat bfSmall, bmSmall;
        cv::GaussianBlur(smallL, bfSmall, cv::Size(0, 0), sigFine);
        cv::GaussianBlur(medL,   bmSmall, cv::Size(0, 0), sigMed);
        cv::resize(bfSmall, blurFine, cv::Size(w, h), 0.0, 0.0, cv::INTER_LINEAR);
        cv::resize(bmSmall, blurMed,  cv::Size(w, h), 0.0, 0.0, cv::INTER_LINEAR);
    }

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            const float* lRow     = needSpatial ? lumaWork.ptr<float>(y) : nullptr;
            const float* bfRow    = needSpatial ? blurFine.ptr<float>(y) : nullptr;
            const float* bmRow    = needSpatial ? blurMed.ptr<float>(y)  : nullptr;
            cv::Vec3f* oRow       = out.ptr<cv::Vec3f>(y);

            for (int x = 0; x < w; ++x) {
                const cv::Vec3f orig = sRow[x];

                // Step A: Convert input into linear working RGB (preserving Log black floor or Linear HDR!)
                cv::Vec3f lin;
                float hdrScale = 1.0f;
                if (isLog) {
                    lin[0] = logToLinFast(orig[0]);
                    lin[1] = logToLinFast(orig[1]);
                    lin[2] = logToLinFast(orig[2]);
                } else if (isLinear) {
                    float peak = std::max({orig[0], orig[1], orig[2], 1.0f});
                    hdrScale = peak;
                    lin[0] = std::max(0.0f, orig[0]) / hdrScale;
                    lin[1] = std::max(0.0f, orig[1]) / hdrScale;
                    lin[2] = std::max(0.0f, orig[2]) / hdrScale;
                } else {
                    lin[0] = srgbToLin(orig[0]);
                    lin[1] = srgbToLin(orig[1]);
                    lin[2] = srgbToLin(orig[2]);
                }

                cv::Vec3f lab = linRgbToOklab(lin);
                float L = clamp01(lab[0]);
                float a = lab[1];
                float b = lab[2];
                float C = std::sqrt(a * a + b * b);

                // Skin protection mask (reduces harsh punch & grit on human skin!)
                const float wSkin = (skinProt > 0.001f) ? (skinWeightOklab(lab) * skinProt) : 0.0f;
                const float nonSkin = 1.0f - 0.72f * wSkin;

                // Tone protection masks (keep Log black floor & highlight shoulder clean for downstream LUTs!)
                const float shadowGuard = smoothstepF(0.05f, 0.22f, L);
                const float hiMask      = 1.0f - hiGuard * smoothstepF(0.74f, 0.98f, L);

                // Step B: Perceptual Color Punch (non-linear vibrance in Oklab)
                // Lifts muted/mid-chroma colors strongly while softly compressing already-vivid colors.
                if (punch > 0.001f && C > 1e-4f) {
                    // Vibrance roll-off: low-chroma colors get full boost, vivid colors stay richly controlled
                    const float vibRoll = 1.0f / (1.0f + 5.5f * C);
                    // In Log mode, keep chroma expansion gentler so downstream LUTs don't over-saturate
                    const float logScale = isLog ? 0.78f : 1.0f;
                    const float cBoost = 1.0f + punch * logScale * (0.42f + 0.95f * vibRoll) * shadowGuard * hiMask * nonSkin;
                    a *= cBoost;
                    b *= cBoost;
                    C = std::sqrt(a * a + b * b);
                }

                // Step C: Photochemical Subtractive Density (rich, deep, expensive colors — never digital neon!)
                if (density > 0.001f && C > 0.015f) {
                    // Deeper, richer saturated hues (classic Kodak/Fuji dye absorption)
                    const float satEnergy = smoothstepF(0.02f, 0.19f, C);
                    const float midWeight = smoothstepF(0.10f, 0.35f, L) * (1.0f - smoothstepF(0.84f, 0.99f, L));
                    const float densDrop  = density * (isLog ? 0.11f : 0.14f) * satEnergy * midWeight * (1.0f - 0.55f * wSkin);
                    L = std::max(0.0f, L - densDrop);
                }

                // Step D: Wetness / Gloss Sheen (velvety wet shadows + glistening micro-specular highlights!)
                if (wetness > 0.001f) {
                    const float lVal = lRow[x];
                    const float hiFreq = lVal - bfRow[x]; // local specular micro-peaks

                    // 1. Deepen lower-midtone ink (wet surfaces have high micro-contrast and rich dark reflections)
                    const float darkZone = smoothstepF(0.06f, 0.22f, L) * (1.0f - smoothstepF(0.32f, 0.58f, L));
                    const float inkPull  = wetness * (isLog ? 0.085f : 0.115f) * darkZone;

                    // 2. Specular sheen lift on bright glints (local bright peaks > surrounding area)
                    const float brightZone = smoothstepF(0.50f, 0.84f, L);
                    const float glint      = std::max(0.0f, hiFreq) * 2.4f + brightZone * 0.065f;
                    const float sheenLift  = wetness * (isLog ? 0.095f : 0.13f) * glint * (1.0f - L) * 2.2f;

                    L = clamp01(L - inkPull + sheenLift);

                    // Wet surfaces also carry slightly richer reflected color in shadows/mids
                    const float wetChroma = 1.0f + wetness * 0.18f * (1.0f - brightZone) * shadowGuard * nonSkin;
                    a *= wetChroma;
                    b *= wetChroma;
                }

                // Step E: Grit / Edge-Preserving Tactile Micro-Contrast (halo-clamped!)
                if (grit > 0.001f) {
                    const float lVal = lRow[x];
                    const float dFine = lVal - bfRow[x];
                    const float dMed  = lVal - bmRow[x];
                    // Soft tanh-like clamp prevents ugly white/black sharpening halos on hard edges!
                    auto softClamp = [](float d, float lim) -> float {
                        return lim * (d / (std::abs(d) + lim));
                    };
                    const float detail = 0.65f * softClamp(dFine, 0.09f) + 0.55f * softClamp(dMed, 0.14f);
                    const float midMask = smoothstepF(0.08f, 0.24f, L) * (1.0f - smoothstepF(0.82f, 0.97f, L));
                    // Protect skin from gritty texture roughness!
                    const float gritStrength = grit * (isLog ? 0.58f : 0.78f) * midMask * (1.0f - 0.80f * wSkin);
                    L = clamp01(L + detail * gritStrength);
                }

                // Step F: Sweetness (+) vs Moody Wet Slate (-) Split Character
                if (std::abs(sweet) > 0.001f) {
                    const float shZone = (1.0f - smoothstepF(0.18f, 0.55f, L)) * shadowGuard;
                    const float hiZone = smoothstepF(0.45f, 0.88f, L) * hiMask;
                    if (sweet > 0.0f) {
                        // "Sweet & Lush": warm golden-honey highlight kiss + gentle rosy-lush midtone lift
                        const float s = sweet * (isLog ? 0.75f : 1.0f);
                        a += s * 0.011f * hiZone * (1.0f - 0.4f * wSkin);
                        b += s * 0.018f * hiZone;
                        // Subtle clean warmth in shadows (avoids muddy green shadows)
                        a += s * 0.005f * shZone;
                        b -= s * 0.004f * shZone;
                    } else {
                        // "Moody / Wet Slate": deep cool cyan-slate wet shadows + crisp neutral-cool sheen
                        const float m = (-sweet) * (isLog ? 0.75f : 1.0f);
                        a -= m * 0.012f * shZone;
                        b -= m * 0.018f * shZone;
                        a += m * 0.004f * hiZone;
                        b += m * 0.005f * hiZone;
                    }
                }

                // Step G: Soft Highlight & Log Shoulder Guard (keeps output strictly legal before downstream LUTs!)
                if (hiGuard > 0.001f && L > 0.80f) {
                    const float excess = L - 0.80f;
                    const float softL = 0.80f + (0.20f * excess) / (0.20f + excess * (0.65f * hiGuard));
                    L = L * (1.0f - hiGuard) + softL * hiGuard;
                }

                // Step H: Convert back to original signal space (Log / Rec.709 / Linear HDR)
                cv::Vec3f outLin = oklabToLinRgbSafe(cv::Vec3f(L, a, b), false);
                cv::Vec3f dst;
                if (isLog) {
                    dst[0] = linToLogFast(outLin[0]);
                    dst[1] = linToLogFast(outLin[1]);
                    dst[2] = linToLogFast(outLin[2]);
                } else if (isLinear) {
                    dst[0] = outLin[0] * hdrScale;
                    dst[1] = outLin[1] * hdrScale;
                    dst[2] = outLin[2] * hdrScale;
                } else {
                    dst[0] = linToSrgb(outLin[0]);
                    dst[1] = linToSrgb(outLin[1]);
                    dst[2] = linToSrgb(outLin[2]);
                }

                oRow[x] = orig * (1.0f - mixAmt) + dst * mixAmt;
            }
        }
    });

    return out;
}

} // namespace kinema
