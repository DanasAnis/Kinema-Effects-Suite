#include "KinemaColorChecker.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace kinema {
namespace {

inline float clampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
inline float clamp01(float v) { return clampF(v, 0.0f, 1.0f); }

// ============================================================================
// Standard Cinema Transfer Functions (EOTF / OETF) & Primary Matrices
// ============================================================================

inline float srgbToLinExact(float c) {
    if (c <= 0.0f) return 0.0f;
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
inline float linToSrgbExact(float c) {
    if (c <= 0.0f) return 0.0f;
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}
inline float hlgToLinExact(float e) {
    constexpr float a = 0.17883277f;
    constexpr float b = 0.28466892f;
    constexpr float c = 0.55991073f;
    e = std::max(0.0f, e);
    if (e <= 0.5f) return (e * e) / 3.0f;
    return (std::exp((e - c) / a) + b) / 12.0f;
}
inline float slog3ToLinExact(float y) {
    if (y >= 171.2102946929f / 1023.0f) {
        return std::pow(10.0f, ((y * 1023.0f - 420.0f) / 261.5f)) * (0.18f + 0.01f) - 0.01f;
    }
    return (y * 1023.0f - 95.0f) * 0.01125000f / (171.2102946929f - 95.0f);
}
inline float clog2ToLinExact(float y) {
    constexpr float cut = 0.092864125f;
    if (y >= cut) {
        return (std::pow(10.0f, (y - cut) / 0.24136077f) - 1.0f) / 87.099375f;
    }
    return -(std::pow(10.0f, (cut - y) / 0.24136077f) - 1.0f) / 87.099375f;
}
inline float vlogToLinExact(float y) {
    constexpr float cut2 = 0.181f;
    constexpr float b = 0.00873f;
    constexpr float c = 0.241514f;
    constexpr float d = 0.598206f;
    if (y < cut2) return (y - 0.125f) / 5.6f;
    return std::pow(10.0f, (y - d) / c) - b;
}
inline float flog2ToLinExact(float y) {
    constexpr float a = 5.555556f, b = 0.064829f, c = 0.245281f, d = 0.384316f;
    constexpr float e = 8.799461f, f = 0.092864f, cut2 = 0.100686685370811f;
    if (y >= cut2) return (std::pow(10.0f, (y - d) / c) - b) / a;
    return (y - f) / e;
}

// Fast 4096-entry 1D EOTF/OETF LUTs over [0..1] (exact math fallback outside [0..1])
struct CheckerTransferLuts {
    static constexpr int N = 4096;
    float srgb2lin[N + 1];
    float lin2srgb[N + 1];
    float hlg2lin[N + 1];
    float slog32lin[N + 1];
    float clog22lin[N + 1];
    float vlog2lin[N + 1];
    float flog22lin[N + 1];
    CheckerTransferLuts() {
        for (int i = 0; i <= N; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(N);
            srgb2lin[i]  = srgbToLinExact(u);
            lin2srgb[i]  = linToSrgbExact(u);
            hlg2lin[i]   = hlgToLinExact(u);
            slog32lin[i] = slog3ToLinExact(u);
            clog22lin[i] = clog2ToLinExact(u);
            vlog2lin[i]  = vlogToLinExact(u);
            flog22lin[i] = flog2ToLinExact(u);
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

inline const CheckerTransferLuts& checkerLuts() {
    static const CheckerTransferLuts kLuts;
    return kLuts;
}

inline float srgbToLin(float c) {
    if (c <= 0.0f) return 0.0f;
    return (c <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().srgb2lin, c) : srgbToLinExact(c);
}
inline float linToSrgb(float c) {
    if (c <= 0.0f) return 0.0f;
    return (c <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().lin2srgb, c) : linToSrgbExact(c);
}

// HLG (ARIB STD-B67 / ITU-R BT.2100) scene-referred [0..1] <-> display signal [0..1]
inline float hlgToLin(float e) {
    if (e <= 0.0f) return 0.0f;
    return (e <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().hlg2lin, e) : hlgToLinExact(e);
}
inline float linToHlg(float l) {
    constexpr float a = 0.17883277f;
    constexpr float b = 0.28466892f;
    constexpr float c = 0.55991073f;
    l = std::max(0.0f, l);
    if (l <= 1.0f / 12.0f) return std::sqrt(3.0f * l);
    return a * std::log(12.0f * l - b) + c;
}

// Sony S-Log3 exact EOTF / OETF (scene linear reflection where 18% grey = 0.18 -> ~0.410)
inline float slog3ToLin(float y) {
    return (y >= 0.0f && y <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().slog32lin, y) : slog3ToLinExact(y);
}
inline float linToSlog3(float x) {
    if (x >= 0.01125000f) {
        return (420.0f + std::log10((x + 0.01f) / (0.18f + 0.01f)) * 261.5f) / 1023.0f;
    }
    return (x * (171.2102946929f - 95.0f) / 0.01125000f + 95.0f) / 1023.0f;
}

// Canon C-Log2 exact EOTF / OETF
inline float clog2ToLin(float y) {
    return (y >= 0.0f && y <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().clog22lin, y) : clog2ToLinExact(y);
}
inline float linToClog2(float x) {
    constexpr float cut = 0.092864125f;
    if (x >= 0.0f) {
        return 0.24136077f * std::log10(87.099375f * x + 1.0f) + cut;
    }
    return -0.24136077f * std::log10(-87.099375f * x + 1.0f) + cut;
}

// Panasonic V-Log exact EOTF / OETF
inline float vlogToLin(float y) {
    return (y >= 0.0f && y <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().vlog2lin, y) : vlogToLinExact(y);
}
inline float linToVlog(float x) {
    constexpr float cut1 = 0.01f;
    constexpr float b = 0.00873f;
    constexpr float c = 0.241514f;
    constexpr float d = 0.598206f;
    if (x < cut1) return 5.6f * x + 0.125f;
    return c * std::log10(x + b) + d;
}

// Fujifilm F-Log2 exact EOTF / OETF
inline float flog2ToLin(float y) {
    return (y >= 0.0f && y <= 1.0f) ? CheckerTransferLuts::lookup(checkerLuts().flog22lin, y) : flog2ToLinExact(y);
}
inline float linToFlog2(float x) {
    constexpr float a = 5.555556f, b = 0.064829f, c = 0.245281f, d = 0.384316f;
    constexpr float e = 8.799461f, f = 0.092864f, cut1 = 0.000889f;
    if (x >= cut1) return c * std::log10(a * x + b) + d;
    return e * x + f;
}

// 3x3 Gamut conversion matrices (D65)
inline cv::Vec3f mul3x3(const float M[3][3], const cv::Vec3f& v) {
    return cv::Vec3f(
        M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
        M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
        M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2]
    );
}

// Linear Rec.2020 -> Linear Rec.709 (exact ITU-R BT.2020 / BT.709 D65)
constexpr float kRec2020To709[3][3] = {
    { 1.6604910f, -0.5876411f, -0.0728499f},
    {-0.1245505f,  1.1328999f, -0.0083494f},
    {-0.0181508f, -0.1005789f,  1.1187297f}
};
// Linear Rec.709 -> Linear Rec.2020
constexpr float kRec709To2020[3][3] = {
    {0.6274039f, 0.3292830f, 0.0433131f},
    {0.0690973f, 0.9195404f, 0.0113623f},
    {0.0163914f, 0.0880133f, 0.8955953f}
};

// Piecewise-linear monotonic curve evaluation (for UniversalLog auto-fit)
inline float evalCurveFwd(float x, const std::array<float, 6>& cx, const std::array<float, 6>& cy) {
    if (x <= cx[0]) {
        float slope = (cy[1] - cy[0]) / std::max(1e-4f, cx[1] - cx[0]);
        return std::max(0.0f, cy[0] + (x - cx[0]) * slope * 0.5f);
    }
    if (x >= cx[5]) {
        float slope = (cy[5] - cy[4]) / std::max(1e-4f, cx[5] - cx[4]);
        return cy[5] + (x - cx[5]) * slope;
    }
    for (int i = 0; i < 5; ++i) {
        if (x <= cx[i + 1]) {
            float t = (x - cx[i]) / std::max(1e-5f, cx[i + 1] - cx[i]);
            return cy[i] * (1.0f - t) + cy[i + 1] * t;
        }
    }
    return cy[5];
}

inline float evalCurveInv(float y, const std::array<float, 6>& cx, const std::array<float, 6>& cy) {
    if (y <= cy[0]) {
        float slope = (cx[1] - cx[0]) / std::max(1e-4f, cy[1] - cy[0]);
        return clamp01(cx[0] + (y - cy[0]) * slope * 0.5f);
    }
    if (y >= cy[5]) {
        float slope = (cx[5] - cx[4]) / std::max(1e-4f, cy[5] - cy[4]);
        return clamp01(cx[5] + (y - cy[5]) * slope);
    }
    for (int i = 0; i < 5; ++i) {
        if (y <= cy[i + 1]) {
            float t = (y - cy[i]) / std::max(1e-5f, cy[i + 1] - cy[i]);
            return clamp01(cx[i] * (1.0f - t) + cx[i + 1] * t);
        }
    }
    return cx[5];
}

// Decode a pixel from `sourceSpace` -> linear working RGB (Rec.709 primaries for color calibration)
inline cv::Vec3f decodeToLinear709(const cv::Vec3f& c, CheckerSourceSpace sp,
                                   const ColorCheckerCalibration* cal = nullptr) {
    cv::Vec3f lin;
    switch (sp) {
        case CheckerSourceSpace::Rec709:
            return cv::Vec3f(srgbToLin(c[0]), srgbToLin(c[1]), srgbToLin(c[2]));
        case CheckerSourceSpace::Rec2020:
            lin = cv::Vec3f(srgbToLin(c[0]), srgbToLin(c[1]), srgbToLin(c[2]));
            return mul3x3(kRec2020To709, lin);
        case CheckerSourceSpace::HLG_Rec2020:
            lin = cv::Vec3f(hlgToLin(c[0]), hlgToLin(c[1]), hlgToLin(c[2]));
            return mul3x3(kRec2020To709, lin);
        case CheckerSourceSpace::Linear_Rec709:
            return cv::Vec3f(std::max(0.0f, c[0]), std::max(0.0f, c[1]), std::max(0.0f, c[2]));
        case CheckerSourceSpace::Linear_Rec2020:
            return mul3x3(kRec2020To709, cv::Vec3f(std::max(0.0f, c[0]), std::max(0.0f, c[1]), std::max(0.0f, c[2])));
        case CheckerSourceSpace::SLog3_SGamut3:
            return cv::Vec3f(std::max(0.0f, slog3ToLin(c[0])), std::max(0.0f, slog3ToLin(c[1])), std::max(0.0f, slog3ToLin(c[2])));
        case CheckerSourceSpace::CLog2_Cinema:
            return cv::Vec3f(std::max(0.0f, clog2ToLin(c[0])), std::max(0.0f, clog2ToLin(c[1])), std::max(0.0f, clog2ToLin(c[2])));
        case CheckerSourceSpace::VLog_VGamut:
            return cv::Vec3f(std::max(0.0f, vlogToLin(c[0])), std::max(0.0f, vlogToLin(c[1])), std::max(0.0f, vlogToLin(c[2])));
        case CheckerSourceSpace::FLog2_FGamut:
            return cv::Vec3f(std::max(0.0f, flog2ToLin(c[0])), std::max(0.0f, flog2ToLin(c[1])), std::max(0.0f, flog2ToLin(c[2])));
        case CheckerSourceSpace::UniversalLog:
            if (cal && cal->useAutoToneCurve) {
                return cv::Vec3f(evalCurveFwd(c[0], cal->curveX, cal->curveY),
                                 evalCurveFwd(c[1], cal->curveX, cal->curveY),
                                 evalCurveFwd(c[2], cal->curveX, cal->curveY));
            }
            return cv::Vec3f(std::max(0.0f, slog3ToLin(c[0])), std::max(0.0f, slog3ToLin(c[1])), std::max(0.0f, slog3ToLin(c[2])));
    }
    return c;
}

// Soft filmic shoulder rolloff in linear [0..inf] -> [0..1] for SDR delivery targets
inline float softShoulderLin(float v, float guard) {
    if (v <= 0.0f) return 0.0f;
    if (guard <= 0.001f) return clamp01(v);
    const float knee = 0.78f;
    if (v <= knee) return v;
    float ex = v - knee;
    float head = 1.0f - knee;
    float rolled = knee + (head * ex) / (head + ex * (0.85f + 0.55f * guard));
    return clamp01(v * (1.0f - guard) + rolled * guard);
}

// Encode linear Rec.709 calibrated RGB into target delivery space
inline cv::Vec3f encodeFromLinear709(const cv::Vec3f& lin709,
                                     CheckerTargetSpace target,
                                     CheckerSourceSpace source,
                                     float hiRoll,
                                     const ColorCheckerCalibration* cal = nullptr) {
    if (target == CheckerTargetSpace::Linear_Rec709) {
        return cv::Vec3f(std::max(0.0f, lin709[0]), std::max(0.0f, lin709[1]), std::max(0.0f, lin709[2]));
    }
    if (target == CheckerTargetSpace::Rec709) {
        return cv::Vec3f(
            linToSrgb(softShoulderLin(lin709[0], hiRoll)),
            linToSrgb(softShoulderLin(lin709[1], hiRoll)),
            linToSrgb(softShoulderLin(lin709[2], hiRoll))
        );
    }
    if (target == CheckerTargetSpace::Rec2020) {
        cv::Vec3f l20 = mul3x3(kRec709To2020, lin709);
        return cv::Vec3f(
            linToSrgb(softShoulderLin(l20[0], hiRoll)),
            linToSrgb(softShoulderLin(l20[1], hiRoll)),
            linToSrgb(softShoulderLin(l20[2], hiRoll))
        );
    }
    if (target == CheckerTargetSpace::HLG_Rec2020) {
        cv::Vec3f l20 = mul3x3(kRec709To2020, lin709);
        // Normalize SDR white (1.0) cleanly around HLG reference white (~0.75 signal -> lin ~0.26; keep scene 1.0 -> 1.0)
        return cv::Vec3f(
            clamp01(linToHlg(std::max(0.0f, l20[0]))),
            clamp01(linToHlg(std::max(0.0f, l20[1]))),
            clamp01(linToHlg(std::max(0.0f, l20[2])))
        );
    }
    // KeepSourceLog: re-encode calibrated linear light cleanly back into the camera's original Log/Space (Pre-LUT!)
    switch (source) {
        case CheckerSourceSpace::SLog3_SGamut3:
            return cv::Vec3f(clamp01(linToSlog3(lin709[0])), clamp01(linToSlog3(lin709[1])), clamp01(linToSlog3(lin709[2])));
        case CheckerSourceSpace::CLog2_Cinema:
            return cv::Vec3f(clamp01(linToClog2(lin709[0])), clamp01(linToClog2(lin709[1])), clamp01(linToClog2(lin709[2])));
        case CheckerSourceSpace::VLog_VGamut:
            return cv::Vec3f(clamp01(linToVlog(lin709[0])), clamp01(linToVlog(lin709[1])), clamp01(linToVlog(lin709[2])));
        case CheckerSourceSpace::FLog2_FGamut:
            return cv::Vec3f(clamp01(linToFlog2(lin709[0])), clamp01(linToFlog2(lin709[1])), clamp01(linToFlog2(lin709[2])));
        case CheckerSourceSpace::UniversalLog:
            if (cal && cal->useAutoToneCurve) {
                return cv::Vec3f(evalCurveInv(lin709[0], cal->curveX, cal->curveY),
                                 evalCurveInv(lin709[1], cal->curveX, cal->curveY),
                                 evalCurveInv(lin709[2], cal->curveX, cal->curveY));
            }
            return cv::Vec3f(clamp01(linToSlog3(lin709[0])), clamp01(linToSlog3(lin709[1])), clamp01(linToSlog3(lin709[2])));
        case CheckerSourceSpace::HLG_Rec2020: {
            cv::Vec3f l20 = mul3x3(kRec709To2020, lin709);
            return cv::Vec3f(clamp01(linToHlg(l20[0])), clamp01(linToHlg(l20[1])), clamp01(linToHlg(l20[2])));
        }
        case CheckerSourceSpace::Rec2020: {
            cv::Vec3f l20 = mul3x3(kRec709To2020, lin709);
            return cv::Vec3f(linToSrgb(softShoulderLin(l20[0], hiRoll)),
                             linToSrgb(softShoulderLin(l20[1], hiRoll)),
                             linToSrgb(softShoulderLin(l20[2], hiRoll)));
        }
        case CheckerSourceSpace::Linear_Rec2020:
            return mul3x3(kRec709To2020, lin709);
        case CheckerSourceSpace::Linear_Rec709:
            return lin709;
        case CheckerSourceSpace::Rec709:
        default:
            return cv::Vec3f(linToSrgb(softShoulderLin(lin709[0], hiRoll)),
                             linToSrgb(softShoulderLin(lin709[1], hiRoll)),
                             linToSrgb(softShoulderLin(lin709[2], hiRoll)));
    }
}

// Perceptual Oklab Delta-E (scaled to ~CIELAB ΔE units so ΔE < 2.0 = studio match!)
inline cv::Vec3f linToOklab(const cv::Vec3f& lin) {
    float r = std::max(0.0f, lin[0]), g = std::max(0.0f, lin[1]), b = std::max(0.0f, lin[2]);
    float l = std::cbrt(std::max(0.0f, 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b));
    float m = std::cbrt(std::max(0.0f, 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b));
    float s = std::cbrt(std::max(0.0f, 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b));
    return cv::Vec3f(
        0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
        1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
        0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s
    );
}

inline float perceptualDeltaE(const cv::Vec3f& linA, const cv::Vec3f& linB) {
    cv::Vec3f a = linToOklab(linA);
    cv::Vec3f b = linToOklab(linB);
    float dL = a[0] - b[0];
    float da = a[1] - b[1];
    float db = a[2] - b[2];
    // Scale factor ~100 aligns Oklab Euclidean distance with classic CIELAB Delta-E magnitude
    return std::sqrt(dL * dL + 2.2f * (da * da + db * db)) * 100.0f;
}

inline cv::Vec3f evalMat3x6(const float M[3][6], const cv::Vec3f& x, bool isRootPoly) {
    float r = std::max(0.0f, x[0]);
    float g = std::max(0.0f, x[1]);
    float b = std::max(0.0f, x[2]);
    if (!isRootPoly) {
        return cv::Vec3f(
            M[0][0] * r + M[0][1] * g + M[0][2] * b,
            M[1][0] * r + M[1][1] * g + M[1][2] * b,
            M[2][0] * r + M[2][1] * g + M[2][2] * b
        );
    }
    float rg = std::sqrt(r * g);
    float gb = std::sqrt(g * b);
    float rb = std::sqrt(r * b);
    return cv::Vec3f(
        M[0][0] * r + M[0][1] * g + M[0][2] * b + M[0][3] * rg + M[0][4] * gb + M[0][5] * rb,
        M[1][0] * r + M[1][1] * g + M[1][2] * b + M[1][3] * rg + M[1][4] * gb + M[1][5] * rb,
        M[2][0] * r + M[2][1] * g + M[2][2] * b + M[2][3] * rg + M[2][4] * gb + M[2][5] * rb
    );
}

std::array<cv::Point2f, 4> rotateCorners(const std::array<cv::Point2f, 4>& c, int q) {
    int r = ((q % 4) + 4) % 4;
    std::array<cv::Point2f, 4> out;
    for (int i = 0; i < 4; ++i) out[i] = c[(i + r) % 4];
    return out;
}

} // namespace

// Official ColorChecker Classic 24-patch sRGB (D65) reference values (Calibrite / X-Rite / Macbeth standard)
const std::array<cv::Vec3f, 24>& getColorCheckerRefSrgb() {
    static const std::array<cv::Vec3f, 24> kSrgb = {{
        // Row 0: Natural / Skin / Sky / Foliage
        {115/255.f,  82/255.f,  68/255.f}, // 01 Dark Skin
        {194/255.f, 150/255.f, 130/255.f}, // 02 Light Skin
        { 98/255.f, 122/255.f, 157/255.f}, // 03 Blue Sky
        { 87/255.f, 108/255.f,  67/255.f}, // 04 Foliage
        {133/255.f, 128/255.f, 177/255.f}, // 05 Blue Flower
        {103/255.f, 189/255.f, 170/255.f}, // 06 Bluish Green
        // Row 1: Secondary & Saturated Chromatic
        {214/255.f, 126/255.f,  44/255.f}, // 07 Orange
        { 80/255.f,  91/255.f, 166/255.f}, // 08 Purplish Blue
        {193/255.f,  90/255.f,  99/255.f}, // 09 Moderate Red
        { 94/255.f,  60/255.f, 108/255.f}, // 10 Purple
        {157/255.f, 188/255.f,  64/255.f}, // 11 Yellow Green
        {224/255.f, 163/255.f,  46/255.f}, // 12 Orange Yellow
        // Row 2: Primaries (RGB / CMY)
        { 56/255.f,  61/255.f, 150/255.f}, // 13 Blue
        { 70/255.f, 148/255.f,  73/255.f}, // 14 Green
        {175/255.f,  54/255.f,  60/255.f}, // 15 Red
        {231/255.f, 199/255.f,  31/255.f}, // 16 Yellow
        {187/255.f,  86/255.f, 149/255.f}, // 17 Magenta
        {  8/255.f, 133/255.f, 161/255.f}, // 18 Cyan
        // Row 3: 6-step Neutral Grayscale Ramp (White -> Black)
        {243/255.f, 243/255.f, 242/255.f}, // 19 White 9.5 (.05 D)
        {200/255.f, 200/255.f, 200/255.f}, // 20 Neutral 8 (.23 D)
        {160/255.f, 160/255.f, 160/255.f}, // 21 Neutral 6.5 (.44 D)
        {122/255.f, 122/255.f, 121/255.f}, // 22 Neutral 5 (.70 D)
        { 85/255.f,  85/255.f,  85/255.f}, // 23 Neutral 3.5 (1.05 D)
        { 52/255.f,  52/255.f,  52/255.f}  // 24 Black 2 (1.50 D)
    }};
    return kSrgb;
}

const std::array<cv::Vec3f, 24>& getColorCheckerRefLinear709() {
    static const std::array<cv::Vec3f, 24> kLin = []() {
        std::array<cv::Vec3f, 24> out;
        const auto& s = getColorCheckerRefSrgb();
        for (int i = 0; i < 24; ++i) {
            out[i] = cv::Vec3f(srgbToLin(s[i][0]), srgbToLin(s[i][1]), srgbToLin(s[i][2]));
        }
        return out;
    }();
    return kLin;
}

std::array<cv::Vec3f, 24> sampleCheckerPatches(const cv::Mat& rgb32f,
                                               const std::array<cv::Point2f, 4>& cornersNorm,
                                               int rotationQuarterTurns) {
    std::array<cv::Vec3f, 24> out{};
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) return out;

    const float w = static_cast<float>(rgb32f.cols - 1);
    const float h = static_cast<float>(rgb32f.rows - 1);
    auto rotC = rotateCorners(cornersNorm, rotationQuarterTurns);

    std::vector<cv::Point2f> unitQuad = {
        {0.0f, 0.0f}, {6.0f, 0.0f}, {6.0f, 4.0f}, {0.0f, 4.0f}
    };
    std::vector<cv::Point2f> imgQuad = {
        {rotC[0].x * w, rotC[0].y * h},
        {rotC[1].x * w, rotC[1].y * h},
        {rotC[2].x * w, rotC[2].y * h},
        {rotC[3].x * w, rotC[3].y * h}
    };
    cv::Mat H = cv::getPerspectiveTransform(unitQuad, imgQuad);
    const double* hm = H.ptr<double>(0);

    std::vector<float> vr, vg, vb;
    vr.reserve(49); vg.reserve(49); vb.reserve(49);

    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 6; ++col) {
            vr.clear(); vg.clear(); vb.clear();
            // Sample 7x7 grid inside the central 44% of each patch (avoids black bezel & edge bleed)
            for (int sy = 0; sy < 7; ++sy) {
                double gy = static_cast<double>(row) + 0.28 + 0.44 * (static_cast<double>(sy) / 6.0);
                for (int sx = 0; sx < 7; ++sx) {
                    double gx = static_cast<double>(col) + 0.28 + 0.44 * (static_cast<double>(sx) / 6.0);
                    double den = hm[6] * gx + hm[7] * gy + hm[8];
                    if (std::abs(den) < 1e-8) continue;
                    int px = std::max(0, std::min(rgb32f.cols - 1, static_cast<int>(std::lround((hm[0] * gx + hm[1] * gy + hm[2]) / den))));
                    int py = std::max(0, std::min(rgb32f.rows - 1, static_cast<int>(std::lround((hm[3] * gx + hm[4] * gy + hm[5]) / den))));
                    const cv::Vec3f& pix = rgb32f.at<cv::Vec3f>(py, px);
                    vr.push_back(pix[0]);
                    vg.push_back(pix[1]);
                    vb.push_back(pix[2]);
                }
            }
            if (!vr.empty()) {
                // Trimmed mean (middle 50% around median) cleanly rejects specular dust/glare!
                auto trimmedMean = [](std::vector<float>& v) -> float {
                    std::sort(v.begin(), v.end());
                    size_t i0 = v.size() / 4;
                    size_t i1 = std::max(i0 + 1, (v.size() * 3) / 4);
                    double s = 0.0;
                    for (size_t i = i0; i < i1; ++i) s += v[i];
                    return static_cast<float>(s / static_cast<double>(i1 - i0));
                };
                out[row * 6 + col] = cv::Vec3f(trimmedMean(vr), trimmedMean(vg), trimmedMean(vb));
            }
        }
    }
    return out;
}

bool autoDetectColorChecker(const cv::Mat& rgb32f,
                            CheckerSourceSpace sourceSpace,
                            std::array<cv::Point2f, 4>& outCornersNorm) {
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) return false;

    // Work on ~640px proxy for fast contour & quad detection (<15ms)
    const int maxSide = std::max(rgb32f.cols, rgb32f.rows);
    const double scale = (maxSide > 640) ? (640.0 / static_cast<double>(maxSide)) : 1.0;
    cv::Mat small;
    if (scale < 0.99) {
        cv::resize(rgb32f, small, cv::Size(std::max(64, static_cast<int>(std::lround(rgb32f.cols * scale))),
                                           std::max(64, static_cast<int>(std::lround(rgb32f.rows * scale)))),
                   0.0, 0.0, cv::INTER_AREA);
    } else {
        small = rgb32f;
    }

    // Build contrast-stretched 8-bit grayscale for reliable quad extraction on flat Log footage too!
    cv::Mat grayF(small.rows, small.cols, CV_32FC1);
    for (int y = 0; y < small.rows; ++y) {
        const cv::Vec3f* r = small.ptr<cv::Vec3f>(y);
        float* g = grayF.ptr<float>(y);
        for (int x = 0; x < small.cols; ++x) g[x] = 0.2126f * r[x][0] + 0.7152f * r[x][1] + 0.0722f * r[x][2];
    }
    double mn = 0, mx = 1;
    cv::minMaxLoc(grayF, &mn, &mx);
    cv::Mat gray8;
    grayF.convertTo(gray8, CV_8UC1, 255.0 / std::max(0.05, mx - mn), -mn * 255.0 / std::max(0.05, mx - mn));

    cv::Mat blur8, edges;
    cv::GaussianBlur(gray8, blur8, cv::Size(5, 5), 1.2);
    cv::Canny(blur8, edges, 35, 110);
    cv::dilate(edges, edges, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    const double imgArea = static_cast<double>(small.cols * small.rows);
    double bestScore = -1e9;
    std::array<cv::Point2f, 4> bestQuad{};
    const auto& refLin = getColorCheckerRefLinear709();

    auto scoreCandidate = [&](const std::array<cv::Point2f, 4>& qNorm, std::array<cv::Point2f, 4>& bestOrientQuad) -> double {
        double bestOrient = -1e9;
        for (int rot = 0; rot < 4; ++rot) {
            auto rq = rotateCorners(qNorm, rot);
            auto patches = sampleCheckerPatches(small, rq, 0);
            // 1. Bottom row (18..23) must be strictly monotonically decreasing brightness (White -> Black)!
            float lums[6];
            float chromaNeutral = 0.0f;
            for (int i = 0; i < 6; ++i) {
                const cv::Vec3f& p = patches[18 + i];
                lums[i] = 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
                float avg = (p[0] + p[1] + p[2]) / 3.0f;
                chromaNeutral += (std::abs(p[0] - avg) + std::abs(p[1] - avg) + std::abs(p[2] - avg));
            }
            int monoOk = 0;
            for (int i = 0; i < 5; ++i) if (lums[i] > lums[i + 1] + 0.01f) ++monoOk;
            if (monoOk < 4 || (lums[0] - lums[5]) < 0.12f) continue;

            // 2. Check RGB primaries ordering in row 2: patch 12=Blue (B>R), 13=Green (G>R,B), 14=Red (R>G,B), 15=Yellow (R,G>B)
            float primScore = 0.0f;
            const cv::Vec3f& pBlue = patches[12];
            const cv::Vec3f& pGrn  = patches[13];
            const cv::Vec3f& pRed  = patches[14];
            const cv::Vec3f& pYel  = patches[15];
            if (pBlue[2] > pBlue[0] && pBlue[2] > pBlue[1]) primScore += 2.0f;
            if (pGrn[1]  > pGrn[0]  && pGrn[1]  > pGrn[2])  primScore += 2.0f;
            if (pRed[0]  > pRed[1]  && pRed[0]  > pRed[2])  primScore += 2.0f;
            if (pYel[0]  > pYel[2]  && pYel[1]  > pYel[2])  primScore += 2.0f;
            if (primScore < 5.0f) continue;

            // 3. Solve quick 3x3 calibration and measure residual fit error!
            ColorCheckerCalibration cal = solveColorChecker(patches, sourceSpace, CheckerTargetSpace::Rec709,
                                                            CheckerSolveMode::Matrix3x3, 0.25f);
            if (!cal.valid) continue;
            double sc = 30.0 - cal.deltaEAfter - chromaNeutral * 3.0 + primScore * 1.5 + monoOk;
            if (sc > bestOrient) {
                bestOrient = sc;
                bestOrientQuad = rq;
            }
        }
        return bestOrient;
    };

    for (const auto& c : contours) {
        double area = cv::contourArea(c);
        if (area < imgArea * 0.015 || area > imgArea * 0.92) continue;
        std::vector<cv::Point> approx;
        cv::approxPolyDP(c, approx, cv::arcLength(c, true) * 0.025, true);
        if (approx.size() != 4 || !cv::isContourConvex(approx)) continue;

        // Sort 4 corners into TL, TR, BR, BL order
        std::array<cv::Point2f, 4> pts;
        for (int i = 0; i < 4; ++i) pts[i] = cv::Point2f(static_cast<float>(approx[i].x), static_cast<float>(approx[i].y));
        cv::Point2f center(0, 0);
        for (const auto& pt : pts) center += pt * 0.25f;
        std::sort(pts.begin(), pts.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
            return std::atan2(a.y - center.y, a.x - center.x) < std::atan2(b.y - center.y, b.x - center.x);
        });

        // Check aspect ratio roughly compatible with 6:4 ColorChecker (1.15 .. 2.15 or inverse)
        float e0 = static_cast<float>(cv::norm(pts[1] - pts[0]));
        float e1 = static_cast<float>(cv::norm(pts[2] - pts[1]));
        float asp = std::max(e0, e1) / std::max(1.0f, std::min(e0, e1));
        if (asp < 1.10f || asp > 2.25f) continue;

        // Inset slightly by 5% to step inside the outer black plastic frame of the ColorChecker card!
        std::array<cv::Point2f, 4> qNorm;
        for (int i = 0; i < 4; ++i) {
            cv::Point2f pIn = pts[i] + (center - pts[i]) * 0.06f;
            qNorm[i] = cv::Point2f(pIn.x / std::max(1, small.cols - 1), pIn.y / std::max(1, small.rows - 1));
        }

        std::array<cv::Point2f, 4> orientedQuad;
        double sc = scoreCandidate(qNorm, orientedQuad);
        if (sc > bestScore) {
            bestScore = sc;
            bestQuad = orientedQuad;
        }
    }

    (void)refLin;
    if (bestScore > 12.0) {
        outCornersNorm = bestQuad;
        return true;
    }
    return false;
}

ColorCheckerCalibration solveColorChecker(const std::array<cv::Vec3f, 24>& sampledRaw,
                                          CheckerSourceSpace sourceSpace,
                                          CheckerTargetSpace targetSpace,
                                          CheckerSolveMode solveMode,
                                          float regularization) {
    ColorCheckerCalibration cal;
    cal.sourceSpace = sourceSpace;
    cal.targetSpace = targetSpace;
    cal.solveMode   = solveMode;

    const auto& refLin = getColorCheckerRefLinear709();
    const auto& refSrgb = getColorCheckerRefSrgb();

    // 1. If UniversalLog mode: fit monotone 6-point neutral curve from patches 23 (Black) .. 18 (White)
    if (sourceSpace == CheckerSourceSpace::UniversalLog) {
        cal.useAutoToneCurve = true;
        // Order: idx 0 = Black (patch 23), ..., idx 5 = White (patch 18)
        for (int k = 0; k < 6; ++k) {
            const int pIdx = 23 - k;
            const cv::Vec3f& s = sampledRaw[pIdx];
            float lumRaw = (s[0] + s[1] + s[2]) / 3.0f;
            cal.curveX[k] = lumRaw;
            const cv::Vec3f& r = refLin[pIdx];
            cal.curveY[k] = (r[0] + r[1] + r[2]) / 3.0f;
        }
        // Enforce strict monotonicity on curveX so inversion is always well-conditioned
        for (int k = 1; k < 6; ++k) {
            if (cal.curveX[k] <= cal.curveX[k - 1] + 0.005f) {
                cal.curveX[k] = cal.curveX[k - 1] + 0.005f;
            }
        }
    }

    // 2. Decode all 24 patches into linear Rec.709 light
    std::array<cv::Vec3f, 24> srcLin;
    for (int i = 0; i < 24; ++i) {
        srcLin[i] = decodeToLinear709(sampledRaw[i], sourceSpace, &cal);
        cal.measuredDisplay[i] = cv::Vec3f(linToSrgb(clamp01(srcLin[i][0])),
                                           linToSrgb(clamp01(srcLin[i][1])),
                                           linToSrgb(clamp01(srcLin[i][2])));
    }

    // Measure Delta-E before calibration
    float deBeforeSum = 0.0f;
    for (int i = 0; i < 24; ++i) {
        deBeforeSum += perceptualDeltaE(srcLin[i], refLin[i]);
    }
    cal.deltaEBefore = deBeforeSum / 24.0f;

    // 3. Solve exact White Balance + Exposure from middle 4 neutral patches (N8=19, N6.5=20, N5=21, N3.5=22)
    double sumR = 0.0, sumG = 0.0, sumB = 0.0, sumRef = 0.0;
    for (int i = 19; i <= 22; ++i) {
        sumR   += std::max(1e-4f, srcLin[i][0]);
        sumG   += std::max(1e-4f, srcLin[i][1]);
        sumB   += std::max(1e-4f, srcLin[i][2]);
        sumRef += (refLin[i][0] + refLin[i][1] + refLin[i][2]) / 3.0;
    }
    double avgC = (sumR + sumG + sumB) / 3.0;
    cal.wbGain[0] = clampF(static_cast<float>(avgC / std::max(1e-5, sumR)), 0.25f, 4.0f);
    cal.wbGain[1] = clampF(static_cast<float>(avgC / std::max(1e-5, sumG)), 0.25f, 4.0f);
    cal.wbGain[2] = clampF(static_cast<float>(avgC / std::max(1e-5, sumB)), 0.25f, 4.0f);
    cal.exposureGain = clampF(static_cast<float>(sumRef / std::max(1e-5, avgC)), 0.15f, 8.0f);

    // Build WB+Exposure-normalized linear patches X[24]
    std::array<cv::Vec3f, 24> normLin;
    for (int i = 0; i < 24; ++i) {
        normLin[i] = cv::Vec3f(
            std::max(0.0f, srcLin[i][0] * cal.wbGain[0] * cal.exposureGain),
            std::max(0.0f, srcLin[i][1] * cal.wbGain[1] * cal.exposureGain),
            std::max(0.0f, srcLin[i][2] * cal.wbGain[2] * cal.exposureGain)
        );
    }

    // 4. Solve Ridge-Regularized Weighted Least Squares for 3x3 or Finlayson 3x6 Root-Polynomial!
    //    Extra weight on neutrals (18..23 -> keeps greys 100% neutral!) and skin tones (0, 1).
    const int D = (solveMode == CheckerSolveMode::RootPoly3x6) ? 6 : 3;
    const double lambda = 0.004 + 0.08 * static_cast<double>(clamp01(regularization));

    cv::Mat XtWX = cv::Mat::zeros(D, D, CV_64FC1);
    cv::Mat XtWY = cv::Mat::zeros(D, 3, CV_64FC1);

    for (int i = 0; i < 24; ++i) {
        double w = 1.0;
        if (i == 0 || i == 1) w = 2.0;        // Prioritize Dark Skin & Light Skin accuracy!
        else if (i >= 18)     w = 2.5;        // Anchor neutral ramp strictly neutral!
        // Slightly lower weight on super-dark Black patch to avoid sensor floor noise dominating
        if (i == 23)          w = 1.0;

        double r = normLin[i][0], g = normLin[i][1], b = normLin[i][2];
        double feat[6] = {
            r, g, b,
            std::sqrt(std::max(0.0, r * g)),
            std::sqrt(std::max(0.0, g * b)),
            std::sqrt(std::max(0.0, r * b))
        };
        for (int a = 0; a < D; ++a) {
            for (int c = 0; c < D; ++c) {
                XtWX.at<double>(a, c) += w * feat[a] * feat[c];
            }
            for (int ch = 0; ch < 3; ++ch) {
                XtWY.at<double>(a, ch) += w * feat[a] * static_cast<double>(refLin[i][ch]);
            }
        }
    }

    // Ridge regularization toward Identity (prevents overfitting & keeps out-of-chart colors rock-solid!)
    for (int a = 0; a < D; ++a) {
        double reg = (a < 3) ? lambda : (lambda * 3.0);
        XtWX.at<double>(a, a) += reg;
        if (a < 3) {
            XtWY.at<double>(a, a) += reg; // pull diagonal toward 1.0
        }
    }

    cv::Mat Wsol;
    if (!cv::solve(XtWX, XtWY, Wsol, cv::DECOMP_CHOLESKY)) {
        cv::solve(XtWX, XtWY, Wsol, cv::DECOMP_SVD);
    }

    for (int ch = 0; ch < 3; ++ch) {
        for (int k = 0; k < 6; ++k) {
            cal.mat3x6[ch][k] = (k < D) ? static_cast<float>(Wsol.at<double>(k, ch)) : 0.0f;
        }
        // Normalize row sum so pure white (1,1,1) maps cleanly to (1,1,1) with zero tint!
        float rowSum = 0.0f;
        for (int k = 0; k < D; ++k) rowSum += cal.mat3x6[ch][k];
        if (rowSum > 0.25f && rowSum < 4.0f) {
            for (int k = 0; k < D; ++k) cal.mat3x6[ch][k] /= rowSum;
        }
    }

    // 5. Evaluate post-calibration Delta-E and store corrected display swatches
    const bool isRP = (solveMode == CheckerSolveMode::RootPoly3x6);
    float deAfterSum = 0.0f;
    for (int i = 0; i < 24; ++i) {
        cv::Vec3f corr = evalMat3x6(cal.mat3x6, normLin[i], isRP);
        deAfterSum += perceptualDeltaE(corr, refLin[i]);
        cal.correctedDisplay[i] = cv::Vec3f(linToSrgb(clamp01(corr[0])),
                                            linToSrgb(clamp01(corr[1])),
                                            linToSrgb(clamp01(corr[2])));
    }
    cal.deltaEAfter = deAfterSum / 24.0f;
    cal.valid = std::isfinite(cal.deltaEAfter);
    (void)refSrgb;
    return cal;
}

cv::Mat applyColorChecker(const cv::Mat& rgb32f,
                          const ColorCheckerCalibration& cal,
                          const ColorCheckerApplyParams& p) {
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3 || !cal.valid) return rgb32f.clone();
    const float str = clamp01(p.strength);
    if (str <= 0.001f) return rgb32f.clone();

    const int w = rgb32f.cols;
    const int h = rgb32f.rows;
    const float wbW  = clamp01(p.wbStrength);
    const float expW = clamp01(p.exposureMatch);
    const float hiR  = clamp01(p.highlightRoll);
    const float trimGain = std::pow(2.0f, clampF(p.exposureTrimEV, -3.0f, 3.0f));

    const cv::Vec3f effWb(
        1.0f + (cal.wbGain[0] - 1.0f) * wbW,
        1.0f + (cal.wbGain[1] - 1.0f) * wbW,
        1.0f + (cal.wbGain[2] - 1.0f) * wbW
    );
    const float effExp = (1.0f + (cal.exposureGain - 1.0f) * expW) * trimGain;
    const bool isRP = (cal.solveMode == CheckerSolveMode::RootPoly3x6);

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            cv::Vec3f* oRow       = out.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) {
                const cv::Vec3f orig = sRow[x];
                cv::Vec3f lin = decodeToLinear709(orig, cal.sourceSpace, &cal);
                lin[0] = std::max(0.0f, lin[0] * effWb[0] * effExp);
                lin[1] = std::max(0.0f, lin[1] * effWb[1] * effExp);
                lin[2] = std::max(0.0f, lin[2] * effWb[2] * effExp);

                cv::Vec3f corr = evalMat3x6(cal.mat3x6, lin, isRP);
                cv::Vec3f enc = encodeFromLinear709(corr, cal.targetSpace, cal.sourceSpace, hiR, &cal);
                oRow[x] = orig * (1.0f - str) + enc * str;
            }
        }
    });
    return out;
}

void drawColorCheckerOverlay(cv::Mat& rgb32f,
                             const std::array<cv::Point2f, 4>& cornersNorm,
                             const ColorCheckerCalibration* cal,
                             int rotationQuarterTurns) {
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) return;
    const float w = static_cast<float>(rgb32f.cols - 1);
    const float h = static_cast<float>(rgb32f.rows - 1);
    const int thick = std::max(1, rgb32f.cols / 640);

    auto rotC = rotateCorners(cornersNorm, rotationQuarterTurns);
    std::vector<cv::Point2f> unitQuad = {{0,0}, {6,0}, {6,4}, {0,4}};
    std::vector<cv::Point2f> imgQuad = {
        {rotC[0].x * w, rotC[0].y * h},
        {rotC[1].x * w, rotC[1].y * h},
        {rotC[2].x * w, rotC[2].y * h},
        {rotC[3].x * w, rotC[3].y * h}
    };
    cv::Mat H = cv::getPerspectiveTransform(unitQuad, imgQuad);
    const double* hm = H.ptr<double>(0);
    auto mapPt = [&](double gx, double gy) -> cv::Point {
        double den = hm[6] * gx + hm[7] * gy + hm[8];
        if (std::abs(den) < 1e-8) return cv::Point(0, 0);
        return cv::Point(static_cast<int>(std::lround((hm[0] * gx + hm[1] * gy + hm[2]) / den)),
                         static_cast<int>(std::lround((hm[3] * gx + hm[4] * gy + hm[5]) / den)));
    };

    // Draw outer chart frame
    for (int i = 0; i < 4; ++i) {
        cv::line(rgb32f,
                 cv::Point(static_cast<int>(imgQuad[i].x), static_cast<int>(imgQuad[i].y)),
                 cv::Point(static_cast<int>(imgQuad[(i + 1) % 4].x), static_cast<int>(imgQuad[(i + 1) % 4].y)),
                 cv::Scalar(0.15f, 0.95f, 0.45f), thick * 2, cv::LINE_AA);
    }

    const auto& refSrgb = getColorCheckerRefSrgb();
    const bool showSwatches = (cal && cal->valid);

    // Draw all 24 sampling boxes (with optional split reference vs corrected preview dots!)
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            cv::Point p0 = mapPt(c + 0.28, r + 0.28);
            cv::Point p1 = mapPt(c + 0.72, r + 0.28);
            cv::Point p2 = mapPt(c + 0.72, r + 0.72);
            cv::Point p3 = mapPt(c + 0.28, r + 0.72);
            cv::Scalar boxCol = (r == 3 && c == 0) ? cv::Scalar(1.0f, 1.0f, 1.0f)
                              : (r == 0 && c == 0) ? cv::Scalar(1.0f, 0.72f, 0.25f)
                                                   : cv::Scalar(0.20f, 0.95f, 0.55f);
            cv::line(rgb32f, p0, p1, boxCol, thick, cv::LINE_AA);
            cv::line(rgb32f, p1, p2, boxCol, thick, cv::LINE_AA);
            cv::line(rgb32f, p2, p3, boxCol, thick, cv::LINE_AA);
            cv::line(rgb32f, p3, p0, boxCol, thick, cv::LINE_AA);

            if (showSwatches) {
                const int idx = r * 6 + c;
                cv::Point ctr = mapPt(c + 0.50, r + 0.50);
                int rad = std::max(3, static_cast<int>(cv::norm(p1 - p0) * 0.20));
                const cv::Vec3f& rf = refSrgb[idx];
                cv::circle(rgb32f, ctr, rad, cv::Scalar(rf[0], rf[1], rf[2]), cv::FILLED, cv::LINE_AA);
                cv::circle(rgb32f, ctr, rad, cv::Scalar(0.05f, 0.05f, 0.05f), 1, cv::LINE_AA);
            }
        }
    }

    // Corner labels (DarkSkin = TL, Cyan/BG = TR, Black = BR, White = BL)
    const char* labels[4] = {"TL:DarkSkin", "TR:Aqua", "BR:Black", "BL:White"};
    double fScale = std::max(0.4, static_cast<double>(rgb32f.cols) / 1920.0 * 0.65);
    for (int i = 0; i < 4; ++i) {
        cv::Point pt(static_cast<int>(imgQuad[i].x), static_cast<int>(imgQuad[i].y));
        cv::circle(rgb32f, pt, std::max(5, thick * 4), cv::Scalar(1.0f, 0.82f, 0.15f), cv::FILLED, cv::LINE_AA);
        cv::putText(rgb32f, labels[i], pt + cv::Point(8, -8), cv::FONT_HERSHEY_SIMPLEX,
                    fScale, cv::Scalar(0.05f, 0.05f, 0.05f), thick + 2, cv::LINE_AA);
        cv::putText(rgb32f, labels[i], pt + cv::Point(8, -8), cv::FONT_HERSHEY_SIMPLEX,
                    fScale, cv::Scalar(1.0f, 0.92f, 0.30f), thick, cv::LINE_AA);
    }
}

bool exportColorCheckerCubeLut(const std::string& outPath,
                               const ColorCheckerCalibration& cal,
                               const ColorCheckerApplyParams& p,
                               const std::string& title,
                               std::string* outErr) {
    if (!cal.valid || outPath.empty()) {
        if (outErr) *outErr = "Sample & Calibrate a ColorChecker chart first";
        return false;
    }
    std::string finalPath = outPath;
    if (finalPath.size() < 5 || finalPath.substr(finalPath.size() - 5) != ".cube") finalPath += ".cube";
    std::ofstream f(finalPath, std::ios::out | std::ios::trunc);
    if (!f) {
        if (outErr) *outErr = "Cannot write: " + finalPath;
        return false;
    }

    constexpr int N = 33;
    const float inv = 1.0f / static_cast<float>(N - 1);
    const float str  = clamp01(p.strength);
    const float wbW  = clamp01(p.wbStrength);
    const float expW = clamp01(p.exposureMatch);
    const float hiR  = clamp01(p.highlightRoll);
    const float trimGain = std::pow(2.0f, clampF(p.exposureTrimEV, -3.0f, 3.0f));
    const cv::Vec3f effWb(
        1.0f + (cal.wbGain[0] - 1.0f) * wbW,
        1.0f + (cal.wbGain[1] - 1.0f) * wbW,
        1.0f + (cal.wbGain[2] - 1.0f) * wbW
    );
    const float effExp = (1.0f + (cal.exposureGain - 1.0f) * expW) * trimGain;
    const bool isRP = (cal.solveMode == CheckerSolveMode::RootPoly3x6);

    f << "# Generated by Kinema Color Checker (OpenFX)\n";
    f << "# DeltaE: " << std::fixed << std::setprecision(2) << cal.deltaEBefore << " -> " << cal.deltaEAfter << "\n";
    f << "TITLE \"" << title << "\"\n";
    f << "LUT_3D_SIZE " << N << "\n";
    f << "DOMAIN_MIN 0.0 0.0 0.0\n";
    f << "DOMAIN_MAX 1.0 1.0 1.0\n";
    f << std::fixed << std::setprecision(6);

    for (int b = 0; b < N; ++b) {
        for (int g = 0; g < N; ++g) {
            for (int r = 0; r < N; ++r) {
                cv::Vec3f orig(r * inv, g * inv, b * inv);
                cv::Vec3f lin = decodeToLinear709(orig, cal.sourceSpace, &cal);
                lin[0] = std::max(0.0f, lin[0] * effWb[0] * effExp);
                lin[1] = std::max(0.0f, lin[1] * effWb[1] * effExp);
                lin[2] = std::max(0.0f, lin[2] * effWb[2] * effExp);
                cv::Vec3f corr = evalMat3x6(cal.mat3x6, lin, isRP);
                cv::Vec3f enc = encodeFromLinear709(corr, cal.targetSpace, cal.sourceSpace, hiR, &cal);
                cv::Vec3f res = orig * (1.0f - str) + enc * str;
                f << clamp01(res[0]) << " " << clamp01(res[1]) << " " << clamp01(res[2]) << "\n";
            }
        }
    }
    return f.good();
}

std::string serializeCalibration(const ColorCheckerCalibration& cal) {
    if (!cal.valid) return {};
    std::ostringstream oss;
    oss << std::setprecision(7);
    oss << "KCC1 " << static_cast<int>(cal.sourceSpace) << " "
        << static_cast<int>(cal.targetSpace) << " "
        << static_cast<int>(cal.solveMode) << " "
        << (cal.useAutoToneCurve ? 1 : 0) << " "
        << cal.wbGain[0] << " " << cal.wbGain[1] << " " << cal.wbGain[2] << " "
        << cal.exposureGain << " " << cal.deltaEBefore << " " << cal.deltaEAfter;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 6; ++c)
            oss << " " << cal.mat3x6[r][c];
    for (int k = 0; k < 6; ++k) oss << " " << cal.curveX[k] << " " << cal.curveY[k];
    return oss.str();
}

bool deserializeCalibration(const std::string& text, ColorCheckerCalibration& outCal) {
    if (text.size() < 5 || text.rfind("KCC1 ", 0) != 0) return false;
    std::istringstream iss(text);
    std::string magic;
    int ss = 0, ts = 0, sm = 0, uc = 0;
    ColorCheckerCalibration c;
    if (!(iss >> magic >> ss >> ts >> sm >> uc
              >> c.wbGain[0] >> c.wbGain[1] >> c.wbGain[2]
              >> c.exposureGain >> c.deltaEBefore >> c.deltaEAfter)) return false;
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 6; ++k)
            if (!(iss >> c.mat3x6[r][k])) return false;
    for (int k = 0; k < 6; ++k)
        if (!(iss >> c.curveX[k] >> c.curveY[k])) return false;
    c.sourceSpace = static_cast<CheckerSourceSpace>(std::clamp(ss, 0, 9));
    c.targetSpace = static_cast<CheckerTargetSpace>(std::clamp(ts, 0, 4));
    c.solveMode   = static_cast<CheckerSolveMode>(std::clamp(sm, 0, 1));
    c.useAutoToneCurve = (uc != 0);
    c.valid = std::isfinite(c.exposureGain);
    outCal = c;
    return c.valid;
}

} // namespace kinema
