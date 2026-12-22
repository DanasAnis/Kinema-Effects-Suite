#include "KinemaPalette.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace kinema {
namespace {

inline float clamp01(float v) {
    return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

struct PaletteSrgbLuts {
    static constexpr int N = 4096;
    float s2l[N + 1];
    float l2s[N + 1];
    PaletteSrgbLuts() {
        for (int i = 0; i <= N; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(N);
            s2l[i] = (u <= 0.04045f) ? (u / 12.92f) : std::pow((u + 0.055f) / 1.055f, 2.4f);
            l2s[i] = (u <= 0.0031308f) ? (12.92f * u) : (1.055f * std::pow(u, 1.0f / 2.4f) - 0.055f);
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

inline const PaletteSrgbLuts& paletteSrgbLuts() {
    static const PaletteSrgbLuts kLuts;
    return kLuts;
}

inline float srgbToLinear(float c) {
    return PaletteSrgbLuts::lookup(paletteSrgbLuts().s2l, c);
}

inline float linearToSrgb(float c) {
    return PaletteSrgbLuts::lookup(paletteSrgbLuts().l2s, c);
}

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

// Fast exact-precision Björn Ottosson sRGB -> Oklab transform
inline cv::Vec3f srgbToOklab(const cv::Vec3f& srgb) {
    float r = srgbToLinear(srgb[0]);
    float g = srgbToLinear(srgb[1]);
    float b = srgbToLinear(srgb[2]);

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

inline cv::Vec3f oklabToLinearRgb(const cv::Vec3f& lab) {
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

// Hue-preserving gamut-mapped Oklab -> sRGB conversion (softly reduces chroma if out of [0..1])
inline cv::Vec3f oklabToSrgbSafe(const cv::Vec3f& labIn) {
    cv::Vec3f lab(clamp01(labIn[0]), labIn[1], labIn[2]);
    cv::Vec3f lin = oklabToLinearRgb(lab);
    if (lin[0] >= 0.0f && lin[0] <= 1.0f &&
        lin[1] >= 0.0f && lin[1] <= 1.0f &&
        lin[2] >= 0.0f && lin[2] <= 1.0f) {
        return cv::Vec3f(linearToSrgb(lin[0]), linearToSrgb(lin[1]), linearToSrgb(lin[2]));
    }
    // Binary search chroma scale factor s in [0..1] to land smoothly on sRGB gamut boundary
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 8; ++i) {
        float mid = 0.5f * (lo + hi);
        cv::Vec3f test = oklabToLinearRgb(cv::Vec3f(lab[0], lab[1] * mid, lab[2] * mid));
        bool inside = (test[0] >= -1e-4f && test[0] <= 1.0001f &&
                       test[1] >= -1e-4f && test[1] <= 1.0001f &&
                       test[2] >= -1e-4f && test[2] <= 1.0001f);
        if (inside) lo = mid; else hi = mid;
    }
    lin = oklabToLinearRgb(cv::Vec3f(lab[0], lab[1] * lo, lab[2] * lo));
    return cv::Vec3f(linearToSrgb(lin[0]), linearToSrgb(lin[1]), linearToSrgb(lin[2]));
}

// Subsample an RGB32F image to <= ~2500 Oklab points for fast deterministic distribution analysis
std::vector<cv::Vec3f> extractOklabSamples(const cv::Mat& rgb32f, int targetSide = 48) {
    cv::Mat small;
    int sw = std::max(8, std::min(rgb32f.cols, targetSide));
    int sh = std::max(8, std::min(rgb32f.rows, targetSide));
    cv::resize(rgb32f, small, cv::Size(sw, sh), 0.0, 0.0, cv::INTER_AREA);
    std::vector<cv::Vec3f> pts;
    pts.reserve(static_cast<size_t>(sw * sh));
    for (int y = 0; y < sh; ++y) {
        const cv::Vec3f* row = small.ptr<cv::Vec3f>(y);
        for (int x = 0; x < sw; ++x) {
            pts.push_back(srgbToOklab(row[x]));
        }
    }
    return pts;
}

// Extract 5 representative tonal swatches (deep shadows -> peak highlights) from reference Oklab samples
std::vector<cv::Vec3f> computeRefSwatches(const std::vector<cv::Vec3f>& refLab) {
    std::vector<cv::Vec3f> swatches(5, cv::Vec3f(0.5f, 0.5f, 0.5f));
    if (refLab.empty()) return swatches;
    std::vector<cv::Vec3f> sorted = refLab;
    std::sort(sorted.begin(), sorted.end(), [](const cv::Vec3f& a, const cv::Vec3f& b) {
        return a[0] < b[0];
    });
    const size_t n = sorted.size();
    for (int z = 0; z < 5; ++z) {
        size_t i0 = (n * static_cast<size_t>(z)) / 5;
        size_t i1 = std::max(i0 + 1, (n * static_cast<size_t>(z + 1)) / 5);
        cv::Vec3f sum(0, 0, 0);
        for (size_t i = i0; i < std::min(i1, n); ++i) sum += sorted[i];
        float inv = 1.0f / static_cast<float>(std::max<size_t>(1, std::min(i1, n) - i0));
        swatches[z] = oklabToSrgbSafe(sum * inv);
    }
    return swatches;
}

// Build identity 3D lattice in Oklab (Adobe .cube ordering: r fastest, then g, then b)
std::vector<cv::Vec3f> buildIdentityOklabGrid(int N) {
    std::vector<cv::Vec3f> grid;
    grid.reserve(static_cast<size_t>(N * N * N));
    const float inv = 1.0f / static_cast<float>(N - 1);
    for (int b = 0; b < N; ++b) {
        for (int g = 0; g < N; ++g) {
            for (int r = 0; r < N; ++r) {
                grid.push_back(srgbToOklab(cv::Vec3f(r * inv, g * inv, b * inv)));
            }
        }
    }
    return grid;
}

// Fast 1D quantile transfer lookup with gentle linear extrapolation outside source range
inline float transfer1DQuantile(float val, const std::vector<float>& sSorted, const std::vector<float>& rSorted) {
    const size_t ns = sSorted.size();
    const size_t nr = rSorted.size();
    if (ns < 2 || nr < 2) return val;

    if (val <= sSorted.front()) {
        return rSorted.front() + (val - sSorted.front()) * 0.75f;
    }
    if (val >= sSorted.back()) {
        return rSorted.back() + (val - sSorted.back()) * 0.75f;
    }

    auto it = std::lower_bound(sSorted.begin(), sSorted.end(), val);
    size_t idx = static_cast<size_t>(it - sSorted.begin());
    float frac = 0.0f;
    if (idx > 0 && idx < ns) {
        float denom = sSorted[idx] - sSorted[idx - 1];
        float t = (denom > 1e-6f) ? ((val - sSorted[idx - 1]) / denom) : 0.0f;
        frac = (static_cast<float>(idx - 1) + clamp01(t)) / static_cast<float>(ns - 1);
    } else {
        frac = static_cast<float>(idx) / static_cast<float>(ns - 1);
    }

    float rPos = clamp01(frac) * static_cast<float>(nr - 1);
    size_t r0 = static_cast<size_t>(rPos);
    size_t r1 = std::min(nr - 1, r0 + 1);
    float rt = rPos - static_cast<float>(r0);
    return rSorted[r0] * (1.0f - rt) + rSorted[r1] * rt;
}

// Deterministic well-spread SO(3) orthogonal basis for iteration `iter`
std::array<cv::Vec3f, 3> rotationBasis(int iter) {
    if (iter == 0) {
        return {cv::Vec3f(1, 0, 0), cv::Vec3f(0, 1, 0), cv::Vec3f(0, 0, 1)};
    }
    // Golden-angle Euler angles for uniform SO(3) directional coverage
    float a = static_cast<float>(iter) * 2.3999632f;
    float b = static_cast<float>(iter) * 1.1780972f;
    float c = static_cast<float>(iter) * 0.7853982f;
    float ca = std::cos(a), sa = std::sin(a);
    float cb = std::cos(b), sb = std::sin(b);
    float cc = std::cos(c), sc = std::sin(c);

    cv::Vec3f u0(ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc);
    cv::Vec3f u1(sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc);
    cv::Vec3f u2(-sb,     cb * sc,                cb * cc);
    return {u0, u1, u2};
}

// Method 1: Pitié, Kokaram & Dahyot Iterative Distribution Transfer (Sliced Optimal Transport)
void solveIDT(const std::vector<cv::Vec3f>& srcPts,
              const std::vector<cv::Vec3f>& refPts,
              std::vector<cv::Vec3f>& gridLab,
              float gamutGuard) {
    std::vector<cv::Vec3f> curSrc = srcPts;
    const size_t ns = curSrc.size();
    const size_t nr = refPts.size();
    const size_t ng = gridLab.size();
    if (ns < 4 || nr < 4) return;

    std::vector<float> sProj(ns), rProj(nr), sSorted(ns), rSorted(nr);
    const int iterations = 8;
    const float baseRelax = 0.65f - 0.15f * clamp01(gamutGuard);

    for (int it = 0; it < iterations; ++it) {
        auto basis = rotationBasis(it);
        float relax = baseRelax * (1.0f - 0.06f * static_cast<float>(it));

        for (int ax = 0; ax < 3; ++ax) {
            const cv::Vec3f u = basis[ax];
            for (size_t i = 0; i < ns; ++i) {
                float p = curSrc[i].dot(u);
                sProj[i] = p;
                sSorted[i] = p;
            }
            for (size_t i = 0; i < nr; ++i) {
                float p = refPts[i].dot(u);
                rProj[i] = p;
                rSorted[i] = p;
            }
            std::sort(sSorted.begin(), sSorted.end());
            std::sort(rSorted.begin(), rSorted.end());

            for (size_t i = 0; i < ns; ++i) {
                float target = transfer1DQuantile(sProj[i], sSorted, rSorted);
                float delta = std::max(-0.40f, std::min(0.40f, target - sProj[i])) * relax;
                curSrc[i] += u * delta;
            }
            for (size_t k = 0; k < ng; ++k) {
                float gk = gridLab[k].dot(u);
                float target = transfer1DQuantile(gk, sSorted, rSorted);
                float delta = std::max(-0.40f, std::min(0.40f, target - gk)) * relax;
                gridLab[k] += u * delta;
            }
        }
    }
}

// Compute 3x3 symmetric matrix power A^p via cv::eigen
cv::Matx33d symMatPow(const cv::Matx33d& A, double p, double eps = 1e-6) {
    cv::Mat m(3, 3, CV_64FC1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            m.at<double>(r, c) = 0.5 * (A(r, c) + A(c, r));
    cv::Mat evals, evecs;
    cv::eigen(m, evals, evecs); // rows of evecs are eigenvectors
    cv::Matx33d V;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            V(r, c) = evecs.at<double>(r, c);
    cv::Matx33d D = cv::Matx33d::zeros();
    for (int i = 0; i < 3; ++i) {
        double ev = std::max(eps, evals.at<double>(i, 0));
        D(i, i) = std::pow(ev, p);
    }
    return V.t() * D * V;
}

// Method 2: Monge-Kantorovich Linear Optimal Transport (Pitié & Kokaram 2007) in Oklab
void solveMKL(const std::vector<cv::Vec3f>& srcPts,
              const std::vector<cv::Vec3f>& refPts,
              std::vector<cv::Vec3f>& gridLab,
              float gamutGuard) {
    auto stats = [](const std::vector<cv::Vec3f>& pts, cv::Vec3d& mean, cv::Matx33d& cov) {
        mean = cv::Vec3d(0, 0, 0);
        for (const auto& p : pts) mean += cv::Vec3d(p[0], p[1], p[2]);
        mean *= (1.0 / std::max<size_t>(1, pts.size()));
        cov = cv::Matx33d::zeros();
        for (const auto& p : pts) {
            cv::Vec3d d(p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    cov(r, c) += d[r] * d[c];
        }
        cov *= (1.0 / std::max<size_t>(1, pts.size()));
    };

    cv::Vec3d muS, muR;
    cv::Matx33d covS, covR;
    stats(srcPts, muS, covS);
    stats(refPts, muR, covR);

    // Regularize covariance to prevent exploding gain on monochrome / low-contrast shots
    double reg = 2.5e-4 + 1.8e-3 * static_cast<double>(clamp01(gamutGuard));
    for (int i = 0; i < 3; ++i) {
        covS(i, i) += reg;
        covR(i, i) += reg;
    }

    // Closed-form MKL optimal transport matrix: T = S^{-1/2} (S^{1/2} R S^{1/2})^{1/2} S^{-1/2}
    cv::Matx33d S_half = symMatPow(covS, +0.5, 1e-6);
    cv::Matx33d S_invh = symMatPow(covS, -0.5, 1e-6);
    cv::Matx33d mid    = S_half * covR * S_half;
    cv::Matx33d mid_h  = symMatPow(mid, +0.5, 1e-6);
    cv::Matx33d T      = S_invh * mid_h * S_invh;

    for (auto& g : gridLab) {
        cv::Vec3d d(g[0] - muS[0], g[1] - muS[1], g[2] - muS[2]);
        cv::Vec3d o(
            T(0, 0) * d[0] + T(0, 1) * d[1] + T(0, 2) * d[2] + muR[0],
            T(1, 0) * d[0] + T(1, 1) * d[1] + T(1, 2) * d[2] + muR[1],
            T(2, 0) * d[0] + T(2, 1) * d[1] + T(2, 2) * d[2] + muR[2]
        );
        g = cv::Vec3f(static_cast<float>(o[0]), static_cast<float>(o[1]), static_cast<float>(o[2]));
    }
}

// Method 3: 5-Zone Luminance-Stratified Split-Tone Palette Match (Darktable-inspired)
void solveSplitToneZones(const std::vector<cv::Vec3f>& srcPts,
                         const std::vector<cv::Vec3f>& refPts,
                         std::vector<cv::Vec3f>& gridLab,
                         float gamutGuard) {
    // 1. Monotone Luma curve via 1D quantile match on Oklab L
    std::vector<float> sL, rL;
    sL.reserve(srcPts.size());
    rL.reserve(refPts.size());
    for (const auto& p : srcPts) sL.push_back(p[0]);
    for (const auto& p : refPts) rL.push_back(p[0]);
    std::sort(sL.begin(), sL.end());
    std::sort(rL.begin(), rL.end());

    // 2. Compute smooth Gaussian-weighted chromatic mean & std in 5 luminance zones
    constexpr int kZones = 5;
    constexpr float centers[kZones] = {0.10f, 0.30f, 0.52f, 0.74f, 0.92f};
    constexpr float invTwoSig2 = 1.0f / (2.0f * 0.16f * 0.16f);

    struct ZoneStats { float ma = 0, mb = 0, sa = 0.04f, sb = 0.04f; };
    auto calcZones = [&](const std::vector<cv::Vec3f>& pts) {
        std::array<ZoneStats, kZones> zs{};
        for (int z = 0; z < kZones; ++z) {
            double wSum = 0, sa = 0, sb = 0;
            for (const auto& p : pts) {
                float d = p[0] - centers[z];
                double w = std::exp(-d * d * invTwoSig2);
                wSum += w;
                sa += w * p[1];
                sb += w * p[2];
            }
            if (wSum > 1e-6) {
                zs[z].ma = static_cast<float>(sa / wSum);
                zs[z].mb = static_cast<float>(sb / wSum);
                double va = 0, vb = 0;
                for (const auto& p : pts) {
                    float d = p[0] - centers[z];
                    double w = std::exp(-d * d * invTwoSig2);
                    double da = p[1] - zs[z].ma;
                    double db = p[2] - zs[z].mb;
                    va += w * da * da;
                    vb += w * db * db;
                }
                zs[z].sa = std::sqrt(static_cast<float>(va / wSum) + 1e-4f);
                zs[z].sb = std::sqrt(static_cast<float>(vb / wSum) + 1e-4f);
            }
        }
        return zs;
    };

    auto srcZ = calcZones(srcPts);
    auto refZ = calcZones(refPts);
    const float maxRatio = 1.85f - 0.55f * clamp01(gamutGuard);

    for (auto& g : gridLab) {
        float L0 = g[0];
        float L1 = transfer1DQuantile(L0, sL, rL);
        // Smooth blend of the 5 tonal zones by source luminance
        float wTot = 0.0f;
        float sMa = 0, sMb = 0, rMa = 0, rMb = 0, sSa = 0, sSb = 0, rSa = 0, rSb = 0;
        for (int z = 0; z < kZones; ++z) {
            float d = L0 - centers[z];
            float w = std::exp(-d * d * invTwoSig2);
            wTot += w;
            sMa += w * srcZ[z].ma; sMb += w * srcZ[z].mb;
            rMa += w * refZ[z].ma; rMb += w * refZ[z].mb;
            sSa += w * srcZ[z].sa; sSb += w * srcZ[z].sb;
            rSa += w * refZ[z].sa; rSb += w * refZ[z].sb;
        }
        float invW = 1.0f / std::max(1e-6f, wTot);
        sMa *= invW; sMb *= invW; rMa *= invW; rMb *= invW;
        sSa *= invW; sSb *= invW; rSa *= invW; rSb *= invW;

        float ga = std::max(0.45f, std::min(maxRatio, rSa / std::max(0.012f, sSa)));
        float gb = std::max(0.45f, std::min(maxRatio, rSb / std::max(0.012f, sSb)));
        float a1 = (g[1] - sMa) * ga + rMa;
        float b1 = (g[2] - sMb) * gb + rMb;
        g = cv::Vec3f(L1, a1, b1);
    }
}

// Gentle separable 3D Gaussian smooth on Oklab LUT grid to guarantee silky, banding-free gradients
void smoothLutOklab(std::vector<cv::Vec3f>& grid, int N, float strength) {
    if (strength <= 0.001f || N < 3) return;
    float wSide = 0.22f * clamp01(strength);
    float wMid  = 1.0f - 2.0f * wSide;
    std::vector<cv::Vec3f> tmp(grid.size());

    auto idx = [N](int r, int g, int b) {
        return static_cast<size_t>((b * N + g) * N + r);
    };

    // R pass
    for (int b = 0; b < N; ++b)
        for (int g = 0; g < N; ++g)
            for (int r = 0; r < N; ++r) {
                int r0 = std::max(0, r - 1), r1 = std::min(N - 1, r + 1);
                tmp[idx(r, g, b)] = grid[idx(r0, g, b)] * wSide + grid[idx(r, g, b)] * wMid + grid[idx(r1, g, b)] * wSide;
            }
    // G pass
    for (int b = 0; b < N; ++b)
        for (int g = 0; g < N; ++g)
            for (int r = 0; r < N; ++r) {
                int g0 = std::max(0, g - 1), g1 = std::min(N - 1, g + 1);
                grid[idx(r, g, b)] = tmp[idx(r, g0, b)] * wSide + tmp[idx(r, g, b)] * wMid + tmp[idx(r, g1, b)] * wSide;
            }
    // B pass
    for (int b = 0; b < N; ++b)
        for (int g = 0; g < N; ++g)
            for (int r = 0; r < N; ++r) {
                int b0 = std::max(0, b - 1), b1 = std::min(N - 1, b + 1);
                tmp[idx(r, g, b)] = grid[idx(r, g, b0)] * wSide + grid[idx(r, g, b)] * wMid + grid[idx(r, g, b1)] * wSide;
            }
    grid.swap(tmp);
}

// Fast trilinear 3D LUT lookup for RGB in [0..1]
inline cv::Vec3f sampleLutTrilinear(const Lut3D& lut, const cv::Vec3f& rgb) {
    const int N = lut.size;
    const float scale = static_cast<float>(N - 1);
    float fr = clamp01(rgb[0]) * scale;
    float fg = clamp01(rgb[1]) * scale;
    float fb = clamp01(rgb[2]) * scale;

    int r0 = static_cast<int>(fr);
    int g0 = static_cast<int>(fg);
    int b0 = static_cast<int>(fb);
    int r1 = std::min(N - 1, r0 + 1);
    int g1 = std::min(N - 1, g0 + 1);
    int b1 = std::min(N - 1, b0 + 1);

    float dr = fr - static_cast<float>(r0);
    float dg = fg - static_cast<float>(g0);
    float db = fb - static_cast<float>(b0);

    const int N2 = N * N;
    const auto& d = lut.data;
    const cv::Vec3f& c000 = d[b0 * N2 + g0 * N + r0];
    const cv::Vec3f& c100 = d[b0 * N2 + g0 * N + r1];
    const cv::Vec3f& c010 = d[b0 * N2 + g1 * N + r0];
    const cv::Vec3f& c110 = d[b0 * N2 + g1 * N + r1];
    const cv::Vec3f& c001 = d[b1 * N2 + g0 * N + r0];
    const cv::Vec3f& c101 = d[b1 * N2 + g0 * N + r1];
    const cv::Vec3f& c011 = d[b1 * N2 + g1 * N + r0];
    const cv::Vec3f& c111 = d[b1 * N2 + g1 * N + r1];

    cv::Vec3f c00 = c000 * (1.0f - dr) + c100 * dr;
    cv::Vec3f c10 = c010 * (1.0f - dr) + c110 * dr;
    cv::Vec3f c01 = c001 * (1.0f - dr) + c101 * dr;
    cv::Vec3f c11 = c011 * (1.0f - dr) + c111 * dr;

    cv::Vec3f c0 = c00 * (1.0f - dg) + c10 * dg;
    cv::Vec3f c1 = c01 * (1.0f - dg) + c11 * dg;
    return c0 * (1.0f - db) + c1 * db;
}

inline cv::Vec3f blendLumaChroma(const cv::Vec3f& origSrgb, const cv::Vec3f& mappedSrgb,
                                 float lumaAmt, float chromaAmt, float mixAmt) {
    if (mixAmt <= 0.0001f) return origSrgb;
    if (std::fabs(lumaAmt - chromaAmt) < 0.005f) {
        float w = clamp01(lumaAmt) * mixAmt;
        return origSrgb * (1.0f - w) + mappedSrgb * w;
    }
    cv::Vec3f oLab = srgbToOklab(origSrgb);
    cv::Vec3f mLab = srgbToOklab(mappedSrgb);
    float lw = clamp01(lumaAmt) * mixAmt;
    float cw = clamp01(chromaAmt) * mixAmt;
    cv::Vec3f outLab(
        oLab[0] * (1.0f - lw) + mLab[0] * lw,
        oLab[1] * (1.0f - cw) + mLab[1] * cw,
        oLab[2] * (1.0f - cw) + mLab[2] * cw
    );
    return oklabToSrgbSafe(outLab);
}

inline float smoothstepF(float e0, float e1, float x) {
    float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

inline float wrapAnglePi(float a) {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    while (a > kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

// Compute smooth, ethnicity-inclusive Oklab skin probability weight in [0..1].
// Captures healthy skin AND off-axis yellow/green or magenta camera skin casts across Fitzpatrick I-VI.
inline float computeSkinProbabilityOklab(const cv::Vec3f& lab) {
    const float L = lab[0];
    const float a = lab[1];
    const float b = lab[2];
    const float C = std::sqrt(a * a + b * b);
    // Universal Fitzpatrick I-VI skin detection:
    // In Oklab, absolute chroma C scales proportionally with lightness L, so deep/shaded
    // dark skin (Fitzpatrick V-VI, L = 0.15..0.38) has smaller absolute C (0.015..0.045)
    // but the same relative saturation (C / L ~ 0.07..0.28) and the same I-Line hue (~44 deg).
    if (C < 0.006f || L < 0.08f || L > 0.985f) return 0.0f;

    const float relC = C / std::max(0.16f, L);
    const float h = std::atan2(b, a);
    // Capture center at ~49 deg (0.86 rad) with wide Gaussian falloff (sigma = 0.58 rad ~33 deg)
    // so yellow-green/olive casts AND cool/magenta casts are caught cleanly across all skin tones.
    const float dh = wrapAnglePi(h - 0.86f);
    const float wH = std::exp(-0.5f * (dh / 0.58f) * (dh / 0.58f));
    // Relative chroma gate keeps neutral dark blacks/grays untouched while giving full weight to shaded dark skin!
    const float wC = smoothstepF(0.040f, 0.085f, relC)
                   * (1.0f - smoothstepF(0.30f, 0.46f, relC))
                   * smoothstepF(0.006f, 0.015f, C)
                   * (1.0f - smoothstepF(0.18f, 0.27f, C));
    const float wL = smoothstepF(0.08f, 0.19f, L) * (1.0f - smoothstepF(0.89f, 0.98f, L));
    return clamp01(wH * wC * wL);
}

// Apply universal cinema/print Skin Tone Perfector in Oklab space (Fitzpatrick I-VI:
// I-Line hue alignment, yellow/green cast removal, luminance-adaptive rosy/golden balance,
// blotch uniformity, subtractive richness, and soft face-light dodge/burn).
inline cv::Vec3f applySkinTonePerfectorSrgb(const cv::Vec3f& srgb, const SkinToneParams& sp, float gate = 1.0f) {
    if (!sp.isActive() || gate <= 0.001f) return srgb;

    cv::Vec3f lab = srgbToOklab(srgb);
    const float wSkin = computeSkinProbabilityOklab(lab) * clamp01(gate);
    if (wSkin <= 0.001f) return srgb;

    float L = lab[0];
    float a = lab[1];
    float b = lab[2];
    float C = std::sqrt(a * a + b * b);
    float h = std::atan2(b, a);

    // Ideal cinema/print I-Line skin hue in Oklab (~44.5 deg = 0.777 rad across Macbeth Light & Dark Skin)
    const float rosy = std::max(-1.0f, std::min(1.0f, sp.warmthRosy));
    // Perceptually balanced hue swing across Fitzpatrick I-VI:
    // Because dark skin has smaller absolute Oklab chroma C, a slightly wider angular swing (~18 deg)
    // produces the exact same visual Gold (warm bronze) <-> Rosy (rich mahogany-rose) responsiveness
    // on shaded dark skin as ~11.5 deg produces on lighter skin, without ever looking chalky!
    const float darkBlend = 1.0f - smoothstepF(0.22f, 0.52f, L);
    const float rosySwing = 0.20f + 0.13f * darkBlend;
    const float hTarget = 0.777f - rosySwing * rosy;

    const float corr = clamp01(sp.toneCorrect);
    const float unif = clamp01(sp.uniformity);

    // 1. Hue alignment toward ideal Skin Line + blotch uniformity compression
    const float dh = wrapAnglePi(hTarget - h);
    float pull = std::min(0.88f, (0.72f * corr + 0.35f * unif) * wSkin);
    h = wrapAnglePi(h + dh * pull);

    // Allow direct warmth/rosiness shift even when toneCorrect == 0
    if (corr < 0.25f && std::abs(rosy) > 0.001f) {
        float directShift = -rosySwing * 1.10f * rosy * (1.0f - corr * 4.0f) * wSkin;
        h = wrapAnglePi(h + directShift);
    }

    // 2. Luminance-adaptive uniformity gently tames blotchy patches proportional to skin lightness
    if (unif > 0.001f) {
        const float idealC = std::max(0.028f, std::min(0.095f, 0.135f * L));
        if (C > idealC) {
            C = C + (idealC - C) * (0.38f * unif * wSkin);
        }
    }

    // 3. Richness with luminance-adaptive subtractive film depth (rich dark bronze/mahogany, never chalky or neon!)
    const float rich = std::max(-1.0f, std::min(1.0f, sp.richness));
    if (std::abs(rich) > 0.001f) {
        const float cScale = 1.0f + 0.42f * rich * wSkin;
        C = std::max(0.0f, C * cScale);
        if (rich > 0.0f) {
            const float relC = C / std::max(0.16f, L);
            // Subtle photochemical density deepening scaled to relative chroma & lightness so dark skin stays luminous
            L = std::max(0.0f, L - 0.025f * rich * wSkin * smoothstepF(0.08f, 0.26f, relC) * smoothstepF(0.14f, 0.35f, L));
        }
    }

    // 4. Soft cinema face-light luminance dodge/burn with smooth shadow & highlight protection (works down to L=0.12!)
    const float lift = std::max(-0.5f, std::min(0.5f, sp.lumaLift));
    if (std::abs(lift) > 0.001f) {
        const float shoulder = (1.0f - L) * std::min(1.0f, L * 5.0f);
        L = clamp01(L + lift * 0.22f * wSkin * shoulder);
    }

    cv::Vec3f outLab(L, C * std::cos(h), C * std::sin(h));
    return oklabToSrgbSafe(outLab);
}

} // namespace

cv::Mat loadReferenceImage(const std::string& path, int maxLongEdge, std::string* outErr) {
    if (path.empty()) {
        if (outErr) *outErr = "Empty reference image path";
        return {};
    }
    int w = 0, h = 0, ch = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!raw || w <= 0 || h <= 0) {
        if (outErr) *outErr = stbi_failure_reason() ? stbi_failure_reason() : "Failed to decode image";
        if (raw) stbi_image_free(raw);
        return {};
    }
    cv::Mat u8(h, w, CV_8UC3, raw);
    cv::Mat f32;
    u8.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    stbi_image_free(raw);

    int longSide = std::max(w, h);
    if (maxLongEdge > 0 && longSide > maxLongEdge) {
        double scale = static_cast<double>(maxLongEdge) / static_cast<double>(longSide);
        int nw = std::max(8, static_cast<int>(std::lround(w * scale)));
        int nh = std::max(8, static_cast<int>(std::lround(h * scale)));
        cv::Mat resized;
        cv::resize(f32, resized, cv::Size(nw, nh), 0.0, 0.0, cv::INTER_AREA);
        return resized;
    }
    return f32;
}

Lut3D solvePaletteLut(const cv::Mat& srcRgb32f, const cv::Mat& refRgb32f,
                      PaletteMethod method, float gamutGuard, int lutSize) {
    Lut3D lut;
    lut.size = std::max(9, std::min(33, lutSize));
    if (srcRgb32f.empty() || refRgb32f.empty()) return lut;

    std::vector<cv::Vec3f> srcLab = extractOklabSamples(srcRgb32f, 48);
    std::vector<cv::Vec3f> refLab = extractOklabSamples(refRgb32f, 48);
    lut.refSwatches = computeRefSwatches(refLab);

    std::vector<cv::Vec3f> gridLab = buildIdentityOklabGrid(lut.size);

    switch (method) {
        case PaletteMethod::OptimalTransportIDT:
            solveIDT(srcLab, refLab, gridLab, gamutGuard);
            break;
        case PaletteMethod::LinearMKL:
            solveMKL(srcLab, refLab, gridLab, gamutGuard);
            break;
        case PaletteMethod::SplitToneZones:
            solveSplitToneZones(srcLab, refLab, gridLab, gamutGuard);
            break;
    }

    // Smooth the solved 3D grid in Oklab space so real-time video gradients stay banding-free
    smoothLutOklab(gridLab, lut.size, 0.25f + 0.75f * clamp01(gamutGuard));

    lut.data.resize(gridLab.size());
    for (size_t i = 0; i < gridLab.size(); ++i) {
        lut.data[i] = oklabToSrgbSafe(gridLab[i]);
    }
    return lut;
}

Lut3D buildIdentityLut(int lutSize) {
    Lut3D lut;
    lut.size = std::max(9, std::min(33, lutSize));
    const int N = lut.size;
    const float inv = 1.0f / static_cast<float>(N - 1);
    lut.data.resize(static_cast<size_t>(N * N * N));
    for (int b = 0; b < N; ++b) {
        for (int g = 0; g < N; ++g) {
            for (int r = 0; r < N; ++r) {
                lut.data[static_cast<size_t>((b * N + g) * N + r)] = cv::Vec3f(r * inv, g * inv, b * inv);
            }
        }
    }
    return lut;
}

cv::Mat renderSkinMaskPreview(const cv::Mat& srcRgb32f, const SkinToneParams& sp,
                              const cv::Mat& peopleMatte32f) {
    if (srcRgb32f.empty()) return {};
    const int w = srcRgb32f.cols;
    const int h = srcRgb32f.rows;
    const bool usePpl = (sp.aiPeopleOnly && !peopleMatte32f.empty() &&
                         peopleMatte32f.cols == w && peopleMatte32f.rows == h);
    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = srcRgb32f.ptr<cv::Vec3f>(y);
            const float* pRow     = usePpl ? peopleMatte32f.ptr<float>(y) : nullptr;
            cv::Vec3f* oRow       = out.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) {
                float gate = usePpl ? clamp01(pRow[x]) : 1.0f;
                float ws = computeSkinProbabilityOklab(srgbToOklab(sRow[x])) * gate;
                float lum = 0.2126f * sRow[x][0] + 0.7152f * sRow[x][1] + 0.0722f * sRow[x][2];
                // Show desaturated background + warm rose-gold highlight on detected skin pixels
                cv::Vec3f mono(lum * 0.55f, lum * 0.55f, lum * 0.55f);
                cv::Vec3f hi(std::min(1.0f, sRow[x][0] * 1.15f + 0.12f),
                             sRow[x][1] * 0.85f + 0.04f,
                             sRow[x][2] * 0.75f);
                oRow[x] = mono * (1.0f - ws) + hi * ws;
            }
        }
    });
    return out;
}

cv::Mat applyPaletteLut(const cv::Mat& srcRgb32f, const Lut3D& lut,
                        const PaletteParams& p, const cv::Mat& peopleMatte32f) {
    if (srcRgb32f.empty() || !lut.valid()) return srcRgb32f.clone();
    const int w = srcRgb32f.cols;
    const int h = srcRgb32f.rows;
    const float lumaAmt   = clamp01(p.lumaStrength);
    const float chromaAmt = clamp01(p.chromaStrength);
    const float mixAmt    = clamp01(p.masterMix);
    const float pplProt   = clamp01(p.protectPeople);
    const bool skinActive = p.skin.isActive();
    const bool hasPplMat  = (!peopleMatte32f.empty() && peopleMatte32f.cols == w && peopleMatte32f.rows == h);
    const bool needPerPixelPpl = (hasPplMat && (pplProt > 0.001f || (skinActive && p.skin.aiPeopleOnly)));

    // Pre-bake Background LUT (ppl=0) AND optional People LUT (ppl=1) -> ZERO per-pixel Oklab/pow/cbrt!
    Lut3D bakedBg = lut;
    Lut3D bakedPpl;
    {
        const int N = lut.size;
        const float inv = 1.0f / static_cast<float>(N - 1);
        const bool bakeSkinInBg = (skinActive && (!needPerPixelPpl || !p.skin.aiPeopleOnly));
        const float pplChroma = chromaAmt * (1.0f - 0.78f * pplProt);
        const float pplLuma   = lumaAmt   * (1.0f - 0.25f * pplProt);
        if (needPerPixelPpl) bakedPpl = lut;
        for (int b = 0; b < N; ++b) {
            for (int g = 0; g < N; ++g) {
                for (int r = 0; r < N; ++r) {
                    size_t id = static_cast<size_t>((b * N + g) * N + r);
                    cv::Vec3f orig(r * inv, g * inv, b * inv);
                    cv::Vec3f cBg = blendLumaChroma(orig, lut.data[id], lumaAmt, chromaAmt, 1.0f);
                    if (bakeSkinInBg) cBg = applySkinTonePerfectorSrgb(cBg, p.skin, 1.0f);
                    bakedBg.data[id] = orig * (1.0f - mixAmt) + cBg * mixAmt;
                    if (needPerPixelPpl) {
                        cv::Vec3f cP = blendLumaChroma(orig, lut.data[id], pplLuma, pplChroma, 1.0f);
                        if (skinActive) cP = applySkinTonePerfectorSrgb(cP, p.skin, 1.0f);
                        bakedPpl.data[id] = orig * (1.0f - mixAmt) + cP * mixAmt;
                    }
                }
            }
        }
    }

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = srcRgb32f.ptr<cv::Vec3f>(y);
            const float* pRow     = needPerPixelPpl ? peopleMatte32f.ptr<float>(y) : nullptr;
            cv::Vec3f* oRow       = out.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) {
                if (!needPerPixelPpl) {
                    oRow[x] = sampleLutTrilinear(bakedBg, sRow[x]);
                } else {
                    float ppl = clamp01(pRow[x]);
                    if (ppl <= 0.002f) {
                        oRow[x] = sampleLutTrilinear(bakedBg, sRow[x]);
                    } else if (ppl >= 0.998f) {
                        oRow[x] = sampleLutTrilinear(bakedPpl, sRow[x]);
                    } else {
                        cv::Vec3f c0 = sampleLutTrilinear(bakedBg, sRow[x]);
                        cv::Vec3f c1 = sampleLutTrilinear(bakedPpl, sRow[x]);
                        oRow[x] = c0 * (1.0f - ppl) + c1 * ppl;
                    }
                }
            }
        }
    });
    return out;
}

void applyPaletteDirectOfx(const uint8_t* srcData, int srcRowBytes,
                           uint8_t* dstData, int dstRowBytes,
                           PixelDepth depth, int w, int h, bool flipY,
                           const Lut3D& lut, const PaletteParams& p,
                           int viewMode,
                           const GuidedCoeffs* guidedPeople) {
    if (!lut.valid() || w <= 0 || h <= 0) {
        copyOfxPassThrough(srcData, srcRowBytes, dstData, dstRowBytes, depth, w, h);
        return;
    }

    const float lumaAmt   = clamp01(p.lumaStrength);
    const float chromaAmt = clamp01(p.chromaStrength);
    const float mixAmt    = clamp01(p.masterMix);
    const float pplProt   = clamp01(p.protectPeople);
    const bool skinActive = p.skin.isActive();
    const bool hasPpl     = (guidedPeople && guidedPeople->valid());
    const bool needPpl    = hasPpl && (pplProt > 0.001f || (skinActive && p.skin.aiPeopleOnly));
    const bool hasGuideAB = needPpl && (guidedPeople->snap > 0.005f) &&
                            !guidedPeople->meanA.empty() && !guidedPeople->meanB.empty();

    // Dual Pre-Baked 17^3 LUTs (Background + People) -> ~0.15ms setup, ZERO per-pixel Oklab/pow/cbrt!
    Lut3D bakedBg = lut;
    Lut3D bakedPpl;
    {
        const int N = lut.size;
        const float inv = 1.0f / static_cast<float>(N - 1);
        const bool bakeSkinInBg = (skinActive && (!needPpl || !p.skin.aiPeopleOnly));
        const float pplChroma = chromaAmt * (1.0f - 0.78f * pplProt);
        const float pplLuma   = lumaAmt   * (1.0f - 0.25f * pplProt);
        if (needPpl) bakedPpl = lut;
        for (int b = 0; b < N; ++b) {
            for (int g = 0; g < N; ++g) {
                for (int r = 0; r < N; ++r) {
                    size_t id = static_cast<size_t>((b * N + g) * N + r);
                    cv::Vec3f orig(r * inv, g * inv, b * inv);
                    cv::Vec3f cBg = blendLumaChroma(orig, lut.data[id], lumaAmt, chromaAmt, 1.0f);
                    if (bakeSkinInBg) cBg = applySkinTonePerfectorSrgb(cBg, p.skin, 1.0f);
                    bakedBg.data[id] = orig * (1.0f - mixAmt) + cBg * mixAmt;
                    if (needPpl) {
                        cv::Vec3f cP = blendLumaChroma(orig, lut.data[id], pplLuma, pplChroma, 1.0f);
                        if (skinActive) cP = applySkinTonePerfectorSrgb(cP, p.skin, 1.0f);
                        bakedPpl.data[id] = orig * (1.0f - mixAmt) + cP * mixAmt;
                    }
                }
            }
        }
    }

    // Collapse Guided People matte into ONE compact (effA, effB) pair
    cv::Mat effA, effB;
    std::vector<int> px0, px1;
    std::vector<float> pfx;
    float pScaleY = 1.0f;
    int pH = 0;
    if (needPpl) {
        if (hasGuideAB) {
            const float gSnap = guidedPeople->snap;
            const float gInvSnap = 1.0f - gSnap;
            cv::Mat rawAligned;
            if (guidedPeople->rawMatte.size() == guidedPeople->meanA.size()) {
                rawAligned = guidedPeople->rawMatte;
            } else {
                cv::resize(guidedPeople->rawMatte, rawAligned, guidedPeople->meanA.size(), 0.0, 0.0, cv::INTER_LINEAR);
            }
            effA = guidedPeople->meanA * gSnap;
            cv::addWeighted(guidedPeople->meanB, gSnap, rawAligned, gInvSnap, 0.0, effB);
        } else {
            effB = guidedPeople->rawMatte;
        }
        const int sW = effB.cols;
        pH = effB.rows;
        pScaleY = static_cast<float>(pH) / static_cast<float>(std::max(1, h));
        const float scX = static_cast<float>(sW) / static_cast<float>(std::max(1, w));
        px0.resize(w); px1.resize(w); pfx.resize(w);
        for (int x = 0; x < w; ++x) {
            float u = std::max(0.0f, std::min(static_cast<float>(sW - 1), (x + 0.5f) * scX - 0.5f));
            int i0 = static_cast<int>(u);
            px0[x] = i0; px1[x] = std::min(sW - 1, i0 + 1); pfx[x] = u - static_cast<float>(i0);
        }
    }

    const int midX = w / 2;
    const int pW = effB.empty() ? 1 : effB.cols;

    auto processRow = [&](const cv::Vec3f& orig, float ppl) -> cv::Vec3f {
        if (!needPpl || ppl <= 0.002f) {
            return sampleLutTrilinear(bakedBg, orig);
        }
        if (ppl >= 0.998f) {
            return sampleLutTrilinear(bakedPpl, orig);
        }
        cv::Vec3f c0 = sampleLutTrilinear(bakedBg, orig);
        cv::Vec3f c1 = sampleLutTrilinear(bakedPpl, orig);
        return c0 * (1.0f - ppl) + c1 * ppl;
    };

    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        std::vector<float> vA(pW), vB(pW);
        for (int y = range.start; y < range.end; ++y) {
            const int ofxY = flipY ? (h - 1 - y) : y;
            const uint8_t* sBytes = srcData + static_cast<ptrdiff_t>(ofxY) * static_cast<ptrdiff_t>(srcRowBytes);
            uint8_t* dBytes       = dstData + static_cast<ptrdiff_t>(ofxY) * static_cast<ptrdiff_t>(dstRowBytes);

            if (needPpl) {
                float pv = std::max(0.0f, std::min(static_cast<float>(pH - 1), (y + 0.5f) * pScaleY - 0.5f));
                int py0 = static_cast<int>(pv), py1 = std::min(pH - 1, py0 + 1);
                float pfy = pv - static_cast<float>(py0), pfy1 = 1.0f - pfy;
                const float* b0 = effB.ptr<float>(py0);
                const float* b1 = effB.ptr<float>(py1);
                for (int i = 0; i < pW; ++i) vB[i] = b0[i] * pfy1 + b1[i] * pfy;
                if (hasGuideAB) {
                    const float* a0 = effA.ptr<float>(py0);
                    const float* a1 = effA.ptr<float>(py1);
                    for (int i = 0; i < pW; ++i) vA[i] = a0[i] * pfy1 + a1[i] * pfy;
                }
            }

            auto evalPpl = [&](int x, const cv::Vec3f& orig) -> float {
                if (!needPpl) return 0.0f;
                int i0 = px0[x], i1 = px1[x];
                float t = pfx[x];
                float bv = vB[i0] + (vB[i1] - vB[i0]) * t;
                if (hasGuideAB) {
                    float av = vA[i0] + (vA[i1] - vA[i0]) * t;
                    float lum = 0.2126f * clamp01(orig[0]) + 0.7152f * clamp01(orig[1]) + 0.0722f * clamp01(orig[2]);
                    return clamp01(av * lum + bv);
                }
                return clamp01(bv);
            };

            const int xStart = (viewMode == 1) ? midX : 0;
            if (depth == PixelDepth::Float32) {
                const float* sF = reinterpret_cast<const float*>(sBytes);
                float* dF = reinterpret_cast<float*>(dBytes);
                if (xStart > 0) std::memcpy(dF, sF, static_cast<size_t>(xStart) * 4 * sizeof(float));
                for (int x = xStart; x < w; ++x) {
                    if (viewMode == 1 && x == midX) {
                        dF[x * 4 + 0] = 0.95f; dF[x * 4 + 1] = 0.95f; dF[x * 4 + 2] = 0.95f; dF[x * 4 + 3] = sF[x * 4 + 3];
                        continue;
                    }
                    cv::Vec3f orig(sF[x * 4 + 0], sF[x * 4 + 1], sF[x * 4 + 2]);
                    cv::Vec3f outPx = processRow(orig, evalPpl(x, orig));
                    dF[x * 4 + 0] = outPx[0]; dF[x * 4 + 1] = outPx[1]; dF[x * 4 + 2] = outPx[2]; dF[x * 4 + 3] = sF[x * 4 + 3];
                }
            } else if (depth == PixelDepth::Short16) {
                const uint16_t* sS = reinterpret_cast<const uint16_t*>(sBytes);
                uint16_t* dS = reinterpret_cast<uint16_t*>(dBytes);
                constexpr float inv = 1.0f / 65535.0f;
                if (xStart > 0) std::memcpy(dS, sS, static_cast<size_t>(xStart) * 4 * sizeof(uint16_t));
                for (int x = xStart; x < w; ++x) {
                    if (viewMode == 1 && x == midX) {
                        dS[x * 4 + 0] = 62258; dS[x * 4 + 1] = 62258; dS[x * 4 + 2] = 62258; dS[x * 4 + 3] = sS[x * 4 + 3];
                        continue;
                    }
                    cv::Vec3f orig(sS[x * 4 + 0] * inv, sS[x * 4 + 1] * inv, sS[x * 4 + 2] * inv);
                    cv::Vec3f outPx = processRow(orig, evalPpl(x, orig));
                    dS[x * 4 + 0] = static_cast<uint16_t>(clamp01(outPx[0]) * 65535.0f + 0.5f);
                    dS[x * 4 + 1] = static_cast<uint16_t>(clamp01(outPx[1]) * 65535.0f + 0.5f);
                    dS[x * 4 + 2] = static_cast<uint16_t>(clamp01(outPx[2]) * 65535.0f + 0.5f);
                    dS[x * 4 + 3] = sS[x * 4 + 3];
                }
            } else {
                constexpr float inv = 1.0f / 255.0f;
                if (xStart > 0) std::memcpy(dBytes, sBytes, static_cast<size_t>(xStart) * 4);
                for (int x = xStart; x < w; ++x) {
                    if (viewMode == 1 && x == midX) {
                        dBytes[x * 4 + 0] = 242; dBytes[x * 4 + 1] = 242; dBytes[x * 4 + 2] = 242; dBytes[x * 4 + 3] = sBytes[x * 4 + 3];
                        continue;
                    }
                    cv::Vec3f orig(sBytes[x * 4 + 0] * inv, sBytes[x * 4 + 1] * inv, sBytes[x * 4 + 2] * inv);
                    cv::Vec3f outPx = processRow(orig, evalPpl(x, orig));
                    dBytes[x * 4 + 0] = static_cast<uint8_t>(clamp01(outPx[0]) * 255.0f + 0.5f);
                    dBytes[x * 4 + 1] = static_cast<uint8_t>(clamp01(outPx[1]) * 255.0f + 0.5f);
                    dBytes[x * 4 + 2] = static_cast<uint8_t>(clamp01(outPx[2]) * 255.0f + 0.5f);
                    dBytes[x * 4 + 3] = sBytes[x * 4 + 3];
                }
            }
        }
    });
}

bool exportCubeLut(const std::string& outPath, const Lut3D& lut, const PaletteParams& p,
                   const std::string& title, std::string* outErr) {
    if (!lut.valid() || outPath.empty()) {
        if (outErr) *outErr = "No solved LUT ready to export";
        return false;
    }
    std::string finalPath = outPath;
    if (finalPath.size() < 5 || finalPath.substr(finalPath.size() - 5) != ".cube") {
        finalPath += ".cube";
    }
    std::ofstream f(finalPath, std::ios::out | std::ios::trunc);
    if (!f) {
        if (outErr) *outErr = "Could not open file for writing: " + finalPath;
        return false;
    }
    const int N = lut.size;
    const float inv = 1.0f / static_cast<float>(N - 1);
    const float lumaAmt   = clamp01(p.lumaStrength);
    const float chromaAmt = clamp01(p.chromaStrength);
    const float mixAmt    = clamp01(p.masterMix);

    f << "# Generated by Kinema Palette (OpenFX)\n";
    f << "TITLE \"" << title << "\"\n";
    f << "LUT_3D_SIZE " << N << "\n";
    f << "DOMAIN_MIN 0.0 0.0 0.0\n";
    f << "DOMAIN_MAX 1.0 1.0 1.0\n";
    f << std::fixed << std::setprecision(6);

    const bool skinActive = p.skin.isActive();
    for (int b = 0; b < N; ++b) {
        for (int g = 0; g < N; ++g) {
            for (int r = 0; r < N; ++r) {
                size_t id = static_cast<size_t>((b * N + g) * N + r);
                cv::Vec3f orig(r * inv, g * inv, b * inv);
                cv::Vec3f c = blendLumaChroma(orig, lut.data[id], lumaAmt, chromaAmt, 1.0f);
                if (skinActive) {
                    c = applySkinTonePerfectorSrgb(c, p.skin, 1.0f);
                }
                c = orig * (1.0f - mixAmt) + c * mixAmt;
                f << clamp01(c[0]) << " " << clamp01(c[1]) << " " << clamp01(c[2]) << "\n";
            }
        }
    }
    return f.good();
}

void drawReferencePiP(cv::Mat& dstRgb32f, const cv::Mat& refRgb32f) {
    if (dstRgb32f.empty() || refRgb32f.empty()) return;
    const int w = dstRgb32f.cols;
    const int h = dstRgb32f.rows;
    int maxPipW = std::max(32, w / 4);
    int maxPipH = std::max(24, h / 4);
    double s = std::min(static_cast<double>(maxPipW) / refRgb32f.cols,
                        static_cast<double>(maxPipH) / refRgb32f.rows);
    int pw = std::max(16, static_cast<int>(std::lround(refRgb32f.cols * s)));
    int ph = std::max(16, static_cast<int>(std::lround(refRgb32f.rows * s)));
    int pad = std::max(8, w / 64);
    if (pw + pad * 2 >= w || ph + pad * 2 >= h) return;

    cv::Mat thumb;
    cv::resize(refRgb32f, thumb, cv::Size(pw, ph), 0.0, 0.0, cv::INTER_AREA);
    int x0 = w - pw - pad;
    int y0 = pad;
    cv::rectangle(dstRgb32f, cv::Rect(x0 - 2, y0 - 2, pw + 4, ph + 4), cv::Scalar(0.95f, 0.95f, 0.95f), 2);
    thumb.copyTo(dstRgb32f(cv::Rect(x0, y0, pw, ph)));
}

void drawPaletteSwatches(cv::Mat& dstRgb32f, const std::vector<cv::Vec3f>& swatches) {
    if (dstRgb32f.empty() || swatches.empty()) return;
    const int w = dstRgb32f.cols;
    const int h = dstRgb32f.rows;
    const int n = static_cast<int>(swatches.size());
    const int barH = std::max(18, h / 14);
    const int pad  = std::max(8, h / 48);
    const int totalW = std::max(60, w / 2);
    const int xStart = (w - totalW) / 2;
    const int yStart = h - barH - pad;
    if (yStart < 4 || xStart < 4) return;

    const int swW = totalW / n;
    for (int i = 0; i < n; ++i) {
        int x0 = xStart + i * swW;
        int rw = (i == n - 1) ? (xStart + totalW - x0) : swW;
        const cv::Vec3f& c = swatches[i];
        cv::rectangle(dstRgb32f, cv::Rect(x0, yStart, rw, barH),
                      cv::Scalar(c[0], c[1], c[2]), cv::FILLED);
    }
    cv::rectangle(dstRgb32f, cv::Rect(xStart - 1, yStart - 1, totalW + 2, barH + 2),
                  cv::Scalar(0.92f, 0.92f, 0.92f), 2);
}

} // namespace kinema
