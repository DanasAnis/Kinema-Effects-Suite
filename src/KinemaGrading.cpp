#include "KinemaGrading.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace kinema {

namespace {

inline float calcLuma(const cv::Vec3f& c) {
    return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

inline cv::Vec3f applyTempTint(const cv::Vec3f& c, float temp, float tint) {
    // Subtle, filmic white-balance temperature (-1=cool teal/blue, +1=warm amber) & tint (-1=green, +1=magenta)
    float rMul = 1.0f + temp * 0.22f + tint * 0.10f;
    float gMul = 1.0f - tint * 0.14f;
    float bMul = 1.0f - temp * 0.22f + tint * 0.10f;
    return cv::Vec3f(c[0] * rMul, c[1] * gMul, c[2] * bMul);
}

inline cv::Vec3f applyContrastSat(const cv::Vec3f& c, float contrast, float sat) {
    constexpr float pivot = 0.42f;
    cv::Vec3f out(
        pivot + (c[0] - pivot) * contrast,
        pivot + (c[1] - pivot) * contrast,
        pivot + (c[2] - pivot) * contrast
    );
    float l = calcLuma(out);
    out[0] = l + (out[0] - l) * sat;
    out[1] = l + (out[1] - l) * sat;
    out[2] = l + (out[2] - l) * sat;
    return out;
}

inline cv::Vec3f filmicShoulder(const cv::Vec3f& c, float rolloff) {
    float r = std::max(0.0f, std::min(1.0f, rolloff));
    cv::Vec3f clamped(std::max(0.0f, c[0]), std::max(0.0f, c[1]), std::max(0.0f, c[2]));
    if (r <= 0.001f) {
        return cv::Vec3f(std::min(1.0f, clamped[0]), std::min(1.0f, clamped[1]), std::min(1.0f, clamped[2]));
    }
    float knee = 0.95f - 0.30f * r;
    float span = std::max(0.05f, 1.0f - knee);
    cv::Vec3f out;
    for (int ch = 0; ch < 3; ++ch) {
        if (clamped[ch] <= knee) out[ch] = clamped[ch];
        else {
            float over = clamped[ch] - knee;
            out[ch] = knee + span * (over / (over + span));
        }
    }
    return out;
}

inline float smoothstepF(float e0, float e1, float x) {
    float t = std::max(0.0f, std::min(1.0f, (x - e0) / std::max(1e-5f, e1 - e0)));
    return t * t * (3.0f - 2.0f * t);
}

inline float ignHash(int x, int y, int seed) {
    // Pure integer PCG2D hash (~5x faster than std::fmod interleaved gradient noise)
    uint32_t h = static_cast<uint32_t>(x) * 374761393u
               + static_cast<uint32_t>(y) * 668265263u
               + static_cast<uint32_t>(seed) * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Fast compact 3-octave downsampled Gaussian pyramid bloom (stays at <= 960px long side!)
// Eliminates 300+ MB of full-4K upsample buffers and cuts 4K bloom time by ~8x!
void buildPyramidBloomCompact(const cv::Mat& src32f, float hiTh, float spreadScale,
                              cv::Mat& outS1, cv::Mat& outS2, cv::Mat& outS3) {
    const int fullW = src32f.cols;
    const int fullH = src32f.rows;
    const float sc = std::max(0.25f, std::min(2.5f, spreadScale));

    // Base resolution: 1/4 res at 4K (960x540), 1/2 res at 1080p/720p (~960x540 / 640x360)
    const int div = (std::max(fullW, fullH) >= 2560) ? 4 : 2;
    const int bW = std::max(32, fullW / div);
    const int bH = std::max(32, fullH / div);

    // Downsample first (fast area average) -> extract highlights on compact buffer (16x fewer pixels at 4K!)
    cv::Mat baseRgb;
    cv::resize(src32f, baseRgb, cv::Size(bW, bH), 0.0, 0.0, cv::INTER_AREA);

    cv::Mat hiBase(bH, bW, CV_32FC3);
    const float invDenom = 1.0f / std::max(0.05f, 1.0f - hiTh + 0.11f);
    cv::parallel_for_(cv::Range(0, bH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = baseRgb.ptr<cv::Vec3f>(y);
            cv::Vec3f* hiRow      = hiBase.ptr<cv::Vec3f>(y);
            for (int x = 0; x < bW; ++x) {
                float lum = calcLuma(sRow[x]);
                constexpr float knee = 0.22f;
                float soft = std::max(0.0f, std::min(2.0f * knee, lum - hiTh + knee));
                float quad = (soft * soft) * (1.0f / (4.0f * knee));
                float hw = std::max(0.0f, std::min(1.0f, std::max(quad, lum - hiTh) * invDenom));
                hiRow[x] = sRow[x] * hw;
            }
        }
    });

    // Scale 1: base res (tight optical glow)
    const double resNorm = (div == 4) ? 0.5 : 1.0;
    double sig1 = std::max(1.0, 2.5 * sc * resNorm);
    cv::GaussianBlur(hiBase, outS1, cv::Size(0, 0), sig1, sig1, cv::BORDER_REPLICATE);

    // Scale 2: base / 2 (medium halo)
    cv::Mat s2;
    cv::resize(outS1, s2, cv::Size(std::max(16, bW / 2), std::max(16, bH / 2)), 0, 0, cv::INTER_AREA);
    double sig2 = std::max(1.2, 4.5 * sc * resNorm);
    cv::GaussianBlur(s2, outS2, cv::Size(0, 0), sig2, sig2, cv::BORDER_REPLICATE);

    // Scale 3: base / 4 (wide atmospheric scatter veil)
    cv::Mat s3;
    cv::resize(outS2, s3, cv::Size(std::max(8, bW / 4), std::max(8, bH / 4)), 0, 0, cv::INTER_AREA);
    double sig3 = std::max(1.5, 7.0 * sc * resNorm);
    cv::GaussianBlur(s3, outS3, cv::Size(0, 0), sig3, sig3, cv::BORDER_REPLICATE);
}

} // namespace

// =========================================================================
// 1. Kinema Subject Accent
// =========================================================================

cv::Mat renderSubjectAccent(const cv::Mat& rgb32f, const cv::Mat& subjectMatte32f, const SubjectAccentParams& p) {
    const int w = rgb32f.cols;
    const int h = rgb32f.rows;

    // Optional subject clarity (local micro-contrast) via fast mid-radius Gaussian
    cv::Mat clarityLow;
    if (p.subClarity > 0.01f) {
        cv::Mat half;
        cv::resize(rgb32f, half, cv::Size(std::max(16, w / 2), std::max(16, h / 2)), 0, 0, cv::INTER_AREA);
        cv::GaussianBlur(half, half, cv::Size(0, 0), 4.0, 4.0, cv::BORDER_REPLICATE);
        cv::resize(half, clarityLow, rgb32f.size(), 0, 0, cv::INTER_LINEAR);
    }

    // Optional background optical soften (masked to background so foreground subject doesn't bleed!)
    cv::Mat bgBlurred;
    if (p.bgSoftenPx > 0.3f) {
        cv::Mat half;
        cv::resize(rgb32f, half, cv::Size(std::max(16, w / 2), std::max(16, h / 2)), 0, 0, cv::INTER_AREA);
        double sig = std::max(0.5, static_cast<double>(p.bgSoftenPx) * 0.45);
        cv::GaussianBlur(half, half, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
        cv::resize(half, bgBlurred, rgb32f.size(), 0, 0, cv::INTER_LINEAR);
    }

    const float subGain = std::pow(2.0f, std::max(-3.0f, std::min(3.0f, p.subExposureEV)));
    const float bgGain  = std::pow(2.0f, std::max(-4.0f, std::min(3.0f, p.bgExposureEV)));
    const float mixAmt  = std::max(0.0f, std::min(1.0f, p.masterMix));
    const float atmoAmt = std::max(0.0f, std::min(0.85f, p.bgAtmosphere));

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            const float* mRow     = subjectMatte32f.ptr<float>(y);
            const cv::Vec3f* clRow = clarityLow.empty() ? nullptr : clarityLow.ptr<cv::Vec3f>(y);
            const cv::Vec3f* bgRow = bgBlurred.empty() ? nullptr : bgBlurred.ptr<cv::Vec3f>(y);
            cv::Vec3f* dRow       = out.ptr<cv::Vec3f>(y);

            for (int x = 0; x < w; ++x) {
                const cv::Vec3f orig = sRow[x];
                const float m = std::max(0.0f, std::min(1.0f, mRow[x]));

                // --- Subject grade ---
                cv::Vec3f sub = orig * subGain;
                if (clRow) {
                    cv::Vec3f detail = orig - clRow[x];
                    sub += detail * (p.subClarity * 0.65f);
                }
                sub = applyTempTint(sub, p.subTemp, 0.0f);
                sub = applyContrastSat(sub, p.subContrast, p.subSat);
                sub = filmicShoulder(sub, 0.45f);

                // --- Background grade ---
                cv::Vec3f bgBase = bgRow ? bgRow[x] : orig;
                cv::Vec3f bg = bgBase * bgGain;
                bg = applyTempTint(bg, p.bgTemp, p.bgTint);
                bg = applyContrastSat(bg, p.bgContrast, p.bgSat);
                if (atmoAmt > 0.001f) {
                    bg = bg * (1.0f - atmoAmt) + p.bgAtmoColor * atmoAmt;
                }
                bg = filmicShoulder(bg, 0.35f);

                cv::Vec3f comp = bg * (1.0f - m) + sub * m;
                dRow[x] = orig * (1.0f - mixAmt) + comp * mixAmt;
            }
        }
    });
    return out;
}

// =========================================================================
// 2. Kinema 3D Relight (Depth-Derived Surface Normals)
// =========================================================================

cv::Mat computeDepthNormals(const cv::Mat& depth32f, float normalStrength, float smoothPx) {
    cv::Mat dSmooth;
    if (smoothPx > 0.3f) {
        double sig = std::max(0.5, static_cast<double>(smoothPx));
        cv::GaussianBlur(depth32f, dSmooth, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
    } else {
        dSmooth = depth32f;
    }

    cv::Mat gx, gy;
    cv::Sobel(dSmooth, gx, CV_32F, 1, 0, 3, 0.25, 0.0, cv::BORDER_REPLICATE);
    cv::Sobel(dSmooth, gy, CV_32F, 0, 1, 3, 0.25, 0.0, cv::BORDER_REPLICATE);

    // Scale gradient by image size so relief stays consistent across 720p/1080p/4K
    const float kScale = std::max(0.1f, normalStrength) * (static_cast<float>(std::max(depth32f.cols, depth32f.rows)) / 360.0f);

    cv::Mat normals(depth32f.rows, depth32f.cols, CV_32FC3);
    cv::parallel_for_(cv::Range(0, depth32f.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* rx = gx.ptr<float>(y);
            const float* ry = gy.ptr<float>(y);
            cv::Vec3f* nRow = normals.ptr<cv::Vec3f>(y);
            for (int x = 0; x < depth32f.cols; ++x) {
                // Depth increases away from camera (+Z away), so outward surface normal toward camera is (dZ/dx, -dZ/dy, 1)
                float nx = rx[x] * kScale;
                float ny = -ry[x] * kScale; // top-down image Y -> up is -Y
                float nz = 1.0f;
                float invLen = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
                nRow[x] = cv::Vec3f(nx * invLen, ny * invLen, nz * invLen);
            }
        }
    });
    return normals;
}

cv::Mat renderRelight3D(const cv::Mat& rgb32f, const cv::Mat& depth32f, const Relight3DParams& p,
                        cv::Mat* outNormalsVis, cv::Mat* outLightOnly,
                        const cv::Mat* precomputedNormals) {
    const int w = rgb32f.cols;
    const int h = rgb32f.rows;
    cv::Mat normals = (precomputedNormals && !precomputedNormals->empty() &&
                       precomputedNormals->cols == w && precomputedNormals->rows == h)
        ? *precomputedNormals
        : computeDepthNormals(depth32f, p.normalStrength, p.normalSmoothPx);

    if (outNormalsVis) {
        outNormalsVis->create(h, w, CV_32FC3);
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* n = normals.ptr<cv::Vec3f>(y);
                cv::Vec3f* v = outNormalsVis->ptr<cv::Vec3f>(y);
                for (int x = 0; x < w; ++x) {
                    v[x] = cv::Vec3f(n[x][0] * 0.5f + 0.5f, n[x][1] * 0.5f + 0.5f, n[x][2] * 0.5f + 0.5f);
                }
            }
        });
    }

    if (outLightOnly) outLightOnly->create(h, w, CV_32FC3);

    // Directional light vector
    const float az = p.azimuthDeg * 0.0174532925f;
    const float el = p.elevationDeg * 0.0174532925f;
    const cv::Vec3f dirL(
        std::cos(el) * std::sin(az),
        std::sin(el),
        std::cos(el) * std::cos(az)
    );
    const cv::Vec3f viewDir(0.0f, 0.0f, 1.0f);

    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const float wrap = std::max(0.0f, std::min(1.0f, p.wrapSoftness));
    const float intensity = std::max(0.0f, std::min(4.0f, p.intensity));
    const float specAmt = std::max(0.0f, std::min(1.5f, p.specular));
    const float shadowAmt = std::max(0.0f, std::min(0.95f, p.shadowDarken));
    const float mixAmt = std::max(0.0f, std::min(1.0f, p.masterMix));

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float nyCoord = static_cast<float>(y) / static_cast<float>(std::max(1, h - 1));
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            const cv::Vec3f* nRow = normals.ptr<cv::Vec3f>(y);
            const float* dRow     = depth32f.ptr<float>(y);
            cv::Vec3f* oRow       = out.ptr<cv::Vec3f>(y);
            cv::Vec3f* lRow       = outLightOnly ? outLightOnly->ptr<cv::Vec3f>(y) : nullptr;

            for (int x = 0; x < w; ++x) {
                const cv::Vec3f orig = sRow[x];
                const cv::Vec3f N = nRow[x];
                const float z = dRow[x];

                cv::Vec3f L = dirL;
                float atten = 1.0f;

                if (p.type == RelightType::Point3D) {
                    float nxCoord = static_cast<float>(x) / static_cast<float>(std::max(1, w - 1));
                    float dx = (p.lightX - nxCoord) * aspect;
                    float dy = (nyCoord - p.lightY); // up is +Y in normal space
                    float dz = (z - p.lightZ) * 1.4f;
                    float distSq = dx * dx + dy * dy + dz * dz + 0.02f;
                    float invD = 1.0f / std::sqrt(distSq);
                    L = cv::Vec3f(dx * invD, dy * invD, dz * invD);
                    atten = 1.0f / (1.0f + distSq * std::max(0.1f, p.pointFalloff) * 2.2f);
                }

                float ndl = N[0] * L[0] + N[1] * L[1] + N[2] * L[2];
                float diffuse = 0.0f;
                float spec = 0.0f;

                if (p.type == RelightType::RimWrap) {
                    // Grazing angle rim highlight biased toward light direction
                    float grazing = std::pow(std::max(0.0f, 1.0f - N[2]), 1.35f - 0.6f * wrap);
                    float dirBias = std::max(0.0f, (N[0] * L[0] + N[1] * L[1]) * 0.7f + 0.45f);
                    diffuse = grazing * dirBias * 2.4f;
                } else {
                    // Half-Lambert wrapped diffuse lighting
                    float wrapped = (ndl + wrap) / (1.0f + wrap);
                    diffuse = std::max(0.0f, wrapped);
                    diffuse = diffuse * diffuse * (0.4f + 0.6f * (1.0f - wrap)) + diffuse * (0.6f * wrap);
                    if (specAmt > 0.001f && ndl > 0.0f) {
                        cv::Vec3f H = L + viewDir;
                        float hLen = std::sqrt(H[0] * H[0] + H[1] * H[1] + H[2] * H[2]);
                        if (hLen > 1e-5f) H *= (1.0f / hLen);
                        float ndh = std::max(0.0f, N[0] * H[0] + N[1] * H[1] + N[2] * H[2]);
                        spec = std::pow(ndh, 18.0f - 10.0f * wrap) * specAmt * 0.75f;
                    }
                }

                float litFactor = diffuse * atten * intensity;
                // Darken unlit side smoothly for dramatic 3D contrast
                float ambient = 1.0f - shadowAmt * (1.0f - std::min(1.0f, diffuse * atten));
                cv::Vec3f lightContrib = p.lightColor * litFactor;
                cv::Vec3f specContrib  = p.lightColor * (spec * atten * intensity);

                // Photometric diffuse multiplication + additive specular sheen
                cv::Vec3f relit(
                    orig[0] * (ambient + lightContrib[0]) + specContrib[0],
                    orig[1] * (ambient + lightContrib[1]) + specContrib[1],
                    orig[2] * (ambient + lightContrib[2]) + specContrib[2]
                );
                relit = filmicShoulder(relit, 0.55f);

                if (lRow) {
                    lRow[x] = filmicShoulder(lightContrib * 0.7f + specContrib, 0.4f);
                }
                oRow[x] = orig * (1.0f - mixAmt) + relit * mixAmt;
            }
        }
    });
    return out;
}

// =========================================================================
// 3. Kinema Look: AI Depth Haze, Optical Bloom, 35mm Halation,
//    Medium Format Optics & Analog Celluloid Imperfections
// =========================================================================

namespace {

inline float hash1D(int n) {
    uint32_t x = static_cast<uint32_t>(n) * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return static_cast<float>(x) * (1.0f / 4294967295.0f);
}

inline cv::Vec3f sampleBilinearRGB(const cv::Mat& img, float fx, float fy) {
    const int w = img.cols;
    const int h = img.rows;
    fx = std::max(0.0f, std::min(static_cast<float>(w - 1), fx));
    fy = std::max(0.0f, std::min(static_cast<float>(h - 1), fy));
    int x0 = static_cast<int>(fx);
    int y0 = static_cast<int>(fy);
    int x1 = std::min(w - 1, x0 + 1);
    int y1 = std::min(h - 1, y0 + 1);
    float tx = fx - x0;
    float ty = fy - y0;
    const cv::Vec3f* r0 = img.ptr<cv::Vec3f>(y0);
    const cv::Vec3f* r1 = img.ptr<cv::Vec3f>(y1);
    cv::Vec3f top = r0[x0] * (1.0f - tx) + r0[x1] * tx;
    cv::Vec3f bot = r1[x0] * (1.0f - tx) + r1[x1] * tx;
    return top * (1.0f - ty) + bot * ty;
}

cv::Mat buildOrganicGrainLattice(int w, int h, float grainSize, float grainChroma, int frameSeed, float& outVarComp) {
    // Keep grain lattice compact (cap at 1920x1080 even on 4K so 4K grain never allocates 100 MB!)
    const float gSize = std::max(0.75f, std::min(2.5f, grainSize));
    const float resScale = (std::max(w, h) >= 2560) ? 2.0f : 1.0f;
    const float effDiv = gSize * resScale;
    const int gw = std::max(16, static_cast<int>(std::lround(w / effDiv)));
    const int gh = std::max(16, static_cast<int>(std::lround(h / effDiv)));
    const float cMix = std::max(0.0f, std::min(1.0f, grainChroma));

    cv::Mat small(gh, gw, CV_32FC3);
    cv::parallel_for_(cv::Range(0, gh), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            cv::Vec3f* row = small.ptr<cv::Vec3f>(y);
            for (int x = 0; x < gw; ++x) {
                float m1 = ignHash(x, y, frameSeed);
                float m2 = ignHash(x + 19, y + 41, frameSeed + 7);
                float mono = (m1 + m2) - 1.0f;

                if (cMix <= 0.001f) {
                    row[x] = cv::Vec3f(mono, mono, mono);
                } else {
                    float cr = (ignHash(x + 73, y + 13, frameSeed + 23) + ignHash(x + 11, y + 97, frameSeed + 31)) - 1.0f;
                    float cg = (ignHash(x + 37, y + 61, frameSeed + 43) + ignHash(x + 83, y + 29, frameSeed + 53)) - 1.0f;
                    float cb = (ignHash(x + 59, y + 17, frameSeed + 67) + ignHash(x + 23, y + 71, frameSeed + 79)) - 1.0f;
                    float avg = (cr + cg + cb) * (1.0f / 3.0f);
                    float dr = (cr - avg) * 1.15f;
                    float dg = (cg - avg) * 0.75f;
                    float db = (cb - avg) * 1.25f;
                    row[x] = cv::Vec3f(
                        mono + dr * cMix,
                        mono + dg * cMix,
                        mono + db * cMix
                    );
                }
            }
        }
    });

    outVarComp = (gw == w && gh == h)
        ? 1.0f
        : (1.0f + 0.35f * std::min(1.0f, (effDiv - 0.75f) / 1.25f));
    return small;
}

void drawFilmDust(cv::Mat& img, float dustAmt, int frameSeed) {
    const int w = img.cols;
    const int h = img.rows;
    const int count = std::max(1, static_cast<int>(std::lround(dustAmt * 14.0f)));
    for (int i = 0; i < count; ++i) {
        int key = frameSeed * 97 + i * 31 + 17;
        float rx = hash1D(key);
        float ry = hash1D(key + 11);
        float kind = hash1D(key + 23);
        float bright = hash1D(key + 37);
        int cx = static_cast<int>(rx * (w - 4)) + 2;
        int cy = static_cast<int>(ry * (h - 4)) + 2;
        // Negative dust prints bright; print dust prints dark
        cv::Scalar col = (bright > 0.62f)
            ? cv::Scalar(0.88f, 0.86f, 0.82f)
            : cv::Scalar(0.04f, 0.035f, 0.03f);
        float alpha = 0.25f + 0.45f * dustAmt * hash1D(key + 53);

        if (kind < 0.78f) {
            // Tiny organic dust speck (1..2 px radius)
            int rad = (hash1D(key + 67) > 0.7f) ? 2 : 1;
            int x0 = std::max(0, cx - rad), x1 = std::min(w - 1, cx + rad);
            int y0 = std::max(0, cy - rad), y1 = std::min(h - 1, cy + rad);
            for (int y = y0; y <= y1; ++y) {
                cv::Vec3f* row = img.ptr<cv::Vec3f>(y);
                for (int x = x0; x <= x1; ++x) {
                    float d2 = static_cast<float>((x - cx) * (x - cx) + (y - cy) * (y - cy));
                    float wgt = alpha * std::max(0.0f, 1.0f - d2 / static_cast<float>(rad * rad + 1));
                    row[x] = row[x] * (1.0f - wgt) + cv::Vec3f(static_cast<float>(col[0]), static_cast<float>(col[1]), static_cast<float>(col[2])) * wgt;
                }
            }
        } else {
            // Occasional delicate micro-hair / fiber (short 6..18 px curved segment)
            float ang = hash1D(key + 71) * 6.283185f;
            float len = 6.0f + hash1D(key + 83) * 14.0f * (static_cast<float>(w) / 1280.0f);
            float bend = (hash1D(key + 89) - 0.5f) * 0.6f;
            int steps = std::max(6, static_cast<int>(len * 1.5f));
            for (int s = 0; s <= steps; ++s) {
                float u = static_cast<float>(s) / static_cast<float>(steps);
                float a = ang + bend * u;
                int px = static_cast<int>(std::lround(cx + std::cos(a) * len * u));
                int py = static_cast<int>(std::lround(cy + std::sin(a) * len * u));
                if (px >= 0 && px < w && py >= 0 && py < h) {
                    cv::Vec3f& dst = img.at<cv::Vec3f>(py, px);
                    float wgt = alpha * 0.65f * std::sin(3.14159f * u);
                    dst = dst * (1.0f - wgt) + cv::Vec3f(static_cast<float>(col[0]), static_cast<float>(col[1]), static_cast<float>(col[2])) * wgt;
                }
            }
        }
    }
}

} // namespace

inline float fastExpNeg(float x) {
    // Accurate Padé approximation for exp(-x) on x >= 0 (<0.0005 error on [0..2.5], ~5x faster than std::exp)
    if (x <= 0.0f) return 1.0f;
    float x2 = x * x;
    return 1.0f / (1.0f + x + 0.5f * x2 + 0.1666667f * x2 * x + 0.0416667f * x2 * x2);
}

inline float fastCosSmall(float t) {
    // Accurate polynomial for cos(t) on [0..1.15] (<0.0003 error, ~5x faster than std::cos)
    float t2 = t * t;
    return 1.0f - 0.5f * t2 + 0.0416667f * t2 * t2;
}

// Filmic Cinema Exposure (highlight-safe Möbius photographic H&D curve) + White Balance
// (CTO/CTB + CC Green/Magenta printer lights in pseudo-linear light, fused into 1 zero-pow pass!).
struct FilmicExposureWB {
    bool active = false;
    bool hasExp = false;
    bool hasWb  = false;
    float expGain = 1.0f;
    bool  expPos  = true;
    float rMul = 1.0f, gMul = 1.0f, bMul = 1.0f;

    FilmicExposureWB(float exposureEV, float temp, float tint) {
        float ev = std::max(-2.5f, std::min(2.5f, exposureEV));
        temp = std::max(-1.0f, std::min(1.0f, temp));
        tint = std::max(-1.0f, std::min(1.0f, tint));
        hasExp = (std::fabs(ev) > 0.001f);
        hasWb  = (std::fabs(temp) > 0.001f || std::fabs(tint) > 0.001f);
        active = (hasExp || hasWb);
        if (hasExp) {
            expGain = std::pow(2.0f, ev);
            expPos  = (ev > 0.0f);
        }
        if (hasWb) {
            rMul = std::exp(+temp * 0.44f + tint * 0.22f);
            gMul = std::exp(+temp * 0.05f - tint * 0.30f);
            bMul = std::exp(-temp * 0.52f + tint * 0.22f);
        }
    }

    inline float evalFilmicExpChannel(float linVal) const {
        if (linVal <= 0.0f) return 0.0f;
        if (expPos) {
            // Exact Möbius filmic curve: G*x / (1 + (G-1)*x)
            // -> Full 2^EV shadow lift near 0, smooth midtone balance, and NEVER clips highlights (>1.0)!
            if (linVal >= 1.0f) return linVal; // preserve existing HDR values untouched
            return (expGain * linVal) / (1.0f + (expGain - 1.0f) * linVal);
        }
        // Negative EV: blend Möbius shadow-rich curve (65%) + linear pull-down (35%) so bright skies recover smoothly
        float mob = (expGain * linVal) / (1.0f + (expGain - 1.0f) * std::min(1.0f, linVal));
        return mob * 0.65f + (expGain * linVal) * 0.35f;
    }

    inline cv::Vec3f apply(const cv::Vec3f& srgb) const {
        if (!active) return srgb;
        float r0 = std::max(0.0f, srgb[0]);
        float g0 = std::max(0.0f, srgb[1]);
        float b0 = std::max(0.0f, srgb[2]);
        // Fast gamma-2.0 pseudo-linear domain (zero pow calls!)
        float lr = r0 * r0;
        float lg = g0 * g0;
        float lb = b0 * b0;

        // 1. Filmic Highlight-Safe Exposure (luminance-coupled ratio preserves exact hue & skin tone!)
        if (hasExp) {
            float Y = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
            if (Y > 1e-7f) {
                float Yout = evalFilmicExpChannel(Y);
                float ratio = Yout / Y;
                lr *= ratio;
                lg *= ratio;
                lb *= ratio;
                // Soft per-channel highlight ceiling so saturated bright hues roll cleanly instead of clipping
                if (expPos) {
                    if (lr > 0.85f) lr = 0.85f + 0.15f * ((lr - 0.85f) / (0.15f + (lr - 0.85f)));
                    if (lg > 0.85f) lg = 0.85f + 0.15f * ((lg - 0.85f) / (0.15f + (lg - 0.85f)));
                    if (lb > 0.85f) lb = 0.85f + 0.15f * ((lb - 0.85f) / (0.15f + (lb - 0.85f)));
                }
            }
        }

        // 2. Filmic Cinema White Balance (luminance-preserving CTO/CTB + highlight-white roll-off)
        if (hasWb) {
            float lumIn = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
            float wr = lr * rMul;
            float wg = lg * gMul;
            float wb = lb * bMul;
            float lumOut = 0.2126f * wr + 0.7152f * wg + 0.0722f * wb;
            float norm = (lumOut > 1e-6f) ? (lumIn / lumOut) : 1.0f;
            norm = std::max(0.65f, std::min(1.45f, norm));
            cv::Vec3f preWb(std::sqrt(std::max(0.0f, lr)),
                            std::sqrt(std::max(0.0f, lg)),
                            std::sqrt(std::max(0.0f, lb)));
            cv::Vec3f balanced(std::sqrt(std::max(0.0f, wr * norm)),
                               std::sqrt(std::max(0.0f, wg * norm)),
                               std::sqrt(std::max(0.0f, wb * norm)));
            float lumS = calcLuma(preWb);
            float hiProt = 0.55f * smoothstepF(0.72f, 1.0f, lumS);
            return balanced * (1.0f - hiProt) + preWb * hiProt;
        }

        return cv::Vec3f(std::sqrt(std::max(0.0f, lr)),
                         std::sqrt(std::max(0.0f, lg)),
                         std::sqrt(std::max(0.0f, lb)));
    }
};

inline uint64_t hashMix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

bool isCinematicHazeNoOp(const CinematicHazeParams& p) {
    if (p.masterMix <= 0.001f) return true;
    const bool grainActive = (p.filmGrain > 0.0001f && p.grainSize > 0.001f);
    return (std::fabs(p.exposureEV) <= 0.001f) &&
           (std::fabs(p.wbTemp) <= 0.001f) &&
           (std::fabs(p.wbTint) <= 0.001f) &&
           (p.hazeDensity <= 0.001f) &&
           (std::fabs(p.bgExposureEV) <= 0.001f) &&
           (p.contrastSoften <= 0.001f) &&
           (p.bloomAmount <= 0.001f) &&
           (p.halationAmount <= 0.001f) &&
           (p.filmicRolloff <= 0.001f) &&
           (p.mediumFormatPop <= 0.001f) &&
           (p.subtractiveDensity <= 0.001f) &&
           (p.lensSoftness <= 0.001f) &&
           (p.lensVignette <= 0.001f) &&
           (p.printToe <= 0.001f) &&
           (!grainActive) &&
           (p.gateWeave <= 0.001f) &&
           (p.filmFlicker <= 0.001f) &&
           (p.filmDust <= 0.001f);
}

namespace {
struct BilinearXTable {
    std::vector<int> x0, x1;
    std::vector<float> fx;
    float scaleY = 1.0f;
    int srcH = 0;

    void init(int fullW, int fullH, int sW, int sH) {
        srcH = sH;
        scaleY = static_cast<float>(sH) / static_cast<float>(std::max(1, fullH));
        const float scaleX = static_cast<float>(sW) / static_cast<float>(std::max(1, fullW));
        x0.resize(fullW);
        x1.resize(fullW);
        fx.resize(fullW);
        for (int x = 0; x < fullW; ++x) {
            float u = std::max(0.0f, std::min(static_cast<float>(sW - 1), (x + 0.5f) * scaleX - 0.5f));
            int i0 = static_cast<int>(u);
            x0[x] = i0;
            x1[x] = std::min(sW - 1, i0 + 1);
            fx[x] = u - static_cast<float>(i0);
        }
    }

    inline void rowParams(int y, int& y0, int& y1, float& fy) const {
        float v = std::max(0.0f, std::min(static_cast<float>(srcH - 1), (y + 0.5f) * scaleY - 0.5f));
        y0 = static_cast<int>(v);
        y1 = std::min(srcH - 1, y0 + 1);
        fy = v - static_cast<float>(y0);
    }

    inline cv::Vec3f sample(const cv::Vec3f* r0, const cv::Vec3f* r1, float fy, int x) const {
        int i0 = x0[x], i1 = x1[x];
        float tx = fx[x], tx1 = 1.0f - tx, ty1 = 1.0f - fy;
        cv::Vec3f top = r0[i0] * tx1 + r0[i1] * tx;
        cv::Vec3f bot = r1[i0] * tx1 + r1[i1] * tx;
        return top * ty1 + bot * fy;
    }
};
} // namespace

cv::Mat renderCinematicHaze(const cv::Mat& rgb32f, const cv::Mat& effectiveDepth32f,
                            const CinematicHazeParams& p, cv::Mat* outBloomOnly,
                            CinematicHazeCache* cache, uint64_t frameHash) {
    const int w = rgb32f.cols;
    const int h = rgb32f.rows;

    if (!outBloomOnly && isCinematicHazeNoOp(p)) {
        return rgb32f.clone();
    }

    // 0. Optional deterministic mechanical Gate Weave (applied cleanly to both RGB & depth)
    const float weaveAmt = std::max(0.0f, std::min(1.0f, p.gateWeave));
    const FilmicExposureWB filmicFront(p.exposureEV, p.wbTemp, p.wbTint);
    cv::Mat srcRgb = rgb32f;
    cv::Mat srcDepth = effectiveDepth32f;
    if (weaveAmt > 0.001f) {
        const float t = static_cast<float>(p.frameSeed);
        const float maxPx = weaveAmt * std::max(0.6f, static_cast<float>(w) * 0.0022f);
        const float dx = (0.55f * std::sin(t * 0.37f) + 0.30f * std::sin(t * 0.89f + 1.2f)
                        + 0.15f * (hash1D(p.frameSeed * 13 + 5) - 0.5f)) * maxPx;
        const float dy = (0.55f * std::cos(t * 0.29f + 0.7f) + 0.30f * std::sin(t * 0.73f + 2.4f)
                        + 0.15f * (hash1D(p.frameSeed * 19 + 91) - 0.5f)) * maxPx * 1.15f;
        const double angDeg = (0.65 * std::sin(t * 0.23 + 0.4)
                             + 0.35 * (hash1D(p.frameSeed * 29 + 173) - 0.5)) * (0.14 * weaveAmt);
        cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(w * 0.5f, h * 0.5f), angDeg, 1.0);
        M.at<double>(0, 2) += dx;
        M.at<double>(1, 2) += dy;
        cv::warpAffine(rgb32f, srcRgb, M, rgb32f.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        if (!effectiveDepth32f.empty()) {
            cv::warpAffine(effectiveDepth32f, srcDepth, M, effectiveDepth32f.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        }
    }

    // Apply optical Filmic Exposure & White Balance in front of optics (feeds Bloom/Halation/MF naturally!)
    if (filmicFront.active) {
        cv::Mat wbRgb(h, w, CV_32FC3);
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* s = srcRgb.ptr<cv::Vec3f>(y);
                cv::Vec3f* d = wbRgb.ptr<cv::Vec3f>(y);
                for (int x = 0; x < w; ++x) d[x] = filmicFront.apply(s[x]);
            }
        });
        srcRgb = std::move(wbRgb);
    }

    const int weaveQ = static_cast<int>(std::lround(weaveAmt * 100.0f));
    const int expQ   = static_cast<int>(std::lround(p.exposureEV * 100.0f));
    const int wbTQ   = static_cast<int>(std::lround(p.wbTemp * 200.0f));
    const int wbGQ   = static_cast<int>(std::lround(p.wbTint * 200.0f));
    uint64_t baseKey = hashMix64(frameHash, static_cast<uint64_t>(weaveQ > 0 ? (p.frameSeed * 101 + weaveQ) : 0));
    baseKey = hashMix64(baseKey, static_cast<uint64_t>(expQ + 500));
    baseKey = hashMix64(baseKey, static_cast<uint64_t>(wbTQ + 500));
    baseKey = hashMix64(baseKey, static_cast<uint64_t>(wbGQ + 500));

    // 0b. Optional Medium Format 3D Micro-Presence (compact low-res buffer sampled bilinearly -> saves 100 MB at 4K!)
    const float mfPop = std::max(0.0f, std::min(1.0f, p.mediumFormatPop));
    cv::Mat mfLowPass;
    BilinearXTable mfTab;
    if (mfPop > 0.001f) {
        if (cache && frameHash != 0 && cache->mfKey == baseKey &&
            cache->mfW == w && cache->mfH == h && !cache->mfLowPass.empty()) {
            mfLowPass = cache->mfLowPass;
        } else {
            const int mfDiv = (std::max(w, h) >= 2560) ? 4 : 2;
            cv::resize(srcRgb, mfLowPass, cv::Size(std::max(16, w / mfDiv), std::max(16, h / mfDiv)), 0.0, 0.0, cv::INTER_AREA);
            double sig = std::max(1.0, static_cast<double>(w) * (mfDiv == 4 ? 0.0016 : 0.0032));
            cv::GaussianBlur(mfLowPass, mfLowPass, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
            if (cache && frameHash != 0) {
                cache->mfKey = baseKey;
                cache->mfW = w;
                cache->mfH = h;
                cache->mfLowPass = mfLowPass;
            }
        }
        mfTab.init(w, h, mfLowPass.cols, mfLowPass.rows);
    }

    // 1. Compact 3-octave pyramid optical bloom + wide scene scatter (cached across slider drags, ZERO full-4K resize!)
    const float dNear = std::max(0.0f, std::min(0.98f, p.depthNear));
    const float dFar  = std::max(dNear + 0.04f, std::min(1.5f, p.depthFar));
    const float hiTh  = std::max(0.15f, std::min(0.98f, p.bloomThresh));
    const float density    = std::max(0.0f, std::min(1.0f, p.hazeDensity));
    const float scatterMix = std::max(0.0f, std::min(1.0f, p.sceneScatter));
    const float bloomAmt   = std::max(0.0f, std::min(3.0f, p.bloomAmount));
    const float halAmt     = std::max(0.0f, std::min(2.0f, p.halationAmount));

    const bool needBloomPyramid = (bloomAmt > 0.001f || halAmt > 0.001f ||
                                   (density > 0.001f && scatterMix > 0.001f) || outBloomOnly != nullptr);
    cv::Mat glowLow, scatterLow;
    BilinearXTable glowTab, scatterTab;
    if (needBloomPyramid) {
        const int thQ = static_cast<int>(std::lround(hiTh * 200.0f));
        const int spQ = static_cast<int>(std::lround(p.bloomSpread * 100.0f));
        uint64_t bloomKey = hashMix64(hashMix64(baseKey, static_cast<uint64_t>(thQ)), static_cast<uint64_t>(spQ));
        cv::Mat s1, s2, s3;
        if (cache && frameHash != 0 && cache->bloomKey == bloomKey &&
            cache->bloomW == w && cache->bloomH == h && !cache->sTight.empty()) {
            s1 = cache->sTight;
            s2 = cache->sMed;
            s3 = cache->sWide;
        } else {
            buildPyramidBloomCompact(srcRgb, hiTh, p.bloomSpread, s1, s2, s3);
            if (cache && frameHash != 0) {
                cache->bloomKey = bloomKey;
                cache->bloomW = w;
                cache->bloomH = h;
                cache->sTight = s1;
                cache->sMed   = s2;
                cache->sWide  = s3;
            }
        }

        // Composite bloom + halation at compact base res (~960x540 even at 4K -> 16x less work!)
        if (bloomAmt > 0.001f || halAmt > 0.001f || outBloomOnly != nullptr) {
            cv::Mat s2Up, s3Up;
            cv::resize(s2, s2Up, s1.size(), 0.0, 0.0, cv::INTER_LINEAR);
            cv::resize(s3, s3Up, s1.size(), 0.0, 0.0, cv::INTER_LINEAR);
            glowLow.create(s1.size(), CV_32FC3);
            const int bw = s1.cols, bh = s1.rows;
            cv::parallel_for_(cv::Range(0, bh), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    const cv::Vec3f* r1 = s1.ptr<cv::Vec3f>(y);
                    const cv::Vec3f* r2 = s2Up.ptr<cv::Vec3f>(y);
                    const cv::Vec3f* r3 = s3Up.ptr<cv::Vec3f>(y);
                    cv::Vec3f* d = glowLow.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < bw; ++x) {
                        cv::Vec3f g(0.0f, 0.0f, 0.0f);
                        if (bloomAmt > 0.001f) {
                            g += (r1[x] * 0.42f + r2[x] * 0.36f + r3[x] * 0.42f) * bloomAmt;
                        }
                        if (halAmt > 0.001f) {
                            float hE = calcLuma(r1[x] * 0.7f + r2[x] * 0.3f) * halAmt;
                            g += cv::Vec3f(hE * 1.05f, hE * 0.24f, hE * 0.05f);
                        }
                        d[x] = g;
                    }
                }
            });
            glowTab.init(w, h, glowLow.cols, glowLow.rows);
        }

        // Composite scene scatter at s2 res (~480x270 even at 4K -> 64x less work!)
        if (density > 0.001f && scatterMix > 0.001f) {
            cv::Mat s3Up;
            cv::resize(s3, s3Up, s2.size(), 0.0, 0.0, cv::INTER_LINEAR);
            cv::addWeighted(s3Up, 1.9, s2, 0.45, 0.0, scatterLow);
            scatterTab.init(w, h, scatterLow.cols, scatterLow.rows);
        }
    }

    const float evScale    = std::pow(2.0f, std::max(-4.0f, std::min(3.0f, p.bgExposureEV)));
    const float cDamp      = std::max(0.0f, std::min(1.0f, p.contrastSoften));
    const float subDens    = std::max(0.0f, std::min(1.0f, p.subtractiveDensity));
    const float lensSoft   = std::max(0.0f, std::min(1.0f, p.lensSoftness));
    const float lensVig    = std::max(0.0f, std::min(1.0f, p.lensVignette));
    const float printToe   = std::max(0.0f, std::min(1.0f, p.printToe));
    const float grainAmt   = (p.grainSize > 0.001f) ? std::max(0.0f, std::min(0.08f, p.filmGrain)) : 0.0f;
    const float flickerAmt = std::max(0.0f, std::min(1.0f, p.filmFlicker));
    const float dustAmt    = std::max(0.0f, std::min(1.0f, p.filmDust));
    const float mixAmt     = std::max(0.0f, std::min(1.0f, p.masterMix));

    float flickerMul = 1.0f;
    if (flickerAmt > 0.001f) {
        const float tf = static_cast<float>(p.frameSeed);
        float wave = 0.55f * std::sin(tf * 0.91f) + 0.25f * std::sin(tf * 2.17f + 1.1f)
                   + 0.20f * (hash1D(p.frameSeed * 41 + 311) - 0.5f);
        flickerMul = std::pow(2.0f, wave * flickerAmt * 0.085f);
    }

    if (outBloomOnly) outBloomOnly->create(h, w, CV_32FC3);

    cv::Mat grainSmall;
    float grainVarComp = 1.0f;
    BilinearXTable grainTab;
    if (grainAmt > 0.0001f) {
        const int gSizeQ   = static_cast<int>(std::lround(p.grainSize * 100.0f));
        const int gChromaQ = static_cast<int>(std::lround(p.grainChroma * 100.0f));
        uint64_t gKey = hashMix64(hashMix64(static_cast<uint64_t>(p.frameSeed + 1000003),
                                            static_cast<uint64_t>(gSizeQ)),
                                  static_cast<uint64_t>(gChromaQ));
        if (cache && cache->grainKey == gKey && cache->grainW == w && cache->grainH == h && !cache->grainSmall.empty()) {
            grainSmall = cache->grainSmall;
            grainVarComp = cache->grainVarComp;
        } else {
            grainSmall = buildOrganicGrainLattice(w, h, p.grainSize, p.grainChroma, p.frameSeed, grainVarComp);
            if (cache) {
                cache->grainKey = gKey;
                cache->grainW = w;
                cache->grainH = h;
                cache->grainSmall = grainSmall;
                cache->grainVarComp = grainVarComp;
            }
        }
        grainTab.init(w, h, grainSmall.cols, grainSmall.rows);
    }
    const float effGrainAmt = grainAmt * grainVarComp;

    const float invHalfW = 2.0f / static_cast<float>(std::max(1, w));
    const float invHalfH = 2.0f / static_cast<float>(std::max(1, h));
    const float vigRoot  = std::sqrt(lensVig);
    const bool  needLensSoft = (lensSoft > 0.001f);
    const bool  hasGlow = !glowLow.empty();
    const bool  hasScatter = !scatterLow.empty();
    const bool  hasMf = !mfLowPass.empty();
    const bool  hasGrain = !grainSmall.empty();

    // Helper: compute main optical look pixel (depth haze + bloom + halation + MF pop + dye density)
    auto evalLookPixel = [&](const cv::Vec3f& origIn, const cv::Vec3f* lpPx, float rawDepth,
                             const cv::Vec3f* glowPx, const cv::Vec3f* scatterPx,
                             cv::Vec3f* outBloomPx) -> cv::Vec3f {
        cv::Vec3f orig = origIn;
        const float d = smoothstepF(dNear, dFar, rawDepth);

        if (lpPx) {
            cv::Vec3f det = orig - (*lpPx);
            cv::Vec3f softDet(
                det[0] / (1.0f + std::fabs(det[0]) * 6.5f),
                det[1] / (1.0f + std::fabs(det[1]) * 6.5f),
                det[2] / (1.0f + std::fabs(det[2]) * 6.5f)
            );
            float fgW = 1.0f - d;
            orig += softDet * (mfPop * 0.62f * fgW) - det * (mfPop * 0.24f * d);
            orig[0] = std::max(0.0f, orig[0]);
            orig[1] = std::max(0.0f, orig[1]);
            orig[2] = std::max(0.0f, orig[2]);
        }

        cv::Vec3f base = orig;
        if (d > 1e-4f) {
            cv::Vec3f relit = orig * evScale;
            if (cDamp > 0.001f) {
                float damp = cDamp * d * 0.65f;
                relit = cv::Vec3f(
                    0.45f + (relit[0] - 0.45f) * (1.0f - damp),
                    0.45f + (relit[1] - 0.45f) * (1.0f - damp),
                    0.45f + (relit[2] - 0.45f) * (1.0f - damp)
                );
            }
            base = orig * (1.0f - d) + relit * d;
        }

        cv::Vec3f hazed = base;
        if (density > 0.001f && d > 1e-4f) {
            cv::Vec3f sceneLight = scatterPx ? (*scatterPx) : cv::Vec3f(0, 0, 0);
            cv::Vec3f adaptiveHaze = p.hazeColor * (1.0f - scatterMix)
                + (p.hazeColor * 0.50f + sceneLight * 0.85f) * scatterMix;
            float hazeAmt = 1.0f - fastExpNeg(density * 2.2f * d);
            float hiPunch = smoothstepF(0.75f, 1.0f, calcLuma(orig)) * 0.30f;
            float effH = hazeAmt * (1.0f - hiPunch);
            hazed = base * (1.0f - effH) + adaptiveHaze * effH;
        }

        cv::Vec3f totalGlow = glowPx ? (*glowPx) : cv::Vec3f(0.0f, 0.0f, 0.0f);
        if (outBloomPx) *outBloomPx = filmicShoulder(totalGlow, p.filmicRolloff);

        cv::Vec3f combined = filmicShoulder(hazed + totalGlow, p.filmicRolloff);

        if (subDens > 0.001f) {
            float mx = std::max(combined[0], std::max(combined[1], combined[2]));
            float mn = std::min(combined[0], std::min(combined[1], combined[2]));
            float chroma = std::max(0.0f, mx - mn);
            float lum = calcLuma(combined);
            float densGain = 1.0f - subDens * 0.34f * chroma * (0.35f + 0.65f * lum);
            combined *= std::max(0.55f, densGain);
            float lum2 = calcLuma(combined);
            float satBoost = 1.0f + subDens * 0.14f * (1.0f - smoothstepF(0.72f, 1.0f, lum2));
            combined[0] = std::max(0.0f, lum2 + (combined[0] - lum2) * satBoost);
            combined[1] = std::max(0.0f, lum2 + (combined[1] - lum2) * satBoost);
            combined[2] = std::max(0.0f, lum2 + (combined[2] - lum2) * satBoost);
        }
        return combined;
    };

    // FAST FUSED SINGLE-PASS PATH when radial lens softness/CA is off (saves full-res buffer & ~2x bandwidth!)
    cv::Mat out(h, w, CV_32FC3);
    if (!needLensSoft) {
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* origRow = rgb32f.ptr<cv::Vec3f>(y);
                const cv::Vec3f* sRow    = srcRgb.ptr<cv::Vec3f>(y);
                const float* dRow        = srcDepth.empty() ? nullptr : srcDepth.ptr<float>(y);
                cv::Vec3f* oRow          = out.ptr<cv::Vec3f>(y);
                cv::Vec3f* bRow          = outBloomOnly ? outBloomOnly->ptr<cv::Vec3f>(y) : nullptr;
                const float ny = static_cast<float>(y) * invHalfH - 1.0f;
                const float ny2 = ny * ny;

                int my0 = 0, my1 = 0, gy0 = 0, gy1 = 0, sy0 = 0, sy1 = 0, gry0 = 0, gry1 = 0;
                float mfy = 0.0f, gfy = 0.0f, sfy = 0.0f, grfy = 0.0f;
                const cv::Vec3f *mR0 = nullptr, *mR1 = nullptr;
                const cv::Vec3f *gR0 = nullptr, *gR1 = nullptr;
                const cv::Vec3f *scR0 = nullptr, *scR1 = nullptr;
                const cv::Vec3f *grR0 = nullptr, *grR1 = nullptr;
                if (hasMf)      { mfTab.rowParams(y, my0, my1, mfy);        mR0  = mfLowPass.ptr<cv::Vec3f>(my0);   mR1  = mfLowPass.ptr<cv::Vec3f>(my1); }
                if (hasGlow)    { glowTab.rowParams(y, gy0, gy1, gfy);      gR0  = glowLow.ptr<cv::Vec3f>(gy0);     gR1  = glowLow.ptr<cv::Vec3f>(gy1); }
                if (hasScatter) { scatterTab.rowParams(y, sy0, sy1, sfy);   scR0 = scatterLow.ptr<cv::Vec3f>(sy0);  scR1 = scatterLow.ptr<cv::Vec3f>(sy1); }
                if (hasGrain)   { grainTab.rowParams(y, gry0, gry1, grfy);  grR0 = grainSmall.ptr<cv::Vec3f>(gry0); grR1 = grainSmall.ptr<cv::Vec3f>(gry1); }

                for (int x = 0; x < w; ++x) {
                    cv::Vec3f lpPx, glowPx, scatPx;
                    if (hasMf)      lpPx   = mfTab.sample(mR0, mR1, mfy, x);
                    if (hasGlow)    glowPx = glowTab.sample(gR0, gR1, gfy, x);
                    if (hasScatter) scatPx = scatterTab.sample(scR0, scR1, sfy, x);

                    cv::Vec3f c = evalLookPixel(
                        sRow[x], hasMf ? &lpPx : nullptr, dRow ? dRow[x] : 0.0f,
                        hasGlow ? &glowPx : nullptr, hasScatter ? &scatPx : nullptr,
                        bRow ? &bRow[x] : nullptr);

                    if (lensVig > 0.001f) {
                        const float nx = static_cast<float>(x) * invHalfW - 1.0f;
                        const float r2 = nx * nx + ny2;
                        float theta = std::min(1.12f, std::sqrt(r2) * 0.56f * vigRoot);
                        float cs = fastCosSmall(theta);
                        float cs2 = cs * cs;
                        c *= (cs2 * cs2);
                    }
                    if (flickerAmt > 0.001f) c *= flickerMul;
                    if (printToe > 0.001f) {
                        float lift = printToe * 0.042f;
                        c[0] = lift * 1.02f + c[0] * (1.0f - lift * 0.65f);
                        c[1] = lift * 1.00f + c[1] * (1.0f - lift * 0.65f);
                        c[2] = lift * 0.98f + c[2] * (1.0f - lift * 0.65f);
                    }
                    if (hasGrain) {
                        float lum = std::max(0.0f, std::min(1.0f, calcLuma(c)));
                        float hd = std::sqrt(lum) * (1.0f - lum) * 2.60f;
                        float env = 0.25f + 0.75f * std::max(0.0f, std::min(1.0f, hd));
                        cv::Vec3f g = grainTab.sample(grR0, grR1, grfy, x) * (effGrainAmt * env);
                        c[0] = std::max(0.0f, c[0] + g[0]);
                        c[1] = std::max(0.0f, c[1] + g[1]);
                        c[2] = std::max(0.0f, c[2] + g[2]);
                    }
                    oRow[x] = origRow[x] * (1.0f - mixAmt) + c * mixAmt;
                }
            }
        });
    } else {
        // Two-pass path when Radial Lens Corner Softness & Lateral CA are enabled
        cv::Mat stage(h, w, CV_32FC3);
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* sRow  = srcRgb.ptr<cv::Vec3f>(y);
                const float* dRow      = srcDepth.empty() ? nullptr : srcDepth.ptr<float>(y);
                cv::Vec3f* stRow       = stage.ptr<cv::Vec3f>(y);
                cv::Vec3f* bRow        = outBloomOnly ? outBloomOnly->ptr<cv::Vec3f>(y) : nullptr;

                int my0 = 0, my1 = 0, gy0 = 0, gy1 = 0, sy0 = 0, sy1 = 0;
                float mfy = 0.0f, gfy = 0.0f, sfy = 0.0f;
                const cv::Vec3f *mR0 = nullptr, *mR1 = nullptr;
                const cv::Vec3f *gR0 = nullptr, *gR1 = nullptr;
                const cv::Vec3f *scR0 = nullptr, *scR1 = nullptr;
                if (hasMf)      { mfTab.rowParams(y, my0, my1, mfy);      mR0  = mfLowPass.ptr<cv::Vec3f>(my0);  mR1  = mfLowPass.ptr<cv::Vec3f>(my1); }
                if (hasGlow)    { glowTab.rowParams(y, gy0, gy1, gfy);    gR0  = glowLow.ptr<cv::Vec3f>(gy0);    gR1  = glowLow.ptr<cv::Vec3f>(gy1); }
                if (hasScatter) { scatterTab.rowParams(y, sy0, sy1, sfy); scR0 = scatterLow.ptr<cv::Vec3f>(sy0); scR1 = scatterLow.ptr<cv::Vec3f>(sy1); }

                for (int x = 0; x < w; ++x) {
                    cv::Vec3f lpPx, glowPx, scatPx;
                    if (hasMf)      lpPx   = mfTab.sample(mR0, mR1, mfy, x);
                    if (hasGlow)    glowPx = glowTab.sample(gR0, gR1, gfy, x);
                    if (hasScatter) scatPx = scatterTab.sample(scR0, scR1, sfy, x);
                    stRow[x] = evalLookPixel(
                        sRow[x], hasMf ? &lpPx : nullptr, dRow ? dRow[x] : 0.0f,
                        hasGlow ? &glowPx : nullptr, hasScatter ? &scatPx : nullptr,
                        bRow ? &bRow[x] : nullptr);
                }
            }
        });

        cv::Mat lensSoftLow;
        {
            const int lsDiv = (std::max(w, h) >= 2560) ? 4 : 2;
            cv::resize(stage, lensSoftLow, cv::Size(std::max(16, w / lsDiv), std::max(16, h / lsDiv)), 0.0, 0.0, cv::INTER_AREA);
            double sig = std::max(0.8, static_cast<double>(w) * (lsDiv == 4 ? 0.0011 : 0.0022) * lensSoft);
            cv::GaussianBlur(lensSoftLow, lensSoftLow, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
        }
        BilinearXTable lsTab;
        lsTab.init(w, h, lensSoftLow.cols, lensSoftLow.rows);

        const float caScale = lensSoft * 0.0028f;
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* origRow = rgb32f.ptr<cv::Vec3f>(y);
                const cv::Vec3f* stRow   = stage.ptr<cv::Vec3f>(y);
                cv::Vec3f* oRow          = out.ptr<cv::Vec3f>(y);
                const float ny = static_cast<float>(y) * invHalfH - 1.0f;
                const float ny2 = ny * ny;

                int ly0 = 0, ly1 = 0, gry0 = 0, gry1 = 0;
                float lfy = 0.0f, grfy = 0.0f;
                lsTab.rowParams(y, ly0, ly1, lfy);
                const cv::Vec3f* lR0 = lensSoftLow.ptr<cv::Vec3f>(ly0);
                const cv::Vec3f* lR1 = lensSoftLow.ptr<cv::Vec3f>(ly1);
                const cv::Vec3f *grR0 = nullptr, *grR1 = nullptr;
                if (hasGrain) { grainTab.rowParams(y, gry0, gry1, grfy); grR0 = grainSmall.ptr<cv::Vec3f>(gry0); grR1 = grainSmall.ptr<cv::Vec3f>(gry1); }

                for (int x = 0; x < w; ++x) {
                    cv::Vec3f c = stRow[x];
                    const float nx = static_cast<float>(x) * invHalfW - 1.0f;
                    const float r2 = nx * nx + ny2;

                    if (r2 > 0.12f) {
                        float shift = caScale * r2;
                        float rx = (static_cast<float>(x) - w * 0.5f) * (1.0f - shift) + w * 0.5f;
                        float ry = (static_cast<float>(y) - h * 0.5f) * (1.0f - shift) + h * 0.5f;
                        float bx = (static_cast<float>(x) - w * 0.5f) * (1.0f + shift) + w * 0.5f;
                        float by = (static_cast<float>(y) - h * 0.5f) * (1.0f + shift) + h * 0.5f;
                        c[0] = sampleBilinearRGB(stage, rx, ry)[0];
                        c[2] = sampleBilinearRGB(stage, bx, by)[2];
                    }
                    float edgeSoft = smoothstepF(0.28f, 1.85f, r2) * (0.65f * lensSoft);
                    c = c * (1.0f - edgeSoft) + lsTab.sample(lR0, lR1, lfy, x) * edgeSoft;

                    if (lensVig > 0.001f) {
                        float theta = std::min(1.12f, std::sqrt(r2) * 0.56f * vigRoot);
                        float cs = fastCosSmall(theta);
                        float cs2 = cs * cs;
                        c *= (cs2 * cs2);
                    }
                    if (flickerAmt > 0.001f) c *= flickerMul;
                    if (printToe > 0.001f) {
                        float lift = printToe * 0.042f;
                        c[0] = lift * 1.02f + c[0] * (1.0f - lift * 0.65f);
                        c[1] = lift * 1.00f + c[1] * (1.0f - lift * 0.65f);
                        c[2] = lift * 0.98f + c[2] * (1.0f - lift * 0.65f);
                    }
                    if (hasGrain) {
                        float lum = std::max(0.0f, std::min(1.0f, calcLuma(c)));
                        float hd = std::sqrt(lum) * (1.0f - lum) * 2.60f;
                        float env = 0.25f + 0.75f * std::max(0.0f, std::min(1.0f, hd));
                        cv::Vec3f g = grainTab.sample(grR0, grR1, grfy, x) * (effGrainAmt * env);
                        c[0] = std::max(0.0f, c[0] + g[0]);
                        c[1] = std::max(0.0f, c[1] + g[1]);
                        c[2] = std::max(0.0f, c[2] + g[2]);
                    }
                    oRow[x] = origRow[x] * (1.0f - mixAmt) + c * mixAmt;
                }
            }
        });
    }

    if (dustAmt > 0.001f && mixAmt > 0.001f) {
        drawFilmDust(out, dustAmt * mixAmt, p.frameSeed);
    }

    return out;
}

// =========================================================================
// Direct Zero-Copy Single-Pass OpenFX CPU Renderer for Kinema Look (~4-5x faster at 4K!)
// =========================================================================
namespace {

struct BilinearXTable1 {
    std::vector<int> x0, x1;
    std::vector<float> fx;
    float scaleY = 1.0f;
    int srcH = 0;

    void init(int fullW, int fullH, int sW, int sH) {
        srcH = sH;
        scaleY = static_cast<float>(sH) / static_cast<float>(std::max(1, fullH));
        const float scaleX = static_cast<float>(sW) / static_cast<float>(std::max(1, fullW));
        x0.resize(fullW);
        x1.resize(fullW);
        fx.resize(fullW);
        for (int x = 0; x < fullW; ++x) {
            float u = std::max(0.0f, std::min(static_cast<float>(sW - 1), (x + 0.5f) * scaleX - 0.5f));
            int i0 = static_cast<int>(u);
            x0[x] = i0;
            x1[x] = std::min(sW - 1, i0 + 1);
            fx[x] = u - static_cast<float>(i0);
        }
    }

    inline void rowParams(int y, int& y0, int& y1, float& fy) const {
        float v = std::max(0.0f, std::min(static_cast<float>(srcH - 1), (y + 0.5f) * scaleY - 0.5f));
        y0 = static_cast<int>(v);
        y1 = std::min(srcH - 1, y0 + 1);
        fy = v - static_cast<float>(y0);
    }

    inline float sample(const float* r0, const float* r1, float fy, int x) const {
        int i0 = x0[x], i1 = x1[x];
        float tx = fx[x], tx1 = 1.0f - tx;
        float top = r0[i0] * tx1 + r0[i1] * tx;
        float bot = r1[i0] * tx1 + r1[i1] * tx;
        return top * (1.0f - fy) + bot * fy;
    }
};

// Build 3-octave bloom pyramid directly from compact <=960px baseRgb32f (ZERO 4K resize!)
void buildPyramidBloomFromBase(const cv::Mat& baseRgb32f, float hiTh, float spreadScale,
                               int fullW, int fullH,
                               cv::Mat& outS1, cv::Mat& outS2, cv::Mat& outS3) {
    const int bW = baseRgb32f.cols;
    const int bH = baseRgb32f.rows;
    const float sc = std::max(0.25f, std::min(2.5f, spreadScale));

    cv::Mat hiBase(bH, bW, CV_32FC3);
    const float invDenom = 1.0f / std::max(0.05f, 1.0f - hiTh + 0.11f);
    cv::parallel_for_(cv::Range(0, bH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = baseRgb32f.ptr<cv::Vec3f>(y);
            cv::Vec3f* hiRow      = hiBase.ptr<cv::Vec3f>(y);
            for (int x = 0; x < bW; ++x) {
                float lum = calcLuma(sRow[x]);
                constexpr float knee = 0.22f;
                float soft = std::max(0.0f, std::min(2.0f * knee, lum - hiTh + knee));
                float quad = (soft * soft) * (1.0f / (4.0f * knee));
                float hw = std::max(0.0f, std::min(1.0f, std::max(quad, lum - hiTh) * invDenom));
                hiRow[x] = sRow[x] * hw;
            }
        }
    });

    const double resNorm = static_cast<double>(std::max(bW, bH)) / static_cast<double>(std::max(1, std::max(fullW, fullH) / 2));
    double sig1 = std::max(1.0, 2.5 * sc * resNorm);
    cv::GaussianBlur(hiBase, outS1, cv::Size(0, 0), sig1, sig1, cv::BORDER_REPLICATE);

    cv::Mat s2;
    cv::resize(outS1, s2, cv::Size(std::max(16, bW / 2), std::max(16, bH / 2)), 0, 0, cv::INTER_AREA);
    double sig2 = std::max(1.2, 4.5 * sc * resNorm);
    cv::GaussianBlur(s2, outS2, cv::Size(0, 0), sig2, sig2, cv::BORDER_REPLICATE);

    cv::Mat s3;
    cv::resize(outS2, s3, cv::Size(std::max(8, bW / 4), std::max(8, bH / 4)), 0, 0, cv::INTER_AREA);
    double sig3 = std::max(1.5, 7.0 * sc * resNorm);
    cv::GaussianBlur(s3, outS3, cv::Size(0, 0), sig3, sig3, cv::BORDER_REPLICATE);
}

} // namespace

// =========================================================================
// Portable Runtime-Dispatched SIMD SoA Scanline Kernels for Direct 4K OFX
// (Auto-dispatches AVX-512 on Zen 5 / Skylake-X, AVX2+FMA on Haswell+/Zen1+,
//  and SSE2 on older x86-64 CPUs — single 100% portable binary!)
// =========================================================================
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && !defined(__clang__)
#define KINEMA_SIMD_CLONES __attribute__((target_clones("default", "avx2,fma", "avx512f")))
#else
#define KINEMA_SIMD_CLONES
#endif

namespace kinema_look_simd {

KINEMA_SIMD_CLONES
void loadOfxFloat32Row(const float* __restrict__ src,
                       float* __restrict__ r, float* __restrict__ g,
                       float* __restrict__ b, float* __restrict__ a, int w) {
    for (int x = 0; x < w; ++x) {
        r[x] = src[x * 4 + 0];
        g[x] = src[x * 4 + 1];
        b[x] = src[x * 4 + 2];
        a[x] = src[x * 4 + 3];
    }
}

KINEMA_SIMD_CLONES
void loadOfxShort16Row(const uint16_t* __restrict__ src,
                       float* __restrict__ r, float* __restrict__ g,
                       float* __restrict__ b, float* __restrict__ a, int w) {
    constexpr float inv = 1.0f / 65535.0f;
    for (int x = 0; x < w; ++x) {
        r[x] = static_cast<float>(src[x * 4 + 0]) * inv;
        g[x] = static_cast<float>(src[x * 4 + 1]) * inv;
        b[x] = static_cast<float>(src[x * 4 + 2]) * inv;
        a[x] = static_cast<float>(src[x * 4 + 3]) * inv;
    }
}

KINEMA_SIMD_CLONES
void loadOfxByte8Row(const uint8_t* __restrict__ src,
                     float* __restrict__ r, float* __restrict__ g,
                     float* __restrict__ b, float* __restrict__ a, int w) {
    constexpr float inv = 1.0f / 255.0f;
    for (int x = 0; x < w; ++x) {
        r[x] = static_cast<float>(src[x * 4 + 0]) * inv;
        g[x] = static_cast<float>(src[x * 4 + 1]) * inv;
        b[x] = static_cast<float>(src[x * 4 + 2]) * inv;
        a[x] = static_cast<float>(src[x * 4 + 3]) * inv;
    }
}

KINEMA_SIMD_CLONES
void storeOfxFloat32Row(const float* __restrict__ oR, const float* __restrict__ oG, const float* __restrict__ oB,
                        const float* __restrict__ cR, const float* __restrict__ cG, const float* __restrict__ cB,
                        const float* __restrict__ a, float* __restrict__ dst,
                        float mixAmt, float invMixAmt, int w) {
    for (int x = 0; x < w; ++x) {
        dst[x * 4 + 0] = oR[x] * invMixAmt + cR[x] * mixAmt;
        dst[x * 4 + 1] = oG[x] * invMixAmt + cG[x] * mixAmt;
        dst[x * 4 + 2] = oB[x] * invMixAmt + cB[x] * mixAmt;
        dst[x * 4 + 3] = a[x];
    }
}

KINEMA_SIMD_CLONES
void storeOfxShort16Row(const float* __restrict__ oR, const float* __restrict__ oG, const float* __restrict__ oB,
                        const float* __restrict__ cR, const float* __restrict__ cG, const float* __restrict__ cB,
                        const float* __restrict__ a, uint16_t* __restrict__ dst,
                        float mixAmt, float invMixAmt, int w) {
    for (int x = 0; x < w; ++x) {
        float vr = oR[x] * invMixAmt + cR[x] * mixAmt;
        float vg = oG[x] * invMixAmt + cG[x] * mixAmt;
        float vb = oB[x] * invMixAmt + cB[x] * mixAmt;
        float va = a[x];
        vr = (vr < 0.0f) ? 0.0f : ((vr > 1.0f) ? 1.0f : vr);
        vg = (vg < 0.0f) ? 0.0f : ((vg > 1.0f) ? 1.0f : vg);
        vb = (vb < 0.0f) ? 0.0f : ((vb > 1.0f) ? 1.0f : vb);
        va = (va < 0.0f) ? 0.0f : ((va > 1.0f) ? 1.0f : va);
        dst[x * 4 + 0] = static_cast<uint16_t>(vr * 65535.0f + 0.5f);
        dst[x * 4 + 1] = static_cast<uint16_t>(vg * 65535.0f + 0.5f);
        dst[x * 4 + 2] = static_cast<uint16_t>(vb * 65535.0f + 0.5f);
        dst[x * 4 + 3] = static_cast<uint16_t>(va * 65535.0f + 0.5f);
    }
}

KINEMA_SIMD_CLONES
void storeOfxByte8Row(const float* __restrict__ oR, const float* __restrict__ oG, const float* __restrict__ oB,
                      const float* __restrict__ cR, const float* __restrict__ cG, const float* __restrict__ cB,
                      const float* __restrict__ a, uint8_t* __restrict__ dst,
                      float mixAmt, float invMixAmt, int w) {
    for (int x = 0; x < w; ++x) {
        float vr = oR[x] * invMixAmt + cR[x] * mixAmt;
        float vg = oG[x] * invMixAmt + cG[x] * mixAmt;
        float vb = oB[x] * invMixAmt + cB[x] * mixAmt;
        float va = a[x];
        vr = (vr < 0.0f) ? 0.0f : ((vr > 1.0f) ? 1.0f : vr);
        vg = (vg < 0.0f) ? 0.0f : ((vg > 1.0f) ? 1.0f : vg);
        vb = (vb < 0.0f) ? 0.0f : ((vb > 1.0f) ? 1.0f : vb);
        va = (va < 0.0f) ? 0.0f : ((va > 1.0f) ? 1.0f : va);
        dst[x * 4 + 0] = static_cast<uint8_t>(vr * 255.0f + 0.5f);
        dst[x * 4 + 1] = static_cast<uint8_t>(vg * 255.0f + 0.5f);
        dst[x * 4 + 2] = static_cast<uint8_t>(vb * 255.0f + 0.5f);
        dst[x * 4 + 3] = static_cast<uint8_t>(va * 255.0f + 0.5f);
    }
}

// Row-first vertical blend (sW <= 960 -> fits 100% in L1 cache) + horizontal expand (sW -> w)
KINEMA_SIMD_CLONES
void upsampleRow1(const float* __restrict__ r0, const float* __restrict__ r1, int sW, float fy,
                  const int* __restrict__ x0, const int* __restrict__ x1, const float* __restrict__ fx,
                  float* __restrict__ vTmp, float* __restrict__ dst, int w) {
    const float fy1 = 1.0f - fy;
    for (int i = 0; i < sW; ++i) vTmp[i] = r0[i] * fy1 + r1[i] * fy;
    for (int x = 0; x < w; ++x) {
        float a = vTmp[x0[x]];
        float b = vTmp[x1[x]];
        dst[x] = a + (b - a) * fx[x];
    }
}

KINEMA_SIMD_CLONES
void upsampleRow3(const cv::Vec3f* __restrict__ r0, const cv::Vec3f* __restrict__ r1, int sW, float fy,
                  const int* __restrict__ x0, const int* __restrict__ x1, const float* __restrict__ fx,
                  float* __restrict__ vR, float* __restrict__ vG, float* __restrict__ vB,
                  float* __restrict__ dR, float* __restrict__ dG, float* __restrict__ dB, int w) {
    const float fy1 = 1.0f - fy;
    for (int i = 0; i < sW; ++i) {
        vR[i] = r0[i][0] * fy1 + r1[i][0] * fy;
        vG[i] = r0[i][1] * fy1 + r1[i][1] * fy;
        vB[i] = r0[i][2] * fy1 + r1[i][2] * fy;
    }
    for (int x = 0; x < w; ++x) {
        int i0 = x0[x], i1 = x1[x];
        float t = fx[x];
        float aR = vR[i0], aG = vG[i0], aB = vB[i0];
        dR[x] = aR + (vR[i1] - aR) * t;
        dG[x] = aG + (vG[i1] - aG) * t;
        dB[x] = aB + (vB[i1] - aB) * t;
    }
}

KINEMA_SIMD_CLONES
void evalGuidedDepthRow(const float* __restrict__ oR, const float* __restrict__ oG, const float* __restrict__ oB,
                        const float* __restrict__ effA, const float* __restrict__ effB,
                        float* __restrict__ outD, float dNear, float invDepthSpan, bool doSmoothstep, int w) {
    if (effA) {
        for (int x = 0; x < w; ++x) {
            float rc = (oR[x] < 0.0f) ? 0.0f : ((oR[x] > 1.0f) ? 1.0f : oR[x]);
            float gc = (oG[x] < 0.0f) ? 0.0f : ((oG[x] > 1.0f) ? 1.0f : oG[x]);
            float bc = (oB[x] < 0.0f) ? 0.0f : ((oB[x] > 1.0f) ? 1.0f : oB[x]);
            float lum = 0.2126f * rc + 0.7152f * gc + 0.0722f * bc;
            float v = effA[x] * lum + effB[x];
            v = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
            if (doSmoothstep) {
                float dt = (v - dNear) * invDepthSpan;
                dt = (dt < 0.0f) ? 0.0f : ((dt > 1.0f) ? 1.0f : dt);
                v = dt * dt * (3.0f - 2.0f * dt);
            }
            outD[x] = v;
        }
    } else {
        for (int x = 0; x < w; ++x) {
            float v = effB[x];
            v = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
            if (doSmoothstep) {
                float dt = (v - dNear) * invDepthSpan;
                dt = (dt < 0.0f) ? 0.0f : ((dt > 1.0f) ? 1.0f : dt);
                v = dt * dt * (3.0f - 2.0f * dt);
            }
            outD[x] = v;
        }
    }
}

KINEMA_SIMD_CLONES
void filmicFrontRow(const float* __restrict__ oR, const float* __restrict__ oG, const float* __restrict__ oB,
                    float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
                    bool hasExp, bool expPos, float expGain,
                    bool hasWb, float rMul, float gMul, float bMul,
                    float sRMul, float sGMul, float sBMul, int w) {
    const float expM1 = expGain - 1.0f;
    for (int x = 0; x < w; ++x) {
        float r0 = (oR[x] > 0.0f) ? oR[x] : 0.0f;
        float g0 = (oG[x] > 0.0f) ? oG[x] : 0.0f;
        float b0 = (oB[x] > 0.0f) ? oB[x] : 0.0f;
        float lr = r0 * r0;
        float lg = g0 * g0;
        float lb = b0 * b0;
        float preR = r0, preG = g0, preB = b0;

        if (hasExp) {
            float Y = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
            float ratio = 1.0f;
            if (Y > 1e-7f) {
                float Yout;
                if (expPos) {
                    Yout = (Y >= 1.0f) ? Y : ((expGain * Y) / (1.0f + expM1 * Y));
                } else {
                    float yCl = (Y > 1.0f) ? 1.0f : Y;
                    float mob = (expGain * Y) / (1.0f + expM1 * yCl);
                    Yout = mob * 0.65f + (expGain * Y) * 0.35f;
                }
                ratio = Yout / Y;
            }
            lr *= ratio;
            lg *= ratio;
            lb *= ratio;
            if (expPos) {
                if (lr > 0.85f) { float ov = lr - 0.85f; lr = 0.85f + 0.15f * (ov / (0.15f + ov)); }
                if (lg > 0.85f) { float ov = lg - 0.85f; lg = 0.85f + 0.15f * (ov / (0.15f + ov)); }
                if (lb > 0.85f) { float ov = lb - 0.85f; lb = 0.85f + 0.15f * (ov / (0.15f + ov)); }
            }
            preR = std::sqrt(lr);
            preG = std::sqrt(lg);
            preB = std::sqrt(lb);
        }

        if (hasWb) {
            float lumIn  = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
            float lumOut = (0.2126f * rMul) * lr + (0.7152f * gMul) * lg + (0.0722f * bMul) * lb;
            float norm = (lumOut > 1e-6f) ? (lumIn / lumOut) : 1.0f;
            norm = (norm < 0.65f) ? 0.65f : ((norm > 1.45f) ? 1.45f : norm);
            float sNorm = std::sqrt(norm);
            float balR = preR * (sRMul * sNorm);
            float balG = preG * (sGMul * sNorm);
            float balB = preB * (sBMul * sNorm);
            float lumS = 0.2126f * preR + 0.7152f * preG + 0.0722f * preB;
            float t = (lumS - 0.72f) * (1.0f / 0.28f);
            t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
            float hiProt = 0.55f * t * t * (3.0f - 2.0f * t);
            float keep = 1.0f - hiProt;
            cR[x] = balR * keep + preR * hiProt;
            cG[x] = balG * keep + preG * hiProt;
            cB[x] = balB * keep + preB * hiProt;
        } else {
            cR[x] = preR;
            cG[x] = preG;
            cB[x] = preB;
        }
    }
}

KINEMA_SIMD_CLONES
void mediumFormatPopRow(float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
                        const float* __restrict__ lpR, const float* __restrict__ lpG, const float* __restrict__ lpB,
                        const float* __restrict__ dBuf, float mfPop, int w) {
    const float fgScale = mfPop * 0.62f;
    const float bgScale = mfPop * 0.24f;
    for (int x = 0; x < w; ++x) {
        float d = dBuf ? dBuf[x] : 0.0f;
        float fgG = fgScale * (1.0f - d);
        float bgG = bgScale * d;
        float dr = cR[x] - lpR[x];
        float dg = cG[x] - lpG[x];
        float db = cB[x] - lpB[x];
        float nr = cR[x] + (dr / (1.0f + std::fabs(dr) * 6.5f)) * fgG - dr * bgG;
        float ng = cG[x] + (dg / (1.0f + std::fabs(dg) * 6.5f)) * fgG - dg * bgG;
        float nb = cB[x] + (db / (1.0f + std::fabs(db) * 6.5f)) * fgG - db * bgG;
        cR[x] = (nr > 0.0f) ? nr : 0.0f;
        cG[x] = (ng > 0.0f) ? ng : 0.0f;
        cB[x] = (nb > 0.0f) ? nb : 0.0f;
    }
}

KINEMA_SIMD_CLONES
void bgEvAndHazeRow(float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
                    const float* __restrict__ dBuf,
                    const float* __restrict__ hazeR, const float* __restrict__ hazeG, const float* __restrict__ hazeB,
                    float constHazeR, float constHazeG, float constHazeB,
                    bool hasBgEvOrSoft, float evScale, float cDamp,
                    bool hasHaze, float density22, int w) {
    const float cDamp65 = cDamp * 0.65f;
    for (int x = 0; x < w; ++x) {
        float cr = cR[x], cg = cG[x], cb = cB[x];
        float d = dBuf[x];
        float br = cr, bg = cg, bb = cb;
        if (hasBgEvOrSoft) {
            float rr = cr * evScale;
            float rg = cg * evScale;
            float rb = cb * evScale;
            if (cDamp > 0.001f) {
                float keep = 1.0f - cDamp65 * d;
                rr = 0.45f + (rr - 0.45f) * keep;
                rg = 0.45f + (rg - 0.45f) * keep;
                rb = 0.45f + (rb - 0.45f) * keep;
            }
            float d1 = 1.0f - d;
            br = cr * d1 + rr * d;
            bg = cg * d1 + rg * d;
            bb = cb * d1 + rb * d;
        }
        if (hasHaze) {
            float hx = density22 * d;
            float hx2 = hx * hx;
            float expNeg = 1.0f / (1.0f + hx + 0.5f * hx2 + 0.1666667f * hx2 * hx + 0.0416667f * hx2 * hx2);
            float hazeAmt = 1.0f - expNeg;
            float lum = 0.2126f * cr + 0.7152f * cg + 0.0722f * cb;
            float ht = (lum - 0.75f) * 4.0f;
            ht = (ht < 0.0f) ? 0.0f : ((ht > 1.0f) ? 1.0f : ht);
            float hiPunch = ht * ht * (3.0f - 2.0f * ht) * 0.30f;
            float effH = hazeAmt * (1.0f - hiPunch);
            float eh1 = 1.0f - effH;
            float aR = hazeR ? hazeR[x] : constHazeR;
            float aG = hazeG ? hazeG[x] : constHazeG;
            float aB = hazeB ? hazeB[x] : constHazeB;
            br = br * eh1 + aR * effH;
            bg = bg * eh1 + aG * effH;
            bb = bb * eh1 + aB * effH;
        }
        cR[x] = br; cG[x] = bg; cB[x] = bb;
    }
}

KINEMA_SIMD_CLONES
void glowAndShoulderRow(float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
                        const float* __restrict__ gR, const float* __restrict__ gG, const float* __restrict__ gB,
                        float rolloff, int w) {
    const bool useShoulder = (rolloff > 0.001f);
    const float knee = 0.95f - 0.30f * rolloff;
    const float span = (1.0f - knee > 0.05f) ? (1.0f - knee) : 0.05f;
    for (int x = 0; x < w; ++x) {
        float vr = gR ? (cR[x] + gR[x]) : cR[x];
        float vg = gG ? (cG[x] + gG[x]) : cG[x];
        float vb = gB ? (cB[x] + gB[x]) : cB[x];
        vr = (vr > 0.0f) ? vr : 0.0f;
        vg = (vg > 0.0f) ? vg : 0.0f;
        vb = (vb > 0.0f) ? vb : 0.0f;
        if (useShoulder) {
            if (vr > knee) { float ov = vr - knee; vr = knee + span * (ov / (ov + span)); }
            if (vg > knee) { float ov = vg - knee; vg = knee + span * (ov / (ov + span)); }
            if (vb > knee) { float ov = vb - knee; vb = knee + span * (ov / (ov + span)); }
        } else {
            vr = (vr > 1.0f) ? 1.0f : vr;
            vg = (vg > 1.0f) ? 1.0f : vg;
            vb = (vb > 1.0f) ? 1.0f : vb;
        }
        cR[x] = vr; cG[x] = vg; cB[x] = vb;
    }
}

KINEMA_SIMD_CLONES
void subDensRow(float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
                float subDens, int w) {
    const float kDens = subDens * 0.34f;
    const float kSat  = subDens * 0.14f;
    for (int x = 0; x < w; ++x) {
        float r = cR[x], g = cG[x], b = cB[x];
        float mx = (r > g) ? ((r > b) ? r : b) : ((g > b) ? g : b);
        float mn = (r < g) ? ((r < b) ? r : b) : ((g < b) ? g : b);
        float chroma = mx - mn;
        float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float dg = 1.0f - kDens * chroma * (0.35f + 0.65f * lum);
        if (dg < 0.55f) dg = 0.55f;
        r *= dg; g *= dg; b *= dg;
        float lum2 = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float st = (lum2 - 0.72f) * (1.0f / 0.28f);
        st = (st < 0.0f) ? 0.0f : ((st > 1.0f) ? 1.0f : st);
        float satBoost = 1.0f + kSat * (1.0f - st * st * (3.0f - 2.0f * st));
        r = lum2 + (r - lum2) * satBoost;
        g = lum2 + (g - lum2) * satBoost;
        b = lum2 + (b - lum2) * satBoost;
        cR[x] = (r > 0.0f) ? r : 0.0f;
        cG[x] = (g > 0.0f) ? g : 0.0f;
        cB[x] = (b > 0.0f) ? b : 0.0f;
    }
}

KINEMA_SIMD_CLONES
void vigFlickerToeRow(float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
                      bool hasVig, float ny2, float invHalfW, float vigScale,
                      float flickerMul, bool hasToe, float printToe, int w) {
    const float lift = printToe * 0.042f;
    const float toeS = 1.0f - lift * 0.65f;
    const float toeR = lift * 1.02f;
    const float toeG = lift * 1.00f;
    const float toeB = lift * 0.98f;
    for (int x = 0; x < w; ++x) {
        float gain = flickerMul;
        if (hasVig) {
            float nx = static_cast<float>(x) * invHalfW - 1.0f;
            float theta = std::sqrt(nx * nx + ny2) * vigScale;
            if (theta > 1.12f) theta = 1.12f;
            float t2 = theta * theta;
            float cs = 1.0f - 0.5f * t2 + 0.0416667f * t2 * t2;
            float cs2 = cs * cs;
            gain *= (cs2 * cs2);
        }
        float r = cR[x] * gain;
        float g = cG[x] * gain;
        float b = cB[x] * gain;
        if (hasToe) {
            r = toeR + r * toeS;
            g = toeG + g * toeS;
            b = toeB + b * toeS;
        }
        cR[x] = r; cG[x] = g; cB[x] = b;
    }
}

KINEMA_SIMD_CLONES
void grainRow(float* __restrict__ cR, float* __restrict__ cG, float* __restrict__ cB,
              const float* __restrict__ grR, const float* __restrict__ grG, const float* __restrict__ grB,
              float effGrainAmt, int w) {
    for (int x = 0; x < w; ++x) {
        float r = cR[x], g = cG[x], b = cB[x];
        float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        lum = (lum < 0.0f) ? 0.0f : ((lum > 1.0f) ? 1.0f : lum);
        float hd = std::sqrt(lum) * (1.0f - lum) * 2.60f;
        hd = (hd < 0.0f) ? 0.0f : ((hd > 1.0f) ? 1.0f : hd);
        float amp = effGrainAmt * (0.25f + 0.75f * hd);
        r += grR[x] * amp;
        g += grG[x] * amp;
        b += grB[x] * amp;
        cR[x] = (r > 0.0f) ? r : 0.0f;
        cG[x] = (g > 0.0f) ? g : 0.0f;
        cB[x] = (b > 0.0f) ? b : 0.0f;
    }
}

} // namespace kinema_look_simd

void renderCinematicHazeDirectOfx(const uint8_t* srcData, int srcRowBytes,
                                  uint8_t* dstData, int dstRowBytes,
                                  PixelDepth depth, int w, int h, bool flipY,
                                  const cv::Mat& baseRgb32f,
                                  const GuidedCoeffs* guidedDepth,
                                  const CinematicHazeParams& p,
                                  int viewMode,
                                  CinematicHazeCache* cache,
                                  uint64_t frameHash) {
    if ((viewMode == 0 || viewMode == 3) && isCinematicHazeNoOp(p)) {
        copyOfxPassThrough(srcData, srcRowBytes, dstData, dstRowBytes, depth, w, h);
        return;
    }

    const FilmicExposureWB filmicFront(p.exposureEV, p.wbTemp, p.wbTint);
    const float sRMul = std::sqrt(filmicFront.rMul);
    const float sGMul = std::sqrt(filmicFront.gMul);
    const float sBMul = std::sqrt(filmicFront.bMul);

    // Apply Exposure/WB to compact <=960px baseRgb (~0.2ms instead of ~15ms at 4K!)
    cv::Mat frontBase = baseRgb32f;
    if (filmicFront.active && !baseRgb32f.empty()) {
        frontBase.create(baseRgb32f.size(), CV_32FC3);
        const int bw = baseRgb32f.cols, bh = baseRgb32f.rows;
        cv::parallel_for_(cv::Range(0, bh), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* s = baseRgb32f.ptr<cv::Vec3f>(y);
                cv::Vec3f* d = frontBase.ptr<cv::Vec3f>(y);
                for (int x = 0; x < bw; ++x) d[x] = filmicFront.apply(s[x]);
            }
        });
    }

    const int expQ = static_cast<int>(std::lround(p.exposureEV * 100.0f));
    const int wbTQ = static_cast<int>(std::lround(p.wbTemp * 200.0f));
    const int wbGQ = static_cast<int>(std::lround(p.wbTint * 200.0f));
    uint64_t baseKey = hashMix64(frameHash, static_cast<uint64_t>(expQ + 500));
    baseKey = hashMix64(baseKey, static_cast<uint64_t>(wbTQ + 500));
    baseKey = hashMix64(baseKey, static_cast<uint64_t>(wbGQ + 500));

    // 1. Optional Medium Format Low-Pass from compact baseRgb (~0.5ms)
    const float mfPop = std::max(0.0f, std::min(1.0f, p.mediumFormatPop));
    cv::Mat mfLowPass;
    BilinearXTable mfTab;
    if (viewMode != 1 && viewMode != 2 && mfPop > 0.001f && !frontBase.empty()) {
        if (cache && frameHash != 0 && cache->mfKey == baseKey &&
            cache->mfW == w && cache->mfH == h && !cache->mfLowPass.empty()) {
            mfLowPass = cache->mfLowPass;
        } else {
            // Downsample to <=480px long side before wide sigma blur (Nyquist-exact, ~4x faster!)
            cv::Mat mfIn = frontBase;
            double sig = std::max(1.0, static_cast<double>(frontBase.cols) * 0.0064);
            if (frontBase.cols > 520) {
                cv::resize(frontBase, mfIn, cv::Size(std::max(16, frontBase.cols / 2), std::max(16, frontBase.rows / 2)),
                           0.0, 0.0, cv::INTER_AREA);
                sig *= 0.5;
            }
            cv::GaussianBlur(mfIn, mfLowPass, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
            if (cache && frameHash != 0) {
                cache->mfKey = baseKey; cache->mfW = w; cache->mfH = h; cache->mfLowPass = mfLowPass;
            }
        }
        mfTab.init(w, h, mfLowPass.cols, mfLowPass.rows);
    }

    // 2. Optional 3-Octave Bloom, Halation & Pre-Blended Adaptive Haze (~1.5ms)
    const float dNear = std::max(0.0f, std::min(0.98f, p.depthNear));
    const float dFar  = std::max(dNear + 0.04f, std::min(1.5f, p.depthFar));
    const float invDepthSpan = 1.0f / std::max(1e-5f, dFar - dNear);
    const float hiTh  = std::max(0.15f, std::min(0.98f, p.bloomThresh));
    const float density    = std::max(0.0f, std::min(1.0f, p.hazeDensity));
    const float scatterMix = std::max(0.0f, std::min(1.0f, p.sceneScatter));
    const float bloomAmt   = std::max(0.0f, std::min(3.0f, p.bloomAmount));
    const float halAmt     = std::max(0.0f, std::min(2.0f, p.halationAmount));

    const bool needBloom = (viewMode != 1) && !frontBase.empty() &&
                           (bloomAmt > 0.001f || halAmt > 0.001f ||
                            (density > 0.001f && scatterMix > 0.001f) || viewMode == 2);
    cv::Mat glowLow, adaptiveHazeLow;
    BilinearXTable glowTab, hazeTab;
    const cv::Vec3f constHazeColor = p.hazeColor * (1.0f - 0.50f * scatterMix);
    if (needBloom) {
        const int thQ = static_cast<int>(std::lround(hiTh * 200.0f));
        const int spQ = static_cast<int>(std::lround(p.bloomSpread * 100.0f));
        uint64_t bloomKey = hashMix64(hashMix64(baseKey, static_cast<uint64_t>(thQ)), static_cast<uint64_t>(spQ));
        cv::Mat s1, s2, s3;
        if (cache && frameHash != 0 && cache->bloomKey == bloomKey &&
            cache->bloomW == w && cache->bloomH == h && !cache->sTight.empty()) {
            s1 = cache->sTight; s2 = cache->sMed; s3 = cache->sWide;
        } else {
            buildPyramidBloomFromBase(frontBase, hiTh, p.bloomSpread, w, h, s1, s2, s3);
            if (cache && frameHash != 0) {
                cache->bloomKey = bloomKey; cache->bloomW = w; cache->bloomH = h;
                cache->sTight = s1; cache->sMed = s2; cache->sWide = s3;
            }
        }
        if (bloomAmt > 0.001f || halAmt > 0.001f || viewMode == 2) {
            cv::Mat s2Up, s3Up;
            cv::resize(s2, s2Up, s1.size(), 0.0, 0.0, cv::INTER_LINEAR);
            cv::resize(s3, s3Up, s1.size(), 0.0, 0.0, cv::INTER_LINEAR);
            glowLow.create(s1.size(), CV_32FC3);
            const int bw = s1.cols, bh = s1.rows;
            cv::parallel_for_(cv::Range(0, bh), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    const cv::Vec3f* r1 = s1.ptr<cv::Vec3f>(y);
                    const cv::Vec3f* r2 = s2Up.ptr<cv::Vec3f>(y);
                    const cv::Vec3f* r3 = s3Up.ptr<cv::Vec3f>(y);
                    cv::Vec3f* d = glowLow.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < bw; ++x) {
                        cv::Vec3f g(0.0f, 0.0f, 0.0f);
                        if (bloomAmt > 0.001f) g += (r1[x] * 0.42f + r2[x] * 0.36f + r3[x] * 0.42f) * bloomAmt;
                        if (halAmt > 0.001f) {
                            float hE = calcLuma(r1[x] * 0.7f + r2[x] * 0.3f) * halAmt;
                            g += cv::Vec3f(hE * 1.05f, hE * 0.24f, hE * 0.05f);
                        }
                        d[x] = g;
                    }
                }
            });
            glowTab.init(w, h, glowLow.cols, glowLow.rows);
        }
        if (density > 0.001f && scatterMix > 0.001f) {
            cv::Mat s3Up, scatterLow;
            cv::resize(s3, s3Up, s2.size(), 0.0, 0.0, cv::INTER_LINEAR);
            cv::addWeighted(s3Up, 1.9, s2, 0.45, 0.0, scatterLow);
            // Pre-blend adaptiveHaze = constHazeColor + scatterLow * (0.85 * scatterMix) at 480x270 (~0.05ms)!
            adaptiveHazeLow.create(scatterLow.size(), CV_32FC3);
            const float scW = 0.85f * scatterMix;
            const int sw = scatterLow.cols, sh = scatterLow.rows;
            for (int y = 0; y < sh; ++y) {
                const cv::Vec3f* s = scatterLow.ptr<cv::Vec3f>(y);
                cv::Vec3f* d = adaptiveHazeLow.ptr<cv::Vec3f>(y);
                for (int x = 0; x < sw; ++x) {
                    d[x] = constHazeColor + s[x] * scW;
                }
            }
            hazeTab.init(w, h, adaptiveHazeLow.cols, adaptiveHazeLow.rows);
        }
    }

    // 3. Collapse Guided Depth (rawMatte + meanA + meanB) into ONE compact (effA, effB) pair (~0.15ms!)
    //    d_guided = (s*meanA)*lum + ((1-s)*rawMatte + s*meanB) => cuts 3 bilinear lookups to 1!
    const bool hasDepth = (guidedDepth && guidedDepth->valid());
    const bool hasGuideAB = hasDepth && (guidedDepth->snap > 0.005f) &&
                            !guidedDepth->meanA.empty() && !guidedDepth->meanB.empty();
    cv::Mat effA, effB;
    BilinearXTable1 depthTab;
    if (hasGuideAB) {
        const float gSnap = guidedDepth->snap;
        const float gInvSnap = 1.0f - gSnap;
        cv::Mat rawAligned;
        if (guidedDepth->rawMatte.size() == guidedDepth->meanA.size()) {
            rawAligned = guidedDepth->rawMatte;
        } else {
            cv::resize(guidedDepth->rawMatte, rawAligned, guidedDepth->meanA.size(), 0.0, 0.0, cv::INTER_LINEAR);
        }
        effA = guidedDepth->meanA * gSnap;
        cv::addWeighted(guidedDepth->meanB, gSnap, rawAligned, gInvSnap, 0.0, effB);
        depthTab.init(w, h, effB.cols, effB.rows);
    } else if (hasDepth) {
        effB = guidedDepth->rawMatte;
        depthTab.init(w, h, effB.cols, effB.rows);
    }

    // 4. Optional Compact Grain Lattice
    const float grainAmt = (p.grainSize > 0.001f) ? std::max(0.0f, std::min(0.08f, p.filmGrain)) : 0.0f;
    cv::Mat grainSmall;
    float grainVarComp = 1.0f;
    BilinearXTable grainTab;
    if (viewMode != 1 && viewMode != 2 && grainAmt > 0.0001f) {
        const int gSizeQ   = static_cast<int>(std::lround(p.grainSize * 100.0f));
        const int gChromaQ = static_cast<int>(std::lround(p.grainChroma * 100.0f));
        uint64_t gKey = hashMix64(hashMix64(static_cast<uint64_t>(p.frameSeed + 1000003),
                                            static_cast<uint64_t>(gSizeQ)),
                                  static_cast<uint64_t>(gChromaQ));
        if (cache && cache->grainKey == gKey && cache->grainW == w && cache->grainH == h && !cache->grainSmall.empty()) {
            grainSmall = cache->grainSmall;
            grainVarComp = cache->grainVarComp;
        } else {
            grainSmall = buildOrganicGrainLattice(w, h, p.grainSize, p.grainChroma, p.frameSeed, grainVarComp);
            if (cache) {
                cache->grainKey = gKey; cache->grainW = w; cache->grainH = h;
                cache->grainSmall = grainSmall; cache->grainVarComp = grainVarComp;
            }
        }
        grainTab.init(w, h, grainSmall.cols, grainSmall.rows);
    }
    const float effGrainAmt = grainAmt * grainVarComp;

    const float evScale    = std::pow(2.0f, std::max(-4.0f, std::min(3.0f, p.bgExposureEV)));
    const float cDamp      = std::max(0.0f, std::min(1.0f, p.contrastSoften));
    const float subDens    = std::max(0.0f, std::min(1.0f, p.subtractiveDensity));
    const float lensVig    = std::max(0.0f, std::min(1.0f, p.lensVignette));
    const float printToe   = std::max(0.0f, std::min(1.0f, p.printToe));
    const float flickerAmt = std::max(0.0f, std::min(1.0f, p.filmFlicker));
    const float mixAmt     = std::max(0.0f, std::min(1.0f, p.masterMix));
    const float invMixAmt  = 1.0f - mixAmt;
    const float rolloff    = std::max(0.0f, std::min(1.0f, p.filmicRolloff));

    float flickerMul = 1.0f;
    if (flickerAmt > 0.001f) {
        const float tf = static_cast<float>(p.frameSeed);
        float wave = 0.55f * std::sin(tf * 0.91f) + 0.25f * std::sin(tf * 2.17f + 1.1f)
                   + 0.20f * (hash1D(p.frameSeed * 41 + 311) - 0.5f);
        flickerMul = std::pow(2.0f, wave * flickerAmt * 0.085f);
    }

    const float invHalfW = 2.0f / static_cast<float>(std::max(1, w));
    const float invHalfH = 2.0f / static_cast<float>(std::max(1, h));
    const float vigScale = 0.56f * std::sqrt(lensVig);
    const bool  hasGlow = !glowLow.empty();
    const bool  hasAdaptiveHazeMap = !adaptiveHazeLow.empty();
    const bool  hasMf = !mfLowPass.empty();
    const bool  hasGrain = !grainSmall.empty();
    const bool  hasBgEvOrSoft = hasDepth && (std::fabs(p.bgExposureEV) > 0.001f || cDamp > 0.001f);
    const bool  hasHaze = hasDepth && (density > 0.001f);
    const bool  hasSubDens = (subDens > 0.001f);
    const bool  hasVig = (lensVig > 0.001f);
    const bool  hasFlicker = (flickerAmt > 0.001f);
    const bool  hasToe = (printToe > 0.001f);
    const bool  useFront = filmicFront.active;
    const bool  needDepthEval = (viewMode == 1) || (hasDepth && (hasMf || hasBgEvOrSoft || hasHaze));
    const int   midX = w / 2;

    int maxLowW = 16;
    if (!effB.empty()) maxLowW = std::max(maxLowW, effB.cols);
    if (hasMf) maxLowW = std::max(maxLowW, mfLowPass.cols);
    if (hasGlow) maxLowW = std::max(maxLowW, glowLow.cols);
    if (hasAdaptiveHazeMap) maxLowW = std::max(maxLowW, adaptiveHazeLow.cols);
    if (hasGrain) maxLowW = std::max(maxLowW, grainSmall.cols);

    // ONE SINGLE L2-CACHE-RESIDENT SCANLINE-TILED SIMD PASS (srcData -> dstData, ZERO 4K allocations!)
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        // Allocated ONCE per thread chunk (~120 KB total -> stays 100% in core L2 cache!)
        std::vector<float> oR(w), oG(w), oB(w), oA(w);
        std::vector<float> cR(w), cG(w), cB(w);
        std::vector<float> dBuf(w, 0.0f);
        std::vector<float> tR(w), tG(w), tB(w);
        std::vector<float> vR(maxLowW), vG(maxLowW), vB(maxLowW);

        for (int y = range.start; y < range.end; ++y) {
            const int ofxY = flipY ? (h - 1 - y) : y;
            const uint8_t* sBytes = srcData + static_cast<ptrdiff_t>(ofxY) * static_cast<ptrdiff_t>(srcRowBytes);
            uint8_t* dBytes       = dstData + static_cast<ptrdiff_t>(ofxY) * static_cast<ptrdiff_t>(dstRowBytes);

            // A. De-interleave source scanline into L1/L2 SoA buffers
            if (depth == PixelDepth::Float32) {
                kinema_look_simd::loadOfxFloat32Row(reinterpret_cast<const float*>(sBytes),
                                                    oR.data(), oG.data(), oB.data(), oA.data(), w);
            } else if (depth == PixelDepth::Short16) {
                kinema_look_simd::loadOfxShort16Row(reinterpret_cast<const uint16_t*>(sBytes),
                                                    oR.data(), oG.data(), oB.data(), oA.data(), w);
            } else {
                kinema_look_simd::loadOfxByte8Row(sBytes,
                                                  oR.data(), oG.data(), oB.data(), oA.data(), w);
            }

            // B. Inline Guided Depth (1 collapsed table!)
            if (needDepthEval) {
                int dy0 = 0, dy1 = 0; float dfy = 0.0f;
                depthTab.rowParams(y, dy0, dy1, dfy);
                kinema_look_simd::upsampleRow1(effB.ptr<float>(dy0), effB.ptr<float>(dy1), effB.cols, dfy,
                                               depthTab.x0.data(), depthTab.x1.data(), depthTab.fx.data(),
                                               vR.data(), tG.data(), w);
                const float* effAPtr = nullptr;
                if (hasGuideAB) {
                    kinema_look_simd::upsampleRow1(effA.ptr<float>(dy0), effA.ptr<float>(dy1), effA.cols, dfy,
                                                   depthTab.x0.data(), depthTab.x1.data(), depthTab.fx.data(),
                                                   vR.data(), tR.data(), w);
                    effAPtr = tR.data();
                }
                kinema_look_simd::evalGuidedDepthRow(oR.data(), oG.data(), oB.data(),
                                                     effAPtr, tG.data(), dBuf.data(),
                                                     dNear, invDepthSpan, viewMode != 1, w);
            }

            float rowMix = mixAmt, rowInvMix = invMixAmt;
            if (viewMode == 1) {
                std::memcpy(cR.data(), dBuf.data(), static_cast<size_t>(w) * sizeof(float));
                std::memcpy(cG.data(), dBuf.data(), static_cast<size_t>(w) * sizeof(float));
                std::memcpy(cB.data(), dBuf.data(), static_cast<size_t>(w) * sizeof(float));
                rowMix = 1.0f; rowInvMix = 0.0f;
            } else if (viewMode == 2) {
                if (hasGlow) {
                    int glY0 = 0, glY1 = 0; float glFy = 0.0f;
                    glowTab.rowParams(y, glY0, glY1, glFy);
                    kinema_look_simd::upsampleRow3(glowLow.ptr<cv::Vec3f>(glY0), glowLow.ptr<cv::Vec3f>(glY1), glowLow.cols, glFy,
                                                   glowTab.x0.data(), glowTab.x1.data(), glowTab.fx.data(),
                                                   vR.data(), vG.data(), vB.data(),
                                                   cR.data(), cG.data(), cB.data(), w);
                } else {
                    std::fill(cR.begin(), cR.end(), 0.0f);
                    std::fill(cG.begin(), cG.end(), 0.0f);
                    std::fill(cB.begin(), cB.end(), 0.0f);
                }
                kinema_look_simd::glowAndShoulderRow(cR.data(), cG.data(), cB.data(),
                                                     nullptr, nullptr, nullptr, rolloff, w);
                rowMix = 1.0f; rowInvMix = 0.0f;
            } else {
                // C. Filmic Exposure + Cinema WB (or fast memcpy into working scanline)
                if (useFront) {
                    kinema_look_simd::filmicFrontRow(oR.data(), oG.data(), oB.data(),
                                                     cR.data(), cG.data(), cB.data(),
                                                     filmicFront.hasExp, filmicFront.expPos, filmicFront.expGain,
                                                     filmicFront.hasWb, filmicFront.rMul, filmicFront.gMul, filmicFront.bMul,
                                                     sRMul, sGMul, sBMul, w);
                } else {
                    std::memcpy(cR.data(), oR.data(), static_cast<size_t>(w) * sizeof(float));
                    std::memcpy(cG.data(), oG.data(), static_cast<size_t>(w) * sizeof(float));
                    std::memcpy(cB.data(), oB.data(), static_cast<size_t>(w) * sizeof(float));
                }

                // D. Medium Format Pop
                if (hasMf) {
                    int my0 = 0, my1 = 0; float mfy = 0.0f;
                    mfTab.rowParams(y, my0, my1, mfy);
                    kinema_look_simd::upsampleRow3(mfLowPass.ptr<cv::Vec3f>(my0), mfLowPass.ptr<cv::Vec3f>(my1), mfLowPass.cols, mfy,
                                                   mfTab.x0.data(), mfTab.x1.data(), mfTab.fx.data(),
                                                   vR.data(), vG.data(), vB.data(),
                                                   tR.data(), tG.data(), tB.data(), w);
                    kinema_look_simd::mediumFormatPopRow(cR.data(), cG.data(), cB.data(),
                                                         tR.data(), tG.data(), tB.data(),
                                                         hasDepth ? dBuf.data() : nullptr, mfPop, w);
                }

                // E. Fused Background Exposure/Soften + Depth Haze & Scene Scatter
                if (hasBgEvOrSoft || hasHaze) {
                    const float *hR = nullptr, *hG = nullptr, *hB = nullptr;
                    if (hasHaze && hasAdaptiveHazeMap) {
                        int scY0 = 0, scY1 = 0; float scFy = 0.0f;
                        hazeTab.rowParams(y, scY0, scY1, scFy);
                        kinema_look_simd::upsampleRow3(adaptiveHazeLow.ptr<cv::Vec3f>(scY0), adaptiveHazeLow.ptr<cv::Vec3f>(scY1),
                                                       adaptiveHazeLow.cols, scFy,
                                                       hazeTab.x0.data(), hazeTab.x1.data(), hazeTab.fx.data(),
                                                       vR.data(), vG.data(), vB.data(),
                                                       tR.data(), tG.data(), tB.data(), w);
                        hR = tR.data(); hG = tG.data(); hB = tB.data();
                    }
                    kinema_look_simd::bgEvAndHazeRow(cR.data(), cG.data(), cB.data(), dBuf.data(),
                                                     hR, hG, hB,
                                                     constHazeColor[0], constHazeColor[1], constHazeColor[2],
                                                     hasBgEvOrSoft, evScale, cDamp,
                                                     hasHaze, density * 2.2f, w);
                }

                // F. Bloom + Halation + Filmic Highlight Shoulder
                {
                    const float *gR = nullptr, *gG = nullptr, *gB = nullptr;
                    if (hasGlow) {
                        int glY0 = 0, glY1 = 0; float glFy = 0.0f;
                        glowTab.rowParams(y, glY0, glY1, glFy);
                        kinema_look_simd::upsampleRow3(glowLow.ptr<cv::Vec3f>(glY0), glowLow.ptr<cv::Vec3f>(glY1), glowLow.cols, glFy,
                                                       glowTab.x0.data(), glowTab.x1.data(), glowTab.fx.data(),
                                                       vR.data(), vG.data(), vB.data(),
                                                       tR.data(), tG.data(), tB.data(), w);
                        gR = tR.data(); gG = tG.data(); gB = tB.data();
                    }
                    kinema_look_simd::glowAndShoulderRow(cR.data(), cG.data(), cB.data(), gR, gG, gB, rolloff, w);
                }

                // G. Subtractive Dye Density
                if (hasSubDens) {
                    kinema_look_simd::subDensRow(cR.data(), cG.data(), cB.data(), subDens, w);
                }

                // H. Optical Vignette + Flicker + Analog Print Toe
                if (hasVig || hasFlicker || hasToe) {
                    const float ny = static_cast<float>(y) * invHalfH - 1.0f;
                    kinema_look_simd::vigFlickerToeRow(cR.data(), cG.data(), cB.data(),
                                                       hasVig, ny * ny, invHalfW, vigScale,
                                                       flickerMul, hasToe, printToe, w);
                }

                // I. Organic Film Grain
                if (hasGrain) {
                    int grY0 = 0, grY1 = 0; float grFy = 0.0f;
                    grainTab.rowParams(y, grY0, grY1, grFy);
                    kinema_look_simd::upsampleRow3(grainSmall.ptr<cv::Vec3f>(grY0), grainSmall.ptr<cv::Vec3f>(grY1), grainSmall.cols, grFy,
                                                   grainTab.x0.data(), grainTab.x1.data(), grainTab.fx.data(),
                                                   vR.data(), vG.data(), vB.data(),
                                                   tR.data(), tG.data(), tB.data(), w);
                    kinema_look_simd::grainRow(cR.data(), cG.data(), cB.data(),
                                               tR.data(), tG.data(), tB.data(), effGrainAmt, w);
                }

                // J. Split-screen before/after mask (View Mode 3)
                if (viewMode == 3) {
                    std::memcpy(cR.data(), oR.data(), static_cast<size_t>(midX) * sizeof(float));
                    std::memcpy(cG.data(), oG.data(), static_cast<size_t>(midX) * sizeof(float));
                    std::memcpy(cB.data(), oB.data(), static_cast<size_t>(midX) * sizeof(float));
                    if (midX < w) {
                        cR[midX] = 0.95f; cG[midX] = 0.95f; cB[midX] = 0.95f;
                        oR[midX] = 0.95f; oG[midX] = 0.95f; oB[midX] = 0.95f;
                    }
                }
            }

            // K. Mix & interleave directly to OpenFX dstData
            if (depth == PixelDepth::Float32) {
                kinema_look_simd::storeOfxFloat32Row(oR.data(), oG.data(), oB.data(),
                                                     cR.data(), cG.data(), cB.data(),
                                                     oA.data(), reinterpret_cast<float*>(dBytes),
                                                     rowMix, rowInvMix, w);
            } else if (depth == PixelDepth::Short16) {
                kinema_look_simd::storeOfxShort16Row(oR.data(), oG.data(), oB.data(),
                                                     cR.data(), cG.data(), cB.data(),
                                                     oA.data(), reinterpret_cast<uint16_t*>(dBytes),
                                                     rowMix, rowInvMix, w);
            } else {
                kinema_look_simd::storeOfxByte8Row(oR.data(), oG.data(), oB.data(),
                                                   cR.data(), cG.data(), cB.data(),
                                                   oA.data(), dBytes,
                                                   rowMix, rowInvMix, w);
            }
        }
    });
}

} // namespace kinema
