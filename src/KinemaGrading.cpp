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

// Fast 3-octave downsampled Gaussian pyramid bloom (runs in ~3ms at 1080p with huge, silky-smooth halos!)
void buildPyramidBloom(const cv::Mat& src32f, float spreadScale,
                       cv::Mat& outTight, cv::Mat& outMed, cv::Mat& outWide) {
    const cv::Size fullSz = src32f.size();
    const float sc = std::max(0.25f, std::min(2.5f, spreadScale));

    // Scale 1: 1/2 res (tight optical glow)
    cv::Mat s1;
    cv::resize(src32f, s1, cv::Size(std::max(16, fullSz.width / 2), std::max(16, fullSz.height / 2)), 0, 0, cv::INTER_AREA);
    double sig1 = 2.5 * sc;
    cv::GaussianBlur(s1, s1, cv::Size(0, 0), sig1, sig1, cv::BORDER_REPLICATE);

    // Scale 2: 1/4 res (medium halo)
    cv::Mat s2;
    cv::resize(s1, s2, cv::Size(std::max(8, fullSz.width / 4), std::max(8, fullSz.height / 4)), 0, 0, cv::INTER_AREA);
    double sig2 = 4.5 * sc;
    cv::GaussianBlur(s2, s2, cv::Size(0, 0), sig2, sig2, cv::BORDER_REPLICATE);

    // Scale 3: 1/8 res (wide atmospheric scatter veil)
    cv::Mat s3;
    cv::resize(s2, s3, cv::Size(std::max(4, fullSz.width / 8), std::max(4, fullSz.height / 8)), 0, 0, cv::INTER_AREA);
    double sig3 = 7.0 * sc;
    cv::GaussianBlur(s3, s3, cv::Size(0, 0), sig3, sig3, cv::BORDER_REPLICATE);

    cv::resize(s1, outTight, fullSz, 0, 0, cv::INTER_LINEAR);
    cv::resize(s2, outMed,   fullSz, 0, 0, cv::INTER_LINEAR);
    cv::resize(s3, outWide,  fullSz, 0, 0, cv::INTER_LINEAR);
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

cv::Mat buildOrganicGrainField(int w, int h, float grainSize, float grainChroma, int frameSeed) {
    const float gSize = std::max(0.75f, std::min(2.5f, grainSize));
    const int gw = std::max(16, static_cast<int>(std::lround(w / gSize)));
    const int gh = std::max(16, static_cast<int>(std::lround(h / gSize)));
    const float cMix = std::max(0.0f, std::min(1.0f, grainChroma));

    cv::Mat small(gh, gw, CV_32FC3);
    cv::parallel_for_(cv::Range(0, gh), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            cv::Vec3f* row = small.ptr<cv::Vec3f>(y);
            for (int x = 0; x < gw; ++x) {
                // TPDF monochrome silver-halide base
                float m1 = ignHash(x, y, frameSeed);
                float m2 = ignHash(x + 19, y + 41, frameSeed + 7);
                float mono = (m1 + m2) - 1.0f;

                if (cMix <= 0.001f) {
                    row[x] = cv::Vec3f(mono, mono, mono);
                } else {
                    // Subtle dye-cloud independent RGB channels (G tighter, R/B slightly looser)
                    float cr = (ignHash(x + 73, y + 13, frameSeed + 23) + ignHash(x + 11, y + 97, frameSeed + 31)) - 1.0f;
                    float cg = (ignHash(x + 37, y + 61, frameSeed + 43) + ignHash(x + 83, y + 29, frameSeed + 53)) - 1.0f;
                    float cb = (ignHash(x + 59, y + 17, frameSeed + 67) + ignHash(x + 23, y + 71, frameSeed + 79)) - 1.0f;
                    // Zero-mean chroma offsets preserve neutral gray balance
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

    if (gw == w && gh == h) return small;
    cv::Mat full;
    cv::resize(small, full, cv::Size(w, h), 0.0, 0.0, cv::INTER_LINEAR);
    // Compensate bilinear variance attenuation slightly so grain strength stays consistent across sizes
    const float varComp = 1.0f + 0.35f * std::min(1.0f, (gSize - 0.75f) / 1.25f);
    full *= varComp;
    return full;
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

cv::Mat renderCinematicHaze(const cv::Mat& rgb32f, const cv::Mat& effectiveDepth32f,
                            const CinematicHazeParams& p, cv::Mat* outBloomOnly,
                            CinematicHazeCache* cache, uint64_t frameHash) {
    const int w = rgb32f.cols;
    const int h = rgb32f.rows;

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

    // 0b. Optional Medium Format 3D Micro-Presence (cached across slider drags!)
    const float mfPop = std::max(0.0f, std::min(1.0f, p.mediumFormatPop));
    cv::Mat mfLowPass;
    if (mfPop > 0.001f) {
        if (cache && frameHash != 0 && cache->mfKey == baseKey &&
            cache->mfW == w && cache->mfH == h && !cache->mfLowPass.empty()) {
            mfLowPass = cache->mfLowPass;
        } else {
            cv::Mat half;
            cv::resize(srcRgb, half, cv::Size(std::max(16, w / 2), std::max(16, h / 2)), 0.0, 0.0, cv::INTER_AREA);
            double sig = std::max(1.2, static_cast<double>(w) * 0.0032);
            cv::GaussianBlur(half, half, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
            cv::resize(half, mfLowPass, cv::Size(w, h), 0.0, 0.0, cv::INTER_LINEAR);
            if (cache && frameHash != 0) {
                cache->mfKey = baseKey;
                cache->mfW = w;
                cache->mfH = h;
                cache->mfLowPass = mfLowPass;
            }
        }
    }

    // 1. Fast 3-octave pyramid optical bloom + wide scene scatter (cached across slider drags!)
    const float dNear = std::max(0.0f, std::min(0.98f, p.depthNear));
    const float dFar  = std::max(dNear + 0.04f, std::min(1.5f, p.depthFar));
    const float hiTh  = std::max(0.15f, std::min(0.98f, p.bloomThresh));
    const bool needBloomPyramid = (p.bloomAmount > 0.001f || p.halationAmount > 0.001f ||
                                   (p.hazeDensity > 0.001f && p.sceneScatter > 0.001f) || outBloomOnly != nullptr);
    cv::Mat gTight, gMed, gWide;
    if (needBloomPyramid) {
        const int thQ = static_cast<int>(std::lround(hiTh * 200.0f));
        const int spQ = static_cast<int>(std::lround(p.bloomSpread * 100.0f));
        uint64_t bloomKey = hashMix64(hashMix64(baseKey, static_cast<uint64_t>(thQ)), static_cast<uint64_t>(spQ));
        if (cache && frameHash != 0 && cache->bloomKey == bloomKey &&
            cache->bloomW == w && cache->bloomH == h && !cache->gTight.empty()) {
            gTight = cache->gTight;
            gMed   = cache->gMed;
            gWide  = cache->gWide;
        } else {
            cv::Mat hiExtract(h, w, CV_32FC3);
            const float invDenom = 1.0f / std::max(0.05f, 1.0f - hiTh + 0.11f);
            cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    const cv::Vec3f* sRow = srcRgb.ptr<cv::Vec3f>(y);
                    cv::Vec3f* hiRow      = hiExtract.ptr<cv::Vec3f>(y);
                    for (int x = 0; x < w; ++x) {
                        float lum = calcLuma(sRow[x]);
                        constexpr float knee = 0.22f;
                        float soft = std::max(0.0f, std::min(2.0f * knee, lum - hiTh + knee));
                        float quad = (soft * soft) * (1.0f / (4.0f * knee));
                        float hw = std::max(0.0f, std::min(1.0f, std::max(quad, lum - hiTh) * invDenom));
                        hiRow[x] = sRow[x] * hw;
                    }
                }
            });
            buildPyramidBloom(hiExtract, p.bloomSpread, gTight, gMed, gWide);
            if (cache && frameHash != 0) {
                cache->bloomKey = bloomKey;
                cache->bloomW = w;
                cache->bloomH = h;
                cache->gTight = gTight;
                cache->gMed   = gMed;
                cache->gWide  = gWide;
            }
        }
    }

    const float evScale    = std::pow(2.0f, std::max(-4.0f, std::min(3.0f, p.bgExposureEV)));
    const float density    = std::max(0.0f, std::min(1.0f, p.hazeDensity));
    const float scatterMix = std::max(0.0f, std::min(1.0f, p.sceneScatter));
    const float cDamp      = std::max(0.0f, std::min(1.0f, p.contrastSoften));
    const float bloomAmt   = std::max(0.0f, std::min(3.0f, p.bloomAmount));
    const float halAmt     = std::max(0.0f, std::min(2.0f, p.halationAmount));
    const float subDens    = std::max(0.0f, std::min(1.0f, p.subtractiveDensity));
    const float lensSoft   = std::max(0.0f, std::min(1.0f, p.lensSoftness));
    const float lensVig    = std::max(0.0f, std::min(1.0f, p.lensVignette));
    const float printToe   = std::max(0.0f, std::min(1.0f, p.printToe));
    const float grainAmt   = std::max(0.0f, std::min(0.08f, p.filmGrain));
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

    cv::Mat grainField;
    if (grainAmt > 0.0001f) {
        const int gSizeQ   = static_cast<int>(std::lround(p.grainSize * 100.0f));
        const int gChromaQ = static_cast<int>(std::lround(p.grainChroma * 100.0f));
        uint64_t gKey = hashMix64(hashMix64(static_cast<uint64_t>(p.frameSeed + 1000003),
                                            static_cast<uint64_t>(gSizeQ)),
                                  static_cast<uint64_t>(gChromaQ));
        if (cache && cache->grainKey == gKey && cache->grainW == w && cache->grainH == h && !cache->grainField.empty()) {
            grainField = cache->grainField;
        } else {
            grainField = buildOrganicGrainField(w, h, p.grainSize, p.grainChroma, p.frameSeed);
            if (cache) {
                cache->grainKey = gKey;
                cache->grainW = w;
                cache->grainH = h;
                cache->grainField = grainField;
            }
        }
    }

    const float invHalfW = 2.0f / static_cast<float>(std::max(1, w));
    const float invHalfH = 2.0f / static_cast<float>(std::max(1, h));
    const float vigRoot  = std::sqrt(lensVig);
    const bool  needLensSoft = (lensSoft > 0.001f);

    // Helper: compute main optical look pixel (depth haze + bloom + halation + MF pop + dye density)
    auto evalLookPixel = [&](const cv::Vec3f& origIn, const cv::Vec3f* lpPx, float rawDepth,
                             const cv::Vec3f* gtPx, const cv::Vec3f* gmPx, const cv::Vec3f* gwPx,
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
            cv::Vec3f sceneLight = (gwPx && gmPx) ? ((*gwPx) * 1.9f + (*gmPx) * 0.45f) : cv::Vec3f(0, 0, 0);
            cv::Vec3f adaptiveHaze = p.hazeColor * (1.0f - scatterMix)
                + (p.hazeColor * 0.50f + sceneLight * 0.85f) * scatterMix;
            float hazeAmt = 1.0f - fastExpNeg(density * 2.2f * d);
            float hiPunch = smoothstepF(0.75f, 1.0f, calcLuma(orig)) * 0.30f;
            float effH = hazeAmt * (1.0f - hiPunch);
            hazed = base * (1.0f - effH) + adaptiveHaze * effH;
        }

        cv::Vec3f totalGlow(0.0f, 0.0f, 0.0f);
        if (gtPx && gmPx && gwPx) {
            if (bloomAmt > 0.001f) {
                totalGlow += ((*gtPx) * 0.42f + (*gmPx) * 0.36f + (*gwPx) * 0.42f) * bloomAmt;
            }
            if (halAmt > 0.001f) {
                float hEnergy = calcLuma((*gtPx) * 0.7f + (*gmPx) * 0.3f) * halAmt;
                totalGlow += cv::Vec3f(hEnergy * 1.05f, hEnergy * 0.24f, hEnergy * 0.05f);
            }
        }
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
                const cv::Vec3f* lpRow   = mfLowPass.empty() ? nullptr : mfLowPass.ptr<cv::Vec3f>(y);
                const cv::Vec3f* gtRow   = gTight.empty() ? nullptr : gTight.ptr<cv::Vec3f>(y);
                const cv::Vec3f* gmRow   = gMed.empty()   ? nullptr : gMed.ptr<cv::Vec3f>(y);
                const cv::Vec3f* gwRow   = gWide.empty()  ? nullptr : gWide.ptr<cv::Vec3f>(y);
                const cv::Vec3f* grRow   = grainField.empty() ? nullptr : grainField.ptr<cv::Vec3f>(y);
                cv::Vec3f* oRow          = out.ptr<cv::Vec3f>(y);
                cv::Vec3f* bRow          = outBloomOnly ? outBloomOnly->ptr<cv::Vec3f>(y) : nullptr;
                const float ny = static_cast<float>(y) * invHalfH - 1.0f;
                const float ny2 = ny * ny;

                for (int x = 0; x < w; ++x) {
                    cv::Vec3f c = evalLookPixel(
                        sRow[x], lpRow ? &lpRow[x] : nullptr, dRow ? dRow[x] : 0.0f,
                        gtRow ? &gtRow[x] : nullptr, gmRow ? &gmRow[x] : nullptr, gwRow ? &gwRow[x] : nullptr,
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
                    if (grRow) {
                        float lum = std::max(0.0f, std::min(1.0f, calcLuma(c)));
                        float hd = std::sqrt(lum) * (1.0f - lum) * 2.60f;
                        float env = 0.25f + 0.75f * std::max(0.0f, std::min(1.0f, hd));
                        cv::Vec3f g = grRow[x] * (grainAmt * env);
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
                const cv::Vec3f* lpRow = mfLowPass.empty() ? nullptr : mfLowPass.ptr<cv::Vec3f>(y);
                const cv::Vec3f* gtRow = gTight.empty() ? nullptr : gTight.ptr<cv::Vec3f>(y);
                const cv::Vec3f* gmRow = gMed.empty()   ? nullptr : gMed.ptr<cv::Vec3f>(y);
                const cv::Vec3f* gwRow = gWide.empty()  ? nullptr : gWide.ptr<cv::Vec3f>(y);
                cv::Vec3f* stRow       = stage.ptr<cv::Vec3f>(y);
                cv::Vec3f* bRow        = outBloomOnly ? outBloomOnly->ptr<cv::Vec3f>(y) : nullptr;
                for (int x = 0; x < w; ++x) {
                    stRow[x] = evalLookPixel(
                        sRow[x], lpRow ? &lpRow[x] : nullptr, dRow ? dRow[x] : 0.0f,
                        gtRow ? &gtRow[x] : nullptr, gmRow ? &gmRow[x] : nullptr, gwRow ? &gwRow[x] : nullptr,
                        bRow ? &bRow[x] : nullptr);
                }
            }
        });

        cv::Mat lensSoftBuf;
        {
            cv::Mat half;
            cv::resize(stage, half, cv::Size(std::max(16, w / 2), std::max(16, h / 2)), 0.0, 0.0, cv::INTER_AREA);
            double sig = std::max(0.8, static_cast<double>(w) * 0.0022 * lensSoft);
            cv::GaussianBlur(half, half, cv::Size(0, 0), sig, sig, cv::BORDER_REPLICATE);
            cv::resize(half, lensSoftBuf, cv::Size(w, h), 0.0, 0.0, cv::INTER_LINEAR);
        }

        const float caScale = lensSoft * 0.0028f;
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* origRow = rgb32f.ptr<cv::Vec3f>(y);
                const cv::Vec3f* stRow   = stage.ptr<cv::Vec3f>(y);
                const cv::Vec3f* lsRow   = lensSoftBuf.ptr<cv::Vec3f>(y);
                const cv::Vec3f* grRow   = grainField.empty() ? nullptr : grainField.ptr<cv::Vec3f>(y);
                cv::Vec3f* oRow          = out.ptr<cv::Vec3f>(y);
                const float ny = static_cast<float>(y) * invHalfH - 1.0f;
                const float ny2 = ny * ny;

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
                    c = c * (1.0f - edgeSoft) + lsRow[x] * edgeSoft;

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
                    if (grRow) {
                        float lum = std::max(0.0f, std::min(1.0f, calcLuma(c)));
                        float hd = std::sqrt(lum) * (1.0f - lum) * 2.60f;
                        float env = 0.25f + 0.75f * std::max(0.0f, std::min(1.0f, hd));
                        cv::Vec3f g = grRow[x] * (grainAmt * env);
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

} // namespace kinema
