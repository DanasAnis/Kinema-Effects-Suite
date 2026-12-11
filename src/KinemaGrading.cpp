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
    float px = static_cast<float>(x) + static_cast<float>((seed * 37) % 251);
    float py = static_cast<float>(y) + static_cast<float>((seed * 53) % 257);
    float v = std::fmod(0.06711056f * px + 0.00583715f * py, 1.0f);
    return std::fmod(52.9829189f * v, 1.0f);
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
                        cv::Mat* outNormalsVis, cv::Mat* outLightOnly) {
    const int w = rgb32f.cols;
    const int h = rgb32f.rows;
    cv::Mat normals = computeDepthNormals(depth32f, p.normalStrength, p.normalSmoothPx);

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
// 3. Kinema Cinematic Haze + 35mm Filmic Halation & Grain
// =========================================================================

cv::Mat renderCinematicHaze(const cv::Mat& rgb32f, const cv::Mat& effectiveDepth32f,
                            const CinematicHazeParams& p, cv::Mat* outBloomOnly) {
    const int w = rgb32f.cols;
    const int h = rgb32f.rows;

    // 1. Remap depth near/far and extract soft-knee highlights + halation source
    const float dNear = std::max(0.0f, std::min(0.98f, p.depthNear));
    const float dFar  = std::max(dNear + 0.04f, std::min(1.5f, p.depthFar));
    const float hiTh  = std::max(0.15f, std::min(0.98f, p.bloomThresh));

    cv::Mat mappedDepth(h, w, CV_32FC1);
    cv::Mat hiExtract(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            const float* dRow     = effectiveDepth32f.ptr<float>(y);
            float* mdRow          = mappedDepth.ptr<float>(y);
            cv::Vec3f* hiRow      = hiExtract.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) {
                float dm = smoothstepF(dNear, dFar, dRow[x]);
                mdRow[x] = dm;

                float lum = calcLuma(sRow[x]);
                // Soft quadratic highlight knee
                constexpr float knee = 0.22f;
                float soft = std::max(0.0f, std::min(2.0f * knee, lum - hiTh + knee));
                float quad = (soft * soft) / (4.0f * knee);
                float hw = std::max(0.0f, std::min(1.0f, std::max(quad, lum - hiTh) / std::max(0.05f, 1.0f - hiTh + knee * 0.5f)));
                hiRow[x] = sRow[x] * hw;
            }
        }
    });

    // 2. Fast 3-octave pyramid optical bloom + wide scene scatter
    cv::Mat gTight, gMed, gWide;
    buildPyramidBloom(hiExtract, p.bloomSpread, gTight, gMed, gWide);

    const float evScale = std::pow(2.0f, std::max(-4.0f, std::min(3.0f, p.bgExposureEV)));
    const float density = std::max(0.0f, std::min(1.0f, p.hazeDensity));
    const float scatterMix = std::max(0.0f, std::min(1.0f, p.sceneScatter));
    const float cDamp = std::max(0.0f, std::min(1.0f, p.contrastSoften));
    const float bloomAmt = std::max(0.0f, std::min(3.0f, p.bloomAmount));
    const float halAmt = std::max(0.0f, std::min(2.0f, p.halationAmount));
    const float grainAmt = std::max(0.0f, std::min(0.06f, p.filmGrain));
    const float mixAmt = std::max(0.0f, std::min(1.0f, p.masterMix));

    if (outBloomOnly) outBloomOnly->create(h, w, CV_32FC3);

    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow  = rgb32f.ptr<cv::Vec3f>(y);
            const float* mdRow     = mappedDepth.ptr<float>(y);
            const cv::Vec3f* gtRow = gTight.ptr<cv::Vec3f>(y);
            const cv::Vec3f* gmRow = gMed.ptr<cv::Vec3f>(y);
            const cv::Vec3f* gwRow = gWide.ptr<cv::Vec3f>(y);
            cv::Vec3f* oRow        = out.ptr<cv::Vec3f>(y);
            cv::Vec3f* bRow        = outBloomOnly ? outBloomOnly->ptr<cv::Vec3f>(y) : nullptr;

            for (int x = 0; x < w; ++x) {
                const cv::Vec3f orig = sRow[x];
                const float d = mdRow[x];

                // Photometric bg exposure + distant contrast compression
                cv::Vec3f relit = orig * evScale;
                float damp = cDamp * d * 0.65f;
                relit = cv::Vec3f(
                    0.45f + (relit[0] - 0.45f) * (1.0f - damp),
                    0.45f + (relit[1] - 0.45f) * (1.0f - damp),
                    0.45f + (relit[2] - 0.45f) * (1.0f - damp)
                );
                cv::Vec3f base = orig * (1.0f - d) + relit * d;

                // Scene-adaptive Beer-Lambert haze scattering
                cv::Vec3f sceneLight = gwRow[x] * 1.9f + gmRow[x] * 0.45f;
                cv::Vec3f adaptiveHaze = p.hazeColor * (1.0f - scatterMix)
                    + (p.hazeColor * 0.50f + sceneLight * 0.85f) * scatterMix;

                float hazeAmt = 1.0f - std::exp(-density * 2.2f * d);
                float hiPunch = smoothstepF(0.75f, 1.0f, calcLuma(orig)) * 0.30f;
                cv::Vec3f hazed = base * (1.0f - hazeAmt * (1.0f - hiPunch))
                                + adaptiveHaze * (hazeAmt * (1.0f - hiPunch));

                // Multi-scale optical bloom + classic 35mm warm red-orange film halation
                cv::Vec3f bloom = (gtRow[x] * 0.42f + gmRow[x] * 0.36f + gwRow[x] * 0.42f) * bloomAmt;
                cv::Vec3f halation(0.0f, 0.0f, 0.0f);
                if (halAmt > 0.001f) {
                    float hEnergy = calcLuma(gtRow[x] * 0.7f + gmRow[x] * 0.3f) * halAmt;
                    halation = cv::Vec3f(hEnergy * 1.05f, hEnergy * 0.24f, hEnergy * 0.05f);
                }

                cv::Vec3f totalGlow = bloom + halation;
                if (bRow) bRow[x] = filmicShoulder(totalGlow, p.filmicRolloff);

                cv::Vec3f combined = filmicShoulder(hazed + totalGlow, p.filmicRolloff);

                // Optional subtle organic monochrome TPDF film grain
                if (grainAmt > 0.0001f) {
                    float n1 = ignHash(x, y, p.frameSeed);
                    float n2 = ignHash(x + 19, y + 41, p.frameSeed + 7);
                    float gVal = ((n1 + n2) - 1.0f) * grainAmt;
                    // Shadow-protected slight grain bell curve
                    float lum = calcLuma(combined);
                    float bell = 4.0f * lum * (1.0f - lum);
                    float g = gVal * (0.35f + 0.65f * std::max(0.0f, bell));
                    combined[0] = std::max(0.0f, combined[0] + g);
                    combined[1] = std::max(0.0f, combined[1] + g);
                    combined[2] = std::max(0.0f, combined[2] + g);
                }

                oRow[x] = orig * (1.0f - mixAmt) + combined * mixAmt;
            }
        }
    });
    return out;
}

} // namespace kinema
