#include "KinemaBeauty.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace kinema {
namespace {

inline float clampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
inline float clamp01(float v) { return clampF(v, 0.0f, 1.0f); }

inline float smoothstepF(float e0, float e1, float x) {
    float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

inline float srgbToLin(float c) {
    c = clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linToSrgb(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline cv::Vec3f srgbToOklab(const cv::Vec3f& srgb) {
    float r = srgbToLin(srgb[0]);
    float g = srgbToLin(srgb[1]);
    float b = srgbToLin(srgb[2]);
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float l_ = std::cbrt(std::max(0.0f, l));
    float m_ = std::cbrt(std::max(0.0f, m));
    float s_ = std::cbrt(std::max(0.0f, s));
    return cv::Vec3f(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}

inline cv::Vec3f oklabToSrgb(const cv::Vec3f& lab) {
    float l_ = lab[0] + 0.3963377774f * lab[1] + 0.2158037573f * lab[2];
    float m_ = lab[0] - 0.1055613458f * lab[1] - 0.0638541728f * lab[2];
    float s_ = lab[0] - 0.0894841775f * lab[1] - 1.2914855480f * lab[2];
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    float r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    float g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    float b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    return cv::Vec3f(linToSrgb(r), linToSrgb(g), linToSrgb(b));
}

// Universal Fitzpatrick I-VI luminance-relative Oklab skin probability
inline float skinProbOklab(const cv::Vec3f& lab) {
    const float L = lab[0];
    const float C = std::sqrt(lab[1] * lab[1] + lab[2] * lab[2]);
    const float relC = C / std::max(0.18f, L);
    if (L < 0.09f || L > 0.985f || C < 0.009f || relC < 0.048f || relC > 0.56f) return 0.0f;
    float hue = std::atan2(lab[2], lab[1]);
    float dH = hue - 0.86f;
    if (dH >  3.14159265f) dH -= 6.2831853f;
    if (dH < -3.14159265f) dH += 6.2831853f;
    const float darkBlend  = 1.0f - smoothstepF(0.22f, 0.52f, L);
    const float leftWidth  = 0.52f + 0.14f * darkBlend;
    const float rightWidth = 0.62f + 0.12f * darkBlend;
    const float hueW = (dH < 0.0f) ? std::exp(-0.5f * (dH / leftWidth) * (dH / leftWidth))
                                   : std::exp(-0.5f * (dH / rightWidth) * (dH / rightWidth));
    if (hueW < 0.02f) return 0.0f;
    const float minAbsC = 0.017f * (1.0f - darkBlend) + 0.011f * darkBlend;
    const float absCW = smoothstepF(minAbsC * 0.70f, minAbsC * 1.85f, C);
    const float relCW = smoothstepF(0.052f, 0.115f, relC) * (1.0f - smoothstepF(0.34f, 0.54f, relC));
    const float lumW  = smoothstepF(0.10f, 0.22f, L) * (1.0f - smoothstepF(0.91f, 0.985f, L));
    return clamp01(hueW * absCW * relCW * lumW);
}

inline float lumaOf(const cv::Vec3f& c) {
    return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

inline cv::Vec3f sampleBilinear3f(const cv::Mat& img, float fx, float fy) {
    const int w = img.cols, h = img.rows;
    fx = clampF(fx, 0.0f, static_cast<float>(w - 1));
    fy = clampF(fy, 0.0f, static_cast<float>(h - 1));
    int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    int x1 = std::min(w - 1, x0 + 1), y1 = std::min(h - 1, y0 + 1);
    float tx = fx - x0, ty = fy - y0;
    const cv::Vec3f* r0 = img.ptr<cv::Vec3f>(y0);
    const cv::Vec3f* r1 = img.ptr<cv::Vec3f>(y1);
    cv::Vec3f top = r0[x0] * (1.0f - tx) + r0[x1] * tx;
    cv::Vec3f bot = r1[x0] * (1.0f - tx) + r1[x1] * tx;
    return top * (1.0f - ty) + bot * ty;
}

} // namespace

cv::Mat renderBeauty(const cv::Mat& rgb32f, const BeautyParams& p,
                     int viewMode, const cv::Mat& peopleMatte32f,
                     const cv::Mat& faceMask32f) {
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) return rgb32f.clone();
    if (viewMode != 2 && p.isNoOp()) return rgb32f.clone();

    const int w = rgb32f.cols;
    const int h = rgb32f.rows;
    const float skinEven    = clamp01(p.skinEven);
    const float blemishHeal = clamp01(p.blemishHeal);
    const float underEye    = clamp01(p.underEye);
    const float toneEven    = clamp01(p.toneEven);
    const float poreKeep    = clamp01(p.poreKeep);
    const float softGlow    = clamp01(p.softGlow);
    const float mixAmt      = clamp01(p.masterMix);
    const bool usePpl       = (p.aiPeopleOnly && !peopleMatte32f.empty() &&
                               peopleMatte32f.cols == w && peopleMatte32f.rows == h);
    const bool hasFaceMask  = (!faceMask32f.empty() && faceMask32f.type() == CV_32FC3);

    cv::Mat upFaceMask;
    if (hasFaceMask) {
        if (faceMask32f.cols == w && faceMask32f.rows == h) upFaceMask = faceMask32f;
        else cv::resize(faceMask32f, upFaceMask, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    }

    // Build compact 3-scale Gaussian pyramid (fine / mid / broad) matching GPU shader!
    const float scF = std::min(0.5f, 960.0f / static_cast<float>(std::max(1, std::max(w, h))));
    const int fW = std::max(16, static_cast<int>(std::lround(w * scF)));
    const int fH = std::max(16, static_cast<int>(std::lround(h * scF)));
    const int mW = std::max(16, fW / 2);
    const int mH = std::max(16, fH / 2);
    const int bW = std::max(16, mW / 2);
    const int bH = std::max(16, mH / 2);

    cv::Mat baseF, baseM, baseB, blurF, blurM, blurB, upF, upM, upB;
    cv::resize(rgb32f, baseF, cv::Size(fW, fH), 0, 0, cv::INTER_AREA);
    cv::resize(baseF,  baseM, cv::Size(mW, mH), 0, 0, cv::INTER_AREA);
    cv::resize(baseM,  baseB, cv::Size(bW, bH), 0, 0, cv::INTER_AREA);

    const float sigF = std::max(1.0f, static_cast<float>(std::max(fW, fH)) * 0.0020f);
    const float sigM = std::max(1.6f, static_cast<float>(std::max(mW, mH)) * 0.0075f);
    const float sigB = std::max(2.6f, static_cast<float>(std::max(bW, bH)) * 0.0220f);
    cv::GaussianBlur(baseF, blurF, cv::Size(0, 0), sigF, sigF, cv::BORDER_REPLICATE);
    cv::GaussianBlur(baseM, blurM, cv::Size(0, 0), sigM, sigM, cv::BORDER_REPLICATE);
    cv::GaussianBlur(baseB, blurB, cv::Size(0, 0), sigB, sigB, cv::BORDER_REPLICATE);

    cv::resize(blurF, upF, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    cv::resize(blurM, upM, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    cv::resize(blurB, upB, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);

    // 8-tap ring offsets for localized spot/blemish outlier healing (0.85% of frame height ~ 9px @ 1080p)
    const float ringRadPx = std::max(3.0f, static_cast<float>(h) * 0.0085f);
    static constexpr float kRingDx[8] = { 1.0f, 0.707107f, 0.0f, -0.707107f, -1.0f, -0.707107f,  0.0f,  0.707107f };
    static constexpr float kRingDy[8] = { 0.0f, 0.707107f, 1.0f,  0.707107f,  0.0f, -0.707107f, -1.0f, -0.707107f };
    const float cheekShiftPx = std::max(5.0f, static_cast<float>(h) * 0.030f);

    const int midX = w / 2;
    cv::Mat out(h, w, CV_32FC3);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(h - 1, y + 1);
            const cv::Vec3f* sRow  = rgb32f.ptr<cv::Vec3f>(y);
            const cv::Vec3f* sRowU = rgb32f.ptr<cv::Vec3f>(ym);
            const cv::Vec3f* sRowD = rgb32f.ptr<cv::Vec3f>(yp);
            const cv::Vec3f* fRow  = upF.ptr<cv::Vec3f>(y);
            const cv::Vec3f* mRow  = upM.ptr<cv::Vec3f>(y);
            const cv::Vec3f* bRow  = upB.ptr<cv::Vec3f>(y);
            const float* pRow      = usePpl ? peopleMatte32f.ptr<float>(y) : nullptr;
            const cv::Vec3f* fmRow = hasFaceMask ? upFaceMask.ptr<cv::Vec3f>(y) : nullptr;
            cv::Vec3f* oRow        = out.ptr<cv::Vec3f>(y);

            for (int x = 0; x < w; ++x) {
                const cv::Vec3f orig = sRow[x];
                if (viewMode == 1 && x < midX) { oRow[x] = orig; continue; }
                if (viewMode == 1 && x == midX) { oRow[x] = cv::Vec3f(0.95f, 0.95f, 0.95f); continue; }

                const float pplW = pRow ? clamp01(pRow[x]) : 1.0f;
                const float featKeep = fmRow ? clamp01(fmRow[x][0]) : 1.0f; // 0.0 strictly on eyes/lids/lashes/brows/lips/nostrils
                const float ueMask   = fmRow ? clamp01(fmRow[x][1]) : 0.0f; // 1.0 strictly on infraorbital under-eye crescents
                const float faceZone = fmRow ? clamp01(fmRow[x][2]) : 0.0f;

                const cv::Vec3f labOrig = srgbToOklab(orig);
                const cv::Vec3f labMid  = srgbToOklab(mRow[x]);
                const float origC = std::sqrt(labOrig[1] * labOrig[1] + labOrig[2] * labOrig[2]);
                const float blemishRescue = skinProbOklab(labMid)
                    * smoothstepF(0.18f, 0.32f, labOrig[0])
                    * smoothstepF(0.015f, 0.044f, origC);
                const float skinRaw = std::max(skinProbOklab(labOrig), 0.92f * blemishRescue);

                const int xm = std::max(0, x - 1);
                const int xp = std::min(w - 1, x + 1);
                const float gx = lumaOf(sRow[xp]) - lumaOf(sRow[xm]);
                const float gy = lumaOf(sRowD[x]) - lumaOf(sRowU[x]);
                const float grad = std::sqrt(gx * gx + gy * gy);
                const float edgeShield = smoothstepF(0.035f, 0.14f, grad);
                const float darkShield = 1.0f - smoothstepF(0.13f, 0.23f, labOrig[0]);

                // When 468-pt anatomical landmarks are active, eyes/lids/lashes/brows/lips are strictly zeroed by featKeep,
                // so we can ease edgeShield inside the face to let actual acne/blemish rims & bag creases heal cleanly!
                const float edgeAmt = hasFaceMask ? (0.92f * (1.0f - 0.50f * faceZone)) : 0.92f;
                const float darkHaloShield = hasFaceMask ? 1.0f : smoothstepF(0.18f, 0.30f, labMid[0]);
                const float safeSkin = clamp01(skinRaw * pplW * featKeep * darkHaloShield *
                                               (1.0f - edgeAmt * edgeShield) * (1.0f - darkShield));
                const float blemishSkin = clamp01(skinRaw * pplW * featKeep * darkHaloShield *
                                                  (1.0f - (hasFaceMask ? 0.32f : 0.85f) * edgeShield) *
                                                  (1.0f - darkShield));
                // Anatomical under-eye crescent allows slightly darker/cooler dark circles inside the exact crescent!
                const float ueZone = hasFaceMask
                    ? clamp01(ueMask * featKeep * pplW * clamp01(skinRaw + 0.40f * ueMask) * (1.0f - darkShield))
                    : safeSkin;

                if (viewMode == 2) {
                    const float l = lumaOf(orig) * 0.42f;
                    cv::Vec3f vis(l, l, l);
                    cv::Vec3f peach(1.0f, 0.56f, 0.42f);
                    cv::Vec3f cyan(0.20f, 0.88f, 1.0f);
                    vis = vis * (1.0f - safeSkin * 0.80f) + peach * (safeSkin * 0.80f);
                    if (hasFaceMask && ueZone > 0.01f) {
                        vis = vis * (1.0f - ueZone * 0.85f) + cyan * (ueZone * 0.85f);
                    }
                    oRow[x] = vis;
                    continue;
                }

                if (safeSkin <= 0.002f && blemishSkin <= 0.002f && ueZone <= 0.002f) {
                    oRow[x] = orig;
                    continue;
                }

                // 1. 3-Band Edge-Preserving Frequency Separation (Skin Evening + Broad Under-Eye Bag Flattening + Pore Keep)
                cv::Vec3f res = orig;
                const float bagMidSmooth   = hasFaceMask ? (underEye * 0.85f * ueZone) : 0.0f;
                const float bagBroadFlatten = hasFaceMask ? (underEye * 0.58f * ueZone) : 0.0f;
                const float midReduce = std::max(skinEven * 0.82f * safeSkin, bagMidSmooth);
                if (midReduce > 0.001f || bagBroadFlatten > 0.001f || skinEven > 0.001f) {
                    cv::Vec3f fineTex  = orig - fRow[x];
                    cv::Vec3f midTex   = fRow[x] - mRow[x];
                    cv::Vec3f broadTex = mRow[x] - bRow[x]; // Captures 3D puffy under-eye bag ridge + shadow groove!
                    const float midAtten   = 1.0f - midReduce;
                    const float broadAtten = 1.0f - bagBroadFlatten;
                    const float fineAtten  = 1.0f - skinEven * (1.0f - poreKeep) * 0.58f * safeSkin;
                    res = bRow[x] + broadTex * broadAtten + midTex * midAtten + fineTex * fineAtten;
                    res[0] = clamp01(res[0]); res[1] = clamp01(res[1]); res[2] = clamp01(res[2]);
                }

                // 2. Oklab Ring-Outlier Blemish Healing, Anatomical Under-Eye Refresh & Tone Evening
                if (blemishHeal > 0.001f || underEye > 0.001f || toneEven > 0.001f) {
                    cv::Vec3f lab      = srgbToOklab(res);
                    cv::Vec3f labBroad = srgbToOklab(bRow[x]);

                    // A. True 8-Tap Ring Spot-Outlier Blemish Healer (strictly outside eyes/brows/lips via featKeep!)
                    if (blemishHeal > 0.001f && blemishSkin > 0.002f) {
                        cv::Vec3f ringSum(0.0f, 0.0f, 0.0f);
                        float ringW = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            cv::Vec3f sc = sampleBilinear3f(upF, x + kRingDx[k] * ringRadPx, y + kRingDy[k] * ringRadPx);
                            cv::Vec3f sLab = srgbToOklab(sc);
                            // Prefer clean skin ring neighbors (reject dark hair/eyelash/neighboring-spot outliers!)
                            float sp = skinProbOklab(sLab);
                            float cleanW = (0.12f + 0.88f * sp) * smoothstepF(0.14f, 0.28f, sLab[0]);
                            // Slightly up-weight brighter & less-inflamed ring points (soft upper-trimmed median!)
                            cleanW *= (0.70f + 0.60f * smoothstepF(-0.02f, 0.06f, sLab[0] - labMid[0]));
                            ringSum += sLab * cleanW;
                            ringW += cleanW;
                        }
                        cv::Vec3f refLab = (ringW > 0.05f) ? (ringSum * (1.0f / ringW)) : labMid;
                        refLab = labMid * 0.25f + refLab * 0.75f;

                        const float darkDrop = refLab[0] - lab[0];
                        const float redSpike = lab[1] - refLab[1];
                        const float spotDark = smoothstepF(0.011f, 0.065f, darkDrop);
                        const float spotRed  = smoothstepF(0.006f, 0.036f, redSpike);
                        const float spotW = clamp01(std::max(spotDark * 1.15f, spotRed * 1.35f) * blemishHeal * blemishSkin);
                        if (spotW > 0.002f) {
                            lab[0] = lab[0] + (refLab[0] - lab[0]) * (0.90f * spotW);
                            lab[1] = lab[1] + (refLab[1] - lab[1]) * (0.94f * spotW);
                            lab[2] = lab[2] + (refLab[2] - lab[2]) * (0.86f * spotW);
                        }
                    }

                    // B. Anatomical Under-Eye Bag & Dark Circle Refresh
                    if (underEye > 0.001f && ueZone > 0.002f) {
                        if (hasFaceMask) {
                            // Sample clean upper-cheek tone below the under-eye bag as our true target!
                            cv::Vec3f cheekRgb = sampleBilinear3f(upB, static_cast<float>(x), static_cast<float>(y) + cheekShiftPx);
                            cv::Vec3f labCheek = srgbToOklab(cheekRgb);
                            const float targetL = std::max(labBroad[0], labCheek[0]);
                            const float drop    = clampF(targetL - lab[0], 0.0f, 0.34f);
                            const float cool    = clampF(labCheek[2] - lab[2], 0.0f, 0.08f);
                            const float troughW = smoothstepF(0.005f, 0.068f, drop + cool * 1.5f);
                            const float wEye    = underEye * ueZone;
                            // Strongly lift deep bag shadow grooves toward surrounding cheek tone + freshen hollow
                            const float liftAmt = drop * 1.05f * (0.48f + 0.52f * troughW) + 0.058f * (1.0f - smoothstepF(0.74f, 0.92f, lab[0]));
                            lab[0] = clamp01(lab[0] + liftAmt * wEye);
                            // Neutralize cool/purplish/dark-brown circle cast toward natural cheek hue
                            const float tintW = clamp01(0.88f * wEye * (0.40f + 0.60f * troughW));
                            lab[1] = lab[1] + (labCheek[1] - lab[1]) * (0.62f * tintW);
                            lab[2] = lab[2] + (labCheek[2] - lab[2]) * (0.86f * tintW);
                        } else {
                            // Fallback without face models (strictly guarded against dark eye contours)
                            const float trough   = clampF(labBroad[0] - lab[0], 0.0f, 0.20f);
                            const float coolCast = clampF(labBroad[2] - lab[2], 0.0f, 0.06f);
                            const float troughW  = smoothstepF(0.014f, 0.085f, trough + coolCast * 1.5f);
                            const float eyeGuard = smoothstepF(0.22f, 0.36f, lab[0]) * (1.0f - smoothstepF(0.76f, 0.92f, lab[0]));
                            const float wEye     = underEye * safeSkin * eyeGuard;
                            lab[0] = clamp01(lab[0] + trough * 0.55f * wEye * (0.30f + 0.70f * troughW));
                            const float tintW = clamp01(0.65f * wEye * troughW);
                            lab[1] = lab[1] + (labBroad[1] - lab[1]) * (0.40f * tintW);
                            lab[2] = lab[2] + (labBroad[2] - lab[2]) * (0.72f * tintW);
                        }
                    }

                    // C. Skin Tone Evening: smooth blotchy red/yellow chromatic patchiness
                    if (toneEven > 0.001f && safeSkin > 0.002f) {
                        const float tW = toneEven * 0.58f * safeSkin;
                        lab[1] = lab[1] + (labBroad[1] - lab[1]) * tW;
                        lab[2] = lab[2] + (labBroad[2] - lab[2]) * (tW * 0.85f);
                    }

                    res = oklabToSrgb(lab);
                }

                // 3. Optional Subtle Cinema Beauty Soft-Light Diffusion
                if (softGlow > 0.001f && safeSkin > 0.002f) {
                    const float glowW = softGlow * 0.30f * safeSkin;
                    cv::Vec3f screen(
                        1.0f - (1.0f - res[0]) * (1.0f - mRow[x][0]),
                        1.0f - (1.0f - res[1]) * (1.0f - mRow[x][1]),
                        1.0f - (1.0f - res[2]) * (1.0f - mRow[x][2])
                    );
                    res = res * (1.0f - glowW) + screen * glowW;
                }

                oRow[x] = orig * (1.0f - mixAmt) + res * mixAmt;
            }
        }
    });

    return out;
}

} // namespace kinema
