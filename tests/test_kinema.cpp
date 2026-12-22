#include "KinemaColorChecker.h"
#include "KinemaColorPunch.h"
#include "KinemaCore.h"
#include "KinemaGrading.h"
#include "KinemaMatte.h"
#include "KinemaOptics.h"
#include "KinemaPalette.h"
#include "ofxCore.h"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>

using namespace kinema;

static cv::Mat makeScene(int w, int h) {
    cv::Mat rgb(h, w, CV_32FC3);
    for (int y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / h;
        cv::Vec3f* row = rgb.ptr<cv::Vec3f>(y);
        for (int x = 0; x < w; ++x) {
            if (fy < 0.45f) row[x] = cv::Vec3f(0.32f + 0.35f * fy, 0.54f + 0.25f * fy, 0.94f);
            else {
                float g = (fy - 0.45f) / 0.55f;
                row[x] = cv::Vec3f(0.20f + 0.20f * g, 0.32f + 0.14f * g, 0.16f + 0.10f * g);
            }
        }
    }
    // Bright background specular points (to test bokeh highlights)
    cv::circle(rgb, cv::Point(w * 20 / 100, h * 30 / 100), 6, cv::Scalar(1.0f, 0.96f, 0.85f), -1, cv::LINE_AA);
    cv::circle(rgb, cv::Point(w * 80 / 100, h * 28 / 100), 6, cv::Scalar(1.0f, 0.90f, 0.70f), -1, cv::LINE_AA);
    // Foreground silhouette in center
    cv::circle(rgb, cv::Point(w / 2, h * 38 / 100), h / 8, cv::Scalar(0.82f, 0.64f, 0.52f), -1, cv::LINE_AA);
    cv::ellipse(rgb, cv::Point(w / 2, h * 72 / 100), cv::Size(w / 7, h / 4), 0.0, 0.0, 360.0,
                cv::Scalar(0.75f, 0.15f, 0.15f), -1, cv::LINE_AA);
    return rgb;
}

static cv::Mat computeLuma(const cv::Mat& rgb) {
    cv::Mat l(rgb.rows, rgb.cols, CV_32FC1);
    for (int y = 0; y < rgb.rows; ++y) {
        const cv::Vec3f* s = rgb.ptr<cv::Vec3f>(y);
        float* d = l.ptr<float>(y);
        for (int x = 0; x < rgb.cols; ++x) d[x] = 0.2126f * s[x][0] + 0.7152f * s[x][1] + 0.0722f * s[x][2];
    }
    return l;
}

int main(int argc, char** argv) {
    const std::string modelsDir = (argc > 1) ? argv[1] : KinemaCore::defaultModelsDir();
    const std::string ofxPath = (argc > 2) ? argv[2] : "";

    // 1. Verify multi-plugin OFX bundle
    if (!ofxPath.empty()) {
        void* h = dlopen(ofxPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            std::cerr << "FAIL: dlopen(" << ofxPath << "): " << dlerror() << "\n";
            return 1;
        }
        auto numFn = reinterpret_cast<int(*)()>(dlsym(h, "OfxGetNumberOfPlugins"));
        auto getFn = reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(h, "OfxGetPlugin"));
        if (!numFn || !getFn || numFn() != 10) {
            std::cerr << "FAIL: Expected 10 OFX plugins, got " << (numFn ? numFn() : -1) << "\n";
            return 1;
        }
        for (int i = 0; i < 10; ++i) {
            OfxPlugin* p = getFn(i);
            std::cout << "PASS: Plugin[" << i << "] -> " << p->pluginIdentifier
                      << " v" << p->pluginVersionMajor << "." << p->pluginVersionMinor << "\n";
        }
        dlclose(h);
    }

    cv::Mat rgb = makeScene(1280, 720);
    cv::Mat luma = computeLuma(rgb);
    auto& core = KinemaCore::instance();

    auto benchModel = [&](ModelKind kind, PanopticTarget pt, const char* label, cv::Mat* saveMatte = nullptr) -> bool {
        InferenceRequest req;
        req.kind = kind;
        req.panopticTarget = pt;
        req.backend = ComputeBackend::AutoBest;
        req.modelsDir = modelsDir;
        req.depthLongSide = 504;
        req.skyToFar = true;
        req.frameIndex = 10;

        auto t0 = std::chrono::steady_clock::now();
        InferenceOutput r1 = core.getOrInfer(rgb, luma, req);
        auto t1 = std::chrono::steady_clock::now();
        double msCold = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!r1.ok || r1.matte32f.empty()) {
            std::cerr << "FAIL [" << label << "] cold: " << r1.error << "\n";
            return false;
        }

        // Warmed-up 2nd frame (frame 11 -> tests real per-frame inference speed without shader compile!)
        req.frameIndex = 11;
        auto t2 = std::chrono::steady_clock::now();
        InferenceOutput r2 = core.getOrInfer(rgb, luma, req);
        auto t3 = std::chrono::steady_clock::now();
        double msWarm = std::chrono::duration<double, std::milli>(t3 - t2).count();
        if (!r2.ok) {
            std::cerr << "FAIL [" << label << "] warm: " << r2.error << "\n";
            return false;
        }

        // Shared cache hit (frame 10 again -> tests cross-plugin reuse speed!)
        req.frameIndex = 10;
        auto t4 = std::chrono::steady_clock::now();
        InferenceOutput r3 = core.getOrInfer(rgb, luma, req);
        auto t5 = std::chrono::steady_clock::now();
        double msCache = std::chrono::duration<double, std::milli>(t5 - t4).count();
        if (!r3.ok || !r3.fromCache) {
            std::cerr << "FAIL [" << label << "] cache hit missed!\n";
            return false;
        }

        double mn = 0, mx = 0;
        cv::minMaxLoc(r2.matte32f, &mn, &mx);
        std::cout << "PASS [" << label << "] provider=" << r2.provider
                  << " raw=" << r2.matte32f.cols << "x" << r2.matte32f.rows
                  << " cold=" << msCold << "ms warm=" << msWarm << "ms cache=" << msCache << "ms"
                  << " range=[" << mn << ", " << mx << "]\n";
        if (saveMatte) *saveMatte = r2.matte32f.clone();
        return true;
    };

    cv::Mat depthRaw;
    bool ok1 = benchModel(ModelKind::Subject,  PanopticTarget::People, "Subject/BiRefNet");
    bool ok2 = benchModel(ModelKind::Depth,    PanopticTarget::People, "Depth/DA3", &depthRaw);
    bool ok3 = benchModel(ModelKind::Panoptic, PanopticTarget::Sky,    "Panoptic/EoMT-S Sky");

    // 2. Test Kinema Lens DOF (fast half-res bokeh), Subject Accent, 3D Relight, and Cinematic Haze at 1280x720
    bool okDof = false, okAccent = false, okRelight = false, okHaze = false;
    if (ok2 && !depthRaw.empty()) {
        cv::Mat depthFull = refineMatteWithGuide(depthRaw, luma, 0.65f);

        auto td0 = std::chrono::steady_clock::now();
        LensDofParams dp;
        dp.focusDepth = sampleFocusDepthAtPoint(depthFull, 0.5f, 0.5f);
        dp.focusRange = 0.15f;
        dp.maxBlurPx = 18.0f;
        dp.highlightBoost = 0.8f;
        dp.sampleCount = 24;
        cv::Mat dof = renderOpticalDOF(rgb, depthFull, dp, true);
        auto td1 = std::chrono::steady_clock::now();
        double msDof = std::chrono::duration<double, std::milli>(td1 - td0).count();
        double dmn = 0, dmx = 0;
        cv::minMaxLoc(dof, &dmn, &dmx);
        okDof = !dof.empty() && dof.size() == rgb.size() && std::isfinite(dmn) && std::isfinite(dmx);
        std::cout << (okDof ? "PASS" : "FAIL") << " [Kinema Lens DOF 720p fast] focusDepth=" << dp.focusDepth
                  << " time=" << msDof << "ms range=[" << dmn << ", " << dmx << "]\n";

        // Subject Accent
        auto ta0 = std::chrono::steady_clock::now();
        cv::Mat subMatte = 1.0f - depthFull;
        SubjectAccentParams ap;
        cv::Mat acc = renderSubjectAccent(rgb, subMatte, ap);
        auto ta1 = std::chrono::steady_clock::now();
        double msAcc = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
        okAccent = !acc.empty() && acc.size() == rgb.size();
        std::cout << (okAccent ? "PASS" : "FAIL") << " [Kinema Subject Accent 720p] time=" << msAcc << "ms\n";

        // 3D Relight (cold normals vs cached-normals slider drag!)
        auto tr0 = std::chrono::steady_clock::now();
        Relight3DParams rp;
        cv::Mat nVis, lOnly;
        cv::Mat preNorm = computeDepthNormals(depthFull, rp.normalStrength, rp.normalSmoothPx);
        cv::Mat relit = renderRelight3D(rgb, depthFull, rp, &nVis, &lOnly, &preNorm);
        auto tr1 = std::chrono::steady_clock::now();
        rp.azimuthDeg = 35.0f; // simulated slider drag
        auto tr2 = std::chrono::steady_clock::now();
        cv::Mat relitDrag = renderRelight3D(rgb, depthFull, rp, nullptr, nullptr, &preNorm);
        auto tr3 = std::chrono::steady_clock::now();
        double msRel = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        double msRelDrag = std::chrono::duration<double, std::milli>(tr3 - tr2).count();
        okRelight = !relit.empty() && !relitDrag.empty() && !nVis.empty() && !lOnly.empty();
        std::cout << (okRelight ? "PASS" : "FAIL") << " [Kinema 3D Relight 720p] cold=" << msRel
                  << "ms sliderDrag=" << msRelDrag << "ms\n";

        // AI Cinematic Haze + Filmic Cinema White Balance + Halation + Medium Format + Analog Film
        CinematicHazeCache hCache;
        const uint64_t fHash = KinemaCore::computeFrameHash(luma);
        auto th0 = std::chrono::steady_clock::now();
        CinematicHazeParams hp;
        hp.wbTemp             = 0.35f;
        hp.wbTint             = 0.12f;
        hp.halationAmount     = 0.4f;
        hp.mediumFormatPop    = 0.55f;
        hp.subtractiveDensity = 0.40f;
        hp.lensSoftness       = 0.0f; // test fast fused single-pass path
        hp.lensVignette       = 0.35f;
        hp.printToe           = 0.20f;
        hp.filmGrain          = 0.018f;
        hp.grainSize          = 1.35f;
        hp.grainChroma        = 0.40f;
        hp.gateWeave          = 0.25f;
        hp.filmFlicker        = 0.20f;
        hp.filmDust           = 0.20f;
        hp.frameSeed          = 12;
        cv::Mat bOnly;
        cv::Mat hazed = renderCinematicHaze(rgb, depthFull, hp, &bOnly, &hCache, fHash);
        auto th1 = std::chrono::steady_clock::now();
        hp.hazeDensity = 0.52f; // simulated Haze/Bloom/Halation slider drag (hits cached bloom pyramid & MF!)
        auto th2 = std::chrono::steady_clock::now();
        cv::Mat hazedDrag = renderCinematicHaze(rgb, depthFull, hp, nullptr, &hCache, fHash);
        auto th3 = std::chrono::steady_clock::now();
        double msHaze = std::chrono::duration<double, std::milli>(th1 - th0).count();
        double msHazeDrag = std::chrono::duration<double, std::milli>(th3 - th2).count();
        double hmn = 0, hmx = 0;
        cv::minMaxLoc(hazed, &hmn, &hmx);

        // Verify Filmic Cinema White Balance + Highlight-Safe Filmic Exposure (+1.5 EV lifts shadows/mids with zero blowout!)
        cv::Mat wbTest(64, 192, CV_32FC3);
        wbTest(cv::Rect(0, 0, 64, 64)).setTo(cv::Scalar(0.15f, 0.15f, 0.15f));    // deep shadow
        wbTest(cv::Rect(64, 0, 64, 64)).setTo(cv::Scalar(0.50f, 0.50f, 0.50f));   // mid-gray
        wbTest(cv::Rect(128, 0, 64, 64)).setTo(cv::Scalar(0.94f, 0.94f, 0.94f));  // bright highlight
        cv::Mat zDepth(64, 192, CV_32FC1, cv::Scalar(0.0f));
        CinematicHazeParams wbP;
        wbP.hazeDensity = 0.0f; wbP.bloomAmount = 0.0f; wbP.halationAmount = 0.0f; wbP.filmicRolloff = 0.0f;
        wbP.wbTemp = 0.65f; wbP.wbTint = 0.0f;
        cv::Mat wbOut = renderCinematicHaze(wbTest, zDepth, wbP);
        cv::Vec3f wbMid = wbOut.at<cv::Vec3f>(32, 96);
        cv::Vec3f wbHi  = wbOut.at<cv::Vec3f>(32, 160);
        bool okWb = (wbMid[0] > wbMid[2] + 0.08f) && (std::abs((wbHi[0] - wbHi[2])) < std::abs((wbMid[0] - wbMid[2])));

        CinematicHazeParams expP;
        expP.hazeDensity = 0.0f; expP.bloomAmount = 0.0f; expP.halationAmount = 0.0f; expP.filmicRolloff = 0.0f;
        expP.exposureEV = 1.5f;
        cv::Mat expOut = renderCinematicHaze(wbTest, zDepth, expP);
        float eSh = expOut.at<cv::Vec3f>(32, 32)[0];
        float eMd = expOut.at<cv::Vec3f>(32, 96)[0];
        float eHi = expOut.at<cv::Vec3f>(32, 160)[0];
        bool okExp = (eSh > 0.23f) && (eMd > 0.60f && eMd < 0.76f) && (eHi > 0.94f && eHi < 0.99f);

        okHaze = !hazed.empty() && !hazedDrag.empty() && !bOnly.empty() && std::isfinite(hmn) && std::isfinite(hmx) && okWb && okExp;
        std::cout << (okHaze ? "PASS" : "FAIL") << " [Kinema Look + Exp/WB + Analog/MF 720p] cold=" << msHaze
                  << "ms sliderDrag=" << msHazeDrag << "ms exp(+1.5EV: 0.15->" << eSh
                  << ", 0.50->" << eMd << ", 0.94->" << eHi << ")\n";
    }

    // 3. Test Kinema Palette (IDT, MKL, Split-Tone Zones + People Protect + .cube Export)
    bool okPalette = true;
    {
        // Build a warm-amber / teal-shadow stylized reference frame
        cv::Mat refImg(256, 256, CV_32FC3);
        for (int y = 0; y < 256; ++y) {
            float fy = static_cast<float>(y) / 255.0f;
            cv::Vec3f* r = refImg.ptr<cv::Vec3f>(y);
            for (int x = 0; x < 256; ++x) {
                if (fy < 0.5f) {
                    // Warm golden highlights
                    r[x] = cv::Vec3f(0.88f, 0.72f - 0.12f * fy, 0.42f);
                } else {
                    // Deep cinematic teal shadows
                    float g = (fy - 0.5f) * 2.0f;
                    r[x] = cv::Vec3f(0.08f + 0.08f * g, 0.24f + 0.14f * g, 0.28f + 0.16f * g);
                }
            }
        }

        const char* mNames[3] = {"IDT", "MKL", "SplitTone"};
        PaletteParams pp;
        pp.lumaStrength = 0.75f;
        pp.chromaStrength = 0.85f;
        pp.gamutGuard = 0.50f;
        pp.masterMix = 1.0f;

        Lut3D lastLut;
        for (int m = 0; m < 3; ++m) {
            auto tp0 = std::chrono::steady_clock::now();
            Lut3D lut = solvePaletteLut(rgb, refImg, static_cast<PaletteMethod>(m), pp.gamutGuard, 17);
            auto tp1 = std::chrono::steady_clock::now();
            cv::Mat matched = applyPaletteLut(rgb, lut, pp);
            auto tp2 = std::chrono::steady_clock::now();
            double msSolve = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            double msApply = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            double mn = 0, mx = 0;
            cv::minMaxLoc(matched, &mn, &mx);
            cv::Scalar diffMean = cv::mean(cv::abs(matched - rgb));
            double avgShift = (diffMean[0] + diffMean[1] + diffMean[2]) / 3.0;
            bool okM = lut.valid() && !matched.empty() && std::isfinite(mn) && std::isfinite(mx) && avgShift > 0.01;
            okPalette = okPalette && okM;
            std::cout << (okM ? "PASS" : "FAIL") << " [Kinema Palette " << mNames[m]
                      << " 720p] solve=" << msSolve << "ms apply=" << msApply
                      << "ms meanShift=" << avgShift << " range=[" << mn << ", " << mx << "]\n";
            if (m == 0) lastLut = lut;
        }

        // Verify .cube export
        std::string tmpCube = "/tmp/kinema_test_palette.cube";
        std::string err;
        bool okExport = exportCubeLut(tmpCube, lastLut, pp, "KinemaTest", &err);
        if (okExport) {
            auto sz = std::filesystem::file_size(tmpCube);
            okExport = (sz > 50000);
            std::filesystem::remove(tmpCube);
        }
        okPalette = okPalette && okExport;
        std::cout << (okExport ? "PASS" : "FAIL") << " [Kinema Palette .cube export]\n";
    }

    // 4. Test Bake AI Mask / 3D Depth -> Zero-AI Playback + Stride Interpolation + Clean Reset
    bool okBake = false;
    {
        const std::string bakeDir = "/tmp/kinema_test_bake_seq";
        core.clearBakedSequence(bakeDir);
        cv::Mat d0(280, 504, CV_32FC1, cv::Scalar(0.20f));
        cv::Mat d2(280, 504, CV_32FC1, cv::Scalar(0.80f));
        bool s0 = KinemaCore::saveBakedFrame(bakeDir, 0, d0);
        bool s2 = KinemaCore::saveBakedFrame(bakeDir, 2, d2);
        bool wm = KinemaCore::writeBakeManifest(bakeDir, 0, 2, 2, 2, "depth_test");
        core.unloadAllSessions(); // Turn AI OFF completely!

        InferenceRequest bReq;
        bReq.kind = ModelKind::Depth;
        bReq.bakedDir = bakeDir;
        bReq.frameIndex = 0;
        auto tb0 = std::chrono::steady_clock::now();
        InferenceOutput b0 = core.getOrInfer(rgb, luma, bReq);
        bReq.frameIndex = 1; // Interpolated between f=0 (0.20) and f=2 (0.80) => should be ~0.50!
        InferenceOutput b1 = core.getOrInfer(rgb, luma, bReq);
        auto tb1 = std::chrono::steady_clock::now();
        double bakeMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count() * 0.5;

        float v0 = b0.ok ? b0.matte32f.at<float>(100, 100) : -1.0f;
        float v1 = b1.ok ? b1.matte32f.at<float>(100, 100) : -1.0f;
        bool cleared = core.clearBakedSequence(bakeDir);
        okBake = s0 && s2 && wm && b0.ok && b1.ok && cleared &&
                 (b0.provider == "Baked (AI Off)") &&
                 std::abs(v0 - 0.20f) < 1e-3f && std::abs(v1 - 0.50f) < 1e-2f;
        std::cout << (okBake ? "PASS" : "FAIL") << " [Kinema Bake 16-bit AI-Off] provider=\"" << b0.provider
                  << "\" v0=" << v0 << " v1_interp=" << v1 << " time=" << bakeMs << "ms/f\n";
    }

    // 5. Test Kinema Palette Skin Tone Perfector (Standalone yellow-cast fix + blue sky untouched)
    bool okSkin = false;
    {
        cv::Mat testImg(128, 256, CV_32FC3);
        // Left half: yellow-tinted camera skin cast (sRGB 0.75, 0.67, 0.42)
        // Right half: pure blue sky (sRGB 0.22, 0.50, 0.90)
        testImg(cv::Rect(0, 0, 128, 128)).setTo(cv::Scalar(0.75f, 0.67f, 0.42f));
        testImg(cv::Rect(128, 0, 128, 128)).setTo(cv::Scalar(0.22f, 0.50f, 0.90f));

        Lut3D idLut = buildIdentityLut(17);
        PaletteParams pp;
        pp.skin.toneCorrect = 0.85f;
        pp.skin.warmthRosy  = 0.35f;
        pp.skin.uniformity  = 0.40f;
        pp.skin.lumaLift    = 0.10f;
        pp.masterMix        = 1.0f;

        cv::Mat fixed = applyPaletteLut(testImg, idLut, pp);
        cv::Vec3f skinIn  = testImg.at<cv::Vec3f>(64, 64);
        cv::Vec3f skinOut = fixed.at<cv::Vec3f>(64, 64);
        cv::Vec3f skyIn   = testImg.at<cv::Vec3f>(64, 192);
        cv::Vec3f skyOut  = fixed.at<cv::Vec3f>(64, 192);

        // Yellow cast removed => (R - G) increases noticeably toward rosy peach, while sky stays untouched!
        float rgIn  = skinIn[0] - skinIn[1];
        float rgOut = skinOut[0] - skinOut[1];
        float skyDiff = std::abs(skyOut[0] - skyIn[0]) + std::abs(skyOut[1] - skyIn[1]) + std::abs(skyOut[2] - skyIn[2]);
        // 5b. Verify Deep Shaded Dark Skin (Fitzpatrick V-VI) responds cleanly to Gold/Rosy while neutral dark gray stays untouched!
        cv::Mat darkImg(128, 256, CV_32FC3);
        darkImg(cv::Rect(0, 0, 128, 128)).setTo(cv::Scalar(0.18f, 0.115f, 0.085f));   // shaded deep Black skin (L ~ 0.22)
        darkImg(cv::Rect(128, 0, 128, 128)).setTo(cv::Scalar(0.12f, 0.12f, 0.12f));   // neutral dark charcoal clothing

        PaletteParams pRosy, pGold;
        pRosy.skin.warmthRosy = +0.85f; pRosy.masterMix = 1.0f;
        pGold.skin.warmthRosy = -0.85f; pGold.masterMix = 1.0f;
        cv::Mat darkRosy = applyPaletteLut(darkImg, idLut, pRosy);
        cv::Mat darkGold = applyPaletteLut(darkImg, idLut, pGold);

        cv::Vec3f dRosy = darkRosy.at<cv::Vec3f>(64, 64);
        cv::Vec3f dGold = darkGold.at<cv::Vec3f>(64, 64);
        cv::Vec3f dGray = darkRosy.at<cv::Vec3f>(64, 192);
        // Rosy increases (R - G) relative to Gold, while Gold increases (G - B) warmth relative to Rosy, and charcoal stays neutral!
        float rosyShift = (dRosy[0] - dRosy[1]) - (dGold[0] - dGold[1]);
        float grayDiff = std::abs(dGray[0] - 0.12f) + std::abs(dGray[1] - 0.12f) + std::abs(dGray[2] - 0.12f);
        bool okDarkSkin = (rosyShift > 0.012f) && (grayDiff < 0.005f);

        okSkin = (rgOut > rgIn + 0.04f) && (skyDiff < 0.005f) && okDarkSkin;
        std::cout << (okSkin ? "PASS" : "FAIL") << " [Kinema Palette Skin Perfector I-VI] yellowSkin("
                  << skinIn[0] << "," << skinIn[1] << "," << skinIn[2] << ") -> ("
                  << skinOut[0] << "," << skinOut[1] << "," << skinOut[2]
                  << ") shadedDarkSkin(rosy-gold dRG=" << rosyShift << ") grayDiff=" << grayDiff << "\n";
    }

    // 6. Test Kinema Color Punch (Log Pre-LUT Safety + Sweet/Wet + Gritty/Wet + 1080p speed)
    bool okPunch = false;
    {
        // Log footage test: black floor 0.09, midtones 0.42, highlight 0.88
        cv::Mat logImg(720, 1280, CV_32FC3);
        logImg(cv::Rect(0, 0, 420, 720)).setTo(cv::Scalar(0.09f, 0.09f, 0.09f));
        logImg(cv::Rect(420, 0, 440, 720)).setTo(cv::Scalar(0.46f, 0.38f, 0.32f));
        logImg(cv::Rect(860, 0, 420, 720)).setTo(cv::Scalar(0.88f, 0.86f, 0.84f));

        ColorPunchParams cp;
        cp.inputSpace = InputSignalMode::LogPreLut;
        cp.colorPunch = 0.75f;
        cp.subDensity = 0.55f;
        cp.wetness    = 0.65f;
        cp.grit       = 0.50f;
        cp.sweetness  = 0.35f;
        cp.highlightGuard = 0.90f;

        auto tp0 = std::chrono::steady_clock::now();
        cv::Mat punchedLog = renderColorPunch(logImg, cp);
        auto tp1 = std::chrono::steady_clock::now();
        double msPunch = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        cv::Vec3f blk = punchedLog.at<cv::Vec3f>(360, 200);
        cv::Vec3f hi  = punchedLog.at<cv::Vec3f>(360, 1000);
        double pmn = 0, pmx = 0;
        cv::minMaxLoc(punchedLog, &pmn, &pmx);

        // Verify Linear HDR preserves > 1.0 highlights
        cv::Mat hdrImg(64, 64, CV_32FC3, cv::Scalar(2.4f, 1.8f, 1.2f));
        ColorPunchParams cpHdr = cp;
        cpHdr.inputSpace = InputSignalMode::LinearHDR;
        cv::Mat punchedHdr = renderColorPunch(hdrImg, cpHdr);
        float hdrPeak = punchedHdr.at<cv::Vec3f>(32, 32)[0];

        okPunch = std::isfinite(pmn) && std::isfinite(pmx) &&
                  (blk[0] >= 0.06f) && (hi[0] <= 0.96f) && (hdrPeak > 1.8f);
        std::cout << (okPunch ? "PASS" : "FAIL") << " [Kinema Color Punch Log/HDR 720p] time=" << msPunch
                  << "ms logBlack=" << blk[0] << " logHi=" << hi[0] << " hdrPeak=" << hdrPeak << "\n";
    }

    // 7. Test Kinema Color Checker (24-Patch ColorChecker Classic: S-Log3, HLG, UniversalLog, Auto-Detect, 3x3 & 3x6, .cube export)
    bool okChecker = false;
    {
        auto encodeSLog3 = [](float x) -> float {
            if (x >= 0.01125f) return (420.0f + std::log10((x + 0.01f) / 0.19f) * 261.5f) / 1023.0f;
            return (x * (171.2102946929f - 95.0f) / 0.01125f + 95.0f) / 1023.0f;
        };
        auto encodeHLG = [](float x) -> float {
            x = std::max(0.0f, x);
            constexpr float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
            if (x <= 1.0f / 12.0f) return std::sqrt(3.0f * x);
            return a * std::log(12.0f * x - b) + c;
        };

        const auto& refLin = getColorCheckerRefLinear709();
        // Simulate a camera with strong yellow-green cast + cross-talk + 0.65-stop underexposure
        auto distortCamLin = [](const cv::Vec3f& c) -> cv::Vec3f {
            float r = 0.62f * (1.06f * c[0] + 0.10f * c[1] - 0.02f * c[2]);
            float g = 0.62f * (0.04f * c[0] + 1.18f * c[1] + 0.05f * c[2]);
            float b = 0.62f * (-0.01f * c[0] + 0.06f * c[1] + 0.78f * c[2]);
            return cv::Vec3f(std::max(0.0f, r), std::max(0.0f, g), std::max(0.0f, b));
        };

        // Render synthetic 1280x720 studio scene with ColorChecker card at [0.22..0.78, 0.18..0.82] in S-Log3
        const int cw = 1280, ch = 720;
        cv::Mat slogFrame(ch, cw, CV_32FC3, cv::Scalar(encodeSLog3(0.24f), encodeSLog3(0.26f), encodeSLog3(0.22f)));
        const int x0 = static_cast<int>(cw * 0.22f), y0 = static_cast<int>(ch * 0.18f);
        const int x1 = static_cast<int>(cw * 0.78f), y1 = static_cast<int>(ch * 0.82f);
        const int cardW = x1 - x0, cardH = y1 - y0;
        // Dark matte card frame
        cv::rectangle(slogFrame, cv::Point(x0, y0), cv::Point(x1, y1),
                      cv::Scalar(encodeSLog3(0.015f), encodeSLog3(0.015f), encodeSLog3(0.015f)), -1);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 6; ++c) {
                int px0 = x0 + static_cast<int>((c + 0.10f) / 6.0f * cardW);
                int px1 = x0 + static_cast<int>((c + 0.90f) / 6.0f * cardW);
                int py0 = y0 + static_cast<int>((r + 0.10f) / 4.0f * cardH);
                int py1 = y0 + static_cast<int>((r + 0.90f) / 4.0f * cardH);
                cv::Vec3f cam = distortCamLin(refLin[r * 6 + c]);
                cv::Scalar col(encodeSLog3(cam[0]), encodeSLog3(cam[1]), encodeSLog3(cam[2]));
                cv::rectangle(slogFrame, cv::Point(px0, py0), cv::Point(px1, py1), col, -1);
            }
        }

        // Auto-detect corners on the S-Log3 frame!
        std::array<cv::Point2f, 4> detCorners{};
        bool detected = autoDetectColorChecker(slogFrame, CheckerSourceSpace::SLog3_SGamut3, detCorners);
        std::array<cv::Point2f, 4> trueCorners = {
            cv::Point2f(0.22f, 0.18f), cv::Point2f(0.78f, 0.18f),
            cv::Point2f(0.78f, 0.82f), cv::Point2f(0.22f, 0.82f)
        };
        const auto useCorners = detected ? detCorners : trueCorners;

        // Sample & solve S-Log3 -> Rec.709 (3x3 Matrix + 3x6 RootPoly)
        auto sampledSLog = sampleCheckerPatches(slogFrame, useCorners, 0);
        ColorCheckerCalibration cal3x3 = solveColorChecker(
            sampledSLog, CheckerSourceSpace::SLog3_SGamut3, CheckerTargetSpace::Rec709,
            CheckerSolveMode::Matrix3x3, 0.15f);
        ColorCheckerCalibration cal3x6 = solveColorChecker(
            sampledSLog, CheckerSourceSpace::SLog3_SGamut3, CheckerTargetSpace::Rec709,
            CheckerSolveMode::RootPoly3x6, 0.15f);
        ColorCheckerCalibration calPreLut = solveColorChecker(
            sampledSLog, CheckerSourceSpace::SLog3_SGamut3, CheckerTargetSpace::KeepSourceLog,
            CheckerSolveMode::Matrix3x3, 0.15f);
        ColorCheckerCalibration calUniLog = solveColorChecker(
            sampledSLog, CheckerSourceSpace::UniversalLog, CheckerTargetSpace::Rec709,
            CheckerSolveMode::Matrix3x3, 0.15f);

        // Also test HLG (Rec.2020) -> Rec.709
        std::array<cv::Vec3f, 24> sampledHlg{};
        for (int i = 0; i < 24; ++i) {
            cv::Vec3f cam = distortCamLin(refLin[i]);
            sampledHlg[i] = cv::Vec3f(encodeHLG(cam[0]), encodeHLG(cam[1]), encodeHLG(cam[2]));
        }
        ColorCheckerCalibration calHlg = solveColorChecker(
            sampledHlg, CheckerSourceSpace::HLG_Rec2020, CheckerTargetSpace::Rec709,
            CheckerSolveMode::Matrix3x3, 0.15f);

        // Apply + benchmark at 720p + overlay + serialize round-trip + .cube LUT export
        ColorCheckerApplyParams ap;
        auto tc0 = std::chrono::steady_clock::now();
        cv::Mat graded = applyColorChecker(slogFrame, cal3x3, ap);
        auto tc1 = std::chrono::steady_clock::now();
        double msChecker = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        drawColorCheckerOverlay(graded, useCorners, &cal3x3, 0);

        std::string ser = serializeCalibration(cal3x6);
        ColorCheckerCalibration deser;
        bool okSer = deserializeCalibration(ser, deser) && deser.valid &&
                     std::abs(deser.deltaEAfter - cal3x6.deltaEAfter) < 1e-2f &&
                     std::abs(deser.mat3x6[0][3] - cal3x6.mat3x6[0][3]) < 1e-4f;

        std::string tmpCheckerCube = "/tmp/kinema_test_colorchecker.cube";
        std::string errC;
        bool okCube = exportColorCheckerCubeLut(tmpCheckerCube, cal3x3, ap, "KinemaCheckerTest", &errC);
        if (okCube) {
            okCube = (std::filesystem::file_size(tmpCheckerCube) > 400000);
            std::filesystem::remove(tmpCheckerCube);
        }

        double cmn = 0, cmx = 0;
        cv::minMaxLoc(graded, &cmn, &cmx);
        okChecker = detected && cal3x3.valid && cal3x6.valid && calPreLut.valid && calUniLog.valid && calHlg.valid &&
                    (cal3x3.deltaEBefore > 8.0f) && (cal3x3.deltaEAfter < 2.0f) &&
                    (cal3x6.deltaEAfter < 1.5f) && (calUniLog.deltaEAfter < 3.5f) &&
                    (calHlg.deltaEAfter < 3.5f) &&
                    okSer && okCube && std::isfinite(cmn) && std::isfinite(cmx);

        std::cout << (okChecker ? "PASS" : "FAIL") << " [Kinema Color Checker 24-Patch] detect="
                  << (detected ? "YES" : "NO")
                  << " SLog3(3x3 dE " << cal3x3.deltaEBefore << "->" << cal3x3.deltaEAfter
                  << ", 3x6 dE->" << cal3x6.deltaEAfter
                  << ", UniLog dE->" << calUniLog.deltaEAfter
                  << ", HLG dE->" << calHlg.deltaEAfter
                  << ") ser=" << okSer << " cube=" << okCube << " time=" << msChecker << "ms\n";
    }

    return (ok1 && ok2 && ok3 && okDof && okAccent && okRelight && okHaze && okPalette && okBake && okSkin && okPunch && okChecker) ? 0 : 1;
}
