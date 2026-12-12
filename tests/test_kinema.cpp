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
        if (!numFn || !getFn || numFn() != 6) {
            std::cerr << "FAIL: Expected 6 OFX plugins, got " << (numFn ? numFn() : -1) << "\n";
            return 1;
        }
        for (int i = 0; i < 6; ++i) {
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

        // 3D Relight
        auto tr0 = std::chrono::steady_clock::now();
        Relight3DParams rp;
        cv::Mat nVis, lOnly;
        cv::Mat relit = renderRelight3D(rgb, depthFull, rp, &nVis, &lOnly);
        auto tr1 = std::chrono::steady_clock::now();
        double msRel = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        okRelight = !relit.empty() && !nVis.empty() && !lOnly.empty();
        std::cout << (okRelight ? "PASS" : "FAIL") << " [Kinema 3D Relight 720p] time=" << msRel << "ms\n";

        // AI Cinematic Haze + Halation + Medium Format + Analog Film Imperfections
        auto th0 = std::chrono::steady_clock::now();
        CinematicHazeParams hp;
        hp.halationAmount     = 0.4f;
        hp.mediumFormatPop    = 0.55f;
        hp.subtractiveDensity = 0.40f;
        hp.lensSoftness       = 0.35f;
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
        cv::Mat hazed = renderCinematicHaze(rgb, depthFull, hp, &bOnly);
        auto th1 = std::chrono::steady_clock::now();
        double msHaze = std::chrono::duration<double, std::milli>(th1 - th0).count();
        double hmn = 0, hmx = 0;
        cv::minMaxLoc(hazed, &hmn, &hmx);
        okHaze = !hazed.empty() && !bOnly.empty() && std::isfinite(hmn) && std::isfinite(hmx);
        std::cout << (okHaze ? "PASS" : "FAIL") << " [Kinema Look + Analog/MF 720p] time=" << msHaze
                  << "ms range=[" << hmn << ", " << hmx << "]\n";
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

    return (ok1 && ok2 && ok3 && okDof && okAccent && okRelight && okHaze && okPalette) ? 0 : 1;
}
