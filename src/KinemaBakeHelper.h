#pragma once

#include "KinemaCore.h"
#include "KinemaMatte.h"
#include "KinemaPlugins.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace kinema {

namespace bake_params {
constexpr const char* kBakeBaseDir      = "bakeBaseDir";
constexpr const char* kBrowseBakeDirBtn = "browseBakeDirBtn";
constexpr const char* kBakeMaskBtn      = "bakeMaskBtn";
constexpr const char* kBakedClipDir     = "bakedClipDir";
constexpr const char* kLoadBakeBtn      = "loadBakeBtn";
constexpr const char* kResetBakeBtn     = "resetBakeBtn";
} // namespace bake_params

// Lightweight native Linux progress dialog (kdialog / zenity / yad) with Cancel support
class BakeProgressDialog {
public:
    ~BakeProgressDialog() { finish(); }

    void start(const std::string& title, const std::string& initialText) {
        finish();
        // 1. Try KDE kdialog (native on KDE Plasma / TUXEDO OS)
        if (tryStartKdialog(title, initialText)) return;
        // 2. Fallback: zenity or yad
        tryStartPipeTool("zenity", {"zenity", "--progress", "--title=" + title,
                                    "--text=" + initialText, "--percentage=0",
                                    "--auto-close", "--width=440"});
    }

    // Returns false if user clicked Cancel!
    bool update(double frac, const std::string& label) {
        if (!active_) return true;
        int pct = std::max(0, std::min(100, static_cast<int>(std::lround(frac * 100.0))));
        auto now = std::chrono::steady_clock::now();
        if (pct == lastPct_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - lastUpdate_).count() < 120) {
            return !cancelled_;
        }
        lastPct_ = pct;
        lastUpdate_ = now;

        if (!kdialogRef_.empty()) {
            // Check Cancel button
            std::string wasCancelled = runCapture({"qdbus", kdialogRef_, "/ProgressDialog", "wasCancelled"});
            if (wasCancelled.find("true") != std::string::npos) {
                cancelled_ = true;
                return false;
            }
            runQuiet({"qdbus", kdialogRef_, "/ProgressDialog", "Set", "", "value", std::to_string(pct)});
            runQuiet({"qdbus", kdialogRef_, "/ProgressDialog", "setLabelText", label});
            return true;
        }
        if (pipeFd_ >= 0) {
            int st = 0;
            if (childPid_ > 0 && waitpid(childPid_, &st, WNOHANG) == childPid_) {
                childPid_ = -1;
                active_ = false;
                cancelled_ = true;
                return false;
            }
            std::ostringstream oss;
            oss << pct << "\n# " << label << "\n";
            std::string msg = oss.str();
            ssize_t w = write(pipeFd_, msg.data(), msg.size());
            if (w < 0) {
                cancelled_ = true;
                return false;
            }
        }
        return true;
    }

    void finish() {
        if (!active_) return;
        active_ = false;
        if (!kdialogRef_.empty()) {
            runQuiet({"qdbus", kdialogRef_, "/ProgressDialog", "close"});
            kdialogRef_.clear();
        }
        if (pipeFd_ >= 0) {
            const char* done = "100\n";
            if (write(pipeFd_, done, 4) < 0) {}
            close(pipeFd_);
            pipeFd_ = -1;
        }
        if (childPid_ > 0) {
            int st = 0;
            waitpid(childPid_, &st, WNOHANG);
            childPid_ = -1;
        }
    }

private:
    static std::string runCapture(const std::vector<std::string>& args) {
        int pfd[2];
        if (pipe(pfd) != 0) return {};
        pid_t pid = fork();
        if (pid < 0) { close(pfd[0]); close(pfd[1]); return {}; }
        if (pid == 0) {
            close(pfd[0]);
            dup2(pfd[1], STDOUT_FILENO);
            close(pfd[1]);
            FILE* dn = std::fopen("/dev/null", "w");
            if (dn) { dup2(fileno(dn), STDERR_FILENO); std::fclose(dn); }
            std::vector<char*> argv;
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }
        close(pfd[1]);
        std::string out;
        char buf[256];
        ssize_t n = 0;
        while ((n = read(pfd[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
        close(pfd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
        return out;
    }

    static void runQuiet(const std::vector<std::string>& args) {
        pid_t pid = fork();
        if (pid < 0) return;
        if (pid == 0) {
            FILE* dn = std::fopen("/dev/null", "w");
            if (dn) {
                dup2(fileno(dn), STDOUT_FILENO);
                dup2(fileno(dn), STDERR_FILENO);
                std::fclose(dn);
            }
            std::vector<char*> argv;
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }
        int st = 0;
        waitpid(pid, &st, 0);
    }

    bool tryStartKdialog(const std::string& title, const std::string& text) {
        std::string ref = runCapture({"kdialog", "--title", title, "--progressbar", text, "100"});
        if (ref.empty() || ref.find("org.kde.kdialog") == std::string::npos) return false;
        // kdialog prints "org.kde.kdialog-12345 /ProgressDialog" -> extract service name before space
        size_t sp = ref.find(' ');
        kdialogRef_ = (sp != std::string::npos) ? ref.substr(0, sp) : ref;
        runQuiet({"qdbus", kdialogRef_, "/ProgressDialog", "showCancelButton", "true"});
        active_ = true;
        return true;
    }

    bool tryStartPipeTool(const std::string&, const std::vector<std::string>& args) {
        int pfd[2];
        if (pipe(pfd) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) { close(pfd[0]); close(pfd[1]); return false; }
        if (pid == 0) {
            close(pfd[1]);
            dup2(pfd[0], STDIN_FILENO);
            close(pfd[0]);
            FILE* dn = std::fopen("/dev/null", "w");
            if (dn) {
                dup2(fileno(dn), STDOUT_FILENO);
                dup2(fileno(dn), STDERR_FILENO);
                std::fclose(dn);
            }
            std::vector<char*> argv;
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }
        close(pfd[0]);
        pipeFd_ = pfd[1];
        childPid_ = pid;
        active_ = true;
        return true;
    }

    bool active_{false};
    bool cancelled_{false};
    int lastPct_{-1};
    std::chrono::steady_clock::time_point lastUpdate_{};
    std::string kdialogRef_;
    int pipeFd_{-1};
    pid_t childPid_{-1};
};

inline void defineBakeParams(const HostSuites& suites, OfxParamSetHandle pSet, const char* labelSuffix = "Mask / Depth") {
    constexpr const char* kGrpBake = "grpBakeAI";
    suites.defineGroup(pSet, kGrpBake, "Bake AI Pass", false,
                       "Pre-render AI depth/masks to disk once, then turn AI off for instant real-time playback");

    OfxPropertySetHandle p = nullptr;
    const std::string defBake = KinemaCore::defaultBakeDir();

    std::string bakeLabel = std::string("Bake ") + labelSuffix;
    suites.param->paramDefine(pSet, kOfxParamTypePushButton, bake_params::kBakeMaskBtn, &p);
    suites.prop->propSetString(p, kOfxPropLabel, 0, bakeLabel.c_str());
    suites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Pre-render all frames of this clip to disk, turn off the AI model, and play back smoothly from baked masks");
    suites.setParent(p, kGrpBake);

    suites.param->paramDefine(pSet, kOfxParamTypePushButton, bake_params::kResetBakeBtn, &p);
    suites.prop->propSetString(p, kOfxPropLabel, 0, "Clear Bake");
    suites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Clear the baked sequence for this clip and immediately re-enable live AI inference");
    suites.setParent(p, kGrpBake);

    suites.param->paramDefine(pSet, kOfxParamTypeString, bake_params::kBakedClipDir, &p);
    suites.prop->propSetString(p, kOfxPropLabel, 0, "Baked Clip");
    suites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Active baked sequence folder (empty = Live AI). Can be shared across Kinema effects on the same clip.");
    suites.prop->propSetString(p, kOfxParamPropDefault, 0, "");
    suites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    suites.setParent(p, kGrpBake);

    suites.param->paramDefine(pSet, kOfxParamTypePushButton, bake_params::kLoadBakeBtn, &p);
    suites.prop->propSetString(p, kOfxPropLabel, 0, "Load Bake...");
    suites.prop->propSetString(p, kOfxParamPropHint, 0, "Reuse an existing baked depth/mask folder");
    suites.setParent(p, kGrpBake);

    suites.param->paramDefine(pSet, kOfxParamTypeString, bake_params::kBakeBaseDir, &p);
    suites.prop->propSetString(p, kOfxPropLabel, 0, "Bake Folder");
    suites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Storage folder where baked AI masks / 3D depth sequences are saved");
    suites.prop->propSetString(p, kOfxParamPropDefault, 0, defBake.c_str());
    suites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    suites.setParent(p, kGrpBake);

    suites.param->paramDefine(pSet, kOfxParamTypePushButton, bake_params::kBrowseBakeDirBtn, &p);
    suites.prop->propSetString(p, kOfxPropLabel, 0, "Browse Folder...");
    suites.setParent(p, kGrpBake);
}

inline OfxStatus handleGetFramesNeededSingle(const HostSuites& suites,
                                             OfxPropertySetHandle inArgs,
                                             OfxPropertySetHandle outArgs) {
    double time = 0.0;
    suites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    double range[2] = {time, time};
    suites.prop->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_Source", 2, range);
    return kOfxStatOK;
}

inline bool queryClipRangeForBake(const HostSuites& suites, OfxImageClipHandle srcClip,
                                  double fallbackTime, int& outStart, int& outEnd) {
    double t0 = 0.0, t1 = 0.0;
    OfxPropertySetHandle cProps = nullptr;
    if (srcClip && suites.effect->clipGetPropertySet(srcClip, &cProps) == kOfxStatOK && cProps) {
        if (suites.prop->propGetDouble(cProps, kOfxImageEffectPropFrameRange, 0, &t0) == kOfxStatOK &&
            suites.prop->propGetDouble(cProps, kOfxImageEffectPropFrameRange, 1, &t1) == kOfxStatOK &&
            std::isfinite(t0) && std::isfinite(t1) && t1 >= t0) {
            outStart = static_cast<int>(std::floor(t0));
            outEnd   = static_cast<int>(std::ceil(t1));
            return true;
        }
        if (suites.prop->propGetDouble(cProps, kOfxImageEffectPropUnmappedFrameRange, 0, &t0) == kOfxStatOK &&
            suites.prop->propGetDouble(cProps, kOfxImageEffectPropUnmappedFrameRange, 1, &t1) == kOfxStatOK &&
            std::isfinite(t0) && std::isfinite(t1) && t1 >= t0) {
            outStart = static_cast<int>(std::floor(t0));
            outEnd   = static_cast<int>(std::ceil(t1));
            return true;
        }
    }
    int cur = static_cast<int>(std::llround(fallbackTime));
    outStart = cur;
    outEnd = cur;
    return false;
}

// Handle all Bake UI buttons cleanly. Returns true if paramName was handled.
inline bool handleBakeButtonAction(const HostSuites& suites,
                                   OfxImageEffectHandle inst,
                                   OfxParamSetHandle pSet,
                                   const char* paramName,
                                   double curTime,
                                   const InferenceRequest& baseReq,
                                   bool flipY,
                                   const std::string& tag,
                                   const char* statusParam,
                                   const char* refreshParam) {
    namespace fs = std::filesystem;

    if (std::strcmp(paramName, bake_params::kBrowseBakeDirBtn) == 0) {
        std::string chosen = KinemaCore::openLinuxPicker(true, suites.getString(pSet, bake_params::kBakeBaseDir));
        if (!chosen.empty()) {
            suites.setString(pSet, bake_params::kBakeBaseDir, chosen);
            suites.setString(pSet, statusParam, "Bake folder set: " + chosen);
        }
        return true;
    }

    if (std::strcmp(paramName, bake_params::kLoadBakeBtn) == 0) {
        std::string start = suites.getString(pSet, bake_params::kBakedClipDir);
        if (start.empty()) start = suites.getString(pSet, bake_params::kBakeBaseDir);
        std::string chosen = KinemaCore::openLinuxPicker(true, start);
        if (!chosen.empty()) {
            suites.setString(pSet, bake_params::kBakedClipDir, chosen);
            KinemaCore::instance().unloadAllSessions();
            suites.setString(pSet, statusParam, "Loaded baked folder -> AI OFF (" + fs::path(chosen).filename().string() + ")");
            suites.bumpInt(pSet, refreshParam);
        }
        return true;
    }

    if (std::strcmp(paramName, bake_params::kResetBakeBtn) == 0) {
        std::string curBaked = suites.getString(pSet, bake_params::kBakedClipDir);
        bool removed = false;
        if (!curBaked.empty()) {
            removed = KinemaCore::instance().clearBakedSequence(curBaked);
        }
        suites.setString(pSet, bake_params::kBakedClipDir, "");
        suites.setString(pSet, statusParam,
            removed ? "Baked mask deleted - Live AI ON" : "Baked mode cleared - Live AI ON");
        suites.bumpInt(pSet, refreshParam);
        return true;
    }

    if (std::strcmp(paramName, bake_params::kBakeMaskBtn) == 0) {
        OfxImageClipHandle srcClip = nullptr;
        suites.effect->clipGetHandle(inst, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr);
        if (!srcClip) {
            suites.setString(pSet, statusParam, "Bake failed: source clip unavailable");
            return true;
        }

        int f0 = 0, f1 = 0;
        queryClipRangeForBake(suites, srcClip, curTime, f0, f1);
        if (f1 < f0) std::swap(f0, f1);
        if (f1 - f0 > 18000) f1 = f0 + 18000;

        // Build list of frames to bake (honoring frameStride for 2x-3x faster baking, always including f1)
        const int stride = std::max(1, std::min(4, baseReq.frameStride));
        std::vector<int> framesToBake;
        for (int f = f0; f <= f1; f += stride) framesToBake.push_back(f);
        if (framesToBake.empty() || framesToBake.back() != f1) framesToBake.push_back(f1);

        // Fetch first frame to verify host temporal access & build deterministic clip subfolder name
        auto fetchFrame = [&](int f, cv::Mat& outRgb, cv::Mat& outLuma) -> bool {
            OfxPropertySetHandle img = nullptr;
            if (suites.effect->clipGetImage(srcClip, static_cast<double>(f), nullptr, &img) != kOfxStatOK || !img) {
                return false;
            }
            void* ptr = nullptr;
            int rb = 0, b[4] = {0};
            char* dStr = nullptr;
            suites.prop->propGetPointer(img, kOfxImagePropData, 0, &ptr);
            suites.prop->propGetInt(img, kOfxImagePropRowBytes, 0, &rb);
            suites.prop->propGetIntN(img, kOfxImagePropBounds, 4, b);
            suites.prop->propGetString(img, kOfxImageEffectPropPixelDepth, 0, &dStr);
            PixelDepth pd = parsePixelDepth(dStr);
            int w = b[2] - b[0];
            int h = b[3] - b[1];
            bool ok = false;
            if (ptr && w > 0 && h > 0 && pd != PixelDepth::Unknown) {
                cv::Mat alp;
                ofxToFloatFrames(static_cast<const uint8_t*>(ptr), rb, pd, w, h, flipY, outRgb, outLuma, alp);
                ok = !outRgb.empty();
            }
            suites.effect->clipReleaseImage(img);
            return ok;
        };

        cv::Mat firstRgb, firstLuma;
        if (!fetchFrame(framesToBake.front(), firstRgb, firstLuma)) {
            suites.setString(pSet, statusParam, "Bake failed: host could not decode frame " + std::to_string(f0));
            return true;
        }

        const uint64_t clipHash = KinemaCore::computeFrameHash(firstLuma);
        std::string baseDir = suites.getString(pSet, bake_params::kBakeBaseDir);
        if (baseDir.empty()) baseDir = KinemaCore::defaultBakeDir();

        std::ostringstream subOss;
        subOss << tag << "_" << f0 << "_" << f1 << "_" << std::hex << std::setw(8) << std::setfill('0')
               << (clipHash & 0xFFFFFFFFULL);
        std::string targetDir = (fs::path(baseDir) / subOss.str()).string();

        // Remove previous baked folder for this clip if re-baking
        std::string oldBaked = suites.getString(pSet, bake_params::kBakedClipDir);
        if (!oldBaked.empty() && oldBaked != targetDir) {
            KinemaCore::instance().clearBakedSequence(oldBaked);
        }

        BakeProgressDialog prog;
        prog.start("Kinema Bake (" + tag + ")", "Preparing AI model for baking...");
        const auto tStart = std::chrono::steady_clock::now();

        InferenceRequest liveReq = baseReq;
        liveReq.bakedDir.clear(); // Force live AI during baking!
        liveReq.frameStride = 1;  // We already stepped framesToBake explicitly!

        int savedCount = 0;
        bool cancelled = false;
        std::string lastErr;
        const size_t total = framesToBake.size();

        for (size_t i = 0; i < total; ++i) {
            const int f = framesToBake[i];
            const double frac = static_cast<double>(i) / static_cast<double>(std::max<size_t>(1, total));
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
            std::ostringstream lbl;
            lbl << "Baking " << tag << ": frame " << (i + 1) << " / " << total
                << " (" << static_cast<int>(std::lround(frac * 100.0)) << "%)";
            if (i >= 2 && elapsed > 0.3) {
                double rem = (elapsed / static_cast<double>(i)) * static_cast<double>(total - i);
                if (rem >= 1.0) lbl << " - ~" << static_cast<int>(std::ceil(rem)) << "s left";
            }
            if (!prog.update(frac, lbl.str())) {
                cancelled = true;
                break;
            }

            cv::Mat rgb, luma;
            if (i == 0) {
                rgb = firstRgb;
                luma = firstLuma;
            } else if (!fetchFrame(f, rgb, luma)) {
                continue;
            }

            liveReq.frameIndex = f;
            InferenceOutput inf = KinemaCore::instance().getOrInfer(rgb, luma, liveReq);
            if (!inf.ok || inf.matte32f.empty()) {
                lastErr = inf.error;
                if (savedCount == 0) break;
                continue;
            }
            if (KinemaCore::saveBakedFrame(targetDir, f, inf.matte32f)) {
                ++savedCount;
            }
        }
        prog.finish();

        if (cancelled) {
            KinemaCore::writeBakeManifest(targetDir, f0, f1, stride, savedCount, tag);
            KinemaCore::instance().clearBakedSequence(targetDir);
            suites.setString(pSet, statusParam, "Bake cancelled - Live AI still ON");
            return true;
        }
        if (savedCount == 0) {
            suites.setString(pSet, statusParam, "Bake failed: " + (lastErr.empty() ? "no frames baked" : lastErr));
            return true;
        }

        KinemaCore::writeBakeManifest(targetDir, f0, f1, stride, savedCount, tag);
        // Immediately unload ONNX Runtime sessions so AI model is turned OFF and GPU VRAM is freed!
        KinemaCore::instance().unloadAllSessions();

        suites.setString(pSet, bake_params::kBakedClipDir, targetDir);
        std::ostringstream doneMsg;
        doneMsg << "Baked " << savedCount << "f (" << tag << ") -> AI OFF (Fast Playback)";
        suites.setString(pSet, statusParam, doneMsg.str());
        suites.bumpInt(pSet, refreshParam);
        return true;
    }

    return false;
}

} // namespace kinema
