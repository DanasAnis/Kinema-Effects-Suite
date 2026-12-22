#include "KinemaCore.h"
#include "SharedOrtBridge.h"

#include <opencv2/imgproc.hpp>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

SHARED_ORT_BRIDGE_DEFINE_EXPORT()

namespace kinema {

namespace {

SharedOrtBridge* sharedOrtBridge() {
    static SharedOrtBridge* b = getCanonicalSharedOrtBridge();
    return b;
}

constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImageNetStd[3]  = {0.229f, 0.224f, 0.225f};

std::string toLowerAscii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool checkOrt(const OrtMinApi& api, OrtStatusPtr st, std::string& err) {
    if (!st) return true;
    const char* msg = api.GetErrorMessage(st);
    err = msg ? msg : "Unknown ONNX Runtime error";
    api.ReleaseStatus(st);
    return false;
}

int roundToMultiple(float v, int m) {
    int r = static_cast<int>(std::lround(v / static_cast<float>(m))) * m;
    return std::max(m, r);
}

uint64_t fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

bool matchesPanopticTarget(int clsId, PanopticTarget target) {
    // Standard COCO Panoptic 133 contiguous classes (0..79 things, 80..132 stuff)
    switch (target) {
        case PanopticTarget::People:
            return clsId == 0;
        case PanopticTarget::Sky:
            return clsId == 119;
        case PanopticTarget::ForegroundThings:
            return clsId >= 0 && clsId <= 79;
        case PanopticTarget::Vehicles:
            return clsId >= 1 && clsId <= 8;
        case PanopticTarget::Animals:
            return clsId >= 14 && clsId <= 23;
        case PanopticTarget::FoliageNature:
            return clsId == 95 || clsId == 118 || clsId == 125 || clsId == 126 || clsId == 128;
        case PanopticTarget::BackgroundStuff:
            return clsId >= 80 && clsId <= 132;
    }
    return false;
}

} // namespace

KinemaCore& KinemaCore::instance() {
    // Intentionally immortal singleton: avoids WebGPU/Dawn static-destruction-order crashes when
    // the NLE host (Lightworks) shuts down and unloads shared libraries.
    static KinemaCore* core = new KinemaCore();
    return *core;
}

KinemaCore::~KinemaCore() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    for (auto& s : sessions_) releaseSessionObjLocked(s);
    sessions_.clear();
    // Intentionally do NOT release shared OrtEnv / cpuMemInfo so peer OFX plugins stay safe.
}

std::string KinemaCore::expandHome(const std::string& path) {
    if (path.empty()) return path;
    if (path[0] == '~' && (path.size() == 1 || path[1] == '/')) {
        const char* home = std::getenv("HOME");
        if (home && *home) return std::string(home) + path.substr(1);
    }
    return path;
}

std::string KinemaCore::pluginBinaryDir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&KinemaCore::pluginBinaryDir), &info) && info.dli_fname) {
        std::error_code ec;
        fs::path p = fs::canonical(info.dli_fname, ec);
        if (ec) p = fs::path(info.dli_fname);
        return p.parent_path().string();
    }
    return {};
}

std::string KinemaCore::defaultModelsDir() {
    const char* envDir = std::getenv("KINEMA_MODELS_DIR");
    if (envDir && *envDir && fs::is_directory(envDir)) return envDir;
    const char* home = std::getenv("HOME");
    if (home && *home) {
        const std::vector<std::string> candidates = {
            std::string(home) + "/.local/share/kinema/models",
            std::string(home) + "/.cache/greycard/models",
            std::string(home) + "/models"
        };
        for (const auto& c : candidates) {
            std::error_code ec;
            if (fs::is_directory(c, ec)) return c;
        }
    }
    return {};
}

std::string KinemaCore::defaultBakeDir() {
    const char* envDir = std::getenv("KINEMA_BAKE_DIR");
    if (envDir && *envDir) return expandHome(envDir);
    const char* home = std::getenv("HOME");
    if (home && *home) return std::string(home) + "/.cache/kinema/baked";
    return "/tmp/kinema_baked";
}

std::string KinemaCore::resolveModelPath(ModelKind kind, const std::string& modelsDir, const std::string& customFile) {
    // Fast in-memory cache (5s TTL) eliminates filesystem directory scans on every slider drag!
    struct ResolveCacheEntry {
        std::string resolved;
        std::chrono::steady_clock::time_point ts;
    };
    static std::mutex sResolveMtx;
    static std::unordered_map<std::string, ResolveCacheEntry> sResolveCache;

    const std::string cacheKey = std::to_string(static_cast<int>(kind)) + "|" + modelsDir + "|" + customFile;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(sResolveMtx);
        auto it = sResolveCache.find(cacheKey);
        if (it != sResolveCache.end() &&
            std::chrono::duration_cast<std::chrono::seconds>(now - it->second.ts).count() < 5) {
            return it->second.resolved;
        }
    }

    auto storeAndReturn = [&](const std::string& result) -> std::string {
        std::lock_guard<std::mutex> lk(sResolveMtx);
        if (sResolveCache.size() > 64) sResolveCache.clear();
        sResolveCache[cacheKey] = ResolveCacheEntry{result, now};
        return result;
    };

    std::error_code ec;
    const std::string expFile = expandHome(customFile);
    if (!expFile.empty() && fs::is_regular_file(expFile, ec)) {
        return storeAndReturn(expFile);
    }

    std::string dir = expandHome(modelsDir);
    if (dir.empty() || !fs::is_directory(dir, ec)) dir = defaultModelsDir();
    if (dir.empty() || !fs::is_directory(dir, ec)) return storeAndReturn({});

    std::vector<fs::path> onnxFiles;
    auto scan = [&](const fs::path& d, int depth, auto&& self) -> void {
        std::error_code lec;
        for (const auto& entry : fs::directory_iterator(d, lec)) {
            if (lec) break;
            if (entry.is_regular_file(lec)) {
                if (toLowerAscii(entry.path().extension().string()) == ".onnx") {
                    onnxFiles.push_back(entry.path());
                }
            } else if (depth < 2 && entry.is_directory(lec)) {
                self(entry.path(), depth + 1, self);
            }
        }
    };
    scan(fs::path(dir), 0, scan);
    if (onnxFiles.empty()) return storeAndReturn({});

    auto score = [&](const fs::path& p) -> int {
        const std::string f = toLowerAscii(p.string());
        if (kind == ModelKind::Subject) {
            if (f.find("birefnet") != std::string::npos && f.find("webgpu") != std::string::npos) return 100;
            if (f.find("birefnet") != std::string::npos) return 90;
            if (f.find("rmbg") != std::string::npos) return 80;
            if (f.find("isnet") != std::string::npos) return 70;
            if (f.find("u2net") != std::string::npos) return 60;
            if (f.find("subject") != std::string::npos || f.find("matte") != std::string::npos) return 50;
            return 0;
        }
        if (kind == ModelKind::Depth) {
            // Prefer ultra-fast Small depth models (DA3-Small / Depth Anything V2 Small) if installed (~6-10x faster!),
            // falling back seamlessly to DA3 Metric Large or any other depth .onnx model.
            if (f.find("da3") != std::string::npos && f.find("small") != std::string::npos) return 115;
            if ((f.find("depth_anything_v2") != std::string::npos || f.find("depth-anything-v2") != std::string::npos) &&
                (f.find("small") != std::string::npos || f.find("vits") != std::string::npos)) return 110;
            if (f.find("da3") != std::string::npos && f.find("metric") != std::string::npos) return 100;
            if (f.find("depth_anything") != std::string::npos || f.find("depth-anything") != std::string::npos) return 90;
            if (f.find("da3") != std::string::npos) return 85;
            if (f.find("depth") != std::string::npos) return 70;
            return 0;
        }
        if (kind == ModelKind::VideoHuman) {
            // Prefer ultra-fast recurrent Robust Video Matting (RVM MobileNetV3 FP32, ~22ms on CPU, ~6ms on CUDA!),
            // gracefully falling back to EoMT-S Panoptic People if RVM is not installed.
            if (f.find("rvm") != std::string::npos && f.find("fp32") != std::string::npos) return 120;
            if (f.find("rvm") != std::string::npos) return 110;
            if (f.find("eomt") != std::string::npos && f.find("panoptic") != std::string::npos) return 80;
            if (f.find("eomt") != std::string::npos) return 75;
            return 0;
        }
        // Panoptic
        if (f.find("eomt") != std::string::npos && f.find("panoptic") != std::string::npos) return 100;
        if (f.find("panoptic") != std::string::npos) return 85;
        if (f.find("eomt") != std::string::npos) return 80;
        return 0;
    };

    int bestScore = 0;
    fs::path best;
    for (const auto& p : onnxFiles) {
        int s = score(p);
        if (s > bestScore) {
            bestScore = s;
            best = p;
        }
    }
    return storeAndReturn(bestScore > 0 ? best.string() : std::string{});
}

std::string KinemaCore::openLinuxPicker(bool pickDirectory, const std::string& startDir) {
    auto execTool = [](const std::vector<std::string>& args) -> std::pair<bool, std::string> {
        int pipefd[2];
        if (pipe(pipefd) != 0) return {false, {}};
        pid_t pid = fork();
        if (pid < 0) {
            close(pipefd[0]);
            close(pipefd[1]);
            return {false, {}};
        }
        if (pid == 0) {
            close(pipefd[0]);
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[1]);
            FILE* devnull = std::fopen("/dev/null", "w");
            if (devnull) {
                dup2(fileno(devnull), STDERR_FILENO);
                std::fclose(devnull);
            }
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }
        close(pipefd[1]);
        std::string out;
        char buf[512];
        ssize_t n = 0;
        while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
        close(pipefd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        if (!WIFEXITED(st)) return {false, {}};
        int code = WEXITSTATUS(st);
        if (code == 127) return {false, {}};
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        return {true, (code == 0) ? out : std::string{}};
    };

    std::string init = expandHome(startDir);
    if (init.empty()) {
        const char* home = std::getenv("HOME");
        init = (home && *home) ? std::string(home) : std::string("/");
    }

    if (pickDirectory) {
        auto r1 = execTool({"kdialog", "--title", "Kinema: Select AI Models Folder", "--getexistingdirectory", init});
        if (r1.first) return r1.second;
        auto r2 = execTool({"zenity", "--file-selection", "--directory", "--title=Kinema: Select AI Models Folder",
                            "--filename=" + init + "/"});
        if (r2.first) return r2.second;
    } else {
        auto r1 = execTool({"kdialog", "--title", "Kinema: Select ONNX Model (.onnx)", "--getopenfilename", init,
                            "ONNX Models (*.onnx)"});
        if (r1.first) return r1.second;
        auto r2 = execTool({"zenity", "--file-selection", "--title=Kinema: Select ONNX Model (.onnx)",
                            "--file-filter=ONNX Models (*.onnx) | *.onnx",
                            "--filename=" + init + "/"});
        if (r2.first) return r2.second;
    }
    return {};
}

std::string KinemaCore::openLinuxFileDialog(const std::string& title, const std::string& startPath,
                                            const std::string& kdialogFilter, const std::string& zenityFilter,
                                            bool saveDialog) {
    auto execTool = [](const std::vector<std::string>& args) -> std::pair<bool, std::string> {
        int pipefd[2];
        if (pipe(pipefd) != 0) return {false, {}};
        pid_t pid = fork();
        if (pid < 0) {
            close(pipefd[0]);
            close(pipefd[1]);
            return {false, {}};
        }
        if (pid == 0) {
            close(pipefd[0]);
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[1]);
            FILE* devnull = std::fopen("/dev/null", "w");
            if (devnull) {
                dup2(fileno(devnull), STDERR_FILENO);
                std::fclose(devnull);
            }
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }
        close(pipefd[1]);
        std::string out;
        char buf[512];
        ssize_t n = 0;
        while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
        close(pipefd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        if (!WIFEXITED(st)) return {false, {}};
        int code = WEXITSTATUS(st);
        if (code == 127) return {false, {}};
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        return {true, (code == 0) ? out : std::string{}};
    };

    std::string init = expandHome(startPath);
    if (init.empty()) {
        const char* home = std::getenv("HOME");
        init = (home && *home) ? std::string(home) : std::string("/");
    }

    if (saveDialog) {
        auto r1 = execTool({"kdialog", "--title", title, "--getsavefilename", init, kdialogFilter});
        if (r1.first) return r1.second;
        auto r2 = execTool({"zenity", "--file-selection", "--save", "--confirm-overwrite",
                            "--title=" + title, "--file-filter=" + zenityFilter, "--filename=" + init});
        if (r2.first) return r2.second;
    } else {
        auto r1 = execTool({"kdialog", "--title", title, "--getopenfilename", init, kdialogFilter});
        if (r1.first) return r1.second;
        auto r2 = execTool({"zenity", "--file-selection",
                            "--title=" + title, "--file-filter=" + zenityFilter, "--filename=" + init});
        if (r2.first) return r2.second;
    }
    return {};
}

uint64_t KinemaCore::computeFrameHash(const cv::Mat& luma32f) {
    if (luma32f.empty()) return 0;
    // O(1) strided 16x16 grid hash (256 reads total -> ~0.001ms even at 4K/8K, vs scanning millions of pixels!)
    const int w = luma32f.cols;
    const int h = luma32f.rows;
    uint8_t quant[256];
    for (int gy = 0; gy < 16; ++gy) {
        const int y = (gy * h + h / 2) / 16;
        const float* row = luma32f.ptr<float>(std::min(h - 1, y));
        for (int gx = 0; gx < 16; ++gx) {
            const int x = (gx * w + w / 2) / 16;
            float val = row[std::min(w - 1, x)];
            int v = static_cast<int>(std::max(0.0f, std::min(1.0f, val)) * 63.0f + 0.5f);
            quant[gy * 16 + gx] = static_cast<uint8_t>(v);
        }
    }
    // Resolution-independent perceptual hash so plugins passing 960x540 base vs full 4K share one AI cache entry!
    return fnv1a64(quant, sizeof(quant));
}

std::string KinemaCore::buildSignature(const InferenceRequest& req, const std::string& resolvedPath) {
    if (!req.bakedDir.empty()) {
        return "BAKE|" + expandHome(req.bakedDir);
    }
    std::ostringstream oss;
    oss << static_cast<int>(req.kind) << "|"
        << ((req.kind == ModelKind::Panoptic) ? static_cast<int>(req.panopticTarget) : 0) << "|"
        << resolvedPath << "|"
        << ((req.kind == ModelKind::Depth) ? req.depthLongSide : 0) << "|"
        << ((req.kind == ModelKind::Depth && req.skyToFar) ? 1 : 0);
    return oss.str();
}

bool KinemaCore::ensureRuntimeLocked(std::string& outErr) {
    if (ortHandle_ && api_.tbl && env_) return true;

    // Adopt already-initialized process-wide ONNX Runtime & OrtEnv from peer OFX plugins (e.g. AIMaskDepth)
    SharedOrtBridge* bridge = sharedOrtBridge();
    if (bridge && bridge->apiTable && bridge->env && bridge->cpuMemInfo && bridge->defaultAlloc) {
        dawnHandle_   = bridge->dawnHandle;
        ortHandle_    = bridge->ortHandle;
        api_.tbl      = bridge->apiTable;
        env_          = static_cast<OrtEnv*>(bridge->env);
        cpuMemInfo_   = static_cast<OrtMemoryInfo*>(bridge->cpuMemInfo);
        defaultAlloc_ = static_cast<OrtAllocator*>(bridge->defaultAlloc);
        hasCuda_      = (bridge->hasCuda != 0);
        hasWebGPU_    = (bridge->hasWebGPU != 0);
        ortVersion_   = bridge->ortVersion;
        return true;
    }

    std::vector<std::string> searchDirs;
    for (const char* var : {"KINEMA_ORT_LIB", "AIMASK_ORT_LIB"}) {
        const char* envLib = std::getenv(var);
        if (envLib && *envLib) {
            fs::path p(envLib);
            if (fs::is_regular_file(p)) searchDirs.push_back(p.parent_path().string());
            else if (fs::is_directory(p)) searchDirs.push_back(p.string());
        }
    }

    const std::string binDir = pluginBinaryDir();
    if (!binDir.empty()) {
        searchDirs.push_back(binDir);
        searchDirs.push_back(binDir + "/lib");
    }

    std::string lastDlErr;
    auto tryLoadFromDir = [&](const std::string& d) -> bool {
        std::error_code ec;
        fs::path ortPath = fs::path(d) / "libonnxruntime.so";
        if (!fs::exists(ortPath, ec)) return false;

        fs::path dawnPath = fs::path(d) / "libwebgpu_dawn.so";
        if (fs::exists(dawnPath, ec) && !dawnHandle_) {
            dawnHandle_ = dlopen(dawnPath.c_str(), RTLD_NOW | RTLD_GLOBAL);
        }
        // Optional CUDA provider shared library if bundled next to Kinema.ofx
        fs::path cudaShared = fs::path(d) / "libonnxruntime_providers_shared.so";
        if (fs::exists(cudaShared, ec)) {
            dlopen(cudaShared.c_str(), RTLD_NOW | RTLD_GLOBAL);
        }
        ortHandle_ = dlopen(ortPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!ortHandle_) {
            const char* e = dlerror();
            lastDlErr = e ? e : "dlopen failed";
            return false;
        }
        return true;
    };

    for (const auto& d : searchDirs) {
        if (tryLoadFromDir(d)) break;
    }
    if (!ortHandle_) {
        ortHandle_ = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
        if (!ortHandle_) {
            const char* e = dlerror();
            lastDlErr = e ? e : "libonnxruntime.so not found";
        }
    }
    if (!ortHandle_) {
        outErr = "libonnxruntime.so not found (" + lastDlErr + ")";
        return false;
    }

    using GetApiBaseFn = const OrtApiBase* (*)(void);
    auto getBase = reinterpret_cast<GetApiBaseFn>(dlsym(ortHandle_, "OrtGetApiBase"));
    if (!getBase) {
        outErr = "OrtGetApiBase missing";
        return false;
    }
    const OrtApiBase* base = getBase();
    if (!base || !base->GetApi) {
        outErr = "Invalid OrtApiBase";
        return false;
    }
    if (base->GetVersionString) ortVersion_ = base->GetVersionString();

    const void* rawApi = nullptr;
    for (uint32_t v : {24u, 22u, 20u, 18u, 17u}) {
        rawApi = base->GetApi(v);
        if (rawApi) break;
    }
    if (!rawApi) {
        outErr = "Unsupported ORT API (" + ortVersion_ + ")";
        return false;
    }
    api_.tbl = reinterpret_cast<const void* const*>(rawApi);

    if (!checkOrt(api_, api_.CreateEnv(ORT_LOGGING_LEVEL_ERROR, "OFXSharedORT", &env_), outErr)) return false;
    if (!checkOrt(api_, api_.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpuMemInfo_), outErr)) return false;
    if (!checkOrt(api_, api_.GetAllocatorWithDefaultOptions(&defaultAlloc_), outErr)) return false;

    hasCuda_ = false;
    hasWebGPU_ = false;
    char** providers = nullptr;
    int nProv = 0;
    std::string pErr;
    if (checkOrt(api_, api_.GetAvailableProviders(&providers, &nProv), pErr) && providers) {
        for (int i = 0; i < nProv; ++i) {
            if (!providers[i]) continue;
            std::string lo = toLowerAscii(providers[i]);
            if (lo.find("cuda") != std::string::npos) hasCuda_ = true;
            if (lo.find("webgpu") != std::string::npos) hasWebGPU_ = true;
        }
        std::string rErr;
        checkOrt(api_, api_.ReleaseAvailableProviders(providers, nProv), rErr);
    }

    // Publish to process-wide bridge so peer plugins (e.g. AIMaskDepth) share one OrtEnv & WebGPU queue!
    if (bridge) {
        bridge->dawnHandle   = dawnHandle_;
        bridge->ortHandle    = ortHandle_;
        bridge->apiTable     = api_.tbl;
        bridge->env          = env_;
        bridge->cpuMemInfo   = cpuMemInfo_;
        bridge->defaultAlloc = defaultAlloc_;
        bridge->hasCuda      = hasCuda_ ? 1 : 0;
        bridge->hasWebGPU    = hasWebGPU_ ? 1 : 0;
        std::snprintf(bridge->ortVersion, sizeof(bridge->ortVersion), "%s", ortVersion_.c_str());
    }
    return true;
}

void KinemaCore::releaseSessionObjLocked(LoadedSession& s) {
    if (s.session && api_.tbl) {
        api_.ReleaseSession(s.session);
        s.session = nullptr;
    }
}

KinemaCore::LoadedSession* KinemaCore::getOrCreateSessionLocked(
    const std::string& modelPath, ComputeBackend backend, std::string& outErr) {
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (it->modelPath == modelPath && it->requestedBackend == backend && it->session) {
            sessions_.splice(sessions_.begin(), sessions_, it);
            return &sessions_.front();
        }
    }

    // Keep up to 4 warm sessions simultaneously (e.g. Depth + Panoptic + Subject + Fast Depth)
    // so multi-effect timelines never evict & cold-reload a 1.3 GB model mid-export!
    while (sessions_.size() >= 4) {
        releaseSessionObjLocked(sessions_.back());
        sessions_.pop_back();
    }

    auto tryCreate = [&](const char* epName, OrtSession** outSess, std::string& err) -> bool {
        OrtSessionOptions* opts = nullptr;
        if (!checkOrt(api_, api_.CreateSessionOptions(&opts), err)) return false;

        int threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
        std::string ign;
        checkOrt(api_, api_.SetIntraOpNumThreads(opts, threads), ign);
        checkOrt(api_, api_.SetInterOpNumThreads(opts, 1), ign);
        checkOrt(api_, api_.SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), ign);

        if (epName && *epName) {
            if (!checkOrt(api_, api_.SessionOptionsAppendExecutionProvider(opts, epName, nullptr, nullptr, 0), err)) {
                api_.ReleaseSessionOptions(opts);
                return false;
            }
        }
        bool ok = checkOrt(api_, api_.CreateSession(env_, modelPath.c_str(), opts, outSess), err);
        api_.ReleaseSessionOptions(opts);
        return ok && (*outSess != nullptr);
    };

    // Build ordered backend preference list.
    // Note: ORT WebGPU EP has a known dynamic-Resize/ConvGRU bug on RVM that produces blank masks,
    // while RVM FP32 runs in ~22ms natively on CPU (and ~6ms on CUDA) with exact recurrent quality.
    const bool isRvmModel = (toLowerAscii(modelPath).find("rvm") != std::string::npos);
    const bool allowWebGpu = hasWebGPU_ && !isRvmModel;
    std::vector<std::pair<const char*, std::string>> order;
    if (backend == ComputeBackend::AutoBest) {
        if (hasCuda_) order.push_back({"CUDA", "CUDA (NVIDIA GPU)"});
        if (allowWebGpu) order.push_back({"WebGPU", "WebGPU (GPU)"});
        order.push_back({"", isRvmModel ? "CPU (RVM Fast)" : "CPU"});
    } else if (backend == ComputeBackend::CudaOnly) {
        if (hasCuda_) order.push_back({"CUDA", "CUDA (NVIDIA GPU)"});
        if (allowWebGpu) order.push_back({"WebGPU", "WebGPU (CUDA unavailable)"});
        order.push_back({"", "CPU (Fallback)"});
    } else if (backend == ComputeBackend::WebGpuOnly) {
        if (allowWebGpu) order.push_back({"WebGPU", "WebGPU (GPU)"});
        order.push_back({"", isRvmModel ? "CPU (RVM Fast)" : "CPU (Fallback)"});
    } else {
        order.push_back({"", "CPU"});
    }

    LoadedSession ls;
    ls.modelPath = modelPath;
    ls.requestedBackend = backend;

    std::string combinedErr;
    for (const auto& [ep, label] : order) {
        std::string e;
        if (tryCreate(ep, &ls.session, e)) {
            ls.activeProvider = label;
            break;
        }
        if (!combinedErr.empty()) combinedErr += " | ";
        combinedErr += label + ": " + e;
    }

    if (!ls.session) {
        outErr = combinedErr.empty() ? "Failed to create ORT session" : combinedErr;
        return nullptr;
    }

    // Query input metadata
    size_t inCount = 0;
    if (!checkOrt(api_, api_.SessionGetInputCount(ls.session, &inCount), outErr) || inCount == 0) {
        releaseSessionObjLocked(ls);
        if (outErr.empty()) outErr = "Model has 0 inputs";
        return nullptr;
    }

    ls.inputNames.reserve(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        char* rawIn = nullptr;
        if (!checkOrt(api_, api_.SessionGetInputName(ls.session, i, defaultAlloc_, &rawIn), outErr) || !rawIn) {
            releaseSessionObjLocked(ls);
            return nullptr;
        }
        ls.inputNames.emplace_back(rawIn);
        std::string fErr;
        checkOrt(api_, api_.AllocatorFree(defaultAlloc_, rawIn), fErr);
    }
    ls.inputName = ls.inputNames[0];
    std::string fErr;

    OrtTypeInfo* ti = nullptr;
    if (checkOrt(api_, api_.SessionGetInputTypeInfo(ls.session, 0, &ti), outErr) && ti) {
        const OrtTensorTypeAndShapeInfo* tsi = nullptr;
        if (checkOrt(api_, api_.CastTypeInfoToTensorInfo(ti, &tsi), outErr) && tsi) {
            checkOrt(api_, api_.GetTensorElementType(tsi, &ls.inputElemType), outErr);
            size_t nd = 0;
            if (checkOrt(api_, api_.GetDimensionsCount(tsi, &nd), outErr) && nd > 0 && nd <= 8) {
                ls.inputDims.resize(nd, -1);
                checkOrt(api_, api_.GetDimensions(tsi, ls.inputDims.data(), nd), outErr);
            }
        }
        api_.ReleaseTypeInfo(ti);
    }

    size_t outCount = 0;
    if (!checkOrt(api_, api_.SessionGetOutputCount(ls.session, &outCount), outErr) || outCount == 0) {
        releaseSessionObjLocked(ls);
        if (outErr.empty()) outErr = "Model has 0 outputs";
        return nullptr;
    }
    ls.outputNames.reserve(outCount);
    for (size_t i = 0; i < outCount; ++i) {
        char* rawOut = nullptr;
        if (checkOrt(api_, api_.SessionGetOutputName(ls.session, i, defaultAlloc_, &rawOut), outErr) && rawOut) {
            ls.outputNames.emplace_back(rawOut);
            checkOrt(api_, api_.AllocatorFree(defaultAlloc_, rawOut), fErr);
        }
    }

    sessions_.push_front(std::move(ls));
    return &sessions_.front();
}

uint16_t KinemaCore::floatToHalf(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

float KinemaCore::halfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

bool KinemaCore::runRvmSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const InferenceRequest& req,
                                     cv::Mat& outMatte32f, std::string& outErr) {
    // Robust Video Matting (RVM MobileNetV3):
    // Inputs: src [1,3,H,W] in [0..1], r1i..r4i recurrent memory, downsample_ratio [1] (always FP32)
    // Outputs: fgr, pha [1,1,H,W], r1o..r4o
    // Respect caller's target long side (e.g. 384px for fast Palette/Look People Protect -> ~2.7x faster,
    // while our 0.2ms GPU Fast Guided Filter snaps the matte razor-sharp to 4K edges!).
    const int longSide = (req.depthLongSide >= 256 && req.depthLongSide <= 640) ? req.depthLongSide : 448;
    const float sw = static_cast<float>(rgb32f.cols);
    const float sh = static_cast<float>(rgb32f.rows);
    const float sc = std::min(1.0f, static_cast<float>(longSide) / std::max(sw, sh));
    const int inW = std::max(64, roundToMultiple(sw * sc, 16));
    const int inH = std::max(64, roundToMultiple(sh * sc, 16));

    cv::Mat prepared;
    if (rgb32f.cols == inW && rgb32f.rows == inH) prepared = rgb32f;
    else cv::resize(rgb32f, prepared, cv::Size(inW, inH), 0.0, 0.0, cv::INTER_AREA);

    // Tiny luma for scene-cut detection so recurrent state resets cleanly on hard edits!
    cv::Mat tinyRgb, tinyLuma(36, 64, CV_32FC1);
    cv::resize(prepared, tinyRgb, cv::Size(64, 36), 0.0, 0.0, cv::INTER_AREA);
    for (int y = 0; y < 36; ++y) {
        const cv::Vec3f* sr = tinyRgb.ptr<cv::Vec3f>(y);
        float* dr = tinyLuma.ptr<float>(y);
        for (int x = 0; x < 64; ++x) dr[x] = 0.2126f * sr[x][0] + 0.7152f * sr[x][1] + 0.0722f * sr[x][2];
    }

    const bool isF16 = (s.inputElemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    const std::string stateKey = s.modelPath + "|" + std::to_string(inW) + "x" + std::to_string(inH);
    RvmRecurrentState& st = rvmStates_[stateKey];
    bool resetRec = !st.valid || st.w != inW || st.h != inH || st.prevTinyLuma.empty() ||
                    (req.frameIndex <= st.lastFrameIdx) || (req.frameIndex - st.lastFrameIdx > 6);
    if (!resetRec) {
        double meanDiff = cv::mean(cv::abs(tinyLuma - st.prevTinyLuma))[0];
        if (meanDiff > 0.14) resetRec = true;
    }
    if (resetRec) {
        for (int k = 0; k < 4; ++k) {
            st.dims[k] = {1, 1, 1, 1};
            st.rF32[k].assign(1, 0.0f);
            st.rF16[k].assign(1, 0);
        }
        st.w = inW;
        st.h = inH;
        st.valid = false;
    }

    const size_t plane = static_cast<size_t>(inH) * static_cast<size_t>(inW);
    const int64_t srcShape[4] = {1, 3, inH, inW};
    std::vector<float> srcF32;
    std::vector<uint16_t> srcF16;
    OrtValue* inVals[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    auto releaseInputs = [&]() {
        for (auto* v : inVals) if (v) api_.ReleaseValue(v);
    };

    if (isF16) {
        srcF16.resize(3 * plane);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = prepared.ptr<cv::Vec3f>(y);
                const size_t off = static_cast<size_t>(y) * inW;
                uint16_t* p0 = srcF16.data() + 0 * plane + off;
                uint16_t* p1 = srcF16.data() + 1 * plane + off;
                uint16_t* p2 = srcF16.data() + 2 * plane + off;
                for (int x = 0; x < inW; ++x) {
                    p0[x] = floatToHalf(std::max(0.0f, std::min(1.0f, row[x][0])));
                    p1[x] = floatToHalf(std::max(0.0f, std::min(1.0f, row[x][1])));
                    p2[x] = floatToHalf(std::max(0.0f, std::min(1.0f, row[x][2])));
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, srcF16.data(), srcF16.size() * sizeof(uint16_t),
                srcShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inVals[0]), outErr)) {
            releaseInputs(); return false;
        }
        for (int k = 0; k < 4; ++k) {
            if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                    cpuMemInfo_, st.rF16[k].data(), st.rF16[k].size() * sizeof(uint16_t),
                    st.dims[k].data(), st.dims[k].size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inVals[1 + k]), outErr)) {
                releaseInputs(); return false;
            }
        }
    } else {
        srcF32.resize(3 * plane);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = prepared.ptr<cv::Vec3f>(y);
                const size_t off = static_cast<size_t>(y) * inW;
                float* p0 = srcF32.data() + 0 * plane + off;
                float* p1 = srcF32.data() + 1 * plane + off;
                float* p2 = srcF32.data() + 2 * plane + off;
                for (int x = 0; x < inW; ++x) {
                    p0[x] = std::max(0.0f, std::min(1.0f, row[x][0]));
                    p1[x] = std::max(0.0f, std::min(1.0f, row[x][1]));
                    p2[x] = std::max(0.0f, std::min(1.0f, row[x][2]));
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, srcF32.data(), srcF32.size() * sizeof(float),
                srcShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVals[0]), outErr)) {
            releaseInputs(); return false;
        }
        for (int k = 0; k < 4; ++k) {
            if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                    cpuMemInfo_, st.rF32[k].data(), st.rF32[k].size() * sizeof(float),
                    st.dims[k].data(), st.dims[k].size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVals[1 + k]), outErr)) {
                releaseInputs(); return false;
            }
        }
    }

    // downsample_ratio is always FP32 [1] in both fp32 and fp16 RVM ONNX exports
    float dsRatio = 0.5f;
    const int64_t dsShape[1] = {1};
    if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
            cpuMemInfo_, &dsRatio, sizeof(float), dsShape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVals[5]), outErr)) {
        releaseInputs(); return false;
    }

    const char* inNames[6] = {"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
    const char* outNames[5] = {"pha", "r1o", "r2o", "r3o", "r4o"};
    OrtValue* outVals[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    bool runOk = checkOrt(api_, api_.Run(s.session, nullptr, inNames, inVals, 6, outNames, 5, outVals), outErr);
    releaseInputs();
    if (!runOk) {
        for (auto* v : outVals) if (v) api_.ReleaseValue(v);
        return false;
    }

    // Extract pha [1, 1, inH, inW]
    bool ok = false;
    {
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (outVals[0] && checkOrt(api_, api_.GetTensorTypeAndShape(outVals[0], &info), outErr) && info) {
            ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            size_t nd = 0;
            std::vector<int64_t> dims;
            if (checkOrt(api_, api_.GetTensorElementType(info, &et), outErr) &&
                checkOrt(api_, api_.GetDimensionsCount(info, &nd), outErr) && nd >= 2 && nd <= 6) {
                dims.resize(nd, 1);
                checkOrt(api_, api_.GetDimensions(info, dims.data(), nd), outErr);
            }
            api_.ReleaseTensorTypeAndShapeInfo(info);
            if (dims.size() >= 2) {
                int H = static_cast<int>(dims[dims.size() - 2]);
                int W = static_cast<int>(dims[dims.size() - 1]);
                size_t N = static_cast<size_t>(H) * W;
                void* raw = nullptr;
                if (H > 0 && W > 0 && checkOrt(api_, api_.GetTensorMutableData(outVals[0], &raw), outErr) && raw) {
                    outMatte32f.create(H, W, CV_32FC1);
                    float* dst = outMatte32f.ptr<float>(0);
                    if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                        const uint16_t* s16 = static_cast<const uint16_t*>(raw);
                        for (size_t i = 0; i < N; ++i) dst[i] = std::max(0.0f, std::min(1.0f, halfToFloat(s16[i])));
                    } else {
                        const float* s32 = static_cast<const float*>(raw);
                        for (size_t i = 0; i < N; ++i) dst[i] = std::max(0.0f, std::min(1.0f, s32[i]));
                    }
                    ok = true;
                }
            }
        }
    }

    // Save r1o..r4o recurrent states for next consecutive frame!
    if (ok) {
        bool recOk = true;
        for (int k = 0; k < 4; ++k) {
            OrtValue* rv = outVals[1 + k];
            OrtTensorTypeAndShapeInfo* info = nullptr;
            if (!rv || !checkOrt(api_, api_.GetTensorTypeAndShape(rv, &info), outErr) || !info) { recOk = false; break; }
            ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            size_t nd = 0;
            api_.GetTensorElementType(info, &et);
            api_.GetDimensionsCount(info, &nd);
            std::vector<int64_t> dims(nd, 1);
            if (nd > 0) api_.GetDimensions(info, dims.data(), nd);
            api_.ReleaseTensorTypeAndShapeInfo(info);
            size_t total = 1;
            for (int64_t d : dims) total *= static_cast<size_t>(std::max<int64_t>(1, d));
            void* raw = nullptr;
            if (!checkOrt(api_, api_.GetTensorMutableData(rv, &raw), outErr) || !raw) { recOk = false; break; }
            st.dims[k] = dims;
            if (isF16) {
                st.rF16[k].resize(total);
                if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    std::memcpy(st.rF16[k].data(), raw, total * sizeof(uint16_t));
                } else {
                    const float* s32 = static_cast<const float*>(raw);
                    for (size_t i = 0; i < total; ++i) st.rF16[k][i] = floatToHalf(s32[i]);
                }
            } else {
                st.rF32[k].resize(total);
                if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    const uint16_t* s16 = static_cast<const uint16_t*>(raw);
                    for (size_t i = 0; i < total; ++i) st.rF32[k][i] = halfToFloat(s16[i]);
                } else {
                    std::memcpy(st.rF32[k].data(), raw, total * sizeof(float));
                }
            }
        }
        st.valid = recOk;
        st.lastFrameIdx = req.frameIndex;
        st.prevTinyLuma = tinyLuma;
    }

    for (auto* v : outVals) if (v) api_.ReleaseValue(v);
    return ok;
}

bool KinemaCore::runSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const InferenceRequest& req,
                                  cv::Mat& outMatte32f, std::string& outErr) {
    // Dispatch directly to native recurrent RVM runner when using a Robust Video Matting model!
    if (s.inputNames.size() >= 6 && s.inputNames[0] == "src") {
        return runRvmSessionLocked(s, rgb32f, req, outMatte32f, outErr);
    }

    // If VideoHuman fell back to an EoMT-S Panoptic model, treat it as Panoptic People!
    const ModelKind effKind = (req.kind == ModelKind::VideoHuman) ? ModelKind::Panoptic : req.kind;
    InferenceRequest effReq = req;
    effReq.kind = effKind;
    if (req.kind == ModelKind::VideoHuman) effReq.panopticTarget = PanopticTarget::People;

    int inH = 0, inW = 0;
    int validH = 0, validW = 0;
    bool letterbox = false;

    if (effKind == ModelKind::Panoptic) {
        inH = (s.inputDims.size() == 4 && s.inputDims[2] > 0) ? static_cast<int>(s.inputDims[2]) : 640;
        inW = (s.inputDims.size() == 4 && s.inputDims[3] > 0) ? static_cast<int>(s.inputDims[3]) : 640;
        letterbox = true;
    } else if (s.inputDims.size() == 4 && s.inputDims[2] > 0 && s.inputDims[3] > 0) {
        inH = static_cast<int>(s.inputDims[2]);
        inW = static_cast<int>(s.inputDims[3]);
    } else if (effKind == ModelKind::Subject) {
        inH = 1024;
        inW = 1024;
    } else {
        const int longSide = std::max(196, std::min(700, effReq.depthLongSide));
        const float sw = static_cast<float>(rgb32f.cols);
        const float sh = static_cast<float>(rgb32f.rows);
        const float sc = static_cast<float>(longSide) / std::max(sw, sh);
        inW = roundToMultiple(sw * sc, 14);
        inH = roundToMultiple(sh * sc, 14);
    }

    cv::Mat prepared;
    if (letterbox) {
        // Aspect-preserving resize into top-left of inW x inH canvas (ImageNet mean padded)
        float sc = std::min(static_cast<float>(inW) / rgb32f.cols, static_cast<float>(inH) / rgb32f.rows);
        validW = std::max(1, std::min(inW, static_cast<int>(std::lround(rgb32f.cols * sc))));
        validH = std::max(1, std::min(inH, static_cast<int>(std::lround(rgb32f.rows * sc))));
        cv::Mat rs;
        cv::resize(rgb32f, rs, cv::Size(validW, validH), 0.0, 0.0, cv::INTER_AREA);
        prepared.create(inH, inW, CV_32FC3);
        prepared.setTo(cv::Scalar(kImageNetMean[0], kImageNetMean[1], kImageNetMean[2]));
        rs.copyTo(prepared(cv::Rect(0, 0, validW, validH)));
    } else {
        validW = inW;
        validH = inH;
        if (rgb32f.cols == inW && rgb32f.rows == inH) prepared = rgb32f;
        else {
            int interp = (inW < rgb32f.cols || inH < rgb32f.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
            cv::resize(rgb32f, prepared, cv::Size(inW, inH), 0.0, 0.0, interp);
        }
    }

    const size_t plane = static_cast<size_t>(inH) * static_cast<size_t>(inW);
    const int64_t shape[4] = {1, 3, inH, inW};
    std::vector<float> bufF32;
    std::vector<uint16_t> bufF16;
    OrtValue* inTensor = nullptr;

    const float invStd0 = 1.0f / kImageNetStd[0];
    const float invStd1 = 1.0f / kImageNetStd[1];
    const float invStd2 = 1.0f / kImageNetStd[2];

    if (s.inputElemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        bufF16.resize(3 * plane);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = prepared.ptr<cv::Vec3f>(y);
                const size_t off = static_cast<size_t>(y) * inW;
                uint16_t* p0 = bufF16.data() + 0 * plane + off;
                uint16_t* p1 = bufF16.data() + 1 * plane + off;
                uint16_t* p2 = bufF16.data() + 2 * plane + off;
                for (int x = 0; x < inW; ++x) {
                    p0[x] = floatToHalf((row[x][0] - kImageNetMean[0]) * invStd0);
                    p1[x] = floatToHalf((row[x][1] - kImageNetMean[1]) * invStd1);
                    p2[x] = floatToHalf((row[x][2] - kImageNetMean[2]) * invStd2);
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, bufF16.data(), bufF16.size() * sizeof(uint16_t),
                shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inTensor), outErr)) return false;
    } else {
        bufF32.resize(3 * plane);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = prepared.ptr<cv::Vec3f>(y);
                const size_t off = static_cast<size_t>(y) * inW;
                float* p0 = bufF32.data() + 0 * plane + off;
                float* p1 = bufF32.data() + 1 * plane + off;
                float* p2 = bufF32.data() + 2 * plane + off;
                for (int x = 0; x < inW; ++x) {
                    p0[x] = (row[x][0] - kImageNetMean[0]) * invStd0;
                    p1[x] = (row[x][1] - kImageNetMean[1]) * invStd1;
                    p2[x] = (row[x][2] - kImageNetMean[2]) * invStd2;
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, bufF32.data(), bufF32.size() * sizeof(float),
                shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inTensor), outErr)) return false;
    }

    // Choose output names
    std::vector<const char*> outPtrs;
    int idxA = 0, idxB = -1;
    if (effKind == ModelKind::Depth) {
        int dIdx = -1, sIdx = -1;
        for (size_t i = 0; i < s.outputNames.size(); ++i) {
            std::string lo = toLowerAscii(s.outputNames[i]);
            if (lo == "depth" || (dIdx < 0 && lo.find("depth") != std::string::npos)) dIdx = static_cast<int>(i);
            if (lo == "sky" || (sIdx < 0 && lo.find("sky") != std::string::npos)) sIdx = static_cast<int>(i);
        }
        if (dIdx < 0) dIdx = 0;
        outPtrs.push_back(s.outputNames[dIdx].c_str());
        idxA = 0;
        if (sIdx >= 0 && sIdx != dIdx) {
            outPtrs.push_back(s.outputNames[sIdx].c_str());
            idxB = 1;
        }
    } else if (effKind == ModelKind::Panoptic) {
        int cIdx = -1, mIdx = -1;
        for (size_t i = 0; i < s.outputNames.size(); ++i) {
            std::string lo = toLowerAscii(s.outputNames[i]);
            if (lo.find("class") != std::string::npos) cIdx = static_cast<int>(i);
            if (lo.find("mask") != std::string::npos) mIdx = static_cast<int>(i);
        }
        if (cIdx < 0 || mIdx < 0) {
            api_.ReleaseValue(inTensor);
            outErr = "Panoptic model missing class/mask logit outputs";
            return false;
        }
        outPtrs.push_back(s.outputNames[cIdx].c_str());
        outPtrs.push_back(s.outputNames[mIdx].c_str());
        idxA = 0;
        idxB = 1;
    } else {
        int subIdx = -1;
        for (size_t i = 0; i < s.outputNames.size(); ++i) {
            std::string lo = toLowerAscii(s.outputNames[i]);
            if (lo == "output_image" || lo == "output" || lo == "mask" || lo == "matte") {
                subIdx = static_cast<int>(i);
                break;
            }
        }
        if (subIdx < 0) subIdx = static_cast<int>(s.outputNames.size()) - 1;
        outPtrs.push_back(s.outputNames[subIdx].c_str());
        idxA = 0;
    }

    const char* inNamePtr = s.inputName.c_str();
    std::vector<OrtValue*> outputs(outPtrs.size(), nullptr);
    bool runOk = checkOrt(api_, api_.Run(s.session, nullptr, &inNamePtr, &inTensor, 1,
                                         outPtrs.data(), outPtrs.size(), outputs.data()), outErr);
    api_.ReleaseValue(inTensor);

    if (!runOk) {
        for (auto* v : outputs) if (v) api_.ReleaseValue(v);
        return false;
    }

    auto extractTensor = [&](OrtValue* val, std::vector<int64_t>& dims, std::vector<float>& data, std::string& err) -> bool {
        if (!val) { err = "Null output"; return false; }
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (!checkOrt(api_, api_.GetTensorTypeAndShape(val, &info), err)) return false;
        ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        size_t nd = 0;
        bool ok = checkOrt(api_, api_.GetTensorElementType(info, &et), err)
               && checkOrt(api_, api_.GetDimensionsCount(info, &nd), err);
        if (ok && nd > 0 && nd <= 8) {
            dims.resize(nd, 1);
            ok = checkOrt(api_, api_.GetDimensions(info, dims.data(), nd), err);
        }
        api_.ReleaseTensorTypeAndShapeInfo(info);
        if (!ok || dims.empty()) { err = "Bad output shape"; return false; }

        size_t total = 1;
        for (int64_t d : dims) total *= static_cast<size_t>(std::max<int64_t>(1, d));
        void* raw = nullptr;
        if (!checkOrt(api_, api_.GetTensorMutableData(val, &raw), err) || !raw) return false;
        data.resize(total);
        if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const uint16_t* s16 = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < total; ++i) data[i] = halfToFloat(s16[i]);
        } else {
            std::memcpy(data.data(), raw, total * sizeof(float));
        }
        return true;
    };

    std::vector<int64_t> dimsA, dimsB;
    std::vector<float> dataA, dataB;
    bool okA = extractTensor(outputs[idxA], dimsA, dataA, outErr);
    bool okB = (idxB >= 0 && outputs[idxB]) ? extractTensor(outputs[idxB], dimsB, dataB, outErr) : false;
    for (auto* v : outputs) if (v) api_.ReleaseValue(v);

    if (!okA) return false;

    if (effKind == ModelKind::Subject) {
        if (dimsA.size() < 2) { outErr = "Subject output rank < 2"; return false; }
        int H = static_cast<int>(dimsA[dimsA.size() - 2]);
        int W = static_cast<int>(dimsA[dimsA.size() - 1]);
        size_t N = static_cast<size_t>(H) * W;
        if (dataA.size() < N) { outErr = "Subject output truncated"; return false; }

        float mn = dataA[0], mx = dataA[0];
        for (size_t i = 1; i < N; ++i) {
            if (dataA[i] < mn) mn = dataA[i];
            if (dataA[i] > mx) mx = dataA[i];
        }
        bool isLogits = (mn < -0.05f || mx > 1.05f);
        outMatte32f.create(H, W, CV_32FC1);
        float* dst = outMatte32f.ptr<float>(0);
        if (isLogits) {
            for (size_t i = 0; i < N; ++i) {
                float v = std::max(-30.0f, std::min(30.0f, dataA[i]));
                dst[i] = 1.0f / (1.0f + std::exp(-v));
            }
        } else {
            for (size_t i = 0; i < N; ++i) dst[i] = std::max(0.0f, std::min(1.0f, dataA[i]));
        }
        return true;
    }

    if (effKind == ModelKind::Depth) {
        if (dimsA.size() < 2) { outErr = "Depth output rank < 2"; return false; }
        int H = static_cast<int>(dimsA[dimsA.size() - 2]);
        int W = static_cast<int>(dimsA[dimsA.size() - 1]);
        size_t N = static_cast<size_t>(H) * W;
        bool hasSky = okB && dataB.size() >= N;

        // Auto-detect inverse-depth (disparity) models like Depth Anything V2 / MiDaS / DPT
        // where higher output value = CLOSER to camera, vs DA3 metric where higher = FARTHER.
        const std::string loPath = toLowerAscii(s.modelPath);
        const std::string loOut  = (idxA >= 0 && static_cast<size_t>(idxA) < outPtrs.size() && outPtrs[idxA])
                                   ? toLowerAscii(outPtrs[idxA]) : std::string{};
        const bool isInverseDisparity =
            (!hasSky) && (loPath.find("v2") != std::string::npos ||
                          loPath.find("midas") != std::string::npos ||
                          loPath.find("dpt") != std::string::npos ||
                          loOut == "predicted_depth");

        std::vector<float> vals(N);
        std::vector<float> ground;
        ground.reserve(N);
        if (isInverseDisparity) {
            for (size_t i = 0; i < N; ++i) {
                float v = std::max(0.0f, dataA[i]);
                vals[i] = v;
                ground.push_back(v);
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                float ld = std::log(std::max(1e-4f, dataA[i]));
                vals[i] = ld;
                if (!hasSky || dataB[i] < 0.3f) ground.push_back(ld);
            }
        }
        if (ground.size() < 16) ground = vals;

        // Robust 5th-95th percentiles (instead of 1%-99% which gets hijacked by a hand/rope/barbell entering the corner!)
        size_t iLo = static_cast<size_t>(ground.size() * 0.05);
        size_t iHi = std::min(ground.size() - 1, static_cast<size_t>(ground.size() * 0.95));
        std::nth_element(ground.begin(), ground.begin() + iLo, ground.end());
        float rawLo = ground[iLo];
        std::nth_element(ground.begin(), ground.begin() + iHi, ground.end());
        float rawHi = ground[iHi];

        // Pad slightly beyond 5th-95th so extreme near/far don't clip hard
        float pad = 0.08f * std::max(1e-4f, rawHi - rawLo);
        rawLo -= pad;
        rawHi += pad;

        const float minSpan = isInverseDisparity ? 0.10f : 0.33647224f; // ln(1.4) for metric log-depth
        if ((rawHi - rawLo) < minSpan) {
            float mid = 0.5f * (rawLo + rawHi);
            rawLo = mid - 0.5f * minSpan;
            rawHi = mid + 0.5f * minSpan;
        }

        // Temporally lock (lo, hi) across consecutive frames of the same shot!
        // This eliminates global depth pumping/flashing when a limb or object enters the foreground.
        float lo = rawLo;
        float hi = rawHi;
        {
            cv::Mat tinyRgb, tinyLuma;
            cv::resize(prepared, tinyRgb, cv::Size(64, 36), 0.0, 0.0, cv::INTER_AREA);
            tinyLuma.create(36, 64, CV_32FC1);
            for (int y = 0; y < 36; ++y) {
                const cv::Vec3f* sr = tinyRgb.ptr<cv::Vec3f>(y);
                float* dr = tinyLuma.ptr<float>(y);
                for (int x = 0; x < 64; ++x) dr[x] = 0.2126f * sr[x][0] + 0.7152f * sr[x][1] + 0.0722f * sr[x][2];
            }

            const std::string rKey = s.modelPath + "|" + std::to_string(req.depthLongSide);
            std::lock_guard<std::mutex> lk(depthRangeMutex_);
            DepthRangeState& st = depthRangeStates_[rKey];
            bool sceneCut = !st.initialized || st.prevTinyLuma.empty() ||
                            (std::abs(req.frameIndex - st.lastFrameIdx) > 8);
            if (!sceneCut) {
                double meanDiff = cv::mean(cv::abs(tinyLuma - st.prevTinyLuma))[0];
                if (meanDiff > 0.14) sceneCut = true;
            }
            if (sceneCut) {
                st.emaLo = rawLo;
                st.emaHi = rawHi;
                st.initialized = true;
            } else if (req.frameIndex != st.lastFrameIdx) {
                // Gentle EMA (8% per frame) tracks slow camera pans without ever pumping on quick motion!
                constexpr float kAlpha = 0.08f;
                st.emaLo = st.emaLo * (1.0f - kAlpha) + rawLo * kAlpha;
                st.emaHi = st.emaHi * (1.0f - kAlpha) + rawHi * kAlpha;
            }
            st.lastFrameIdx = req.frameIndex;
            st.prevTinyLuma = tinyLuma;
            lo = st.emaLo;
            hi = st.emaHi;
        }

        float invSpan = 1.0f / std::max(1e-5f, hi - lo);

        outMatte32f.create(H, W, CV_32FC1);
        float* dst = outMatte32f.ptr<float>(0);
        for (size_t i = 0; i < N; ++i) {
            float d = std::max(0.0f, std::min(1.0f, (vals[i] - lo) * invSpan));
            if (isInverseDisparity) d = 1.0f - d; // near = 0, far = 1 (matches DA3!)
            if (hasSky && req.skyToFar) {
                float t = std::max(0.0f, std::min(1.0f, (dataB[i] - 0.2f) / 0.2f));
                float sw = t * t * (3.0f - 2.0f * t);
                d = d + (1.0f - d) * sw;
            }
            dst[i] = d;
        }
        return true;
    }

    // Panoptic (EoMT-S COCO Panoptic 640):
    // dataA = class_queries_logits [1, Q, C] (C = 134: 133 classes + no-object)
    // dataB = masks_queries_logits [1, Q, MH, MW]
    if (!okB || dimsA.size() < 3 || dimsB.size() < 4) {
        outErr = "Unexpected panoptic output shapes";
        return false;
    }
    const int Q = static_cast<int>(dimsA[dimsA.size() - 2]);
    const int C = static_cast<int>(dimsA[dimsA.size() - 1]);
    const int MH = static_cast<int>(dimsB[dimsB.size() - 2]);
    const int MW = static_cast<int>(dimsB[dimsB.size() - 1]);
    if (Q <= 0 || C < 2 || MH <= 0 || MW <= 0) {
        outErr = "Invalid panoptic dims";
        return false;
    }

    struct ActiveQuery {
        int q;
        float probTarget;
        float probAny;
    };
    std::vector<ActiveQuery> kept;
    kept.reserve(Q);

    for (int q = 0; q < Q; ++q) {
        const float* logits = &dataA[static_cast<size_t>(q) * C];
        float maxL = logits[0];
        for (int c = 1; c < C; ++c) if (logits[c] > maxL) maxL = logits[c];

        float sumExp = 0.0f;
        int bestCls = 0;
        float bestLogit = logits[0];
        for (int c = 0; c < C - 1; ++c) {
            if (logits[c] > bestLogit) {
                bestLogit = logits[c];
                bestCls = c;
            }
        }
        for (int c = 0; c < C; ++c) sumExp += std::exp(logits[c] - maxL);
        const float invSum = 1.0f / std::max(1e-8f, sumExp);
        const float pNoObj = std::exp(logits[C - 1] - maxL) * invSum;
        const float pBest = std::exp(bestLogit - maxL) * invSum;
        const float pAny = 1.0f - pNoObj;

        if (pAny < 0.20f || pBest < 0.15f) continue;

        float pTarget = 0.0f;
        if (matchesPanopticTarget(bestCls, effReq.panopticTarget)) {
            pTarget = pBest;
        }
        kept.push_back(ActiveQuery{q, pTarget, pAny});
    }

    const size_t maskN = static_cast<size_t>(MH) * MW;
    std::vector<float> num(maskN, 0.0f);
    std::vector<float> den(maskN, 1e-4f);

    for (const auto& aq : kept) {
        const float* mPtr = &dataB[static_cast<size_t>(aq.q) * maskN];
        for (size_t i = 0; i < maskN; ++i) {
            float lv = std::max(-20.0f, std::min(20.0f, mPtr[i]));
            float m = 1.0f / (1.0f + std::exp(-lv));
            if (m < 0.02f) continue;
            den[i] += aq.probAny * m;
            if (aq.probTarget > 0.0f) num[i] += aq.probTarget * m;
        }
    }

    cv::Mat fullMask(MH, MW, CV_32FC1);
    float* dst = fullMask.ptr<float>(0);
    for (size_t i = 0; i < maskN; ++i) {
        // Gate by total foreground evidence so empty regions stay cleanly 0
        float gate = std::min(1.0f, den[i] * 2.5f);
        dst[i] = std::max(0.0f, std::min(1.0f, (num[i] / den[i]) * gate));
    }

    // Crop away letterbox padding to match original aspect ratio!
    int cropW = std::max(1, std::min(MW, static_cast<int>(std::lround(static_cast<double>(validW) * MW / inW))));
    int cropH = std::max(1, std::min(MH, static_cast<int>(std::lround(static_cast<double>(validH) * MH / inH))));
    outMatte32f = fullMask(cv::Rect(0, 0, cropW, cropH)).clone();
    return true;
}

std::string KinemaCore::diskCacheDir() {
    const char* home = std::getenv("HOME");
    if (!home || !*home) return "/tmp/kinema_cache";
    return std::string(home) + "/.cache/kinema/masks";
}

std::string KinemaCore::diskCacheFile(const std::string& sig, int frameIdx, uint64_t frameHash) {
    uint64_t sh = fnv1a64(sig.data(), sig.size());
    std::ostringstream oss;
    oss << diskCacheDir() << "/"
        << std::hex << std::setw(16) << std::setfill('0') << sh
        << "_f" << std::dec << frameIdx
        << "_" << std::hex << (frameHash & 0xFFFFFFFFULL) << ".kmz";
    return oss.str();
}

bool KinemaCore::cacheGet(const std::string& sig, int frameIdx, uint64_t frameHash,
                          cv::Mat& outMatte32f, bool useDisk) {
    const std::string key = sig + "#f" + std::to_string(frameIdx);
    {
        std::lock_guard<std::mutex> lk(cacheMutex_);
        auto it = ramMap_.find(key);
        if (it != ramMap_.end() && (frameHash == 0 || it->second->frameHash == frameHash)) {
            ramLru_.splice(ramLru_.begin(), ramLru_, it->second);
            it->second->matte8u.convertTo(outMatte32f, CV_32FC1, 1.0 / 255.0);
            return true;
        }
    }

    if (!useDisk || frameHash == 0) return false;

    const std::string path = diskCacheFile(sig, frameIdx, frameHash);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    int32_t hdr[3] = {0, 0, 0}; // w, h, compSize
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] <= 0 || hdr[1] <= 0 || hdr[0] > 4096 || hdr[1] > 4096 || hdr[2] <= 0) return false;

    std::vector<uint8_t> comp(static_cast<size_t>(hdr[2]));
    ifs.read(reinterpret_cast<char*>(comp.data()), hdr[2]);
    if (!ifs) return false;

    cv::Mat m8(hdr[1], hdr[0], CV_8UC1);
    uLongf dstLen = static_cast<uLongf>(hdr[0]) * static_cast<uLongf>(hdr[1]);
    if (uncompress(m8.data, &dstLen, comp.data(), static_cast<uLong>(comp.size())) != Z_OK) return false;

    m8.convertTo(outMatte32f, CV_32FC1, 1.0 / 255.0);
    // Promote into RAM LRU
    cachePut(sig, frameIdx, frameHash, outMatte32f, false);
    return true;
}

void KinemaCore::cachePut(const std::string& sig, int frameIdx, uint64_t frameHash,
                          const cv::Mat& matte32f, bool useDisk) {
    if (matte32f.empty()) return;
    cv::Mat m8;
    matte32f.convertTo(m8, CV_8UC1, 255.0);

    const std::string key = sig + "#f" + std::to_string(frameIdx);
    {
        std::lock_guard<std::mutex> lk(cacheMutex_);
        auto it = ramMap_.find(key);
        if (it != ramMap_.end()) {
            it->second->frameHash = frameHash;
            it->second->matte8u = m8;
            ramLru_.splice(ramLru_.begin(), ramLru_, it->second);
        } else {
            ramLru_.push_front(CacheEntry{key, frameHash, m8});
            ramMap_[key] = ramLru_.begin();
            while (ramLru_.size() > maxRamEntries_) {
                ramMap_.erase(ramLru_.back().key);
                ramLru_.pop_back();
            }
        }
    }

    if (useDisk && frameHash != 0) {
        std::error_code ec;
        fs::create_directories(diskCacheDir(), ec);
        if (!ec) {
            uLong srcLen = static_cast<uLong>(m8.rows) * static_cast<uLong>(m8.cols);
            uLongf dstLen = compressBound(srcLen);
            std::vector<uint8_t> comp(dstLen);
            if (compress2(comp.data(), &dstLen, m8.data, srcLen, 1) == Z_OK) {
                std::ofstream ofs(diskCacheFile(sig, frameIdx, frameHash), std::ios::binary);
                int32_t hdr[3] = {m8.cols, m8.rows, static_cast<int32_t>(dstLen)};
                ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(dstLen));
            }
        }
    }
}

bool KinemaCore::verifyModel(const InferenceRequest& req, std::string& outStatus) {
    SharedOrtLockGuard lk(sharedOrtBridge());
    std::string err;
    if (!ensureRuntimeLocked(err)) {
        outStatus = "Runtime error: " + err;
        return false;
    }
    std::string resolved = resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
    if (resolved.empty()) {
        outStatus = "No matching .onnx model found (click Browse Models Folder)";
        return false;
    }
    LoadedSession* s = getOrCreateSessionLocked(resolved, req.backend, err);
    if (!s) {
        outStatus = "Load failed: " + err;
        return false;
    }
    outStatus = "Ready [" + s->activeProvider + "] " + fs::path(resolved).filename().string();
    return true;
}

void KinemaCore::unloadAllSessions() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    for (auto& s : sessions_) releaseSessionObjLocked(s);
    sessions_.clear();
    rvmStates_.clear();
}

void KinemaCore::clearCache(bool alsoClearDisk) {
    {
        std::lock_guard<std::mutex> lk(cacheMutex_);
        ramLru_.clear();
        ramMap_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(depthRangeMutex_);
        depthRangeStates_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(temporalMutex_);
        temporalStates_.clear();
    }
    if (alsoClearDisk) {
        std::error_code ec;
        fs::remove_all(diskCacheDir(), ec);
    }
}

size_t KinemaCore::ramCacheSize() const {
    std::lock_guard<std::mutex> lk(cacheMutex_);
    return ramLru_.size();
}

namespace {

std::string bakeFrameFilename(const std::string& dir, int frameIdx) {
    std::ostringstream oss;
    oss << dir << "/f_";
    if (frameIdx < 0) {
        oss << "m" << std::setw(6) << std::setfill('0') << (-frameIdx);
    } else {
        oss << std::setw(6) << std::setfill('0') << frameIdx;
    }
    oss << ".kbm";
    return oss.str();
}

bool readKbmFile(const std::string& path, cv::Mat& outMatte32f) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0;
    int32_t hdr[3] = {0, 0, 0}; // w, h, compBytes
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || magic != 0x314D424Bu || hdr[0] <= 0 || hdr[1] <= 0 ||
        hdr[0] > 8192 || hdr[1] > 8192 || hdr[2] <= 0 || hdr[2] > 64 * 1024 * 1024) {
        return false;
    }
    std::vector<uint8_t> comp(static_cast<size_t>(hdr[2]));
    ifs.read(reinterpret_cast<char*>(comp.data()), hdr[2]);
    if (!ifs) return false;

    cv::Mat m16(hdr[1], hdr[0], CV_16UC1);
    uLongf dstLen = static_cast<uLongf>(hdr[0]) * static_cast<uLongf>(hdr[1]) * sizeof(uint16_t);
    if (uncompress(reinterpret_cast<Bytef*>(m16.data), &dstLen,
                   comp.data(), static_cast<uLong>(comp.size())) != Z_OK) {
        return false;
    }
    m16.convertTo(outMatte32f, CV_32FC1, 1.0 / 65535.0);
    return true;
}

bool readBakeManifestRange(const std::string& dir, int& fStart, int& fEnd, int& stride) {
    std::ifstream ifs(dir + "/kinema_bake.txt");
    if (!ifs) return false;
    fStart = 0; fEnd = 0; stride = 1;
    std::string line;
    bool gotStart = false, gotEnd = false;
    while (std::getline(ifs, line)) {
        if (line.rfind("fStart=", 0) == 0) { fStart = std::atoi(line.c_str() + 7); gotStart = true; }
        else if (line.rfind("fEnd=", 0) == 0) { fEnd = std::atoi(line.c_str() + 5); gotEnd = true; }
        else if (line.rfind("stride=", 0) == 0) { stride = std::max(1, std::atoi(line.c_str() + 7)); }
    }
    return gotStart && gotEnd && fEnd >= fStart;
}

} // namespace

bool KinemaCore::saveBakedFrame(const std::string& dir, int frameIdx, const cv::Mat& matte32f) {
    if (dir.empty() || matte32f.empty()) return false;
    const std::string expDir = expandHome(dir);
    std::error_code ec;
    fs::create_directories(expDir, ec);
    if (ec) return false;

    cv::Mat clamped;
    cv::min(cv::max(matte32f, 0.0f), 1.0f, clamped);
    cv::Mat m16;
    clamped.convertTo(m16, CV_16UC1, 65535.0);
    if (!m16.isContinuous()) m16 = m16.clone();

    const uLong srcLen = static_cast<uLong>(m16.rows) * static_cast<uLong>(m16.cols) * sizeof(uint16_t);
    uLongf dstLen = compressBound(srcLen);
    std::vector<uint8_t> comp(dstLen);
    if (compress2(comp.data(), &dstLen, reinterpret_cast<const Bytef*>(m16.data), srcLen, 1) != Z_OK) {
        return false;
    }

    std::ofstream ofs(bakeFrameFilename(expDir, frameIdx), std::ios::binary);
    if (!ofs) return false;
    const uint32_t magic = 0x314D424Bu; // "KBM1"
    const int32_t hdr[3] = {m16.cols, m16.rows, static_cast<int32_t>(dstLen)};
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(dstLen));
    return static_cast<bool>(ofs);
}

bool KinemaCore::writeBakeManifest(const std::string& dir, int fStart, int fEnd, int stride,
                                   int frameCount, const std::string& label) {
    if (dir.empty()) return false;
    const std::string expDir = expandHome(dir);
    std::error_code ec;
    fs::create_directories(expDir, ec);
    std::ofstream ofs(expDir + "/kinema_bake.txt");
    if (!ofs) return false;
    ofs << "KINEMA_BAKE_V1\n"
        << "fStart=" << fStart << "\n"
        << "fEnd=" << fEnd << "\n"
        << "stride=" << std::max(1, stride) << "\n"
        << "count=" << frameCount << "\n"
        << "label=" << label << "\n";
    return static_cast<bool>(ofs);
}

bool KinemaCore::loadBakedFrame(const std::string& dir, int frameIdx, cv::Mat& outMatte32f) {
    if (dir.empty()) return false;
    const std::string expDir = expandHome(dir);
    const std::string cacheSig = "BAKE|" + expDir;

    // 1. Instant RAM LRU hit (~0.05ms, zero disk I/O!)
    if (cacheGet(cacheSig, frameIdx, 0, outMatte32f, false)) {
        return true;
    }

    // 2. Direct exact .kbm frame file hit on SSD (<0.4ms!)
    if (readKbmFile(bakeFrameFilename(expDir, frameIdx), outMatte32f)) {
        cachePut(cacheSig, frameIdx, 0, outMatte32f, false);
        return true;
    }

    // 3. Stride interpolation or nearest-endpoint clamping if baked with stride > 1 or clip was trimmed
    int fStart = 0, fEnd = 0, stride = 1;
    if (readBakeManifestRange(expDir, fStart, fEnd, stride)) {
        const int clampedF = std::max(fStart, std::min(fEnd, frameIdx));
        if (clampedF != frameIdx && readKbmFile(bakeFrameFilename(expDir, clampedF), outMatte32f)) {
            cachePut(cacheSig, frameIdx, 0, outMatte32f, false);
            return true;
        }
        if (stride > 1) {
            int rel = clampedF - fStart;
            int prevF = fStart + (rel / stride) * stride;
            int nextF = std::min(fEnd, prevF + stride);
            cv::Mat mPrev, mNext;
            bool okP = cacheGet(cacheSig, prevF, 0, mPrev, false) || readKbmFile(bakeFrameFilename(expDir, prevF), mPrev);
            bool okN = (nextF != prevF) && (cacheGet(cacheSig, nextF, 0, mNext, false) || readKbmFile(bakeFrameFilename(expDir, nextF), mNext));
            if (okP && okN && mPrev.size() == mNext.size()) {
                float alpha = static_cast<float>(clampedF - prevF) / static_cast<float>(std::max(1, nextF - prevF));
                cv::addWeighted(mPrev, 1.0f - alpha, mNext, alpha, 0.0, outMatte32f);
                cachePut(cacheSig, frameIdx, 0, outMatte32f, false);
                return true;
            }
            if (okP) {
                outMatte32f = mPrev;
                cachePut(cacheSig, frameIdx, 0, outMatte32f, false);
                return true;
            }
            if (okN) {
                outMatte32f = mNext;
                cachePut(cacheSig, frameIdx, 0, outMatte32f, false);
                return true;
            }
        }
        // Fallback: search +-8 frames around clampedF
        for (int d = 1; d <= 8; ++d) {
            if (readKbmFile(bakeFrameFilename(expDir, clampedF - d), outMatte32f) ||
                readKbmFile(bakeFrameFilename(expDir, clampedF + d), outMatte32f)) {
                cachePut(cacheSig, frameIdx, 0, outMatte32f, false);
                return true;
            }
        }
    }
    return false;
}

bool KinemaCore::clearBakedSequence(const std::string& dir) {
    if (dir.empty()) return false;
    const std::string expDir = expandHome(dir);
    std::error_code ec;
    // Safety guard: ONLY remove directories that contain our own kinema_bake.txt marker!
    if (!fs::is_regular_file(fs::path(expDir) / "kinema_bake.txt", ec)) {
        return false;
    }
    fs::remove_all(expDir, ec);
    // Clear RAM cache entries pointing to this baked folder
    const std::string prefix = "BAKE|" + expDir + "#";
    std::lock_guard<std::mutex> lk(cacheMutex_);
    for (auto it = ramLru_.begin(); it != ramLru_.end(); ) {
        if (it->key.rfind(prefix, 0) == 0) {
            ramMap_.erase(it->key);
            it = ramLru_.erase(it);
        } else {
            ++it;
        }
    }
    return !ec;
}

InferenceOutput KinemaCore::getOrInfer(const cv::Mat& rgb32f, const cv::Mat& luma32f, const InferenceRequest& req) {
    InferenceOutput out;
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) {
        out.error = "Invalid RGB input";
        return out;
    }

    // 0. BAKED MODE (AI OFF!): load pre-baked 16-bit mask/depth directly with ZERO AI inference!
    if (!req.bakedDir.empty()) {
        cv::Mat baked;
        if (loadBakedFrame(req.bakedDir, req.frameIndex, baked)) {
            out.matte32f = baked;
            out.ok = true;
            out.fromCache = true;
            out.provider = "Baked (AI Off)";
            out.modelName = "Baked";
            return out;
        }
        // If user explicitly has a baked folder configured but it's missing/unreadable, report clearly
        // instead of silently stalling playback with live AI unless they Reset Baked Mask.
        std::error_code ec;
        if (fs::is_directory(expandHome(req.bakedDir), ec)) {
            out.error = "Baked frame missing in " + req.bakedDir + " (click Reset Baked Mask to re-enable AI)";
            return out;
        }
    }

    const std::string resolved = resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
    if (resolved.empty()) {
        out.error = "No matching .onnx model found";
        return out;
    }
    out.modelName = fs::path(resolved).filename().string();

    const std::string sig = buildSignature(req, resolved);
    const uint64_t fHash = computeFrameHash(luma32f);

    // 1. Direct exact cache hit (instant!)
    if (cacheGet(sig, req.frameIndex, fHash, out.matte32f, req.useDiskCache)) {
        out.ok = true;
        out.fromCache = true;
        out.provider = "Cached";
        return out;
    }

    // 2. Optional Frame Stride acceleration: reuse nearest cached keyframe if within stride window
    const int stride = std::max(1, std::min(4, req.frameStride));
    if (stride > 1 && (req.frameIndex % stride) != 0) {
        int prevKey = (req.frameIndex / stride) * stride;
        int nextKey = prevKey + stride;
        cv::Mat mPrev, mNext;
        bool hasPrev = cacheGet(sig, prevKey, 0, mPrev, false);
        bool hasNext = cacheGet(sig, nextKey, 0, mNext, false);
        if (hasPrev && hasNext && mPrev.size() == mNext.size()) {
            float alpha = static_cast<float>(req.frameIndex - prevKey) / static_cast<float>(stride);
            cv::addWeighted(mPrev, 1.0f - alpha, mNext, alpha, 0.0, out.matte32f);
            out.ok = true;
            out.fromCache = true;
            out.provider = "Stride Interp";
            return out;
        }
        if (hasPrev) {
            out.matte32f = mPrev;
            out.ok = true;
            out.fromCache = true;
            out.provider = "Stride Reuse";
            return out;
        }
    }

    // Skip cold AI neural inference on tiny UI effect-browser preview thumbnails
    // (e.g. Lightworks "Add Effect" panel tiles <= 320x240) so opening the panel is instant and zero-VRAM.
    if (rgb32f.cols <= 320 && rgb32f.rows <= 240) {
        out.error = "Skipped AI inference for tiny UI thumbnail";
        return out;
    }

    // 3. Run ONNX inference under process-wide shared ORT/WebGPU lock
    SharedOrtLockGuard lk(sharedOrtBridge());
    std::string err;
    if (!ensureRuntimeLocked(err)) {
        out.error = err;
        return out;
    }
    LoadedSession* sess = getOrCreateSessionLocked(resolved, req.backend, err);
    if (!sess) {
        out.error = err;
        return out;
    }

    cv::Mat matte;
    if (!runSessionLocked(*sess, rgb32f, req, matte, err)) {
        // Automatic fallback to CPU if GPU Run() fails on a specific model
        if (sess->activeProvider.find("CPU") == std::string::npos && req.backend != ComputeBackend::CpuOnly) {
            std::string fbErr;
            LoadedSession* cpuSess = getOrCreateSessionLocked(resolved, ComputeBackend::CpuOnly, fbErr);
            if (cpuSess && runSessionLocked(*cpuSess, rgb32f, req, matte, fbErr)) {
                sess = cpuSess;
            } else {
                out.error = "Run failed: " + err;
                return out;
            }
        } else {
            out.error = "Run failed: " + err;
            return out;
        }
    }

    out.matte32f = matte;
    out.ok = true;
    out.fromCache = false;
    out.provider = sess->activeProvider;

    cachePut(sig, req.frameIndex, fHash, matte, req.useDiskCache);
    return out;
}

cv::Mat KinemaCore::temporalBlendCached(const InferenceRequest& req, const std::string& modelSig,
                                        int frameIdx, const cv::Mat& curMatte32f, float strength,
                                        const cv::Mat& videoLuma32f) {
    const float t = std::max(0.0f, std::min(1.0f, strength));
    if (t <= 0.005f || curMatte32f.empty()) return curMatte32f;

    // Video-motion-gated running EMA stabilizer:
    // Gates blending by ACTUAL video luminance change |luma_t - luma_{t-1}| instead of depth change!
    // Result: static walls, shelves, and floors stay 100% locked with ZERO AI depth flicker,
    // while moving subjects/arms immediately update with zero ghosting!
    if (!videoLuma32f.empty()) {
        cv::Mat curTiny;
        cv::resize(videoLuma32f, curTiny, cv::Size(160, 90), 0.0, 0.0, cv::INTER_AREA);

        std::lock_guard<std::mutex> lk(temporalMutex_);
        if (temporalStates_.size() > 32) temporalStates_.clear();
        TemporalEmaState& st = temporalStates_[modelSig];

        // Slider drag on same frame: return exact previously stabilized matte without double-blending!
        if (!st.prevStabilized.empty() && st.lastFrameIdx == frameIdx &&
            st.prevStabilized.size() == curMatte32f.size() && !st.prevTinyLuma.empty()) {
            double sameDiff = cv::mean(cv::abs(curTiny - st.prevTinyLuma))[0];
            if (sameDiff < 0.005) {
                return st.prevStabilized.clone();
            }
        }

        const bool contiguous = !st.prevStabilized.empty() &&
                                st.prevStabilized.size() == curMatte32f.size() &&
                                !st.prevTinyLuma.empty() &&
                                (frameIdx > st.lastFrameIdx) &&
                                (frameIdx - st.lastFrameIdx <= 6);

        if (!contiguous) {
            st.lastFrameIdx = frameIdx;
            st.prevStabilized = curMatte32f.clone();
            st.prevTinyLuma = curTiny;
            return curMatte32f;
        }

        cv::Mat lumaDiffSmall = cv::abs(curTiny - st.prevTinyLuma);
        double meanSceneDiff = cv::mean(lumaDiffSmall)[0];
        if (meanSceneDiff > 0.14) {
            // Hard scene cut -> reset EMA cleanly on the exact cut frame!
            st.lastFrameIdx = frameIdx;
            st.prevStabilized = curMatte32f.clone();
            st.prevTinyLuma = curTiny;
            return curMatte32f;
        }

        // Slightly dilate/smooth motion map so object edges update crisply ahead of movement
        cv::GaussianBlur(lumaDiffSmall, lumaDiffSmall, cv::Size(5, 5), 1.1, 1.1, cv::BORDER_REPLICATE);
        cv::Mat motionMap;
        cv::resize(lumaDiffSmall, motionMap, curMatte32f.size(), 0.0, 0.0, cv::INTER_LINEAR);

        cv::Mat out(curMatte32f.size(), CV_32FC1);
        const int h = curMatte32f.rows;
        const int w = curMatte32f.cols;
        const float maxKeep = std::min(0.90f, 0.20f + 0.68f * t);

        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const float* cRow = curMatte32f.ptr<float>(y);
                const float* pRow = st.prevStabilized.ptr<float>(y);
                const float* mRow = motionMap.ptr<float>(y);
                float* dRow       = out.ptr<float>(y);
                for (int x = 0; x < w; ++x) {
                    float c = cRow[x];
                    float p = pRow[x];
                    float ld = mRow[x];
                    // Smooth motion ramp: ld <= 0.02 -> static (full lock), ld >= 0.10 -> moving (instant update)
                    float mt = std::max(0.0f, std::min(1.0f, (ld - 0.02f) * (1.0f / 0.08f)));
                    float motion = mt * mt * (3.0f - 2.0f * mt);
                    float keep = maxKeep * (1.0f - motion);
                    // Safety guard for dark-on-dark fast foreground limbs: if depth leaps hugely AND pixel changed at all
                    float dd = std::abs(c - p);
                    if (dd > 0.35f && ld > 0.012f) {
                        keep *= 0.25f;
                    }
                    dRow[x] = p * keep + c * (1.0f - keep);
                }
            }
        });

        st.lastFrameIdx = frameIdx;
        st.prevStabilized = out;
        st.prevTinyLuma = curTiny;
        return out;
    }

    // Fallback when video luma isn't passed (e.g. legacy unit tests)
    cv::Mat p1, p2;
    bool has1 = cacheGet(modelSig, frameIdx - 1, 0, p1, false) && p1.size() == curMatte32f.size();
    bool has2 = cacheGet(modelSig, frameIdx - 2, 0, p2, false) && p2.size() == curMatte32f.size();
    if (!has1 && !has2) return curMatte32f;

    cv::Mat out = curMatte32f.clone();
    const size_t n = static_cast<size_t>(out.rows) * out.cols;
    const float* curPtr = curMatte32f.ptr<float>(0);
    const float* p1Ptr = has1 ? p1.ptr<float>(0) : nullptr;
    const float* p2Ptr = has2 ? p2.ptr<float>(0) : nullptr;
    float* dst = out.ptr<float>(0);

    const float motionThresh = 0.28f;
    for (size_t i = 0; i < n; ++i) {
        float c = curPtr[i];
        float acc = c;
        float wSum = 1.0f;
        if (p1Ptr) {
            float d1 = std::abs(p1Ptr[i] - c);
            float m1 = std::max(0.0f, 1.0f - d1 / motionThresh);
            float w1 = t * 1.4f * m1 * m1;
            acc += p1Ptr[i] * w1;
            wSum += w1;
        }
        if (p2Ptr) {
            float d2 = std::abs(p2Ptr[i] - c);
            float m2 = std::max(0.0f, 1.0f - d2 / motionThresh);
            float w2 = t * 0.7f * m2 * m2;
            acc += p2Ptr[i] * w2;
            wSum += w2;
        }
        dst[i] = acc / wSum;
    }
    return out;
}

} // namespace kinema
