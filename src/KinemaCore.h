#pragma once

#include "OrtMinApi.h"
#include <opencv2/core.hpp>

#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace kinema {

enum class ModelKind : int {
    Subject = 0,       // BiRefNet / RMBG / ISNet / U2Net
    Depth = 1,         // Depth Anything V2/V3 (Small / Metric Large)
    Panoptic = 2,      // EoMT-S COCO Panoptic 640 (People, Sky, Vehicles, Animals, Foliage, Foreground, Background)
    VideoHuman = 3,    // Robust Video Matting (RVM MobileNetV3 recurrent ~6ms; auto-falls back to EoMT-S People!)
    FaceDetect = 4,    // YuNet lightweight face detector (228 KB, ~2ms)
    FaceLandmarks = 5  // MediaPipe 468-point 3D Face Mesh (2.4 MB, ~2ms)
};

enum class PanopticTarget : int {
    People = 0,
    Sky = 1,
    ForegroundThings = 2,
    Vehicles = 3,
    Animals = 4,
    FoliageNature = 5,
    BackgroundStuff = 6
};

enum class ComputeBackend : int {
    AutoBest = 0,   // CUDA -> WebGPU -> CPU
    CudaOnly = 1,   // CUDA (falls back to WebGPU/CPU if unavailable)
    WebGpuOnly = 2, // WebGPU (falls back to CPU if unavailable)
    CpuOnly = 3
};

struct InferenceRequest {
    ModelKind kind = ModelKind::Subject;
    PanopticTarget panopticTarget = PanopticTarget::People;
    ComputeBackend backend = ComputeBackend::AutoBest;
    std::string modelsDir;
    std::string customModelFile;
    int depthLongSide = 504; // 364 (Fast), 504 (Balanced), 644 (High)
    bool skyToFar = true;
    int frameIndex = 0;
    int frameStride = 1;     // 1 = every frame, 2 = every 2nd frame, 3 = every 3rd frame
    bool useDiskCache = false;
    std::string bakedDir;    // Non-empty => load baked 16-bit matte sequence & bypass AI model completely!
};

struct InferenceOutput {
    cv::Mat matte32f;        // Model-resolution CV_32FC1 in [0..1]
    bool ok = false;
    bool fromCache = false;
    std::string provider;
    std::string modelName;
    std::string error;
};

// Anatomical Face Beauty Mask produced by YuNet + 468-Point MediaPipe FaceMesh:
//   Channel 0 (R): featureKeep  (1.0 on skin, 0.0 STRICTLY on eyes, lids, lashes, eyebrows, lips, nostrils)
//   Channel 1 (G): underEyeMask (1.0 EXCLUSIVELY on left & right infraorbital under-eye bag/dark-circle crescents)
//   Channel 2 (B): faceZone     (1.0 inside detected face oval, 0.0 outside)
struct FaceBeautyMaskOutput {
    cv::Mat maskRgb32f;      // Top-down CV_32FC3 in [0..1] (512px long side)
    int numFaces = 0;
    bool modelsAvailable = false;
    bool ok = false;
    bool fromCache = false;
    std::string provider;
};

// Shared process-wide AI engine + cross-plugin RAM/Disk cache.
// All Kinema OFX plugins share one instance so stacking Mask/DOF/Relight/Haze
// runs AI inference only ONCE per frame!
class KinemaCore {
public:
    static KinemaCore& instance();

    // Default user models directory (auto-detects ~/.local/share/kinema/models, ~/.cache/greycard/models, etc.)
    static std::string defaultModelsDir();

    // Default dedicated folder where baked AI masks & 3D depth maps are stored.
    static std::string defaultBakeDir();

    // Save a single 16-bit zlib-compressed baked matte frame (.kbm) into dir.
    static bool saveBakedFrame(const std::string& dir, int frameIdx, const cv::Mat& matte32f);

    // Write manifest metadata (kinema_bake.txt) marking dir as a valid Kinema baked sequence.
    static bool writeBakeManifest(const std::string& dir, int fStart, int fEnd, int stride,
                                  int frameCount, const std::string& label);

    // Load a baked frame from dir (with RAM LRU caching + automatic stride interpolation / nearest clamping).
    bool loadBakedFrame(const std::string& dir, int frameIdx, cv::Mat& outMatte32f);

    // Safely clear a Kinema-created baked sequence directory (only deletes if kinema_bake.txt marker exists).
    bool clearBakedSequence(const std::string& dir);

    // Resolve .onnx model path from custom file override or models folder scan (depth 2).
    static std::string resolveModelPath(ModelKind kind, const std::string& modelsDir, const std::string& customFile);

    // Launch native Linux folder or .onnx file picker (kdialog with zenity fallback).
    static std::string openLinuxPicker(bool pickDirectory, const std::string& startDir);

    // Launch native Linux open/save file dialog with custom title & filter (kdialog with zenity fallback).
    static std::string openLinuxFileDialog(const std::string& title, const std::string& startPath,
                                           const std::string& kdialogFilter, const std::string& zenityFilter,
                                           bool saveDialog = false);

    // Compute fast perceptual thumbnail hash of a frame (distinguishes clips while staying stable per frame).
    static uint64_t computeFrameHash(const cv::Mat& luma32f);

    // Verify & pre-load model, returning human-readable status.
    bool verifyModel(const InferenceRequest& req, std::string& outStatus);

    // Unload all active ORT sessions (frees VRAM/RAM cleanly).
    void unloadAllSessions();

    // Clear shared RAM cache (and optionally disk cache).
    void clearCache(bool alsoClearDisk = false);

    size_t ramCacheSize() const;

    // Fetch matte from shared cache or run ONNX inference. Thread-safe.
    InferenceOutput getOrInfer(const cv::Mat& rgb32f, const cv::Mat& luma32f, const InferenceRequest& req);

    // Fetch or compute anatomical 468-point Face Beauty masks (YuNet + MediaPipe FaceMesh, ~3-5ms total).
    // Returns modelsAvailable=false gracefully if face models are not installed.
    FaceBeautyMaskOutput getOrInferFaceBeautyMask(const cv::Mat& rgb32f, const cv::Mat& luma32f,
                                                  const std::string& modelsDir, ComputeBackend backend,
                                                  int frameIndex, int frameStride = 1);

    // Motion-adaptive temporal blend using running stabilized EMA gated by actual video luma motion
    // (locks static walls/floors rock-solid while keeping moving subjects 100% ghost-free).
    cv::Mat temporalBlendCached(const InferenceRequest& req, const std::string& modelSig,
                                int frameIdx, const cv::Mat& curMatte32f, float strength,
                                const cv::Mat& videoLuma32f = cv::Mat());

    // Build deterministic cache signature for a request.
    static std::string buildSignature(const InferenceRequest& req, const std::string& resolvedPath);

private:
    KinemaCore() = default;
    ~KinemaCore();

    KinemaCore(const KinemaCore&) = delete;
    KinemaCore& operator=(const KinemaCore&) = delete;

    struct LoadedSession {
        OrtSession* session = nullptr;
        std::string modelPath;
        ComputeBackend requestedBackend = ComputeBackend::AutoBest;
        std::string activeProvider;
        std::string inputName;
        std::vector<std::string> inputNames;
        ONNXTensorElementDataType inputElemType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        std::vector<int64_t> inputDims;
        std::vector<std::string> outputNames;
    };

    bool ensureRuntimeLocked(std::string& outErr);
    void releaseSessionObjLocked(LoadedSession& s);
    LoadedSession* getOrCreateSessionLocked(const std::string& modelPath, ComputeBackend backend, std::string& outErr);

    bool runSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const InferenceRequest& req,
                          cv::Mat& outMatte32f, std::string& outErr);
    bool runRvmSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const InferenceRequest& req,
                             cv::Mat& outMatte32f, std::string& outErr);

    // Recurrent hidden states (r1..r4) for Robust Video Matting (zero-flicker video memory!)
    struct RvmRecurrentState {
        int lastFrameIdx = -999999;
        int w = 0, h = 0;
        cv::Mat prevTinyLuma; // 64x36 scene-cut detector
        std::vector<int64_t> dims[4];
        std::vector<float> rF32[4];
        std::vector<uint16_t> rF16[4];
        bool valid = false;
    };
    std::unordered_map<std::string, RvmRecurrentState> rvmStates_;

    // Shared RAM + optional disk cache helpers
    bool cacheGet(const std::string& sig, int frameIdx, uint64_t frameHash, cv::Mat& outMatte32f, bool useDisk);
    void cachePut(const std::string& sig, int frameIdx, uint64_t frameHash, const cv::Mat& matte32f, bool useDisk);
    static std::string diskCacheDir();
    static std::string diskCacheFile(const std::string& sig, int frameIdx, uint64_t frameHash);

    static std::string expandHome(const std::string& path);
    static std::string pluginBinaryDir();
    static uint16_t floatToHalf(float f);
    static float halfToFloat(uint16_t h);

    // Runtime & sessions lock
    mutable std::mutex ortMutex_;
    void* dawnHandle_ = nullptr;
    void* cudaProvHandle_ = nullptr;
    void* ortHandle_ = nullptr;
    OrtMinApi api_{};
    OrtEnv* env_ = nullptr;
    OrtMemoryInfo* cpuMemInfo_ = nullptr;
    OrtAllocator* defaultAlloc_ = nullptr;
    std::string ortVersion_;
    bool hasCuda_ = false;
    bool hasWebGPU_ = false;

    // Keep up to 4 warm sessions (e.g. Depth + Panoptic + Subject + Fast Depth simultaneously without thrashing)
    std::list<LoadedSession> sessions_;

    // Per-signature temporally locked depth normalization range (stops global depth pumping/flashing!)
    struct DepthRangeState {
        int lastFrameIdx = -999999;
        float emaLo = 0.0f;
        float emaHi = 1.0f;
        bool initialized = false;
        cv::Mat prevTinyLuma; // 64x36 CV_32FC1 for instant scene-cut detection
    };
    mutable std::mutex depthRangeMutex_;
    std::unordered_map<std::string, DepthRangeState> depthRangeStates_;

    // Per-signature running video-motion-gated temporal EMA state (stops static-background flicker!)
    struct TemporalEmaState {
        int lastFrameIdx = -999999;
        cv::Mat prevStabilized; // model-res CV_32FC1
        cv::Mat prevTinyLuma;   // 160x90 CV_32FC1
    };
    mutable std::mutex temporalMutex_;
    std::unordered_map<std::string, TemporalEmaState> temporalStates_;

    // Shared RAM LRU matte cache (key = sig + frameIdx)
    struct CacheEntry {
        std::string key;
        uint64_t frameHash = 0;
        cv::Mat matte8u;
    };
    mutable std::mutex cacheMutex_;
    size_t maxRamEntries_ = 800;
    std::list<CacheEntry> ramLru_;
    std::unordered_map<std::string, std::list<CacheEntry>::iterator> ramMap_;

    // Temporal stabilization & RAM cache for 468-point Face Beauty anatomical masks
    struct TrackedFace {
        cv::Point2f center;
        float eyeDist = 0.0f;
        std::vector<cv::Point2f> pts; // 468 normalized [0..1] points
    };
    struct FaceTrackState {
        int lastFrameIdx = -999999;
        cv::Mat prevTinyLuma; // 64x36 scene-cut detector
        std::vector<TrackedFace> faces;
    };
    struct FaceCacheEntry {
        std::string key;
        uint64_t frameHash = 0;
        int numFaces = 0;
        cv::Mat mask8u3; // CV_8UC3
    };
    mutable std::mutex faceCacheMutex_;
    FaceTrackState faceTrack_;
    std::list<FaceCacheEntry> faceLru_;
    std::unordered_map<std::string, std::list<FaceCacheEntry>::iterator> faceMap_;
};

} // namespace kinema
