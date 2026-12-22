#include "KinemaBakeHelper.h"
#include "KinemaCore.h"
#include "KinemaMatte.h"
#include "KinemaPlugins.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace kinema {
namespace {

static HostSuites gSuites;

constexpr const char* kName       = "Kinema Mask & Depth";
constexpr const char* kShortName  = "KinemaMask";
constexpr const char* kLongName   = "Kinema AI Mask, Subject, Panoptic & 3D Depth";
constexpr const char* kGrouping   = "Kinema";
constexpr const char* kId         = "com.kinema.ofx.MaskDepth";

// Param names
constexpr const char* kMode           = "aiMode";
constexpr const char* kPanopticTarget = "panopticTarget";
constexpr const char* kOutputMode     = "outputMode";
constexpr const char* kModelsDir      = "modelsDir";
constexpr const char* kBrowseDirBtn   = "browseDirBtn";
constexpr const char* kCustomFile     = "customModelFile";
constexpr const char* kBrowseFileBtn  = "browseFileBtn";
constexpr const char* kClearCustomBtn = "clearCustomBtn";
constexpr const char* kBackend        = "computeBackend";
constexpr const char* kDepthQuality   = "depthQuality";
constexpr const char* kFrameStride    = "frameStride";
constexpr const char* kUseDiskCache   = "useDiskCache";
constexpr const char* kVerifyBtn      = "verifyBtn";
constexpr const char* kClearCacheBtn  = "clearCacheBtn";
constexpr const char* kStatus         = "statusMsg";

constexpr const char* kNearCut        = "nearCut";
constexpr const char* kFarCut         = "farCut";
constexpr const char* kGamma          = "matteGamma";
constexpr const char* kEdgeSnap       = "edgeSnap";
constexpr const char* kChoke          = "edgeChoke";
constexpr const char* kFeather        = "edgeFeather";
constexpr const char* kTemporal       = "temporalSmooth";
constexpr const char* kSkyToFar       = "skyToFar";
constexpr const char* kInvert         = "invertMatte";
constexpr const char* kFlipY          = "flipInputY";
constexpr const char* kRefreshRev     = "refreshRev";

InferenceRequest readRequest(OfxParamSetHandle pSet, double time) {
    InferenceRequest r;
    int m = std::clamp(gSuites.getInt(pSet, kMode, time, 1), 0, 3);
    r.kind = static_cast<ModelKind>(m);
    r.panopticTarget = static_cast<PanopticTarget>(std::clamp(gSuites.getInt(pSet, kPanopticTarget, time, 0), 0, 6));
    r.backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
    r.modelsDir = gSuites.getString(pSet, kModelsDir);
    r.customModelFile = gSuites.getString(pSet, kCustomFile);
    int q = gSuites.getInt(pSet, kDepthQuality, time, 0);
    r.depthLongSide = (q == 3) ? 252 : ((q == 0) ? 364 : ((q == 2) ? 644 : 504));
    r.skyToFar = (gSuites.getInt(pSet, kSkyToFar, time, 1) != 0);
    r.frameIndex = static_cast<int>(std::lround(time));
    int sIdx = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2);
    r.frameStride = sIdx + 1;
    r.useDiskCache = (gSuites.getInt(pSet, kUseDiskCache, time, 0) != 0);
    r.bakedDir = gSuites.getString(pSet, bake_params::kBakedClipDir);
    return r;
}

OfxStatus onDescribe(OfxImageEffectHandle eff) {
    OfxPropertySetHandle props = nullptr;
    gSuites.effect->getPropertySet(eff, &props);
    gSuites.prop->propSetString(props, kOfxPropLabel, 0, kName);
    gSuites.prop->propSetString(props, kOfxPropShortLabel, 0, kShortName);
    gSuites.prop->propSetString(props, kOfxPropLongLabel, 0, kLongName);
    gSuites.prop->propSetString(props, kOfxPropPluginDescription, 0,
        "Kinema AI Subject Cutout (BiRefNet), 3D Depth Map (Depth Anything 3), and Panoptic People/Sky/Object "
        "separation with CUDA/WebGPU acceleration, guided edge snapping, and shared cross-plugin cache.");
    gSuites.prop->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, kGrouping);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 1, kOfxBitDepthShort);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthByte);
    gSuites.prop->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsMultiResolution, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    gSuites.prop->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
    return kOfxStatOK;
}

OfxStatus onDescribeInContext(OfxImageEffectHandle eff) {
    OfxPropertySetHandle srcP = nullptr, dstP = nullptr;
    gSuites.effect->clipDefine(eff, kOfxImageEffectSimpleSourceClipName, &srcP);
    gSuites.prop->propSetString(srcP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.prop->propSetInt(srcP, kOfxImageEffectPropSupportsTiles, 0, 0);
    gSuites.prop->propSetInt(srcP, kOfxImageEffectPropTemporalClipAccess, 0, 1);

    gSuites.effect->clipDefine(eff, kOfxImageEffectOutputClipName, &dstP);
    gSuites.prop->propSetString(dstP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.prop->propSetInt(dstP, kOfxImageEffectPropSupportsTiles, 0, 0);

    OfxParamSetHandle pSet = nullptr;
    gSuites.effect->getParamSet(eff, &pSet);
    OfxPropertySetHandle p = nullptr;

    constexpr const char* kGrpMatte = "grpMatte";
    constexpr const char* kGrpAI    = "grpAICache";

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Mode");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Subject (BiRefNet)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "3D Depth (DA2/DA3)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Panoptic (EoMT-S)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Video Human (RVM Fast)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 1);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kPanopticTarget, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Category");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "People");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Sky");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Foreground Objects");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Vehicles");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Animals");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 5, "Foliage & Nature");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 6, "Background Stuff");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kOutputMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Output");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "RGBA Premultiplied");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "RGBA Straight");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "B&W Matte");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Red Overlay");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Pass-Through");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 2);

    // Matte Refinement
    gSuites.defineGroup(pSet, kGrpMatte, "Matte", true, "Cutoff, gamma, edge snapping, choke, feather & temporal smoothing");
    gSuites.defineDouble(pSet, kNearCut,  "Near Cut",  "Values below become black", 0.0, 0.0, 0.98, 0.0, 1.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kFarCut,   "Far Cut",   "Values above become white", 1.0, 0.02, 1.0, 0.0, 1.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kGamma,    "Gamma",     "Midtone falloff curve", 1.0, 0.2, 4.0, 0.25, 3.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kEdgeSnap, "Edge Snap", "Fast guided filter snapping matte edges to full-res video", 0.60, 0.0, 1.0, 0.0, 1.0, false, kGrpMatte);
    gSuites.defineDouble(pSet, kChoke,    "Choke",     "Shrink (<0) or grow (>0) matte in pixels", 0.0, -20.0, 20.0, -10.0, 10.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kFeather,  "Feather",   "Gaussian edge feather in pixels", 0.0, 0.0, 40.0, 0.0, 20.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kTemporal, "Temporal",  "Video-motion-gated anti-flicker stabilization", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpMatte);
    gSuites.defineBool(pSet, kSkyToFar,   "Sky Far",   "Blend detected sky to 1.0 in DA3 Depth mode", 1, kGrpMatte);
    gSuites.defineBool(pSet, kInvert,     "Invert",    "Invert matte black/white", 0, kGrpMatte);

    defineBakeParams(gSuites, pSet, "Mask / Depth");

    // Model Folder, Compute & Cache
    gSuites.defineGroup(pSet, kGrpAI, "AI & Cache", false, "Model folder, GPU backend, depth quality & cache settings");
    const std::string defDir = KinemaCore::defaultModelsDir();
    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kModelsDir, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Models");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, defDir.c_str());
    gSuites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kBrowseDirBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Browse Models...");
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kCustomFile, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Custom Model");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, "");
    gSuites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kBrowseFileBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Browse Model...");
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kClearCustomBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Auto-Detect");
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kBackend, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Acceleration");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "CUDA (NVIDIA)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "WebGPU (Vulkan)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "CPU");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kDepthQuality, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Depth Quality");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Fast (364px)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Balanced (504px)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "High (644px)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Ultra Fast (252px)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kFrameStride, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Frame Stride");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Every Frame");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Every 2nd (2x)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Every 3rd (3x)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gSuites.setParent(p, kGrpAI);

    gSuites.defineBool(pSet, kUseDiskCache, "Disk Cache", "Save compressed 8-bit AI masks to ~/.cache/kinema", 0, kGrpAI);
    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Enabled for bottom-up OpenFX hosts (Lightworks)", 1, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kVerifyBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Verify Model");
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kClearCacheBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Clear Cache");
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kStatus, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Status");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0,
        defDir.empty() ? "Select Models folder in AI & Cache" : "Ready (shared Kinema AI)");
    gSuites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gSuites.prop->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    gSuites.prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeInteger, kRefreshRev, &p);
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gSuites.prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
    gSuites.prop->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gSuites.prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    return kOfxStatOK;
}

OfxStatus onInstanceChanged(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    char* name = nullptr;
    gSuites.prop->propGetString(inArgs, kOfxPropName, 0, &name);
    if (!name) return kOfxStatReplyDefault;

    OfxParamSetHandle pSet = nullptr;
    if (gSuites.effect->getParamSet(inst, &pSet) != kOfxStatOK || !pSet) return kOfxStatReplyDefault;

    double time = 0.0;
    gSuites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    {
        InferenceRequest req = readRequest(pSet, time);
        const char* tag = (req.kind == ModelKind::Subject)    ? "subject"
                        : (req.kind == ModelKind::Depth)      ? "depth"
                        : (req.kind == ModelKind::VideoHuman) ? "human"
                                                              : "panoptic";
        const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
        if (handleBakeButtonAction(gSuites, inst, pSet, name, time, req, flipY, tag, kStatus, kRefreshRev)) {
            return kOfxStatOK;
        }
    }

    if (std::strcmp(name, kBrowseDirBtn) == 0) {
        std::string chosen = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!chosen.empty()) {
            gSuites.setString(pSet, kModelsDir, chosen);
            std::string status;
            KinemaCore::instance().verifyModel(readRequest(pSet, time), status);
            gSuites.setString(pSet, kStatus, status);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }
    if (std::strcmp(name, kBrowseFileBtn) == 0) {
        std::string cur = gSuites.getString(pSet, kCustomFile);
        std::string start = !cur.empty() ? fs::path(cur).parent_path().string() : gSuites.getString(pSet, kModelsDir);
        std::string chosen = KinemaCore::openLinuxPicker(false, start);
        if (!chosen.empty()) {
            gSuites.setString(pSet, kCustomFile, chosen);
            std::string status;
            KinemaCore::instance().verifyModel(readRequest(pSet, time), status);
            gSuites.setString(pSet, kStatus, status);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }
    if (std::strcmp(name, kClearCustomBtn) == 0) {
        gSuites.setString(pSet, kCustomFile, "");
        std::string status;
        KinemaCore::instance().verifyModel(readRequest(pSet, time), status);
        gSuites.setString(pSet, kStatus, status);
        gSuites.bumpInt(pSet, kRefreshRev);
        return kOfxStatOK;
    }
    if (std::strcmp(name, kVerifyBtn) == 0) {
        KinemaCore::instance().unloadAllSessions();
        std::string status;
        KinemaCore::instance().verifyModel(readRequest(pSet, time), status);
        gSuites.setString(pSet, kStatus, status);
        gSuites.bumpInt(pSet, kRefreshRev);
        return kOfxStatOK;
    }
    if (std::strcmp(name, kClearCacheBtn) == 0) {
        KinemaCore::instance().clearCache(true);
        gSuites.setString(pSet, kStatus, "Shared Kinema cache cleared");
        gSuites.bumpInt(pSet, kRefreshRev);
        return kOfxStatOK;
    }
    if (std::strcmp(name, kMode) == 0 || std::strcmp(name, kPanopticTarget) == 0 ||
        std::strcmp(name, kModelsDir) == 0 || std::strcmp(name, kCustomFile) == 0 ||
        std::strcmp(name, kBackend) == 0 || std::strcmp(name, kDepthQuality) == 0) {
        InferenceRequest r = readRequest(pSet, time);
        std::string resolved = KinemaCore::resolveModelPath(r.kind, r.modelsDir, r.customModelFile);
        gSuites.setString(pSet, kStatus,
            resolved.empty() ? "No matching .onnx model - click Browse"
                             : ("Selected: " + fs::path(resolved).filename().string()));
        return kOfxStatOK;
    }
    return kOfxStatReplyDefault;
}

OfxStatus onRender(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    double time = 0.0;
    gSuites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    OfxParamSetHandle pSet = nullptr;
    if (gSuites.effect->getParamSet(inst, &pSet) != kOfxStatOK || !pSet) return kOfxStatFailed;

    OfxImageClipHandle srcClip = nullptr, dstClip = nullptr;
    gSuites.effect->clipGetHandle(inst, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr);
    gSuites.effect->clipGetHandle(inst, kOfxImageEffectOutputClipName, &dstClip, nullptr);
    if (!srcClip || !dstClip) return kOfxStatFailed;

    OfxPropertySetHandle srcImg = nullptr, dstImg = nullptr;
    if (gSuites.effect->clipGetImage(srcClip, time, nullptr, &srcImg) != kOfxStatOK || !srcImg) return kOfxStatFailed;
    if (gSuites.effect->clipGetImage(dstClip, time, nullptr, &dstImg) != kOfxStatOK || !dstImg) {
        gSuites.effect->clipReleaseImage(srcImg);
        return kOfxStatFailed;
    }

    void *srcPtr = nullptr, *dstPtr = nullptr;
    int srcRB = 0, dstRB = 0;
    int sB[4] = {0}, dB[4] = {0};
    char* depthStr = nullptr;
    gSuites.prop->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
    gSuites.prop->propGetInt(srcImg, kOfxImagePropRowBytes, 0, &srcRB);
    gSuites.prop->propGetIntN(srcImg, kOfxImagePropBounds, 4, sB);
    gSuites.prop->propGetString(srcImg, kOfxImageEffectPropPixelDepth, 0, &depthStr);
    gSuites.prop->propGetPointer(dstImg, kOfxImagePropData, 0, &dstPtr);
    gSuites.prop->propGetInt(dstImg, kOfxImagePropRowBytes, 0, &dstRB);
    gSuites.prop->propGetIntN(dstImg, kOfxImagePropBounds, 4, dB);

    const PixelDepth pd = parsePixelDepth(depthStr);
    const int w = std::min(sB[2] - sB[0], dB[2] - dB[0]);
    const int h = std::min(sB[3] - sB[1], dB[3] - dB[1]);

    if (!srcPtr || !dstPtr || w <= 0 || h <= 0 || pd == PixelDepth::Unknown) {
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatFailed;
    }

    const int outMode = std::clamp(gSuites.getInt(pSet, kOutputMode, time, 2), 0, 4);
    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);

    if (outMode == 4) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    InferenceRequest req = readRequest(pSet, time);
    InferenceOutput inf = KinemaCore::instance().getOrInfer(rgb32f, luma32f, req);

    if (!inf.ok || inf.matte32f.empty()) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
    const std::string sig = KinemaCore::buildSignature(req, resolved);
    const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
    cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, luma32f);

    const float snap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.60));
    cv::Mat refined = refineMatteWithGuide(stable, luma32f, snap);

    MatteShapeParams sp;
    sp.nearCut = static_cast<float>(gSuites.getDouble(pSet, kNearCut, time, 0.0));
    sp.farCut  = static_cast<float>(gSuites.getDouble(pSet, kFarCut, time, 1.0));
    sp.gamma   = static_cast<float>(gSuites.getDouble(pSet, kGamma, time, 1.0));
    sp.choke   = static_cast<float>(gSuites.getDouble(pSet, kChoke, time, 0.0));
    sp.feather = static_cast<float>(gSuites.getDouble(pSet, kFeather, time, 0.0));
    sp.invert  = (gSuites.getInt(pSet, kInvert, time, 0) != 0);

    cv::Mat finalMatte = shapeMatte(refined, sp);

    cv::Mat outRgb(h, w, CV_32FC3);
    cv::Mat outAlp(h, w, CV_32FC1);
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3f* sRow = rgb32f.ptr<cv::Vec3f>(y);
            const float* aRow = alpha32f.ptr<float>(y);
            const float* mRow = finalMatte.ptr<float>(y);
            cv::Vec3f* dRow = outRgb.ptr<cv::Vec3f>(y);
            float* daRow = outAlp.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                float m = mRow[x];
                if (outMode == 0) {
                    dRow[x] = sRow[x] * m;
                    daRow[x] = aRow[x] * m;
                } else if (outMode == 1) {
                    dRow[x] = sRow[x];
                    daRow[x] = aRow[x] * m;
                } else if (outMode == 2) {
                    dRow[x] = cv::Vec3f(m, m, m);
                    daRow[x] = 1.0f;
                } else {
                    float t = m * 0.55f;
                    dRow[x] = sRow[x] * (1.0f - t) + cv::Vec3f(1.0f, 0.12f, 0.12f) * t;
                    daRow[x] = aRow[x];
                }
            }
        }
    });

    floatFramesToOfx(outRgb, outAlp, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h, flipY);
    gSuites.effect->clipReleaseImage(srcImg);
    gSuites.effect->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

OfxStatus pluginMain(const char* action, const void* handle,
                     OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    if (!action) return kOfxStatReplyDefault;
    auto eff = reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
    if (std::strcmp(action, kOfxActionLoad) == 0)
        return gSuites.fetchFrom(gSuites.host) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDescribe) == 0) return onDescribe(eff);
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return onDescribeInContext(eff);
    if (std::strcmp(action, kOfxActionCreateInstance) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxImageEffectActionGetFramesNeeded) == 0)
        return handleGetFramesNeededSingle(gSuites, inArgs, outArgs);
    if (std::strcmp(action, kOfxActionInstanceChanged) == 0) return onInstanceChanged(eff, inArgs);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return onRender(eff, inArgs);
    return kOfxStatReplyDefault;
}

void setHost(OfxHost* h) { gSuites.host = h; }

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi, 1, kId, 1, 0, setHost, pluginMain
};

} // namespace

OfxPlugin* getMaskDepthPlugin() { return &gPlugin; }

} // namespace kinema
