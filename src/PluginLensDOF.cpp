#include "KinemaBakeHelper.h"
#include "KinemaCore.h"
#include "KinemaMatte.h"
#include "KinemaOptics.h"
#include "KinemaPlugins.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace fs = std::filesystem;

namespace kinema {
namespace {

static HostSuites gSuites;

struct DofInstanceData {
    std::mutex mtx;
    int lastFrame = -999999;
    float smoothedFocus = 0.35f;
    bool hasFocus = false;

    // Instant refined depth cache (0ms Guided Filter + Temporal Blend on Focus/Aperture slider drags!)
    int      depthFrameIdx = -999999;
    uint64_t depthFrameHash = 0;
    int      depthW = 0, depthH = 0;
    std::string depthSig;
    int      depthTempQ = -1, depthSnapQ = -1, depthMaskMode = -1;
    cv::Mat  cachedDepthMap;
};

DofInstanceData* getDofInst(OfxImageEffectHandle eff) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(eff, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<DofInstanceData*>(ptr);
}

constexpr const char* kName       = "Kinema Lens DOF";
constexpr const char* kShortName  = "KinemaDOF";
constexpr const char* kLongName   = "Kinema AI Depth Optical Bokeh & Rack Focus";
constexpr const char* kGrouping   = "Kinema";
constexpr const char* kId         = "com.kinema.ofx.LensDOF";

// Param names
constexpr const char* kMaskSource      = "maskSource";
constexpr const char* kFocusMode       = "focusMode";
constexpr const char* kFocusPoint      = "focusPoint";
constexpr const char* kFocusSmooth     = "focusSmooth";
constexpr const char* kFocusDistance   = "focusDistance";
constexpr const char* kFocusRange      = "focusRange";
constexpr const char* kMaxBlur         = "maxBlurPx";
constexpr const char* kNearBlur        = "nearBlurScale";
constexpr const char* kFarBlur         = "farBlurScale";
constexpr const char* kBokehHighlights = "bokehHighlights";
constexpr const char* kBokehThresh     = "bokehThresh";
constexpr const char* kAnamorphic      = "anamorphicSqueeze";
constexpr const char* kBokehQuality    = "bokehQuality";
constexpr const char* kViewMode        = "viewMode";

constexpr const char* kModelsDir       = "modelsDir";
constexpr const char* kBrowseDirBtn    = "browseDirBtn";
constexpr const char* kCustomFile      = "customModelFile";
constexpr const char* kBrowseFileBtn   = "browseFileBtn";
constexpr const char* kBackend         = "computeBackend";
constexpr const char* kDepthQuality    = "depthQuality";
constexpr const char* kFrameStride     = "frameStride";
constexpr const char* kUseDiskCache    = "useDiskCache";
constexpr const char* kEdgeSnap        = "edgeSnap";
constexpr const char* kTemporal        = "temporalSmooth";
constexpr const char* kSkyToFar        = "skyToFar";
constexpr const char* kFlipY           = "flipInputY";
constexpr const char* kStatus          = "statusMsg";
constexpr const char* kRefreshRev      = "refreshRev";

InferenceRequest readDepthRequest(OfxParamSetHandle pSet, double time) {
    InferenceRequest r;
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 3);
    if (maskMode == 2) {
        r.kind = ModelKind::VideoHuman;
    } else if (maskMode == 3) {
        r.kind = ModelKind::Subject;
    } else {
        r.kind = ModelKind::Depth;
    }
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
        "Physically-inspired optical depth-of-field bokeh and rack-focus driven by AI 3D Depth (Depth Anything 3). "
        "Shares cached depth maps automatically with other Kinema effects.");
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

    constexpr const char* kGrpOptics = "grpBokehOptics";
    constexpr const char* kGrpAI     = "grpAICache";

    // --- Core Focus Controls ---
    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kMaskSource, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Mask / Depth");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "Cinema Planes (low-flicker 3D depth), Full 3D Depth, fast AI People portrait bokeh, or AI Subject cutout");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "3D Depth (Cinema Planes)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "3D Depth (Full)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "AI People (Fast Video)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "AI Subject (BiRefNet)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kFocusMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Focus Mode");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Manual Distance (Rack)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Focus Point (Auto-Lock)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineDouble(pSet, kFocusDistance, "Focus Distance",
                         "0 = Near, 1 = Far. Keyframe for cinematic rack-focus pulls", 0.30, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kFocusRange, "DOF Width",
                         "Width of the razor-sharp in-focus plane", 0.15, 0.01, 0.70, 0.01, 0.50, true);
    gSuites.defineDouble(pSet, kMaxBlur, "Aperture",
                         "Maximum optical bokeh disc radius in pixels", 16.0, 0.0, 48.0, 0.0, 36.0, true);

    gSuites.param->paramDefine(pSet, kOfxParamTypeDouble2D, kFocusPoint, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Focus Point");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "Target X/Y point used in Focus Point (Auto-Lock) mode");
    gSuites.prop->propSetString(p, kOfxParamPropDoubleType, 0, kOfxParamDoubleTypeXYAbsolute);
    gSuites.prop->propSetString(p, kOfxParamPropDefaultCoordinateSystem, 0, kOfxParamCoordinatesNormalised);
    gSuites.prop->propSetDouble(p, kOfxParamPropDefault, 0, 0.5);
    gSuites.prop->propSetDouble(p, kOfxParamPropDefault, 1, 0.5);
    gSuites.prop->propSetInt(p, kOfxParamPropAnimates, 0, 1);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kBokehQuality, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Quality");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Fast (16 taps)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Cinema (28 taps)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 1);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Final DOF");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Focus Plane (Green)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "3D Depth Map");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "CoC Blur Map");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Split Before / After");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    // --- Bokeh Optics Tuning ---
    gSuites.defineGroup(pSet, kGrpOptics, "Bokeh Optics", false, "Near/far blur balance, specular bloom, anamorphic squeeze & anti-hunt");
    gSuites.defineDouble(pSet, kNearBlur,        "Near Blur",   "Strength of near/foreground out-of-focus blur", 1.0, 0.0, 2.0, 0.0, 2.0, true, kGrpOptics);
    gSuites.defineDouble(pSet, kFarBlur,         "Far Blur",    "Strength of far/background out-of-focus blur", 1.0, 0.0, 2.0, 0.0, 2.0, true, kGrpOptics);
    gSuites.defineDouble(pSet, kBokehHighlights, "Specular",    "Boosts bright specular highlights into glowing cinema bokeh discs", 0.65, 0.0, 2.0, 0.0, 1.5, false, kGrpOptics);
    gSuites.defineDouble(pSet, kBokehThresh,     "Threshold",   "Luminance threshold above which highlights bloom into bokeh balls", 0.72, 0.40, 0.98, 0.40, 0.98, false, kGrpOptics);
    gSuites.defineDouble(pSet, kAnamorphic,      "Anamorphic",  "1.0 = spherical; 0.55-0.75 = vertical anamorphic oval bokeh", 1.0, 0.45, 1.5, 0.5, 1.25, false, kGrpOptics);
    gSuites.defineDouble(pSet, kFocusSmooth,     "Anti-Hunt",   "Damps frame-to-frame depth jitter in Focus Point mode", 0.80, 0.0, 0.98, 0.0, 0.95, false, kGrpOptics);

    defineBakeParams(gSuites, pSet, "3D Depth");

    // --- Shared AI Depth Model & Cache ---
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

    gSuites.defineBool(pSet, kUseDiskCache, "Disk Cache", "Persist compressed depth maps to ~/.cache/kinema", 0, kGrpAI);
    gSuites.defineDouble(pSet, kEdgeSnap, "Edge Snap", "Snap depth boundaries to crisp video edges", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpAI);
    gSuites.defineDouble(pSet, kTemporal, "Temporal", "Video-motion-gated anti-flicker stabilization", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpAI);
    gSuites.defineBool(pSet, kSkyToFar, "Sky Far", "Keep sky at infinity depth", 1, kGrpAI);
    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Enabled for bottom-up OpenFX hosts (Lightworks)", 1, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kStatus, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Status");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0,
        defDir.empty() ? "Click Browse Models Folder..." : "Ready (shares Depth cache with Kinema)");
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

    if (handleBakeButtonAction(gSuites, inst, pSet, name, time, readDepthRequest(pSet, time),
                               gSuites.getInt(pSet, kFlipY, time, 1) != 0, "depth", kStatus, kRefreshRev)) {
        return kOfxStatOK;
    }

    if (std::strcmp(name, kBrowseDirBtn) == 0) {
        std::string chosen = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!chosen.empty()) {
            gSuites.setString(pSet, kModelsDir, chosen);
            std::string status;
            KinemaCore::instance().verifyModel(readDepthRequest(pSet, time), status);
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
            KinemaCore::instance().verifyModel(readDepthRequest(pSet, time), status);
            gSuites.setString(pSet, kStatus, status);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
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

    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 4);
    const float maxBlurPx = static_cast<float>(gSuites.getDouble(pSet, kMaxBlur, time, 16.0));
    if ((viewMode == 0 || viewMode == 4) && maxBlurPx <= 0.25f) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 3);
    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    InferenceRequest req = readDepthRequest(pSet, time);
    const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
    const std::string sig = KinemaCore::buildSignature(req, resolved);
    const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
    const float snap  = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
    const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
    const int snapQ = static_cast<int>(std::lround(snap * 100.0f));
    const uint64_t fHash = KinemaCore::computeFrameHash(luma32f);

    DofInstanceData* dInst = getDofInst(inst);
    cv::Mat depthMap;
    bool hitDepth = false;
    if (dInst) {
        std::lock_guard<std::mutex> lk(dInst->mtx);
        if (!dInst->cachedDepthMap.empty() &&
            dInst->depthFrameIdx == req.frameIndex && dInst->depthFrameHash == fHash &&
            dInst->depthW == w && dInst->depthH == h && dInst->depthSig == sig &&
            dInst->depthTempQ == tempQ && dInst->depthSnapQ == snapQ &&
            dInst->depthMaskMode == maskMode) {
            depthMap = dInst->cachedDepthMap;
            hitDepth = true;
        }
    }
    if (!hitDepth) {
        cv::Mat aiRgb, aiLuma;
        const int aiLong = (maskMode == 3) ? 1024 : 960;
        downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, aiLong, aiRgb, aiLuma);
        InferenceOutput inf = KinemaCore::instance().getOrInfer(aiRgb, aiLuma, req);
        if (!inf.ok || inf.matte32f.empty()) {
            copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            return kOfxStatOK;
        }
        cv::Mat stableDepth = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, aiLuma);
        if (maskMode == 0) {
            stableDepth = simplifyDepthCinemaPlanes(stableDepth);
        } else if (maskMode == 2 || maskMode == 3) {
            // Portrait Cutout Bokeh: subject = 0.0 (razor-sharp foreground), background = 1.0 (creamy bokeh)
            stableDepth = 1.0f - stableDepth;
        }
        depthMap = refineMatteWithGuide(stableDepth, luma32f, snap);
        if (dInst) {
            std::lock_guard<std::mutex> lk(dInst->mtx);
            dInst->depthFrameIdx = req.frameIndex;
            dInst->depthFrameHash = fHash;
            dInst->depthW = w; dInst->depthH = h;
            dInst->depthSig = sig;
            dInst->depthTempQ = tempQ; dInst->depthSnapQ = snapQ;
            dInst->depthMaskMode = maskMode;
            dInst->cachedDepthMap = depthMap;
        }
    }

    LensDofParams dp;
    const int focusMode = gSuites.getInt(pSet, kFocusMode, time, 0);
    float reticleX = 0.5f, reticleY = 0.5f;
    if (maskMode == 2 || maskMode == 3) {
        // AI People / Subject cutout mode: lock focal plane cleanly to foreground subject (0.0)
        dp.focusDepth = 0.05f;
    } else if (focusMode == 1) {
        double fx = 0.5, fy = 0.5;
        gSuites.getDouble2D(pSet, kFocusPoint, time, fx, fy);
        if (fx > 1.5 || fy > 1.5) {
            fx /= std::max(1, w);
            fy /= std::max(1, h);
        }
        fx = std::clamp(fx, 0.0, 1.0);
        fy = std::clamp(fy, 0.0, 1.0);
        reticleX = static_cast<float>(fx);
        reticleY = flipY ? static_cast<float>(1.0 - fy) : static_cast<float>(fy);

        float rawFocus = sampleFocusDepthAtPoint(depthMap, reticleX, reticleY, 0.04f);
        float focusSmooth = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kFocusSmooth, time, 0.80), 0.0, 0.98));

        DofInstanceData* dInst = getDofInst(inst);
        if (dInst && focusSmooth > 0.01f) {
            std::lock_guard<std::mutex> lk(dInst->mtx);
            const int fIdx = req.frameIndex;
            if (!dInst->hasFocus || std::abs(fIdx - dInst->lastFrame) > 8) {
                dInst->smoothedFocus = rawFocus;
                dInst->hasFocus = true;
            } else if (fIdx != dInst->lastFrame) {
                // Reject abrupt 1-frame focus hunting spikes via velocity clamp + EMA damping
                float diff = rawFocus - dInst->smoothedFocus;
                float maxStep = 0.04f + (1.0f - focusSmooth) * 0.25f;
                diff = std::max(-maxStep, std::min(maxStep, diff));
                dInst->smoothedFocus += diff * (1.0f - focusSmooth * 0.82f);
            }
            dInst->lastFrame = fIdx;
            dp.focusDepth = dInst->smoothedFocus;
        } else {
            dp.focusDepth = rawFocus;
        }
    } else {
        dp.focusDepth = static_cast<float>(gSuites.getDouble(pSet, kFocusDistance, time, 0.30));
    }

    dp.focusRange      = static_cast<float>(gSuites.getDouble(pSet, kFocusRange, time, 0.15));
    dp.maxBlurPx       = maxBlurPx;
    dp.nearBlurScale   = static_cast<float>(gSuites.getDouble(pSet, kNearBlur, time, 1.0));
    dp.farBlurScale    = static_cast<float>(gSuites.getDouble(pSet, kFarBlur, time, 1.0));
    dp.highlightBoost  = static_cast<float>(gSuites.getDouble(pSet, kBokehHighlights, time, 0.65));
    dp.highlightThresh = static_cast<float>(gSuites.getDouble(pSet, kBokehThresh, time, 0.72));
    dp.aspectRatio     = static_cast<float>(gSuites.getDouble(pSet, kAnamorphic, time, 1.0));
    const int bokehQual = gSuites.getInt(pSet, kBokehQuality, time, 1);
    dp.sampleCount     = (bokehQual == 0) ? 16 : 24;
    const bool fastHalfRes = true;

    cv::Mat outRgb;

    if (viewMode == 2) {
        // 3D Depth Map
        outRgb.create(h, w, CV_32FC3);
        for (int y = 0; y < h; ++y) {
            const float* d = depthMap.ptr<float>(y);
            cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) o[x] = cv::Vec3f(d[x], d[x], d[x]);
        }
    } else if (viewMode == 1 || viewMode == 3) {
        cv::Mat coc = computeSignedCoC(depthMap, dp);
        outRgb.create(h, w, CV_32FC3);
        const float invMax = 1.0f / std::max(1.0f, dp.maxBlurPx);
        for (int y = 0; y < h; ++y) {
            const cv::Vec3f* s = rgb32f.ptr<cv::Vec3f>(y);
            const float* c = coc.ptr<float>(y);
            cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) {
                float cvVal = c[x];
                if (viewMode == 1) {
                    // Green = sharp in-focus zone
                    float sharp = std::max(0.0f, 1.0f - std::abs(cvVal) / 2.5f);
                    float t = sharp * 0.50f;
                    o[x] = s[x] * (1.0f - t) + cv::Vec3f(0.15f, 0.95f, 0.30f) * t;
                } else {
                    // Blue = near foreground blur, Red = far background blur, Black = in focus
                    float mag = std::min(1.0f, std::abs(cvVal) * invMax);
                    o[x] = (cvVal < 0.0f) ? cv::Vec3f(0.05f, 0.35f * mag, mag) : cv::Vec3f(mag, 0.25f * mag, 0.05f);
                }
            }
        }
        // Draw focus reticle in Focus Plane Overlay when using Focus Point mode
        if (viewMode == 1 && focusMode == 1) {
            int cx = static_cast<int>(std::lround(reticleX * (w - 1)));
            int cy = static_cast<int>(std::lround(reticleY * (h - 1)));
            int rr = std::max(10, static_cast<int>(std::lround(std::min(w, h) * 0.04f)));
            cv::circle(outRgb, cv::Point(cx, cy), rr, cv::Scalar(1.0f, 0.95f, 0.20f), 2, cv::LINE_AA);
            cv::line(outRgb, cv::Point(cx - rr - 6, cy), cv::Point(cx + rr + 6, cy), cv::Scalar(1.0f, 0.95f, 0.20f), 1, cv::LINE_AA);
            cv::line(outRgb, cv::Point(cx, cy - rr - 6), cv::Point(cx, cy + rr + 6), cv::Scalar(1.0f, 0.95f, 0.20f), 1, cv::LINE_AA);
        }
    } else {
        outRgb = renderOpticalDOF(rgb32f, depthMap, dp, fastHalfRes);
        if (viewMode == 4) {
            // Split Before (left) / After (right)
            const int midX = w / 2;
            for (int y = 0; y < h; ++y) {
                const cv::Vec3f* s = rgb32f.ptr<cv::Vec3f>(y);
                cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
                for (int x = 0; x < midX; ++x) o[x] = s[x];
                if (midX < w) o[midX] = cv::Vec3f(0.95f, 0.95f, 0.95f);
            }
        }
    }

    floatFramesToOfx(outRgb, alpha32f, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h, flipY);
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
    if (std::strcmp(action, kOfxActionCreateInstance) == 0) {
        OfxPropertySetHandle props = nullptr;
        gSuites.effect->getPropertySet(eff, &props);
        gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, new DofInstanceData());
        return kOfxStatOK;
    }
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) {
        delete getDofInst(eff);
        return kOfxStatOK;
    }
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

OfxPlugin* getLensDofPlugin() { return &gPlugin; }

} // namespace kinema
