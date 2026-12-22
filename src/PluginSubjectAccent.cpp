#include "KinemaBakeHelper.h"
#include "KinemaCore.h"
#include "KinemaGrading.h"
#include "KinemaMatte.h"
#include "KinemaPlugins.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace fs = std::filesystem;

namespace kinema {
namespace {

static HostSuites gSuites;

struct AccentInstanceData {
    std::mutex mtx;
    int      frameIdx = -999999;
    uint64_t frameHash = 0;
    int      w = 0, h = 0;
    std::string sig;
    int      tempQ = -1, snapQ = -1, splitQ = -1, chokeQ = -1, feathQ = -1;
    cv::Mat  subMatte;
};

AccentInstanceData* getAccentInst(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<AccentInstanceData*>(ptr);
}

constexpr const char* kName      = "Kinema Subject Accent";
constexpr const char* kShortName = "KinemaAccent";
constexpr const char* kLongName  = "Kinema AI Subject Accent & Background Separation";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.SubjectAccent";

constexpr const char* kMaskSource     = "maskSource";
constexpr const char* kSubExposure    = "subExposureEV";
constexpr const char* kSubContrast    = "subContrast";
constexpr const char* kSubClarity     = "subClarity";
constexpr const char* kSubTemp        = "subTemp";
constexpr const char* kSubSat         = "subSat";

constexpr const char* kBgExposure     = "bgExposureEV";
constexpr const char* kBgTemp         = "bgTemp";
constexpr const char* kBgTint         = "bgTint";
constexpr const char* kBgSat          = "bgSat";
constexpr const char* kBgContrast     = "bgContrast";
constexpr const char* kBgSoften       = "bgSoftenPx";
constexpr const char* kBgAtmo         = "bgAtmo";
constexpr const char* kBgAtmoColor    = "bgAtmoColor";

constexpr const char* kDepthCutoff    = "depthCutoff";
constexpr const char* kEdgeSnap       = "edgeSnap";
constexpr const char* kChoke          = "edgeChoke";
constexpr const char* kFeather        = "edgeFeather";
constexpr const char* kTemporal       = "temporalSmooth";
constexpr const char* kMasterMix      = "masterMix";
constexpr const char* kViewMode       = "viewMode";

constexpr const char* kModelsDir      = "modelsDir";
constexpr const char* kBrowseDirBtn   = "browseDirBtn";
constexpr const char* kCustomFile     = "customModelFile";
constexpr const char* kBrowseFileBtn  = "browseFileBtn";
constexpr const char* kBackend        = "computeBackend";
constexpr const char* kFrameStride    = "frameStride";
constexpr const char* kUseDiskCache   = "useDiskCache";
constexpr const char* kFlipY          = "flipInputY";
constexpr const char* kStatus         = "statusMsg";
constexpr const char* kRefreshRev     = "refreshRev";

InferenceRequest readReq(OfxParamSetHandle pSet, double time) {
    InferenceRequest r;
    int src = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 2), 0, 2);
    if (src == 0) {
        r.kind = ModelKind::VideoHuman;
    } else if (src == 1) {
        r.kind = ModelKind::Subject;
    } else {
        r.kind = ModelKind::Depth;
        r.depthLongSide = 364;
        r.skyToFar = true;
    }
    r.backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
    r.modelsDir = gSuites.getString(pSet, kModelsDir);
    r.customModelFile = gSuites.getString(pSet, kCustomFile);
    r.frameIndex = static_cast<int>(std::lround(time));
    r.frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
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
        "Accentuate foreground subjects/people while darkening, cooling, desaturating, or softly veiling the background.");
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

    constexpr const char* kGrpSub   = "grpSubject";
    constexpr const char* kGrpBg    = "grpBackground";
    constexpr const char* kGrpMatte = "grpMatte";
    constexpr const char* kGrpAI    = "grpAICache";

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kMaskSource, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Detection");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "AI People (Fast Video)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "AI Subject (BiRefNet)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "AI 3D Depth (Near)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 2);

    gSuites.defineDouble(pSet, kMasterMix, "Mix", "Blend original vs accentuated result", 1.0, 0.0, 1.0, 0.0, 1.0, true);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Final");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Subject Matte");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Split Before / After");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    // Subject
    gSuites.defineGroup(pSet, kGrpSub, "Subject", true, "Subtle lift, clarity & warmth on foreground subject");
    gSuites.defineDouble(pSet, kSubExposure, "Exposure",   "Lift/brighten subject (EV)", 0.12, -2.0, 2.0, -1.5, 1.5, true, kGrpSub);
    gSuites.defineDouble(pSet, kSubContrast, "Contrast",   "Contrast punch on subject", 1.04, 0.5, 1.8, 0.7, 1.5, true, kGrpSub);
    gSuites.defineDouble(pSet, kSubClarity,  "Clarity",    "Subtle micro-contrast detail pop", 0.15, 0.0, 1.0, 0.0, 1.0, true, kGrpSub);
    gSuites.defineDouble(pSet, kSubTemp,     "Warmth",     "Negative = cooler, Positive = warmer skin/subject", 0.05, -1.0, 1.0, -0.8, 0.8, true, kGrpSub);
    gSuites.defineDouble(pSet, kSubSat,      "Saturation", "Color richness on subject", 1.04, 0.0, 2.0, 0.5, 1.6, true, kGrpSub);

    // Background
    gSuites.defineGroup(pSet, kGrpBg, "Background", true, "Darken, cool, desaturate & soften background for natural figure-ground pop");
    gSuites.defineDouble(pSet, kBgExposure,  "Exposure",   "Darken background (EV)", -0.45, -3.0, 2.0, -2.5, 1.0, true, kGrpBg);
    gSuites.defineDouble(pSet, kBgTemp,      "Temp",       "Negative = cooler blue/teal background", -0.20, -1.0, 1.0, -1.0, 1.0, true, kGrpBg);
    gSuites.defineDouble(pSet, kBgTint,      "Tint",       "Negative = green, Positive = magenta", 0.0, -1.0, 1.0, -1.0, 1.0, true, kGrpBg);
    gSuites.defineDouble(pSet, kBgSat,       "Saturation", "Lower saturation makes subject pop", 0.84, 0.0, 2.0, 0.0, 1.5, true, kGrpBg);
    gSuites.defineDouble(pSet, kBgContrast,  "Contrast",   "Soften harsh background contrast", 0.92, 0.4, 1.8, 0.5, 1.4, true, kGrpBg);
    gSuites.defineDouble(pSet, kBgSoften,    "Soften",     "Subtle background softening (px)", 1.0, 0.0, 24.0, 0.0, 16.0, true, kGrpBg);
    gSuites.defineDouble(pSet, kBgAtmo,      "Haze",       "Subtle atmospheric separation veil on background", 0.08, 0.0, 0.70, 0.0, 0.50, true, kGrpBg);
    gSuites.defineRGB(pSet, kBgAtmoColor,    "Haze Tint",  "Tint color for subtle background veil", 0.60, 0.74, 0.90, kGrpBg);

    // Matte tuning
    gSuites.defineGroup(pSet, kGrpMatte, "Matte", false, "Depth split, edge snapping, choke, feather & temporal smoothing");
    gSuites.defineDouble(pSet, kDepthCutoff, "Depth Split", "0 = Near, 1 = Far (used when Detection = AI 3D Depth)", 0.45, 0.05, 0.95, 0.1, 0.9, true, kGrpMatte);
    gSuites.defineDouble(pSet, kEdgeSnap,    "Edge Snap",   "Snap subject edge to crisp video pixels", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpMatte);
    gSuites.defineDouble(pSet, kChoke,       "Choke",       "Shrink (<0) or expand (>0) subject matte (px)", 0.0, -15.0, 15.0, -8.0, 8.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kFeather,     "Feather",     "Soft blend transition between subject & bg (px)", 5.0, 0.0, 30.0, 0.0, 18.0, true, kGrpMatte);
    gSuites.defineDouble(pSet, kTemporal,    "Temporal",    "Video-motion-gated anti-flicker stabilization", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpMatte);

    defineBakeParams(gSuites, pSet, "Subject Mask");

    gSuites.defineGroup(pSet, kGrpAI, "AI & Cache", false, "Model folder, GPU backend, frame stride & cache settings");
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

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kFrameStride, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Frame Stride");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Every Frame");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Every 2nd (2x)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Every 3rd (3x)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gSuites.setParent(p, kGrpAI);

    gSuites.defineBool(pSet, kUseDiskCache, "Disk Cache", "Cache AI mattes to ~/.cache/kinema", 0, kGrpAI);
    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Enabled for bottom-up OpenFX hosts (Lightworks)", 1, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kStatus, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Status");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, defDir.empty() ? "Select Models folder in AI & Cache" : "Ready");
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
        InferenceRequest req = readReq(pSet, time);
        const char* tag = (req.kind == ModelKind::VideoHuman || req.kind == ModelKind::Panoptic) ? "people"
                        : (req.kind == ModelKind::Subject)  ? "subject"
                                                            : "depth";
        if (handleBakeButtonAction(gSuites, inst, pSet, name, time, req,
                                   gSuites.getInt(pSet, kFlipY, time, 1) != 0, tag, kStatus, kRefreshRev)) {
            return kOfxStatOK;
        }
    }

    if (std::strcmp(name, kBrowseDirBtn) == 0) {
        std::string chosen = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!chosen.empty()) {
            gSuites.setString(pSet, kModelsDir, chosen);
            std::string status;
            KinemaCore::instance().verifyModel(readReq(pSet, time), status);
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
            KinemaCore::instance().verifyModel(readReq(pSet, time), status);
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

    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 2);
    const float mixCheck = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
    if ((viewMode == 0 || viewMode == 2) && mixCheck <= 0.001f) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    InferenceRequest req = readReq(pSet, time);
    const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
    const std::string sig = KinemaCore::buildSignature(req, resolved);
    const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
    const float snap  = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
    const float split = static_cast<float>(gSuites.getDouble(pSet, kDepthCutoff, time, 0.45));
    const float choke = static_cast<float>(gSuites.getDouble(pSet, kChoke, time, 0.0));
    const float feath = static_cast<float>(gSuites.getDouble(pSet, kFeather, time, 5.0));

    const int tempQ  = static_cast<int>(std::lround(tempS * 100.0f));
    const int snapQ  = static_cast<int>(std::lround(snap * 100.0f));
    const int splitQ = static_cast<int>(std::lround(split * 200.0f));
    const int chokeQ = static_cast<int>(std::lround(choke * 20.0f));
    const int feathQ = static_cast<int>(std::lround(feath * 20.0f));
    const uint64_t fHash = KinemaCore::computeFrameHash(luma32f);

    auto* aInst = getAccentInst(inst);
    cv::Mat subMatte;
    bool hitMatte = false;
    if (aInst) {
        std::lock_guard<std::mutex> lk(aInst->mtx);
        if (!aInst->subMatte.empty() &&
            aInst->frameIdx == req.frameIndex && aInst->frameHash == fHash &&
            aInst->w == w && aInst->h == h && aInst->sig == sig &&
            aInst->tempQ == tempQ && aInst->snapQ == snapQ &&
            aInst->splitQ == splitQ && aInst->chokeQ == chokeQ && aInst->feathQ == feathQ) {
            subMatte = aInst->subMatte;
            hitMatte = true;
        }
    }

    if (!hitMatte) {
        cv::Mat aiRgb, aiLuma;
        const int aiLong = (req.kind == ModelKind::Subject) ? 1024 : 960;
        downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, aiLong, aiRgb, aiLuma);
        InferenceOutput inf = KinemaCore::instance().getOrInfer(aiRgb, aiLuma, req);
        if (!inf.ok || inf.matte32f.empty()) {
            copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            return kOfxStatOK;
        }
        cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, aiLuma);
        if (req.kind == ModelKind::Depth) stable = simplifyDepthCinemaPlanes(stable);
        cv::Mat refined = refineMatteWithGuide(stable, luma32f, snap);

        MatteShapeParams sp;
        if (req.kind == ModelKind::Depth) {
            sp.nearCut = std::max(0.0f, split - 0.22f);
            sp.farCut  = std::min(1.0f, split + 0.22f);
            sp.invert  = true;
        }
        sp.choke   = choke;
        sp.feather = feath;
        subMatte = shapeMatte(refined, sp);

        if (aInst) {
            std::lock_guard<std::mutex> lk(aInst->mtx);
            aInst->frameIdx = req.frameIndex; aInst->frameHash = fHash;
            aInst->w = w; aInst->h = h; aInst->sig = sig;
            aInst->tempQ = tempQ; aInst->snapQ = snapQ;
            aInst->splitQ = splitQ; aInst->chokeQ = chokeQ; aInst->feathQ = feathQ;
            aInst->subMatte = subMatte;
        }
    }

    cv::Mat outRgb;
    if (viewMode == 1) {
        outRgb.create(h, w, CV_32FC3);
        for (int y = 0; y < h; ++y) {
            const float* m = subMatte.ptr<float>(y);
            cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) o[x] = cv::Vec3f(m[x], m[x], m[x]);
        }
    } else {
        SubjectAccentParams ap;
        ap.subExposureEV = static_cast<float>(gSuites.getDouble(pSet, kSubExposure, time, 0.20));
        ap.subContrast   = static_cast<float>(gSuites.getDouble(pSet, kSubContrast, time, 1.06));
        ap.subClarity    = static_cast<float>(gSuites.getDouble(pSet, kSubClarity, time, 0.20));
        ap.subTemp       = static_cast<float>(gSuites.getDouble(pSet, kSubTemp, time, 0.08));
        ap.subSat        = static_cast<float>(gSuites.getDouble(pSet, kSubSat, time, 1.06));
        ap.bgExposureEV  = static_cast<float>(gSuites.getDouble(pSet, kBgExposure, time, -0.65));
        ap.bgTemp        = static_cast<float>(gSuites.getDouble(pSet, kBgTemp, time, -0.25));
        ap.bgTint        = static_cast<float>(gSuites.getDouble(pSet, kBgTint, time, 0.0));
        ap.bgSat         = static_cast<float>(gSuites.getDouble(pSet, kBgSat, time, 0.78));
        ap.bgContrast    = static_cast<float>(gSuites.getDouble(pSet, kBgContrast, time, 0.88));
        ap.bgSoftenPx    = static_cast<float>(gSuites.getDouble(pSet, kBgSoften, time, 2.0));
        ap.bgAtmosphere  = static_cast<float>(gSuites.getDouble(pSet, kBgAtmo, time, 0.10));
        gSuites.getRGB(pSet, kBgAtmoColor, time, ap.bgAtmoColor[0], ap.bgAtmoColor[1], ap.bgAtmoColor[2]);
        ap.masterMix     = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));

        outRgb = renderSubjectAccent(rgb32f, subMatte, ap);
        if (viewMode == 2) {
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
        auto* d = new AccentInstanceData();
        OfxPropertySetHandle props = nullptr;
        if (gSuites.effect->getPropertySet(eff, &props) == kOfxStatOK && props)
            gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, d);
        else delete d;
        return kOfxStatOK;
    }
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) {
        delete getAccentInst(eff);
        OfxPropertySetHandle props = nullptr;
        if (gSuites.effect->getPropertySet(eff, &props) == kOfxStatOK && props)
            gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, nullptr);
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

OfxPlugin* getSubjectAccentPlugin() { return &gPlugin; }

} // namespace kinema
