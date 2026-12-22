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

struct RelightInstanceData {
    std::mutex mtx;
    int      frameIdx = -999999;
    uint64_t frameHash = 0;
    int      w = 0, h = 0;
    std::string sig;
    int      tempQ = -1, snapQ = -1, maskMode = -1;
    cv::Mat  depthMap;

    int      normStrQ = -1, normSmoothQ = -1;
    cv::Mat  normals;
};

RelightInstanceData* getRelightInst(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<RelightInstanceData*>(ptr);
}

constexpr const char* kName      = "Kinema 3D Relight";
constexpr const char* kShortName = "KinemaRelight";
constexpr const char* kLongName  = "Kinema AI Depth 3D Surface Relighting";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.Relight3D";

constexpr const char* kMaskSource    = "maskSource";
constexpr const char* kLightType     = "lightType";
constexpr const char* kAzimuth       = "lightAzimuth";
constexpr const char* kElevation     = "lightElevation";
constexpr const char* kLightPos      = "lightPos2D";
constexpr const char* kLightZ        = "lightDepthZ";
constexpr const char* kPointFalloff  = "pointFalloff";
constexpr const char* kIntensity     = "lightIntensity";
constexpr const char* kLightColor    = "lightColor";
constexpr const char* kWrapSoft      = "wrapSoftness";
constexpr const char* kSpecular      = "specularSheen";
constexpr const char* kShadowDarken  = "shadowDarken";
constexpr const char* kNormalStr     = "normalStrength";
constexpr const char* kNormalSmooth  = "normalSmoothPx";
constexpr const char* kMasterMix     = "masterMix";
constexpr const char* kViewMode      = "viewMode";

constexpr const char* kModelsDir     = "modelsDir";
constexpr const char* kBrowseDirBtn  = "browseDirBtn";
constexpr const char* kCustomFile    = "customModelFile";
constexpr const char* kBrowseFileBtn = "browseFileBtn";
constexpr const char* kBackend       = "computeBackend";
constexpr const char* kDepthQuality  = "depthQuality";
constexpr const char* kFrameStride   = "frameStride";
constexpr const char* kUseDiskCache  = "useDiskCache";
constexpr const char* kEdgeSnap      = "edgeSnap";
constexpr const char* kTemporal      = "temporalSmooth";
constexpr const char* kFlipY         = "flipInputY";
constexpr const char* kStatus        = "statusMsg";
constexpr const char* kRefreshRev    = "refreshRev";

InferenceRequest readDepthReq(OfxParamSetHandle pSet, double time) {
    InferenceRequest r;
    r.kind = ModelKind::Depth;
    r.backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
    r.modelsDir = gSuites.getString(pSet, kModelsDir);
    r.customModelFile = gSuites.getString(pSet, kCustomFile);
    int q = gSuites.getInt(pSet, kDepthQuality, time, 0);
    r.depthLongSide = (q == 3) ? 252 : ((q == 0) ? 364 : ((q == 2) ? 644 : 504));
    r.skyToFar = true;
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
        "Virtual 3D cinema relighting using surface normals estimated from AI 3D Depth (Directional, 3D Point, and Rim Wrap).");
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

    constexpr const char* kGrpPoint   = "grpPointLight";
    constexpr const char* kGrpNormals = "grpNormals";
    constexpr const char* kGrpAI      = "grpAICache";

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kMaskSource, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Depth Mode");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "Cinema Planes suppresses background depth jitter for calmer 3D normals");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "3D Depth (Cinema Planes)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "3D Depth (Full)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kLightType, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Light Type");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Directional (Key)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "3D Point Light");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Rim / Backlight");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineDouble(pSet, kAzimuth,      "Azimuth",   "Horizontal light angle (-180..180 deg)", -45.0, -180.0, 180.0, -180.0, 180.0, true);
    gSuites.defineDouble(pSet, kElevation,    "Elevation", "Vertical light angle (-85..85 deg)", 30.0, -85.0, 85.0, -85.0, 85.0, true);
    gSuites.defineDouble(pSet, kIntensity,    "Intensity", "Strength of added 3D illumination", 0.85, 0.0, 3.0, 0.0, 2.0, true);
    gSuites.defineRGB(pSet, kLightColor,      "Color",     "Color temperature of virtual light", 1.0, 0.93, 0.82);
    gSuites.defineDouble(pSet, kWrapSoft,     "Wrap",      "Higher wraps light softly around faces like a softbox", 0.55, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kSpecular,     "Specular",  "Subtle glossy highlight reflection", 0.18, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kShadowDarken, "Shadow",    "Deepen unlit side for sculpted contrast", 0.35, 0.0, 0.90, 0.0, 0.85, true);
    gSuites.defineDouble(pSet, kMasterMix,    "Mix",       "Blend original vs relit", 1.0, 0.0, 1.0, 0.0, 1.0, true);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Final Relit");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Light Only");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "3D Normals");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "3D Depth Map");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Split Before / After");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineGroup(pSet, kGrpPoint, "3D Point Position", false, "3D X/Y/Z coordinates & falloff (used in 3D Point Light mode)");
    gSuites.param->paramDefine(pSet, kOfxParamTypeDouble2D, kLightPos, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Point X / Y");
    gSuites.prop->propSetString(p, kOfxParamPropDoubleType, 0, kOfxParamDoubleTypeXYAbsolute);
    gSuites.prop->propSetString(p, kOfxParamPropDefaultCoordinateSystem, 0, kOfxParamCoordinatesNormalised);
    gSuites.prop->propSetDouble(p, kOfxParamPropDefault, 0, 0.25);
    gSuites.prop->propSetDouble(p, kOfxParamPropDefault, 1, 0.75);
    gSuites.prop->propSetInt(p, kOfxParamPropAnimates, 0, 1);
    gSuites.setParent(p, kGrpPoint);

    gSuites.defineDouble(pSet, kLightZ,       "Depth Z", "0 = near camera, 1 = far background", 0.20, -0.30, 1.20, 0.0, 1.0, true, kGrpPoint);
    gSuites.defineDouble(pSet, kPointFalloff, "Falloff", "Distance attenuation for Point Light", 1.5, 0.2, 5.0, 0.2, 4.0, true, kGrpPoint);

    gSuites.defineGroup(pSet, kGrpNormals, "Surface Normals", false, "Depth relief steepness & normal smoothing");
    gSuites.defineDouble(pSet, kNormalStr,    "3D Relief",  "Depth gradient steepness", 2.2, 0.3, 6.0, 0.5, 4.5, false, kGrpNormals);
    gSuites.defineDouble(pSet, kNormalSmooth, "Smoothness", "Smooth depth before computing normals (px)", 4.0, 0.0, 16.0, 0.0, 12.0, false, kGrpNormals);

    defineBakeParams(gSuites, pSet, "3D Depth");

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

    gSuites.defineBool(pSet, kUseDiskCache, "Disk Cache", "Cache depth maps to ~/.cache/kinema", 0, kGrpAI);
    gSuites.defineDouble(pSet, kEdgeSnap, "Edge Snap", "Snap depth to video edges", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpAI);
    gSuites.defineDouble(pSet, kTemporal, "Temporal", "Video-motion-gated anti-flicker stabilization", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpAI);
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

    if (handleBakeButtonAction(gSuites, inst, pSet, name, time, readDepthReq(pSet, time),
                               gSuites.getInt(pSet, kFlipY, time, 1) != 0, "depth", kStatus, kRefreshRev)) {
        return kOfxStatOK;
    }

    if (std::strcmp(name, kBrowseDirBtn) == 0) {
        std::string chosen = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!chosen.empty()) {
            gSuites.setString(pSet, kModelsDir, chosen);
            std::string status;
            KinemaCore::instance().verifyModel(readDepthReq(pSet, time), status);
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
            KinemaCore::instance().verifyModel(readDepthReq(pSet, time), status);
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
    const float mixCheck = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
    const float intCheck = static_cast<float>(gSuites.getDouble(pSet, kIntensity, time, 0.85));
    const float shdCheck = static_cast<float>(gSuites.getDouble(pSet, kShadowDarken, time, 0.35));
    if ((viewMode == 0 || viewMode == 4) && (mixCheck <= 0.001f || (intCheck <= 0.001f && shdCheck <= 0.001f))) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 1);
    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    InferenceRequest req = readDepthReq(pSet, time);
    const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
    const std::string sig = KinemaCore::buildSignature(req, resolved);
    const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
    const float snap  = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
    const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
    const int snapQ = static_cast<int>(std::lround(snap * 100.0f));
    const uint64_t fHash = KinemaCore::computeFrameHash(luma32f);

    auto* rInst = getRelightInst(inst);
    cv::Mat depthMap;
    bool hitDepth = false;
    if (rInst) {
        std::lock_guard<std::mutex> lk(rInst->mtx);
        if (!rInst->depthMap.empty() &&
            rInst->frameIdx == req.frameIndex && rInst->frameHash == fHash &&
            rInst->w == w && rInst->h == h && rInst->sig == sig &&
            rInst->tempQ == tempQ && rInst->snapQ == snapQ &&
            rInst->maskMode == maskMode) {
            depthMap = rInst->depthMap;
            hitDepth = true;
        }
    }
    if (!hitDepth) {
        cv::Mat aiRgb, aiLuma;
        downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, 960, aiRgb, aiLuma);
        InferenceOutput inf = KinemaCore::instance().getOrInfer(aiRgb, aiLuma, req);
        if (!inf.ok || inf.matte32f.empty()) {
            copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            return kOfxStatOK;
        }
        cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, aiLuma);
        if (maskMode == 0) stable = simplifyDepthCinemaPlanes(stable);
        depthMap = refineMatteWithGuide(stable, luma32f, snap);
        if (rInst) {
            std::lock_guard<std::mutex> lk(rInst->mtx);
            rInst->frameIdx = req.frameIndex;
            rInst->frameHash = fHash;
            rInst->w = w; rInst->h = h;
            rInst->sig = sig;
            rInst->tempQ = tempQ; rInst->snapQ = snapQ;
            rInst->maskMode = maskMode;
            rInst->depthMap = depthMap;
            rInst->normals.release(); // invalidate cached normals when depth updates
        }
    }

    Relight3DParams rp;
    rp.type           = static_cast<RelightType>(std::clamp(gSuites.getInt(pSet, kLightType, time, 0), 0, 2));
    rp.azimuthDeg     = static_cast<float>(gSuites.getDouble(pSet, kAzimuth, time, -45.0));
    rp.elevationDeg   = static_cast<float>(gSuites.getDouble(pSet, kElevation, time, 30.0));
    double lx = 0.25, ly = 0.75;
    gSuites.getDouble2D(pSet, kLightPos, time, lx, ly);
    if (lx > 1.5 || ly > 1.5) { lx /= std::max(1, w); ly /= std::max(1, h); }
    rp.lightX         = static_cast<float>(std::clamp(lx, 0.0, 1.0));
    rp.lightY         = static_cast<float>(flipY ? (1.0 - std::clamp(ly, 0.0, 1.0)) : std::clamp(ly, 0.0, 1.0));
    rp.lightZ         = static_cast<float>(gSuites.getDouble(pSet, kLightZ, time, 0.20));
    rp.pointFalloff   = static_cast<float>(gSuites.getDouble(pSet, kPointFalloff, time, 1.5));
    rp.intensity      = static_cast<float>(gSuites.getDouble(pSet, kIntensity, time, 0.85));
    gSuites.getRGB(pSet, kLightColor, time, rp.lightColor[0], rp.lightColor[1], rp.lightColor[2]);
    rp.wrapSoftness   = static_cast<float>(gSuites.getDouble(pSet, kWrapSoft, time, 0.55));
    rp.specular       = static_cast<float>(gSuites.getDouble(pSet, kSpecular, time, 0.18));
    rp.shadowDarken   = static_cast<float>(gSuites.getDouble(pSet, kShadowDarken, time, 0.35));
    rp.normalStrength = static_cast<float>(gSuites.getDouble(pSet, kNormalStr, time, 2.2));
    rp.normalSmoothPx = static_cast<float>(gSuites.getDouble(pSet, kNormalSmooth, time, 4.0));
    rp.masterMix      = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));

    // Reuse cached 3D surface normals (0ms!) while dragging Azimuth / Elevation / Point / Intensity / Color!
    cv::Mat cachedNorms;
    const int nStrQ = static_cast<int>(std::lround(rp.normalStrength * 50.0f));
    const int nSmoQ = static_cast<int>(std::lround(rp.normalSmoothPx * 20.0f));
    if (rInst) {
        std::lock_guard<std::mutex> lk(rInst->mtx);
        if (!rInst->normals.empty() && rInst->normStrQ == nStrQ && rInst->normSmoothQ == nSmoQ) {
            cachedNorms = rInst->normals;
        } else {
            cachedNorms = computeDepthNormals(depthMap, rp.normalStrength, rp.normalSmoothPx);
            rInst->normals = cachedNorms;
            rInst->normStrQ = nStrQ;
            rInst->normSmoothQ = nSmoQ;
        }
    }

    cv::Mat normalsVis, lightOnly;
    cv::Mat outRgb;

    if (viewMode == 3) {
        outRgb.create(h, w, CV_32FC3);
        for (int y = 0; y < h; ++y) {
            const float* d = depthMap.ptr<float>(y);
            cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < w; ++x) o[x] = cv::Vec3f(d[x], d[x], d[x]);
        }
    } else {
        outRgb = renderRelight3D(rgb32f, depthMap, rp,
                                 (viewMode == 2) ? &normalsVis : nullptr,
                                 (viewMode == 1) ? &lightOnly : nullptr,
                                 cachedNorms.empty() ? nullptr : &cachedNorms);
        if (viewMode == 1) outRgb = lightOnly;
        else if (viewMode == 2) outRgb = normalsVis;
        else if (viewMode == 4) {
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
        auto* d = new RelightInstanceData();
        OfxPropertySetHandle props = nullptr;
        if (gSuites.effect->getPropertySet(eff, &props) == kOfxStatOK && props)
            gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, d);
        else delete d;
        return kOfxStatOK;
    }
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) {
        delete getRelightInst(eff);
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

OfxPlugin* getRelight3DPlugin() { return &gPlugin; }

} // namespace kinema
