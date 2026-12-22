#include "KinemaBeauty.h"
#include "KinemaCore.h"
#include "KinemaGL.h"
#include "KinemaMatte.h"
#include "KinemaPlugins.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace kinema {
namespace {

static HostSuites gSuites;

constexpr const char* kName      = "Kinema Beauty";
constexpr const char* kShortName = "KinemaBeauty";
constexpr const char* kLongName  = "Kinema Beauty - Edge-Preserving Skin Evening, Blemish & Under-Eye Retouch";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.Beauty";

constexpr const char* kStatus       = "beautyStatus";
constexpr const char* kViewMode     = "beautyViewMode";
constexpr const char* kPreset       = "beautyPreset";
constexpr const char* kSkinEven     = "skinEven";
constexpr const char* kBlemishHeal  = "blemishHeal";
constexpr const char* kUnderEye     = "underEye";
constexpr const char* kToneEven     = "toneEven";
constexpr const char* kPoreKeep     = "poreKeep";
constexpr const char* kSoftGlow     = "softGlow";
constexpr const char* kAiPeopleOnly = "aiPeopleOnly";
constexpr const char* kMasterMix    = "masterMix";

constexpr const char* kGrpAI        = "grpBeautyAI";
constexpr const char* kModelsDir    = "modelsDir";
constexpr const char* kBrowseModels = "browseModels";
constexpr const char* kBackend      = "computeBackend";
constexpr const char* kFrameStride  = "frameStride";
constexpr const char* kEdgeSnap     = "edgeSnap";
constexpr const char* kFlipY        = "flipInputY";
constexpr const char* kRefreshRev   = "refreshRev";

struct BeautyInstData {
    std::mutex mtx;
    int pplFrameIdx = -999999;
    uint64_t pplHash = 0;
    cv::Mat cachedPeopleRaw;
    std::string lastStatus;
};

BeautyInstData* getInstData(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return reinterpret_cast<BeautyInstData*>(ptr);
}

OfxStatus onDescribe(OfxImageEffectHandle eff) {
    OfxPropertySetHandle props = nullptr;
    gSuites.effect->getPropertySet(eff, &props);
    gSuites.prop->propSetString(props, kOfxPropLabel, 0, kName);
    gSuites.prop->propSetString(props, kOfxPropShortLabel, 0, kShortName);
    gSuites.prop->propSetString(props, kOfxPropLongLabel, 0, kLongName);
    gSuites.prop->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, kGrouping);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 1, kOfxBitDepthShort);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthByte);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsMultiResolution, 0, 1);
    gSuites.prop->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderFullySafe);
    return kOfxStatOK;
}

OfxStatus onDescribeInContext(OfxImageEffectHandle eff) {
    OfxPropertySetHandle clipP = nullptr;
    gSuites.effect->clipDefine(eff, kOfxImageEffectSimpleSourceClipName, &clipP);
    gSuites.prop->propSetString(clipP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.effect->clipDefine(eff, kOfxImageEffectOutputClipName, &clipP);
    gSuites.prop->propSetString(clipP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);

    OfxParamSetHandle pSet = nullptr;
    gSuites.effect->getParamSet(eff, &pSet);

    auto defStr = [&](const char* name, const char* label, const char* hint, const char* defVal,
                      const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gSuites.param->paramDefine(pSet, kOfxParamTypeString, name, &p);
        gSuites.prop->propSetString(p, kOfxPropLabel, 0, label);
        gSuites.prop->propSetString(p, kOfxParamPropHint, 0, hint);
        gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, defVal);
        gSuites.setParent(p, parent);
    };
    auto defBtn = [&](const char* name, const char* label, const char* hint, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, name, &p);
        gSuites.prop->propSetString(p, kOfxPropLabel, 0, label);
        gSuites.prop->propSetString(p, kOfxParamPropHint, 0, hint);
        gSuites.setParent(p, parent);
    };
    auto defChoice = [&](const char* name, const char* label, const char* hint,
                         std::initializer_list<const char*> opts, int defVal, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, name, &p);
        gSuites.prop->propSetString(p, kOfxPropLabel, 0, label);
        gSuites.prop->propSetString(p, kOfxParamPropHint, 0, hint);
        int idx = 0;
        for (const char* o : opts) gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, idx++, o);
        gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, defVal);
        gSuites.prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
        gSuites.setParent(p, parent);
    };
    auto defDbl = [&](const char* name, const char* label, const char* hint,
                      double defVal, double mn, double mx, const char* parent = nullptr) {
        gSuites.defineDouble(pSet, name, label, hint, defVal, mn, mx, mn, mx, true, parent);
    };
    auto defHiddenInt = [&](const char* name, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gSuites.param->paramDefine(pSet, kOfxParamTypeInteger, name, &p);
        gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
        gSuites.prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
        gSuites.setParent(p, parent);
    };

    defStr(kStatus, "Status", "Active GPU/CPU engine and timing", "Kinema Beauty Ready");
    defChoice(kViewMode, "View", "Preview final output, split before/after, or protected skin retouch mask",
              {"Final Output", "Split Before / After", "Skin Retouch Mask"}, 0);
    defChoice(kPreset, "Preset", "One-click portrait retouch preset",
              {"Custom", "Subtle Natural", "Editorial Clean", "Under-Eye Refresh", "Smooth Texture"}, 0);

    defDbl(kSkinEven,    "Skin Even",  "Smooth wrinkles & rough mid-frequency skin texture (keeps eyes/lashes sharp!)", 0.35, 0.0, 1.0);
    defDbl(kBlemishHeal, "Blemish",    "Heal localized red spots, acne & dark blemishes toward clean skin",             0.30, 0.0, 1.0);
    defDbl(kUnderEye,    "Under-Eye",  "Soften under-eye bag creases, hollows & dark shadow circles",                   0.25, 0.0, 1.0);
    defDbl(kToneEven,    "Tone Even",  "Smooth patchy red/yellow skin blotches for uniform tone",                       0.20, 0.0, 1.0);
    defDbl(kPoreKeep,    "Pore Keep",  "Preserve natural fine micro-pores so skin stays photographic, never plastic",   0.65, 0.0, 1.0);
    defDbl(kSoftGlow,    "Soft Glow",  "Optional subtle beauty soft-light diffusion on skin highlights",                0.0,  0.0, 1.0);
    gSuites.defineBool(pSet, kAiPeopleOnly, "AI People", "Restrict retouching to AI-detected people (RVM 384px)", 1);
    defDbl(kMasterMix,   "Mix",        "Overall wet/dry blend",                                                         1.0,  0.0, 1.0);

    gSuites.defineGroup(pSet, kGrpAI, "AI & Engine", false);
    defStr(kModelsDir, "Models Dir", "Folder containing Kinema .onnx models",
           KinemaCore::defaultModelsDir().c_str(), kGrpAI);
    defBtn(kBrowseModels, "Browse Models...", "Pick local models folder", kGrpAI);
    defChoice(kBackend, "Accel", "Hardware acceleration backend",
              {"Auto (Best GPU)", "CUDA (NVIDIA)", "WebGPU (GPU)", "CPU Only"}, 0, kGrpAI);
    defChoice(kFrameStride, "AI Stride", "Run AI People mask every Nth frame (GPU Guided Filter snaps every 4K frame!)",
              {"Every Frame (1x)", "Every 2nd Frame (2x Faster AI)", "Every 3rd Frame (3x Faster AI)"}, 0, kGrpAI);
    defDbl(kEdgeSnap, "Edge Snap", "GPU Guided Filter edge lock strength", 0.65, 0.0, 1.0, kGrpAI);
    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Standard OpenFX bottom-up orientation", 1, kGrpAI);
    defHiddenInt(kRefreshRev, kGrpAI);

    return kOfxStatOK;
}

OfxStatus onCreateInstance(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) == kOfxStatOK && props)
        gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, new BeautyInstData());
    return kOfxStatOK;
}

OfxStatus onDestroyInstance(OfxImageEffectHandle inst) {
    if (auto* d = getInstData(inst)) {
        delete d;
        OfxPropertySetHandle props = nullptr;
        if (gSuites.effect->getPropertySet(inst, &props) == kOfxStatOK && props)
            gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, nullptr);
    }
    return kOfxStatOK;
}

OfxStatus onInstanceChanged(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    char* name = nullptr;
    gSuites.prop->propGetString(inArgs, kOfxPropName, 0, &name);
    if (!name) return kOfxStatReplyDefault;
    double time = 0.0;
    gSuites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    OfxParamSetHandle pSet = nullptr;
    if (gSuites.effect->getParamSet(inst, &pSet) != kOfxStatOK || !pSet) return kOfxStatReplyDefault;

    if (std::strcmp(name, kBrowseModels) == 0) {
        std::string picked = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!picked.empty()) {
            gSuites.setString(pSet, kModelsDir, picked);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kPreset) == 0) {
        int pr = gSuites.getInt(pSet, kPreset, time, 0);
        if (pr >= 1 && pr <= 4) {
            HostSuites::EditBracket eb(gSuites, pSet, "Beauty Preset");
            if (pr == 1) { // Subtle Natural
                gSuites.setDouble(pSet, kSkinEven, 0.28); gSuites.setDouble(pSet, kBlemishHeal, 0.30);
                gSuites.setDouble(pSet, kUnderEye, 0.25); gSuites.setDouble(pSet, kToneEven, 0.18);
                gSuites.setDouble(pSet, kPoreKeep, 0.78); gSuites.setDouble(pSet, kSoftGlow, 0.0);
            } else if (pr == 2) { // Editorial Clean
                gSuites.setDouble(pSet, kSkinEven, 0.52); gSuites.setDouble(pSet, kBlemishHeal, 0.65);
                gSuites.setDouble(pSet, kUnderEye, 0.45); gSuites.setDouble(pSet, kToneEven, 0.38);
                gSuites.setDouble(pSet, kPoreKeep, 0.62); gSuites.setDouble(pSet, kSoftGlow, 0.12);
            } else if (pr == 3) { // Under-Eye Refresh
                gSuites.setDouble(pSet, kSkinEven, 0.20); gSuites.setDouble(pSet, kBlemishHeal, 0.25);
                gSuites.setDouble(pSet, kUnderEye, 0.72); gSuites.setDouble(pSet, kToneEven, 0.25);
                gSuites.setDouble(pSet, kPoreKeep, 0.85); gSuites.setDouble(pSet, kSoftGlow, 0.05);
            } else if (pr == 4) { // Smooth Texture
                gSuites.setDouble(pSet, kSkinEven, 0.75); gSuites.setDouble(pSet, kBlemishHeal, 0.55);
                gSuites.setDouble(pSet, kUnderEye, 0.40); gSuites.setDouble(pSet, kToneEven, 0.42);
                gSuites.setDouble(pSet, kPoreKeep, 0.45); gSuites.setDouble(pSet, kSoftGlow, 0.15);
            }
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    return kOfxStatReplyDefault;
}

OfxStatus onRender(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    const auto tStart = std::chrono::steady_clock::now();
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
    int srcRB = 0, dstRB = 0, sB[4] = {0}, dB[4] = {0};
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
    BeautyParams bp;
    bp.skinEven     = static_cast<float>(gSuites.getDouble(pSet, kSkinEven, time, 0.35));
    bp.blemishHeal  = static_cast<float>(gSuites.getDouble(pSet, kBlemishHeal, time, 0.30));
    bp.underEye     = static_cast<float>(gSuites.getDouble(pSet, kUnderEye, time, 0.25));
    bp.toneEven     = static_cast<float>(gSuites.getDouble(pSet, kToneEven, time, 0.20));
    bp.poreKeep     = static_cast<float>(gSuites.getDouble(pSet, kPoreKeep, time, 0.65));
    bp.softGlow     = static_cast<float>(gSuites.getDouble(pSet, kSoftGlow, time, 0.0));
    bp.aiPeopleOnly = (gSuites.getInt(pSet, kAiPeopleOnly, time, 1) != 0);
    bp.masterMix    = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));

    if (viewMode != 2 && bp.isNoOp()) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const auto backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
    const float edgeSnap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
    const std::string modelsDir = gSuites.getString(pSet, kModelsDir);
    const int frameIdx = static_cast<int>(std::lround(time));
    const int frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
    auto* data = getInstData(inst);

    const bool hasFaceModels = !KinemaCore::resolveModelPath(ModelKind::FaceDetect, modelsDir, {}).empty() &&
                               !KinemaCore::resolveModelPath(ModelKind::FaceLandmarks, modelsDir, {}).empty();
    int detectedFaces = -1;

    auto fetchBeautyAi = [&](const cv::Mat& smallRgb, const cv::Mat& smallLuma,
                             cv::Mat& outPeople, cv::Mat& outFaceMask) {
        const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);
        if (bp.aiPeopleOnly) {
            bool hit = false;
            if (data) {
                std::lock_guard<std::mutex> lk(data->mtx);
                if (!data->cachedPeopleRaw.empty() && data->pplFrameIdx == frameIdx && data->pplHash == fHash) {
                    outPeople = data->cachedPeopleRaw;
                    hit = true;
                }
            }
            if (!hit) {
                InferenceRequest req;
                req.kind = ModelKind::VideoHuman;
                req.backend = backend;
                req.modelsDir = modelsDir;
                req.depthLongSide = 384;
                req.frameIndex = frameIdx;
                req.frameStride = frameStride;
                InferenceOutput inf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
                if (inf.ok && !inf.matte32f.empty()) {
                    outPeople = inf.matte32f;
                    if (data) {
                        std::lock_guard<std::mutex> lk(data->mtx);
                        data->cachedPeopleRaw = outPeople;
                        data->pplFrameIdx = frameIdx;
                        data->pplHash = fHash;
                    }
                }
            }
        }
        if (hasFaceModels) {
            FaceBeautyMaskOutput fm = KinemaCore::instance().getOrInferFaceBeautyMask(
                smallRgb, smallLuma, modelsDir, backend, frameIdx, frameStride);
            if (fm.ok && !fm.maskRgb32f.empty()) {
                outFaceMask = fm.maskRgb32f;
                detectedFaces = fm.numFaces;
            }
        }
    };

    const int aiLongSide = hasFaceModels ? 640 : (bp.aiPeopleOnly ? 384 : 0);

    if (backend != ComputeBackend::CpuOnly) {
        double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
        if (KinemaGL::instance().renderBeautyCpuOffload(
                static_cast<const uint8_t*>(srcPtr), srcRB,
                static_cast<uint8_t*>(dstPtr), dstRB,
                pd, w, h, flipY, bp, viewMode, edgeSnap,
                aiLongSide, fetchBeautyAi,
                &upMs, &aiMs, &gpuMs, &rdMs)) {
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
            const char* dTag = (pd == PixelDepth::Float32) ? "F32" : (pd == PixelDepth::Short16 ? "U16" : "U8");
            char fTag[32] = "";
            if (detectedFaces >= 0) std::snprintf(fTag, sizeof(fTag), " Face468:%d", detectedFaces);
            char buf[240];
            std::snprintf(buf, sizeof(buf), "GPU(EGL) %.1fms [up %.1f + AI %.1f + gpu %.1f + rd %.1f]%s %dx%d %s",
                          totMs, upMs, aiMs, gpuMs, rdMs, fTag, w, h, dTag);
            if (std::getenv("KINEMA_DIAG_LOG")) {
                if (FILE* f = std::fopen("/tmp/kinema_diag.txt", "a")) {
                    std::fprintf(f, "[Beauty] %s\n", buf);
                    std::fclose(f);
                }
            }
            if (data) {
                std::lock_guard<std::mutex> lk(data->mtx);
                if (data->lastStatus != buf) { data->lastStatus = buf; gSuites.setString(pSet, kStatus, buf); }
            }
            return kOfxStatOK;
        }
    }

    // Portable CPU Fallback
    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);
    cv::Mat fullPeople, faceMask;
    if (aiLongSide > 0) {
        cv::Mat sRgb, sLum, rawP;
        downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, aiLongSide, sRgb, sLum);
        fetchBeautyAi(sRgb, sLum, rawP, faceMask);
        if (!rawP.empty()) fullPeople = refineMatteWithGuide(rawP, luma32f, edgeSnap);
    }
    cv::Mat outRgb = renderBeauty(rgb32f, bp, viewMode, fullPeople, faceMask);
    floatFramesToOfx(outRgb, alpha32f, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h, flipY);
    gSuites.effect->clipReleaseImage(srcImg);
    gSuites.effect->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

OfxStatus pluginMain(const char* action, const void* handle,
                     OfxPropertySetHandle inArgs, OfxPropertySetHandle /*outArgs*/) {
    if (!action) return kOfxStatReplyDefault;
    auto eff = reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
    if (std::strcmp(action, kOfxActionLoad) == 0)
        return gSuites.fetchFrom(gSuites.host) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDescribe) == 0) return onDescribe(eff);
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return onDescribeInContext(eff);
    if (std::strcmp(action, kOfxActionCreateInstance) == 0) return onCreateInstance(eff);
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return onDestroyInstance(eff);
    if (std::strcmp(action, kOfxActionInstanceChanged) == 0) return onInstanceChanged(eff, inArgs);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return onRender(eff, inArgs);
    return kOfxStatReplyDefault;
}

void setHost(OfxHost* h) { gSuites.host = h; }

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi, 1, kId, 1, 0, setHost, pluginMain
};

} // namespace

OfxPlugin* getBeautyPlugin() { return &gPlugin; }

} // namespace kinema
