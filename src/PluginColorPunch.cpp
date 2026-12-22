#include "KinemaColorPunch.h"
#include "KinemaGL.h"
#include "KinemaMatte.h"
#include "KinemaPlugins.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace kinema {
namespace {

static HostSuites gSuites;

constexpr const char* kName      = "Kinema Color Punch";
constexpr const char* kShortName = "KinemaPunch";
constexpr const char* kLongName  = "Kinema Color Punch - Log-Safe Pre-LUT Vibrance, Wetness & Grit";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.ColorPunch";

constexpr const char* kPreset         = "punchPreset";
constexpr const char* kInputSpace     = "inputSpace";
constexpr const char* kColorPunch     = "colorPunch";
constexpr const char* kSubDensity     = "subDensity";
constexpr const char* kWetness        = "wetness";
constexpr const char* kGrit           = "grit";
constexpr const char* kSweetness      = "sweetness";
constexpr const char* kHighlightGuard = "highlightGuard";
constexpr const char* kProtectSkin    = "protectSkin";
constexpr const char* kMasterMix      = "masterMix";
constexpr const char* kViewMode       = "viewMode";
constexpr const char* kFlipY          = "flipInputY";
constexpr const char* kRefreshRev     = "refreshRev";

OfxStatus onDescribe(OfxImageEffectHandle eff) {
    OfxPropertySetHandle props = nullptr;
    gSuites.effect->getPropertySet(eff, &props);
    gSuites.prop->propSetString(props, kOfxPropLabel, 0, kName);
    gSuites.prop->propSetString(props, kOfxPropShortLabel, 0, kShortName);
    gSuites.prop->propSetString(props, kOfxPropLongLabel, 0, kLongName);
    gSuites.prop->propSetString(props, kOfxPropPluginDescription, 0,
        "Log-respecting pre-LUT Color Puncher: makes footage pop with sweet subtractive density, "
        "glossy specular wetness, or gritty tactile micro-contrast while keeping highlights & skin safe before LUTs.");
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
    gSuites.prop->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
    return kOfxStatOK;
}

OfxStatus onDescribeInContext(OfxImageEffectHandle eff) {
    OfxPropertySetHandle srcP = nullptr, dstP = nullptr;
    gSuites.effect->clipDefine(eff, kOfxImageEffectSimpleSourceClipName, &srcP);
    gSuites.prop->propSetString(srcP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.prop->propSetInt(srcP, kOfxImageEffectPropSupportsTiles, 0, 0);
    gSuites.effect->clipDefine(eff, kOfxImageEffectOutputClipName, &dstP);
    gSuites.prop->propSetString(dstP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.prop->propSetInt(dstP, kOfxImageEffectPropSupportsTiles, 0, 0);

    OfxParamSetHandle pSet = nullptr;
    gSuites.effect->getParamSet(eff, &pSet);
    OfxPropertySetHandle p = nullptr;

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kPreset, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Preset");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "One-click starting character (updates sliders below)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Custom");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Sweet & Lush");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Wet & Glossy");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Gritty Noir");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Pre-LUT Log Boost");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kInputSpace, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Input");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Choose Log / Flat when placing Kinema Color Punch BEFORE a camera/creative LUT; choose Rec.709 for standard footage");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Log / Flat (Pre-LUT)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Rec.709 / sRGB");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Linear / HDR");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineDouble(pSet, kColorPunch, "Punch",
                         "Perceptual Oklab color pop: enriches muted hues strongly while keeping vivid colors clip-free",
                         0.45, 0.0, 1.5, 0.0, 1.2, true);
    gSuites.defineDouble(pSet, kSubDensity, "Density",
                         "Photochemical film dye depth: darker, richer saturated colors instead of bright digital neon",
                         0.35, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kWetness, "Wetness",
                         "Velvety deep shadow ink + glistening specular highlight sheen for a lush wet look",
                         0.25, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kGrit, "Grit",
                         "Halo-free local micro-contrast for gritty, punchy, tactile surfaces",
                         0.0, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kSweetness, "Mood / Sweet",
                         "Positive = sweet warm honey highlights & lush mids; Negative = cool wet slate shadows",
                         0.15, -1.0, 1.0, -1.0, 1.0, true);
    gSuites.defineDouble(pSet, kHighlightGuard, "Roll-Off",
                         "Soft shoulder protection so highlights stay strictly legal for downstream color LUTs",
                         0.80, 0.0, 1.0, 0.0, 1.0, false);
    gSuites.defineDouble(pSet, kProtectSkin, "Skin Protect",
                         "Automatic Oklab skin-locus guard so Color Punch & Grit never turn faces orange or crunchy",
                         0.55, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kMasterMix, "Mix",
                         "Overall blend between original footage and Kinema Color Punch",
                         1.0, 0.0, 1.0, 0.0, 1.0, true);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Final");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Split Before / After");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Enabled for bottom-up OpenFX hosts (Lightworks)", 1);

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

    if (std::strcmp(name, kPreset) == 0) {
        int preset = gSuites.getInt(pSet, kPreset, time, 0);
        if (preset >= 1 && preset <= 4) {
            HostSuites::EditBracket edit(gSuites, pSet, "Apply Kinema Color Punch Preset");
            if (preset == 1) {
            // Sweet & Lush Pop
            gSuites.setDouble(pSet, kColorPunch,     0.75);
            gSuites.setDouble(pSet, kSubDensity,     0.45);
            gSuites.setDouble(pSet, kWetness,        0.38);
            gSuites.setDouble(pSet, kGrit,           0.08);
            gSuites.setDouble(pSet, kSweetness,      0.55);
            gSuites.setDouble(pSet, kHighlightGuard, 0.80);
            gSuites.setDouble(pSet, kProtectSkin,    0.65);
        } else if (preset == 2) {
            // Wet & Glossy Cinema
            gSuites.setDouble(pSet, kColorPunch,     0.58);
            gSuites.setDouble(pSet, kSubDensity,     0.62);
            gSuites.setDouble(pSet, kWetness,        0.78);
            gSuites.setDouble(pSet, kGrit,           0.22);
            gSuites.setDouble(pSet, kSweetness,      0.10);
            gSuites.setDouble(pSet, kHighlightGuard, 0.85);
            gSuites.setDouble(pSet, kProtectSkin,    0.60);
        } else if (preset == 3) {
            // Gritty & Wet (Tactile Noir)
            gSuites.setDouble(pSet, kColorPunch,     0.52);
            gSuites.setDouble(pSet, kSubDensity,     0.72);
            gSuites.setDouble(pSet, kWetness,        0.72);
            gSuites.setDouble(pSet, kGrit,           0.72);
            gSuites.setDouble(pSet, kSweetness,     -0.48);
            gSuites.setDouble(pSet, kHighlightGuard, 0.85);
            gSuites.setDouble(pSet, kProtectSkin,    0.70);
        } else if (preset == 4) {
            // Pre-LUT Log Density Boost
            gSuites.setInt(pSet,    kInputSpace,     0); // Log / Flat
            gSuites.setDouble(pSet, kColorPunch,     0.42);
            gSuites.setDouble(pSet, kSubDensity,     0.48);
            gSuites.setDouble(pSet, kWetness,        0.28);
            gSuites.setDouble(pSet, kGrit,           0.12);
            gSuites.setDouble(pSet, kSweetness,      0.15);
            gSuites.setDouble(pSet, kHighlightGuard, 0.92);
            gSuites.setDouble(pSet, kProtectSkin,    0.65);
        }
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

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const auto tStart = std::chrono::steady_clock::now();

    ColorPunchParams cp;
    cp.inputSpace     = static_cast<InputSignalMode>(std::clamp(gSuites.getInt(pSet, kInputSpace, time, 0), 0, 2));
    cp.colorPunch     = static_cast<float>(gSuites.getDouble(pSet, kColorPunch, time, 0.45));
    cp.subDensity     = static_cast<float>(gSuites.getDouble(pSet, kSubDensity, time, 0.35));
    cp.wetness        = static_cast<float>(gSuites.getDouble(pSet, kWetness, time, 0.25));
    cp.grit           = static_cast<float>(gSuites.getDouble(pSet, kGrit, time, 0.0));
    cp.sweetness      = static_cast<float>(gSuites.getDouble(pSet, kSweetness, time, 0.15));
    cp.highlightGuard = static_cast<float>(gSuites.getDouble(pSet, kHighlightGuard, time, 0.80));
    cp.protectSkin    = static_cast<float>(gSuites.getDouble(pSet, kProtectSkin, time, 0.55));
    cp.masterMix      = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 1);

    const bool isNoOp = (cp.masterMix <= 0.001f) ||
                        (cp.colorPunch <= 0.001f && cp.subDensity <= 0.001f && cp.wetness <= 0.001f &&
                         cp.grit <= 0.001f && std::fabs(cp.sweetness) <= 0.001f && cp.highlightGuard <= 0.001f);
    if (isNoOp) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    auto logPunchDiag = [&](const char* mode, double upMs, double gpuMs, double rdMs) {
        if (!std::getenv("KINEMA_DIAG_LOG")) return;
        const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
        const char* dTag = (pd == PixelDepth::Float32) ? "F32" : (pd == PixelDepth::Short16 ? "U16" : "U8");
        if (FILE* f = std::fopen("/tmp/kinema_diag.txt", "a")) {
            std::fprintf(f, "[ColorPunch] %s %.1fms [up %.1f + gpu %.1f + rd %.1f] %dx%d %s\n",
                         mode, totMs, upMs, gpuMs, rdMs, w, h, dTag);
            std::fclose(f);
        }
    };

    // PRIMARY HARDWARE GPU PATH (Dedicated Headless EGL Worker Thread -> ~10ms at 4K U16 vs ~500ms CPU!)
    double upMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
    if (KinemaGL::instance().renderColorPunchCpuOffload(
            static_cast<const uint8_t*>(srcPtr), srcRB,
            static_cast<uint8_t*>(dstPtr), dstRB,
            pd, w, h, flipY, cp, viewMode, &upMs, &gpuMs, &rdMs)) {
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        logPunchDiag("GPU(EGL)", upMs, gpuMs, rdMs);
        return kOfxStatOK;
    }

    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);
    cv::Mat outRgb = renderColorPunch(rgb32f, cp);

    if (viewMode == 1) {
        const int midX = w / 2;
        for (int y = 0; y < h; ++y) {
            const cv::Vec3f* s = rgb32f.ptr<cv::Vec3f>(y);
            cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < midX; ++x) o[x] = s[x];
            if (midX < w) o[midX] = cv::Vec3f(0.95f, 0.95f, 0.95f);
        }
    }

    floatFramesToOfx(outRgb, alpha32f, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h, flipY);
    gSuites.effect->clipReleaseImage(srcImg);
    gSuites.effect->clipReleaseImage(dstImg);
    logPunchDiag("CPU", 0.0, 0.0, 0.0);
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
    if (std::strcmp(action, kOfxActionCreateInstance) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionInstanceChanged) == 0) return onInstanceChanged(eff, inArgs);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return onRender(eff, inArgs);
    return kOfxStatReplyDefault;
}

void setHost(OfxHost* h) { gSuites.host = h; }

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi, 1, kId, 1, 0, setHost, pluginMain
};

} // namespace

OfxPlugin* getColorPunchPlugin() { return &gPlugin; }

} // namespace kinema
