#include "KinemaBeauty.h"
#include "KinemaColorPunch.h"
#include "KinemaCore.h"
#include "KinemaGL.h"
#include "KinemaGrading.h"
#include "KinemaMatte.h"
#include "KinemaPalette.h"
#include "KinemaPlugins.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace fs = std::filesystem;

namespace kinema {
namespace {

static HostSuites gSuites;

constexpr const char* kName      = "Kinema Studio";
constexpr const char* kShortName = "KinemaStudio";
constexpr const char* kLongName  = "Kinema Studio - All-in-One GPU Look + Color Punch + Palette";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.Studio";

constexpr const char* kRefClipName = "Reference";

// Master Controls
constexpr const char* kStatus        = "studioStatus";
constexpr const char* kViewMode      = "studioViewMode";
constexpr const char* kEnableBeauty  = "enableBeauty";
constexpr const char* kEnableLook    = "enableLook";
constexpr const char* kEnablePunch   = "enablePunch";
constexpr const char* kEnablePalette = "enablePalette";

// Stage 0: Kinema Beauty
constexpr const char* kGrpBeauty       = "grpStudioBeauty";
constexpr const char* kBeautySkinEven  = "beautySkinEven";
constexpr const char* kBeautyBlemish   = "beautyBlemish";
constexpr const char* kBeautyUnderEye  = "beautyUnderEye";
constexpr const char* kBeautyToneEven  = "beautyToneEven";
constexpr const char* kBeautyPoreKeep  = "beautyPoreKeep";
constexpr const char* kBeautySoftGlow  = "beautySoftGlow";
constexpr const char* kBeautyAiPpl     = "beautyAiPeople";
constexpr const char* kBeautyMix       = "beautyMasterMix";

// Stage 1: Kinema Look
constexpr const char* kGrpLook       = "grpStudioLook";
constexpr const char* kLookPreset    = "lookPreset";
constexpr const char* kMaskSource    = "lookMaskSource";
constexpr const char* kDepthQual     = "lookDepthQuality";
constexpr const char* kFrameStride   = "studioFrameStride";
constexpr const char* kLookProtPpl   = "lookProtectPeople";
constexpr const char* kExposureEV    = "lookExposureEV";
constexpr const char* kWbTemp        = "lookWbTemp";
constexpr const char* kWbTint        = "lookWbTint";
constexpr const char* kHazeDensity   = "lookHazeDensity";
constexpr const char* kSceneScatter  = "lookSceneScatter";
constexpr const char* kHazeColor     = "lookHazeColor";
constexpr const char* kDepthNear     = "lookDepthNear";
constexpr const char* kDepthFar      = "lookDepthFar";
constexpr const char* kBgExposure    = "lookBgExposureEV";
constexpr const char* kContrastSoft  = "lookContrastSoften";
constexpr const char* kBloomAmount   = "lookBloomAmount";
constexpr const char* kBloomThresh   = "lookBloomThresh";
constexpr const char* kBloomSpread   = "lookBloomSpread";
constexpr const char* kHalation      = "lookHalation";
constexpr const char* kFilmicRoll    = "lookFilmicRolloff";
constexpr const char* kMfPop         = "lookMediumFormatPop";
constexpr const char* kSubDensity    = "lookSubDensity";
constexpr const char* kLensSoft      = "lookLensSoftness";
constexpr const char* kLensVig       = "lookLensVignette";
constexpr const char* kPrintToe      = "lookPrintToe";
constexpr const char* kFilmGrain     = "lookFilmGrain";
constexpr const char* kGrainSize     = "lookGrainSize";
constexpr const char* kGrainChroma   = "lookGrainChroma";
constexpr const char* kGateWeave     = "lookGateWeave";
constexpr const char* kFilmFlicker   = "lookFilmFlicker";
constexpr const char* kFilmDust      = "lookFilmDust";
constexpr const char* kLookMix       = "lookMasterMix";

// Stage 2: Kinema Color Punch
constexpr const char* kGrpPunch      = "grpStudioPunch";
constexpr const char* kPunchPreset   = "punchPreset";
constexpr const char* kInputSpace    = "punchInputSpace";
constexpr const char* kColorPunch    = "punchColorPunch";
constexpr const char* kPunchDensity  = "punchSubDensity";
constexpr const char* kWetness       = "punchWetness";
constexpr const char* kGrit          = "punchGrit";
constexpr const char* kSweetness     = "punchSweetness";
constexpr const char* kHiGuard       = "punchHighlightGuard";
constexpr const char* kProtectSkin   = "punchProtectSkin";
constexpr const char* kPunchMix      = "punchMasterMix";

// Stage 3: Kinema Palette & Skin
constexpr const char* kGrpPalette    = "grpStudioPalette";
constexpr const char* kRefPath       = "palRefImagePath";
constexpr const char* kBrowseRefBtn  = "palBrowseRefBtn";
constexpr const char* kMethod        = "palMethod";
constexpr const char* kLumaStrength  = "palLumaStrength";
constexpr const char* kChromaStrength = "palChromaStrength";
constexpr const char* kGamutGuard    = "palGamutGuard";
constexpr const char* kLockSource    = "palLockSource";
constexpr const char* kPalProtPpl    = "palProtectPeople";
constexpr const char* kPalMix        = "palMasterMix";
constexpr const char* kSkinCorrect   = "palSkinCorrect";
constexpr const char* kSkinWarmRosy  = "palSkinWarmRosy";
constexpr const char* kSkinRichness  = "palSkinRichness";
constexpr const char* kSkinUniformity = "palSkinUniformity";
constexpr const char* kSkinLumaLift  = "palSkinLumaLift";
constexpr const char* kSkinAiOnly    = "palSkinAiOnly";

// Stage 4: AI & Engine
constexpr const char* kGrpAI         = "grpStudioAI";
constexpr const char* kModelsDir     = "studioModelsDir";
constexpr const char* kBrowseModels  = "studioBrowseModels";
constexpr const char* kBackend       = "studioBackend";
constexpr const char* kEdgeSnap      = "studioEdgeSnap";
constexpr const char* kTemporal      = "studioTemporal";
constexpr const char* kFlipY         = "studioFlipY";
constexpr const char* kRefreshRev    = "studioRefreshRev";

struct StudioInstData {
    std::mutex mtx;
    // Cached Look AI matte
    int lookFrameIdx = -999999;
    uint64_t lookHash = 0;
    std::string lookSig;
    int lookTempQ = -1;
    int lookProtPpl = -1;
    int lookMaskMode = -1;
    cv::Mat cachedLookMatte;

    // Cached People AI matte
    int pplFrameIdx = -999999;
    uint64_t pplHash = 0;
    cv::Mat cachedPeopleMatte;

    // Cached Palette reference & solved LUT
    std::string cachedRefPath;
    int64_t cachedRefMtime = 0;
    cv::Mat cachedRefImg;
    cv::Mat lockedSrcThumb;
    uint64_t lockedSrcHash = 0;
    bool hasLockedSrc = false;

    uint64_t lutKeySrcHash = 0;
    uint64_t lutKeyRefHash = 0;
    int lutKeyMethod = -1;
    int lutKeyGuardQ = -1;
    Lut3D cachedLut;

    std::string lastStatus;
};

StudioInstData* getInstData(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return reinterpret_cast<StudioInstData*>(ptr);
}

uint64_t hashSmallRgb(const cv::Mat& rgb32f) {
    if (rgb32f.empty()) return 0;
    cv::Mat tiny;
    cv::resize(rgb32f, tiny, cv::Size(16, 9), 0.0, 0.0, cv::INTER_AREA);
    uint64_t h = 14695981039346656037ULL;
    for (int y = 0; y < tiny.rows; ++y) {
        const cv::Vec3f* row = tiny.ptr<cv::Vec3f>(y);
        for (int x = 0; x < tiny.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                uint8_t q = static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, row[x][c])) * 63.0f);
                h ^= q;
                h *= 1099511628211ULL;
            }
        }
    }
    return h;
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

    OfxPropertySetHandle refClipP = nullptr;
    gSuites.effect->clipDefine(eff, kRefClipName, &refClipP);
    if (refClipP) {
        gSuites.prop->propSetString(refClipP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        gSuites.prop->propSetInt(refClipP, kOfxImageClipPropOptional, 0, 1);
    }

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
                      double defVal, double mn, double mx, double dMn, double dMx, const char* parent = nullptr) {
        gSuites.defineDouble(pSet, name, label, hint, defVal, mn, mx, dMn, dMx, true, parent);
    };
    auto defHiddenInt = [&](const char* name, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gSuites.param->paramDefine(pSet, kOfxParamTypeInteger, name, &p);
        gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
        gSuites.prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
        gSuites.setParent(p, parent);
    };

    // Master Controls
    defStr(kStatus, "Engine Status", "Active GPU/CPU mode and per-frame timing",
           "Kinema Studio Ready (1-Pass VRAM Pipeline)");
    defChoice(kViewMode, "View", "Preview final output, split, depth, bloom, skin, or beauty mask",
              {"Final Output", "Split Before / After", "3D Depth Map", "Bloom & Halation Only",
               "Skin Tone Mask", "Beauty Retouch Mask"}, 0);
    gSuites.defineBool(pSet, kEnableBeauty,  "0. Enable Beauty",      "Enable Kinema Beauty stage (VRAM pass 0, pre-optics)", 0);
    gSuites.defineBool(pSet, kEnableLook,    "1. Enable Look",        "Enable Kinema Look stage (VRAM pass 1)", 1);
    gSuites.defineBool(pSet, kEnablePunch,   "2. Enable Color Punch", "Enable Kinema Color Punch stage (VRAM pass 2)", 1);
    gSuites.defineBool(pSet, kEnablePalette, "3. Enable Palette",     "Enable Kinema Palette & Skin stage (VRAM pass 3)", 1);

    // 0. Kinema Beauty Group
    gSuites.defineGroup(pSet, kGrpBeauty, "0. Kinema Beauty", false);
    defDbl(kBeautySkinEven, "Skin Even",  "Smooth wrinkles & rough mid-frequency skin texture",        0.35, 0.0, 1.0, 0.0, 1.0, kGrpBeauty);
    defDbl(kBeautyBlemish,  "Blemish",    "Heal localized red spots, acne & dark blemishes",           0.30, 0.0, 1.0, 0.0, 1.0, kGrpBeauty);
    defDbl(kBeautyUnderEye, "Under-Eye",  "Soften under-eye bag creases, hollows & dark circles",      0.25, 0.0, 1.0, 0.0, 1.0, kGrpBeauty);
    defDbl(kBeautyToneEven, "Tone Even",  "Smooth patchy red/yellow skin blotches",                    0.20, 0.0, 1.0, 0.0, 1.0, kGrpBeauty);
    defDbl(kBeautyPoreKeep, "Pore Keep",  "Preserve fine natural skin pore texture (never plastic)",   0.65, 0.0, 1.0, 0.0, 1.0, kGrpBeauty);
    defDbl(kBeautySoftGlow, "Soft Glow",  "Optional subtle beauty soft-light diffusion",               0.0,  0.0, 1.0, 0.0, 1.0, kGrpBeauty);
    gSuites.defineBool(pSet, kBeautyAiPpl, "AI People", "Restrict retouching to AI-detected people (RVM 384px)", 1, kGrpBeauty);
    defDbl(kBeautyMix,      "Beauty Mix", "Overall Beauty blend",                                      1.0,  0.0, 1.0, 0.0, 1.0, kGrpBeauty);

    // 1. Kinema Look Group (concise <=11-char labels so Lightworks nested groups never clip!)
    gSuites.defineGroup(pSet, kGrpLook, "1. Kinema Look", false);
    defChoice(kLookPreset, "Look Preset", "One-click cinema optics & film preset",
              {"Custom", "Clean Cinema", "35mm Kodak Vision3", "Medium Format 65mm",
               "Anamorphic Night Haze", "16mm Vintage Archival", "Reset Neutral"}, 0, kGrpLook);
    defChoice(kMaskSource, "Mask / Depth", "AI separation mode for haze & 3D pop",
              {"3D Depth (Cinema Planes)", "3D Depth (Full)", "AI Human Cutout (Fast)",
               "AI Subject (BiRefNet)", "Off (No AI)"}, 0, kGrpLook);
    defChoice(kDepthQual, "AI Quality", "Depth model speed vs detail",
              {"Ultra Fast (252px)", "Fast (364px)", "Balanced (504px)", "High (644px)"}, 2, kGrpLook);
    gSuites.defineBool(pSet, kLookProtPpl, "Keep People", "Keep people foreground-clear in 3D haze", 0, kGrpLook);
    defDbl(kExposureEV, "Exposure", "Highlight-safe filmic exposure (EV)", 0.0, -2.5, 2.5, -2.0, 2.0, kGrpLook);
    defDbl(kWbTemp, "Warmth", "Warm CTO / cool CTB cinema white balance", 0.0, -1.0, 1.0, -1.0, 1.0, kGrpLook);
    defDbl(kWbTint, "WB Tint", "Green / magenta printer light tint", 0.0, -1.0, 1.0, -1.0, 1.0, kGrpLook);
    defDbl(kHazeDensity, "Haze", "Atmospheric depth haze density", 0.30, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kSceneScatter, "Scatter", "Scene-adaptive haze glow from bright areas", 0.50, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    gSuites.defineRGB(pSet, kHazeColor, "Haze Color", "Base atmospheric tint", 0.76, 0.84, 0.93, kGrpLook);
    defDbl(kDepthNear, "Depth Near", "Clear foreground depth start", 0.18, 0.0, 0.95, 0.0, 0.95, kGrpLook);
    defDbl(kDepthFar, "Depth Far", "Full haze depth end", 0.90, 0.05, 1.5, 0.05, 1.2, kGrpLook);
    defDbl(kBgExposure, "BG Exposure", "Background depth exposure shift", -0.15, -3.0, 2.0, -2.0, 1.5, kGrpLook);
    defDbl(kContrastSoft, "BG Soften", "Atmospheric distant contrast compression", 0.20, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kBloomAmount, "Bloom", "3-octave optical bloom strength", 0.35, 0.0, 2.5, 0.0, 1.5, kGrpLook);
    defDbl(kBloomThresh, "Threshold", "Highlight brightness threshold", 0.70, 0.2, 0.98, 0.3, 0.95, kGrpLook);
    defDbl(kBloomSpread, "Spread", "Optical bloom radius scale", 1.0, 0.25, 2.5, 0.4, 2.0, kGrpLook);
    defDbl(kHalation, "Halation", "Warm 35mm red-orange film backing glow", 0.20, 0.0, 1.5, 0.0, 1.0, kGrpLook);
    defDbl(kFilmicRoll, "Roll-Off", "Soft filmic highlight shoulder compression", 0.60, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kMfPop, "MF 3D Pop", "Depth-weighted Medium Format micro-presence", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kSubDensity, "Dye Depth", "Photochemical subtractive color density", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kLensSoft, "Lens Soft", "Radial vintage corner softness & micro-CA", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kLensVig, "Vignette", "Natural cos^4 optical light falloff", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kPrintToe, "Print Toe", "Soft analog matte black toe lift", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kFilmGrain, "Grain", "Organic multi-scale film grain", 0.0, 0.0, 0.06, 0.0, 0.04, kGrpLook);
    defDbl(kGrainSize, "Grain Size", "0=Off, 0.8=65mm, 1.25=35mm, 2.1=16mm", 1.25, 0.0, 2.5, 0.0, 2.5, kGrpLook);
    defDbl(kGrainChroma, "Grain Color", "Silver monochrome (0) to color dye clouds (1)", 0.35, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kGateWeave, "Gate Weave", "Mechanical film gate micro-drift", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kFilmFlicker, "Flicker", "Subtle projector shutter breathing", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kFilmDust, "Dust", "Archival dust specks & micro-fibers", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);
    defDbl(kLookMix, "Look Mix", "Overall Look blend", 1.0, 0.0, 1.0, 0.0, 1.0, kGrpLook);

    // 2. Kinema Color Punch Group
    gSuites.defineGroup(pSet, kGrpPunch, "2. Kinema Color Punch", false);
    defChoice(kPunchPreset, "Preset", "Quick character preset",
              {"Custom", "Sweet & Wet Cinema", "Velvet Rich Print", "Crisp Gritty Documentary",
               "Moody Wet Slate", "Pre-LUT Log Density Boost"}, 0, kGrpPunch);
    defChoice(kInputSpace, "Signal", "Camera/timeline signal space",
              {"Log / Flat", "Rec.709 / sRGB", "Linear HDR"}, 1, kGrpPunch);
    defDbl(kColorPunch, "Color Punch", "Perceptual Oklab vibrance", 0.35, 0.0, 1.5, 0.0, 1.2, kGrpPunch);
    defDbl(kPunchDensity, "Dye Depth", "Photochemical subtractive richness", 0.30, 0.0, 1.0, 0.0, 1.0, kGrpPunch);
    defDbl(kWetness, "Wetness", "Velvety ink + micro-specular gloss", 0.20, 0.0, 1.0, 0.0, 1.0, kGrpPunch);
    defDbl(kGrit, "Grit", "Halo-clamped tactile micro-contrast", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpPunch);
    defDbl(kSweetness, "Sweet/Mood", "+Sweet golden-lush / -Moody cool slate", 0.10, -1.0, 1.0, -1.0, 1.0, kGrpPunch);
    defDbl(kHiGuard, "Hi Guard", "Soft legal highlight shoulder", 0.80, 0.0, 1.0, 0.0, 1.0, kGrpPunch);
    defDbl(kProtectSkin, "Skin Guard", "Shield human skin from harsh punch/grit", 0.55, 0.0, 1.0, 0.0, 1.0, kGrpPunch);
    defDbl(kPunchMix, "Punch Mix", "Overall Color Punch blend", 1.0, 0.0, 1.0, 0.0, 1.0, kGrpPunch);

    // 3. Kinema Palette & Skin Group
    gSuites.defineGroup(pSet, kGrpPalette, "3. Kinema Palette & Skin", false);
    defStr(kRefPath, "Ref Image", "Still frame to match colors from", "", kGrpPalette);
    defBtn(kBrowseRefBtn, "Browse Reference...", "Choose a PNG/JPG reference still", kGrpPalette);
    defChoice(kMethod, "Method", "Color transfer algorithm",
              {"Optimal Transport (IDT)", "Linear MKL", "Split-Tone Zones"}, 0, kGrpPalette);
    defDbl(kLumaStrength, "Tone Match", "Luminance & contrast match strength", 0.75, 0.0, 1.0, 0.0, 1.0, kGrpPalette);
    defDbl(kChromaStrength, "Color Match", "Hue & palette match strength", 0.85, 0.0, 1.0, 0.0, 1.0, kGrpPalette);
    defDbl(kGamutGuard, "Gamut Guard", "3D LUT smoothness & gamut protection", 0.50, 0.0, 1.0, 0.0, 1.0, kGrpPalette);
    gSuites.defineBool(pSet, kLockSource, "Lock Source", "Prevent color pumping across moving shots", 1, kGrpPalette);
    defDbl(kPalProtPpl, "Keep People", "Shield AI-detected people from strong palette casts", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpPalette);
    defDbl(kSkinCorrect, "Skin Line", "Align skin casts onto ideal cinema I-line", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpPalette);
    defDbl(kSkinWarmRosy, "Gold/Rosy", "-1 Golden Bronze to +1 Rosy Peach (Fitzpatrick I-VI)", 0.0, -1.0, 1.0, -1.0, 1.0, kGrpPalette);
    defDbl(kSkinRichness, "Richness", "Natural skin fullness without neon clipping", 0.0, -1.0, 1.0, -1.0, 1.0, kGrpPalette);
    defDbl(kSkinUniformity, "Uniformity", "Smooth patchy red/yellow skin blotches", 0.0, 0.0, 1.0, 0.0, 1.0, kGrpPalette);
    defDbl(kSkinLumaLift, "Face Light", "Subtle highlight-safe skin dodge/burn", 0.0, -0.5, 0.5, -0.5, 0.5, kGrpPalette);
    gSuites.defineBool(pSet, kSkinAiOnly, "AI People", "Restrict Skin Tone Perfector to AI-detected people", 0, kGrpPalette);
    defDbl(kPalMix, "Palette Mix", "Overall Palette & Skin blend", 1.0, 0.0, 1.0, 0.0, 1.0, kGrpPalette);

    // 4. AI & Engine Group
    gSuites.defineGroup(pSet, kGrpAI, "4. AI & Engine", false);
    defStr(kModelsDir, "Models Dir", "Folder containing Kinema .onnx models",
           KinemaCore::defaultModelsDir().c_str(), kGrpAI);
    defBtn(kBrowseModels, "Browse Models...", "Pick local models folder", kGrpAI);
    defChoice(kBackend, "Accel", "Hardware acceleration backend",
              {"Auto (Best GPU)", "CUDA (NVIDIA)", "WebGPU (GPU)", "CPU Only"}, 0, kGrpAI);
    defChoice(kFrameStride, "AI Stride", "Run AI every Nth frame (GPU Guided Filter snaps every 4K frame!)",
              {"Every Frame (1x)", "Every 2nd Frame (2x Faster AI)", "Every 3rd Frame (3x Faster AI)"}, 0, kGrpAI);
    defDbl(kEdgeSnap, "Edge Snap", "GPU Guided Filter edge lock strength", 0.65, 0.0, 1.0, 0.0, 1.0, kGrpAI);
    defDbl(kTemporal, "Temporal", "Motion-gated depth stabilization", 0.65, 0.0, 0.95, 0.0, 0.95, kGrpAI);
    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Standard OpenFX bottom-up orientation", 1, kGrpAI);
    defHiddenInt(kRefreshRev, kGrpAI);

    return kOfxStatOK;
}

OfxStatus onCreateInstance(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) == kOfxStatOK && props) {
        gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, new StudioInstData());
    }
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

    if (std::strcmp(name, kBrowseRefBtn) == 0) {
        std::string cur = gSuites.getString(pSet, kRefPath);
        std::string startDir = cur.empty() ? std::string(std::getenv("HOME") ? std::getenv("HOME") : "/")
                                           : fs::path(cur).parent_path().string();
        std::string picked = KinemaCore::openLinuxFileDialog(
            "Select Reference Image", startDir,
            "Images (*.png *.jpg *.jpeg *.bmp *.tga *.hdr)",
            "*.png *.jpg *.jpeg *.bmp *.tga *.hdr", false);
        if (!picked.empty()) {
            gSuites.setString(pSet, kRefPath, picked);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kBrowseModels) == 0) {
        std::string picked = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!picked.empty()) {
            gSuites.setString(pSet, kModelsDir, picked);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kLookPreset) == 0) {
        int pr = gSuites.getInt(pSet, kLookPreset, time, 0);
        if (pr >= 1 && pr <= 6) {
            HostSuites::EditBracket eb(gSuites, pSet, "Look Preset");
            if (pr == 1) { // Clean Cinema
                gSuites.setDouble(pSet, kHazeDensity, 0.22); gSuites.setDouble(pSet, kBloomAmount, 0.30);
                gSuites.setDouble(pSet, kHalation, 0.12); gSuites.setDouble(pSet, kFilmicRoll, 0.55);
                gSuites.setDouble(pSet, kMfPop, 0.15); gSuites.setDouble(pSet, kSubDensity, 0.12);
                gSuites.setDouble(pSet, kFilmGrain, 0.0); gSuites.setDouble(pSet, kLensSoft, 0.0);
                gSuites.setDouble(pSet, kGateWeave, 0.0); gSuites.setDouble(pSet, kFilmDust, 0.0);
            } else if (pr == 2) { // 35mm Kodak Vision3
                gSuites.setDouble(pSet, kHazeDensity, 0.30); gSuites.setDouble(pSet, kBloomAmount, 0.45);
                gSuites.setDouble(pSet, kHalation, 0.35); gSuites.setDouble(pSet, kFilmicRoll, 0.72);
                gSuites.setDouble(pSet, kMfPop, 0.20); gSuites.setDouble(pSet, kSubDensity, 0.25);
                gSuites.setDouble(pSet, kLensVig, 0.18); gSuites.setDouble(pSet, kPrintToe, 0.16);
                gSuites.setDouble(pSet, kFilmGrain, 0.018); gSuites.setDouble(pSet, kGrainSize, 1.25);
                gSuites.setDouble(pSet, kGrainChroma, 0.35); gSuites.setDouble(pSet, kGateWeave, 0.12);
            } else if (pr == 3) { // Medium Format 65mm
                gSuites.setDouble(pSet, kHazeDensity, 0.26); gSuites.setDouble(pSet, kBloomAmount, 0.38);
                gSuites.setDouble(pSet, kHalation, 0.14); gSuites.setDouble(pSet, kFilmicRoll, 0.68);
                gSuites.setDouble(pSet, kMfPop, 0.48); gSuites.setDouble(pSet, kSubDensity, 0.32);
                gSuites.setDouble(pSet, kLensSoft, 0.18); gSuites.setDouble(pSet, kLensVig, 0.24);
                gSuites.setDouble(pSet, kFilmGrain, 0.008); gSuites.setDouble(pSet, kGrainSize, 0.85);
            } else if (pr == 4) { // Anamorphic Night Haze
                gSuites.setDouble(pSet, kHazeDensity, 0.48); gSuites.setDouble(pSet, kSceneScatter, 0.72);
                gSuites.setDouble(pSet, kBloomAmount, 0.80); gSuites.setDouble(pSet, kHalation, 0.40);
                gSuites.setDouble(pSet, kLensSoft, 0.25); gSuites.setDouble(pSet, kLensVig, 0.30);
            } else if (pr == 5) { // 16mm Vintage Archival
                gSuites.setDouble(pSet, kHazeDensity, 0.28); gSuites.setDouble(pSet, kHalation, 0.45);
                gSuites.setDouble(pSet, kPrintToe, 0.35); gSuites.setDouble(pSet, kFilmGrain, 0.035);
                gSuites.setDouble(pSet, kGrainSize, 2.0); gSuites.setDouble(pSet, kGateWeave, 0.35);
                gSuites.setDouble(pSet, kFilmFlicker, 0.25); gSuites.setDouble(pSet, kFilmDust, 0.22);
            } else if (pr == 6) { // Reset Neutral
                gSuites.setDouble(pSet, kExposureEV, 0.0); gSuites.setDouble(pSet, kWbTemp, 0.0);
                gSuites.setDouble(pSet, kWbTint, 0.0); gSuites.setDouble(pSet, kHazeDensity, 0.0);
                gSuites.setDouble(pSet, kBgExposure, 0.0); gSuites.setDouble(pSet, kContrastSoft, 0.0);
                gSuites.setDouble(pSet, kBloomAmount, 0.0); gSuites.setDouble(pSet, kHalation, 0.0);
                gSuites.setDouble(pSet, kFilmicRoll, 0.0); gSuites.setDouble(pSet, kMfPop, 0.0);
                gSuites.setDouble(pSet, kSubDensity, 0.0); gSuites.setDouble(pSet, kLensSoft, 0.0);
                gSuites.setDouble(pSet, kLensVig, 0.0); gSuites.setDouble(pSet, kPrintToe, 0.0);
                gSuites.setDouble(pSet, kFilmGrain, 0.0); gSuites.setDouble(pSet, kGateWeave, 0.0);
                gSuites.setDouble(pSet, kFilmFlicker, 0.0); gSuites.setDouble(pSet, kFilmDust, 0.0);
            }
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kPunchPreset) == 0) {
        int pr = gSuites.getInt(pSet, kPunchPreset, time, 0);
        if (pr >= 1 && pr <= 5) {
            HostSuites::EditBracket eb(gSuites, pSet, "Punch Preset");
            if (pr == 1) {
                gSuites.setDouble(pSet, kColorPunch, 0.55); gSuites.setDouble(pSet, kPunchDensity, 0.40);
                gSuites.setDouble(pSet, kWetness, 0.48); gSuites.setDouble(pSet, kGrit, 0.10);
                gSuites.setDouble(pSet, kSweetness, 0.35);
            } else if (pr == 2) {
                gSuites.setDouble(pSet, kColorPunch, 0.38); gSuites.setDouble(pSet, kPunchDensity, 0.65);
                gSuites.setDouble(pSet, kWetness, 0.25); gSuites.setDouble(pSet, kGrit, 0.0);
                gSuites.setDouble(pSet, kSweetness, 0.20);
            } else if (pr == 3) {
                gSuites.setDouble(pSet, kColorPunch, 0.30); gSuites.setDouble(pSet, kPunchDensity, 0.35);
                gSuites.setDouble(pSet, kWetness, 0.18); gSuites.setDouble(pSet, kGrit, 0.55);
                gSuites.setDouble(pSet, kSweetness, -0.15);
            } else if (pr == 4) {
                gSuites.setDouble(pSet, kColorPunch, 0.28); gSuites.setDouble(pSet, kPunchDensity, 0.55);
                gSuites.setDouble(pSet, kWetness, 0.62); gSuites.setDouble(pSet, kGrit, 0.22);
                gSuites.setDouble(pSet, kSweetness, -0.55);
            } else if (pr == 5) {
                gSuites.setInt(pSet, kInputSpace, 0);
                gSuites.setDouble(pSet, kColorPunch, 0.42); gSuites.setDouble(pSet, kPunchDensity, 0.48);
                gSuites.setDouble(pSet, kWetness, 0.28); gSuites.setDouble(pSet, kGrit, 0.12);
                gSuites.setDouble(pSet, kSweetness, 0.15); gSuites.setDouble(pSet, kHiGuard, 0.92);
            }
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    return kOfxStatReplyDefault;
}

OfxStatus onRender(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    const auto tTotal0 = std::chrono::steady_clock::now();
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

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 5);
    const bool enableBeauty  = (gSuites.getInt(pSet, kEnableBeauty, time, 0) != 0);
    const bool enableLook    = (gSuites.getInt(pSet, kEnableLook, time, 1) != 0);
    const bool enablePunch   = (gSuites.getInt(pSet, kEnablePunch, time, 1) != 0);
    const bool enablePalette = (gSuites.getInt(pSet, kEnablePalette, time, 1) != 0);

    // 0. Read Beauty params
    BeautyParams bp;
    bp.skinEven     = static_cast<float>(gSuites.getDouble(pSet, kBeautySkinEven, time, 0.35));
    bp.blemishHeal  = static_cast<float>(gSuites.getDouble(pSet, kBeautyBlemish, time, 0.30));
    bp.underEye     = static_cast<float>(gSuites.getDouble(pSet, kBeautyUnderEye, time, 0.25));
    bp.toneEven     = static_cast<float>(gSuites.getDouble(pSet, kBeautyToneEven, time, 0.20));
    bp.poreKeep     = static_cast<float>(gSuites.getDouble(pSet, kBeautyPoreKeep, time, 0.65));
    bp.softGlow     = static_cast<float>(gSuites.getDouble(pSet, kBeautySoftGlow, time, 0.0));
    bp.aiPeopleOnly = (gSuites.getInt(pSet, kBeautyAiPpl, time, 1) != 0);
    bp.masterMix    = static_cast<float>(gSuites.getDouble(pSet, kBeautyMix, time, 1.0));

    // 1. Read Look params
    CinematicHazeParams hp;
    hp.exposureEV         = static_cast<float>(gSuites.getDouble(pSet, kExposureEV, time, 0.0));
    hp.wbTemp             = static_cast<float>(gSuites.getDouble(pSet, kWbTemp, time, 0.0));
    hp.wbTint             = static_cast<float>(gSuites.getDouble(pSet, kWbTint, time, 0.0));
    hp.depthNear          = static_cast<float>(gSuites.getDouble(pSet, kDepthNear, time, 0.18));
    hp.depthFar           = static_cast<float>(gSuites.getDouble(pSet, kDepthFar, time, 0.90));
    hp.hazeDensity        = static_cast<float>(gSuites.getDouble(pSet, kHazeDensity, time, 0.30));
    hp.sceneScatter       = static_cast<float>(gSuites.getDouble(pSet, kSceneScatter, time, 0.50));
    gSuites.getRGB(pSet, kHazeColor, time, hp.hazeColor[0], hp.hazeColor[1], hp.hazeColor[2]);
    hp.contrastSoften     = static_cast<float>(gSuites.getDouble(pSet, kContrastSoft, time, 0.20));
    hp.bgExposureEV       = static_cast<float>(gSuites.getDouble(pSet, kBgExposure, time, -0.15));
    hp.bloomAmount        = static_cast<float>(gSuites.getDouble(pSet, kBloomAmount, time, 0.35));
    hp.bloomThresh        = static_cast<float>(gSuites.getDouble(pSet, kBloomThresh, time, 0.70));
    hp.bloomSpread        = static_cast<float>(gSuites.getDouble(pSet, kBloomSpread, time, 1.0));
    hp.halationAmount     = static_cast<float>(gSuites.getDouble(pSet, kHalation, time, 0.20));
    hp.filmicRolloff      = static_cast<float>(gSuites.getDouble(pSet, kFilmicRoll, time, 0.60));
    hp.mediumFormatPop    = static_cast<float>(gSuites.getDouble(pSet, kMfPop, time, 0.0));
    hp.subtractiveDensity = static_cast<float>(gSuites.getDouble(pSet, kSubDensity, time, 0.0));
    hp.lensSoftness       = static_cast<float>(gSuites.getDouble(pSet, kLensSoft, time, 0.0));
    hp.lensVignette       = static_cast<float>(gSuites.getDouble(pSet, kLensVig, time, 0.0));
    hp.printToe           = static_cast<float>(gSuites.getDouble(pSet, kPrintToe, time, 0.0));
    hp.filmGrain          = static_cast<float>(gSuites.getDouble(pSet, kFilmGrain, time, 0.0));
    hp.grainSize          = static_cast<float>(gSuites.getDouble(pSet, kGrainSize, time, 1.25));
    hp.grainChroma        = static_cast<float>(gSuites.getDouble(pSet, kGrainChroma, time, 0.35));
    hp.gateWeave          = static_cast<float>(gSuites.getDouble(pSet, kGateWeave, time, 0.0));
    hp.filmFlicker        = static_cast<float>(gSuites.getDouble(pSet, kFilmFlicker, time, 0.0));
    hp.filmDust           = static_cast<float>(gSuites.getDouble(pSet, kFilmDust, time, 0.0));
    hp.masterMix          = static_cast<float>(gSuites.getDouble(pSet, kLookMix, time, 1.0));
    hp.frameSeed          = static_cast<int>(std::lround(time));

    // 2. Read Color Punch params
    ColorPunchParams cp;
    cp.inputSpace     = static_cast<InputSignalMode>(std::clamp(gSuites.getInt(pSet, kInputSpace, time, 1), 0, 2));
    cp.colorPunch     = static_cast<float>(gSuites.getDouble(pSet, kColorPunch, time, 0.35));
    cp.subDensity     = static_cast<float>(gSuites.getDouble(pSet, kPunchDensity, time, 0.30));
    cp.wetness        = static_cast<float>(gSuites.getDouble(pSet, kWetness, time, 0.20));
    cp.grit           = static_cast<float>(gSuites.getDouble(pSet, kGrit, time, 0.0));
    cp.sweetness      = static_cast<float>(gSuites.getDouble(pSet, kSweetness, time, 0.10));
    cp.highlightGuard = static_cast<float>(gSuites.getDouble(pSet, kHiGuard, time, 0.80));
    cp.protectSkin    = static_cast<float>(gSuites.getDouble(pSet, kProtectSkin, time, 0.55));
    cp.masterMix      = static_cast<float>(gSuites.getDouble(pSet, kPunchMix, time, 1.0));

    // 3. Read Palette params & solve/fetch cached LUT
    PaletteParams pp;
    const int methodIdx  = std::clamp(gSuites.getInt(pSet, kMethod, time, 0), 0, 2);
    const float guard    = static_cast<float>(gSuites.getDouble(pSet, kGamutGuard, time, 0.50));
    pp.method            = static_cast<PaletteMethod>(methodIdx);
    pp.lumaStrength      = static_cast<float>(gSuites.getDouble(pSet, kLumaStrength, time, 0.75));
    pp.chromaStrength    = static_cast<float>(gSuites.getDouble(pSet, kChromaStrength, time, 0.85));
    pp.gamutGuard        = guard;
    pp.protectPeople     = static_cast<float>(gSuites.getDouble(pSet, kPalProtPpl, time, 0.0));
    pp.masterMix         = static_cast<float>(gSuites.getDouble(pSet, kPalMix, time, 1.0));
    pp.skin.toneCorrect  = static_cast<float>(gSuites.getDouble(pSet, kSkinCorrect, time, 0.0));
    pp.skin.warmthRosy   = static_cast<float>(gSuites.getDouble(pSet, kSkinWarmRosy, time, 0.0));
    pp.skin.richness     = static_cast<float>(gSuites.getDouble(pSet, kSkinRichness, time, 0.0));
    pp.skin.uniformity   = static_cast<float>(gSuites.getDouble(pSet, kSkinUniformity, time, 0.0));
    pp.skin.lumaLift     = static_cast<float>(gSuites.getDouble(pSet, kSkinLumaLift, time, 0.0));
    pp.skin.aiPeopleOnly = (gSuites.getInt(pSet, kSkinAiOnly, time, 0) != 0);

    auto* data = getInstData(inst);
    Lut3D lut;
    bool palActive = false;
    if (enablePalette || viewMode == 4) {
        cv::Mat refRgb32f;
        OfxImageClipHandle refClip = nullptr;
        if (gSuites.effect->clipGetHandle(inst, kRefClipName, &refClip, nullptr) == kOfxStatOK && refClip) {
            OfxPropertySetHandle rcp = nullptr; int connected = 0;
            if (gSuites.effect->clipGetPropertySet(refClip, &rcp) == kOfxStatOK && rcp)
                gSuites.prop->propGetInt(rcp, kOfxImageClipPropConnected, 0, &connected);
            if (connected) {
                OfxPropertySetHandle refImg = nullptr;
                if (gSuites.effect->clipGetImage(refClip, time, nullptr, &refImg) == kOfxStatOK && refImg) {
                    void* rPtr = nullptr; int rRB = 0, rB[4] = {0}; char* rDepth = nullptr;
                    gSuites.prop->propGetPointer(refImg, kOfxImagePropData, 0, &rPtr);
                    gSuites.prop->propGetInt(refImg, kOfxImagePropRowBytes, 0, &rRB);
                    gSuites.prop->propGetIntN(refImg, kOfxImagePropBounds, 4, rB);
                    gSuites.prop->propGetString(refImg, kOfxImageEffectPropPixelDepth, 0, &rDepth);
                    PixelDepth rpd = parsePixelDepth(rDepth);
                    int rw = rB[2] - rB[0], rh = rB[3] - rB[1];
                    if (rPtr && rw > 0 && rh > 0 && rpd != PixelDepth::Unknown) {
                        cv::Mat rLum;
                        downsampleOfxToBase(static_cast<const uint8_t*>(rPtr), rRB, rpd, rw, rh, flipY, 128, refRgb32f, rLum);
                    }
                    gSuites.effect->clipReleaseImage(refImg);
                }
            }
        }
        if (refRgb32f.empty()) {
            std::string refPath = gSuites.getString(pSet, kRefPath);
            if (!refPath.empty() && data) {
                std::error_code ec;
                int64_t mtime = fs::exists(refPath, ec)
                    ? static_cast<int64_t>(fs::last_write_time(refPath, ec).time_since_epoch().count()) : 0;
                std::lock_guard<std::mutex> lk(data->mtx);
                if (data->cachedRefPath != refPath || data->cachedRefMtime != mtime || data->cachedRefImg.empty()) {
                    std::string err;
                    data->cachedRefImg = loadReferenceImage(refPath, 512, &err);
                    data->cachedRefPath = refPath;
                    data->cachedRefMtime = mtime;
                }
                refRgb32f = data->cachedRefImg;
            }
        }

        if (!refRgb32f.empty()) {
            palActive = (pp.masterMix > 0.001f);
            const int guardQ = static_cast<int>(std::lround(guard * 100.0f));
            const bool lockSrc = (gSuites.getInt(pSet, kLockSource, time, 1) != 0);
            const uint64_t refH = hashSmallRgb(refRgb32f);
            bool needThumb = true;
            if (data && lockSrc) { std::lock_guard<std::mutex> lk(data->mtx); needThumb = !data->hasLockedSrc; }
            cv::Mat thumbRgb, thumbLum;
            if (needThumb) downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, 64, thumbRgb, thumbLum);
            if (data) {
                std::lock_guard<std::mutex> lk(data->mtx);
                cv::Mat sampleSrc; uint64_t srcH = 0;
                if (lockSrc) {
                    if (!data->hasLockedSrc) {
                        data->lockedSrcThumb = thumbRgb;
                        data->lockedSrcHash = hashSmallRgb(thumbRgb);
                        data->hasLockedSrc = true;
                    }
                    sampleSrc = data->lockedSrcThumb; srcH = data->lockedSrcHash;
                } else {
                    sampleSrc = thumbRgb; srcH = hashSmallRgb(thumbRgb);
                }
                if (!data->cachedLut.valid() || data->lutKeySrcHash != srcH || data->lutKeyRefHash != refH ||
                    data->lutKeyMethod != methodIdx || data->lutKeyGuardQ != guardQ) {
                    data->cachedLut = solvePaletteLut(sampleSrc, refRgb32f, static_cast<PaletteMethod>(methodIdx), guard, 17);
                    data->lutKeySrcHash = srcH; data->lutKeyRefHash = refH;
                    data->lutKeyMethod = methodIdx; data->lutKeyGuardQ = guardQ;
                }
                lut = data->cachedLut;
            } else {
                lut = solvePaletteLut(thumbRgb, refRgb32f, static_cast<PaletteMethod>(methodIdx), guard, 17);
            }
        } else if (pp.skin.isActive() || viewMode == 4) {
            palActive = (pp.masterMix > 0.001f || viewMode == 4);
            lut = buildIdentityLut(17);
        }
    }

    const bool beautyActive = enableBeauty && !bp.isNoOp();
    const bool lookActive = enableLook && !isCinematicHazeNoOp(hp);
    const bool punchActive = enablePunch && (cp.masterMix > 0.001f) &&
                             (cp.colorPunch > 0.001f || cp.subDensity > 0.001f || cp.wetness > 0.001f ||
                              cp.grit > 0.001f || std::fabs(cp.sweetness) > 0.001f || cp.highlightGuard > 0.001f);

    if ((viewMode == 0 || viewMode == 1) && !beautyActive && !lookActive && !punchActive && !palActive) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    // Determine AI requirements cleanly (skip AI completely if disabled!)
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 4);
    const int qIdx = std::clamp(gSuites.getInt(pSet, kDepthQual, time, 2), 0, 3);
    static constexpr int kDepthRes[4] = {252, 364, 504, 644};
    const int depthLong = kDepthRes[qIdx];
    const auto backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
    const std::string modelsDir = gSuites.getString(pSet, kModelsDir);
    const int frameIdx = static_cast<int>(std::lround(time));
    const int frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
    const float edgeSnap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
    const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
    const int lookProtPpl = (maskMode <= 1 && gSuites.getInt(pSet, kLookProtPpl, time, 0) != 0) ? 1 : 0;

    const bool needLookAi = (maskMode != 4) &&
                            ((viewMode == 2) ||
                             (lookActive && (hp.hazeDensity > 0.001f || std::fabs(hp.bgExposureEV) > 0.001f ||
                                             hp.contrastSoften > 0.001f || hp.mediumFormatPop > 0.001f)));
    const bool needPalPplAi = (palActive && (pp.protectPeople > 0.001f || (pp.skin.aiPeopleOnly && pp.skin.isActive()))) ||
                              (viewMode == 4 && pp.skin.aiPeopleOnly) ||
                              ((beautyActive || viewMode == 5) && bp.aiPeopleOnly);

    const bool needFaceAi = (beautyActive || viewMode == 5) &&
                            !KinemaCore::resolveModelPath(ModelKind::FaceDetect, modelsDir, {}).empty() &&
                            !KinemaCore::resolveModelPath(ModelKind::FaceLandmarks, modelsDir, {}).empty();

    int aiLongSide = 0;
    if (needLookAi) {
        aiLongSide = (maskMode == 3) ? 1024 : ((maskMode == 2) ? 640 : std::max(252, depthLong));
    }
    if (needPalPplAi) {
        aiLongSide = std::max(aiLongSide, 384);
    }
    if (needFaceAi) {
        aiLongSide = std::max(aiLongSide, 640);
    }

    auto fetchAllAi = [&](const cv::Mat& smallRgb, const cv::Mat& smallLuma,
                          cv::Mat& outLookMatte, cv::Mat& outPeopleMatte, cv::Mat& outFaceMask) {
        const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);

        // Fetch 468-pt anatomical Face Beauty mask if Beauty is active
        if (needFaceAi) {
            FaceBeautyMaskOutput fm = KinemaCore::instance().getOrInferFaceBeautyMask(
                smallRgb, smallLuma, modelsDir, backend, frameIdx, frameStride);
            if (fm.ok && !fm.maskRgb32f.empty()) outFaceMask = fm.maskRgb32f;
        }

        // Fetch shared People matte once if either Palette or Look Protect People needs it!
        if (needPalPplAi || (needLookAi && lookProtPpl)) {
            bool hit = false;
            if (data) {
                std::lock_guard<std::mutex> lk(data->mtx);
                if (!data->cachedPeopleMatte.empty() && data->pplFrameIdx == frameIdx && data->pplHash == fHash) {
                    outPeopleMatte = data->cachedPeopleMatte;
                    hit = true;
                }
            }
            if (!hit) {
                InferenceRequest pReq;
                pReq.kind = ModelKind::VideoHuman;
                pReq.backend = backend;
                pReq.modelsDir = modelsDir;
                pReq.depthLongSide = 384;
                pReq.frameIndex = frameIdx;
                pReq.frameStride = frameStride;
                InferenceOutput pInf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, pReq);
                if (pInf.ok && !pInf.matte32f.empty()) {
                    outPeopleMatte = pInf.matte32f;
                    if (data) {
                        std::lock_guard<std::mutex> lk(data->mtx);
                        data->cachedPeopleMatte = outPeopleMatte;
                        data->pplFrameIdx = frameIdx;
                        data->pplHash = fHash;
                    }
                }
            }
        }

        if (needLookAi) {
            InferenceRequest req;
            req.kind = (maskMode == 2) ? ModelKind::VideoHuman : ((maskMode == 3) ? ModelKind::Subject : ModelKind::Depth);
            req.backend = backend;
            req.modelsDir = modelsDir;
            req.depthLongSide = (maskMode == 2) ? 384 : depthLong;
            req.frameIndex = frameIdx;
            req.frameStride = frameStride;
            const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
            const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, "");
            const std::string sig = KinemaCore::buildSignature(req, resolved);

            bool hit = false;
            if (data) {
                std::lock_guard<std::mutex> lk(data->mtx);
                if (!data->cachedLookMatte.empty() &&
                    data->lookFrameIdx == frameIdx && data->lookHash == fHash &&
                    data->lookSig == sig && data->lookTempQ == tempQ &&
                    data->lookProtPpl == lookProtPpl && data->lookMaskMode == maskMode) {
                    outLookMatte = data->cachedLookMatte;
                    hit = true;
                }
            }
            if (!hit) {
                cv::Mat raw;
                if (maskMode == 2 && !outPeopleMatte.empty()) {
                    raw = outPeopleMatte; // Reuse already-computed People matte in 0ms!
                } else {
                    InferenceOutput inf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
                    if (inf.ok && !inf.matte32f.empty()) raw = inf.matte32f;
                }
                if (!raw.empty()) {
                    cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, frameIdx, raw, tempS, smallLuma);
                    if (maskMode == 0) stable = simplifyDepthCinemaPlanes(stable);
                    else if (maskMode == 2 || maskMode == 3) stable = 1.0f - stable;
                    if (lookProtPpl && !outPeopleMatte.empty()) {
                        cv::Mat pplRs;
                        if (outPeopleMatte.size() == stable.size()) pplRs = outPeopleMatte;
                        else cv::resize(outPeopleMatte, pplRs, stable.size(), 0.0, 0.0, cv::INTER_LINEAR);
                        stable = stable.mul(1.0f - pplRs * 0.92f);
                    }
                    outLookMatte = stable;
                    if (data) {
                        std::lock_guard<std::mutex> lk(data->mtx);
                        data->lookFrameIdx = frameIdx; data->lookHash = fHash; data->lookSig = sig;
                        data->lookTempQ = tempQ; data->lookProtPpl = lookProtPpl; data->lookMaskMode = maskMode;
                        data->cachedLookMatte = stable;
                    }
                }
            }
        }
    };

    // PRIMARY 1-PASS VRAM GPU PATH (Look -> Color Punch -> Palette in ~0.65ms VRAM!)
    if (backend != ComputeBackend::CpuOnly) {
        double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
        if (KinemaGL::instance().renderStudioCpuOffload(
                static_cast<const uint8_t*>(srcPtr), srcRB,
                static_cast<uint8_t*>(dstPtr), dstRB,
                pd, w, h, flipY,
                lookActive || viewMode == 2 || viewMode == 3, hp, edgeSnap,
                punchActive, cp,
                palActive, lut, pp, edgeSnap,
                viewMode, aiLongSide, fetchAllAi,
                &upMs, &aiMs, &gpuMs, &rdMs,
                beautyActive || viewMode == 5, &bp)) {
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tTotal0).count();
            const char* dTag = (pd == PixelDepth::Float32) ? "F32" : (pd == PixelDepth::Short16 ? "U16" : "U8");
            char buf[256];
            std::snprintf(buf, sizeof(buf), "GPU(EGL) %.1fms [up %.1f + AI %.1f + gpu %.1f + rd %.1f] %dx%d %s",
                          totMs, upMs, aiMs, gpuMs, rdMs, w, h, dTag);
            if (std::getenv("KINEMA_DIAG_LOG")) {
                if (FILE* f = std::fopen("/tmp/kinema_diag.txt", "a")) {
                    std::fprintf(f, "[Studio] %s\n", buf);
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
    cv::Mat cur = rgb32f;
    cv::Mat lookMatte, peopleMatte, faceMask;
    if (aiLongSide > 0) {
        cv::Mat sRgb, sLum;
        downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, aiLongSide, sRgb, sLum);
        fetchAllAi(sRgb, sLum, lookMatte, peopleMatte, faceMask);
    }
    if (beautyActive) {
        cv::Mat fullP = peopleMatte.empty() ? cv::Mat() : refineMatteWithGuide(peopleMatte, luma32f, edgeSnap);
        cur = renderBeauty(cur, bp, 0, fullP, faceMask);
    }
    if (lookActive) {
        cv::Mat fullD = lookMatte.empty() ? cv::Mat() : refineMatteWithGuide(lookMatte, luma32f, edgeSnap);
        cur = renderCinematicHaze(cur, fullD, hp);
    }
    if (punchActive) cur = renderColorPunch(cur, cp);
    if (palActive && lut.valid()) {
        cv::Mat fullP = peopleMatte.empty() ? cv::Mat() : refineMatteWithGuide(peopleMatte, luma32f, edgeSnap);
        cur = applyPaletteLut(cur, lut, pp, fullP);
    }
    floatFramesToOfx(cur, alpha32f, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h, flipY);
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

OfxPlugin* getStudioPlugin() { return &gPlugin; }

} // namespace kinema
