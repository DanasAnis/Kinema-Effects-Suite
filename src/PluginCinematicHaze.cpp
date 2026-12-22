#include "KinemaBakeHelper.h"
#include "KinemaCore.h"
#include "KinemaGL.h"
#include "KinemaGrading.h"
#include "KinemaMatte.h"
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

constexpr const char* kName      = "Kinema Look";
constexpr const char* kShortName = "KinemaLook";
constexpr const char* kLongName  = "Kinema Look - AI Depth Atmosphere, Medium Format Optics & Analog Film";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.Look";

constexpr const char* kFormatPreset   = "formatPreset";
constexpr const char* kMaskSource     = "maskSource";
constexpr const char* kExposureEV     = "exposureEV";
constexpr const char* kWbTemp         = "wbTemp";
constexpr const char* kWbTint         = "wbTint";
constexpr const char* kProtectPeople  = "protectPeople";
constexpr const char* kDepthNear     = "depthNear";
constexpr const char* kDepthFar      = "depthFar";
constexpr const char* kHazeDensity   = "hazeDensity";
constexpr const char* kSceneScatter  = "sceneScatter";
constexpr const char* kHazeColor     = "hazeColor";
constexpr const char* kContrastSoft  = "contrastSoften";
constexpr const char* kBgExposure    = "bgExposureEV";

constexpr const char* kBloomAmount   = "bloomAmount";
constexpr const char* kBloomThresh   = "bloomThresh";
constexpr const char* kBloomSpread   = "bloomSpread";
constexpr const char* kHalation      = "halationAmount";
constexpr const char* kFilmicRoll    = "filmicRolloff";
constexpr const char* kMfPop         = "mediumFormatPop";
constexpr const char* kSubDensity    = "subtractiveDensity";
constexpr const char* kLensSoft      = "lensSoftness";
constexpr const char* kLensVig       = "lensVignette";
constexpr const char* kPrintToe      = "printToe";
constexpr const char* kFilmGrain     = "filmGrain";
constexpr const char* kGrainSize     = "grainSize";
constexpr const char* kGrainChroma   = "grainChroma";
constexpr const char* kGateWeave     = "gateWeave";
constexpr const char* kFilmFlicker   = "filmFlicker";
constexpr const char* kFilmDust      = "filmDust";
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

struct LookInstanceData {
    std::mutex mtx;
    // Instant refined depth cache (0ms Guided Filter + Temporal Blend on slider drags!)
    int      depthFrameIdx = -999999;
    uint64_t depthFrameHash = 0;
    int      depthW = 0, depthH = 0;
    std::string depthSig;
    int      depthTempQ = -1;
    int      depthSnapQ = -1;
    int      depthProtectPpl = -1;
    int      depthMaskMode = -1;
    cv::Mat  cachedEffDepth;

    // Compact GuidedCoeffs cache for Zero-Copy Direct 4K CPU path (0ms AI + 0ms Guided on slider drags!)
    int          gcFrameIdx = -999999;
    uint64_t     gcFrameHash = 0;
    std::string  gcSig;
    int          gcTempQ = -1;
    int          gcSnapQ = -1;
    int          gcProtectPpl = -1;
    int          gcMaskMode = -1;
    GuidedCoeffs cachedGuided;

    // Tiny model-resolution raw matte cache for OpenGL GPU path (0ms AI on slider drags!)
    bool     glAttached = false;
    int      glFrameIdx = -999999;
    uint64_t glFrameHash = 0;
    std::string glSig;
    int      glTempQ = -1;
    int      glProtectPpl = -1;
    int      glMaskMode = -1;
    cv::Mat  glCachedRawMatte;

    std::chrono::steady_clock::time_point lastDiagTs{};
    int      diagLines = 0;

    // Bloom Pyramid & Medium Format Low-Pass cache
    CinematicHazeCache hazeCache;
};

void recordLookDiag(LookInstanceData* instData, OfxParamSetHandle pSet, const std::string& msg) {
    const auto now = std::chrono::steady_clock::now();
    bool shouldWrite = true;
    if (instData) {
        std::lock_guard<std::mutex> lk(instData->mtx);
        if (instData->diagLines >= 10 &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - instData->lastDiagTs).count() < 2000) {
            shouldWrite = false;
        } else {
            instData->lastDiagTs = now;
            instData->diagLines++;
        }
    }
    if (!shouldWrite) return;
    gSuites.setString(pSet, kStatus, msg);
    if (std::getenv("KINEMA_DIAG_LOG")) {
        if (FILE* f = std::fopen("/tmp/kinema_diag.txt", "a")) {
            std::fprintf(f, "[Look] %s\n", msg.c_str());
            std::fclose(f);
        }
    }
}

LookInstanceData* getInstData(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<LookInstanceData*>(ptr);
}

InferenceRequest readDepthReq(OfxParamSetHandle pSet, double time) {
    InferenceRequest r;
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 4);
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
        "Kinema Look: AI 3D Depth atmospheric light scatter, 3-scale optical bloom, 35mm warm halation, "
        "Medium Format depth-weighted presence/optics, and analog celluloid grain, weave & flicker.");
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
    gSuites.prop->propSetString(props, kOfxImageEffectPropOpenGLRenderSupported, 0, "true");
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

    constexpr const char* kGrpAtmo = "grpAtmosphere";
    constexpr const char* kGrpGlow = "grpBloomHalation";
    constexpr const char* kGrpFilm = "grpMediumFormatFilm";
    constexpr const char* kGrpAI   = "grpAICache";

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kFormatPreset, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Preset");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "One-click starting character for Medium Format optics or Analog Celluloid (updates sliders below)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Custom / Clean");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "65mm Medium Format");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "35mm Cinema Stock");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "16mm Indie Film");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Vintage Soft Portrait");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kMaskSource, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Mask / Depth");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "Choose Cinema Planes (low-flicker depth), Full 3D Depth, fast AI People cutout, AI Subject cutout, or Off (zero AI)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "3D Depth (Cinema Planes)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "3D Depth (Full)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "AI People (Fast Video)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "AI Subject (BiRefNet)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Off (Optics & Film Only)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineDouble(pSet, kExposureEV, "Exposure",
                         "Highlight-safe filmic exposure (EV): cleanly lifts shadows and opens midtones via a photographic H&D curve without blowing out highlights",
                         0.0, -2.5, 2.5, -2.0, 2.0, true);
    gSuites.defineDouble(pSet, kWbTemp, "White Balance",
                         "Filmic cinema CTO/CTB optical color temperature (-1 = cool moonlight tungsten, +1 = warm golden cinema) with clean highlight-white protection",
                         0.0, -1.0, 1.0, -1.0, 1.0, true);
    gSuites.defineDouble(pSet, kWbTint, "WB Tint",
                         "Filmic CC Green <-> Rosy Magenta optical balance (fixes fluorescent/LED casts)",
                         0.0, -1.0, 1.0, -1.0, 1.0, true);

    gSuites.defineBool(pSet, kProtectPeople, "Protect People",
                       "Keep foreground people crisp via AI EoMT-S while haze wraps cleanly behind them", 0);
    gSuites.defineDouble(pSet, kMasterMix, "Mix", "Blend original vs final Kinema Look", 1.0, 0.0, 1.0, 0.0, 1.0, true);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Final Look");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Depth / Mask");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Bloom & Halation");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Split Before / After");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineGroup(pSet, kGrpAtmo, "Atmosphere", true, "AI 3D Depth haze & light scatter");
    gSuites.defineDouble(pSet, kDepthNear,    "Near Clear",  "Depth below this stays crystal clear", 0.18, 0.0, 0.95, 0.0, 0.9, true, kGrpAtmo);
    gSuites.defineDouble(pSet, kDepthFar,     "Far Haze",    "Depth above this gets full atmosphere", 0.90, 0.05, 1.5, 0.1, 1.2, true, kGrpAtmo);
    gSuites.defineDouble(pSet, kHazeDensity,  "Haze",        "Beer-Lambert optical fog density", 0.38, 0.0, 1.0, 0.0, 1.0, true, kGrpAtmo);
    gSuites.defineDouble(pSet, kSceneScatter, "Scatter",     "Bright windows/lamps illuminate surrounding haze", 0.55, 0.0, 1.0, 0.0, 1.0, true, kGrpAtmo);
    gSuites.defineRGB(pSet, kHazeColor,       "Haze Tint",   "Base atmospheric tint", 0.76, 0.84, 0.93, kGrpAtmo);
    gSuites.defineDouble(pSet, kContrastSoft, "Soften",      "Reduce distant contrast through atmosphere", 0.25, 0.0, 1.0, 0.0, 1.0, true, kGrpAtmo);
    gSuites.defineDouble(pSet, kBgExposure,   "Bg EV",       "Darken or lift hazy background (EV)", -0.25, -3.0, 2.0, -2.0, 1.5, true, kGrpAtmo);

    gSuites.defineGroup(pSet, kGrpGlow, "Bloom & Halation", true, "Multi-scale optical bloom & 35mm warm film halation");
    gSuites.defineDouble(pSet, kBloomAmount,  "Bloom",       "3-scale optical highlight glow", 0.55, 0.0, 2.0, 0.0, 1.5, true, kGrpGlow);
    gSuites.defineDouble(pSet, kBloomThresh,  "Threshold",   "Luminance cutoff for bloom & halation", 0.68, 0.2, 0.98, 0.3, 0.98, true, kGrpGlow);
    gSuites.defineDouble(pSet, kBloomSpread,  "Spread",      "Radius multiplier for optical glow", 1.0, 0.25, 2.5, 0.3, 2.0, true, kGrpGlow);
    gSuites.defineDouble(pSet, kHalation,     "Halation",    "Warm 35mm red-orange film halation around bright edges", 0.25, 0.0, 1.5, 0.0, 1.0, true, kGrpGlow);
    gSuites.defineDouble(pSet, kFilmicRoll,   "Roll-Off",    "Soft cinema highlight shoulder", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpGlow);

    gSuites.defineGroup(pSet, kGrpFilm, "Medium Format & Film", false, "Medium format 3D optics & analog celluloid texture");
    gSuites.defineDouble(pSet, kMfPop,        "3D Pop",        "Depth-weighted medium format micro-presence & silky background falloff", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpFilm);
    gSuites.defineDouble(pSet, kSubDensity,   "Dye Density",   "Photochemical subtractive color density (rich deep hues)", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpFilm);
    gSuites.defineDouble(pSet, kLensSoft,     "Edge Softness", "Subtle radial corner softness & lateral micro chromatic aberration", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpFilm);
    gSuites.defineDouble(pSet, kLensVig,      "Vignette",      "Natural cos^4 medium-format / cinema lens illumination falloff", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpFilm);
    gSuites.defineDouble(pSet, kPrintToe,     "Print Toe",     "Soft matte analog black floor instead of sterile digital zero", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpFilm);
    gSuites.defineDouble(pSet, kFilmGrain,    "Grain",         "Multi-scale celluloid film grain with H&D tonal curve", 0.0, 0.0, 0.08, 0.0, 0.04, false, kGrpFilm);
    gSuites.defineDouble(pSet, kGrainSize,    "Grain Size",    "0 = Off, 0.8 = fine 65mm, 1.25 = 35mm cinema, 2.1 = 16mm", 1.25, 0.0, 2.5, 0.0, 2.3, false, kGrpFilm);
    gSuites.defineDouble(pSet, kGrainChroma,  "Grain Chroma",  "0 = B&W silver halide, 0.35 = 35mm color neg, 1.0 = vivid dye clouds", 0.35, 0.0, 1.0, 0.0, 1.0, false, kGrpFilm);
    gSuites.defineDouble(pSet, kGateWeave,    "Gate Weave",    "Subtle deterministic mechanical film gate micro-drift", 0.0, 0.0, 1.0, 0.0, 1.0, false, kGrpFilm);
    gSuites.defineDouble(pSet, kFilmFlicker,  "Flicker",       "Subtle organic low-frequency shutter/lamp exposure breathing", 0.0, 0.0, 1.0, 0.0, 1.0, false, kGrpFilm);
    gSuites.defineDouble(pSet, kFilmDust,     "Dust & Fibers", "Sparse 1-frame organic film dust specks and micro-hairs", 0.0, 0.0, 1.0, 0.0, 1.0, false, kGrpFilm);

    defineBakeParams(gSuites, pSet, "3D Depth");

    gSuites.defineGroup(pSet, kGrpAI, "AI & Cache", false, "Model folder, GPU backend, depth quality & cache settings");
    const std::string defDir = KinemaCore::defaultModelsDir();
    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kModelsDir, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Models");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "Folder containing .onnx models (shared across all Kinema effects)");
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
    gSuites.defineDouble(pSet, kEdgeSnap, "Edge Snap", "Fast guided filter snapping depth to crisp video edges", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpAI);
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

    if (std::strcmp(name, kFormatPreset) == 0) {
        int preset = gSuites.getInt(pSet, kFormatPreset, time, 0);
        if (preset >= 1 && preset <= 4) {
            HostSuites::EditBracket edit(gSuites, pSet, "Apply Kinema Look Preset");
            if (preset == 1) {
                // 65mm Medium Format Cinema: sculptural 3D pop, silky falloff, fine grain, natural vignette
                gSuites.setDouble(pSet, kMfPop,       0.58);
                gSuites.setDouble(pSet, kSubDensity,  0.32);
                gSuites.setDouble(pSet, kLensSoft,    0.22);
                gSuites.setDouble(pSet, kLensVig,     0.32);
                gSuites.setDouble(pSet, kPrintToe,    0.10);
                gSuites.setDouble(pSet, kFilmGrain,   0.008);
                gSuites.setDouble(pSet, kGrainSize,   0.85);
                gSuites.setDouble(pSet, kGrainChroma, 0.22);
                gSuites.setDouble(pSet, kGateWeave,   0.0);
                gSuites.setDouble(pSet, kFilmFlicker, 0.0);
                gSuites.setDouble(pSet, kFilmDust,    0.0);
                gSuites.setDouble(pSet, kHalation,    0.18);
                gSuites.setDouble(pSet, kFilmicRoll,  0.78);
            } else if (preset == 2) {
                // 35mm Kodak Motion Picture: warm halation, rich subtractive dyes, classic 35mm grain & subtle weave
                gSuites.setDouble(pSet, kMfPop,       0.20);
                gSuites.setDouble(pSet, kSubDensity,  0.48);
                gSuites.setDouble(pSet, kLensSoft,    0.28);
                gSuites.setDouble(pSet, kLensVig,     0.36);
                gSuites.setDouble(pSet, kPrintToe,    0.22);
                gSuites.setDouble(pSet, kFilmGrain,   0.018);
                gSuites.setDouble(pSet, kGrainSize,   1.30);
                gSuites.setDouble(pSet, kGrainChroma, 0.38);
                gSuites.setDouble(pSet, kGateWeave,   0.18);
                gSuites.setDouble(pSet, kFilmFlicker, 0.16);
                gSuites.setDouble(pSet, kFilmDust,    0.05);
                gSuites.setDouble(pSet, kHalation,    0.42);
                gSuites.setDouble(pSet, kFilmicRoll,  0.75);
            } else if (preset == 3) {
                // 16mm Indie Celluloid: organic clumps, noticeable gate weave/flicker, dust & matte print toe
                gSuites.setDouble(pSet, kMfPop,       0.08);
                gSuites.setDouble(pSet, kSubDensity,  0.55);
                gSuites.setDouble(pSet, kLensSoft,    0.45);
                gSuites.setDouble(pSet, kLensVig,     0.48);
                gSuites.setDouble(pSet, kPrintToe,    0.38);
                gSuites.setDouble(pSet, kFilmGrain,   0.032);
                gSuites.setDouble(pSet, kGrainSize,   2.05);
                gSuites.setDouble(pSet, kGrainChroma, 0.50);
                gSuites.setDouble(pSet, kGateWeave,   0.42);
                gSuites.setDouble(pSet, kFilmFlicker, 0.35);
                gSuites.setDouble(pSet, kFilmDust,    0.25);
                gSuites.setDouble(pSet, kHalation,    0.55);
                gSuites.setDouble(pSet, kFilmicRoll,  0.82);
            } else if (preset == 4) {
                // Vintage Soft Portrait: dreamy corner softness, soft bloom, medium format presence, delicate grain
                gSuites.setDouble(pSet, kMfPop,       0.42);
                gSuites.setDouble(pSet, kSubDensity,  0.26);
                gSuites.setDouble(pSet, kLensSoft,    0.58);
                gSuites.setDouble(pSet, kLensVig,     0.42);
                gSuites.setDouble(pSet, kPrintToe,    0.28);
                gSuites.setDouble(pSet, kFilmGrain,   0.012);
                gSuites.setDouble(pSet, kGrainSize,   1.05);
                gSuites.setDouble(pSet, kGrainChroma, 0.25);
                gSuites.setDouble(pSet, kGateWeave,   0.08);
                gSuites.setDouble(pSet, kFilmFlicker, 0.08);
                gSuites.setDouble(pSet, kFilmDust,    0.0);
                gSuites.setDouble(pSet, kHalation,    0.32);
                gSuites.setDouble(pSet, kFilmicRoll,  0.85);
            }
            gSuites.bumpInt(pSet, kRefreshRev);
        }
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

OfxStatus onRenderGL(OfxImageEffectHandle inst, OfxPropertySetHandle /*inArgs*/,
                     OfxParamSetHandle pSet, double time,
                     OfxImageClipHandle srcClip, OfxImageClipHandle dstClip,
                     std::string& outFailReason) {
    const auto tStart = std::chrono::steady_clock::now();
    if (!gSuites.gl || !gSuites.gl->clipLoadTexture || !gSuites.gl->clipFreeTexture) {
        outFailReason = "no-gl-suite";
        return kOfxStatGLRenderFailed;
    }
    if (!KinemaGL::instance().hasCurrentContext()) {
        outFailReason = "no-gl-ctx";
        return kOfxStatGLRenderFailed;
    }

    OfxPropertySetHandle srcTexH = nullptr, dstTexH = nullptr;
    if (gSuites.gl->clipLoadTexture(srcClip, time, nullptr, nullptr, &srcTexH) != kOfxStatOK || !srcTexH) {
        outFailReason = "src-loadTex-fail";
        return kOfxStatGLRenderFailed;
    }
    if (gSuites.gl->clipLoadTexture(dstClip, time, nullptr, nullptr, &dstTexH) != kOfxStatOK || !dstTexH) {
        gSuites.gl->clipFreeTexture(srcTexH);
        outFailReason = "dst-loadTex-fail";
        return kOfxStatGLRenderFailed;
    }

    auto freeBoth = [&]() {
        gSuites.gl->clipFreeTexture(srcTexH);
        gSuites.gl->clipFreeTexture(dstTexH);
    };

    int srcIdx = 0, srcTgt = 0, dstIdx = 0, dstTgt = 0;
    int sB[4] = {0}, dB[4] = {0};
    gSuites.prop->propGetInt(srcTexH, kOfxImageEffectPropOpenGLTextureIndex, 0, &srcIdx);
    gSuites.prop->propGetInt(srcTexH, kOfxImageEffectPropOpenGLTextureTarget, 0, &srcTgt);
    gSuites.prop->propGetIntN(srcTexH, kOfxImagePropBounds, 4, sB);
    gSuites.prop->propGetInt(dstTexH, kOfxImageEffectPropOpenGLTextureIndex, 0, &dstIdx);
    gSuites.prop->propGetInt(dstTexH, kOfxImageEffectPropOpenGLTextureTarget, 0, &dstTgt);
    gSuites.prop->propGetIntN(dstTexH, kOfxImagePropBounds, 4, dB);

    const int w = std::min(sB[2] - sB[0], dB[2] - dB[0]);
    const int h = std::min(sB[3] - sB[1], dB[3] - dB[1]);
    if (srcIdx <= 0 || w <= 0 || h <= 0) {
        freeBoth();
        outFailReason = "bad-gl-tex";
        return kOfxStatGLRenderFailed;
    }

    GlTexInfo srcInfo{static_cast<uint32_t>(srcIdx), static_cast<uint32_t>(srcTgt), w, h};
    GlTexInfo dstInfo{static_cast<uint32_t>(std::max(0, dstIdx)), static_cast<uint32_t>(dstTgt), w, h};

    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 3);
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 4);

    CinematicHazeParams hp;
    hp.exposureEV         = static_cast<float>(gSuites.getDouble(pSet, kExposureEV, time, 0.0));
    hp.wbTemp             = static_cast<float>(gSuites.getDouble(pSet, kWbTemp, time, 0.0));
    hp.wbTint             = static_cast<float>(gSuites.getDouble(pSet, kWbTint, time, 0.0));
    hp.depthNear          = static_cast<float>(gSuites.getDouble(pSet, kDepthNear, time, 0.18));
    hp.depthFar           = static_cast<float>(gSuites.getDouble(pSet, kDepthFar, time, 0.90));
    hp.hazeDensity        = static_cast<float>(gSuites.getDouble(pSet, kHazeDensity, time, 0.38));
    hp.sceneScatter       = static_cast<float>(gSuites.getDouble(pSet, kSceneScatter, time, 0.55));
    gSuites.getRGB(pSet, kHazeColor, time, hp.hazeColor[0], hp.hazeColor[1], hp.hazeColor[2]);
    hp.contrastSoften     = static_cast<float>(gSuites.getDouble(pSet, kContrastSoft, time, 0.25));
    hp.bgExposureEV       = static_cast<float>(gSuites.getDouble(pSet, kBgExposure, time, -0.25));
    hp.bloomAmount        = static_cast<float>(gSuites.getDouble(pSet, kBloomAmount, time, 0.55));
    hp.bloomThresh        = static_cast<float>(gSuites.getDouble(pSet, kBloomThresh, time, 0.68));
    hp.bloomSpread        = static_cast<float>(gSuites.getDouble(pSet, kBloomSpread, time, 1.0));
    hp.halationAmount     = static_cast<float>(gSuites.getDouble(pSet, kHalation, time, 0.25));
    hp.filmicRolloff      = static_cast<float>(gSuites.getDouble(pSet, kFilmicRoll, time, 0.65));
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
    hp.masterMix          = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));

    if (hp.filmDust > 0.001f && hp.masterMix > 0.001f) {
        freeBoth();
        outFailReason = "dust-cpu";
        return kOfxStatGLRenderFailed;
    }

    auto* instData = getInstData(inst);
    if ((viewMode == 0 || viewMode == 3) && isCinematicHazeNoOp(hp)) {
        bool ok = KinemaGL::instance().renderPassThrough(srcInfo, dstInfo);
        freeBoth();
        if (!ok) { outFailReason = "gl-passthru-fail"; return kOfxStatGLRenderFailed; }
        recordLookDiag(instData, pSet, "GPU(GL) PassThrough " + std::to_string(w) + "x" + std::to_string(h));
        return kOfxStatOK;
    }

    InferenceRequest req = readDepthReq(pSet, time);
    hp.frameSeed = req.frameIndex;
    const float snap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));

    const bool needsDepth = (maskMode != 4) &&
                            ((viewMode == 1) ||
                             (hp.hazeDensity > 0.001f) ||
                             (std::fabs(hp.bgExposureEV) > 0.001f) ||
                             (hp.contrastSoften > 0.001f) ||
                             (hp.mediumFormatPop > 0.001f));

    cv::Mat rawMatteTopDown;
    std::string aiDesc = "AI:Off";
    double aiMs = 0.0;
    if (needsDepth) {
        const auto tAi0 = std::chrono::steady_clock::now();
        const int targetLong = (maskMode == 3) ? 1024 : ((maskMode == 2) ? 640 : std::max(252, req.depthLongSide));
        const float sc = std::min(1.0f, static_cast<float>(targetLong) / static_cast<float>(std::max(w, h)));
        const int aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
        const int aiH = std::max(32, static_cast<int>(std::lround(h * sc)));

        cv::Mat smallRgb, smallLuma;
        if (!KinemaGL::instance().readbackDownsampled(srcInfo, aiW, aiH, smallRgb, smallLuma)) {
            freeBoth();
            outFailReason = "gl-readback-fail";
            return kOfxStatGLRenderFailed;
        }

        const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
        const int protectPpl = (maskMode <= 1 && gSuites.getInt(pSet, kProtectPeople, time, 0) != 0) ? 1 : 0;
        const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
        const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
        const std::string sig = KinemaCore::buildSignature(req, resolved);
        const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);

        bool hit = false;
        if (instData) {
            std::lock_guard<std::mutex> lk(instData->mtx);
            if (!instData->glCachedRawMatte.empty() &&
                instData->glFrameIdx == req.frameIndex &&
                instData->glFrameHash == fHash &&
                instData->glSig == sig &&
                instData->glTempQ == tempQ &&
                instData->glProtectPpl == protectPpl &&
                instData->glMaskMode == maskMode) {
                rawMatteTopDown = instData->glCachedRawMatte;
                hit = true;
                aiDesc = "AI:InstCache";
            }
        }

        if (!hit) {
            InferenceOutput inf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
            if (inf.ok && !inf.matte32f.empty()) {
                aiDesc = inf.modelName + "[" + inf.provider + "]";
                cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, smallLuma);
                if (maskMode == 0) {
                    stable = simplifyDepthCinemaPlanes(stable);
                } else if (maskMode == 2 || maskMode == 3) {
                    stable = 1.0f - stable;
                }
                if (protectPpl) {
                    InferenceRequest pReq = req;
                    pReq.kind = ModelKind::VideoHuman;
                    InferenceOutput pInf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, pReq);
                    if (pInf.ok && !pInf.matte32f.empty()) {
                        cv::Mat pplRs;
                        if (pInf.matte32f.size() == stable.size()) pplRs = pInf.matte32f;
                        else cv::resize(pInf.matte32f, pplRs, stable.size(), 0.0, 0.0, cv::INTER_LINEAR);
                        stable = stable.mul(1.0f - pplRs * 0.92f);
                    }
                }
                rawMatteTopDown = stable;
                if (instData) {
                    std::lock_guard<std::mutex> lk(instData->mtx);
                    instData->glFrameIdx = req.frameIndex;
                    instData->glFrameHash = fHash;
                    instData->glSig = sig;
                    instData->glTempQ = tempQ;
                    instData->glProtectPpl = protectPpl;
                    instData->glMaskMode = maskMode;
                    instData->glCachedRawMatte = rawMatteTopDown;
                }
            } else {
                aiDesc = "AI:Err(" + inf.error + ")";
            }
        }
        aiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tAi0).count();
    }

    const auto tGl0 = std::chrono::steady_clock::now();
    bool ok = KinemaGL::instance().renderLookGL(srcInfo, dstInfo, hp, viewMode, rawMatteTopDown, snap);
    const double glMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tGl0).count();
    const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    freeBoth();
    if (!ok) {
        outFailReason = "gl-render-fail";
        return kOfxStatGLRenderFailed;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "GPU(GL) %.1fms (AI %.1fms + GL %.1fms) | %s | %dx%d",
                  totMs, aiMs, glMs, aiDesc.c_str(), w, h);
    recordLookDiag(instData, pSet, buf);
    return kOfxStatOK;
}

OfxStatus onRender(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    const auto tCpuStart = std::chrono::steady_clock::now();
    double time = 0.0;
    gSuites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    OfxParamSetHandle pSet = nullptr;
    if (gSuites.effect->getParamSet(inst, &pSet) != kOfxStatOK || !pSet) return kOfxStatFailed;

    OfxImageClipHandle srcClip = nullptr, dstClip = nullptr;
    gSuites.effect->clipGetHandle(inst, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr);
    gSuites.effect->clipGetHandle(inst, kOfxImageEffectOutputClipName, &dstClip, nullptr);
    if (!srcClip || !dstClip) return kOfxStatFailed;

    auto* instData0 = getInstData(inst);
    std::string glSkipReason = "gl-not-enabled";
    if (gSuites.isOpenGLEnabled(inArgs, instData0 ? instData0->glAttached : false)) {
        OfxStatus glSt = onRenderGL(inst, inArgs, pSet, time, srcClip, dstClip, glSkipReason);
        if (glSt == kOfxStatOK) return kOfxStatOK;
        // Seamless in-call fallback to CPU so host never gets a failed/black frame!
    } else {
        glSkipReason = std::string("hostGL=") + (gSuites.hostSupportsGL ? "1" : "0") +
                       " suite=" + (gSuites.gl ? "1" : "0") +
                       " att=" + ((instData0 && instData0->glAttached) ? "1" : "0") +
                       " ctx=" + (KinemaGL::instance().hasCurrentContext() ? "1" : "0");
    }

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
    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 3);
    const int maskMode = std::clamp(gSuites.getInt(pSet, kMaskSource, time, 0), 0, 4);

    CinematicHazeParams hp;
    hp.exposureEV         = static_cast<float>(gSuites.getDouble(pSet, kExposureEV, time, 0.0));
    hp.wbTemp             = static_cast<float>(gSuites.getDouble(pSet, kWbTemp, time, 0.0));
    hp.wbTint             = static_cast<float>(gSuites.getDouble(pSet, kWbTint, time, 0.0));
    hp.depthNear          = static_cast<float>(gSuites.getDouble(pSet, kDepthNear, time, 0.18));
    hp.depthFar           = static_cast<float>(gSuites.getDouble(pSet, kDepthFar, time, 0.90));
    hp.hazeDensity        = static_cast<float>(gSuites.getDouble(pSet, kHazeDensity, time, 0.38));
    hp.sceneScatter       = static_cast<float>(gSuites.getDouble(pSet, kSceneScatter, time, 0.55));
    gSuites.getRGB(pSet, kHazeColor, time, hp.hazeColor[0], hp.hazeColor[1], hp.hazeColor[2]);
    hp.contrastSoften     = static_cast<float>(gSuites.getDouble(pSet, kContrastSoft, time, 0.25));
    hp.bgExposureEV       = static_cast<float>(gSuites.getDouble(pSet, kBgExposure, time, -0.25));
    hp.bloomAmount        = static_cast<float>(gSuites.getDouble(pSet, kBloomAmount, time, 0.55));
    hp.bloomThresh        = static_cast<float>(gSuites.getDouble(pSet, kBloomThresh, time, 0.68));
    hp.bloomSpread        = static_cast<float>(gSuites.getDouble(pSet, kBloomSpread, time, 1.0));
    hp.halationAmount     = static_cast<float>(gSuites.getDouble(pSet, kHalation, time, 0.25));
    hp.filmicRolloff      = static_cast<float>(gSuites.getDouble(pSet, kFilmicRoll, time, 0.65));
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
    hp.masterMix          = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));

    // INSTANT ZERO-COPY PASS-THROUGH: if all visual effects are 0 or Mix == 0, bypass float conversion & AI completely!
    if ((viewMode == 0 || viewMode == 3) && isCinematicHazeNoOp(hp)) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    InferenceRequest req = readDepthReq(pSet, time);
    hp.frameSeed = req.frameIndex;
    auto* instData = getInstData(inst);

    // Zero-AI Fast Path: if Mask/Depth == Off (4) OR all depth-dependent Atmosphere & 3D Pop sliders are 0,
    // skip AI inference completely so Exposure + WB + Bloom + Halation + Analog Film run at pure real-time!
    const bool needsDepth = (maskMode != 4) &&
                            ((viewMode == 1) ||
                             (hp.hazeDensity > 0.001f) ||
                             (std::fabs(hp.bgExposureEV) > 0.001f) ||
                             (hp.contrastSoften > 0.001f) ||
                             (hp.mediumFormatPop > 0.001f));

    // PRIMARY HARDWARE GPU PATH FOR CPU-ONLY OFX HOSTS (e.g. Lightworks 2026!):
    // Private headless EGL OpenGL 3.3 context accelerates 100% of Kinema Look features
    // (including Lens Softness, Gate Weave, Film Dust, Bloom, Halation, Haze, MF Pop & Grain!)
    // on NVIDIA / AMD / Intel GPUs (~11-26 ms at 4K + AI, ~6x faster than legacy CPU!).
    if (req.backend != ComputeBackend::CpuOnly) {
        const float snap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
        const int aiLongSide = needsDepth
            ? ((maskMode == 3) ? 1024 : ((maskMode == 2) ? 640 : std::max(252, req.depthLongSide)))
            : 0;
        std::string eglAiDesc = "AI:Off";
        double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;

        auto fetchMatte = [&](const cv::Mat& smallRgb, const cv::Mat& smallLuma) -> cv::Mat {
            const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
            const int protectPpl = (maskMode <= 1 && gSuites.getInt(pSet, kProtectPeople, time, 0) != 0) ? 1 : 0;
            const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
            const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
            const std::string sig = KinemaCore::buildSignature(req, resolved);
            const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);

            if (instData) {
                std::lock_guard<std::mutex> lk(instData->mtx);
                if (!instData->glCachedRawMatte.empty() &&
                    instData->glFrameIdx == req.frameIndex &&
                    instData->glFrameHash == fHash &&
                    instData->glSig == sig &&
                    instData->glTempQ == tempQ &&
                    instData->glProtectPpl == protectPpl &&
                    instData->glMaskMode == maskMode) {
                    eglAiDesc = "AI:InstCache";
                    return instData->glCachedRawMatte;
                }
            }

            InferenceOutput inf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
            if (!inf.ok || inf.matte32f.empty()) {
                eglAiDesc = "AI:Err(" + inf.error + ")";
                return {};
            }
            eglAiDesc = inf.modelName + "[" + inf.provider + "]";
            cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, smallLuma);
            if (maskMode == 0) {
                stable = simplifyDepthCinemaPlanes(stable);
            } else if (maskMode == 2 || maskMode == 3) {
                stable = 1.0f - stable;
            }
            if (protectPpl) {
                InferenceRequest pReq = req;
                pReq.kind = ModelKind::VideoHuman;
                pReq.depthLongSide = 384;
                InferenceOutput pInf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, pReq);
                if (pInf.ok && !pInf.matte32f.empty()) {
                    cv::Mat pplRs;
                    if (pInf.matte32f.size() == stable.size()) pplRs = pInf.matte32f;
                    else cv::resize(pInf.matte32f, pplRs, stable.size(), 0.0, 0.0, cv::INTER_LINEAR);
                    stable = stable.mul(1.0f - pplRs * 0.92f);
                }
            }
            if (instData) {
                std::lock_guard<std::mutex> lk(instData->mtx);
                instData->glFrameIdx = req.frameIndex;
                instData->glFrameHash = fHash;
                instData->glSig = sig;
                instData->glTempQ = tempQ;
                instData->glProtectPpl = protectPpl;
                instData->glMaskMode = maskMode;
                instData->glCachedRawMatte = stable;
            }
            return stable;
        };

        if (KinemaGL::instance().renderLookCpuOffload(
                static_cast<const uint8_t*>(srcPtr), srcRB,
                static_cast<uint8_t*>(dstPtr), dstRB,
                pd, w, h, flipY, hp, viewMode, snap, aiLongSide, fetchMatte,
                &upMs, &aiMs, &gpuMs, &rdMs)) {
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tCpuStart).count();
            const char* dTag = (pd == PixelDepth::Float32) ? "F32" : (pd == PixelDepth::Short16 ? "U16" : "U8");
            char buf[288];
            std::snprintf(buf, sizeof(buf), "GPU(EGL) %.1fms [up %.1f + AI %.1f + gpu %.1f + rd %.1f | %s] %dx%d %s",
                          totMs, upMs, aiMs, gpuMs, rdMs, eglAiDesc.c_str(), w, h, dTag);
            recordLookDiag(instData, pSet, buf);
            return kOfxStatOK;
        }
    }

    // ULTRA-FAST ZERO-COPY DIRECT SINGLE-PASS CPU FALLBACK (~4-5x faster than legacy CPU, ZERO 4K allocations!)
    // Used when CPU Only is selected or no hardware EGL GPU is available.
    const bool canUseDirect = (hp.gateWeave <= 0.001f) && (hp.lensSoftness <= 0.001f) && (hp.filmDust <= 0.001f);
    if (canUseDirect) {
        const int baseLong = (maskMode == 3 && needsDepth) ? 1024 : 960;
        cv::Mat baseRgb, baseLuma;
        downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, baseLong, baseRgb, baseLuma);
        const uint64_t frameHash = KinemaCore::computeFrameHash(baseLuma);

        GuidedCoeffs guided;
        std::string cpuAiDesc = "AI:Off";
        double cpuAiMs = 0.0;
        if (needsDepth) {
            const auto tAi0 = std::chrono::steady_clock::now();
            const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
            const float snap  = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
            const int protectPpl = (maskMode <= 1 && gSuites.getInt(pSet, kProtectPeople, time, 0) != 0) ? 1 : 0;
            const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
            const int snapQ = static_cast<int>(std::lround(snap * 100.0f));
            const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
            const std::string sig = KinemaCore::buildSignature(req, resolved);

            bool hit = false;
            if (instData) {
                std::lock_guard<std::mutex> lk(instData->mtx);
                if (instData->cachedGuided.valid() &&
                    instData->gcFrameIdx == req.frameIndex &&
                    instData->gcFrameHash == frameHash &&
                    instData->gcSig == sig &&
                    instData->gcTempQ == tempQ &&
                    instData->gcSnapQ == snapQ &&
                    instData->gcProtectPpl == protectPpl &&
                    instData->gcMaskMode == maskMode) {
                    guided = instData->cachedGuided;
                    hit = true;
                    cpuAiDesc = "AI:InstCache";
                }
            }
            if (!hit) {
                InferenceOutput inf = KinemaCore::instance().getOrInfer(baseRgb, baseLuma, req);
                if (inf.ok && !inf.matte32f.empty()) {
                    cpuAiDesc = inf.modelName + "[" + inf.provider + "]";
                    cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, baseLuma);
                    if (maskMode == 0) {
                        stable = simplifyDepthCinemaPlanes(stable);
                    } else if (maskMode == 2 || maskMode == 3) {
                        stable = 1.0f - stable;
                    }
                    if (protectPpl) {
                        InferenceRequest pReq = req;
                        pReq.kind = ModelKind::VideoHuman;
                        InferenceOutput pInf = KinemaCore::instance().getOrInfer(baseRgb, baseLuma, pReq);
                        if (pInf.ok && !pInf.matte32f.empty()) {
                            cv::Mat pplRs;
                            if (pInf.matte32f.size() == stable.size()) pplRs = pInf.matte32f;
                            else cv::resize(pInf.matte32f, pplRs, stable.size(), 0.0, 0.0, cv::INTER_LINEAR);
                            stable = stable.mul(1.0f - pplRs * 0.92f);
                        }
                    }
                    guided = computeGuidedCoeffs(stable, baseLuma, snap);
                    if (instData) {
                        std::lock_guard<std::mutex> lk(instData->mtx);
                        instData->gcFrameIdx = req.frameIndex;
                        instData->gcFrameHash = frameHash;
                        instData->gcSig = sig;
                        instData->gcTempQ = tempQ;
                        instData->gcSnapQ = snapQ;
                        instData->gcProtectPpl = protectPpl;
                        instData->gcMaskMode = maskMode;
                        instData->cachedGuided = guided;
                    }
                } else {
                    cpuAiDesc = "AI:Err(" + inf.error + ")";
                }
            }
            cpuAiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tAi0).count();
        }

        if (instData) {
            std::lock_guard<std::mutex> lk(instData->mtx);
            renderCinematicHazeDirectOfx(static_cast<const uint8_t*>(srcPtr), srcRB,
                                         static_cast<uint8_t*>(dstPtr), dstRB,
                                         pd, w, h, flipY, baseRgb,
                                         guided.valid() ? &guided : nullptr,
                                         hp, viewMode, &instData->hazeCache, frameHash);
        } else {
            renderCinematicHazeDirectOfx(static_cast<const uint8_t*>(srcPtr), srcRB,
                                         static_cast<uint8_t*>(dstPtr), dstRB,
                                         pd, w, h, flipY, baseRgb,
                                         guided.valid() ? &guided : nullptr,
                                         hp, viewMode, nullptr, frameHash);
        }

        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        {
            const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tCpuStart).count();
            char buf[256];
            std::snprintf(buf, sizeof(buf), "FastCPU %.1fms (AI+Guide %.1fms | %s) %dx%d",
                          totMs, cpuAiMs, cpuAiDesc.c_str(), w, h);
            recordLookDiag(instData, pSet, buf);
        }
        return kOfxStatOK;
    }

    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    const uint64_t frameHash = KinemaCore::computeFrameHash(luma32f);

    cv::Mat effDepth;
    std::string cpuAiDesc = "AI:Off";
    double cpuAiMs = 0.0;
    if (needsDepth) {
        const auto tAi0 = std::chrono::steady_clock::now();
        const float tempS = static_cast<float>(gSuites.getDouble(pSet, kTemporal, time, 0.65));
        const float snap  = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
        const int protectPpl = (maskMode <= 1 && gSuites.getInt(pSet, kProtectPeople, time, 0) != 0) ? 1 : 0;
        const int tempQ = static_cast<int>(std::lround(tempS * 100.0f));
        const int snapQ = static_cast<int>(std::lround(snap * 100.0f));
        const std::string resolved = KinemaCore::resolveModelPath(req.kind, req.modelsDir, req.customModelFile);
        const std::string sig = KinemaCore::buildSignature(req, resolved);

        bool hitDepth = false;
        if (instData) {
            std::lock_guard<std::mutex> lk(instData->mtx);
            if (!instData->cachedEffDepth.empty() &&
                instData->depthFrameIdx == req.frameIndex &&
                instData->depthFrameHash == frameHash &&
                instData->depthW == w && instData->depthH == h &&
                instData->depthSig == sig &&
                instData->depthTempQ == tempQ &&
                instData->depthSnapQ == snapQ &&
                instData->depthProtectPpl == protectPpl &&
                instData->depthMaskMode == maskMode) {
                effDepth = instData->cachedEffDepth;
                hitDepth = true;
            }
        }

        if (!hitDepth) {
            InferenceOutput inf = KinemaCore::instance().getOrInfer(rgb32f, luma32f, req);
            if (!inf.ok || inf.matte32f.empty()) {
                // Fall back cleanly to non-depth optics (Exposure/WB/Bloom/Halation/Film) if AI unavailable
                effDepth.release();
                cpuAiDesc = "AI:Err(" + inf.error + ")";
            } else {
                cpuAiDesc = inf.modelName + "[" + inf.provider + "]";
                cv::Mat stable = KinemaCore::instance().temporalBlendCached(req, sig, req.frameIndex, inf.matte32f, tempS, luma32f);
                if (maskMode == 0) {
                    // Cinema Planes: calm subject-focused depth with smooth background & steady floor!
                    stable = simplifyDepthCinemaPlanes(stable);
                } else if (maskMode == 2 || maskMode == 3) {
                    // AI People / Subject cutout: subject = 0.0 (clear foreground), background = 1.0 (haze/atmo)
                    stable = 1.0f - stable;
                }
                effDepth = refineMatteWithGuide(stable, luma32f, snap);

                if (protectPpl) {
                    InferenceRequest pReq = req;
                    pReq.kind = ModelKind::VideoHuman;
                    InferenceOutput pInf = KinemaCore::instance().getOrInfer(rgb32f, luma32f, pReq);
                    if (pInf.ok && !pInf.matte32f.empty()) {
                        cv::Mat ppl = refineMatteWithGuide(pInf.matte32f, luma32f, snap);
                        effDepth = effDepth.mul(1.0f - ppl * 0.92f);
                    }
                }

                if (instData) {
                    std::lock_guard<std::mutex> lk(instData->mtx);
                    instData->depthFrameIdx   = req.frameIndex;
                    instData->depthFrameHash  = frameHash;
                    instData->depthW          = w;
                    instData->depthH          = h;
                    instData->depthSig        = sig;
                    instData->depthTempQ      = tempQ;
                    instData->depthSnapQ      = snapQ;
                    instData->depthProtectPpl = protectPpl;
                    instData->depthMaskMode   = maskMode;
                    instData->cachedEffDepth  = effDepth;
                }
            }
        } else {
            cpuAiDesc = "AI:InstCache";
        }
        cpuAiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tAi0).count();
    }

    cv::Mat outRgb, bloomOnly;

    if (viewMode == 1) {
        outRgb.create(h, w, CV_32FC3);
        if (!effDepth.empty()) {
            for (int y = 0; y < h; ++y) {
                const float* d = effDepth.ptr<float>(y);
                cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
                for (int x = 0; x < w; ++x) o[x] = cv::Vec3f(d[x], d[x], d[x]);
            }
        } else {
            outRgb.setTo(cv::Scalar(0.0f, 0.0f, 0.0f));
        }
    } else {
        if (instData) {
            std::lock_guard<std::mutex> lk(instData->mtx);
            outRgb = renderCinematicHaze(rgb32f, effDepth, hp, (viewMode == 2) ? &bloomOnly : nullptr,
                                         &instData->hazeCache, frameHash);
        } else {
            outRgb = renderCinematicHaze(rgb32f, effDepth, hp, (viewMode == 2) ? &bloomOnly : nullptr);
        }
        if (viewMode == 2) outRgb = bloomOnly;
        else if (viewMode == 3) {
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
    {
        const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tCpuStart).count();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "CPU %.1fms (AI %.1fms | %s) [%s] %dx%d",
                      totMs, cpuAiMs, cpuAiDesc.c_str(), glSkipReason.c_str(), w, h);
        recordLookDiag(instData, pSet, buf);
    }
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
        auto* d = new LookInstanceData();
        OfxPropertySetHandle props = nullptr;
        if (gSuites.effect->getPropertySet(eff, &props) == kOfxStatOK && props)
            gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, d);
        else delete d;
        return kOfxStatOK;
    }
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) {
        delete getInstData(eff);
        OfxPropertySetHandle props = nullptr;
        if (gSuites.effect->getPropertySet(eff, &props) == kOfxStatOK && props)
            gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, nullptr);
        return kOfxStatOK;
    }
    if (HostSuites::isOpenGLAttachAction(action)) {
        if (auto* d = getInstData(eff)) d->glAttached = true;
        KinemaGL::instance().ensureReady();
        return kOfxStatOK;
    }
    if (HostSuites::isOpenGLDetachAction(action)) {
        if (auto* d = getInstData(eff)) d->glAttached = false;
        KinemaGL::instance().onContextDetached();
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

OfxPlugin* getCinematicHazePlugin() { return &gPlugin; }

} // namespace kinema
