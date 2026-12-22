#include "KinemaCore.h"
#include "KinemaGL.h"
#include "KinemaMatte.h"
#include "KinemaPalette.h"
#include "KinemaPlugins.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace fs = std::filesystem;

namespace kinema {
namespace {

static HostSuites gSuites;

constexpr const char* kName      = "Kinema Palette";
constexpr const char* kShortName = "KinemaPalette";
constexpr const char* kLongName  = "Kinema Palette - Reference Color Match & 3D LUT Transfer";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.Palette";

constexpr const char* kRefClipName    = "Reference";

constexpr const char* kRefPath        = "refImagePath";
constexpr const char* kBrowseRefBtn   = "browseRefBtn";
constexpr const char* kMethod         = "transferMethod";
constexpr const char* kLumaStrength   = "lumaStrength";
constexpr const char* kChromaStrength = "chromaStrength";
constexpr const char* kGamutGuard     = "gamutGuard";
constexpr const char* kLockSource     = "lockSourceFrame";
constexpr const char* kResampleBtn    = "resampleBtn";
constexpr const char* kProtectPeople  = "protectPeople";
constexpr const char* kSkinCorrect    = "skinToneCorrect";
constexpr const char* kSkinWarmRosy   = "skinWarmthRosy";
constexpr const char* kSkinRichness   = "skinRichness";
constexpr const char* kSkinUniformity = "skinUniformity";
constexpr const char* kSkinLumaLift   = "skinLumaLift";
constexpr const char* kSkinAiOnly     = "skinAiPeopleOnly";
constexpr const char* kMasterMix      = "masterMix";
constexpr const char* kViewMode       = "viewMode";
constexpr const char* kExportLutBtn   = "exportCubeLutBtn";

constexpr const char* kModelsDir      = "modelsDir";
constexpr const char* kBrowseDirBtn   = "browseDirBtn";
constexpr const char* kBackend        = "computeBackend";
constexpr const char* kFrameStride    = "frameStride";
constexpr const char* kUseDiskCache   = "useDiskCache";
constexpr const char* kEdgeSnap       = "edgeSnap";
constexpr const char* kFlipY          = "flipInputY";
constexpr const char* kStatus         = "statusMsg";
constexpr const char* kRefreshRev     = "refreshRev";

struct PaletteInstanceData {
    std::mutex mtx;

    // Cached loaded reference image from file
    std::string cachedRefPath;
    int64_t cachedRefMtime = 0;
    cv::Mat cachedRefImg;

    // Cached locked source frame thumbnail (prevents temporal flicker across video playback!)
    bool hasLockedSrc = false;
    cv::Mat lockedSrcThumb;
    uint64_t lockedSrcHash = 0;

    // Cached solved 3D LUT
    Lut3D cachedLut;
    uint64_t lutKeySrcHash = 0;
    uint64_t lutKeyRefHash = 0;
    int lutKeyMethod = -1;
    int lutKeyGuardQ = -1;

    // Cached refined AI People matte (instant 0ms reuse when dragging Tone/Color/Skin sliders on same frame!)
    cv::Mat cachedPeopleMatte;
    uint64_t pplKeyFrameHash = 0;
    int pplKeyFrameIdx = -999999;
    int pplKeyW = 0, pplKeyH = 0;
    int pplKeySnapQ = -1;

    // Compact GuidedCoeffs cache for Zero-Copy Direct 4K CPU path
    GuidedCoeffs gcCachedPeople;
    uint64_t gcPplHash = 0;
    int gcPplFrameIdx = -999999;
    int gcPplSnapQ = -1;

    // Tiny model-res AI People matte cache for OpenGL GPU path
    bool glAttached = false;
    cv::Mat glCachedPeopleRaw;
    uint64_t glPplHash = 0;
    int glPplFrameIdx = -999999;
};

PaletteInstanceData* getInstData(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<PaletteInstanceData*>(ptr);
}

uint64_t hashSmallRgb(const cv::Mat& rgb) {
    if (rgb.empty()) return 0;
    cv::Mat tiny;
    cv::resize(rgb, tiny, cv::Size(16, 16), 0.0, 0.0, cv::INTER_AREA);
    uint64_t h = 14695981039346656037ULL;
    for (int y = 0; y < tiny.rows; ++y) {
        const cv::Vec3f* r = tiny.ptr<cv::Vec3f>(y);
        for (int x = 0; x < tiny.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                uint8_t q = static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(r[x][c] * 255.0f))));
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
    gSuites.prop->propSetString(props, kOfxPropPluginDescription, 0,
        "Kinema Palette: Replicate color palette and tone from any reference image or connected Reference clip "
        "via Oklab Optimal Transport 3D LUTs, with optional AI People skin protection and .cube LUT export.");
    gSuites.prop->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, kGrouping);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 1, kOfxBitDepthShort);
    gSuites.prop->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthByte);
    gSuites.prop->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsMultiResolution, 0, 1);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    gSuites.prop->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gSuites.prop->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
    gSuites.prop->propSetString(props, kOfxImageEffectPropOpenGLRenderSupported, 0, "true");
    return kOfxStatOK;
}

OfxStatus onDescribeInContext(OfxImageEffectHandle eff, OfxPropertySetHandle inArgs) {
    char* ctx = nullptr;
    if (inArgs) gSuites.prop->propGetString(inArgs, kOfxImageEffectPropContext, 0, &ctx);
    const bool isGeneral = (ctx && std::strcmp(ctx, kOfxImageEffectContextGeneral) == 0);

    OfxPropertySetHandle srcP = nullptr, dstP = nullptr;
    gSuites.effect->clipDefine(eff, kOfxImageEffectSimpleSourceClipName, &srcP);
    gSuites.prop->propSetString(srcP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.prop->propSetInt(srcP, kOfxImageEffectPropSupportsTiles, 0, 0);

    if (isGeneral) {
        OfxPropertySetHandle refP = nullptr;
        gSuites.effect->clipDefine(eff, kRefClipName, &refP);
        gSuites.prop->propSetString(refP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        gSuites.prop->propSetInt(refP, kOfxImageEffectPropSupportsTiles, 0, 0);
        gSuites.prop->propSetInt(refP, kOfxImageClipPropOptional, 0, 1);
    }

    gSuites.effect->clipDefine(eff, kOfxImageEffectOutputClipName, &dstP);
    gSuites.prop->propSetString(dstP, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gSuites.prop->propSetInt(dstP, kOfxImageEffectPropSupportsTiles, 0, 0);

    OfxParamSetHandle pSet = nullptr;
    gSuites.effect->getParamSet(eff, &pSet);
    OfxPropertySetHandle p = nullptr;

    constexpr const char* kGrpSkin = "grpSkinTone";
    constexpr const char* kGrpAI   = "grpAICache";

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kRefPath, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Reference");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0, "PNG, JPG, BMP, TGA, or HDR still whose color palette to replicate (or wire optional Reference clip)");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, "");
    gSuites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kBrowseRefBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Browse Ref...");

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kMethod, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Method");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Optimal Transport (IDT)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Linear Transport (MKL)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Split-Tone Zones");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.defineDouble(pSet, kLumaStrength,   "Tone Match",   "Match luminance curve and contrast from reference (Oklab L)", 0.75, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kChromaStrength, "Color Match",  "Match color hues and split-toning from reference (Oklab a/b)", 0.85, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kGamutGuard,     "Smoothness",   "Higher values keep skin & gradients ultra-smooth and prevent extreme overshoot", 0.50, 0.0, 1.0, 0.0, 1.0, false);

    gSuites.defineBool(pSet, kLockSource, "Lock Source",
                       "Lock the solved 3D LUT to the sampled shot frame so camera motion never causes color flicker", 1);
    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kResampleBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Resample Frame");

    gSuites.defineDouble(pSet, kProtectPeople, "Protect Skin",
                         "Uses Kinema AI People mask when > 0 to keep skin tones natural while grading the scene", 0.0, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kMasterMix, "Mix", "Blend original footage vs matched look", 1.0, 0.0, 1.0, 0.0, 1.0, true);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Matched Result");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Split Before / After");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Reference PiP");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Palette Swatches");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Skin Mask");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kExportLutBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Export .cube...");

    gSuites.defineGroup(pSet, kGrpSkin, "Skin Tone", false, "Cinema & print skin tone perfector (works with or without a Reference Image)");
    gSuites.defineDouble(pSet, kSkinCorrect,    "Tone Line",    "Pulls yellow/green/magenta camera skin casts smoothly onto the ideal cinema Skin Line", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpSkin);
    gSuites.defineDouble(pSet, kSkinWarmRosy,   "Gold / Rosy",  "Negative = golden bronze; Positive = healthy Kodak Portra rosy peach", 0.0, -1.0, 1.0, -1.0, 1.0, true, kGrpSkin);
    gSuites.defineDouble(pSet, kSkinRichness,   "Richness",     "Adjusts skin color depth with subtractive film density (avoids digital neon)", 0.0, -1.0, 1.0, -1.0, 1.0, true, kGrpSkin);
    gSuites.defineDouble(pSet, kSkinUniformity, "Uniformity",   "Gently unifies patchy red/yellow skin tones for clean portrait consistency", 0.0, 0.0, 1.0, 0.0, 1.0, true, kGrpSkin);
    gSuites.defineDouble(pSet, kSkinLumaLift,   "Face Lift",    "Subtle print-style face luminance dodge/burn with soft highlight protection", 0.0, -0.5, 0.5, -0.4, 0.4, true, kGrpSkin);
    gSuites.defineBool(pSet, kSkinAiOnly,       "AI People Only", "Restrict Skin Tone Perfector to AI People mask so yellow walls/wood stay untouched", 0, kGrpSkin);

    gSuites.defineGroup(pSet, kGrpAI, "AI & Cache", false, "AI People mask settings for Skin Protect (unused at 0.0)");
    const std::string defDir = KinemaCore::defaultModelsDir();
    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kModelsDir, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Models");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, defDir.c_str());
    gSuites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    gSuites.setParent(p, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kBrowseDirBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Browse Models...");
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

    gSuites.defineBool(pSet, kUseDiskCache, "Disk Cache", "Cache AI masks to ~/.cache/kinema", 0, kGrpAI);
    gSuites.defineDouble(pSet, kEdgeSnap, "Edge Snap", "Snap AI people mask cleanly to video edges", 0.65, 0.0, 1.0, 0.0, 1.0, false, kGrpAI);
    gSuites.defineBool(pSet, kFlipY, "Flip Y", "Enabled for bottom-up OpenFX hosts (Lightworks)", 1, kGrpAI);

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kStatus, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Status");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, "Click Browse Ref... or connect Reference clip");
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

OfxStatus onCreateInstance(OfxImageEffectHandle inst) {
    auto* data = new PaletteInstanceData();
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) == kOfxStatOK && props) {
        gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, data);
    } else {
        delete data;
    }
    return kOfxStatOK;
}

OfxStatus onDestroyInstance(OfxImageEffectHandle inst) {
    auto* data = getInstData(inst);
    delete data;
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) == kOfxStatOK && props) {
        gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, nullptr);
    }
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
    auto* data = getInstData(inst);

    if (std::strcmp(name, kBrowseRefBtn) == 0) {
        std::string cur = gSuites.getString(pSet, kRefPath);
        std::string startDir = cur.empty() ? std::string{} : fs::path(cur).parent_path().string();
        std::string chosen = KinemaCore::openLinuxFileDialog(
            "Kinema Palette: Select Reference Image", startDir,
            "Images (*.png *.jpg *.jpeg *.bmp *.tga *.hdr)",
            "Images (*.png *.jpg *.jpeg *.bmp *.tga *.hdr) | *.png *.jpg *.jpeg *.JPG *.PNG *.bmp *.tga *.hdr",
            false);
        if (!chosen.empty()) {
            gSuites.setString(pSet, kRefPath, chosen);
            gSuites.setString(pSet, kStatus, "Loaded reference: " + fs::path(chosen).filename().string());
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kResampleBtn) == 0 && data) {
        {
            std::lock_guard<std::mutex> lk(data->mtx);
            data->hasLockedSrc = false;
            data->lutKeyMethod = -1;
        }
        gSuites.setString(pSet, kStatus, "Resampled source statistics on current frame");
        gSuites.bumpInt(pSet, kRefreshRev);
        return kOfxStatOK;
    }

    if (std::strcmp(name, kExportLutBtn) == 0 && data) {
        Lut3D lutCopy;
        {
            std::lock_guard<std::mutex> lk(data->mtx);
            lutCopy = data->cachedLut;
        }
        if (!lutCopy.valid()) {
            gSuites.setString(pSet, kStatus, "Load a reference image and render once before exporting .cube LUT");
            return kOfxStatOK;
        }
        std::string refPath = gSuites.getString(pSet, kRefPath);
        std::string baseName = refPath.empty() ? "kinema_palette.cube"
            : (fs::path(refPath).stem().string() + "_kinema.cube");
        std::string startDir = refPath.empty() ? std::string{} : (fs::path(refPath).parent_path() / baseName).string();
        std::string outPath = KinemaCore::openLinuxFileDialog(
            "Kinema Palette: Export 3D LUT (.cube)", startDir,
            "3D LUT (*.cube)",
            "3D LUT (*.cube) | *.cube",
            true);
        if (!outPath.empty()) {
            PaletteParams pp;
            pp.lumaStrength      = static_cast<float>(gSuites.getDouble(pSet, kLumaStrength, time, 0.75));
            pp.chromaStrength    = static_cast<float>(gSuites.getDouble(pSet, kChromaStrength, time, 0.85));
            pp.masterMix         = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
            pp.skin.toneCorrect  = static_cast<float>(gSuites.getDouble(pSet, kSkinCorrect, time, 0.0));
            pp.skin.warmthRosy   = static_cast<float>(gSuites.getDouble(pSet, kSkinWarmRosy, time, 0.0));
            pp.skin.richness     = static_cast<float>(gSuites.getDouble(pSet, kSkinRichness, time, 0.0));
            pp.skin.uniformity   = static_cast<float>(gSuites.getDouble(pSet, kSkinUniformity, time, 0.0));
            pp.skin.lumaLift     = static_cast<float>(gSuites.getDouble(pSet, kSkinLumaLift, time, 0.0));
            std::string err;
            if (exportCubeLut(outPath, lutCopy, pp, "Kinema Palette", &err)) {
                gSuites.setString(pSet, kStatus, "Exported LUT: " + fs::path(outPath).filename().string());
            } else {
                gSuites.setString(pSet, kStatus, "Export failed: " + err);
            }
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kBrowseDirBtn) == 0) {
        std::string chosen = KinemaCore::openLinuxPicker(true, gSuites.getString(pSet, kModelsDir));
        if (!chosen.empty()) {
            gSuites.setString(pSet, kModelsDir, chosen);
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    return kOfxStatReplyDefault;
}

OfxStatus onRenderGL(OfxImageEffectHandle inst, OfxParamSetHandle pSet, double time,
                     OfxImageClipHandle srcClip, OfxImageClipHandle dstClip) {
    if (!gSuites.gl || !gSuites.gl->clipLoadTexture || !gSuites.gl->clipFreeTexture) return kOfxStatGLRenderFailed;
    if (!KinemaGL::instance().hasCurrentContext()) return kOfxStatGLRenderFailed;

    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 4);
    // Reference PiP (2) and Palette Swatches (3) diagnostic overlays fall back cleanly to CPU
    if (viewMode == 2 || viewMode == 3) return kOfxStatGLRenderFailed;

    OfxPropertySetHandle srcTexH = nullptr, dstTexH = nullptr;
    if (gSuites.gl->clipLoadTexture(srcClip, time, nullptr, nullptr, &srcTexH) != kOfxStatOK || !srcTexH) {
        return kOfxStatGLRenderFailed;
    }
    if (gSuites.gl->clipLoadTexture(dstClip, time, nullptr, nullptr, &dstTexH) != kOfxStatOK || !dstTexH) {
        gSuites.gl->clipFreeTexture(srcTexH);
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
        return kOfxStatGLRenderFailed;
    }

    GlTexInfo srcInfo{static_cast<uint32_t>(srcIdx), static_cast<uint32_t>(srcTgt), w, h};
    GlTexInfo dstInfo{static_cast<uint32_t>(std::max(0, dstIdx)), static_cast<uint32_t>(dstTgt), w, h};

    const int methodIdx = std::clamp(gSuites.getInt(pSet, kMethod, time, 0), 0, 2);
    const float guard   = static_cast<float>(gSuites.getDouble(pSet, kGamutGuard, time, 0.50));
    PaletteParams pp;
    pp.method            = static_cast<PaletteMethod>(methodIdx);
    pp.lumaStrength      = static_cast<float>(gSuites.getDouble(pSet, kLumaStrength, time, 0.75));
    pp.chromaStrength    = static_cast<float>(gSuites.getDouble(pSet, kChromaStrength, time, 0.85));
    pp.gamutGuard        = guard;
    pp.protectPeople     = static_cast<float>(gSuites.getDouble(pSet, kProtectPeople, time, 0.0));
    pp.masterMix         = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
    pp.skin.toneCorrect  = static_cast<float>(gSuites.getDouble(pSet, kSkinCorrect, time, 0.0));
    pp.skin.warmthRosy   = static_cast<float>(gSuites.getDouble(pSet, kSkinWarmRosy, time, 0.0));
    pp.skin.richness     = static_cast<float>(gSuites.getDouble(pSet, kSkinRichness, time, 0.0));
    pp.skin.uniformity   = static_cast<float>(gSuites.getDouble(pSet, kSkinUniformity, time, 0.0));
    pp.skin.lumaLift     = static_cast<float>(gSuites.getDouble(pSet, kSkinLumaLift, time, 0.0));
    pp.skin.aiPeopleOnly = (gSuites.getInt(pSet, kSkinAiOnly, time, 0) != 0);

    if ((viewMode == 0 || viewMode == 1) && pp.masterMix <= 0.001f) {
        bool ok = KinemaGL::instance().renderPassThrough(srcInfo, dstInfo);
        freeBoth();
        return ok ? kOfxStatOK : kOfxStatGLRenderFailed;
    }

    // 1. Reference image (connected Reference clip via tiny 128x128 GPU readback OR cached Reference Image file)
    cv::Mat refRgb32f;
    OfxImageClipHandle refClip = nullptr;
    if (gSuites.effect->clipGetHandle(inst, kRefClipName, &refClip, nullptr) == kOfxStatOK && refClip) {
        OfxPropertySetHandle refClipProps = nullptr;
        int connected = 0;
        if (gSuites.effect->clipGetPropertySet(refClip, &refClipProps) == kOfxStatOK && refClipProps) {
            gSuites.prop->propGetInt(refClipProps, kOfxImageClipPropConnected, 0, &connected);
        }
        if (connected) {
            OfxPropertySetHandle refTexH = nullptr;
            if (gSuites.gl->clipLoadTexture(refClip, time, nullptr, nullptr, &refTexH) == kOfxStatOK && refTexH) {
                int rIdx = 0, rTgt = 0, rB[4] = {0};
                gSuites.prop->propGetInt(refTexH, kOfxImageEffectPropOpenGLTextureIndex, 0, &rIdx);
                gSuites.prop->propGetInt(refTexH, kOfxImageEffectPropOpenGLTextureTarget, 0, &rTgt);
                gSuites.prop->propGetIntN(refTexH, kOfxImagePropBounds, 4, rB);
                int rw = rB[2] - rB[0], rh = rB[3] - rB[1];
                if (rIdx > 0 && rw > 0 && rh > 0) {
                    GlTexInfo rInfo{static_cast<uint32_t>(rIdx), static_cast<uint32_t>(rTgt), rw, rh};
                    cv::Mat rLum;
                    KinemaGL::instance().readbackDownsampled(rInfo, 128, 128, refRgb32f, rLum);
                }
                gSuites.gl->clipFreeTexture(refTexH);
            }
        }
    }

    auto* data = getInstData(inst);
    if (refRgb32f.empty()) {
        std::string refPath = gSuites.getString(pSet, kRefPath);
        if (!refPath.empty() && data) {
            std::error_code ec;
            int64_t mtime = 0;
            if (fs::exists(refPath, ec)) {
                mtime = static_cast<int64_t>(fs::last_write_time(refPath, ec).time_since_epoch().count());
            }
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

    if (refRgb32f.empty() && !pp.skin.isActive() && viewMode != 4) {
        bool ok = KinemaGL::instance().renderPassThrough(srcInfo, dstInfo);
        freeBoth();
        return ok ? kOfxStatOK : kOfxStatGLRenderFailed;
    }

    // 2. Solve or fetch cached 17^3 3D LUT (reads back ONLY a tiny 64x64 thumbnail ONCE when locked!)
    Lut3D lut;
    if (refRgb32f.empty()) {
        lut = buildIdentityLut(17);
        if (data) {
            std::lock_guard<std::mutex> lk(data->mtx);
            data->cachedLut = lut;
        }
    } else {
        const int guardQ = static_cast<int>(std::lround(guard * 100.0f));
        const bool lockSrc = (gSuites.getInt(pSet, kLockSource, time, 1) != 0);
        const uint64_t refH = hashSmallRgb(refRgb32f);

        bool needThumb = true;
        if (data && lockSrc) {
            std::lock_guard<std::mutex> lk(data->mtx);
            needThumb = !data->hasLockedSrc;
        }
        cv::Mat thumbRgb, thumbLum;
        if (needThumb) {
            if (!KinemaGL::instance().readbackDownsampled(srcInfo, 64, 64, thumbRgb, thumbLum)) {
                freeBoth();
                return kOfxStatGLRenderFailed;
            }
        }

        if (data) {
            std::lock_guard<std::mutex> lk(data->mtx);
            cv::Mat sampleSrc;
            uint64_t srcH = 0;
            if (lockSrc) {
                if (!data->hasLockedSrc) {
                    data->lockedSrcThumb = thumbRgb;
                    data->lockedSrcHash = hashSmallRgb(thumbRgb);
                    data->hasLockedSrc = true;
                }
                sampleSrc = data->lockedSrcThumb;
                srcH = data->lockedSrcHash;
            } else {
                sampleSrc = thumbRgb;
                srcH = hashSmallRgb(thumbRgb);
            }

            if (!data->cachedLut.valid() ||
                data->lutKeySrcHash != srcH ||
                data->lutKeyRefHash != refH ||
                data->lutKeyMethod != methodIdx ||
                data->lutKeyGuardQ != guardQ) {
                data->cachedLut = solvePaletteLut(sampleSrc, refRgb32f,
                                                  static_cast<PaletteMethod>(methodIdx), guard, 17);
                data->lutKeySrcHash = srcH;
                data->lutKeyRefHash = refH;
                data->lutKeyMethod  = methodIdx;
                data->lutKeyGuardQ  = guardQ;
            }
            lut = data->cachedLut;
        } else {
            lut = solvePaletteLut(thumbRgb, refRgb32f, static_cast<PaletteMethod>(methodIdx), guard, 17);
        }
    }

    // 3. Optional AI People Mask (tiny 640x360 GPU readback -> RVM / EoMT-S -> GPU Guided Filter!)
    const float snap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
    cv::Mat rawPeopleTopDown;
    if (pp.protectPeople > 0.001f || (pp.skin.aiPeopleOnly && (pp.skin.isActive() || viewMode == 4))) {
        const float sc = std::min(1.0f, 640.0f / static_cast<float>(std::max(w, h)));
        const int aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
        const int aiH = std::max(32, static_cast<int>(std::lround(h * sc)));
        cv::Mat smallRgb, smallLuma;
        if (KinemaGL::instance().readbackDownsampled(srcInfo, aiW, aiH, smallRgb, smallLuma)) {
            InferenceRequest req;
            req.kind = ModelKind::VideoHuman;
            req.backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
            req.modelsDir = gSuites.getString(pSet, kModelsDir);
            req.frameIndex = static_cast<int>(std::lround(time));
            req.frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
            req.useDiskCache = (gSuites.getInt(pSet, kUseDiskCache, time, 0) != 0);

            const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);
            bool hit = false;
            if (data) {
                std::lock_guard<std::mutex> lk(data->mtx);
                if (!data->glCachedPeopleRaw.empty() &&
                    data->glPplFrameIdx == req.frameIndex &&
                    data->glPplHash == fHash) {
                    rawPeopleTopDown = data->glCachedPeopleRaw;
                    hit = true;
                }
            }
            if (!hit) {
                InferenceOutput pInf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
                if (pInf.ok && !pInf.matte32f.empty()) {
                    rawPeopleTopDown = pInf.matte32f;
                    if (data) {
                        std::lock_guard<std::mutex> lk(data->mtx);
                        data->glCachedPeopleRaw = rawPeopleTopDown;
                        data->glPplFrameIdx = req.frameIndex;
                        data->glPplHash = fHash;
                    }
                }
            }
        }
    }

    bool ok = KinemaGL::instance().renderPaletteGL(srcInfo, dstInfo, lut, pp, viewMode, rawPeopleTopDown, snap);
    freeBoth();
    return ok ? kOfxStatOK : kOfxStatGLRenderFailed;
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

    auto* instD = getInstData(inst);
    if (gSuites.isOpenGLEnabled(inArgs, instD ? instD->glAttached : false)) {
        OfxStatus glSt = onRenderGL(inst, pSet, time, srcClip, dstClip);
        if (glSt == kOfxStatOK) return kOfxStatOK;
        // Seamless in-call fallback to CPU!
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

    const int viewModeCheck = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 4);
    const float mixCheck = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
    if ((viewModeCheck == 0 || viewModeCheck == 1) && mixCheck <= 0.001f) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const auto tPalStart = std::chrono::steady_clock::now();

    // ULTRA-FAST GPU / ZERO-COPY DIRECT PATH for Matched Result (0), Split (1), & Skin Mask (4)
    if (viewModeCheck == 0 || viewModeCheck == 1 || viewModeCheck == 4) {
        cv::Mat refRgb32f;
        OfxImageClipHandle refClip = nullptr;
        if (gSuites.effect->clipGetHandle(inst, kRefClipName, &refClip, nullptr) == kOfxStatOK && refClip) {
            OfxPropertySetHandle refClipProps = nullptr;
            int connected = 0;
            if (gSuites.effect->clipGetPropertySet(refClip, &refClipProps) == kOfxStatOK && refClipProps)
                gSuites.prop->propGetInt(refClipProps, kOfxImageClipPropConnected, 0, &connected);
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
        auto* data = getInstData(inst);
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

        const int methodIdx = std::clamp(gSuites.getInt(pSet, kMethod, time, 0), 0, 2);
        const float guard   = static_cast<float>(gSuites.getDouble(pSet, kGamutGuard, time, 0.50));
        PaletteParams pp;
        pp.method            = static_cast<PaletteMethod>(methodIdx);
        pp.lumaStrength      = static_cast<float>(gSuites.getDouble(pSet, kLumaStrength, time, 0.75));
        pp.chromaStrength    = static_cast<float>(gSuites.getDouble(pSet, kChromaStrength, time, 0.85));
        pp.gamutGuard        = guard;
        pp.protectPeople     = static_cast<float>(gSuites.getDouble(pSet, kProtectPeople, time, 0.0));
        pp.masterMix         = mixCheck;
        pp.skin.toneCorrect  = static_cast<float>(gSuites.getDouble(pSet, kSkinCorrect, time, 0.0));
        pp.skin.warmthRosy   = static_cast<float>(gSuites.getDouble(pSet, kSkinWarmRosy, time, 0.0));
        pp.skin.richness     = static_cast<float>(gSuites.getDouble(pSet, kSkinRichness, time, 0.0));
        pp.skin.uniformity   = static_cast<float>(gSuites.getDouble(pSet, kSkinUniformity, time, 0.0));
        pp.skin.lumaLift     = static_cast<float>(gSuites.getDouble(pSet, kSkinLumaLift, time, 0.0));
        pp.skin.aiPeopleOnly = (gSuites.getInt(pSet, kSkinAiOnly, time, 0) != 0);

        if (refRgb32f.empty() && !pp.skin.isActive()) {
            copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            return kOfxStatOK;
        }

        Lut3D lut;
        if (refRgb32f.empty()) {
            lut = buildIdentityLut(17);
            if (data) { std::lock_guard<std::mutex> lk(data->mtx); data->cachedLut = lut; }
        } else {
            const int guardQ = static_cast<int>(std::lround(guard * 100.0f));
            const bool lockSrc = (gSuites.getInt(pSet, kLockSource, time, 1) != 0);
            const uint64_t refH = hashSmallRgb(refRgb32f);
            bool needThumb = true;
            if (data && lockSrc) { std::lock_guard<std::mutex> lk(data->mtx); needThumb = !data->hasLockedSrc; }
            cv::Mat thumbRgb, thumbLum;
            if (needThumb) {
                downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, 64, thumbRgb, thumbLum);
            }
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
        }

        const bool needsPpl = (pp.protectPeople > 0.001f || (pp.skin.aiPeopleOnly && pp.skin.isActive()));
        const ComputeBackend backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
        const float snap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));

        // PRIMARY HARDWARE GPU PATH FOR CPU-ONLY OFX HOSTS (e.g. Lightworks 2026!)
        if (backend != ComputeBackend::CpuOnly) {
            auto fetchPpl = [&](const cv::Mat& smallRgb, const cv::Mat& smallLuma) -> cv::Mat {
                InferenceRequest req;
                req.kind = ModelKind::VideoHuman;
                req.backend = backend;
                req.modelsDir = gSuites.getString(pSet, kModelsDir);
                req.depthLongSide = 384; // Fast RVM video resolution (~7ms CPU); GPU Guided Filter snaps to 4K!
                req.frameIndex = static_cast<int>(std::lround(time));
                req.frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
                req.useDiskCache = (gSuites.getInt(pSet, kUseDiskCache, time, 0) != 0);
                const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);
                if (data) {
                    std::lock_guard<std::mutex> lk(data->mtx);
                    if (!data->glCachedPeopleRaw.empty() &&
                        data->glPplFrameIdx == req.frameIndex &&
                        data->glPplHash == fHash) {
                        return data->glCachedPeopleRaw;
                    }
                }
                InferenceOutput pInf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
                if (pInf.ok && !pInf.matte32f.empty()) {
                    if (data) {
                        std::lock_guard<std::mutex> lk(data->mtx);
                        data->glCachedPeopleRaw = pInf.matte32f;
                        data->glPplFrameIdx = req.frameIndex;
                        data->glPplHash = fHash;
                    }
                    return pInf.matte32f;
                }
                return {};
            };

            double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
            if (KinemaGL::instance().renderPaletteCpuOffload(
                    static_cast<const uint8_t*>(srcPtr), srcRB,
                    static_cast<uint8_t*>(dstPtr), dstRB,
                    pd, w, h, flipY, lut, pp, viewModeCheck, snap,
                    needsPpl ? 384 : 0, fetchPpl, &upMs, &aiMs, &gpuMs, &rdMs)) {
                gSuites.effect->clipReleaseImage(srcImg);
                gSuites.effect->clipReleaseImage(dstImg);
                if (std::getenv("KINEMA_DIAG_LOG")) {
                    const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tPalStart).count();
                    const char* dTag = (pd == PixelDepth::Float32) ? "F32" : (pd == PixelDepth::Short16 ? "U16" : "U8");
                    if (FILE* f = std::fopen("/tmp/kinema_diag.txt", "a")) {
                        std::fprintf(f, "[Palette] GPU(EGL) %.1fms [up %.1f + AI %.1f + gpu %.1f + rd %.1f] %dx%d %s\n",
                                     totMs, upMs, aiMs, gpuMs, rdMs, w, h, dTag);
                        std::fclose(f);
                    }
                }
                return kOfxStatOK;
            }
        }

        if (viewModeCheck != 4) {
            GuidedCoeffs guidedPpl;
            if (needsPpl) {
                cv::Mat smallRgb, smallLuma;
                downsampleOfxToBase(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, 640, smallRgb, smallLuma);
                InferenceRequest req;
                req.kind = ModelKind::VideoHuman;
                req.backend = backend;
                req.modelsDir = gSuites.getString(pSet, kModelsDir);
                req.frameIndex = static_cast<int>(std::lround(time));
                req.frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
                req.useDiskCache = (gSuites.getInt(pSet, kUseDiskCache, time, 0) != 0);
                const int snapQ = static_cast<int>(std::lround(snap * 100.0f));
                const uint64_t fHash = KinemaCore::computeFrameHash(smallLuma);
                bool hit = false;
                if (data) {
                    std::lock_guard<std::mutex> lk(data->mtx);
                    if (data->gcCachedPeople.valid() && data->gcPplFrameIdx == req.frameIndex &&
                        data->gcPplHash == fHash && data->gcPplSnapQ == snapQ) {
                        guidedPpl = data->gcCachedPeople; hit = true;
                    }
                }
                if (!hit) {
                    InferenceOutput pInf = KinemaCore::instance().getOrInfer(smallRgb, smallLuma, req);
                    if (pInf.ok && !pInf.matte32f.empty()) {
                        guidedPpl = computeGuidedCoeffs(pInf.matte32f, smallLuma, snap);
                        if (data) {
                            std::lock_guard<std::mutex> lk(data->mtx);
                            data->gcCachedPeople = guidedPpl; data->gcPplFrameIdx = req.frameIndex;
                            data->gcPplHash = fHash; data->gcPplSnapQ = snapQ;
                        }
                    }
                }
            }

            applyPaletteDirectOfx(static_cast<const uint8_t*>(srcPtr), srcRB,
                                  static_cast<uint8_t*>(dstPtr), dstRB,
                                  pd, w, h, flipY, lut, pp, viewModeCheck,
                                  guidedPpl.valid() ? &guidedPpl : nullptr);
            gSuites.effect->clipReleaseImage(srcImg);
            gSuites.effect->clipReleaseImage(dstImg);
            if (std::getenv("KINEMA_DIAG_LOG")) {
                const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tPalStart).count();
                if (FILE* f = std::fopen("/tmp/kinema_diag.txt", "a")) {
                    std::fprintf(f, "[Palette] FastCPU %.1fms %dx%d\n", totMs, w, h);
                    std::fclose(f);
                }
            }
            return kOfxStatOK;
        }
    }

    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    // 1. Obtain Reference image: connected Reference clip (General context) OR Reference Image File
    cv::Mat refRgb32f;
    OfxImageClipHandle refClip = nullptr;
    if (gSuites.effect->clipGetHandle(inst, kRefClipName, &refClip, nullptr) == kOfxStatOK && refClip) {
        OfxPropertySetHandle refClipProps = nullptr;
        int connected = 0;
        if (gSuites.effect->clipGetPropertySet(refClip, &refClipProps) == kOfxStatOK && refClipProps) {
            gSuites.prop->propGetInt(refClipProps, kOfxImageClipPropConnected, 0, &connected);
        }
        if (connected) {
            OfxPropertySetHandle refImg = nullptr;
            if (gSuites.effect->clipGetImage(refClip, time, nullptr, &refImg) == kOfxStatOK && refImg) {
                void* rPtr = nullptr;
                int rRB = 0, rB[4] = {0};
                char* rDepth = nullptr;
                gSuites.prop->propGetPointer(refImg, kOfxImagePropData, 0, &rPtr);
                gSuites.prop->propGetInt(refImg, kOfxImagePropRowBytes, 0, &rRB);
                gSuites.prop->propGetIntN(refImg, kOfxImagePropBounds, 4, rB);
                gSuites.prop->propGetString(refImg, kOfxImageEffectPropPixelDepth, 0, &rDepth);
                PixelDepth rpd = parsePixelDepth(rDepth);
                int rw = rB[2] - rB[0], rh = rB[3] - rB[1];
                if (rPtr && rw > 0 && rh > 0 && rpd != PixelDepth::Unknown) {
                    cv::Mat rLum, rAlp;
                    ofxToFloatFrames(static_cast<const uint8_t*>(rPtr), rRB, rpd, rw, rh, flipY, refRgb32f, rLum, rAlp);
                }
                gSuites.effect->clipReleaseImage(refImg);
            }
        }
    }

    auto* data = getInstData(inst);
    if (refRgb32f.empty()) {
        std::string refPath = gSuites.getString(pSet, kRefPath);
        if (!refPath.empty() && data) {
            std::error_code ec;
            int64_t mtime = 0;
            if (fs::exists(refPath, ec)) {
                mtime = static_cast<int64_t>(fs::last_write_time(refPath, ec).time_since_epoch().count());
            }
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

    const int viewMode = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 4);

    // Read Skin Tone Perfector & Palette params early so Skin Tone Perfector works even WITHOUT a Reference Image!
    const int methodIdx   = std::clamp(gSuites.getInt(pSet, kMethod, time, 0), 0, 2);
    const float guard     = static_cast<float>(gSuites.getDouble(pSet, kGamutGuard, time, 0.50));
    PaletteParams pp;
    pp.method            = static_cast<PaletteMethod>(methodIdx);
    pp.lumaStrength      = static_cast<float>(gSuites.getDouble(pSet, kLumaStrength, time, 0.75));
    pp.chromaStrength    = static_cast<float>(gSuites.getDouble(pSet, kChromaStrength, time, 0.85));
    pp.gamutGuard        = guard;
    pp.protectPeople     = static_cast<float>(gSuites.getDouble(pSet, kProtectPeople, time, 0.0));
    pp.masterMix         = static_cast<float>(gSuites.getDouble(pSet, kMasterMix, time, 1.0));
    pp.skin.toneCorrect  = static_cast<float>(gSuites.getDouble(pSet, kSkinCorrect, time, 0.0));
    pp.skin.warmthRosy   = static_cast<float>(gSuites.getDouble(pSet, kSkinWarmRosy, time, 0.0));
    pp.skin.richness     = static_cast<float>(gSuites.getDouble(pSet, kSkinRichness, time, 0.0));
    pp.skin.uniformity   = static_cast<float>(gSuites.getDouble(pSet, kSkinUniformity, time, 0.0));
    pp.skin.lumaLift     = static_cast<float>(gSuites.getDouble(pSet, kSkinLumaLift, time, 0.0));
    pp.skin.aiPeopleOnly = (gSuites.getInt(pSet, kSkinAiOnly, time, 0) != 0);

    if (refRgb32f.empty() && !pp.skin.isActive() && viewMode != 4) {
        copyOfxPassThrough(static_cast<const uint8_t*>(srcPtr), srcRB, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h);
        gSuites.effect->clipReleaseImage(srcImg);
        gSuites.effect->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    // 2. Solve or fetch cached 17^3 3D LUT (or identity LUT when running Skin Tone Perfector standalone!)
    Lut3D lut;
    if (refRgb32f.empty()) {
        lut = buildIdentityLut(17);
        if (data) {
            std::lock_guard<std::mutex> lk(data->mtx);
            data->cachedLut = lut;
        }
    } else {
        const int guardQ      = static_cast<int>(std::lround(guard * 100.0f));
        const bool lockSrc    = (gSuites.getInt(pSet, kLockSource, time, 1) != 0);
        const uint64_t refH   = hashSmallRgb(refRgb32f);

        if (data) {
            std::lock_guard<std::mutex> lk(data->mtx);
            cv::Mat sampleSrc;
            uint64_t srcH = 0;
            if (lockSrc) {
                if (!data->hasLockedSrc) {
                    cv::resize(rgb32f, data->lockedSrcThumb, cv::Size(64, 64), 0.0, 0.0, cv::INTER_AREA);
                    data->lockedSrcHash = hashSmallRgb(data->lockedSrcThumb);
                    data->hasLockedSrc = true;
                }
                sampleSrc = data->lockedSrcThumb;
                srcH = data->lockedSrcHash;
            } else {
                cv::resize(rgb32f, sampleSrc, cv::Size(64, 64), 0.0, 0.0, cv::INTER_AREA);
                srcH = hashSmallRgb(sampleSrc);
            }

            if (!data->cachedLut.valid() ||
                data->lutKeySrcHash != srcH ||
                data->lutKeyRefHash != refH ||
                data->lutKeyMethod != methodIdx ||
                data->lutKeyGuardQ != guardQ) {
                data->cachedLut = solvePaletteLut(sampleSrc, refRgb32f,
                                                  static_cast<PaletteMethod>(methodIdx), guard, 17);
                data->lutKeySrcHash = srcH;
                data->lutKeyRefHash = refH;
                data->lutKeyMethod  = methodIdx;
                data->lutKeyGuardQ  = guardQ;
            }
            lut = data->cachedLut;
        } else {
            lut = solvePaletteLut(rgb32f, refRgb32f, static_cast<PaletteMethod>(methodIdx), guard, 17);
        }
    }

    // 3. Optional AI People Mask (zero AI cost unless Protect People > 0 or Skin AI People Only enabled!)
    cv::Mat peopleMatte;
    if (pp.protectPeople > 0.001f || (pp.skin.aiPeopleOnly && (pp.skin.isActive() || viewMode == 4))) {
        InferenceRequest req;
        req.kind = ModelKind::VideoHuman;
        req.backend = static_cast<ComputeBackend>(std::clamp(gSuites.getInt(pSet, kBackend, time, 0), 0, 3));
        req.modelsDir = gSuites.getString(pSet, kModelsDir);
        req.frameIndex = static_cast<int>(std::lround(time));
        req.frameStride = std::clamp(gSuites.getInt(pSet, kFrameStride, time, 0), 0, 2) + 1;
        req.useDiskCache = (gSuites.getInt(pSet, kUseDiskCache, time, 0) != 0);

        const float snap = static_cast<float>(gSuites.getDouble(pSet, kEdgeSnap, time, 0.65));
        const int snapQ = static_cast<int>(std::lround(snap * 100.0f));
        const uint64_t fHash = KinemaCore::computeFrameHash(luma32f);
        bool hitPpl = false;
        if (data) {
            std::lock_guard<std::mutex> lk(data->mtx);
            if (!data->cachedPeopleMatte.empty() &&
                data->pplKeyFrameIdx == req.frameIndex &&
                data->pplKeyFrameHash == fHash &&
                data->pplKeyW == w && data->pplKeyH == h &&
                data->pplKeySnapQ == snapQ) {
                peopleMatte = data->cachedPeopleMatte;
                hitPpl = true;
            }
        }
        if (!hitPpl) {
            InferenceOutput pInf = KinemaCore::instance().getOrInfer(rgb32f, luma32f, req);
            if (pInf.ok && !pInf.matte32f.empty()) {
                peopleMatte = refineMatteWithGuide(pInf.matte32f, luma32f, snap);
                if (data) {
                    std::lock_guard<std::mutex> lk(data->mtx);
                    data->cachedPeopleMatte = peopleMatte;
                    data->pplKeyFrameIdx = req.frameIndex;
                    data->pplKeyFrameHash = fHash;
                    data->pplKeyW = w;
                    data->pplKeyH = h;
                    data->pplKeySnapQ = snapQ;
                }
            }
        }
    }

    cv::Mat outRgb = (viewMode == 4)
        ? renderSkinMaskPreview(rgb32f, pp.skin, peopleMatte)
        : applyPaletteLut(rgb32f, lut, pp, peopleMatte);

    if (viewMode == 1) {
        const int midX = w / 2;
        for (int y = 0; y < h; ++y) {
            const cv::Vec3f* s = rgb32f.ptr<cv::Vec3f>(y);
            cv::Vec3f* o = outRgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < midX; ++x) o[x] = s[x];
            if (midX < w) o[midX] = cv::Vec3f(0.95f, 0.95f, 0.95f);
        }
    } else if (viewMode == 2 && !refRgb32f.empty()) {
        drawReferencePiP(outRgb, refRgb32f);
    } else if (viewMode == 3 && !lut.refSwatches.empty()) {
        drawPaletteSwatches(outRgb, lut.refSwatches);
    }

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
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return onDescribeInContext(eff, inArgs);
    if (std::strcmp(action, kOfxActionCreateInstance) == 0) return onCreateInstance(eff);
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return onDestroyInstance(eff);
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
    if (std::strcmp(action, kOfxActionInstanceChanged) == 0) return onInstanceChanged(eff, inArgs);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return onRender(eff, inArgs);
    return kOfxStatReplyDefault;
}

void setHost(OfxHost* h) { gSuites.host = h; }

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi, 1, kId, 1, 0, setHost, pluginMain
};

} // namespace

OfxPlugin* getPalettePlugin() { return &gPlugin; }

} // namespace kinema
