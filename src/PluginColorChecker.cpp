#include "KinemaColorChecker.h"
#include "KinemaCore.h"
#include "KinemaMatte.h"
#include "KinemaPlugins.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

namespace fs = std::filesystem;

namespace kinema {
namespace {

static HostSuites gSuites;

constexpr const char* kName      = "Kinema Color Checker";
constexpr const char* kShortName = "KinemaChecker";
constexpr const char* kLongName  = "Kinema Color Checker - 24-Patch Camera Color Match (Log / RAW / Rec.709 / Rec.2020 / HLG)";
constexpr const char* kGrouping  = "Kinema";
constexpr const char* kId        = "com.kinema.ofx.ColorChecker";

constexpr const char* kSourceSpace    = "sourceSpace";
constexpr const char* kTargetSpace    = "targetSpace";
constexpr const char* kSolveMode      = "solveMode";
constexpr const char* kChartRotation  = "chartRotation";

constexpr const char* kAutoDetectBtn  = "autoDetectBtn";
constexpr const char* kCalibrateBtn   = "calibrateBtn";
constexpr const char* kResetCalibBtn  = "resetCalibBtn";

constexpr const char* kCornerTL       = "cornerTL";
constexpr const char* kCornerTR       = "cornerTR";
constexpr const char* kCornerBR       = "cornerBR";
constexpr const char* kCornerBL       = "cornerBL";
constexpr const char* kShowOverlay    = "showOverlay";

constexpr const char* kStrength       = "strength";
constexpr const char* kWbStrength     = "wbStrength";
constexpr const char* kExposureMatch  = "exposureMatch";
constexpr const char* kExposureTrimEV = "exposureTrimEV";
constexpr const char* kHighlightRoll  = "highlightRoll";
constexpr const char* kRegularization = "regularization";

constexpr const char* kViewMode       = "viewMode";
constexpr const char* kExportLutBtn   = "exportLutBtn";
constexpr const char* kFlipY          = "flipInputY";
constexpr const char* kStatus         = "statusMsg";
constexpr const char* kCalibData      = "calibData";
constexpr const char* kRefreshRev     = "refreshRev";

struct CheckerInstanceData {
    std::mutex mtx;
    ColorCheckerCalibration cal;
    std::string lastDeserialized;

    // Remember the last sampled 24 patches so switching Target Space / Solver / Smoothness
    // re-solves immediately without needing to scrub back to the chart frame!
    bool hasSampledPatches = false;
    std::array<cv::Vec3f, 24> lastSampledPatches{};

    // Fallback flags in case an OFX host disallows clipGetImage during onInstanceChanged
    bool pendingCalibrate = false;
    bool pendingAutoDetect = false;

    int lastWidth  = 1920;
    int lastHeight = 1080;
};

CheckerInstanceData* getInstData(OfxImageEffectHandle inst) {
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gSuites.prop->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<CheckerInstanceData*>(ptr);
}

void setDouble2DParam(OfxParamSetHandle pSet, const char* name, double x, double y) {
    OfxParamHandle h = nullptr;
    if (gSuites.param->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
        gSuites.param->paramSetValue(h, x, y);
    }
}

std::array<cv::Point2f, 4> readCornersNorm(OfxParamSetHandle pSet, double time, int w, int h, bool flipY) {
    static const char* kNames[4] = { kCornerTL, kCornerTR, kCornerBR, kCornerBL };
    // Default centered 6:4 ColorChecker box in OpenFX normalized coordinates (Y=1 top, Y=0 bottom)
    static const double kDefX[4] = { 0.25, 0.75, 0.75, 0.25 };
    static const double kDefY[4] = { 0.72, 0.72, 0.28, 0.28 };

    std::array<cv::Point2f, 4> out;
    for (int i = 0; i < 4; ++i) {
        double x = kDefX[i], y = kDefY[i];
        gSuites.getDouble2D(pSet, kNames[i], time, x, y);
        if (x > 1.5 || y > 1.5) {
            x /= static_cast<double>(std::max(1, w));
            y /= static_cast<double>(std::max(1, h));
        }
        x = std::clamp(x, 0.0, 1.0);
        y = std::clamp(y, 0.0, 1.0);
        out[i] = cv::Point2f(static_cast<float>(x),
                             flipY ? static_cast<float>(1.0 - y) : static_cast<float>(y));
    }
    return out;
}

void writeCornersNorm(OfxParamSetHandle pSet, double time, int w, int h, bool flipY,
                      const std::array<cv::Point2f, 4>& cornersNorm) {
    static const char* kNames[4] = { kCornerTL, kCornerTR, kCornerBR, kCornerBL };

    // Detect whether the host stores XYAbsolute params in canonical pixels (> 1.5) or normalized [0..1]
    bool hostUsesPixels = false;
    for (int i = 0; i < 4; ++i) {
        double cx = 0.0, cy = 0.0;
        gSuites.getDouble2D(pSet, kNames[i], time, cx, cy);
        if (cx > 1.5 || cy > 1.5) {
            hostUsesPixels = true;
            break;
        }
    }

    for (int i = 0; i < 4; ++i) {
        double nx = std::clamp(static_cast<double>(cornersNorm[i].x), 0.0, 1.0);
        double ny = std::clamp(static_cast<double>(cornersNorm[i].y), 0.0, 1.0);
        double ofxY = flipY ? (1.0 - ny) : ny;
        if (hostUsesPixels) {
            setDouble2DParam(pSet, kNames[i], nx * std::max(1, w), ofxY * std::max(1, h));
        } else {
            setDouble2DParam(pSet, kNames[i], nx, ofxY);
        }
    }
}

ColorCheckerApplyParams readApplyParams(OfxParamSetHandle pSet, double time) {
    ColorCheckerApplyParams ap;
    ap.strength       = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kStrength,       time, 1.0),  0.0, 1.0));
    ap.wbStrength     = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kWbStrength,     time, 1.0),  0.0, 1.0));
    ap.exposureMatch  = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kExposureMatch,  time, 1.0),  0.0, 1.0));
    ap.exposureTrimEV = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kExposureTrimEV, time, 0.0), -3.0, 3.0));
    ap.highlightRoll  = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kHighlightRoll,  time, 0.50), 0.0, 1.0));
    return ap;
}

bool fetchSourceFrameRgb32f(OfxImageEffectHandle inst, double time, bool flipY,
                            cv::Mat& outRgb32f, int& outW, int& outH) {
    OfxImageClipHandle srcClip = nullptr;
    if (gSuites.effect->clipGetHandle(inst, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr) != kOfxStatOK || !srcClip) {
        return false;
    }
    OfxPropertySetHandle srcImg = nullptr;
    if (gSuites.effect->clipGetImage(srcClip, time, nullptr, &srcImg) != kOfxStatOK || !srcImg) {
        return false;
    }

    void* srcPtr = nullptr;
    int srcRB = 0;
    int sB[4] = {0, 0, 0, 0};
    char* depthStr = nullptr;
    gSuites.prop->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
    gSuites.prop->propGetInt(srcImg, kOfxImagePropRowBytes, 0, &srcRB);
    gSuites.prop->propGetIntN(srcImg, kOfxImagePropBounds, 4, sB);
    gSuites.prop->propGetString(srcImg, kOfxImageEffectPropPixelDepth, 0, &depthStr);

    const PixelDepth pd = parsePixelDepth(depthStr);
    const int w = sB[2] - sB[0];
    const int h = sB[3] - sB[1];
    bool ok = false;
    if (srcPtr && w > 0 && h > 0 && pd != PixelDepth::Unknown) {
        cv::Mat luma32f, alpha32f;
        ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, outRgb32f, luma32f, alpha32f);
        outW = w;
        outH = h;
        ok = !outRgb32f.empty();
    }
    gSuites.effect->clipReleaseImage(srcImg);
    return ok;
}

void syncCalibrationFromParam(OfxParamSetHandle pSet, CheckerInstanceData* data) {
    if (!data) return;
    std::string raw = gSuites.getString(pSet, kCalibData);
    std::lock_guard<std::mutex> lk(data->mtx);
    if (raw == data->lastDeserialized) return;
    data->lastDeserialized = raw;
    if (raw.empty()) {
        data->cal = ColorCheckerCalibration{};
    } else {
        ColorCheckerCalibration parsed;
        if (deserializeCalibration(raw, parsed)) {
            data->cal = parsed;
        }
    }
}

std::string formatCalibStatus(const ColorCheckerCalibration& cal) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "Calibrated! dE %.1f -> %.1f | WB (%.2f, %.2f, %.2f) | Uncheck Overlay to hide grid",
                  cal.deltaEBefore, cal.deltaEAfter,
                  cal.wbGain[0], cal.wbGain[1], cal.wbGain[2]);
    return std::string(buf);
}

OfxStatus onDescribe(OfxImageEffectHandle eff) {
    OfxPropertySetHandle props = nullptr;
    gSuites.effect->getPropertySet(eff, &props);
    gSuites.prop->propSetString(props, kOfxPropLabel, 0, kName);
    gSuites.prop->propSetString(props, kOfxPropShortLabel, 0, kShortName);
    gSuites.prop->propSetString(props, kOfxPropLongLabel, 0, kLongName);
    gSuites.prop->propSetString(props, kOfxPropPluginDescription, 0,
        "24-patch ColorChecker Classic camera color calibration and matching for Log (S-Log3, C-Log2, V-Log, F-Log2, Universal Log), "
        "RAW/Linear, Rec.709, Rec.2020, and HLG footage. Includes chart auto-detection, interactive 4-corner grid, "
        "persistent calibration across exports, and 33x33x33 .cube 3D LUT export.");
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

    // --- Color Space Pipeline ---
    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kSourceSpace, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Source Camera Space");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Select your camera recording profile so Kinema linearizes the 24 chart patches accurately before solving");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Rec.709 / sRGB (Standard)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Rec.2020 SDR");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "HLG (Rec.2100 BT.2020)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Linear / RAW (Rec.709)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Linear / RAW (Rec.2020)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 5, "Sony S-Log3 / S-Gamut3");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 6, "Canon C-Log2 / Cinema");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 7, "Panasonic V-Log / V-Gamut");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 8, "Fujifilm F-Log2 / F-Gamut");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 9, "Universal Log / Flat (Auto-Fit)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kTargetSpace, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Target Output Space");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Delivery color space. Choose 'Keep Source Log' to match cameras cleanly BEFORE a creative LUT!");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Rec.709 / sRGB Delivery");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Rec.2020 SDR Delivery");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "HLG (Rec.2100 BT.2020 HDR)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Linear / RAW (Rec.709)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 4, "Keep Source Log (Pre-LUT Match)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kSolveMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Color Solver");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "3x3 Matrix is broadcast/cinema clean and ultra-smooth; 3x6 Root-Polynomial achieves tighter match under tricky mixed LED lighting");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "3x3 Cinema Matrix (Cleanest)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "3x6 Root-Polynomial (Highest Accuracy)");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kChartRotation, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Chart Orientation");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Rotate the 24-patch template if the ColorChecker Classic was held sideways or upside down (Patch 1 = Dark Skin, Patch 19 = White)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Normal (0 deg: Dark Skin Top-Left)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Rotated 90 CW");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Upside Down (180 deg)");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 3, "Rotated 90 CCW");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    // --- Chart Alignment & Sampling Actions ---
    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kAutoDetectBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "1. Auto-Detect ColorChecker");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Automatically locates the 24-patch ColorChecker Classic on the current frame and moves the 4 corner pins");

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kCalibrateBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "2. Sample & Calibrate Chart");
    gSuites.prop->propSetString(p, kOfxParamPropHint, 0,
        "Samples the 24 patches inside the grid and locks the color calibration for the entire clip and exports");

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kResetCalibBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Reset Calibration");

    // --- 4 Interactive Corner Pins ---
    auto defineCorner = [&](const char* id, const char* label, const char* hint, double dx, double dy) {
        gSuites.param->paramDefine(pSet, kOfxParamTypeDouble2D, id, &p);
        gSuites.prop->propSetString(p, kOfxPropLabel, 0, label);
        gSuites.prop->propSetString(p, kOfxParamPropHint, 0, hint);
        gSuites.prop->propSetString(p, kOfxParamPropDoubleType, 0, kOfxParamDoubleTypeXYAbsolute);
        gSuites.prop->propSetString(p, kOfxParamPropDefaultCoordinateSystem, 0, kOfxParamCoordinatesNormalised);
        gSuites.prop->propSetDouble(p, kOfxParamPropDefault, 0, dx);
        gSuites.prop->propSetDouble(p, kOfxParamPropDefault, 1, dy);
        gSuites.prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    };
    defineCorner(kCornerTL, "Corner Top-Left (Dark Skin)",    "Place on outer top-left corner of the 24-patch ColorChecker grid",     0.25, 0.72);
    defineCorner(kCornerTR, "Corner Top-Right (Bluish Green)","Place on outer top-right corner of the 24-patch ColorChecker grid",    0.75, 0.72);
    defineCorner(kCornerBR, "Corner Bottom-Right (Black)",    "Place on outer bottom-right corner of the 24-patch ColorChecker grid", 0.75, 0.28);
    defineCorner(kCornerBL, "Corner Bottom-Left (White)",     "Place on outer bottom-left corner of the 24-patch ColorChecker grid",  0.25, 0.28);

    gSuites.defineBool(pSet, kShowOverlay, "Show 24-Patch Grid Overlay",
                       "Displays the 4x6 perspective patch grid and calibrated swatch comparison. Turn off after verifying calibration", 1);

    // --- Refinement Controls ---
    gSuites.defineDouble(pSet, kStrength, "Calibration Strength",
                         "Overall blend between original signal and ColorChecker calibration", 1.0, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kWbStrength, "White Balance Match",
                         "Strength of neutral gray-row white balance correction", 1.0, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kExposureMatch, "Auto Exposure Match",
                         "Matches chart mid-grey reflectance to reference exposure (0 = keep camera exposure)", 1.0, 0.0, 1.0, 0.0, 1.0, true);
    gSuites.defineDouble(pSet, kExposureTrimEV, "Exposure Trim (EV)",
                         "Fine scene-linear exposure trim in stops (-3 to +3 EV)", 0.0, -3.0, 3.0, -2.0, 2.0, true);
    gSuites.defineDouble(pSet, kHighlightRoll, "Highlight Rolloff (Log/HDR -> SDR)",
                         "Soft filmic highlight knee when converting wide-gamut Log or Linear footage to Rec.709/Rec.2020",
                         0.50, 0.0, 1.0, 0.0, 1.0, false);
    gSuites.defineDouble(pSet, kRegularization, "Matrix Smoothness",
                         "Ridge regularization toward clean neutral matrix (higher = smoother gradients & skin under noisy lighting)",
                         0.25, 0.0, 1.0, 0.0, 1.0, false);

    gSuites.param->paramDefine(pSet, kOfxParamTypeChoice, kViewMode, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "View Mode");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Calibrated Result");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Split Before / After");
    gSuites.prop->propSetString(p, kOfxParamPropChoiceOption, 2, "Original + Chart Alignment");
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);

    gSuites.param->paramDefine(pSet, kOfxParamTypePushButton, kExportLutBtn, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Export .cube 3D LUT (33x33x33)...");

    gSuites.defineBool(pSet, kFlipY, "Vertical Flip Fix (Host Y)", "Enabled for bottom-up OpenFX hosts", 1);

    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kStatus, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Calibration Status");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0,
        "Align 4 corners (or click Auto-Detect), then click Sample & Calibrate Chart");
    gSuites.prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gSuites.prop->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    gSuites.prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

    // Hidden persistent calibration payload so Lightworks project saves & export clones retain calibration!
    gSuites.param->paramDefine(pSet, kOfxParamTypeString, kCalibData, &p);
    gSuites.prop->propSetString(p, kOfxPropLabel, 0, "Calibration Data");
    gSuites.prop->propSetString(p, kOfxParamPropDefault, 0, "");
    gSuites.prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
    gSuites.prop->propSetInt(p, kOfxParamPropPersistant, 0, 1);
    gSuites.prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    gSuites.param->paramDefine(pSet, kOfxParamTypeInteger, kRefreshRev, &p);
    gSuites.prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gSuites.prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
    gSuites.prop->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gSuites.prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    return kOfxStatOK;
}

OfxStatus onCreateInstance(OfxImageEffectHandle inst) {
    auto* data = new CheckerInstanceData();
    OfxPropertySetHandle props = nullptr;
    if (gSuites.effect->getPropertySet(inst, &props) == kOfxStatOK && props) {
        gSuites.prop->propSetPointer(props, kOfxPropInstanceData, 0, data);
    } else {
        delete data;
        return kOfxStatOK;
    }

    OfxParamSetHandle pSet = nullptr;
    if (gSuites.effect->getParamSet(inst, &pSet) == kOfxStatOK && pSet) {
        syncCalibrationFromParam(pSet, data);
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
    auto* data = getInstData(inst);
    if (!data) return kOfxStatReplyDefault;

    double time = 0.0;
    gSuites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    const bool flipY = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);

    // 1. Auto-Detect ColorChecker
    if (std::strcmp(name, kAutoDetectBtn) == 0) {
        cv::Mat rgb32f;
        int w = 0, h = 0;
        if (fetchSourceFrameRgb32f(inst, time, flipY, rgb32f, w, h)) {
            const auto srcSpace = static_cast<CheckerSourceSpace>(
                std::clamp(gSuites.getInt(pSet, kSourceSpace, time, 0), 0, 9));
            std::array<cv::Point2f, 4> found{};
            if (autoDetectColorChecker(rgb32f, srcSpace, found)) {
                writeCornersNorm(pSet, time, w, h, flipY, found);
                gSuites.setInt(pSet, kShowOverlay, 1);
                gSuites.setString(pSet, kStatus,
                    "Chart detected! Verify 24 boxes align, then click '2. Sample & Calibrate Chart'");
            } else {
                gSuites.setString(pSet, kStatus,
                    "Auto-detect could not lock onto chart — drag the 4 Corner pins onto the chart edges");
            }
            {
                std::lock_guard<std::mutex> lk(data->mtx);
                data->lastWidth = w;
                data->lastHeight = h;
                data->pendingAutoDetect = false;
            }
            gSuites.bumpInt(pSet, kRefreshRev);
        } else {
            {
                std::lock_guard<std::mutex> lk(data->mtx);
                data->pendingAutoDetect = true;
            }
            gSuites.setString(pSet, kStatus, "Queued chart auto-detect on next render...");
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    // 2. Sample & Calibrate Chart
    if (std::strcmp(name, kCalibrateBtn) == 0) {
        cv::Mat rgb32f;
        int w = 0, h = 0;
        if (fetchSourceFrameRgb32f(inst, time, flipY, rgb32f, w, h)) {
            const auto corners  = readCornersNorm(pSet, time, w, h, flipY);
            const int  rotTurns = std::clamp(gSuites.getInt(pSet, kChartRotation, time, 0), 0, 3);
            const auto srcSpace = static_cast<CheckerSourceSpace>(
                std::clamp(gSuites.getInt(pSet, kSourceSpace, time, 0), 0, 9));
            const auto dstSpace = static_cast<CheckerTargetSpace>(
                std::clamp(gSuites.getInt(pSet, kTargetSpace, time, 0), 0, 4));
            const auto solveMode = static_cast<CheckerSolveMode>(
                std::clamp(gSuites.getInt(pSet, kSolveMode, time, 0), 0, 1));
            const float reg = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kRegularization, time, 0.25), 0.0, 1.0));

            const auto sampled = sampleCheckerPatches(rgb32f, corners, rotTurns);
            ColorCheckerCalibration cal = solveColorChecker(sampled, srcSpace, dstSpace, solveMode, reg);
            const std::string serialized = serializeCalibration(cal);
            {
                std::lock_guard<std::mutex> lk(data->mtx);
                data->cal = cal;
                data->lastSampledPatches = sampled;
                data->hasSampledPatches = true;
                data->lastDeserialized = serialized;
                data->lastWidth = w;
                data->lastHeight = h;
                data->pendingCalibrate = false;
            }
            gSuites.setString(pSet, kCalibData, serialized);
            gSuites.setString(pSet, kStatus, formatCalibStatus(cal));
            gSuites.bumpInt(pSet, kRefreshRev);
        } else {
            {
                std::lock_guard<std::mutex> lk(data->mtx);
                data->pendingCalibrate = true;
            }
            gSuites.setString(pSet, kStatus, "Queued ColorChecker sampling on next render...");
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    // 3. Reset Calibration
    if (std::strcmp(name, kResetCalibBtn) == 0) {
        {
            std::lock_guard<std::mutex> lk(data->mtx);
            data->cal = ColorCheckerCalibration{};
            data->hasSampledPatches = false;
            data->lastDeserialized.clear();
            data->pendingCalibrate = false;
            data->pendingAutoDetect = false;
        }
        gSuites.setString(pSet, kCalibData, "");
        gSuites.setInt(pSet, kShowOverlay, 1);
        gSuites.setString(pSet, kStatus, "Calibration reset — align 4 corners and click '2. Sample & Calibrate Chart'");
        gSuites.bumpInt(pSet, kRefreshRev);
        return kOfxStatOK;
    }

    // 4. Live re-solve when Target Space, Source Space, Solver, or Matrix Smoothness changes after sampling!
    if (std::strcmp(name, kSourceSpace) == 0 ||
        std::strcmp(name, kTargetSpace) == 0 ||
        std::strcmp(name, kSolveMode) == 0 ||
        std::strcmp(name, kRegularization) == 0) {
        bool canResolve = false;
        std::array<cv::Vec3f, 24> patches{};
        {
            std::lock_guard<std::mutex> lk(data->mtx);
            canResolve = data->hasSampledPatches;
            patches = data->lastSampledPatches;
        }
        if (canResolve) {
            const auto srcSpace = static_cast<CheckerSourceSpace>(
                std::clamp(gSuites.getInt(pSet, kSourceSpace, time, 0), 0, 9));
            const auto dstSpace = static_cast<CheckerTargetSpace>(
                std::clamp(gSuites.getInt(pSet, kTargetSpace, time, 0), 0, 4));
            const auto solveMode = static_cast<CheckerSolveMode>(
                std::clamp(gSuites.getInt(pSet, kSolveMode, time, 0), 0, 1));
            const float reg = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kRegularization, time, 0.25), 0.0, 1.0));

            ColorCheckerCalibration cal = solveColorChecker(patches, srcSpace, dstSpace, solveMode, reg);
            const std::string serialized = serializeCalibration(cal);
            {
                std::lock_guard<std::mutex> lk(data->mtx);
                data->cal = cal;
                data->lastDeserialized = serialized;
            }
            gSuites.setString(pSet, kCalibData, serialized);
            gSuites.setString(pSet, kStatus, formatCalibStatus(cal));
            gSuites.bumpInt(pSet, kRefreshRev);
        }
        return kOfxStatOK;
    }

    // 5. Export 33x33x33 .cube 3D LUT
    if (std::strcmp(name, kExportLutBtn) == 0) {
        syncCalibrationFromParam(pSet, data);
        ColorCheckerCalibration calCopy;
        {
            std::lock_guard<std::mutex> lk(data->mtx);
            calCopy = data->cal;
        }
        if (!calCopy.valid) {
            gSuites.setString(pSet, kStatus, "Calibrate the ColorChecker first before exporting a .cube LUT");
            return kOfxStatOK;
        }

        std::string outPath = KinemaCore::openLinuxFileDialog(
            "Kinema Color Checker: Export 3D LUT (.cube)", "kinema_colorchecker.cube",
            "3D LUT (*.cube)",
            "3D LUT (*.cube) | *.cube",
            true);
        if (!outPath.empty()) {
            ColorCheckerApplyParams ap = readApplyParams(pSet, time);
            std::string err;
            if (exportColorCheckerCubeLut(outPath, calCopy, ap, "Kinema Color Checker", &err)) {
                gSuites.setString(pSet, kStatus, "Exported 33^3 LUT: " + fs::path(outPath).filename().string());
            } else {
                gSuites.setString(pSet, kStatus, "Export failed: " + err);
            }
        }
        return kOfxStatOK;
    }

    if (std::strcmp(name, kCalibData) == 0) {
        syncCalibrationFromParam(pSet, data);
        return kOfxStatOK;
    }

    return kOfxStatReplyDefault;
}

OfxStatus onRender(OfxImageEffectHandle inst, OfxPropertySetHandle inArgs) {
    double time = 0.0;
    gSuites.prop->propGetDouble(inArgs, kOfxPropTime, 0, &time);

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

    void* srcPtr = nullptr; void* dstPtr = nullptr;
    int srcRB = 0, dstRB = 0;
    int sB[4] = {0, 0, 0, 0}, dB[4] = {0, 0, 0, 0};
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

    OfxParamSetHandle pSet = nullptr;
    gSuites.effect->getParamSet(inst, &pSet);
    auto* data = getInstData(inst);

    const bool flipY       = (gSuites.getInt(pSet, kFlipY, time, 1) != 0);
    const bool showOverlay = (gSuites.getInt(pSet, kShowOverlay, time, 1) != 0);
    const int  viewMode    = std::clamp(gSuites.getInt(pSet, kViewMode, time, 0), 0, 2);
    const int  rotTurns    = std::clamp(gSuites.getInt(pSet, kChartRotation, time, 0), 0, 3);
    const auto corners     = readCornersNorm(pSet, time, w, h, flipY);

    cv::Mat rgb32f, luma32f, alpha32f;
    ofxToFloatFrames(static_cast<const uint8_t*>(srcPtr), srcRB, pd, w, h, flipY, rgb32f, luma32f, alpha32f);

    syncCalibrationFromParam(pSet, data);

    ColorCheckerCalibration calCopy;
    if (data) {
        std::lock_guard<std::mutex> lk(data->mtx);
        data->lastWidth = w;
        data->lastHeight = h;

        // Fallback execution if host disallowed clipGetImage during onInstanceChanged
        if (data->pendingCalibrate) {
            const auto srcSpace = static_cast<CheckerSourceSpace>(
                std::clamp(gSuites.getInt(pSet, kSourceSpace, time, 0), 0, 9));
            const auto dstSpace = static_cast<CheckerTargetSpace>(
                std::clamp(gSuites.getInt(pSet, kTargetSpace, time, 0), 0, 4));
            const auto solveMode = static_cast<CheckerSolveMode>(
                std::clamp(gSuites.getInt(pSet, kSolveMode, time, 0), 0, 1));
            const float reg = static_cast<float>(std::clamp(gSuites.getDouble(pSet, kRegularization, time, 0.25), 0.0, 1.0));
            const auto sampled = sampleCheckerPatches(rgb32f, corners, rotTurns);
            data->cal = solveColorChecker(sampled, srcSpace, dstSpace, solveMode, reg);
            data->lastSampledPatches = sampled;
            data->hasSampledPatches = true;
            data->pendingCalibrate = false;
        }
        calCopy = data->cal;
    }

    const ColorCheckerApplyParams ap = readApplyParams(pSet, time);

    cv::Mat outRgb;
    if (viewMode == 2 || !calCopy.valid) {
        // Original + Chart Alignment (or before calibration has been sampled)
        outRgb = rgb32f.clone();
    } else if (viewMode == 1) {
        // Split Before / After
        cv::Mat graded = applyColorChecker(rgb32f, calCopy, ap);
        outRgb = rgb32f.clone();
        const int mid = w / 2;
        graded.colRange(mid, w).copyTo(outRgb.colRange(mid, w));
        cv::line(outRgb, cv::Point(mid, 0), cv::Point(mid, h - 1), cv::Scalar(1.0f, 1.0f, 1.0f), 2);
    } else {
        // Calibrated Result
        outRgb = applyColorChecker(rgb32f, calCopy, ap);
    }

    if (showOverlay || viewMode == 2) {
        drawColorCheckerOverlay(outRgb, corners, calCopy.valid ? &calCopy : nullptr, rotTurns);
    }

    floatFramesToOfx(outRgb, alpha32f, static_cast<uint8_t*>(dstPtr), dstRB, pd, w, h, flipY);

    gSuites.effect->clipReleaseImage(srcImg);
    gSuites.effect->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

void setHost(OfxHost* h) { gSuites.host = h; }

OfxStatus mainEntry(const char* action, const void* handle, OfxPropertySetHandle inArgs, OfxPropertySetHandle) {
    try {
        if (!action) return kOfxStatReplyDefault;
        if (std::strcmp(action, kOfxActionLoad) == 0)
            return gSuites.fetchFrom(gSuites.host) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
        if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
        if (std::strcmp(action, kOfxActionDescribe) == 0)
            return onDescribe(reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle)));
        if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0)
            return onDescribeInContext(reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle)));
        if (std::strcmp(action, kOfxActionCreateInstance) == 0)
            return onCreateInstance(reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle)));
        if (std::strcmp(action, kOfxActionDestroyInstance) == 0)
            return onDestroyInstance(reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle)));
        if (std::strcmp(action, kOfxActionInstanceChanged) == 0)
            return onInstanceChanged(reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle)), inArgs);
        if (std::strcmp(action, kOfxImageEffectActionRender) == 0)
            return onRender(reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle)), inArgs);
        return kOfxStatReplyDefault;
    } catch (...) {
        return kOfxStatFailed;
    }
}

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi,
    1,
    kId,
    1,
    0,
    setHost,
    mainEntry
};

} // namespace

OfxPlugin* getColorCheckerPlugin() { return &gPlugin; }

} // namespace kinema
