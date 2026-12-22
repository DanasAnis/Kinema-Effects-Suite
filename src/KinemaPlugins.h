#pragma once

#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"

#include <cstring>
#include <string>

namespace kinema {

struct HostSuites {
    OfxHost*                           host = nullptr;
    OfxImageEffectSuiteV1*             effect = nullptr;
    OfxPropertySuiteV1*                prop = nullptr;
    OfxParameterSuiteV1*               param = nullptr;
    OfxImageEffectOpenGLRenderSuiteV1* gl = nullptr;
    bool                               hostSupportsGL = false;

    bool fetchFrom(OfxHost* h) {
        host = h;
        if (!host || !host->fetchSuite) return false;
        effect = reinterpret_cast<OfxImageEffectSuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxImageEffectSuite, 1)));
        prop = reinterpret_cast<OfxPropertySuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxPropertySuite, 1)));
        param = reinterpret_cast<OfxParameterSuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxParameterSuite, 1)));
        gl = reinterpret_cast<OfxImageEffectOpenGLRenderSuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxOpenGLRenderSuite, 1)));

        hostSupportsGL = false;
        if (gl && prop && host->host) {
            char* glSup = nullptr;
            if (prop->propGetString(host->host, kOfxImageEffectPropOpenGLRenderSupported, 0, &glSup) == kOfxStatOK &&
                glSup && std::strcmp(glSup, "true") == 0) {
                hostSupportsGL = true;
            }
        }
        return (effect && prop && param);
    }

    bool isOpenGLEnabled(OfxPropertySetHandle inArgs, bool contextAttached = false) const {
        if (!gl || !gl->clipLoadTexture || !gl->clipFreeTexture) return false;
        if (prop && inArgs) {
            int enabled = 0;
            if (prop->propGetInt(inArgs, kOfxImageEffectPropOpenGLEnabled, 0, &enabled) == kOfxStatOK) {
                return enabled != 0;
            }
        }
        // OpenFX 1.3 hosts (such as Lightworks) omit OfxImageEffectPropOpenGLEnabled on render inArgs
        // and negotiate via OfxImageEffectPropOpenGLRenderSupported / OfxActionOpenGLContextAttached.
        return hostSupportsGL || contextAttached;
    }

    static bool isOpenGLAttachAction(const char* action) {
        return action && std::strcmp(action, kOfxActionOpenGLContextAttached) == 0;
    }

    static bool isOpenGLDetachAction(const char* action) {
        // Handle both OpenFX header spelling ("kOfxActionOpenGLContextDetached") and Lightworks spelling ("OfxActionOpenGLContextDetached")
        return action && (std::strcmp(action, kOfxActionOpenGLContextDetached) == 0 ||
                          std::strcmp(action, "OfxActionOpenGLContextDetached") == 0);
    }

    int getInt(OfxParamSetHandle pSet, const char* name, double time, int defVal) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return defVal;
        int v = defVal;
        if (param->paramGetValueAtTime(h, time, &v) != kOfxStatOK) param->paramGetValue(h, &v);
        return v;
    }

    double getDouble(OfxParamSetHandle pSet, const char* name, double time, double defVal) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return defVal;
        double v = defVal;
        if (param->paramGetValueAtTime(h, time, &v) != kOfxStatOK) param->paramGetValue(h, &v);
        return v;
    }

    void getDouble2D(OfxParamSetHandle pSet, const char* name, double time, double& x, double& y) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return;
        if (param->paramGetValueAtTime(h, time, &x, &y) != kOfxStatOK) param->paramGetValue(h, &x, &y);
    }

    std::string getString(OfxParamSetHandle pSet, const char* name) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return {};
        char* s = nullptr;
        if (param->paramGetValue(h, &s) == kOfxStatOK && s) return std::string(s);
        return {};
    }

    void setString(OfxParamSetHandle pSet, const char* name, const std::string& val) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
            param->paramSetValue(h, val.c_str());
        }
    }

    void setDouble(OfxParamSetHandle pSet, const char* name, double val) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
            param->paramSetValue(h, val);
        }
    }

    void setInt(OfxParamSetHandle pSet, const char* name, int val) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
            param->paramSetValue(h, val);
        }
    }

    void bumpInt(OfxParamSetHandle pSet, const char* name) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
            int v = 0;
            param->paramGetValue(h, &v);
            param->paramSetValue(h, v + 1);
        }
    }

    void defineGroup(OfxParamSetHandle pSet, const char* name, const char* label,
                     bool openByDefault = false, const char* hint = nullptr) const {
        OfxPropertySetHandle p = nullptr;
        param->paramDefine(pSet, kOfxParamTypeGroup, name, &p);
        prop->propSetString(p, kOfxPropLabel, 0, label);
        if (hint) prop->propSetString(p, kOfxParamPropHint, 0, hint);
        prop->propSetInt(p, kOfxParamPropGroupOpen, 0, openByDefault ? 1 : 0);
    }

    void setParent(OfxPropertySetHandle p, const char* parentGroup) const {
        if (p && parentGroup && *parentGroup) {
            prop->propSetString(p, kOfxParamPropParent, 0, parentGroup);
        }
    }

    void defineDouble(OfxParamSetHandle pSet, const char* name, const char* label, const char* hint,
                      double defVal, double minVal, double maxVal,
                      double dispMin, double dispMax, bool animates,
                      const char* parentGroup = nullptr) const {
        OfxPropertySetHandle p = nullptr;
        param->paramDefine(pSet, kOfxParamTypeDouble, name, &p);
        prop->propSetString(p, kOfxPropLabel, 0, label);
        prop->propSetString(p, kOfxParamPropHint, 0, hint);
        prop->propSetDouble(p, kOfxParamPropDefault, 0, defVal);
        prop->propSetDouble(p, kOfxParamPropMin, 0, minVal);
        prop->propSetDouble(p, kOfxParamPropMax, 0, maxVal);
        prop->propSetDouble(p, kOfxParamPropDisplayMin, 0, dispMin);
        prop->propSetDouble(p, kOfxParamPropDisplayMax, 0, dispMax);
        prop->propSetInt(p, kOfxParamPropAnimates, 0, animates ? 1 : 0);
        setParent(p, parentGroup);
    }

    void getRGB(OfxParamSetHandle pSet, const char* name, double time, float& r, float& g, float& b) const {
        OfxParamHandle h = nullptr;
        if (param->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return;
        double dr = r, dg = g, db = b;
        if (param->paramGetValueAtTime(h, time, &dr, &dg, &db) != kOfxStatOK) param->paramGetValue(h, &dr, &dg, &db);
        r = static_cast<float>(dr);
        g = static_cast<float>(dg);
        b = static_cast<float>(db);
    }

    void defineRGB(OfxParamSetHandle pSet, const char* name, const char* label, const char* hint,
                   double r, double g, double b, const char* parentGroup = nullptr) const {
        OfxPropertySetHandle p = nullptr;
        param->paramDefine(pSet, kOfxParamTypeRGB, name, &p);
        prop->propSetString(p, kOfxPropLabel, 0, label);
        prop->propSetString(p, kOfxParamPropHint, 0, hint);
        prop->propSetDouble(p, kOfxParamPropDefault, 0, r);
        prop->propSetDouble(p, kOfxParamPropDefault, 1, g);
        prop->propSetDouble(p, kOfxParamPropDefault, 2, b);
        prop->propSetInt(p, kOfxParamPropAnimates, 0, 1);
        setParent(p, parentGroup);
    }

    void defineBool(OfxParamSetHandle pSet, const char* name, const char* label, const char* hint,
                    int defVal, const char* parentGroup = nullptr) const {
        OfxPropertySetHandle p = nullptr;
        param->paramDefine(pSet, kOfxParamTypeBoolean, name, &p);
        prop->propSetString(p, kOfxPropLabel, 0, label);
        prop->propSetString(p, kOfxParamPropHint, 0, hint);
        prop->propSetInt(p, kOfxParamPropDefault, 0, defVal);
        prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
        setParent(p, parentGroup);
    }

    struct EditBracket {
        const HostSuites& s;
        OfxParamSetHandle ps;
        EditBracket(const HostSuites& suites, OfxParamSetHandle pSet, const char* name)
            : s(suites), ps(pSet) {
            if (s.param && s.param->paramEditBegin) s.param->paramEditBegin(ps, name);
        }
        ~EditBracket() {
            if (s.param && s.param->paramEditEnd) s.param->paramEditEnd(ps);
        }
    };
};

OfxPlugin* getMaskDepthPlugin();
OfxPlugin* getLensDofPlugin();
OfxPlugin* getSubjectAccentPlugin();
OfxPlugin* getRelight3DPlugin();
OfxPlugin* getCinematicHazePlugin();
OfxPlugin* getPalettePlugin();
OfxPlugin* getColorPunchPlugin();
OfxPlugin* getColorCheckerPlugin();
OfxPlugin* getStudioPlugin();
OfxPlugin* getBeautyPlugin();

} // namespace kinema
