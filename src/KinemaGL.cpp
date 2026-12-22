#include "KinemaGL.h"

#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace kinema {

namespace {

// -------------------------------------------------------------------------
// Zero-dependency dynamic OpenGL 3.3 Core + Headless EGL function tables
// (No GLEW/GLAD/libGL/libEGL link dependencies; compiles without libegl-dev!)
// -------------------------------------------------------------------------
using GlxGetProcFn = void* (*)(const unsigned char*);
using GlxGetCurCtxFn = void* (*)();
using EglGetProcFn = void* (*)(const char*);
using EglGetCurCtxFn = void* (*)();

// Minimal standard EGL types & constants (Khronos EGL 1.5 ABI)
using kEGLDisplay = void*;
using kEGLSurface = void*;
using kEGLContext = void*;
using kEGLConfig  = void*;
using kEGLDevice  = void*;
using kEGLint     = int32_t;
using kEGLenum    = unsigned int;
using kEGLBoolean = unsigned int;

static constexpr kEGLDisplay kEGL_NO_DISPLAY = nullptr;
static constexpr kEGLSurface kEGL_NO_SURFACE = nullptr;
static constexpr kEGLContext kEGL_NO_CONTEXT = nullptr;
static constexpr kEGLint     kEGL_NONE       = 0x3038;
static constexpr kEGLint     kEGL_WIDTH      = 0x3057;
static constexpr kEGLint     kEGL_HEIGHT     = 0x3056;
static constexpr kEGLint     kEGL_RED_SIZE   = 0x3024;
static constexpr kEGLint     kEGL_GREEN_SIZE = 0x3023;
static constexpr kEGLint     kEGL_BLUE_SIZE  = 0x3022;
static constexpr kEGLint     kEGL_ALPHA_SIZE = 0x3021;
static constexpr kEGLint     kEGL_SURFACE_TYPE    = 0x3033;
static constexpr kEGLint     kEGL_PBUFFER_BIT     = 0x0001;
static constexpr kEGLint     kEGL_RENDERABLE_TYPE = 0x3040;
static constexpr kEGLint     kEGL_OPENGL_BIT      = 0x0008;
static constexpr kEGLenum    kEGL_OPENGL_API      = 0x30A2;
static constexpr kEGLint     kEGL_VENDOR          = 0x3053;
static constexpr kEGLint     kEGL_EXTENSIONS      = 0x3055;
static constexpr kEGLint     kEGL_DRAW            = 0x3059;
static constexpr kEGLint     kEGL_READ            = 0x305A;
static constexpr kEGLenum    kEGL_PLATFORM_DEVICE_EXT = 0x313F;
static constexpr kEGLint     kEGL_CONTEXT_MAJOR_VERSION = 0x3098;
static constexpr kEGLint     kEGL_CONTEXT_MINOR_VERSION = 0x30FB;
static constexpr kEGLint     kEGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD;
static constexpr kEGLint     kEGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001;

struct GlApi {
    bool tried = false;
    bool loaded = false;
    void* glLib = nullptr;
    void* eglLib = nullptr;
    GlxGetCurCtxFn glxGetCurrentContext = nullptr;
    EglGetCurCtxFn eglGetCurrentContext = nullptr;

    void* activeContext() const {
        if (glxGetCurrentContext) {
            void* c = glxGetCurrentContext();
            if (c) return c;
        }
        if (eglGetCurrentContext) {
            void* c = eglGetCurrentContext();
            if (c) return c;
        }
        return nullptr;
    }

    // Core 1.1+
    const GLubyte* (*GetString)(GLenum) = nullptr;
    void (*GetIntegerv)(GLenum, GLint*) = nullptr;
    GLboolean (*IsEnabled)(GLenum) = nullptr;
    void (*Enable)(GLenum) = nullptr;
    void (*Disable)(GLenum) = nullptr;
    void (*Viewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
    void (*GenTextures)(GLsizei, GLuint*) = nullptr;
    void (*DeleteTextures)(GLsizei, const GLuint*) = nullptr;
    void (*BindTexture)(GLenum, GLuint) = nullptr;
    void (*TexParameteri)(GLenum, GLenum, GLint) = nullptr;
    void (*TexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) = nullptr;
    void (*TexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*) = nullptr;
    void (*TexImage3D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) = nullptr;
    void (*PixelStorei)(GLenum, GLint) = nullptr;
    void (*ReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*) = nullptr;
    void (*DrawArrays)(GLenum, GLint, GLsizei) = nullptr;
    GLenum (*GetError)() = nullptr;
    void (*Flush)() = nullptr;
    void (*Finish)() = nullptr;

    // 1.3+ / 2.0+ / 3.0+ / 3.3+
    PFNGLACTIVETEXTUREPROC ActiveTexture = nullptr;
    PFNGLCREATESHADERPROC CreateShader = nullptr;
    PFNGLSHADERSOURCEPROC ShaderSource = nullptr;
    PFNGLCOMPILESHADERPROC CompileShader = nullptr;
    PFNGLGETSHADERIVPROC GetShaderiv = nullptr;
    PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog = nullptr;
    PFNGLDELETESHADERPROC DeleteShader = nullptr;
    PFNGLCREATEPROGRAMPROC CreateProgram = nullptr;
    PFNGLATTACHSHADERPROC AttachShader = nullptr;
    PFNGLLINKPROGRAMPROC LinkProgram = nullptr;
    PFNGLGETPROGRAMIVPROC GetProgramiv = nullptr;
    PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog = nullptr;
    PFNGLDELETEPROGRAMPROC DeleteProgram = nullptr;
    PFNGLUSEPROGRAMPROC UseProgram = nullptr;
    PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation = nullptr;
    PFNGLUNIFORM1IPROC Uniform1i = nullptr;
    PFNGLUNIFORM1FPROC Uniform1f = nullptr;
    PFNGLUNIFORM2FPROC Uniform2f = nullptr;
    PFNGLUNIFORM3FPROC Uniform3f = nullptr;
    PFNGLUNIFORM4FPROC Uniform4f = nullptr;

    PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
    PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
    PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
    PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
    PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;
    PFNGLGETFRAMEBUFFERATTACHMENTPARAMETERIVPROC GetFramebufferAttachmentParameteriv = nullptr;

    PFNGLGENVERTEXARRAYSPROC GenVertexArrays = nullptr;
    PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays = nullptr;
    PFNGLBINDVERTEXARRAYPROC BindVertexArray = nullptr;

    PFNGLGENSAMPLERSPROC GenSamplers = nullptr;
    PFNGLDELETESAMPLERSPROC DeleteSamplers = nullptr;
    PFNGLBINDSAMPLERPROC BindSampler = nullptr;
    PFNGLSAMPLERPARAMETERIPROC SamplerParameteri = nullptr;

    bool init() {
        if (tried) return loaded;
        tried = true;

        auto findSym = [&](const char* name) -> void* {
            void* p = dlsym(RTLD_DEFAULT, name);
            if (!p && !glLib) {
                glLib = dlopen("libGL.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!glLib) glLib = dlopen("libOpenGL.so.0", RTLD_LAZY | RTLD_LOCAL);
            }
            if (!p && glLib) p = dlsym(glLib, name);
            return p;
        };

        auto findEglSym = [&](const char* name) -> void* {
            void* p = dlsym(RTLD_DEFAULT, name);
            if (!p && !eglLib) {
                eglLib = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!eglLib) eglLib = dlopen("libEGL.so", RTLD_LAZY | RTLD_LOCAL);
            }
            if (!p && eglLib) p = dlsym(eglLib, name);
            return p;
        };

        auto getProc = reinterpret_cast<GlxGetProcFn>(findSym("glXGetProcAddressARB"));
        if (!getProc) getProc = reinterpret_cast<GlxGetProcFn>(findSym("glXGetProcAddress"));
        auto eglProc = reinterpret_cast<EglGetProcFn>(findEglSym("eglGetProcAddress"));
        glxGetCurrentContext = reinterpret_cast<GlxGetCurCtxFn>(findSym("glXGetCurrentContext"));
        eglGetCurrentContext = reinterpret_cast<EglGetCurCtxFn>(findEglSym("eglGetCurrentContext"));

        auto load = [&](auto& fn, const char* name) -> bool {
            void* p = getProc ? getProc(reinterpret_cast<const unsigned char*>(name)) : nullptr;
            if (!p && eglProc) p = eglProc(name);
            if (!p) p = findSym(name);
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return fn != nullptr;
        };

        bool ok = true;
        load(GetString, "glGetString");
        ok &= load(GetIntegerv, "glGetIntegerv");
        ok &= load(IsEnabled, "glIsEnabled");
        ok &= load(Enable, "glEnable");
        ok &= load(Disable, "glDisable");
        ok &= load(Viewport, "glViewport");
        ok &= load(GenTextures, "glGenTextures");
        ok &= load(DeleteTextures, "glDeleteTextures");
        ok &= load(BindTexture, "glBindTexture");
        ok &= load(TexParameteri, "glTexParameteri");
        ok &= load(TexImage2D, "glTexImage2D");
        ok &= load(TexSubImage2D, "glTexSubImage2D");
        ok &= load(TexImage3D, "glTexImage3D");
        ok &= load(PixelStorei, "glPixelStorei");
        ok &= load(ReadPixels, "glReadPixels");
        ok &= load(DrawArrays, "glDrawArrays");
        ok &= load(GetError, "glGetError");
        ok &= load(Flush, "glFlush");
        load(Finish, "glFinish");

        ok &= load(ActiveTexture, "glActiveTexture");
        ok &= load(CreateShader, "glCreateShader");
        ok &= load(ShaderSource, "glShaderSource");
        ok &= load(CompileShader, "glCompileShader");
        ok &= load(GetShaderiv, "glGetShaderiv");
        ok &= load(GetShaderInfoLog, "glGetShaderInfoLog");
        ok &= load(DeleteShader, "glDeleteShader");
        ok &= load(CreateProgram, "glCreateProgram");
        ok &= load(AttachShader, "glAttachShader");
        ok &= load(LinkProgram, "glLinkProgram");
        ok &= load(GetProgramiv, "glGetProgramiv");
        ok &= load(GetProgramInfoLog, "glGetProgramInfoLog");
        ok &= load(DeleteProgram, "glDeleteProgram");
        ok &= load(UseProgram, "glUseProgram");
        ok &= load(GetUniformLocation, "glGetUniformLocation");
        ok &= load(Uniform1i, "glUniform1i");
        ok &= load(Uniform1f, "glUniform1f");
        ok &= load(Uniform2f, "glUniform2f");
        ok &= load(Uniform3f, "glUniform3f");
        ok &= load(Uniform4f, "glUniform4f");

        ok &= load(GenFramebuffers, "glGenFramebuffers");
        ok &= load(DeleteFramebuffers, "glDeleteFramebuffers");
        ok &= load(BindFramebuffer, "glBindFramebuffer");
        ok &= load(FramebufferTexture2D, "glFramebufferTexture2D");
        ok &= load(CheckFramebufferStatus, "glCheckFramebufferStatus");
        ok &= load(GetFramebufferAttachmentParameteriv, "glGetFramebufferAttachmentParameteriv");

        ok &= load(GenVertexArrays, "glGenVertexArrays");
        ok &= load(DeleteVertexArrays, "glDeleteVertexArrays");
        ok &= load(BindVertexArray, "glBindVertexArray");

        // Sampler objects (GL 3.3+) - optional fallback if driver lacks them
        load(GenSamplers, "glGenSamplers");
        load(DeleteSamplers, "glDeleteSamplers");
        load(BindSampler, "glBindSampler");
        load(SamplerParameteri, "glSamplerParameteri");

        loaded = ok;
        return loaded;
    }
};

GlApi& glApi() {
    static GlApi* api = new GlApi(); // Immortal singleton (safe on host dlclose/shutdown)
    return *api;
}

// -------------------------------------------------------------------------
// RAII OpenGL State Guard: guarantees zero state leakage back into Lightworks!
// -------------------------------------------------------------------------
struct GlStateGuard {
    static constexpr int kUnits = 6;
    GLint drawFbo = 0, readFbo = 0;
    GLint prog = 0, vao = 0;
    GLint vp[4] = {0, 0, 0, 0};
    GLint activeTex = GL_TEXTURE0;
    GLint tex2D[kUnits] = {0};
    GLint tex3D[kUnits] = {0};
    GLint texRect[kUnits] = {0};
    GLint samplers[kUnits] = {0};
    GLint packAlign = 4, unpackAlign = 4, packRowLen = 0, unpackRowLen = 0;
    GLboolean blend = 0, depth = 0, scissor = 0, cull = 0, srgb = 0;
    bool hasSamplers = false;

    GlStateGuard() {
        auto& g = glApi();
        g.GetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFbo);
        g.GetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFbo);
        g.GetIntegerv(GL_CURRENT_PROGRAM, &prog);
        g.GetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        g.GetIntegerv(GL_VIEWPORT, vp);
        g.GetIntegerv(GL_ACTIVE_TEXTURE, &activeTex);
        g.GetIntegerv(GL_PACK_ALIGNMENT, &packAlign);
        g.GetIntegerv(GL_UNPACK_ALIGNMENT, &unpackAlign);
        g.GetIntegerv(GL_PACK_ROW_LENGTH, &packRowLen);
        g.GetIntegerv(GL_UNPACK_ROW_LENGTH, &unpackRowLen);

        hasSamplers = (g.BindSampler != nullptr);
        for (int i = 0; i < kUnits; ++i) {
            g.ActiveTexture(GL_TEXTURE0 + i);
            g.GetIntegerv(GL_TEXTURE_BINDING_2D, &tex2D[i]);
            g.GetIntegerv(GL_TEXTURE_BINDING_3D, &tex3D[i]);
            g.GetIntegerv(GL_TEXTURE_BINDING_RECTANGLE, &texRect[i]);
            if (hasSamplers) g.GetIntegerv(GL_SAMPLER_BINDING, &samplers[i]);
        }
        g.ActiveTexture(activeTex);

        blend   = g.IsEnabled(GL_BLEND);
        depth   = g.IsEnabled(GL_DEPTH_TEST);
        scissor = g.IsEnabled(GL_SCISSOR_TEST);
        cull    = g.IsEnabled(GL_CULL_FACE);
        srgb    = g.IsEnabled(GL_FRAMEBUFFER_SRGB);

        g.Disable(GL_BLEND);
        g.Disable(GL_DEPTH_TEST);
        g.Disable(GL_SCISSOR_TEST);
        g.Disable(GL_CULL_FACE);
        g.Disable(GL_FRAMEBUFFER_SRGB);
    }

    ~GlStateGuard() {
        auto& g = glApi();
        for (int i = 0; i < kUnits; ++i) {
            g.ActiveTexture(GL_TEXTURE0 + i);
            g.BindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex2D[i]));
            g.BindTexture(GL_TEXTURE_3D, static_cast<GLuint>(tex3D[i]));
            g.BindTexture(GL_TEXTURE_RECTANGLE, static_cast<GLuint>(texRect[i]));
            if (hasSamplers) g.BindSampler(static_cast<GLuint>(i), static_cast<GLuint>(samplers[i]));
        }
        g.ActiveTexture(activeTex);
        g.BindVertexArray(static_cast<GLuint>(vao));
        g.UseProgram(static_cast<GLuint>(prog));
        g.BindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(drawFbo));
        g.BindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(readFbo));
        g.Viewport(vp[0], vp[1], vp[2], vp[3]);
        g.PixelStorei(GL_PACK_ALIGNMENT, packAlign);
        g.PixelStorei(GL_UNPACK_ALIGNMENT, unpackAlign);
        g.PixelStorei(GL_PACK_ROW_LENGTH, packRowLen);
        g.PixelStorei(GL_UNPACK_ROW_LENGTH, unpackRowLen);

        if (blend)   g.Enable(GL_BLEND);   else g.Disable(GL_BLEND);
        if (depth)   g.Enable(GL_DEPTH_TEST); else g.Disable(GL_DEPTH_TEST);
        if (scissor) g.Enable(GL_SCISSOR_TEST); else g.Disable(GL_SCISSOR_TEST);
        if (cull)    g.Enable(GL_CULL_FACE); else g.Disable(GL_CULL_FACE);
        if (srgb)    g.Enable(GL_FRAMEBUFFER_SRGB); else g.Disable(GL_FRAMEBUFFER_SRGB);
    }
};

// -------------------------------------------------------------------------
// Reusable FBO + Texture helper
// -------------------------------------------------------------------------
struct GlFboTex {
    GLuint fbo = 0;
    GLuint tex = 0;
    int w = 0, h = 0;
    GLenum internalFmt = GL_RGBA16F;

    void destroy() {
        auto& g = glApi();
        if (fbo) { g.DeleteFramebuffers(1, &fbo); fbo = 0; }
        if (tex) { g.DeleteTextures(1, &tex); tex = 0; }
        w = h = 0;
    }

    bool ensure(int width, int height, GLenum intFmt, GLenum fmt, GLenum type) {
        if (width <= 0 || height <= 0) return false;
        if (fbo && tex && w == width && h == height && internalFmt == intFmt) return true;
        destroy();
        auto& g = glApi();
        g.GenTextures(1, &tex);
        g.BindTexture(GL_TEXTURE_2D, tex);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        g.TexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(intFmt), width, height, 0, fmt, type, nullptr);

        g.GenFramebuffers(1, &fbo);
        g.BindFramebuffer(GL_FRAMEBUFFER, fbo);
        g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        GLenum st = g.CheckFramebufferStatus(GL_FRAMEBUFFER);
        if (st != GL_FRAMEBUFFER_COMPLETE) {
            destroy();
            return false;
        }
        w = width;
        h = height;
        internalFmt = intFmt;
        return true;
    }
};

// -------------------------------------------------------------------------
// GLSL 330 Core Shaders (works identically in Core & Compatibility profiles!)
// -------------------------------------------------------------------------
static const char* kFullScreenVS = R"GLSL(
#version 330 core
out vec2 vUV;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                    (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = 0.5 * pos + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

static const char* kBlitFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
uniform int uFlipY;
void main() {
    vec2 uv = (uFlipY != 0) ? vec2(vUV.x, 1.0 - vUV.y) : vUV;
    fragColor = texture(uTex, uv);
}
)GLSL";

static const char* kBlitRectFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2DRect uTex;
uniform vec2 uSize;
uniform int uFlipY;
void main() {
    vec2 uv = (uFlipY != 0) ? vec2(vUV.x, 1.0 - vUV.y) : vUV;
    fragColor = texture(uTex, uv * uSize);
}
)GLSL";

// GPU Guided Filter Step 1: pack vec4(I, P, I*I, I*P) at <= 640px resolution
static const char* kGuideInitFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform sampler2D uMatteTopDown;
void main() {
    vec3 rgb = clamp(texture(uSrc, vUV).rgb, 0.0, 1.0);
    float I = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    float P = texture(uMatteTopDown, vec2(vUV.x, 1.0 - vUV.y)).r;
    fragColor = vec4(I, P, I * I, I * P);
}
)GLSL";

// Separable 1D box filter (runs H then V) for fast GPU Guided Filter
static const char* kBoxSepFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform int uRadius;
void main() {
    vec4 acc = texture(uTex, vUV);
    for (int i = 1; i <= 14; ++i) {
        if (i > uRadius) break;
        vec2 off = uStep * float(i);
        acc += texture(uTex, vUV + off) + texture(uTex, vUV - off);
    }
    fragColor = acc / float(2 * uRadius + 1);
}
)GLSL";

// GPU Guided Filter Step 2: compute linear coefficients (a, b)
static const char* kGuideABFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uStats; // (meanI, meanP, corrI, corrIP)
uniform float uEps;
void main() {
    vec4 s = texture(uStats, vUV);
    float varI = max(0.0, s.z - s.x * s.x);
    float covIP = s.w - s.x * s.y;
    float a = covIP / (varI + uEps);
    float b = s.y - a * s.x;
    fragColor = vec4(a, b, 0.0, 1.0);
}
)GLSL";

// Front-end highlight extractor (or MF base downsample) with Filmic Exp/WB applied
static const char* kHighlightExtractFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform int uMode; // 0 = highlight extract, 1 = full FilmicExpWB RGB (for MF low-pass)
uniform float uHiThresh;
uniform int uHasExp;
uniform float uExpGain;
uniform int uExpPos;
uniform int uHasWb;
uniform vec3 uWbMul;

float calcLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 applyFilmicExpWB(vec3 srgb, int hasExp, float expGain, int expPos, int hasWb, vec3 wbMul) {
    if (hasExp == 0 && hasWb == 0) return srgb;
    vec3 c0 = max(srgb, vec3(0.0));
    vec3 lin = c0 * c0;
    if (hasExp != 0) {
        float Y = calcLuma(lin);
        if (Y > 1e-7) {
            float Yout;
            if (expPos != 0) {
                Yout = (Y >= 1.0) ? Y : ((expGain * Y) / (1.0 + (expGain - 1.0) * Y));
            } else {
                float mob = (expGain * Y) / (1.0 + (expGain - 1.0) * min(1.0, Y));
                Yout = mob * 0.65 + (expGain * Y) * 0.35;
            }
            lin *= (Yout / Y);
            if (expPos != 0) {
                vec3 over = max(lin - vec3(0.85), vec3(0.0));
                vec3 rolled = vec3(0.85) + vec3(0.15) * (over / (vec3(0.15) + over));
                lin = mix(lin, rolled, step(vec3(0.85), lin));
            }
        }
    }
    if (hasWb != 0) {
        float lumIn = calcLuma(lin);
        vec3 w = lin * wbMul;
        float lumOut = calcLuma(w);
        float norm = clamp((lumOut > 1e-6) ? (lumIn / lumOut) : 1.0, 0.65, 1.45);
        vec3 preWb = sqrt(max(lin, vec3(0.0)));
        vec3 bal = sqrt(max(w * norm, vec3(0.0)));
        float hiProt = 0.55 * smoothstep(0.72, 1.0, calcLuma(preWb));
        return mix(bal, preWb, hiProt);
    }
    return sqrt(max(lin, vec3(0.0)));
}

void main() {
    vec3 c = applyFilmicExpWB(texture(uSrc, vUV).rgb, uHasExp, uExpGain, uExpPos, uHasWb, uWbMul);
    if (uMode == 1) {
        fragColor = vec4(c, 1.0);
        return;
    }
    float lum = calcLuma(c);
    const float knee = 0.22;
    float soft = clamp(lum - uHiThresh + knee, 0.0, 2.0 * knee);
    float quad = (soft * soft) / (4.0 * knee);
    float invDenom = 1.0 / max(0.05, 1.0 - uHiThresh + 0.11);
    float hw = clamp(max(quad, lum - uHiThresh) * invDenom, 0.0, 1.0);
    fragColor = vec4(c * hw, 1.0);
}
)GLSL";

// Separable Gaussian blur (dynamic radius up to 16 taps per side -> silky smooth bloom & MF low-pass!)
static const char* kGaussSepFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform float uSigma;
void main() {
    float sig = max(0.5, uSigma);
    int rad = min(16, int(ceil(sig * 2.5)));
    float inv2s2 = 0.5 / (sig * sig);
    vec4 acc = texture(uTex, vUV);
    float wSum = 1.0;
    for (int i = 1; i <= 16; ++i) {
        if (i > rad) break;
        float fi = float(i);
        float w = exp(-fi * fi * inv2s2);
        vec2 off = uStep * fi;
        acc += (texture(uTex, vUV + off) + texture(uTex, vUV - off)) * w;
        wSum += 2.0 * w;
    }
    fragColor = acc / wSum;
}
)GLSL";

// Combine 3-octave pyramid into compact GlowLow (bloom + halation) or ScatterLow
static const char* kBloomCombineFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uS1;
uniform sampler2D uS2;
uniform sampler2D uS3;
uniform float uBloomAmt;
uniform float uHalAmt;
uniform int uScatterMode; // 0 = total glow, 1 = scene scatter
void main() {
    vec3 c1 = texture(uS1, vUV).rgb;
    vec3 c2 = texture(uS2, vUV).rgb;
    vec3 c3 = texture(uS3, vUV).rgb;
    if (uScatterMode != 0) {
        fragColor = vec4(c3 * 1.9 + c2 * 0.45, 1.0);
        return;
    }
    vec3 g = vec3(0.0);
    if (uBloomAmt > 0.001) {
        g += (c1 * 0.42 + c2 * 0.36 + c3 * 0.42) * uBloomAmt;
    }
    if (uHalAmt > 0.001) {
        float hE = dot(c1 * 0.7 + c2 * 0.3, vec3(0.2126, 0.7152, 0.0722)) * uHalAmt;
        g += vec3(hE * 1.05, hE * 0.24, hE * 0.05);
    }
    fragColor = vec4(g, 1.0);
}
)GLSL";

// Final fused Kinema Look GPU Fragment Shader (1:1 visual parity with CPU renderCinematicHaze!)
static const char* kLookFinalFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSrc;
uniform sampler2D uMatteTopDown;
uniform sampler2D uGuideAB;
uniform sampler2D uGlowLow;
uniform sampler2D uScatterLow;
uniform sampler2D uMfLow;

uniform vec2 uFullSize;
uniform int uViewMode; // 0=Final, 1=Depth/Mask, 2=Bloom/Halation, 3=Split
uniform int uHasDepth;
uniform float uEdgeSnap;
uniform int uHasGlow;
uniform int uHasScatter;
uniform int uHasMf;

// Front-end Exp + WB
uniform int uHasExp;
uniform float uExpGain;
uniform int uExpPos;
uniform int uHasWb;
uniform vec3 uWbMul;

// Gate weave (dx, dy in UV, cosA, sinA)
uniform vec4 uWeave; // (dxUV, dyUV, cosA, sinA)
uniform int uHasWeave;

// Atmosphere & optics
uniform float uDepthNear;
uniform float uDepthFar;
uniform float uHazeDensity;
uniform float uSceneScatter;
uniform vec3  uHazeColor;
uniform float uContrastSoften;
uniform float uBgEvScale;
uniform float uFilmicRolloff;
uniform float uMfPop;
uniform float uSubDensity;
uniform float uLensSoft;
uniform float uLensVig;
uniform float uPrintToe;
uniform float uGrainAmt;
uniform float uGrainSize;
uniform float uGrainChroma;
uniform float uFlickerMul;
uniform float uMasterMix;
uniform int   uFrameSeed;

float calcLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 filmicShoulder(vec3 c, float rolloff) {
    float r = clamp(rolloff, 0.0, 1.0);
    vec3 cl = max(c, vec3(0.0));
    if (r <= 0.001) return min(cl, vec3(1.0));
    float knee = 0.95 - 0.30 * r;
    float span = max(0.05, 1.0 - knee);
    vec3 over = max(cl - vec3(knee), vec3(0.0));
    vec3 rolled = vec3(knee) + vec3(span) * (over / (over + vec3(span)));
    return mix(cl, rolled, step(vec3(knee), cl));
}

vec3 applyFilmicExpWB(vec3 srgb) {
    if (uHasExp == 0 && uHasWb == 0) return srgb;
    vec3 c0 = max(srgb, vec3(0.0));
    vec3 lin = c0 * c0;
    if (uHasExp != 0) {
        float Y = calcLuma(lin);
        if (Y > 1e-7) {
            float Yout;
            if (uExpPos != 0) {
                Yout = (Y >= 1.0) ? Y : ((uExpGain * Y) / (1.0 + (uExpGain - 1.0) * Y));
            } else {
                float mob = (uExpGain * Y) / (1.0 + (uExpGain - 1.0) * min(1.0, Y));
                Yout = mob * 0.65 + (uExpGain * Y) * 0.35;
            }
            lin *= (Yout / Y);
            if (uExpPos != 0) {
                vec3 over = max(lin - vec3(0.85), vec3(0.0));
                vec3 rolled = vec3(0.85) + vec3(0.15) * (over / (vec3(0.15) + over));
                lin = mix(lin, rolled, step(vec3(0.85), lin));
            }
        }
    }
    if (uHasWb != 0) {
        float lumIn = calcLuma(lin);
        vec3 w = lin * uWbMul;
        float lumOut = calcLuma(w);
        float norm = clamp((lumOut > 1e-6) ? (lumIn / lumOut) : 1.0, 0.65, 1.45);
        vec3 preWb = sqrt(max(lin, vec3(0.0)));
        vec3 bal = sqrt(max(w * norm, vec3(0.0)));
        float hiProt = 0.55 * smoothstep(0.72, 1.0, calcLuma(preWb));
        return mix(bal, preWb, hiProt);
    }
    return sqrt(max(lin, vec3(0.0)));
}

vec2 weaveUV(vec2 uv) {
    if (uHasWeave == 0) return uv;
    vec2 c = uv - vec2(0.5);
    vec2 rot = vec2(c.x * uWeave.z - c.y * uWeave.w, c.x * uWeave.w + c.y * uWeave.z);
    return clamp(rot + vec2(0.5) + uWeave.xy, vec2(0.0), vec2(1.0));
}

float evalDepthAt(vec2 uv, vec3 rawRgb) {
    if (uHasDepth == 0) return 0.0;
    float rawP = texture(uMatteTopDown, vec2(uv.x, 1.0 - uv.y)).r;
    if (uEdgeSnap <= 0.005) return clamp(rawP, 0.0, 1.0);
    vec2 ab = texture(uGuideAB, uv).rg;
    float lum = calcLuma(clamp(rawRgb, 0.0, 1.0));
    float g = ab.x * lum + ab.y;
    return clamp(mix(rawP, g, uEdgeSnap), 0.0, 1.0);
}

// Fast integer PCG2D hash for organic multi-scale celluloid film grain (0 textures needed!)
float pcg2d(ivec2 p, int seed) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(seed) * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

vec3 grainLatticeSample(ivec2 gp, int seed, float cMix) {
    float mono = (pcg2d(gp, seed) + pcg2d(gp + ivec2(19, 41), seed + 7)) - 1.0;
    if (cMix <= 0.001) return vec3(mono);
    float cr = (pcg2d(gp + ivec2(73, 13), seed + 23) + pcg2d(gp + ivec2(11, 97), seed + 31)) - 1.0;
    float cg = (pcg2d(gp + ivec2(37, 61), seed + 43) + pcg2d(gp + ivec2(83, 29), seed + 53)) - 1.0;
    float cb = (pcg2d(gp + ivec2(59, 17), seed + 67) + pcg2d(gp + ivec2(23, 71), seed + 79)) - 1.0;
    float avg = (cr + cg + cb) * (1.0 / 3.0);
    return vec3(mono + (cr - avg) * 1.15 * cMix,
                mono + (cg - avg) * 0.75 * cMix,
                mono + (cb - avg) * 1.25 * cMix);
}

vec3 sampleOrganicGrain(vec2 uv) {
    float gSize = clamp(uGrainSize, 0.75, 2.5);
    float resScale = (max(uFullSize.x, uFullSize.y) >= 2560.0) ? 2.0 : 1.0;
    float effDiv = gSize * resScale;
    vec2 gPos = (uv * uFullSize) / effDiv;
    ivec2 g0 = ivec2(floor(gPos));
    vec2 f = fract(gPos);
    vec3 c00 = grainLatticeSample(g0, uFrameSeed, uGrainChroma);
    vec3 c10 = grainLatticeSample(g0 + ivec2(1, 0), uFrameSeed, uGrainChroma);
    vec3 c01 = grainLatticeSample(g0 + ivec2(0, 1), uFrameSeed, uGrainChroma);
    vec3 c11 = grainLatticeSample(g0 + ivec2(1, 1), uFrameSeed, uGrainChroma);
    vec3 g = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    float varComp = 1.0 + 0.35 * min(1.0, (effDiv - 0.75) / 1.25);
    return g * varComp;
}

void main() {
    vec4 origTex = texture(uSrc, vUV);
    vec2 wuv = weaveUV(vUV);
    vec3 rawW = texture(uSrc, wuv).rgb;
    float rawDepth = evalDepthAt(wuv, rawW);

    if (uViewMode == 1) {
        fragColor = vec4(vec3(rawDepth), origTex.a);
        return;
    }

    vec3 glowPx = (uHasGlow != 0) ? texture(uGlowLow, wuv).rgb : vec3(0.0);
    if (uViewMode == 2) {
        fragColor = vec4(filmicShoulder(glowPx, uFilmicRolloff), origTex.a);
        return;
    }

    // Optional radial lens corner softness + lateral micro-CA
    vec2 nCoord = vUV * 2.0 - 1.0;
    float r2 = dot(nCoord, nCoord);
    vec3 srcCol;
    if (uLensSoft > 0.001 && r2 > 0.12) {
        float shift = uLensSoft * 0.0028 * r2;
        vec2 rUV = (wuv - 0.5) * (1.0 - shift) + 0.5;
        vec2 bUV = (wuv - 0.5) * (1.0 + shift) + 0.5;
        vec3 caCol = vec3(texture(uSrc, rUV).r, rawW.g, texture(uSrc, bUV).b);
        srcCol = applyFilmicExpWB(caCol);
    } else {
        srcCol = applyFilmicExpWB(rawW);
    }

    float d = smoothstep(uDepthNear, uDepthFar, rawDepth);

    if (uHasMf != 0 && uMfPop > 0.001) {
        vec3 lp = texture(uMfLow, wuv).rgb;
        vec3 det = srcCol - lp;
        vec3 softDet = det / (vec3(1.0) + abs(det) * 6.5);
        srcCol = max(srcCol + softDet * (uMfPop * 0.62 * (1.0 - d)) - det * (uMfPop * 0.24 * d), vec3(0.0));
    }

    vec3 base = srcCol;
    if (d > 1e-4) {
        vec3 relit = srcCol * uBgEvScale;
        if (uContrastSoften > 0.001) {
            float damp = uContrastSoften * d * 0.65;
            relit = vec3(0.45) + (relit - vec3(0.45)) * (1.0 - damp);
        }
        base = mix(srcCol, relit, d);
    }

    vec3 hazed = base;
    if (uHazeDensity > 0.001 && d > 1e-4) {
        vec3 sceneLight = (uHasScatter != 0) ? texture(uScatterLow, wuv).rgb : vec3(0.0);
        vec3 adaptiveHaze = mix(uHazeColor, uHazeColor * 0.50 + sceneLight * 0.85, uSceneScatter);
        float hazeAmt = 1.0 - exp(-uHazeDensity * 2.2 * d);
        float hiPunch = smoothstep(0.75, 1.0, calcLuma(srcCol)) * 0.30;
        hazed = mix(base, adaptiveHaze, hazeAmt * (1.0 - hiPunch));
    }

    vec3 c = filmicShoulder(hazed + glowPx, uFilmicRolloff);

    if (uSubDensity > 0.001) {
        float mx = max(c.r, max(c.g, c.b));
        float mn = min(c.r, min(c.g, c.b));
        float chroma = max(0.0, mx - mn);
        float lum = calcLuma(c);
        c *= max(0.55, 1.0 - uSubDensity * 0.34 * chroma * (0.35 + 0.65 * lum));
        float lum2 = calcLuma(c);
        float satBoost = 1.0 + uSubDensity * 0.14 * (1.0 - smoothstep(0.72, 1.0, lum2));
        c = max(vec3(lum2) + (c - vec3(lum2)) * satBoost, vec3(0.0));
    }

    if (uLensSoft > 0.001 && uHasMf != 0) {
        float edgeSoft = smoothstep(0.28, 1.85, r2) * (0.65 * uLensSoft);
        c = mix(c, texture(uMfLow, wuv).rgb, edgeSoft);
    }

    if (uLensVig > 0.001) {
        float theta = min(1.12, sqrt(r2) * 0.56 * sqrt(uLensVig));
        float cs = cos(theta);
        float cs2 = cs * cs;
        c *= (cs2 * cs2);
    }

    c *= uFlickerMul;

    if (uPrintToe > 0.001) {
        float lift = uPrintToe * 0.042;
        c = vec3(lift * 1.02, lift * 1.00, lift * 0.98) + c * (1.0 - lift * 0.65);
    }

    if (uGrainAmt > 0.0001 && uGrainSize > 0.001) {
        float lum = clamp(calcLuma(c), 0.0, 1.0);
        float hd = sqrt(lum) * (1.0 - lum) * 2.60;
        float env = 0.25 + 0.75 * clamp(hd, 0.0, 1.0);
        c = max(c + sampleOrganicGrain(vUV) * (uGrainAmt * env), vec3(0.0));
    }

    vec3 outCol = mix(origTex.rgb, c, uMasterMix);

    if (uViewMode == 3) {
        if (vUV.x < 0.5) outCol = origTex.rgb;
        else if (abs(vUV.x - 0.5) * uFullSize.x < 1.0) outCol = vec3(0.95);
    }

    fragColor = vec4(outCol, origTex.a);
}
)GLSL";

// Final fused Kinema Palette GPU Fragment Shader (Hardware 3D LUT + Universal Fitzpatrick I-VI Oklab Skin Perfector!)
static const char* kPaletteFinalFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSrc;
uniform sampler3D uLut3D;
uniform sampler2D uPeopleTopDown;
uniform sampler2D uGuideAB;

uniform vec2  uFullSize;
uniform float uLutSize;
uniform int   uViewMode; // 0=Matched, 1=Split, 4=SkinMask
uniform int   uHasPeople;
uniform float uEdgeSnap;

uniform float uLumaStrength;
uniform float uChromaStrength;
uniform float uProtectPeople;
uniform float uMasterMix;

// Skin Tone Perfector
uniform int   uSkinActive;
uniform float uSkinCorrect;
uniform float uSkinWarmRosy;
uniform float uSkinRichness;
uniform float uSkinUniformity;
uniform float uSkinLumaLift;
uniform int   uSkinAiOnly;

float srgbToLinCh(float x) {
    x = clamp(x, 0.0, 1.0);
    return (x <= 0.04045) ? (x / 12.92) : pow((x + 0.055) / 1.055, 2.4);
}
float linToSrgbCh(float x) {
    x = clamp(x, 0.0, 1.0);
    return (x <= 0.0031308) ? (12.92 * x) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}
vec3 srgbToOklab(vec3 c) {
    vec3 lin = vec3(srgbToLinCh(c.r), srgbToLinCh(c.g), srgbToLinCh(c.b));
    float l = 0.4122214708 * lin.r + 0.5363325363 * lin.g + 0.0514459929 * lin.b;
    float m = 0.2119034982 * lin.r + 0.6806995451 * lin.g + 0.1073969566 * lin.b;
    float s = 0.0883024619 * lin.r + 0.2817188376 * lin.g + 0.6299787005 * lin.b;
    float l_ = pow(max(0.0, l), 1.0 / 3.0);
    float m_ = pow(max(0.0, m), 1.0 / 3.0);
    float s_ = pow(max(0.0, s), 1.0 / 3.0);
    return vec3(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}
vec3 oklabToSrgb(vec3 lab) {
    float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    vec3 lin = vec3(
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );
    return vec3(linToSrgbCh(lin.r), linToSrgbCh(lin.g), linToSrgbCh(lin.b));
}

float smoothRamp(float x, float a, float b) {
    float t = clamp((x - a) / max(1e-5, b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Exact Fitzpatrick I-VI luminance-relative Oklab skin probability (matches KinemaPalette.cpp!)
float skinProbOklab(vec3 lab, float pplW) {
    float L = lab.x;
    float C = length(lab.yz);
    float relC = C / max(0.18, L);
    if (L < 0.07 || L > 0.985 || C < 0.009 || relC < 0.048 || relC > 0.56) return 0.0;
    float hue = atan(lab.z, lab.y);
    const float kSkinHueCenter = 0.86;
    float dH = hue - kSkinHueCenter;
    if (dH >  3.14159265) dH -= 6.2831853;
    if (dH < -3.14159265) dH += 6.2831853;
    float darkBlend = 1.0 - smoothRamp(L, 0.22, 0.52);
    float leftWidth  = 0.52 + 0.14 * darkBlend;
    float rightWidth = 0.62 + 0.12 * darkBlend;
    float hueW = (dH < 0.0) ? exp(-0.5 * (dH / leftWidth) * (dH / leftWidth))
                            : exp(-0.5 * (dH / rightWidth) * (dH / rightWidth));
    if (hueW < 0.02) return 0.0;
    float minAbsC = mix(0.017, 0.011, darkBlend);
    float absCW = smoothRamp(C, minAbsC * 0.70, minAbsC * 1.85);
    float relCW = smoothRamp(relC, 0.052, 0.115) * (1.0 - smoothRamp(relC, 0.34, 0.54));
    float lumW  = smoothRamp(L, 0.085, 0.20) * (1.0 - smoothRamp(L, 0.91, 0.985));
    float p = clamp(hueW * absCW * relCW * lumW, 0.0, 1.0);
    if (pplW >= 0.0) {
        p = clamp(p * (0.20 + 0.80 * pplW), 0.0, 1.0);
    }
    return p;
}

vec3 applySkinPerfector(vec3 srgb, float pplW, out float outW) {
    vec3 lab = srgbToOklab(srgb);
    float w = skinProbOklab(lab, (uSkinAiOnly != 0 && uHasPeople != 0) ? pplW : -1.0);
    if (uSkinAiOnly != 0 && uHasPeople != 0) w *= pplW;
    outW = w;
    if (w <= 0.002) return srgb;

    float L = lab.x, a = lab.y, b = lab.z;
    float C = length(vec2(a, b));
    float hue = atan(b, a);
    float darkBlend = 1.0 - smoothRamp(L, 0.24, 0.55);

    const float kIdealSkinHue = 0.78;
    float rosySwing = 0.20 + 0.13 * darkBlend;
    float targetHue = kIdealSkinHue - uSkinWarmRosy * rosySwing;

    float dH = targetHue - hue;
    if (dH >  3.14159265) dH -= 6.2831853;
    if (dH < -3.14159265) dH += 6.2831853;

    float pull = clamp(uSkinCorrect * 0.72 + uSkinUniformity * 0.42, 0.0, 0.92);
    float directShift = -rosySwing * 1.10 * uSkinWarmRosy * (1.0 - pull * 0.45);
    float newHue = hue + (dH * pull + directShift) * w;

    float targetC = (0.070 + 0.036 * sin(clamp((L - 0.10) / 0.82, 0.0, 1.0) * 3.14159265)) * (0.72 + 0.28 * clamp(L / 0.45, 0.35, 1.0));
    float newC = mix(C, targetC, uSkinUniformity * 0.35 * w);

    float richScale = 1.0 + uSkinRichness * (0.38 + 0.12 * darkBlend) * w;
    newC = max(0.0, newC * richScale);

    float newL = L;
    if (uSkinRichness > 0.001) {
        newL -= uSkinRichness * 0.022 * (1.0 - 0.45 * darkBlend) * w * smoothRamp(L, 0.22, 0.85);
    }
    if (abs(uSkinLumaLift) > 0.001) {
        float midEnv = smoothRamp(L, 0.08, 0.24) * (1.0 - smoothRamp(L, 0.76, 0.96));
        newL += uSkinLumaLift * 0.13 * w * midEnv;
    }
    newL = clamp(newL, 0.0, 1.0);
    return oklabToSrgb(vec3(newL, newC * cos(newHue), newC * sin(newHue)));
}

float evalPeopleAt(vec2 uv, vec3 rawRgb) {
    if (uHasPeople == 0) return -1.0;
    float rawP = texture(uPeopleTopDown, vec2(uv.x, 1.0 - uv.y)).r;
    if (uEdgeSnap <= 0.005) return clamp(rawP, 0.0, 1.0);
    vec2 ab = texture(uGuideAB, uv).rg;
    float lum = dot(clamp(rawRgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
    return clamp(mix(rawP, ab.x * lum + ab.y, uEdgeSnap), 0.0, 1.0);
}

void main() {
    vec4 origTex = texture(uSrc, vUV);
    vec3 orig = clamp(origTex.rgb, 0.0, 1.0);
    float ppl = evalPeopleAt(vUV, orig);

    // Hardware trilinear 3D LUT lookup with exact half-texel alignment
    vec3 lutCoord = (orig * (uLutSize - 1.0) + 0.5) / uLutSize;
    vec3 mapped = texture(uLut3D, lutCoord).rgb;

    vec3 outCol;
    if (uLumaStrength >= 0.999 && uChromaStrength >= 0.999) {
        outCol = mapped;
    } else if (uLumaStrength <= 0.001 && uChromaStrength <= 0.001) {
        outCol = orig;
    } else {
        vec3 sLab = srgbToOklab(orig);
        vec3 mLab = srgbToOklab(mapped);
        vec3 bLab = vec3(
            mix(sLab.x, mLab.x, uLumaStrength),
            mix(sLab.y, mLab.y, uChromaStrength),
            mix(sLab.z, mLab.z, uChromaStrength)
        );
        outCol = oklabToSrgb(bLab);
    }

    if (uProtectPeople > 0.001 && uHasPeople != 0) {
        float prot = clamp(ppl * uProtectPeople, 0.0, 0.95);
        outCol = mix(outCol, orig, prot);
    }

    float skinMaskW = 0.0;
    if (uSkinActive != 0 || uViewMode == 4) {
        vec3 perfected = applySkinPerfector(outCol, ppl, skinMaskW);
        if (uSkinActive != 0) outCol = perfected;
    }

    if (uViewMode == 4) {
        vec3 vis = mix(orig * 0.45, vec3(1.0, 0.55, 0.38), skinMaskW * 0.85);
        fragColor = vec4(vis, origTex.a);
        return;
    }

    outCol = mix(orig, outCol, uMasterMix);

    if (uViewMode == 1) {
        if (vUV.x < 0.5) outCol = orig;
        else if (abs(vUV.x - 0.5) * uFullSize.x < 1.0) outCol = vec3(0.95);
    }
    fragColor = vec4(outCol, origTex.a);
}
)GLSL";

// 9. Kinema Color Punch working-luma extractor (for compact GPU Wetness & Grit blurs!)
const char* kPunchLumaFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uSrc;
uniform int uInputSpace; // 0=Log, 1=Rec709, 2=LinearHDR

float logToWorking(float v) {
    float t = (v - 0.06) / 0.86;
    if (t <= 0.0) return t * 0.35;
    return pow(t, 0.90);
}

void main() {
    vec3 rgb = texture(uSrc, vUV).rgb;
    float lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    if (uInputSpace == 0) lum = clamp(logToWorking(lum), 0.0, 1.0);
    else if (uInputSpace == 2) lum = lum / (1.0 + max(0.0, lum));
    else lum = clamp(lum, 0.0, 1.0);
    fragColor = vec4(lum, lum, lum, 1.0);
}
)GLSL";

// 10. Kinema Color Punch full GPU GLSL shader (matches KinemaColorPunch.cpp bit-for-bit!)
const char* kColorPunchFinalFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSrc;
uniform sampler2D uBlurFine;
uniform sampler2D uBlurMed;

uniform vec2 uFullSize;
uniform int uInputSpace;     // 0=Log, 1=Rec709, 2=LinearHDR
uniform int uNeedSpatial;
uniform int uViewMode;       // 0=Final, 1=Split
uniform float uColorPunch;
uniform float uSubDensity;
uniform float uWetness;
uniform float uGrit;
uniform float uSweetness;
uniform float uHiGuard;
uniform float uProtectSkin;
uniform float uMasterMix;

float smoothRamp(float e0, float e1, float x) {
    float t = clamp((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float srgbToLin(float c) {
    c = max(0.0, c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
float linToSrgb(float c) {
    c = max(0.0, c);
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}
float logToWorking(float v) {
    float t = (v - 0.06) / 0.86;
    if (t <= 0.0) return t * 0.35;
    return pow(t, 0.90);
}
float workingToLog(float w) {
    if (w <= 0.0) return 0.06 + (w / 0.35) * 0.86;
    return 0.06 + pow(w, 1.0 / 0.90) * 0.86;
}
float logToLin(float v) { return srgbToLin(clamp(logToWorking(v), 0.0, 1.0)); }
float linToLog(float c) { return clamp(workingToLog(linToSrgb(c)), 0.0, 1.0); }

vec3 linRgbToOklab(vec3 lin) {
    vec3 c = max(lin, vec3(0.0));
    float l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    float m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    float s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
    float l_ = (l > 1e-12) ? pow(l, 1.0 / 3.0) : 0.0;
    float m_ = (m > 1e-12) ? pow(m, 1.0 / 3.0) : 0.0;
    float s_ = (s > 1e-12) ? pow(s, 1.0 / 3.0) : 0.0;
    return vec3(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}

vec3 oklabToLinRgb(vec3 lab) {
    float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    return vec3(
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );
}

vec3 oklabToLinRgbSafe(vec3 lab) {
    vec3 lin = oklabToLinRgb(lab);
    if (all(greaterThanEqual(lin, vec3(0.0))) && all(lessThanEqual(lin, vec3(1.0)))) return lin;
    float lo = 0.0, hi = 1.0;
    for (int i = 0; i < 6; ++i) {
        float mid = 0.5 * (lo + hi);
        vec3 t = oklabToLinRgb(vec3(lab.x, lab.y * mid, lab.z * mid));
        if (all(greaterThanEqual(t, vec3(-1e-4))) && all(lessThanEqual(t, vec3(1.0001)))) lo = mid;
        else hi = mid;
    }
    return clamp(oklabToLinRgb(vec3(lab.x, lab.y * lo, lab.z * lo)), vec3(0.0), vec3(1.0));
}

float skinWeightOklab(vec3 lab) {
    float C = length(lab.yz);
    if (C < 0.012 || lab.x < 0.14 || lab.x > 0.96) return 0.0;
    float h = atan(lab.z, lab.y);
    float dh = h - 0.80;
    if (dh >  3.14159265) dh -= 6.2831853;
    if (dh < -3.14159265) dh += 6.2831853;
    float wH = exp(-0.5 * (dh / 0.45) * (dh / 0.45));
    float wC = smoothRamp(0.015, 0.042, C) * (1.0 - smoothRamp(0.145, 0.22, C));
    float wL = smoothRamp(0.15, 0.28, lab.x) * (1.0 - smoothRamp(0.86, 0.96, lab.x));
    return clamp(wH * wC * wL, 0.0, 1.0);
}

float softClamp(float d, float lim) { return lim * (d / (abs(d) + lim)); }

void main() {
    vec4 origTex = texture(uSrc, vUV);
    vec3 orig = origTex.rgb;

    if (uViewMode == 1) {
        if (vUV.x < 0.5) { fragColor = origTex; return; }
        if (abs(vUV.x - 0.5) * uFullSize.x < 1.0) { fragColor = vec4(0.95, 0.95, 0.95, origTex.a); return; }
    }

    vec3 lin;
    float hdrScale = 1.0;
    if (uInputSpace == 0) {
        lin = vec3(logToLin(orig.r), logToLin(orig.g), logToLin(orig.b));
    } else if (uInputSpace == 2) {
        hdrScale = max(max(orig.r, orig.g), max(orig.b, 1.0));
        lin = max(orig, vec3(0.0)) / hdrScale;
    } else {
        lin = vec3(srgbToLin(orig.r), srgbToLin(orig.g), srgbToLin(orig.b));
    }

    vec3 lab = linRgbToOklab(lin);
    float L = clamp(lab.x, 0.0, 1.0);
    float a = lab.y, b = lab.z;
    float C = length(vec2(a, b));

    float wSkin = (uProtectSkin > 0.001) ? (skinWeightOklab(lab) * uProtectSkin) : 0.0;
    float nonSkin = 1.0 - 0.72 * wSkin;
    float shadowGuard = smoothRamp(0.05, 0.22, L);
    float hiMask = 1.0 - uHiGuard * smoothRamp(0.74, 0.98, L);
    bool isLog = (uInputSpace == 0);

    if (uColorPunch > 0.001 && C > 1e-4) {
        float vibRoll = 1.0 / (1.0 + 5.5 * C);
        float logScale = isLog ? 0.78 : 1.0;
        float cBoost = 1.0 + uColorPunch * logScale * (0.42 + 0.95 * vibRoll) * shadowGuard * hiMask * nonSkin;
        a *= cBoost; b *= cBoost;
        C = length(vec2(a, b));
    }

    if (uSubDensity > 0.001 && C > 0.015) {
        float satEnergy = smoothRamp(0.02, 0.19, C);
        float midWeight = smoothRamp(0.10, 0.35, L) * (1.0 - smoothRamp(0.84, 0.99, L));
        float densDrop = uSubDensity * (isLog ? 0.11 : 0.14) * satEnergy * midWeight * (1.0 - 0.55 * wSkin);
        L = max(0.0, L - densDrop);
    }

    float lVal = 0.0, bf = 0.0, bm = 0.0;
    if (uNeedSpatial != 0) {
        float rawLum = dot(orig, vec3(0.2126, 0.7152, 0.0722));
        if (isLog) lVal = clamp(logToWorking(rawLum), 0.0, 1.0);
        else if (uInputSpace == 2) lVal = rawLum / (1.0 + max(0.0, rawLum));
        else lVal = clamp(rawLum, 0.0, 1.0);
        bf = texture(uBlurFine, vUV).r;
        bm = texture(uBlurMed, vUV).r;
    }

    if (uWetness > 0.001) {
        float hiFreq = lVal - bf;
        float darkZone = smoothRamp(0.06, 0.22, L) * (1.0 - smoothRamp(0.32, 0.58, L));
        float inkPull = uWetness * (isLog ? 0.085 : 0.115) * darkZone;
        float brightZone = smoothRamp(0.50, 0.84, L);
        float glint = max(0.0, hiFreq) * 2.4 + brightZone * 0.065;
        float sheenLift = uWetness * (isLog ? 0.095 : 0.13) * glint * (1.0 - L) * 2.2;
        L = clamp(L - inkPull + sheenLift, 0.0, 1.0);
        float wetChroma = 1.0 + uWetness * 0.18 * (1.0 - brightZone) * shadowGuard * nonSkin;
        a *= wetChroma; b *= wetChroma;
    }

    if (uGrit > 0.001) {
        float detail = 0.65 * softClamp(lVal - bf, 0.09) + 0.55 * softClamp(lVal - bm, 0.14);
        float midMask = smoothRamp(0.08, 0.24, L) * (1.0 - smoothRamp(0.82, 0.97, L));
        float gritStrength = uGrit * (isLog ? 0.58 : 0.78) * midMask * (1.0 - 0.80 * wSkin);
        L = clamp(L + detail * gritStrength, 0.0, 1.0);
    }

    if (abs(uSweetness) > 0.001) {
        float shZone = (1.0 - smoothRamp(0.18, 0.55, L)) * shadowGuard;
        float hiZone = smoothRamp(0.45, 0.88, L) * hiMask;
        if (uSweetness > 0.0) {
            float s = uSweetness * (isLog ? 0.75 : 1.0);
            a += s * 0.011 * hiZone * (1.0 - 0.4 * wSkin);
            b += s * 0.018 * hiZone;
            a += s * 0.005 * shZone;
            b -= s * 0.004 * shZone;
        } else {
            float m = (-uSweetness) * (isLog ? 0.75 : 1.0);
            a -= m * 0.012 * shZone;
            b -= m * 0.018 * shZone;
            a += m * 0.004 * hiZone;
            b += m * 0.005 * hiZone;
        }
    }

    if (uHiGuard > 0.001 && L > 0.80) {
        float excess = L - 0.80;
        float softL = 0.80 + (0.20 * excess) / (0.20 + excess * (0.65 * uHiGuard));
        L = mix(L, softL, uHiGuard);
    }

    vec3 outLin = oklabToLinRgbSafe(vec3(L, a, b));
    vec3 dst;
    if (isLog) dst = vec3(linToLog(outLin.r), linToLog(outLin.g), linToLog(outLin.b));
    else if (uInputSpace == 2) dst = outLin * hdrScale;
    else dst = vec3(linToSrgb(outLin.r), linToSrgb(outLin.g), linToSrgb(outLin.b));

    fragColor = vec4(mix(orig, dst, uMasterMix), origTex.a);
}
)GLSL";

// 11. Kinema Beauty full GPU GLSL shader (3-band Frequency Separation + Blemish Heal + Under-Eye Soften)
const char* kBeautyFinalFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSrc;
uniform sampler2D uBlurFine;
uniform sampler2D uBlurMid;
uniform sampler2D uBlurBroad;
uniform sampler2D uPeopleTopDown;
uniform sampler2D uGuideAB;
uniform sampler2D uFaceMaskTopDown;

uniform vec2 uFullSize;
uniform int uViewMode;      // 0=Final, 1=Split, 2=Beauty Mask
uniform int uHasPeople;
uniform int uAiPeopleOnly;
uniform int uHasFaceMask;
uniform float uEdgeSnap;
uniform float uSkinEven;
uniform float uBlemishHeal;
uniform float uUnderEye;
uniform float uToneEven;
uniform float uPoreKeep;
uniform float uSoftGlow;
uniform float uMasterMix;

float smoothRamp(float e0, float e1, float x) {
    float t = clamp((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

vec3 srgbToLin3(vec3 c) {
    vec3 cl = clamp(c, 0.0, 1.0);
    vec3 lo = cl / 12.92;
    vec3 hi = pow((cl + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), cl));
}

vec3 linToSrgb3(vec3 c) {
    vec3 cl = clamp(c, 0.0, 1.0);
    vec3 lo = 12.92 * cl;
    vec3 hi = 1.055 * pow(max(cl, vec3(1e-7)), vec3(1.0 / 2.4)) - 0.055;
    return clamp(mix(lo, hi, step(vec3(0.0031308), cl)), 0.0, 1.0);
}

vec3 srgbToOklab(vec3 srgb) {
    vec3 lin = srgbToLin3(srgb);
    float l = 0.4122214708 * lin.r + 0.5363325363 * lin.g + 0.0514459929 * lin.b;
    float m = 0.2119034982 * lin.r + 0.6806995451 * lin.g + 0.1073969566 * lin.b;
    float s = 0.0883024619 * lin.r + 0.2817188376 * lin.g + 0.6299787005 * lin.b;
    float l_ = (l > 1e-12) ? pow(l, 1.0 / 3.0) : 0.0;
    float m_ = (m > 1e-12) ? pow(m, 1.0 / 3.0) : 0.0;
    float s_ = (s > 1e-12) ? pow(s, 1.0 / 3.0) : 0.0;
    return vec3(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}

vec3 oklabToSrgb(vec3 lab) {
    float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    vec3 lin = vec3(
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );
    return linToSrgb3(lin);
}

float skinProbOklab(vec3 lab) {
    float L = lab.x;
    float C = length(lab.yz);
    float relC = C / max(0.18, L);
    if (L < 0.09 || L > 0.985 || C < 0.009 || relC < 0.048 || relC > 0.56) return 0.0;
    float hue = atan(lab.z, lab.y);
    float dH = hue - 0.86;
    if (dH >  3.14159265) dH -= 6.2831853;
    if (dH < -3.14159265) dH += 6.2831853;
    float darkBlend = 1.0 - smoothRamp(0.22, 0.52, L);
    float leftWidth  = 0.52 + 0.14 * darkBlend;
    float rightWidth = 0.62 + 0.12 * darkBlend;
    float hueW = (dH < 0.0) ? exp(-0.5 * (dH / leftWidth) * (dH / leftWidth))
                            : exp(-0.5 * (dH / rightWidth) * (dH / rightWidth));
    if (hueW < 0.02) return 0.0;
    float minAbsC = mix(0.017, 0.011, darkBlend);
    float absCW = smoothRamp(minAbsC * 0.70, minAbsC * 1.85, C);
    float relCW = smoothRamp(0.052, 0.115, relC) * (1.0 - smoothRamp(0.34, 0.54, relC));
    float lumW  = smoothRamp(0.10, 0.22, L) * (1.0 - smoothRamp(0.91, 0.985, L));
    return clamp(hueW * absCW * relCW * lumW, 0.0, 1.0);
}

float evalPeopleAt(vec2 uv, vec3 rawRgb) {
    if (uHasPeople == 0 || uAiPeopleOnly == 0) return 1.0;
    float rawP = texture(uPeopleTopDown, vec2(uv.x, 1.0 - uv.y)).r;
    if (uEdgeSnap <= 0.005) return clamp(rawP, 0.0, 1.0);
    vec2 ab = texture(uGuideAB, uv).rg;
    float lum = dot(clamp(rawRgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
    return clamp(mix(rawP, ab.x * lum + ab.y, uEdgeSnap), 0.0, 1.0);
}

void main() {
    vec4 origTex = texture(uSrc, vUV);
    vec3 orig = clamp(origTex.rgb, 0.0, 1.0);

    if (uViewMode == 1) {
        if (vUV.x < 0.5) { fragColor = origTex; return; }
        if (abs(vUV.x - 0.5) * uFullSize.x < 1.0) { fragColor = vec4(0.95, 0.95, 0.95, origTex.a); return; }
    }

    vec3 bFine  = clamp(texture(uBlurFine,  vUV).rgb, 0.0, 1.0);
    vec3 bMid   = clamp(texture(uBlurMid,   vUV).rgb, 0.0, 1.0);
    vec3 bBroad = clamp(texture(uBlurBroad, vUV).rgb, 0.0, 1.0);

    float pplW = evalPeopleAt(vUV, orig);
    vec3 fm = (uHasFaceMask != 0)
        ? clamp(texture(uFaceMaskTopDown, vec2(vUV.x, 1.0 - vUV.y)).rgb, 0.0, 1.0)
        : vec3(1.0, 0.0, 0.0);
    float featKeep = fm.r; // 0.0 strictly on eyes, lids, lashes, eyebrows, lips, nostrils
    float ueMask   = fm.g; // 1.0 strictly on anatomical infraorbital under-eye crescents
    float faceZone = fm.b;

    vec3 labOrig = srgbToOklab(orig);
    vec3 labMid  = srgbToOklab(bMid);
    float origC = length(labOrig.yz);
    float blemishRescue = skinProbOklab(labMid)
        * smoothRamp(0.18, 0.32, labOrig.x)
        * smoothRamp(0.015, 0.044, origC);
    float skinRaw = max(skinProbOklab(labOrig), 0.92 * blemishRescue);

    // Edge & dark-feature shield: keeps eyes, eyelashes, eyebrows, nostrils & lips razor-sharp!
    vec2 px = 1.0 / max(uFullSize, vec2(1.0));
    float lL = dot(texture(uSrc, vUV - vec2(px.x, 0.0)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float lR = dot(texture(uSrc, vUV + vec2(px.x, 0.0)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float lD = dot(texture(uSrc, vUV - vec2(0.0, px.y)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float lU = dot(texture(uSrc, vUV + vec2(0.0, px.y)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float grad = length(vec2(lR - lL, lU - lD));
    float edgeShield = smoothRamp(0.035, 0.14, grad);
    float darkShield = 1.0 - smoothRamp(0.13, 0.23, labOrig.x);

    float edgeAmt = (uHasFaceMask != 0) ? (0.92 * (1.0 - 0.50 * faceZone)) : 0.92;
    float darkHaloShield = (uHasFaceMask != 0) ? 1.0 : smoothRamp(0.18, 0.30, labMid.x);
    float safeSkin = clamp(skinRaw * pplW * featKeep * darkHaloShield *
                           (1.0 - edgeAmt * edgeShield) * (1.0 - darkShield), 0.0, 1.0);
    float blemishSkin = clamp(skinRaw * pplW * featKeep * darkHaloShield *
                              (1.0 - ((uHasFaceMask != 0) ? 0.32 : 0.85) * edgeShield) *
                              (1.0 - darkShield), 0.0, 1.0);
    float ueZone = (uHasFaceMask != 0)
        ? clamp(ueMask * featKeep * pplW * clamp(skinRaw + 0.40 * ueMask, 0.0, 1.0) * (1.0 - darkShield), 0.0, 1.0)
        : safeSkin;

    if (uViewMode == 2) {
        float l = dot(orig, vec3(0.2126, 0.7152, 0.0722)) * 0.42;
        vec3 vis = mix(vec3(l), vec3(1.0, 0.56, 0.42), safeSkin * 0.80);
        if (uHasFaceMask != 0 && ueZone > 0.01) {
            vis = mix(vis, vec3(0.20, 0.88, 1.0), ueZone * 0.85);
        }
        fragColor = vec4(vis, origTex.a);
        return;
    }

    if (safeSkin <= 0.002 && blemishSkin <= 0.002 && ueZone <= 0.002) {
        fragColor = origTex;
        return;
    }

    // 1. 3-Band Edge-Preserving Frequency Separation (Skin Evening + Broad Under-Eye Bag Flattening + Pore Keep)
    vec3 res = orig;
    float bagMidSmooth    = (uHasFaceMask != 0) ? (uUnderEye * 0.85 * ueZone) : 0.0;
    float bagBroadFlatten = (uHasFaceMask != 0) ? (uUnderEye * 0.58 * ueZone) : 0.0;
    float midReduce = max(uSkinEven * 0.82 * safeSkin, bagMidSmooth);
    if (midReduce > 0.001 || bagBroadFlatten > 0.001 || uSkinEven > 0.001) {
        vec3 fineTex  = orig - bFine;
        vec3 midTex   = bFine - bMid;
        vec3 broadTex = bMid - bBroad;
        float midAtten   = 1.0 - midReduce;
        float broadAtten = 1.0 - bagBroadFlatten;
        float fineAtten  = 1.0 - uSkinEven * (1.0 - uPoreKeep) * 0.58 * safeSkin;
        res = clamp(bBroad + broadTex * broadAtten + midTex * midAtten + fineTex * fineAtten, 0.0, 1.0);
    }

    // 2. Oklab 8-Tap Ring Blemish Healer + Anatomical Under-Eye Refresh + Tone Evening
    if (uBlemishHeal > 0.001 || uUnderEye > 0.001 || uToneEven > 0.001) {
        vec3 lab      = srgbToOklab(res);
        vec3 labBroad = srgbToOklab(bBroad);

        if (uBlemishHeal > 0.001 && blemishSkin > 0.002) {
            float rY = max(3.0 / max(uFullSize.y, 1.0), 0.0085);
            vec2 radUV = vec2(rY * (uFullSize.y / max(uFullSize.x, 1.0)), rY);
            vec2 ringDir[8] = vec2[8](
                vec2( 1.0,  0.0), vec2( 0.707107,  0.707107),
                vec2( 0.0,  1.0), vec2(-0.707107,  0.707107),
                vec2(-1.0,  0.0), vec2(-0.707107, -0.707107),
                vec2( 0.0, -1.0), vec2( 0.707107, -0.707107)
            );
            vec3 ringSum = vec3(0.0);
            float ringW = 0.0;
            for (int k = 0; k < 8; ++k) {
                vec3 sc = clamp(texture(uBlurFine, vUV + ringDir[k] * radUV).rgb, 0.0, 1.0);
                vec3 sLab = srgbToOklab(sc);
                float sp = skinProbOklab(sLab);
                float cleanW = (0.12 + 0.88 * sp) * smoothRamp(0.14, 0.28, sLab.x);
                cleanW *= (0.70 + 0.60 * smoothRamp(-0.02, 0.06, sLab.x - labMid.x));
                ringSum += sLab * cleanW;
                ringW += cleanW;
            }
            vec3 refLab = (ringW > 0.05) ? (ringSum / ringW) : labMid;
            refLab = mix(labMid, refLab, 0.75);

            float spotDark = smoothRamp(0.011, 0.065, refLab.x - lab.x);
            float spotRed  = smoothRamp(0.006, 0.036, lab.y - refLab.y);
            float spotW = clamp(max(spotDark * 1.15, spotRed * 1.35) * uBlemishHeal * blemishSkin, 0.0, 1.0);
            if (spotW > 0.002) {
                lab.x = mix(lab.x, refLab.x, 0.90 * spotW);
                lab.y = mix(lab.y, refLab.y, 0.94 * spotW);
                lab.z = mix(lab.z, refLab.z, 0.86 * spotW);
            }
        }

        if (uUnderEye > 0.001 && ueZone > 0.002) {
            if (uHasFaceMask != 0) {
                // OpenGL vUV is bottom-up, so subtracting 0.030 from vUV.y samples the clean upper cheek below the bag!
                float cheekShift = max(5.0 / max(uFullSize.y, 1.0), 0.030);
                vec3 cheekRgb = clamp(texture(uBlurBroad, vUV - vec2(0.0, cheekShift)).rgb, 0.0, 1.0);
                vec3 labCheek = srgbToOklab(cheekRgb);
                float targetL = max(labBroad.x, labCheek.x);
                float drop    = clamp(targetL - lab.x, 0.0, 0.34);
                float cool    = clamp(labCheek.z - lab.z, 0.0, 0.08);
                float troughW = smoothRamp(0.005, 0.068, drop + cool * 1.5);
                float wEye    = uUnderEye * ueZone;
                float liftAmt = drop * 1.05 * (0.48 + 0.52 * troughW) + 0.058 * (1.0 - smoothRamp(0.74, 0.92, lab.x));
                lab.x = clamp(lab.x + liftAmt * wEye, 0.0, 1.0);
                float tintW = clamp(0.88 * wEye * (0.40 + 0.60 * troughW), 0.0, 1.0);
                lab.y = mix(lab.y, labCheek.y, 0.62 * tintW);
                lab.z = mix(lab.z, labCheek.z, 0.86 * tintW);
            } else {
                float trough   = clamp(labBroad.x - lab.x, 0.0, 0.20);
                float coolCast = clamp(labBroad.z - lab.z, 0.0, 0.06);
                float troughW  = smoothRamp(0.014, 0.085, trough + coolCast * 1.5);
                float eyeGuard = smoothRamp(0.22, 0.36, lab.x) * (1.0 - smoothRamp(0.76, 0.92, lab.x));
                float wEye     = uUnderEye * safeSkin * eyeGuard;
                lab.x = clamp(lab.x + trough * 0.55 * wEye * (0.30 + 0.70 * troughW), 0.0, 1.0);
                float tintW = clamp(0.65 * wEye * troughW, 0.0, 1.0);
                lab.y = mix(lab.y, labBroad.y, 0.40 * tintW);
                lab.z = mix(lab.z, labBroad.z, 0.72 * tintW);
            }
        }

        if (uToneEven > 0.001 && safeSkin > 0.002) {
            float tW = uToneEven * 0.58 * safeSkin;
            lab.y = mix(lab.y, labBroad.y, tW);
            lab.z = mix(lab.z, labBroad.z, tW * 0.85);
        }

        res = oklabToSrgb(lab);
    }

    // 3. Optional Subtle Cinema Beauty Soft-Light Diffusion
    if (uSoftGlow > 0.001 && safeSkin > 0.002) {
        float glowW = uSoftGlow * 0.30 * safeSkin;
        vec3 screenCol = 1.0 - (1.0 - res) * (1.0 - bMid);
        res = mix(res, screenCol, glowW);
    }

    fragColor = vec4(mix(orig, res, uMasterMix), origTex.a);
}
)GLSL";

// -------------------------------------------------------------------------
// Per-OpenGL-Context Cache (FBOs, VAOs, Shaders, Upload Textures)
// -------------------------------------------------------------------------
struct GlContextState {
    bool initialized = false;
    bool valid = false;

    GLuint vao = 0;
    GLuint linearSampler = 0;
    GLuint dstWrapFbo = 0;

    GLuint progBlit = 0;
    GLuint progBlitRect = 0;
    GLuint progGuideInit = 0;
    GLuint progBoxSep = 0;
    GLuint progGuideAB = 0;
    GLuint progHighlight = 0;
    GLuint progGaussSep = 0;
    GLuint progBloomCombine = 0;
    GLuint progLookFinal = 0;
    GLuint progPaletteFinal = 0;
    GLuint progPunchLuma = 0;
    GLuint progColorPunchFinal = 0;
    GLuint progBeautyFinal = 0;

    // Reusable FBOs
    GlFboTex normSrc2D;
    GlFboTex readbackFbo;
    GlFboTex guideA, guideB, guideAB0, guideAB1;
    GlFboTex bloomS1, bloomS1Tmp, bloomS2, bloomS2Tmp, bloomS3, bloomS3Tmp;
    GlFboTex glowLow, scatterLow;
    GlFboTex mfLow, mfLowTmp;
    GlFboTex punchFine, punchFineTmp, punchMed, punchMedTmp;

    // Reusable upload textures (top-down 1-channel matte + 3-channel Face Beauty mask + 3D LUT)
    GLuint matteTex = 0;
    int matteW = 0, matteH = 0;

    GLuint faceMaskTex = 0;
    int faceMaskW = 0, faceMaskH = 0;

    GLuint lut3DTex = 0;
    int lut3DSize = 0;
    uint64_t lut3DHash = 0;

    static GLuint compileShader(GLenum type, const char* src) {
        auto& g = glApi();
        GLuint s = g.CreateShader(type);
        if (!s) return 0;
        g.ShaderSource(s, 1, &src, nullptr);
        g.CompileShader(s);
        GLint ok = 0;
        g.GetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[512] = {0};
            GLsizei len = 0;
            g.GetShaderInfoLog(s, sizeof(log) - 1, &len, log);
            std::fprintf(stderr, "[KinemaGL] Shader compile failed: %s\n", log);
            g.DeleteShader(s);
            return 0;
        }
        return s;
    }

    static GLuint linkProgram(const char* fsSrc) {
        auto& g = glApi();
        GLuint vs = compileShader(GL_VERTEX_SHADER, kFullScreenVS);
        GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
        if (!vs || !fs) {
            if (vs) g.DeleteShader(vs);
            if (fs) g.DeleteShader(fs);
            return 0;
        }
        GLuint p = g.CreateProgram();
        g.AttachShader(p, vs);
        g.AttachShader(p, fs);
        g.LinkProgram(p);
        g.DeleteShader(vs);
        g.DeleteShader(fs);
        GLint ok = 0;
        g.GetProgramiv(p, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[512] = {0};
            GLsizei len = 0;
            g.GetProgramInfoLog(p, sizeof(log) - 1, &len, log);
            std::fprintf(stderr, "[KinemaGL] Program link failed: %s\n", log);
            g.DeleteProgram(p);
            return 0;
        }
        return p;
    }

    bool init() {
        if (initialized) return valid;
        initialized = true;
        auto& g = glApi();
        g.GenVertexArrays(1, &vao);
        g.GenFramebuffers(1, &dstWrapFbo);
        if (g.GenSamplers && g.SamplerParameteri) {
            g.GenSamplers(1, &linearSampler);
            g.SamplerParameteri(linearSampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            g.SamplerParameteri(linearSampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            g.SamplerParameteri(linearSampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            g.SamplerParameteri(linearSampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }

        progBlit            = linkProgram(kBlitFS);
        progBlitRect        = linkProgram(kBlitRectFS);
        progGuideInit       = linkProgram(kGuideInitFS);
        progBoxSep          = linkProgram(kBoxSepFS);
        progGuideAB         = linkProgram(kGuideABFS);
        progHighlight       = linkProgram(kHighlightExtractFS);
        progGaussSep        = linkProgram(kGaussSepFS);
        progBloomCombine    = linkProgram(kBloomCombineFS);
        progLookFinal       = linkProgram(kLookFinalFS);
        progPaletteFinal    = linkProgram(kPaletteFinalFS);
        progPunchLuma       = linkProgram(kPunchLumaFS);
        progColorPunchFinal = linkProgram(kColorPunchFinalFS);
        progBeautyFinal     = linkProgram(kBeautyFinalFS);

        valid = (vao != 0 && dstWrapFbo != 0 &&
                 progBlit && progBlitRect && progGuideInit && progBoxSep && progGuideAB &&
                 progHighlight && progGaussSep && progBloomCombine && progLookFinal &&
                 progPaletteFinal && progPunchLuma && progColorPunchFinal && progBeautyFinal);
        return valid;
    }

    void destroy() {
        auto& g = glApi();
        normSrc2D.destroy();
        readbackFbo.destroy();
        guideA.destroy(); guideB.destroy(); guideAB0.destroy(); guideAB1.destroy();
        bloomS1.destroy(); bloomS1Tmp.destroy();
        bloomS2.destroy(); bloomS2Tmp.destroy();
        bloomS3.destroy(); bloomS3Tmp.destroy();
        glowLow.destroy(); scatterLow.destroy();
        mfLow.destroy(); mfLowTmp.destroy();
        punchFine.destroy(); punchFineTmp.destroy();
        punchMed.destroy(); punchMedTmp.destroy();
        if (matteTex) { g.DeleteTextures(1, &matteTex); matteTex = 0; }
        if (faceMaskTex) { g.DeleteTextures(1, &faceMaskTex); faceMaskTex = 0; }
        if (lut3DTex) { g.DeleteTextures(1, &lut3DTex); lut3DTex = 0; }
        if (dstWrapFbo) { g.DeleteFramebuffers(1, &dstWrapFbo); dstWrapFbo = 0; }
        if (linearSampler && g.DeleteSamplers) { g.DeleteSamplers(1, &linearSampler); linearSampler = 0; }
        if (vao) { g.DeleteVertexArrays(1, &vao); vao = 0; }
        auto delP = [&](GLuint& p) { if (p) { g.DeleteProgram(p); p = 0; } };
        delP(progBlit); delP(progBlitRect); delP(progGuideInit); delP(progBoxSep);
        delP(progGuideAB); delP(progHighlight); delP(progGaussSep); delP(progBloomCombine);
        delP(progLookFinal); delP(progPaletteFinal); delP(progPunchLuma); delP(progColorPunchFinal); delP(progBeautyFinal);
        initialized = false;
        valid = false;
    }

    void drawTri() {
        auto& g = glApi();
        g.BindVertexArray(vao);
        g.DrawArrays(GL_TRIANGLES, 0, 3);
    }

    void bindTex2D(int unit, GLuint tex) {
        auto& g = glApi();
        g.ActiveTexture(GL_TEXTURE0 + unit);
        g.BindTexture(GL_TEXTURE_2D, tex);
        if (g.BindSampler && linearSampler) g.BindSampler(static_cast<GLuint>(unit), linearSampler);
    }

    void bindTex3D(int unit, GLuint tex) {
        auto& g = glApi();
        g.ActiveTexture(GL_TEXTURE0 + unit);
        g.BindTexture(GL_TEXTURE_3D, tex);
        if (g.BindSampler && linearSampler) g.BindSampler(static_cast<GLuint>(unit), linearSampler);
    }

    // Ensure source texture is available as a standard GL_TEXTURE_2D
    GLuint prepareSrc2D(const GlTexInfo& src) {
        if (src.texId == 0 || src.width <= 0 || src.height <= 0) return 0;
        if (src.target == GL_TEXTURE_2D || src.target == 0) return src.texId;
        if (src.target == GL_TEXTURE_RECTANGLE) {
            if (!normSrc2D.ensure(src.width, src.height, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) return 0;
            auto& g = glApi();
            g.BindFramebuffer(GL_FRAMEBUFFER, normSrc2D.fbo);
            g.Viewport(0, 0, src.width, src.height);
            g.UseProgram(progBlitRect);
            g.ActiveTexture(GL_TEXTURE0);
            g.BindTexture(GL_TEXTURE_RECTANGLE, src.texId);
            g.Uniform1i(g.GetUniformLocation(progBlitRect, "uTex"), 0);
            g.Uniform2f(g.GetUniformLocation(progBlitRect, "uSize"), static_cast<float>(src.width), static_cast<float>(src.height));
            g.Uniform1i(g.GetUniformLocation(progBlitRect, "uFlipY"), 0);
            drawTri();
            return normSrc2D.tex;
        }
        return 0;
    }

    // Bind destination OpenFX render target safely (handles both host-bound FBO & unwrapped dst texture!)
    bool bindDstTarget(const GlTexInfo& dst, GLint hostDrawFbo, bool& outAttachedWrap) {
        outAttachedWrap = false;
        auto& g = glApi();
        if (dst.texId != 0) {
            bool alreadyBound = false;
            if (hostDrawFbo != 0) {
                g.BindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(hostDrawFbo));
                GLint attType = GL_NONE, attName = 0;
                g.GetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                                      GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &attType);
                if (attType == GL_TEXTURE) {
                    g.GetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &attName);
                    if (static_cast<GLuint>(attName) == dst.texId) alreadyBound = true;
                }
            }
            if (!alreadyBound) {
                GLenum target = (dst.target != 0) ? dst.target : GL_TEXTURE_2D;
                g.BindFramebuffer(GL_FRAMEBUFFER, dstWrapFbo);
                g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, dst.texId, 0);
                if (g.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                    g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, 0, 0);
                    return false;
                }
                outAttachedWrap = true;
            }
        } else {
            g.BindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(hostDrawFbo));
        }
        g.Viewport(0, 0, dst.width, dst.height);
        return true;
    }

    void unbindDstTarget(const GlTexInfo& dst, bool attachedWrap) {
        if (!attachedWrap) return;
        auto& g = glApi();
        GLenum target = (dst.target != 0) ? dst.target : GL_TEXTURE_2D;
        g.BindFramebuffer(GL_FRAMEBUFFER, dstWrapFbo);
        g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, 0, 0);
    }

    // Upload tiny top-down CV_32FC1 matte (e.g. 364x210) to GL_R32F texture (~0.05ms!)
    bool uploadMatte(const cv::Mat& m32f) {
        if (m32f.empty() || m32f.type() != CV_32FC1) return false;
        cv::Mat cont = m32f.isContinuous() ? m32f : m32f.clone();
        auto& g = glApi();
        g.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
        g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (!matteTex) g.GenTextures(1, &matteTex);
        g.BindTexture(GL_TEXTURE_2D, matteTex);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        if (matteW != cont.cols || matteH != cont.rows) {
            g.TexImage2D(GL_TEXTURE_2D, 0, GL_R32F, cont.cols, cont.rows, 0, GL_RED, GL_FLOAT, cont.data);
            matteW = cont.cols;
            matteH = cont.rows;
        } else {
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, cont.cols, cont.rows, GL_RED, GL_FLOAT, cont.data);
        }
        return true;
    }

    // Upload compact top-down CV_32FC3 anatomical Face Beauty mask (R=featureKeep, G=underEye, B=faceZone)
    bool uploadFaceMask(const cv::Mat& fm32f) {
        if (fm32f.empty() || fm32f.type() != CV_32FC3) return false;
        cv::Mat cont = fm32f.isContinuous() ? fm32f : fm32f.clone();
        auto& g = glApi();
        g.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
        g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (!faceMaskTex) g.GenTextures(1, &faceMaskTex);
        g.BindTexture(GL_TEXTURE_2D, faceMaskTex);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        if (faceMaskW != cont.cols || faceMaskH != cont.rows) {
            g.TexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, cont.cols, cont.rows, 0, GL_RGB, GL_FLOAT, cont.data);
            faceMaskW = cont.cols;
            faceMaskH = cont.rows;
        } else {
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, cont.cols, cont.rows, GL_RGB, GL_FLOAT, cont.data);
        }
        return true;
    }

    // Upload 17x17x17 Lut3D to GL_TEXTURE_3D (cached by hash!)
    bool uploadLut3D(const Lut3D& lut) {
        if (!lut.valid()) return false;
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(lut.data.data());
        const size_t nBytes = lut.data.size() * sizeof(cv::Vec3f);
        for (size_t i = 0; i < nBytes; i += 13) { h ^= p[i]; h *= 1099511628211ULL; }
        if (lut3DTex && lut3DSize == lut.size && lut3DHash == h) return true;

        auto& g = glApi();
        g.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
        g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (!lut3DTex) g.GenTextures(1, &lut3DTex);
        g.BindTexture(GL_TEXTURE_3D, lut3DTex);
        g.TexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
        // Lut3D layout in KinemaPalette.h: idx = (b * N + g) * N + r -> OpenGL X=R, Y=G, Z=B (exact match!)
        g.TexImage3D(GL_TEXTURE_3D, 0, GL_RGB32F, lut.size, lut.size, lut.size, 0,
                     GL_RGB, GL_FLOAT, lut.data.data());
        lut3DSize = lut.size;
        lut3DHash = h;
        return true;
    }

    // Run GPU Fast Guided Filter at <= 640px (~0.25ms at 4K!), leaving (meanA, meanB) in guideAB0.tex!
    bool runGpuGuidedFilter(GLuint src2D, int fullW, int fullH, float edgeSnap) {
        const float snap = std::max(0.0f, std::min(1.0f, edgeSnap));
        if (snap <= 0.005f) return true;

        const int longSide = std::max(fullW, fullH);
        int subW = fullW, subH = fullH;
        if (longSide > 640) {
            float sc = 640.0f / static_cast<float>(longSide);
            subW = std::max(32, static_cast<int>(std::lround(fullW * sc)));
            subH = std::max(32, static_cast<int>(std::lround(fullH * sc)));
        }

        if (!guideA.ensure(subW, subH, GL_RGBA32F, GL_RGBA, GL_FLOAT) ||
            !guideB.ensure(subW, subH, GL_RGBA32F, GL_RGBA, GL_FLOAT) ||
            !guideAB0.ensure(subW, subH, GL_RG32F, GL_RG, GL_FLOAT) ||
            !guideAB1.ensure(subW, subH, GL_RG32F, GL_RG, GL_FLOAT)) {
            return false;
        }

        auto& g = glApi();
        const int workLong = std::max(subW, subH);
        const int rad = std::max(2, std::min(12, static_cast<int>(std::lround(workLong * (0.005f + 0.007f * snap)))));
        const float eps = 0.012f * (1.0f - snap) + 0.0008f * snap;

        // 1. Pack (I, P, I*I, I*P)
        g.BindFramebuffer(GL_FRAMEBUFFER, guideA.fbo);
        g.Viewport(0, 0, subW, subH);
        g.UseProgram(progGuideInit);
        bindTex2D(0, src2D);
        bindTex2D(1, matteTex);
        g.Uniform1i(g.GetUniformLocation(progGuideInit, "uSrc"), 0);
        g.Uniform1i(g.GetUniformLocation(progGuideInit, "uMatteTopDown"), 1);
        drawTri();

        // 2. Separable box filter on stats -> guideA holds (meanI, meanP, corrI, corrIP)
        g.UseProgram(progBoxSep);
        g.Uniform1i(g.GetUniformLocation(progBoxSep, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(progBoxSep, "uRadius"), rad);

        g.BindFramebuffer(GL_FRAMEBUFFER, guideB.fbo);
        bindTex2D(0, guideA.tex);
        g.Uniform2f(g.GetUniformLocation(progBoxSep, "uStep"), 1.0f / static_cast<float>(subW), 0.0f);
        drawTri();

        g.BindFramebuffer(GL_FRAMEBUFFER, guideA.fbo);
        bindTex2D(0, guideB.tex);
        g.Uniform2f(g.GetUniformLocation(progBoxSep, "uStep"), 0.0f, 1.0f / static_cast<float>(subH));
        drawTri();

        // 3. Compute (a, b) -> guideAB0
        g.BindFramebuffer(GL_FRAMEBUFFER, guideAB0.fbo);
        g.UseProgram(progGuideAB);
        bindTex2D(0, guideA.tex);
        g.Uniform1i(g.GetUniformLocation(progGuideAB, "uStats"), 0);
        g.Uniform1f(g.GetUniformLocation(progGuideAB, "uEps"), eps);
        drawTri();

        // 4. Separable box filter on (a, b) -> guideAB0 holds (meanA, meanB)
        g.UseProgram(progBoxSep);
        g.Uniform1i(g.GetUniformLocation(progBoxSep, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(progBoxSep, "uRadius"), rad);

        g.BindFramebuffer(GL_FRAMEBUFFER, guideAB1.fbo);
        bindTex2D(0, guideAB0.tex);
        g.Uniform2f(g.GetUniformLocation(progBoxSep, "uStep"), 1.0f / static_cast<float>(subW), 0.0f);
        drawTri();

        g.BindFramebuffer(GL_FRAMEBUFFER, guideAB0.fbo);
        bindTex2D(0, guideAB1.tex);
        g.Uniform2f(g.GetUniformLocation(progBoxSep, "uStep"), 0.0f, 1.0f / static_cast<float>(subH));
        drawTri();

        return true;
    }

    void runGaussSep(GlFboTex& srcDst, GlFboTex& tmp, float sigma) {
        auto& g = glApi();
        g.UseProgram(progGaussSep);
        g.Uniform1i(g.GetUniformLocation(progGaussSep, "uTex"), 0);
        g.Uniform1f(g.GetUniformLocation(progGaussSep, "uSigma"), sigma);

        g.BindFramebuffer(GL_FRAMEBUFFER, tmp.fbo);
        g.Viewport(0, 0, srcDst.w, srcDst.h);
        bindTex2D(0, srcDst.tex);
        g.Uniform2f(g.GetUniformLocation(progGaussSep, "uStep"), 1.0f / static_cast<float>(srcDst.w), 0.0f);
        drawTri();

        g.BindFramebuffer(GL_FRAMEBUFFER, srcDst.fbo);
        bindTex2D(0, tmp.tex);
        g.Uniform2f(g.GetUniformLocation(progGaussSep, "uStep"), 0.0f, 1.0f / static_cast<float>(srcDst.h));
        drawTri();
    }
};

std::mutex& ctxMutex() {
    static auto* m = new std::mutex();
    return *m;
}

std::unordered_map<void*, GlContextState*>& ctxMap() {
    static auto* m = new std::unordered_map<void*, GlContextState*>();
    return *m;
}

GlContextState* getCurrentCtxState() {
    auto& g = glApi();
    if (!g.init()) return nullptr;
    void* key = g.activeContext();
    if (!key) return nullptr;

    std::lock_guard<std::mutex> lk(ctxMutex());
    auto it = ctxMap().find(key);
    if (it != ctxMap().end()) return it->second->valid ? it->second : nullptr;

    auto* st = new GlContextState();
    st->init();
    ctxMap()[key] = st;
    return st->valid ? st : nullptr;
}

inline float hash1D_gl(int n) {
    uint32_t x = static_cast<uint32_t>(n) * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return static_cast<float>(x) * (1.0f / 4294967295.0f);
}

// =========================================================================
// Dedicated Persistent Headless EGL GPU Worker Thread
// Binds EGL OpenGL 3.3 Core ONCE on its own thread and NEVER unbinds it!
// -> 0.0 ms eglMakeCurrent overhead per frame, 0% multi-thread failures,
//    zero interference with host Lightworks OpenCL/GL worker threads!
// =========================================================================
struct EglOffloadEngine {
    std::mutex apiMtx; // Serializes callers across plugins (Look / ColorPunch / Palette)

    // Worker thread mailbox
    std::mutex workMtx;
    std::condition_variable workCv;
    std::condition_variable doneCv;
    bool workerStarted = false;
    bool initDone = false;
    bool ready = false;
    std::function<void()> pendingJob;
    bool hasJob = false;
    bool jobDone = false;

    void* eglLib = nullptr;

    // EGL function pointers
    void* (*GetProcAddress)(const char*) = nullptr;
    kEGLDisplay (*GetDisplay)(void*) = nullptr;
    kEGLBoolean (*Initialize)(kEGLDisplay, kEGLint*, kEGLint*) = nullptr;
    kEGLBoolean (*BindAPI)(kEGLenum) = nullptr;
    kEGLBoolean (*ChooseConfig)(kEGLDisplay, const kEGLint*, kEGLConfig*, kEGLint, kEGLint*) = nullptr;
    kEGLSurface (*CreatePbufferSurface)(kEGLDisplay, kEGLConfig, const kEGLint*) = nullptr;
    kEGLContext (*CreateContext)(kEGLDisplay, kEGLConfig, kEGLContext, const kEGLint*) = nullptr;
    kEGLBoolean (*MakeCurrent)(kEGLDisplay, kEGLSurface, kEGLSurface, kEGLContext) = nullptr;
    kEGLDisplay (*GetCurrentDisplay)() = nullptr;
    kEGLSurface (*GetCurrentSurface)(kEGLint) = nullptr;
    kEGLContext (*GetCurrentContext)() = nullptr;
    const char* (*QueryString)(kEGLDisplay, kEGLint) = nullptr;

    kEGLDisplay dpy = kEGL_NO_DISPLAY;
    kEGLSurface surf = kEGL_NO_SURFACE;
    kEGLContext ctx = kEGL_NO_CONTEXT;
    std::string gpuName;

    // Reusable 2-slot GPU I/O texture pool (lets Thread B run GPU while Thread A runs AI -> 0% lock stall!)
    static constexpr int kNumSlots = 2;
    struct IoSlot {
        bool inUse = false;
        GLuint srcTex = 0;
        GLuint dstTex = 0;
        GLuint dstFbo = 0;
        int texW = 0, texH = 0;
        PixelDepth texDepth = PixelDepth::Unknown;
    };
    IoSlot slots[kNumSlots];
    std::mutex slotMtx;
    std::condition_variable slotCv;

    // Shared VRAM intermediate textures for Kinema Studio multi-stage chaining (owned exclusively by GPU thread)
    GLuint midTexA = 0, midTexB = 0;
    int midW = 0, midH = 0;
    PixelDepth midDepth = PixelDepth::Unknown;
    std::vector<uint8_t> stagingBuf;

    int acquireSlot() {
        std::unique_lock<std::mutex> lk(slotMtx);
        slotCv.wait(lk, [&] {
            for (int i = 0; i < kNumSlots; ++i) if (!slots[i].inUse) return true;
            return false;
        });
        for (int i = 0; i < kNumSlots; ++i) {
            if (!slots[i].inUse) { slots[i].inUse = true; return i; }
        }
        return 0;
    }

    void releaseSlot(int idx) {
        {
            std::lock_guard<std::mutex> lk(slotMtx);
            if (idx >= 0 && idx < kNumSlots) slots[idx].inUse = false;
        }
        slotCv.notify_one();
    }

    struct SlotGuard {
        EglOffloadEngine& eng;
        int idx = -1;
        explicit SlotGuard(EglOffloadEngine& e) : eng(e), idx(e.acquireSlot()) {}
        ~SlotGuard() { if (idx >= 0) eng.releaseSlot(idx); }
    };

    static bool isSoftwareRenderer(const std::string& s) {
        std::string lo = s;
        for (char& c : lo) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return (lo.find("llvmpipe") != std::string::npos) ||
               (lo.find("softpipe") != std::string::npos) ||
               (lo.find("swrast") != std::string::npos);
    }

    bool initOnWorkerThread() {
        eglLib = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!eglLib) eglLib = dlopen("libEGL.so", RTLD_LAZY | RTLD_LOCAL);
        if (!eglLib) return false;

        auto loadEgl = [&](auto& fn, const char* name) -> bool {
            void* p = dlsym(eglLib, name);
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return fn != nullptr;
        };

        bool ok = true;
        ok &= loadEgl(GetProcAddress, "eglGetProcAddress");
        ok &= loadEgl(GetDisplay, "eglGetDisplay");
        ok &= loadEgl(Initialize, "eglInitialize");
        ok &= loadEgl(BindAPI, "eglBindAPI");
        ok &= loadEgl(ChooseConfig, "eglChooseConfig");
        ok &= loadEgl(CreatePbufferSurface, "eglCreatePbufferSurface");
        ok &= loadEgl(CreateContext, "eglCreateContext");
        ok &= loadEgl(MakeCurrent, "eglMakeCurrent");
        ok &= loadEgl(GetCurrentDisplay, "eglGetCurrentDisplay");
        ok &= loadEgl(GetCurrentSurface, "eglGetCurrentSurface");
        ok &= loadEgl(GetCurrentContext, "eglGetCurrentContext");
        ok &= loadEgl(QueryString, "eglQueryString");
        if (!ok) return false;

        auto tryDisplay = [&](kEGLDisplay candDpy) -> bool {
            if (!candDpy) return false;
            kEGLint maj = 0, min = 0;
            if (!Initialize(candDpy, &maj, &min)) return false;
            if (!BindAPI(kEGL_OPENGL_API)) return false;

            const kEGLint cfgAttribs[] = {
                kEGL_SURFACE_TYPE, kEGL_PBUFFER_BIT,
                kEGL_RENDERABLE_TYPE, kEGL_OPENGL_BIT,
                kEGL_RED_SIZE, 8, kEGL_GREEN_SIZE, 8, kEGL_BLUE_SIZE, 8, kEGL_ALPHA_SIZE, 8,
                kEGL_NONE
            };
            kEGLConfig cfg = nullptr;
            kEGLint nCfg = 0;
            if (!ChooseConfig(candDpy, cfgAttribs, &cfg, 1, &nCfg) || nCfg < 1 || !cfg) return false;

            const kEGLint pbAttribs[] = { kEGL_WIDTH, 1, kEGL_HEIGHT, 1, kEGL_NONE };
            kEGLSurface candSurf = CreatePbufferSurface(candDpy, cfg, pbAttribs);
            if (!candSurf) return false;

            const kEGLint ctxAttribs[] = {
                kEGL_CONTEXT_MAJOR_VERSION, 3,
                kEGL_CONTEXT_MINOR_VERSION, 3,
                kEGL_CONTEXT_OPENGL_PROFILE_MASK, kEGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                kEGL_NONE
            };
            kEGLContext candCtx = CreateContext(candDpy, cfg, kEGL_NO_CONTEXT, ctxAttribs);
            if (!candCtx) return false;

            if (!MakeCurrent(candDpy, candSurf, candSurf, candCtx)) return false;

            auto& g = glApi();
            if (!g.init()) {
                MakeCurrent(candDpy, kEGL_NO_SURFACE, kEGL_NO_SURFACE, kEGL_NO_CONTEXT);
                return false;
            }
            const GLubyte* ren = g.GetString ? g.GetString(GL_RENDERER) : nullptr;
            std::string renStr = ren ? std::string(reinterpret_cast<const char*>(ren)) : "";
            if (renStr.empty() || isSoftwareRenderer(renStr)) {
                MakeCurrent(candDpy, kEGL_NO_SURFACE, kEGL_NO_SURFACE, kEGL_NO_CONTEXT);
                return false;
            }
            if (!getCurrentCtxState()) {
                MakeCurrent(candDpy, kEGL_NO_SURFACE, kEGL_NO_SURFACE, kEGL_NO_CONTEXT);
                return false;
            }

            // KEEP CONTEXT PERMANENTLY BOUND ON THIS DEDICATED WORKER THREAD!
            dpy = candDpy;
            surf = candSurf;
            ctx = candCtx;
            gpuName = renStr;
            return true;
        };

        using QueryDevsFn = kEGLBoolean (*)(kEGLint, kEGLDevice*, kEGLint*);
        using GetPlatDpyFn = kEGLDisplay (*)(kEGLenum, void*, const kEGLint*);
        using QueryDevStrFn = const char* (*)(kEGLDevice, kEGLint);
        auto queryDevs = reinterpret_cast<QueryDevsFn>(GetProcAddress("eglQueryDevicesEXT"));
        auto getPlatDpy = reinterpret_cast<GetPlatDpyFn>(GetProcAddress("eglGetPlatformDisplayEXT"));
        auto queryDevStr = reinterpret_cast<QueryDevStrFn>(GetProcAddress("eglQueryDeviceStringEXT"));

        if (queryDevs && getPlatDpy) {
            kEGLDevice devs[16];
            kEGLint nDevs = 0;
            if (queryDevs(16, devs, &nDevs) && nDevs > 0) {
                struct Cand { int score; kEGLDevice dev; };
                std::vector<Cand> cands;
                for (kEGLint i = 0; i < nDevs; ++i) {
                    const char* exts = queryDevStr ? queryDevStr(devs[i], kEGL_EXTENSIONS) : "";
                    std::string es = exts ? std::string(exts) : "";
                    if (es.find("EGL_MESA_device_software") != std::string::npos) continue;
                    int score = 10;
                    if (es.find("EGL_NV_device_cuda") != std::string::npos) score = 100;
                    else if (es.find("EGL_EXT_device_drm") != std::string::npos) score = 50;
                    cands.push_back({score, devs[i]});
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
                for (const auto& c : cands) {
                    kEGLDisplay cd = getPlatDpy(kEGL_PLATFORM_DEVICE_EXT, c.dev, nullptr);
                    if (tryDisplay(cd)) return true;
                }
            }
        }

        kEGLDisplay defDpy = GetDisplay(nullptr);
        return tryDisplay(defDpy);
    }

    void workerLoop() {
        bool ok = initOnWorkerThread();
        {
            std::lock_guard<std::mutex> lk(workMtx);
            ready = ok;
            initDone = true;
        }
        doneCv.notify_all();
        if (!ok) return;

        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(workMtx);
                workCv.wait(lk, [&] { return hasJob; });
                job = std::move(pendingJob);
                hasJob = false;
            }
            if (job) job();
            {
                std::lock_guard<std::mutex> lk(workMtx);
                jobDone = true;
            }
            doneCv.notify_one();
        }
    }

    bool ensureReadyLocked() {
        std::unique_lock<std::mutex> lk(workMtx);
        if (!workerStarted) {
            workerStarted = true;
            std::thread([this]() { this->workerLoop(); }).detach();
        }
        doneCv.wait(lk, [&] { return initDone; });
        return ready;
    }

    // Execute a GPU job on the dedicated persistent EGL thread (locks apiMtx ONLY for the GPU job, never AI!)
    void runOnGpuThread(std::function<void()> job) {
        std::lock_guard<std::mutex> apiLk(apiMtx);
        {
            std::lock_guard<std::mutex> lk(workMtx);
            pendingJob = std::move(job);
            jobDone = false;
            hasJob = true;
        }
        workCv.notify_one();
        std::unique_lock<std::mutex> lk(workMtx);
        doneCv.wait(lk, [&] { return jobDone; });
    }

    static void glFormatsForDepth(PixelDepth d, GLint& internalFmt, GLenum& glType, int& pxBytes) {
        if (d == PixelDepth::Float32) {
            internalFmt = GL_RGBA32F; glType = GL_FLOAT; pxBytes = 16;
        } else if (d == PixelDepth::Short16) {
            internalFmt = GL_RGBA16; glType = GL_UNSIGNED_SHORT; pxBytes = 8;
        } else {
            internalFmt = GL_RGBA8; glType = GL_UNSIGNED_BYTE; pxBytes = 4;
        }
    }

    static void allocTex2D(GLuint& tex, int w, int h, GLint intFmt, GLenum glType) {
        auto& g = glApi();
        if (tex) { g.DeleteTextures(1, &tex); tex = 0; }
        g.GenTextures(1, &tex);
        g.BindTexture(GL_TEXTURE_2D, tex);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        g.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        g.TexImage2D(GL_TEXTURE_2D, 0, intFmt, w, h, 0, GL_RGBA, glType, nullptr);
        g.BindTexture(GL_TEXTURE_2D, 0);
    }

    bool ensureSlotTextures(int slotIdx, int w, int h, PixelDepth d) {
        auto& g = glApi();
        IoSlot& sl = slots[slotIdx];
        if (sl.srcTex && sl.dstTex && sl.dstFbo && sl.texW == w && sl.texH == h && sl.texDepth == d) return true;
        if (sl.dstFbo) { g.DeleteFramebuffers(1, &sl.dstFbo); sl.dstFbo = 0; }

        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        allocTex2D(sl.srcTex, w, h, intFmt, glType);
        allocTex2D(sl.dstTex, w, h, intFmt, glType);

        g.GenFramebuffers(1, &sl.dstFbo);
        g.BindFramebuffer(GL_FRAMEBUFFER, sl.dstFbo);
        g.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sl.dstTex, 0);
        GLenum st = g.CheckFramebufferStatus(GL_FRAMEBUFFER);
        g.BindFramebuffer(GL_FRAMEBUFFER, 0);
        if (st != GL_FRAMEBUFFER_COMPLETE) return false;

        sl.texW = w; sl.texH = h; sl.texDepth = d;
        return true;
    }

    void ensureStudioMidTextures(int w, int h, PixelDepth d) {
        if (midTexA && midTexB && midW == w && midH == h && midDepth == d) return;
        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        allocTex2D(midTexA, w, h, intFmt, glType);
        allocTex2D(midTexB, w, h, intFmt, glType);
        midW = w; midH = h; midDepth = d;
    }

    void uploadOfxToTex(GLuint tex, const uint8_t* srcData, int srcRowBytes, PixelDepth d, int w, int h, bool flipY) {
        auto& g = glApi();
        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        g.BindTexture(GL_TEXTURE_2D, tex);
        g.PixelStorei(GL_UNPACK_ALIGNMENT, 1);

        // OpenFX flipY==true with positive rowBytes has row 0 = bottom (EXACT OpenGL native layout!)
        if (flipY && srcRowBytes > 0 && (srcRowBytes % pxBytes == 0)) {
            g.PixelStorei(GL_UNPACK_ROW_LENGTH, srcRowBytes / pxBytes);
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, glType, srcData);
            g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        } else {
            const size_t tightRow = static_cast<size_t>(w) * static_cast<size_t>(pxBytes);
            stagingBuf.resize(tightRow * static_cast<size_t>(h));
            for (int glY = 0; glY < h; ++glY) {
                const int srcRowIdx = flipY ? glY : (h - 1 - glY);
                const uint8_t* sr = srcData + static_cast<ptrdiff_t>(srcRowIdx) * static_cast<ptrdiff_t>(srcRowBytes);
                std::memcpy(stagingBuf.data() + static_cast<size_t>(glY) * tightRow, sr, tightRow);
            }
            g.PixelStorei(GL_UNPACK_ROW_LENGTH, 0);
            g.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, glType, stagingBuf.data());
        }
        g.BindTexture(GL_TEXTURE_2D, 0);
    }

    void readbackFboToOfx(GLuint fbo, uint8_t* dstData, int dstRowBytes, PixelDepth d, int w, int h, bool flipY) {
        auto& g = glApi();
        GLint intFmt = GL_RGBA8; GLenum glType = GL_UNSIGNED_BYTE; int pxBytes = 4;
        glFormatsForDepth(d, intFmt, glType, pxBytes);
        g.BindFramebuffer(GL_FRAMEBUFFER, fbo);
        g.PixelStorei(GL_PACK_ALIGNMENT, 1);

        if (flipY && dstRowBytes > 0 && (dstRowBytes % pxBytes == 0)) {
            g.PixelStorei(GL_PACK_ROW_LENGTH, dstRowBytes / pxBytes);
            g.ReadPixels(0, 0, w, h, GL_RGBA, glType, dstData);
            g.PixelStorei(GL_PACK_ROW_LENGTH, 0);
        } else {
            const size_t tightRow = static_cast<size_t>(w) * static_cast<size_t>(pxBytes);
            stagingBuf.resize(tightRow * static_cast<size_t>(h));
            g.PixelStorei(GL_PACK_ROW_LENGTH, 0);
            g.ReadPixels(0, 0, w, h, GL_RGBA, glType, stagingBuf.data());
            for (int glY = 0; glY < h; ++glY) {
                const int dstRowIdx = flipY ? glY : (h - 1 - glY);
                uint8_t* dr = dstData + static_cast<ptrdiff_t>(dstRowIdx) * static_cast<ptrdiff_t>(dstRowBytes);
                std::memcpy(dr, stagingBuf.data() + static_cast<size_t>(glY) * tightRow, tightRow);
            }
        }
        g.BindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    // Fast direct dust-speck & micro-fiber overlay on OpenFX dstData (~0.02 ms so Film Dust > 0 stays on GPU!)
    static void overlayFilmDustOfx(uint8_t* dstData, int dstRowBytes, PixelDepth d, int w, int h, bool flipY,
                                   float dustAmt, int frameSeed) {
        if (dustAmt <= 0.001f || w < 16 || h < 16) return;
        const int count = std::max(1, static_cast<int>(std::lround(dustAmt * 14.0f)));
        auto blendPx = [&](int px, int py, float r, float g, float b, float wgt) {
            if (px < 0 || px >= w || py < 0 || py >= h || wgt <= 0.001f) return;
            const int ofxY = flipY ? (h - 1 - py) : py;
            uint8_t* row = dstData + static_cast<ptrdiff_t>(ofxY) * static_cast<ptrdiff_t>(dstRowBytes);
            const float keep = 1.0f - wgt;
            if (d == PixelDepth::Float32) {
                float* p = reinterpret_cast<float*>(row) + px * 4;
                p[0] = p[0] * keep + r * wgt;
                p[1] = p[1] * keep + g * wgt;
                p[2] = p[2] * keep + b * wgt;
            } else if (d == PixelDepth::Short16) {
                uint16_t* p = reinterpret_cast<uint16_t*>(row) + px * 4;
                constexpr float inv = 1.0f / 65535.0f;
                auto cl = [](float v) -> uint16_t { return static_cast<uint16_t>(std::max(0.0f, std::min(1.0f, v)) * 65535.0f + 0.5f); };
                p[0] = cl(p[0] * inv * keep + r * wgt);
                p[1] = cl(p[1] * inv * keep + g * wgt);
                p[2] = cl(p[2] * inv * keep + b * wgt);
            } else {
                uint8_t* p = row + px * 4;
                constexpr float inv = 1.0f / 255.0f;
                auto cl = [](float v) -> uint8_t { return static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, v)) * 255.0f + 0.5f); };
                p[0] = cl(p[0] * inv * keep + r * wgt);
                p[1] = cl(p[1] * inv * keep + g * wgt);
                p[2] = cl(p[2] * inv * keep + b * wgt);
            }
        };

        for (int i = 0; i < count; ++i) {
            int key = frameSeed * 97 + i * 31 + 17;
            float rx = hash1D_gl(key), ry = hash1D_gl(key + 11);
            float kind = hash1D_gl(key + 23), bright = hash1D_gl(key + 37);
            int cx = static_cast<int>(rx * (w - 4)) + 2;
            int cy = static_cast<int>(ry * (h - 4)) + 2;
            float cr = (bright > 0.62f) ? 0.94f : 0.05f;
            float cg = (bright > 0.62f) ? 0.92f : 0.04f;
            float cb = (bright > 0.62f) ? 0.87f : 0.03f;
            float alpha = std::min(0.85f, (0.30f + 0.50f * hash1D_gl(key + 53)) * (0.45f + 0.55f * dustAmt));
            if (kind < 0.78f) {
                int rad = (hash1D_gl(key + 67) > 0.7f) ? 2 : 1;
                for (int y = std::max(0, cy - rad); y <= std::min(h - 1, cy + rad); ++y) {
                    for (int x = std::max(0, cx - rad); x <= std::min(w - 1, cx + rad); ++x) {
                        float d2 = static_cast<float>((x - cx) * (x - cx) + (y - cy) * (y - cy));
                        float wgt = alpha * std::max(0.0f, 1.0f - d2 / static_cast<float>(rad * rad + 1));
                        blendPx(x, y, cr, cg, cb, wgt);
                    }
                }
            } else {
                float ang = hash1D_gl(key + 71) * 6.283185f;
                float len = 6.0f + hash1D_gl(key + 83) * 14.0f * (static_cast<float>(w) / 1280.0f);
                float bend = (hash1D_gl(key + 89) - 0.5f) * 0.6f;
                int steps = std::max(6, static_cast<int>(len * 1.5f));
                for (int s = 0; s <= steps; ++s) {
                    float u = static_cast<float>(s) / static_cast<float>(steps);
                    float a = ang + bend * u;
                    int px = static_cast<int>(std::lround(cx + std::cos(a) * len * u));
                    int py = static_cast<int>(std::lround(cy + std::sin(a) * len * u));
                    blendPx(px, py, cr, cg, cb, alpha * 0.65f * std::sin(3.14159f * u));
                }
            }
        }
    }
};

EglOffloadEngine& eglOffload() {
    static auto* eng = new EglOffloadEngine(); // Immortal singleton (safe on dlclose)
    return *eng;
}

} // namespace

KinemaGL& KinemaGL::instance() {
    static KinemaGL* inst = new KinemaGL(); // Immortal singleton (safe on host unload)
    return *inst;
}

bool KinemaGL::hasCurrentContext() {
    auto& g = glApi();
    if (!g.init()) return false;
    return g.activeContext() != nullptr;
}

std::string KinemaGL::rendererName() {
    auto& g = glApi();
    if (!g.init() || !g.GetString) return "Unknown GL";
    if (!g.activeContext()) return "No GL Context";
    const GLubyte* s = g.GetString(GL_RENDERER);
    return s ? std::string(reinterpret_cast<const char*>(s)) : std::string("Unknown GL");
}

bool KinemaGL::ensureReady() {
    return getCurrentCtxState() != nullptr;
}

void KinemaGL::onContextDetached() {
    auto& g = glApi();
    if (!g.loaded) return;
    void* key = g.activeContext();
    if (!key) return;
    GlContextState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(ctxMutex());
        auto it = ctxMap().find(key);
        if (it != ctxMap().end()) {
            st = it->second;
            ctxMap().erase(it);
        }
    }
    if (st) {
        st->destroy();
        delete st;
    }
}

bool KinemaGL::readbackDownsampled(const GlTexInfo& src, int dstW, int dstH,
                                   cv::Mat& outRgb32f, cv::Mat& outLuma32f) {
    GlContextState* st = getCurrentCtxState();
    if (!st || src.texId == 0 || dstW <= 0 || dstH <= 0) return false;

    GlStateGuard guard;
    GLuint src2D = st->prepareSrc2D(src);
    if (!src2D) return false;

    if (!st->readbackFbo.ensure(dstW, dstH, GL_RGBA32F, GL_RGBA, GL_FLOAT)) return false;
    auto& g = glApi();
    g.BindFramebuffer(GL_FRAMEBUFFER, st->readbackFbo.fbo);
    g.Viewport(0, 0, dstW, dstH);
    g.UseProgram(st->progBlit);
    st->bindTex2D(0, src2D);
    g.Uniform1i(g.GetUniformLocation(st->progBlit, "uTex"), 0);
    // OpenGL textures are bottom-up, glReadPixels reads bottom-up, ONNX expects top-down -> flip Y in shader!
    g.Uniform1i(g.GetUniformLocation(st->progBlit, "uFlipY"), 1);
    st->drawTri();

    outRgb32f.create(dstH, dstW, CV_32FC3);
    g.PixelStorei(GL_PACK_ALIGNMENT, 1);
    g.PixelStorei(GL_PACK_ROW_LENGTH, 0);
    g.ReadPixels(0, 0, dstW, dstH, GL_RGB, GL_FLOAT, outRgb32f.data);

    outLuma32f.create(dstH, dstW, CV_32FC1);
    for (int y = 0; y < dstH; ++y) {
        const cv::Vec3f* sr = outRgb32f.ptr<cv::Vec3f>(y);
        float* lr = outLuma32f.ptr<float>(y);
        for (int x = 0; x < dstW; ++x) {
            float r = std::max(0.0f, std::min(1.0f, sr[x][0]));
            float gr = std::max(0.0f, std::min(1.0f, sr[x][1]));
            float b = std::max(0.0f, std::min(1.0f, sr[x][2]));
            lr[x] = 0.2126f * r + 0.7152f * gr + 0.0722f * b;
        }
    }
    return true;
}

bool KinemaGL::renderPassThrough(const GlTexInfo& src, const GlTexInfo& dst) {
    GlContextState* st = getCurrentCtxState();
    if (!st || src.texId == 0 || dst.width <= 0 || dst.height <= 0) return false;

    GlStateGuard guard;
    GLuint src2D = st->prepareSrc2D(src);
    if (!src2D) return false;

    bool attachedWrap = false;
    if (!st->bindDstTarget(dst, guard.drawFbo, attachedWrap)) return false;

    auto& g = glApi();
    g.UseProgram(st->progBlit);
    st->bindTex2D(0, src2D);
    g.Uniform1i(g.GetUniformLocation(st->progBlit, "uTex"), 0);
    g.Uniform1i(g.GetUniformLocation(st->progBlit, "uFlipY"), 0);
    st->drawTri();

    st->unbindDstTarget(dst, attachedWrap);
    return true;
}

bool KinemaGL::renderLookGL(const GlTexInfo& src, const GlTexInfo& dst,
                            const CinematicHazeParams& p,
                            int viewMode,
                            const cv::Mat& rawMatteTopDown32f,
                            float edgeSnap) {
    GlContextState* st = getCurrentCtxState();
    if (!st || src.texId == 0 || dst.width <= 0 || dst.height <= 0) return false;

    if ((viewMode == 0 || viewMode == 3) && isCinematicHazeNoOp(p)) {
        return renderPassThrough(src, dst);
    }

    GlStateGuard guard;
    GLuint src2D = st->prepareSrc2D(src);
    if (!src2D) return false;

    const int w = dst.width;
    const int h = dst.height;
    auto& g = glApi();

    // 1. Optional AI Depth/Mask upload + GPU Fast Guided Filter (~0.25ms at 4K!)
    const bool hasDepth = !rawMatteTopDown32f.empty();
    if (hasDepth) {
        if (!st->uploadMatte(rawMatteTopDown32f)) return false;
        if (!st->runGpuGuidedFilter(src2D, w, h, edgeSnap)) return false;
    }

    // Precompute Filmic Exposure + White Balance parameters
    const float ev = std::max(-2.5f, std::min(2.5f, p.exposureEV));
    const float temp = std::max(-1.0f, std::min(1.0f, p.wbTemp));
    const float tint = std::max(-1.0f, std::min(1.0f, p.wbTint));
    const int hasExp = (std::fabs(ev) > 0.001f) ? 1 : 0;
    const float expGain = hasExp ? std::pow(2.0f, ev) : 1.0f;
    const int expPos = (ev > 0.0f) ? 1 : 0;
    const int hasWb = (std::fabs(temp) > 0.001f || std::fabs(tint) > 0.001f) ? 1 : 0;
    const float wbR = hasWb ? std::exp(+temp * 0.44f + tint * 0.22f) : 1.0f;
    const float wbG = hasWb ? std::exp(+temp * 0.05f - tint * 0.30f) : 1.0f;
    const float wbB = hasWb ? std::exp(-temp * 0.52f + tint * 0.22f) : 1.0f;

    // 2. Optional 3-Octave GPU Bloom & Halation Pyramid (~0.35ms at 4K!)
    const float bloomAmt = std::max(0.0f, std::min(3.0f, p.bloomAmount));
    const float halAmt   = std::max(0.0f, std::min(2.0f, p.halationAmount));
    const float density  = std::max(0.0f, std::min(1.0f, p.hazeDensity));
    const float scatMix  = std::max(0.0f, std::min(1.0f, p.sceneScatter));
    const float hiTh     = std::max(0.15f, std::min(0.98f, p.bloomThresh));
    const float spreadSc = std::max(0.25f, std::min(2.5f, p.bloomSpread));

    const bool needBloom = (viewMode != 1) &&
                           (bloomAmt > 0.001f || halAmt > 0.001f || (density > 0.001f && scatMix > 0.001f) || viewMode == 2);
    bool hasGlow = false, hasScatter = false;
    if (needBloom) {
        const int div = (std::max(w, h) >= 2560) ? 4 : 2;
        const int bW = std::max(32, w / div), bH = std::max(32, h / div);
        const int s2W = std::max(16, bW / 2), s2H = std::max(16, bH / 2);
        const int s3W = std::max(8, bW / 4),  s3H = std::max(8, bH / 4);
        if (!st->bloomS1.ensure(bW, bH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->bloomS1Tmp.ensure(bW, bH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->bloomS2.ensure(s2W, s2H, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->bloomS2Tmp.ensure(s2W, s2H, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->bloomS3.ensure(s3W, s3H, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->bloomS3Tmp.ensure(s3W, s3H, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) {
            return false;
        }

        // Extract highlights at compact base res
        g.BindFramebuffer(GL_FRAMEBUFFER, st->bloomS1.fbo);
        g.Viewport(0, 0, bW, bH);
        g.UseProgram(st->progHighlight);
        st->bindTex2D(0, src2D);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uSrc"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uMode"), 0);
        g.Uniform1f(g.GetUniformLocation(st->progHighlight, "uHiThresh"), hiTh);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uHasExp"), hasExp);
        g.Uniform1f(g.GetUniformLocation(st->progHighlight, "uExpGain"), expGain);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uExpPos"), expPos);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uHasWb"), hasWb);
        g.Uniform3f(g.GetUniformLocation(st->progHighlight, "uWbMul"), wbR, wbG, wbB);
        st->drawTri();

        const float resNorm = (div == 4) ? 0.5f : 1.0f;
        st->runGaussSep(st->bloomS1, st->bloomS1Tmp, std::max(1.0f, 2.5f * spreadSc * resNorm));

        // Downsample s1 -> s2 & blur
        g.BindFramebuffer(GL_FRAMEBUFFER, st->bloomS2.fbo);
        g.Viewport(0, 0, s2W, s2H);
        g.UseProgram(st->progBlit);
        st->bindTex2D(0, st->bloomS1.tex);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uFlipY"), 0);
        st->drawTri();
        st->runGaussSep(st->bloomS2, st->bloomS2Tmp, std::max(1.2f, 4.5f * spreadSc * resNorm));

        // Downsample s2 -> s3 & blur
        g.BindFramebuffer(GL_FRAMEBUFFER, st->bloomS3.fbo);
        g.Viewport(0, 0, s3W, s3H);
        g.UseProgram(st->progBlit);
        st->bindTex2D(0, st->bloomS2.tex);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uFlipY"), 0);
        st->drawTri();
        st->runGaussSep(st->bloomS3, st->bloomS3Tmp, std::max(1.5f, 7.0f * spreadSc * resNorm));

        if (bloomAmt > 0.001f || halAmt > 0.001f || viewMode == 2) {
            if (!st->glowLow.ensure(bW, bH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) return false;
            g.BindFramebuffer(GL_FRAMEBUFFER, st->glowLow.fbo);
            g.Viewport(0, 0, bW, bH);
            g.UseProgram(st->progBloomCombine);
            st->bindTex2D(0, st->bloomS1.tex);
            st->bindTex2D(1, st->bloomS2.tex);
            st->bindTex2D(2, st->bloomS3.tex);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uS1"), 0);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uS2"), 1);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uS3"), 2);
            g.Uniform1f(g.GetUniformLocation(st->progBloomCombine, "uBloomAmt"), bloomAmt);
            g.Uniform1f(g.GetUniformLocation(st->progBloomCombine, "uHalAmt"), halAmt);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uScatterMode"), 0);
            st->drawTri();
            hasGlow = true;
        }
        if (density > 0.001f && scatMix > 0.001f) {
            if (!st->scatterLow.ensure(s2W, s2H, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) return false;
            g.BindFramebuffer(GL_FRAMEBUFFER, st->scatterLow.fbo);
            g.Viewport(0, 0, s2W, s2H);
            g.UseProgram(st->progBloomCombine);
            st->bindTex2D(0, st->bloomS1.tex);
            st->bindTex2D(1, st->bloomS2.tex);
            st->bindTex2D(2, st->bloomS3.tex);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uS1"), 0);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uS2"), 1);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uS3"), 2);
            g.Uniform1f(g.GetUniformLocation(st->progBloomCombine, "uBloomAmt"), 0.0f);
            g.Uniform1f(g.GetUniformLocation(st->progBloomCombine, "uHalAmt"), 0.0f);
            g.Uniform1i(g.GetUniformLocation(st->progBloomCombine, "uScatterMode"), 1);
            st->drawTri();
            hasScatter = true;
        }
    }

    // 3. Optional Medium Format Low-Pass / Radial Lens Softness Low-Pass (~0.15ms at 4K!)
    const float mfPop = std::max(0.0f, std::min(1.0f, p.mediumFormatPop));
    const float lensSoft = std::max(0.0f, std::min(1.0f, p.lensSoftness));
    bool hasMf = false;
    if ((viewMode == 0 || viewMode == 3) && (mfPop > 0.001f || lensSoft > 0.001f)) {
        const int mfDiv = (std::max(w, h) >= 2560) ? 4 : 2;
        const int mW = std::max(16, w / mfDiv), mH = std::max(16, h / mfDiv);
        if (!st->mfLow.ensure(mW, mH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->mfLowTmp.ensure(mW, mH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) return false;
        g.BindFramebuffer(GL_FRAMEBUFFER, st->mfLow.fbo);
        g.Viewport(0, 0, mW, mH);
        g.UseProgram(st->progHighlight);
        st->bindTex2D(0, src2D);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uSrc"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uMode"), 1);
        g.Uniform1f(g.GetUniformLocation(st->progHighlight, "uHiThresh"), 0.5f);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uHasExp"), hasExp);
        g.Uniform1f(g.GetUniformLocation(st->progHighlight, "uExpGain"), expGain);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uExpPos"), expPos);
        g.Uniform1i(g.GetUniformLocation(st->progHighlight, "uHasWb"), hasWb);
        g.Uniform3f(g.GetUniformLocation(st->progHighlight, "uWbMul"), wbR, wbG, wbB);
        st->drawTri();

        float sig = std::max(1.0f, static_cast<float>(w) * (mfDiv == 4 ? 0.0016f : 0.0032f));
        st->runGaussSep(st->mfLow, st->mfLowTmp, sig);
        hasMf = true;
    }

    // 4. Final fused Kinema Look pass straight into host output texture!
    bool attachedWrap = false;
    if (!st->bindDstTarget(dst, guard.drawFbo, attachedWrap)) return false;

    const float weaveAmt = std::max(0.0f, std::min(1.0f, p.gateWeave));
    int hasWeave = (weaveAmt > 0.001f) ? 1 : 0;
    float wDx = 0.0f, wDy = 0.0f, wCos = 1.0f, wSin = 0.0f;
    if (hasWeave) {
        const float t = static_cast<float>(p.frameSeed);
        const float maxPx = weaveAmt * std::max(0.6f, static_cast<float>(w) * 0.0022f);
        wDx = (0.55f * std::sin(t * 0.37f) + 0.30f * std::sin(t * 0.89f + 1.2f)
             + 0.15f * (hash1D_gl(p.frameSeed * 13 + 5) - 0.5f)) * maxPx / static_cast<float>(w);
        wDy = (0.55f * std::cos(t * 0.29f + 0.7f) + 0.30f * std::sin(t * 0.73f + 2.4f)
             + 0.15f * (hash1D_gl(p.frameSeed * 19 + 91) - 0.5f)) * maxPx * 1.15f / static_cast<float>(h);
        const float angRad = static_cast<float>((0.65 * std::sin(t * 0.23 + 0.4)
                           + 0.35 * (hash1D_gl(p.frameSeed * 29 + 173) - 0.5)) * (0.14 * weaveAmt) * 0.0174532925);
        wCos = std::cos(angRad);
        wSin = std::sin(angRad);
    }

    const float flickerAmt = std::max(0.0f, std::min(1.0f, p.filmFlicker));
    float flickerMul = 1.0f;
    if (flickerAmt > 0.001f) {
        const float tf = static_cast<float>(p.frameSeed);
        float wave = 0.55f * std::sin(tf * 0.91f) + 0.25f * std::sin(tf * 2.17f + 1.1f)
                   + 0.20f * (hash1D_gl(p.frameSeed * 41 + 311) - 0.5f);
        flickerMul = std::pow(2.0f, wave * flickerAmt * 0.085f);
    }

    const float dNear = std::max(0.0f, std::min(0.98f, p.depthNear));
    const float dFar  = std::max(dNear + 0.04f, std::min(1.5f, p.depthFar));

    GLuint prog = st->progLookFinal;
    g.UseProgram(prog);
    st->bindTex2D(0, src2D);
    if (hasDepth) {
        st->bindTex2D(1, st->matteTex);
        if (edgeSnap > 0.005f) st->bindTex2D(2, st->guideAB0.tex);
    }
    if (hasGlow)    st->bindTex2D(3, st->glowLow.tex);
    if (hasScatter) st->bindTex2D(4, st->scatterLow.tex);
    if (hasMf)      st->bindTex2D(5, st->mfLow.tex);

    g.Uniform1i(g.GetUniformLocation(prog, "uSrc"), 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uMatteTopDown"), 1);
    g.Uniform1i(g.GetUniformLocation(prog, "uGuideAB"), 2);
    g.Uniform1i(g.GetUniformLocation(prog, "uGlowLow"), 3);
    g.Uniform1i(g.GetUniformLocation(prog, "uScatterLow"), 4);
    g.Uniform1i(g.GetUniformLocation(prog, "uMfLow"), 5);

    g.Uniform2f(g.GetUniformLocation(prog, "uFullSize"), static_cast<float>(w), static_cast<float>(h));
    g.Uniform1i(g.GetUniformLocation(prog, "uViewMode"), viewMode);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasDepth"), hasDepth ? 1 : 0);
    g.Uniform1f(g.GetUniformLocation(prog, "uEdgeSnap"), std::max(0.0f, std::min(1.0f, edgeSnap)));
    g.Uniform1i(g.GetUniformLocation(prog, "uHasGlow"), hasGlow ? 1 : 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasScatter"), hasScatter ? 1 : 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasMf"), hasMf ? 1 : 0);

    g.Uniform1i(g.GetUniformLocation(prog, "uHasExp"), hasExp);
    g.Uniform1f(g.GetUniformLocation(prog, "uExpGain"), expGain);
    g.Uniform1i(g.GetUniformLocation(prog, "uExpPos"), expPos);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasWb"), hasWb);
    g.Uniform3f(g.GetUniformLocation(prog, "uWbMul"), wbR, wbG, wbB);

    g.Uniform4f(g.GetUniformLocation(prog, "uWeave"), wDx, wDy, wCos, wSin);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasWeave"), hasWeave);

    g.Uniform1f(g.GetUniformLocation(prog, "uDepthNear"), dNear);
    g.Uniform1f(g.GetUniformLocation(prog, "uDepthFar"), dFar);
    g.Uniform1f(g.GetUniformLocation(prog, "uHazeDensity"), density);
    g.Uniform1f(g.GetUniformLocation(prog, "uSceneScatter"), scatMix);
    g.Uniform3f(g.GetUniformLocation(prog, "uHazeColor"), p.hazeColor[0], p.hazeColor[1], p.hazeColor[2]);
    g.Uniform1f(g.GetUniformLocation(prog, "uContrastSoften"), std::max(0.0f, std::min(1.0f, p.contrastSoften)));
    g.Uniform1f(g.GetUniformLocation(prog, "uBgEvScale"), std::pow(2.0f, std::max(-4.0f, std::min(3.0f, p.bgExposureEV))));
    g.Uniform1f(g.GetUniformLocation(prog, "uFilmicRolloff"), std::max(0.0f, std::min(1.0f, p.filmicRolloff)));
    g.Uniform1f(g.GetUniformLocation(prog, "uMfPop"), mfPop);
    g.Uniform1f(g.GetUniformLocation(prog, "uSubDensity"), std::max(0.0f, std::min(1.0f, p.subtractiveDensity)));
    g.Uniform1f(g.GetUniformLocation(prog, "uLensSoft"), lensSoft);
    g.Uniform1f(g.GetUniformLocation(prog, "uLensVig"), std::max(0.0f, std::min(1.0f, p.lensVignette)));
    g.Uniform1f(g.GetUniformLocation(prog, "uPrintToe"), std::max(0.0f, std::min(1.0f, p.printToe)));
    g.Uniform1f(g.GetUniformLocation(prog, "uGrainAmt"), std::max(0.0f, std::min(0.08f, p.filmGrain)));
    g.Uniform1f(g.GetUniformLocation(prog, "uGrainSize"), std::max(0.0f, std::min(2.5f, p.grainSize)));
    g.Uniform1f(g.GetUniformLocation(prog, "uGrainChroma"), std::max(0.0f, std::min(1.0f, p.grainChroma)));
    g.Uniform1f(g.GetUniformLocation(prog, "uFlickerMul"), flickerMul);
    g.Uniform1f(g.GetUniformLocation(prog, "uMasterMix"), std::max(0.0f, std::min(1.0f, p.masterMix)));
    g.Uniform1i(g.GetUniformLocation(prog, "uFrameSeed"), p.frameSeed);

    st->drawTri();
    st->unbindDstTarget(dst, attachedWrap);
    return true;
}

bool KinemaGL::renderPaletteGL(const GlTexInfo& src, const GlTexInfo& dst,
                               const Lut3D& lut,
                               const PaletteParams& pp,
                               int viewMode,
                               const cv::Mat& rawPeopleTopDown32f,
                               float edgeSnap) {
    GlContextState* st = getCurrentCtxState();
    if (!st || src.texId == 0 || dst.width <= 0 || dst.height <= 0 || !lut.valid()) return false;

    GlStateGuard guard;
    GLuint src2D = st->prepareSrc2D(src);
    if (!src2D) return false;
    if (!st->uploadLut3D(lut)) return false;

    const int w = dst.width;
    const int h = dst.height;
    const bool hasPeople = !rawPeopleTopDown32f.empty();
    if (hasPeople) {
        if (!st->uploadMatte(rawPeopleTopDown32f)) return false;
        if (!st->runGpuGuidedFilter(src2D, w, h, edgeSnap)) return false;
    }

    bool attachedWrap = false;
    if (!st->bindDstTarget(dst, guard.drawFbo, attachedWrap)) return false;

    auto& g = glApi();
    GLuint prog = st->progPaletteFinal;
    g.UseProgram(prog);
    st->bindTex2D(0, src2D);
    st->bindTex3D(1, st->lut3DTex);
    if (hasPeople) {
        st->bindTex2D(2, st->matteTex);
        if (edgeSnap > 0.005f) st->bindTex2D(3, st->guideAB0.tex);
    }

    g.Uniform1i(g.GetUniformLocation(prog, "uSrc"), 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uLut3D"), 1);
    g.Uniform1i(g.GetUniformLocation(prog, "uPeopleTopDown"), 2);
    g.Uniform1i(g.GetUniformLocation(prog, "uGuideAB"), 3);

    g.Uniform2f(g.GetUniformLocation(prog, "uFullSize"), static_cast<float>(w), static_cast<float>(h));
    g.Uniform1f(g.GetUniformLocation(prog, "uLutSize"), static_cast<float>(lut.size));
    g.Uniform1i(g.GetUniformLocation(prog, "uViewMode"), viewMode);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasPeople"), hasPeople ? 1 : 0);
    g.Uniform1f(g.GetUniformLocation(prog, "uEdgeSnap"), std::max(0.0f, std::min(1.0f, edgeSnap)));

    g.Uniform1f(g.GetUniformLocation(prog, "uLumaStrength"), std::max(0.0f, std::min(1.0f, pp.lumaStrength)));
    g.Uniform1f(g.GetUniformLocation(prog, "uChromaStrength"), std::max(0.0f, std::min(1.0f, pp.chromaStrength)));
    g.Uniform1f(g.GetUniformLocation(prog, "uProtectPeople"), std::max(0.0f, std::min(1.0f, pp.protectPeople)));
    g.Uniform1f(g.GetUniformLocation(prog, "uMasterMix"), std::max(0.0f, std::min(1.0f, pp.masterMix)));

    g.Uniform1i(g.GetUniformLocation(prog, "uSkinActive"), pp.skin.isActive() ? 1 : 0);
    g.Uniform1f(g.GetUniformLocation(prog, "uSkinCorrect"), std::max(0.0f, std::min(1.0f, pp.skin.toneCorrect)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSkinWarmRosy"), std::max(-1.0f, std::min(1.0f, pp.skin.warmthRosy)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSkinRichness"), std::max(-1.0f, std::min(1.0f, pp.skin.richness)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSkinUniformity"), std::max(0.0f, std::min(1.0f, pp.skin.uniformity)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSkinLumaLift"), std::max(-0.5f, std::min(0.5f, pp.skin.lumaLift)));
    g.Uniform1i(g.GetUniformLocation(prog, "uSkinAiOnly"), pp.skin.aiPeopleOnly ? 1 : 0);

    st->drawTri();
    st->unbindDstTarget(dst, attachedWrap);
    return true;
}

bool KinemaGL::renderColorPunchGL(const GlTexInfo& src, const GlTexInfo& dst,
                                  const ColorPunchParams& cp,
                                  int viewMode) {
    GlContextState* st = getCurrentCtxState();
    if (!st || src.texId == 0 || dst.width <= 0 || dst.height <= 0) return false;

    const float mixAmt = std::max(0.0f, std::min(1.0f, cp.masterMix));
    if (mixAmt <= 0.001f) return renderPassThrough(src, dst);

    GlStateGuard guard;
    GLuint src2D = st->prepareSrc2D(src);
    if (!src2D) return false;

    const int w = dst.width;
    const int h = dst.height;
    const int inputSpace = static_cast<int>(cp.inputSpace);
    const float wetness = std::max(0.0f, std::min(1.0f, cp.wetness));
    const float grit    = std::max(0.0f, std::min(1.0f, cp.grit));
    const bool needSpatial = (wetness > 0.005f || grit > 0.005f);

    auto& g = glApi();
    if (needSpatial) {
        const float sc = std::min(0.5f, 960.0f / static_cast<float>(std::max(1, std::max(w, h))));
        const int fW = std::max(16, static_cast<int>(std::lround(w * sc)));
        const int fH = std::max(16, static_cast<int>(std::lround(h * sc)));
        const int mW = std::max(16, fW / 2);
        const int mH = std::max(16, fH / 2);
        if (!st->punchFine.ensure(fW, fH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->punchFineTmp.ensure(fW, fH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->punchMed.ensure(mW, mH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
            !st->punchMedTmp.ensure(mW, mH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) {
            return false;
        }

        // 1. Extract working luma at <=960px
        g.BindFramebuffer(GL_FRAMEBUFFER, st->punchFine.fbo);
        g.Viewport(0, 0, fW, fH);
        g.UseProgram(st->progPunchLuma);
        st->bindTex2D(0, src2D);
        g.Uniform1i(g.GetUniformLocation(st->progPunchLuma, "uSrc"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progPunchLuma, "uInputSpace"), inputSpace);
        st->drawTri();

        // 2. Downsample to <=480px for medium-scale Grit blur BEFORE blurring punchFine
        g.BindFramebuffer(GL_FRAMEBUFFER, st->punchMed.fbo);
        g.Viewport(0, 0, mW, mH);
        g.UseProgram(st->progBlit);
        st->bindTex2D(0, st->punchFine.tex);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uFlipY"), 0);
        st->drawTri();

        // 3. Fast separable GPU Gaussian blurs (~0.15 ms total vs ~400 ms CPU 231x231!)
        const float sigFine = std::max(1.0f, static_cast<float>(std::max(fW, fH)) * 0.0045f);
        const float sigMed  = std::max(2.2f, static_cast<float>(std::max(mW, mH)) * 0.020f);
        st->runGaussSep(st->punchFine, st->punchFineTmp, sigFine);
        st->runGaussSep(st->punchMed, st->punchMedTmp, sigMed);
    }

    bool attachedWrap = false;
    if (!st->bindDstTarget(dst, guard.drawFbo, attachedWrap)) return false;

    GLuint prog = st->progColorPunchFinal;
    g.UseProgram(prog);
    st->bindTex2D(0, src2D);
    if (needSpatial) {
        st->bindTex2D(1, st->punchFine.tex);
        st->bindTex2D(2, st->punchMed.tex);
    }
    g.Uniform1i(g.GetUniformLocation(prog, "uSrc"), 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uBlurFine"), 1);
    g.Uniform1i(g.GetUniformLocation(prog, "uBlurMed"), 2);
    g.Uniform2f(g.GetUniformLocation(prog, "uFullSize"), static_cast<float>(w), static_cast<float>(h));
    g.Uniform1i(g.GetUniformLocation(prog, "uInputSpace"), inputSpace);
    g.Uniform1i(g.GetUniformLocation(prog, "uNeedSpatial"), needSpatial ? 1 : 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uViewMode"), viewMode);
    g.Uniform1f(g.GetUniformLocation(prog, "uColorPunch"), std::max(0.0f, std::min(1.5f, cp.colorPunch)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSubDensity"), std::max(0.0f, std::min(1.0f, cp.subDensity)));
    g.Uniform1f(g.GetUniformLocation(prog, "uWetness"), wetness);
    g.Uniform1f(g.GetUniformLocation(prog, "uGrit"), grit);
    g.Uniform1f(g.GetUniformLocation(prog, "uSweetness"), std::max(-1.0f, std::min(1.0f, cp.sweetness)));
    g.Uniform1f(g.GetUniformLocation(prog, "uHiGuard"), std::max(0.0f, std::min(1.0f, cp.highlightGuard)));
    g.Uniform1f(g.GetUniformLocation(prog, "uProtectSkin"), std::max(0.0f, std::min(1.0f, cp.protectSkin)));
    g.Uniform1f(g.GetUniformLocation(prog, "uMasterMix"), mixAmt);

    st->drawTri();
    st->unbindDstTarget(dst, attachedWrap);
    return true;
}

bool KinemaGL::renderBeautyGL(const GlTexInfo& src, const GlTexInfo& dst,
                              const BeautyParams& bp,
                              int viewMode,
                              const cv::Mat& rawPeopleTopDown32f,
                              float edgeSnap,
                              const cv::Mat& rawFaceMaskTopDown32f) {
    GlContextState* st = getCurrentCtxState();
    if (!st || src.texId == 0 || dst.width <= 0 || dst.height <= 0) return false;
    if (viewMode != 2 && bp.isNoOp()) return renderPassThrough(src, dst);

    GlStateGuard guard;
    GLuint src2D = st->prepareSrc2D(src);
    if (!src2D) return false;

    const int w = dst.width;
    const int h = dst.height;
    auto& g = glApi();

    // 1. Optional AI People matte upload + GPU Fast Guided Filter (~0.2ms!)
    const bool hasPeople = (bp.aiPeopleOnly && !rawPeopleTopDown32f.empty());
    if (hasPeople) {
        if (!st->uploadMatte(rawPeopleTopDown32f)) return false;
        if (!st->runGpuGuidedFilter(src2D, w, h, edgeSnap)) return false;
    }
    const bool hasFaceMask = (!rawFaceMaskTopDown32f.empty() && rawFaceMaskTopDown32f.type() == CV_32FC3);
    if (hasFaceMask) {
        if (!st->uploadFaceMask(rawFaceMaskTopDown32f)) return false;
    }

    // 2. Compact 3-band Gaussian pyramid reusing bloomS1/S2/S3 FBOs (zero extra VRAM, ~0.18ms!)
    const float scF = std::min(0.5f, 960.0f / static_cast<float>(std::max(1, std::max(w, h))));
    const int fW = std::max(16, static_cast<int>(std::lround(w * scF)));
    const int fH = std::max(16, static_cast<int>(std::lround(h * scF)));
    const int mW = std::max(16, fW / 2);
    const int mH = std::max(16, fH / 2);
    const int bW = std::max(16, mW / 2);
    const int bH = std::max(16, mH / 2);

    if (!st->bloomS1.ensure(fW, fH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
        !st->bloomS1Tmp.ensure(fW, fH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
        !st->bloomS2.ensure(mW, mH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
        !st->bloomS2Tmp.ensure(mW, mH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
        !st->bloomS3.ensure(bW, bH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT) ||
        !st->bloomS3Tmp.ensure(bW, bH, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT)) {
        return false;
    }

    // Downsample chain BEFORE blurring so each scale gets clean area-averaged input
    auto blitDown = [&](GLuint inTex, GlFboTex& outFbo) {
        g.BindFramebuffer(GL_FRAMEBUFFER, outFbo.fbo);
        g.Viewport(0, 0, outFbo.w, outFbo.h);
        g.UseProgram(st->progBlit);
        st->bindTex2D(0, inTex);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uTex"), 0);
        g.Uniform1i(g.GetUniformLocation(st->progBlit, "uFlipY"), 0);
        st->drawTri();
    };
    blitDown(src2D, st->bloomS1);
    blitDown(st->bloomS1.tex, st->bloomS2);
    blitDown(st->bloomS2.tex, st->bloomS3);

    const float sigF = std::max(1.0f, static_cast<float>(std::max(fW, fH)) * 0.0020f);
    const float sigM = std::max(1.6f, static_cast<float>(std::max(mW, mH)) * 0.0075f);
    const float sigB = std::max(2.6f, static_cast<float>(std::max(bW, bH)) * 0.0220f);
    st->runGaussSep(st->bloomS1, st->bloomS1Tmp, sigF);
    st->runGaussSep(st->bloomS2, st->bloomS2Tmp, sigM);
    st->runGaussSep(st->bloomS3, st->bloomS3Tmp, sigB);

    bool attachedWrap = false;
    if (!st->bindDstTarget(dst, guard.drawFbo, attachedWrap)) return false;

    GLuint prog = st->progBeautyFinal;
    g.UseProgram(prog);
    st->bindTex2D(0, src2D);
    st->bindTex2D(1, st->bloomS1.tex);
    st->bindTex2D(2, st->bloomS2.tex);
    st->bindTex2D(3, st->bloomS3.tex);
    if (hasPeople) {
        st->bindTex2D(4, st->matteTex);
        if (edgeSnap > 0.005f) st->bindTex2D(5, st->guideAB0.tex);
    }
    if (hasFaceMask) {
        st->bindTex2D(6, st->faceMaskTex);
    }

    g.Uniform1i(g.GetUniformLocation(prog, "uSrc"), 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uBlurFine"), 1);
    g.Uniform1i(g.GetUniformLocation(prog, "uBlurMid"), 2);
    g.Uniform1i(g.GetUniformLocation(prog, "uBlurBroad"), 3);
    g.Uniform1i(g.GetUniformLocation(prog, "uPeopleTopDown"), 4);
    g.Uniform1i(g.GetUniformLocation(prog, "uGuideAB"), 5);
    g.Uniform1i(g.GetUniformLocation(prog, "uFaceMaskTopDown"), 6);

    g.Uniform2f(g.GetUniformLocation(prog, "uFullSize"), static_cast<float>(w), static_cast<float>(h));
    g.Uniform1i(g.GetUniformLocation(prog, "uViewMode"), viewMode);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasPeople"), hasPeople ? 1 : 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uAiPeopleOnly"), bp.aiPeopleOnly ? 1 : 0);
    g.Uniform1i(g.GetUniformLocation(prog, "uHasFaceMask"), hasFaceMask ? 1 : 0);
    g.Uniform1f(g.GetUniformLocation(prog, "uEdgeSnap"), std::max(0.0f, std::min(1.0f, edgeSnap)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSkinEven"), std::max(0.0f, std::min(1.0f, bp.skinEven)));
    g.Uniform1f(g.GetUniformLocation(prog, "uBlemishHeal"), std::max(0.0f, std::min(1.0f, bp.blemishHeal)));
    g.Uniform1f(g.GetUniformLocation(prog, "uUnderEye"), std::max(0.0f, std::min(1.0f, bp.underEye)));
    g.Uniform1f(g.GetUniformLocation(prog, "uToneEven"), std::max(0.0f, std::min(1.0f, bp.toneEven)));
    g.Uniform1f(g.GetUniformLocation(prog, "uPoreKeep"), std::max(0.0f, std::min(1.0f, bp.poreKeep)));
    g.Uniform1f(g.GetUniformLocation(prog, "uSoftGlow"), std::max(0.0f, std::min(1.0f, bp.softGlow)));
    g.Uniform1f(g.GetUniformLocation(prog, "uMasterMix"), std::max(0.0f, std::min(1.0f, bp.masterMix)));

    st->drawTri();
    st->unbindDstTarget(dst, attachedWrap);
    return true;
}

bool KinemaGL::hasHeadlessGpu() {
    auto& eng = eglOffload();
    std::lock_guard<std::mutex> lk(eng.apiMtx);
    return eng.ensureReadyLocked();
}

std::string KinemaGL::headlessGpuName() {
    auto& eng = eglOffload();
    std::lock_guard<std::mutex> lk(eng.apiMtx);
    if (!eng.ensureReadyLocked()) return "Unavailable";
    return eng.gpuName;
}

bool KinemaGL::renderLookCpuOffload(
    const uint8_t* srcData, int srcRowBytes,
    uint8_t* dstData, int dstRowBytes,
    PixelDepth depth, int w, int h, bool flipY,
    const CinematicHazeParams& p,
    int viewMode,
    float edgeSnap,
    int aiLongSide,
    const std::function<cv::Mat(const cv::Mat& smallRgb, const cv::Mat& smallLuma)>& fetchMatteCb,
    double* outUploadMs,
    double* outAiMs,
    double* outGpuMs,
    double* outReadbackMs) {
    if (!srcData || !dstData || w <= 0 || h <= 0 || depth == PixelDepth::Unknown) return false;

    auto& eng = eglOffload();
    if (!eng.ensureReadyLocked()) return false;

    EglOffloadEngine::SlotGuard slot(eng);
    const int sIdx = slot.idx;

    bool stage1Ok = false;
    double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
    cv::Mat smallRgb, smallLuma;
    GlTexInfo sInfo{0, GL_TEXTURE_2D, w, h}, dInfo{0, GL_TEXTURE_2D, w, h};

    // Stage 1 (Dedicated EGL Thread): Upload 4K + GPU Downsample (releases GPU lock before AI!)
    eng.runOnGpuThread([&]() {
        if (!eng.ensureSlotTextures(sIdx, w, h, depth)) return;
        const auto t0 = std::chrono::steady_clock::now();
        eng.uploadOfxToTex(eng.slots[sIdx].srcTex, srcData, srcRowBytes, depth, w, h, flipY);
        const auto t1 = std::chrono::steady_clock::now();
        upMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        sInfo.texId = eng.slots[sIdx].srcTex;
        dInfo.texId = eng.slots[sIdx].dstTex;
        if (aiLongSide > 0 && fetchMatteCb) {
            const auto ta0 = std::chrono::steady_clock::now();
            const float sc = std::min(1.0f, static_cast<float>(aiLongSide) / static_cast<float>(std::max(w, h)));
            const int aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
            const int aiH = std::max(32, static_cast<int>(std::lround(h * sc)));
            if (!readbackDownsampled(sInfo, aiW, aiH, smallRgb, smallLuma)) return;
            aiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        }
        stage1Ok = true;
    });
    if (!stage1Ok) return false;

    // Stage 2 (Caller Thread, GPU LOCK FREE!): Other Lightworks threads can run GPU concurrently!
    cv::Mat rawMatteTopDown;
    if (aiLongSide > 0 && fetchMatteCb) {
        const auto ta0 = std::chrono::steady_clock::now();
        rawMatteTopDown = fetchMatteCb(smallRgb, smallLuma);
        aiMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }

    // Stage 3 (Dedicated EGL Thread): Full GPU Render + Readback into dstData
    bool stage3Ok = false;
    eng.runOnGpuThread([&]() {
        const auto t2 = std::chrono::steady_clock::now();
        if (!renderLookGL(sInfo, dInfo, p, viewMode, rawMatteTopDown, edgeSnap)) return;
        const auto t3 = std::chrono::steady_clock::now();
        eng.readbackFboToOfx(eng.slots[sIdx].dstFbo, dstData, dstRowBytes, depth, w, h, flipY);
        const auto t4 = std::chrono::steady_clock::now();
        gpuMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
        rdMs  = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stage3Ok = true;
    });
    if (!stage3Ok) return false;

    if (viewMode != 1 && viewMode != 2 && p.filmDust > 0.001f && p.masterMix > 0.001f) {
        EglOffloadEngine::overlayFilmDustOfx(dstData, dstRowBytes, depth, w, h, flipY,
                                             p.filmDust * p.masterMix, p.frameSeed);
    }

    if (outUploadMs)   *outUploadMs   = upMs;
    if (outAiMs)       *outAiMs       = aiMs;
    if (outGpuMs)      *outGpuMs      = gpuMs;
    if (outReadbackMs) *outReadbackMs = rdMs;
    return true;
}

bool KinemaGL::renderPaletteCpuOffload(
    const uint8_t* srcData, int srcRowBytes,
    uint8_t* dstData, int dstRowBytes,
    PixelDepth depth, int w, int h, bool flipY,
    const Lut3D& lut,
    const PaletteParams& pp,
    int viewMode,
    float edgeSnap,
    int aiLongSide,
    const std::function<cv::Mat(const cv::Mat& smallRgb, const cv::Mat& smallLuma)>& fetchPeopleCb,
    double* outUploadMs,
    double* outAiMs,
    double* outGpuMs,
    double* outReadbackMs) {
    if (!srcData || !dstData || w <= 0 || h <= 0 || depth == PixelDepth::Unknown || !lut.valid()) return false;

    auto& eng = eglOffload();
    if (!eng.ensureReadyLocked()) return false;

    EglOffloadEngine::SlotGuard slot(eng);
    const int sIdx = slot.idx;

    bool stage1Ok = false;
    double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
    cv::Mat smallRgb, smallLuma;
    GlTexInfo sInfo{0, GL_TEXTURE_2D, w, h}, dInfo{0, GL_TEXTURE_2D, w, h};

    eng.runOnGpuThread([&]() {
        if (!eng.ensureSlotTextures(sIdx, w, h, depth)) return;
        const auto t0 = std::chrono::steady_clock::now();
        eng.uploadOfxToTex(eng.slots[sIdx].srcTex, srcData, srcRowBytes, depth, w, h, flipY);
        const auto t1 = std::chrono::steady_clock::now();
        upMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        sInfo.texId = eng.slots[sIdx].srcTex;
        dInfo.texId = eng.slots[sIdx].dstTex;
        if (aiLongSide > 0 && fetchPeopleCb) {
            const auto ta0 = std::chrono::steady_clock::now();
            const float sc = std::min(1.0f, static_cast<float>(aiLongSide) / static_cast<float>(std::max(w, h)));
            const int aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
            const int aiH = std::max(32, static_cast<int>(std::lround(h * sc)));
            if (!readbackDownsampled(sInfo, aiW, aiH, smallRgb, smallLuma)) return;
            aiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        }
        stage1Ok = true;
    });
    if (!stage1Ok) return false;

    cv::Mat rawPeopleTopDown;
    if (aiLongSide > 0 && fetchPeopleCb) {
        const auto ta0 = std::chrono::steady_clock::now();
        rawPeopleTopDown = fetchPeopleCb(smallRgb, smallLuma);
        aiMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }

    bool stage3Ok = false;
    eng.runOnGpuThread([&]() {
        const auto t2 = std::chrono::steady_clock::now();
        if (!renderPaletteGL(sInfo, dInfo, lut, pp, viewMode, rawPeopleTopDown, edgeSnap)) return;
        const auto t3 = std::chrono::steady_clock::now();
        eng.readbackFboToOfx(eng.slots[sIdx].dstFbo, dstData, dstRowBytes, depth, w, h, flipY);
        const auto t4 = std::chrono::steady_clock::now();
        gpuMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
        rdMs  = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stage3Ok = true;
    });
    if (!stage3Ok) return false;

    if (outUploadMs)   *outUploadMs   = upMs;
    if (outAiMs)       *outAiMs       = aiMs;
    if (outGpuMs)      *outGpuMs      = gpuMs;
    if (outReadbackMs) *outReadbackMs = rdMs;
    return true;
}

bool KinemaGL::renderColorPunchCpuOffload(
    const uint8_t* srcData, int srcRowBytes,
    uint8_t* dstData, int dstRowBytes,
    PixelDepth depth, int w, int h, bool flipY,
    const ColorPunchParams& cp,
    int viewMode,
    double* outUploadMs,
    double* outGpuMs,
    double* outReadbackMs) {
    if (!srcData || !dstData || w <= 0 || h <= 0 || depth == PixelDepth::Unknown) return false;

    auto& eng = eglOffload();
    if (!eng.ensureReadyLocked()) return false;

    EglOffloadEngine::SlotGuard slot(eng);
    const int sIdx = slot.idx;

    bool ok = false;
    double upMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
    eng.runOnGpuThread([&]() {
        if (!eng.ensureSlotTextures(sIdx, w, h, depth)) return;
        const auto t0 = std::chrono::steady_clock::now();
        eng.uploadOfxToTex(eng.slots[sIdx].srcTex, srcData, srcRowBytes, depth, w, h, flipY);
        const auto t1 = std::chrono::steady_clock::now();
        GlTexInfo sInfo{eng.slots[sIdx].srcTex, GL_TEXTURE_2D, w, h};
        GlTexInfo dInfo{eng.slots[sIdx].dstTex, GL_TEXTURE_2D, w, h};
        if (!renderColorPunchGL(sInfo, dInfo, cp, viewMode)) return;
        const auto t2 = std::chrono::steady_clock::now();
        eng.readbackFboToOfx(eng.slots[sIdx].dstFbo, dstData, dstRowBytes, depth, w, h, flipY);
        const auto t3 = std::chrono::steady_clock::now();
        upMs  = std::chrono::duration<double, std::milli>(t1 - t0).count();
        gpuMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
        rdMs  = std::chrono::duration<double, std::milli>(t3 - t2).count();
        ok = true;
    });
    if (!ok) return false;

    if (outUploadMs)   *outUploadMs   = upMs;
    if (outGpuMs)      *outGpuMs      = gpuMs;
    if (outReadbackMs) *outReadbackMs = rdMs;
    return true;
}

bool KinemaGL::renderBeautyCpuOffload(
    const uint8_t* srcData, int srcRowBytes,
    uint8_t* dstData, int dstRowBytes,
    PixelDepth depth, int w, int h, bool flipY,
    const BeautyParams& bp,
    int viewMode,
    float edgeSnap,
    int aiLongSide,
    const std::function<void(const cv::Mat& smallRgb, const cv::Mat& smallLuma,
                             cv::Mat& outPeopleMatte, cv::Mat& outFaceMask)>& fetchAiCb,
    double* outUploadMs,
    double* outAiMs,
    double* outGpuMs,
    double* outReadbackMs) {
    if (!srcData || !dstData || w <= 0 || h <= 0 || depth == PixelDepth::Unknown) return false;

    auto& eng = eglOffload();
    if (!eng.ensureReadyLocked()) return false;

    EglOffloadEngine::SlotGuard slot(eng);
    const int sIdx = slot.idx;

    bool stage1Ok = false;
    double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
    cv::Mat smallRgb, smallLuma;
    GlTexInfo sInfo{0, GL_TEXTURE_2D, w, h}, dInfo{0, GL_TEXTURE_2D, w, h};

    eng.runOnGpuThread([&]() {
        if (!eng.ensureSlotTextures(sIdx, w, h, depth)) return;
        const auto t0 = std::chrono::steady_clock::now();
        eng.uploadOfxToTex(eng.slots[sIdx].srcTex, srcData, srcRowBytes, depth, w, h, flipY);
        const auto t1 = std::chrono::steady_clock::now();
        upMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        sInfo.texId = eng.slots[sIdx].srcTex;
        dInfo.texId = eng.slots[sIdx].dstTex;
        if (aiLongSide > 0 && fetchAiCb) {
            const auto ta0 = std::chrono::steady_clock::now();
            const float sc = std::min(1.0f, static_cast<float>(aiLongSide) / static_cast<float>(std::max(w, h)));
            const int aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
            const int aiH = std::max(32, static_cast<int>(std::lround(h * sc)));
            if (!readbackDownsampled(sInfo, aiW, aiH, smallRgb, smallLuma)) return;
            aiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        }
        stage1Ok = true;
    });
    if (!stage1Ok) return false;

    cv::Mat rawPeopleTopDown, rawFaceMaskTopDown;
    if (aiLongSide > 0 && fetchAiCb) {
        const auto ta0 = std::chrono::steady_clock::now();
        fetchAiCb(smallRgb, smallLuma, rawPeopleTopDown, rawFaceMaskTopDown);
        aiMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }

    bool stage3Ok = false;
    eng.runOnGpuThread([&]() {
        const auto t2 = std::chrono::steady_clock::now();
        if (!renderBeautyGL(sInfo, dInfo, bp, viewMode, rawPeopleTopDown, edgeSnap, rawFaceMaskTopDown)) return;
        const auto t3 = std::chrono::steady_clock::now();
        eng.readbackFboToOfx(eng.slots[sIdx].dstFbo, dstData, dstRowBytes, depth, w, h, flipY);
        const auto t4 = std::chrono::steady_clock::now();
        gpuMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
        rdMs  = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stage3Ok = true;
    });
    if (!stage3Ok) return false;

    if (outUploadMs)   *outUploadMs   = upMs;
    if (outAiMs)       *outAiMs       = aiMs;
    if (outGpuMs)      *outGpuMs      = gpuMs;
    if (outReadbackMs) *outReadbackMs = rdMs;
    return true;
}

bool KinemaGL::renderStudioCpuOffload(
    const uint8_t* srcData, int srcRowBytes,
    uint8_t* dstData, int dstRowBytes,
    PixelDepth depth, int w, int h, bool flipY,
    bool enableLook, const CinematicHazeParams& lookP, float lookEdgeSnap,
    bool enablePunch, const ColorPunchParams& punchP,
    bool enablePalette, const Lut3D& lut, const PaletteParams& palP, float palEdgeSnap,
    int viewMode,
    int aiLongSide,
    const std::function<void(const cv::Mat& smallRgb, const cv::Mat& smallLuma,
                             cv::Mat& outLookMatte, cv::Mat& outPeopleMatte,
                             cv::Mat& outFaceMask)>& fetchAiCb,
    double* outUploadMs,
    double* outAiMs,
    double* outGpuMs,
    double* outReadbackMs,
    bool enableBeauty,
    const BeautyParams* beautyP) {
    if (!srcData || !dstData || w <= 0 || h <= 0 || depth == PixelDepth::Unknown) return false;

    auto& eng = eglOffload();
    if (!eng.ensureReadyLocked()) return false;

    EglOffloadEngine::SlotGuard slot(eng);
    const int sIdx = slot.idx;

    bool stage1Ok = false;
    double upMs = 0.0, aiMs = 0.0, gpuMs = 0.0, rdMs = 0.0;
    cv::Mat smallRgb, smallLuma;
    GlTexInfo sInfo{0, GL_TEXTURE_2D, w, h}, dInfo{0, GL_TEXTURE_2D, w, h};

    eng.runOnGpuThread([&]() {
        if (!eng.ensureSlotTextures(sIdx, w, h, depth)) return;
        const auto t0 = std::chrono::steady_clock::now();
        eng.uploadOfxToTex(eng.slots[sIdx].srcTex, srcData, srcRowBytes, depth, w, h, flipY);
        const auto t1 = std::chrono::steady_clock::now();
        upMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        sInfo.texId = eng.slots[sIdx].srcTex;
        dInfo.texId = eng.slots[sIdx].dstTex;
        if (aiLongSide > 0 && fetchAiCb) {
            const auto ta0 = std::chrono::steady_clock::now();
            const float sc = std::min(1.0f, static_cast<float>(aiLongSide) / static_cast<float>(std::max(w, h)));
            const int aiW = std::max(32, static_cast<int>(std::lround(w * sc)));
            const int aiH = std::max(32, static_cast<int>(std::lround(h * sc)));
            if (!readbackDownsampled(sInfo, aiW, aiH, smallRgb, smallLuma)) return;
            aiMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        }
        stage1Ok = true;
    });
    if (!stage1Ok) return false;

    cv::Mat lookMatte, peopleMatte, faceMask;
    if (aiLongSide > 0 && fetchAiCb) {
        const auto ta0 = std::chrono::steady_clock::now();
        fetchAiCb(smallRgb, smallLuma, lookMatte, peopleMatte, faceMask);
        aiMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }

    const bool runBeauty = enableBeauty && beautyP && !beautyP->isNoOp() && (viewMode == 0 || viewMode == 1);
    const bool punchNoOp = (!enablePunch) || (punchP.masterMix <= 0.001f) ||
                           (punchP.colorPunch <= 0.001f && punchP.subDensity <= 0.001f && punchP.wetness <= 0.001f &&
                            punchP.grit <= 0.001f && std::fabs(punchP.sweetness) <= 0.001f && punchP.highlightGuard <= 0.001f);
    const bool runLook = enableLook && (viewMode == 2 || viewMode == 3 || !isCinematicHazeNoOp(lookP));
    const bool runPunch = !punchNoOp && (viewMode == 0 || viewMode == 1);
    const bool runPal = enablePalette && lut.valid() &&
                        ((viewMode == 4) || ((viewMode == 0 || viewMode == 1) && palP.masterMix > 0.001f));

    bool stage3Ok = false;
    eng.runOnGpuThread([&]() {
        const auto t2 = std::chrono::steady_clock::now();
        // Diagnostic view modes: Depth (2), Bloom/Halation (3), Skin Mask (4), Beauty Retouch Mask (5)
        if (viewMode == 2 || viewMode == 3) {
            int lookVm = (viewMode == 2) ? 1 : 2;
            if (!renderLookGL(sInfo, dInfo, lookP, lookVm, lookMatte, lookEdgeSnap)) return;
        } else if (viewMode == 4) {
            Lut3D useLut = lut.valid() ? lut : buildIdentityLut(17);
            if (!renderPaletteGL(sInfo, dInfo, useLut, palP, 4, peopleMatte, palEdgeSnap)) return;
        } else if (viewMode == 5) {
            BeautyParams bpVis = beautyP ? *beautyP : BeautyParams();
            if (!renderBeautyGL(sInfo, dInfo, bpVis, 2, peopleMatte, palEdgeSnap, faceMask)) return;
        } else {
            const int activeCount = (runBeauty ? 1 : 0) + (runLook ? 1 : 0) + (runPunch ? 1 : 0) + (runPal ? 1 : 0);
            if (activeCount == 0) {
                if (!renderPassThrough(sInfo, dInfo)) return;
            } else {
                if (activeCount > 1) eng.ensureStudioMidTextures(w, h, depth);
                GlTexInfo cur = sInfo;
                int remaining = activeCount;
                bool useMidA = true;
                auto nextDst = [&]() -> GlTexInfo {
                    --remaining;
                    if (remaining == 0) return dInfo;
                    GLuint t = useMidA ? eng.midTexA : eng.midTexB;
                    useMidA = !useMidA;
                    return GlTexInfo{t, GL_TEXTURE_2D, w, h};
                };

                // Hollywood DI Order: 0. Beauty (clean raw skin!) -> 1. Look (Optics/Grain) -> 2. Punch -> 3. Palette
                if (runBeauty) {
                    GlTexInfo nxt = nextDst();
                    if (!renderBeautyGL(cur, nxt, *beautyP, 0, peopleMatte, palEdgeSnap, faceMask)) return;
                    cur = nxt;
                }
                if (runLook) {
                    GlTexInfo nxt = nextDst();
                    if (!renderLookGL(cur, nxt, lookP, 0, lookMatte, lookEdgeSnap)) return;
                    cur = nxt;
                }
                if (runPunch) {
                    GlTexInfo nxt = nextDst();
                    if (!renderColorPunchGL(cur, nxt, punchP, 0)) return;
                    cur = nxt;
                }
                if (runPal) {
                    GlTexInfo nxt = nextDst();
                    if (!renderPaletteGL(cur, nxt, lut, palP, 0, peopleMatte, palEdgeSnap)) return;
                    cur = nxt;
                }
            }
        }
        const auto t3 = std::chrono::steady_clock::now();
        eng.readbackFboToOfx(eng.slots[sIdx].dstFbo, dstData, dstRowBytes, depth, w, h, flipY);
        const auto t4 = std::chrono::steady_clock::now();
        gpuMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
        rdMs  = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stage3Ok = true;
    });
    if (!stage3Ok) return false;

    // Optional Split Before/After overlay on CPU (~0.5 ms memcpy of left half) so all 3 stages split cleanly!
    if (viewMode == 1) {
        const int pxBytes = (depth == PixelDepth::Float32) ? 16 : (depth == PixelDepth::Short16 ? 8 : 4);
        const int midX = w / 2;
        const size_t halfBytes = static_cast<size_t>(midX) * static_cast<size_t>(pxBytes);
        for (int y = 0; y < h; ++y) {
            const uint8_t* sr = srcData + static_cast<ptrdiff_t>(y) * static_cast<ptrdiff_t>(srcRowBytes);
            uint8_t* dr       = dstData + static_cast<ptrdiff_t>(y) * static_cast<ptrdiff_t>(dstRowBytes);
            std::memcpy(dr, sr, halfBytes);
            if (midX < w) {
                if (depth == PixelDepth::Float32) {
                    float* f = reinterpret_cast<float*>(dr) + midX * 4;
                    f[0] = 0.95f; f[1] = 0.95f; f[2] = 0.95f;
                } else if (depth == PixelDepth::Short16) {
                    uint16_t* s = reinterpret_cast<uint16_t*>(dr) + midX * 4;
                    s[0] = 62258; s[1] = 62258; s[2] = 62258;
                } else {
                    uint8_t* b = dr + midX * 4;
                    b[0] = 242; b[1] = 242; b[2] = 242;
                }
            }
        }
    }

    if (runLook && (viewMode == 0 || viewMode == 1) && lookP.filmDust > 0.001f && lookP.masterMix > 0.001f) {
        EglOffloadEngine::overlayFilmDustOfx(dstData, dstRowBytes, depth, w, h, flipY,
                                             lookP.filmDust * lookP.masterMix, lookP.frameSeed);
    }

    if (outUploadMs)   *outUploadMs   = upMs;
    if (outAiMs)       *outAiMs       = aiMs;
    if (outGpuMs)      *outGpuMs      = gpuMs;
    if (outReadbackMs) *outReadbackMs = rdMs;
    return true;
}

} // namespace kinema
