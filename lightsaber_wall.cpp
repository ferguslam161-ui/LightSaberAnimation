// lightsaber_wall.cpp  (v9.10 graphics polish + lighting/shadow + image_5d46c2.jpg surface & 3D metal relief)
// Hyper-Realistic 120 FPS 3D Lightsaber Blast-Door Cut Animation (Silent / Visual-Only)
// Raylib 5.x | C++20 | OpenGL 3.3 (#version 330)
//
// Controls:
//   [SPACE]   Pause / Resume            [.]      Step one frame (while paused)
//   [R]       Replay                    [LEFT/RIGHT] Seek -/+ 0.5 s (SHIFT = 2 s)
//   [C]       Cycle camera              [-] [=]  Slow-mo / speed up (0.1x .. 2x)
//   [H]       Toggle HUD                [Q]      Cycle quality (Low / Medium / High)
//   [A]       Toggle auto resolution    [UP/DOWN] Manual render scale
//   [F11]     Borderless fullscreen     [F12]    Screenshot (built into raylib)
//   Click / drag the timeline bar at the bottom to scrub.
//
// Compile (Windows w64devkit / MinGW):
//   g++ -std=c++20 -O3 lightsaber_wall.cpp -o lightsaber_wall.exe -lraylib -lopengl32 -lgdi32 -lwinmm
// Compile (Linux):
//   g++ -std=c++20 -O3 lightsaber_wall.cpp -o lightsaber_wall -lraylib -lGL -lm -lpthread -ldl -lrt -lX11

#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <random>
#include <vector>

namespace Config {
    constexpr int   WINDOW_W        = 1280;
    constexpr int   WINDOW_H        = 720;
    constexpr float DURATION        = 9.5f;
    constexpr int   TARGET_FPS      = 120;
    constexpr float SIM_HZ          = 240.0f;

    constexpr float T_PLUNGE_END    = 0.60f;
    constexpr float T_CUT_START     = 0.60f;
    constexpr float T_CUT_END       = 4.80f;
    constexpr float T_RETRACT_END   = 5.45f;
    constexpr float T_SLAB_DETACH   = 5.55f;
    constexpr float T_CREAK_END     = 5.80f;
    constexpr float T_SLAB_IMPACT   = 6.70f;

    constexpr float HOLE_HALF       = 0.85f;
    constexpr float DOOR_HALF_THICK = 0.095f;
    constexpr float FLOOR_Y         = -1.32f;
    constexpr float SLAB_KICK_Z     = 0.62f;

    constexpr float BLOOM_THRESHOLD = 0.88f;
    constexpr float BLOOM_INTENSITY = 0.76f;
    constexpr float BASE_EXPOSURE   = 1.02f;
    constexpr float VIGNETTE_POWER  = 0.34f;
    constexpr float CHROMA_ABERR    = 0.0012f;

    // --- Graphics & PBR tuning ---
    constexpr float SUN_INTENSITY    = 4.1f;
    constexpr float ENV_INTENSITY    = 0.88f;
    constexpr float AO_STRENGTH      = 1.24f;
    constexpr float SHADOW_SOFTNESS  = 1.18f;
    constexpr float MICRO_DETAIL     = 0.98f;
    constexpr float SUN_GLARE_POWER  = 340.0f;
    constexpr float SUN_GLARE_GAIN   = 7.5f;
    constexpr float FLOOR_BOUNCE     = 0.25f;
    constexpr float GRAIN_AMOUNT     = 0.014f;
    constexpr float GRAIN_LUMA_BIAS  = 0.65f;

    constexpr size_t MAX_SPARKS     = 1400;
    constexpr size_t MAX_DRIPS      = 120;
    constexpr size_t MAX_EMBERS     = 240;
    constexpr size_t MAX_SMOKE      = 220;
    constexpr size_t MAX_DUST       = 180;
}

// ============================================================================
// MAIN HDR PBR SCENE SHADER (GLSL 330)
// ============================================================================
static const char* SCENE_FS = R"glsl(
#version 330

in vec2 fragTexCoord;
out vec4 finalColor;

uniform sampler2D u_texSurface;

uniform vec2  u_resolution;
uniform float u_time;
uniform vec3  u_ro;
uniform vec3  u_forward;
uniform vec3  u_right;
uniform vec3  u_up;
uniform vec3  u_tip;
uniform vec3  u_hilt;
uniform vec3  u_prevTip;
uniform vec3  u_prevHilt;
uniform vec3  u_cutPoint;
uniform float u_progress;
uniform float u_saberAlpha;
uniform float u_slabActive;
uniform float u_slabFall;
uniform float u_impactPulse;
uniform vec3  u_slabPos;
uniform float u_slabAngle;
uniform float u_exposure;
uniform float u_trailAmt;
uniform float u_quality;     // 0 = low, 1 = medium, 2 = high
uniform float u_reveal;      // unified reveal ramp from slab.fall

uniform vec3  u_sunDir;
uniform vec3  u_sunColor;
uniform float u_sunIntensity;
uniform float u_envIntensity;
uniform float u_aoStrength;
uniform float u_shadowSoftness;
uniform float u_microDetail;
uniform float u_sunGlarePower;
uniform float u_sunGlareGain;
uniform float u_floorBounce;

const float PI         = 3.14159265359;
const float HALF       = 0.85;
const float HALF_THICK = 0.095;
const float FLOOR_Y    = -1.32;

const vec3 KEY_LIGHT_DIR  = vec3(0.32, 0.28, 0.90);
const vec3 SUN_DIR        = vec3(0.24, 0.22, -1.0);

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float noise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2(vec2 p) {
    float v = 0.0, a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    int oct = (u_quality < 0.5) ? 3 : 4;
    for (int i = 0; i < 4; ++i) {
        if (i >= oct) break;
        v += a * noise2D(p);
        p = rot * p * 2.03 + vec2(11.3, 7.1);
        a *= 0.5;
    }
    return v;
}

float fbmClouds(vec2 p) {
    float v = 0.0, a = 0.5;
    int oct = (u_quality < 0.5) ? 3 : 5;
    for (int i = 0; i < 5; ++i) {
        if (i >= oct) break;
        v += a * noise2D(p);
        p *= 2.07;
        a *= 0.5;
    }
    return v;
}

float texLuma(vec2 uv) {
    vec3 c = texture(u_texSurface, vec2(uv.x, 1.0 - uv.y)).rgb;
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void sampleImageSurface(vec2 uv, out float macroVal, out float fineVal, out vec2 texGrad) {
    vec2 uvMacro = uv * 0.62;
    vec2 uvFine  = uv * 1.85 + vec2(0.37, 0.19);

    macroVal = texLuma(uvMacro);
    fineVal  = texLuma(uvFine);

    float h = 0.004;
    float fx = texLuma(uvFine + vec2(h, 0.0)) - fineVal;
    float fy = texLuma(uvFine + vec2(0.0, h)) - fineVal;
    float mx = texLuma(uvMacro + vec2(h, 0.0)) - macroVal;
    float my = texLuma(uvMacro + vec2(0.0, h)) - macroVal;

    texGrad = (vec2(fx, fy) * 1.85 * 14.0 + vec2(mx, my) * 0.62 * 6.0) / h;
}

float brushedStreak(vec2 uv) {
    float s1 = noise2D(vec2(uv.x * 3.5,  uv.y * 120.0));
    float s2 = noise2D(vec2(uv.x * 9.0,  uv.y * 250.0 + 5.7));
    float s3 = noise2D(vec2(uv.x * 45.0, uv.y * 60.0  + 2.3));
    return (s1 * 0.52 + s2 * 0.34 + s3 * 0.14) - 0.5;
}

float fineGrain(vec2 uv) {
    float g1 = noise2D(uv * 160.0 + vec2(3.1, 8.4));
    float g2 = noise2D(uv * 320.0 + vec2(12.7, 2.9));
    return (g1 * 0.62 + g2 * 0.38) - 0.5;
}

void bolt3D(vec2 cellLocal, float cellW, float cellH, out float relief, out vec2 boltGrad) {
    relief = 0.0;
    boltGrad = vec2(0.0);

    float edgeDistX = min(abs(cellLocal.x - cellW * 0.5), abs(cellLocal.x + cellW * 0.5));
    float edgeDistY = min(abs(cellLocal.y - cellH * 0.5), abs(cellLocal.y + cellH * 0.5));
    if (min(edgeDistX, edgeDistY) > 0.055) return;

    float stepDist = 0.22;
    float gx = abs(mod(cellLocal.x + cellW * 0.5, stepDist) - stepDist * 0.5) - stepDist * 0.5;
    float gy = abs(mod(cellLocal.y + cellH * 0.5, stepDist) - stepDist * 0.5) - stepDist * 0.5;

    vec2 bestDelta = vec2(999.0);
    float bestD = 999.0;

    if (edgeDistY < 0.055) {
        vec2 dVec = vec2(gx, cellLocal.y - sign(cellLocal.y) * (cellH * 0.5 - 0.024));
        float d = length(dVec);
        if (d < bestD) { bestD = d; bestDelta = dVec; }
    }
    if (edgeDistX < 0.055) {
        vec2 dVec = vec2(cellLocal.x - sign(cellLocal.x) * (cellW * 0.5 - 0.024), gy);
        float d = length(dVec);
        if (d < bestD) { bestD = d; bestDelta = dVec; }
    }

    if (bestD < 0.022) {
        float recess = (1.0 - smoothstep(0.011, 0.020, bestD)) * smoothstep(0.008, 0.013, bestD);
        float crown  = 1.0 - smoothstep(0.004, 0.0125, bestD);
        relief = crown * 1.15 - recess * 0.85;

        vec2 dir = (bestD > 1e-5) ? (bestDelta / bestD) : vec2(0.0);
        float crownSlope  = -exp(-pow((bestD - 0.008) / 0.0045, 2.0)) * 30.0;
        float recessSlope =  exp(-pow((bestD - 0.015) / 0.0045, 2.0)) * 24.0;
        boltGrad = dir * (crownSlope + recessSlope);
    }
}

void metalGrooves3D(vec2 cellLocal, float cellW, float cellH, bool isDoor,
                    out float grooveDepth, out float ridgeBoost, out vec2 grooveGrad) {
    grooveDepth = 0.0;
    ridgeBoost  = 0.0;
    grooveGrad  = vec2(0.0);

    float subH = cellH * 0.5;
    float subV = cellW * 0.5;
    float dySub = abs(abs(cellLocal.y) - subH * 0.5);
    float dxSub = abs(abs(cellLocal.x) - subV * 0.5);

    float gH = 1.0 - smoothstep(0.0025, 0.0085, dySub);
    float gV = 1.0 - smoothstep(0.0025, 0.0085, dxSub);
    float lipH = (1.0 - smoothstep(0.0085, 0.019, dySub)) * (1.0 - gH);
    float lipV = (1.0 - smoothstep(0.0085, 0.019, dxSub)) * (1.0 - gV);

    float twin = 0.0;
    float twinGradY = 0.0;
    if (isDoor) {
        float dTwinY = abs(mod(cellLocal.y + cellH * 0.5, 0.14) - 0.07);
        twin = (1.0 - smoothstep(0.0012, 0.0045, dTwinY)) * 0.55;
        twinGradY = -sign(mod(cellLocal.y + cellH * 0.5, 0.14) - 0.07) * (1.0 - smoothstep(0.002, 0.007, dTwinY)) * 13.0;
    }

    grooveDepth = clamp(max(max(gH, gV), twin), 0.0, 1.0);
    ridgeBoost  = clamp(max(lipH, lipV), 0.0, 1.0);

    float sy = (abs(cellLocal.y) > subH * 0.5) ? sign(abs(cellLocal.y) - subH * 0.5) * sign(cellLocal.y) : sign(cellLocal.y);
    float sx = (abs(cellLocal.x) > subV * 0.5) ? sign(abs(cellLocal.x) - subV * 0.5) * sign(cellLocal.x) : sign(cellLocal.x);

    float gradX = -sx * (gV * 26.0 - lipV * 11.0);
    float gradY = -sy * (gH * 26.0 - lipH * 11.0) + twinGradY;
    grooveGrad = vec2(gradX, gradY);
}

float treadPlate(vec2 xz, out vec2 grad) {
    vec2 cell = xz * 26.0;
    vec2 g = floor(cell);
    vec2 f = fract(cell) - 0.5;
    float diag = ((int(mod(g.x + g.y, 2.0)) == 0) ? 1.0 : -1.0);
    vec2 q = mat2(0.7071, -0.7071 * diag, 0.7071 * diag, 0.7071) * f;

    float bar = (1.0 - smoothstep(0.08, 0.24, abs(q.y)))
              * (1.0 - smoothstep(0.28, 0.45, abs(q.x)));
    float e = 0.04;
    float bx = (1.0 - smoothstep(0.08, 0.24, abs(q.y)))
             * (1.0 - smoothstep(0.28, 0.45, abs(q.x + e))) - bar;
    float by = (1.0 - smoothstep(0.08, 0.24, abs(q.y + e)))
             * (1.0 - smoothstep(0.28, 0.45, abs(q.x))) - bar;
    grad = vec2(bx, by) * 2.5;
    return bar;
}

vec3 blackbody(float T) {
    if (T < 450.0) return vec3(0.0);
    float t = T / 1000.0;
    float r = clamp(1.0 - exp(-(t - 0.42) * 1.65), 0.0, 1.0);
    float g = clamp(pow(max(0.0, (t - 0.74) / 2.30), 1.45), 0.0, 1.0);
    float b = clamp(pow(max(0.0, (t - 1.58) / 2.55), 2.00), 0.0, 1.0);
    float intensity = pow(t / 2.0, 3.6) * 6.0;
    return vec3(r, g, b) * intensity;
}

vec3 temperTint(float d) {
    vec3 straw  = vec3(0.95, 0.74, 0.30);
    vec3 bronze = vec3(0.78, 0.38, 0.18);
    vec3 violet = vec3(0.50, 0.24, 0.68);
    vec3 blueOx = vec3(0.20, 0.36, 0.68);
    if (d < 0.050) return mix(straw, bronze, d / 0.050);
    if (d < 0.105) return mix(bronze, violet, (d - 0.050) / 0.055);
    return mix(violet, blueOx, clamp((d - 0.105) / 0.075, 0.0, 1.0));
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = max(dot(N, H), 0.0);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float distributionGGXAniso(vec3 N, vec3 H, vec3 T, vec3 B, float ax, float ay) {
    float ndh = max(dot(N, H), 0.0);
    float tdh = dot(T, H);
    float bdh = dot(B, H);
    vec3 v = vec3(ay * tdh, ax * bdh, ax * ay * ndh);
    float v2 = dot(v, v);
    float w2 = ax * ay / max(v2, 1e-6);
    return (ax * ay) * w2 * w2 / PI;
}

float geometrySchlickGGX(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / max(ndv * (1.0 - k) + k, 1e-6);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 energyCompensation(vec3 F0, float roughness, float ndv) {
    float r = 1.0 - roughness;
    float r2 = r * r;
    float r4 = r2 * r2;
    return F0 + (max(vec3(r), F0) - F0) * r4 * (1.0 - ndv * 0.5);
}

// Clearcoat sheen layer for crisp rim & bevel highlights over metallic surfaces
vec3 evalClearcoat(vec3 N, vec3 V, vec3 L, float clearcoat, float coatRough, vec3 radiance) {
    if (clearcoat <= 0.001) return vec3(0.0);
    vec3 H = normalize(V + L);
    float NDF = distributionGGX(N, H, coatRough);
    float G   = geometrySmith(N, V, L, coatRough);
    vec3  F   = fresnelSchlick(max(dot(H, V), 0.0), vec3(0.04));
    return (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001)
         * radiance * max(dot(N, L), 0.0) * clearcoat * 0.45;
}

vec3 evalPBR(vec3 N, vec3 V, vec3 L, vec3 albedo, float metallic, float roughness, vec3 radiance) {
    vec3 H = normalize(V + L);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float NDF = distributionGGX(N, H, roughness);
    float G   = geometrySmith(N, V, L, roughness);
    vec3  F   = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001);
    vec3 kD   = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * max(dot(N, L), 0.0);
}

vec3 evalPBRAniso(vec3 N, vec3 V, vec3 L, vec3 T, vec3 B,
                  vec3 albedo, float metallic, float roughness,
                  float aniso, float clearcoat, vec3 radiance) {
    vec3 H = normalize(V + L);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float a = roughness * roughness;
    float ax = max(a * (1.0 + aniso), 0.006);
    float ay = max(a * (1.0 - aniso), 0.006);
    float NDF = distributionGGXAniso(N, H, T, B, ax, ay);
    float G   = geometrySmith(N, V, L, roughness);
    vec3  F   = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001);
    vec3 kD   = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 comp = energyCompensation(F0, roughness, max(dot(N, V), 0.0));
    vec3 base = (kD * albedo / PI + spec * (comp / max(F0, vec3(1e-4)))) * radiance * max(dot(N, L), 0.0);
    return base + evalClearcoat(N, V, L, clearcoat, 0.14, radiance);
}

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdRoundBox(vec3 p, vec3 b, float r) {
    vec3 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float sdCylinder(vec3 p, vec3 a, vec3 b, float r) {
    vec3 ba = b - a, pa = p - a;
    float baba = dot(ba, ba);
    float paba = dot(pa, ba);
    float x = length(pa * baba - ba * paba) - r * baba;
    float y = abs(paba - baba * 0.5) - baba * 0.5;
    float d = (max(x, y) < 0.0) ? -min(x * x, y * y * baba)
                                : (((x > 0.0) ? x * x : 0.0) + ((y > 0.0) ? y * y * baba : 0.0));
    return sign(d) * sqrt(abs(d)) / baba;
}

bool hitSphere(vec3 ro, vec3 rd, vec3 center, float radius) {
    vec3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    return (b * b - c) >= 0.0;
}

float distToSeg(vec3 p, vec3 a, vec3 b, out float outT) {
    vec3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    outT = h;
    return length(pa - ba * h);
}

float distToSeg2D(vec2 p, vec2 a, vec2 b, out float outT) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    outT = h;
    return length(pa - ba * h);
}

void querySquareKerf(vec2 hp, out float minD, out float age) {
    minD = 1e9;
    age  = 1e9;
    if (u_time < 0.52) return;

    float sTotal = clamp(u_progress, 0.0, 1.0) * 4.0;
    vec2 corners[5] = vec2[5](
        vec2(-HALF,  HALF),
        vec2( HALF,  HALF),
        vec2( HALF, -HALF),
        vec2(-HALF, -HALF),
        vec2(-HALF,  HALF)
    );

    for (int i = 0; i < 4; ++i) {
        if (sTotal <= float(i)) break;
        float segFrac = clamp(sTotal - float(i), 0.0, 1.0);
        vec2 a = corners[i];
        vec2 b = mix(corners[i], corners[i + 1], segFrac);

        float t = 0.0;
        float d = distToSeg2D(hp, a, b, t);
        if (d < minD) {
            minD = d;
            float uHit = (float(i) + t * segFrac) / 4.0;
            float frac = (u_progress > 1e-5) ? (1.0 - uHit / u_progress) : 0.0;
            age = frac * max(0.0, min(u_time, 4.80) - 0.60);
            if (u_time > 4.80) age += (u_time - 4.80);
        }
    }
}

float birdMask(vec2 p, vec2 center, float size, float flapPhase) {
    vec2 q = (p - center) / size;
    if (abs(q.x) > 1.8 || abs(q.y) > 1.4) return 0.0;
    float wingY = abs(q.x) * sin(flapPhase) * 0.55 + abs(q.x) * 0.12 - q.x * q.x * 0.28;
    float body = 1.0 - smoothstep(0.04, 0.20, length(q * vec2(1.0, 1.8)));
    float wing = (1.0 - smoothstep(0.03, 0.14, abs(q.y - wingY)))
               * (1.0 - smoothstep(0.05, 1.35, abs(q.x)));
    return clamp(max(body, wing), 0.0, 1.0);
}

float pineProfile(float x, float baseScale, float seed) {
    float freq = 34.0 * baseScale;
    float cell = floor(x * freq + seed);
    float hRand = hash21(vec2(cell, seed * 3.1));
    if (hRand < 0.26) return 0.0;
    float lx = fract(x * freq + seed) - 0.5;
    float treeH = (0.048 + 0.058 * hRand) / baseScale;
    float taper = max(0.0, 1.0 - abs(lx) * (2.6 + 0.8 * hRand));
    return treeH * taper * (0.78 + 0.22 * sin(taper * 19.0 + seed));
}

float boulderProfile(float x, float y, float seed) {
    return smoothstep(0.42, 0.74, fbm2(vec2(x * 7.5 + seed, y * 4.5)));
}

vec3 sunGlare(vec3 N, vec3 V, vec3 sunDir, vec3 sunColor) {
    vec3 H = normalize(V + sunDir);
    float ndh = max(dot(N, H), 0.0);
    float ndv = max(dot(N, V), 0.0);
    float fres = pow(1.0 - ndv, 4.0);
    float spec = pow(ndh, u_sunGlarePower) * u_sunGlareGain;
    return sunColor * (spec + fres * 0.20) * u_sunIntensity * 0.20;
}

vec3 floorBounce(vec3 p, vec3 N, vec3 albedo) {
    float h = max(0.0, p.y - FLOOR_Y);
    float atten = exp(-h * 1.9);
    vec3 bounceDir = normalize(vec3(0.10, -1.0, 0.25));
    float ndl = max(dot(N, bounceDir), 0.0);
    vec3 floorTint = vec3(0.18, 0.20, 0.24);
    return albedo * floorTint * ndl * atten * u_floorBounce * u_envIntensity;
}

vec3 renderBeyondScene(vec3 ro, vec3 rd) {
    vec3 sunDir = normalize(length(u_sunDir) > 1e-4 ? u_sunDir : SUN_DIR);
    vec3 sunCol = (length(u_sunColor) > 1e-4) ? u_sunColor : vec3(1.35, 0.70, 0.36);
    float sunDot = max(dot(rd, sunDir), 0.0);

    vec3 skyZenith  = vec3(0.035, 0.12, 0.38);
    vec3 skyMid     = vec3(0.45, 0.44, 0.68);
    vec3 skyHorizon = vec3(1.22, 0.52, 0.24);
    float h = clamp(rd.y * 1.65 + 0.08, 0.0, 1.0);
    vec3 col = mix(skyHorizon, mix(skyMid, skyZenith, smoothstep(0.16, 0.85, h)), smoothstep(0.0, 0.44, h));

    col += sunCol * pow(sunDot, 10.0) * 0.62 * u_sunIntensity * 0.37;
    col += sunCol * pow(sunDot, 190.0) * 1.45 * u_sunIntensity * 0.345;
    col += sunCol * 2.3 * smoothstep(0.9984, 0.9996, sunDot);

    if (rd.y > 0.01) {
        vec2 cUV = (rd.xz / (rd.y + 0.17)) * 1.45 + vec2(u_time * 0.025, 0.0);
        float c1 = fbmClouds(cUV * 1.2);
        float c2 = fbmClouds(cUV * 2.3 + sunDir.xz * 0.22);
        float density = smoothstep(0.38, 0.78, c1) * smoothstep(0.01, 0.17, rd.y);
        float lightSample = clamp(1.0 - smoothstep(0.34, 0.82, c2), 0.0, 1.0);
        float silverLining = pow(sunDot, 5.0) * smoothstep(0.2, 0.8, 1.0 - c1);
        vec3 cloudDark   = vec3(0.19, 0.17, 0.30);
        vec3 cloudBright = mix(vec3(1.05, 0.58, 0.40), vec3(2.0, 1.12, 0.58), pow(sunDot, 2.8));
        vec3 cloudCol = mix(cloudDark, cloudBright, 0.32 + 0.68 * lightSample) + vec3(1.3, 0.82, 0.45) * silverLining * 0.50;
        col = mix(col, cloudCol, density * 0.82);
    }

    float lakeY = -0.14;
    bool isLake = (rd.y < lakeY);
    vec3 sDir = isLake ? normalize(vec3(rd.x, lakeY + (lakeY - rd.y), rd.z)) : rd;

    for (int layer = 0; layer < 4; ++layer) {
        float fl = float(layer);
        float ridge = fbm2(vec2(sDir.x * (2.2 + fl * 1.65) + fl * 6.7, fl * 2.3)) * (0.29 - fl * 0.036);
        ridge += fbm2(vec2(sDir.x * (8.2 + fl * 3.1), fl * 4.9)) * 0.032;
        float mHeight = -0.16 + ridge - fl * 0.018;

        if (sDir.y < mHeight) {
            float snow = (1.0 - smoothstep(0.002, 0.028, mHeight - sDir.y)) * smoothstep(-0.07, 0.14, sDir.y);
            float ridgeSlope = fbm2(vec2((sDir.x + 0.015) * (2.2 + fl * 1.65) + fl * 6.7, fl * 2.3)) - ridge;
            float shadowFactor = clamp(0.42 + 0.58 * smoothstep(-0.02, 0.03, -ridgeSlope * sign(sunDir.x - sDir.x)), 0.22, 1.0);
            vec3 rockCol = mix(vec3(0.020, 0.028, 0.050), vec3(0.095, 0.090, 0.132), fl / 4.0) * shadowFactor;
            vec3 hazeCol = mix(vec3(1.05, 0.52, 0.28), vec3(0.28, 0.30, 0.46), fl / 3.5);
            vec3 mCol = mix(rockCol, hazeCol, 0.22 + fl * 0.17) + vec3(1.7, 0.95, 0.48) * snow * (0.22 + 0.78 * pow(sunDot, 3.6));
            col = isLake ? mix(col * 0.50, mCol * 0.60, 0.74) : mCol;
        }
    }

    for (int tLayer = 0; tLayer < 2; ++tLayer) {
        float ft = float(tLayer);
        float tHeight = (-0.145 + ft * 0.022) + pineProfile(sDir.x, 1.0 + ft * 0.65, 3.7 + ft * 11.4);
        if (sDir.y < tHeight && sDir.y > lakeY - 0.01) {
            float rim = 1.0 - smoothstep(0.0, 0.009, tHeight - sDir.y);
            vec3 treeCol = mix(vec3(0.015, 0.040, 0.025), vec3(0.038, 0.072, 0.045), ft * 0.5)
                         + vec3(1.25, 0.65, 0.30) * rim * (0.3 + 0.7 * pow(sunDot, 3.0));
            col = isLake ? mix(col * 0.52, treeCol * 0.62, 0.80) : treeCol;
        }
    }

    float rockLine = lakeY - 0.005 + fbm2(vec2(sDir.x * 5.2, 9.1)) * 0.042;
    if (abs(sDir.x) > 0.18 && sDir.y < rockLine && sDir.y > lakeY - 0.06) {
        float rockMask = boulderProfile(sDir.x, sDir.y, 4.2);
        if (rockMask > 0.35) {
            float sunRim = 1.0 - smoothstep(0.0, 0.015, rockLine - sDir.y);
            vec3 boulderCol = mix(vec3(0.025, 0.028, 0.036), vec3(0.11, 0.092, 0.082), rockMask * 0.6)
                            + vec3(1.25, 0.68, 0.34) * sunRim * 0.68;
            col = mix(col, boulderCol, 0.90);
        }
    }

    float birdAlpha = 0.0;
    for (int i = 0; i < 6; ++i) {
        float fi = float(i);
        float vx = -0.35 + mod(u_time * 0.065 + fi * 0.09, 0.95);
        float vy = 0.08 + 0.025 * sin(fi * 2.1 + u_time * 0.8) + abs(fi - 2.5) * 0.018;
        birdAlpha = max(birdAlpha, birdMask(sDir.xy, vec2(vx + (fi - 2.5) * 0.055, vy), 0.016 + 0.004 * sin(fi * 3.7), u_time * 7.5 + fi * 1.45));
    }
    if (birdAlpha > 0.01) {
        col = mix(col, vec3(0.022, 0.022, 0.030), isLake ? birdAlpha * 0.55 : birdAlpha * 0.95);
    }

    if (isLake) {
        float depth = max(0.01, lakeY - rd.y);
        float ripple = 0.55 * noise2D(vec2(rd.x * 78.0, 1.0 / depth * 7.5 + u_time * 1.55))
                     + 0.45 * noise2D(vec2(rd.x * 145.0 + 3.1, 1.0 / depth * 14.5 - u_time * 1.15));
        col *= 0.78 + 0.28 * ripple;
        float glitter = pow(max(0.0, ripple - 0.52) * 2.1, 3.0);
        col += vec3(2.1, 1.15, 0.52) * pow(sunDot, 30.0) * (0.35 + 1.2 * glitter) * 1.05;
    }

    return col + vec3(1.15, 0.58, 0.28) * pow(sunDot, 4.5) * 0.24;
}

vec3 toSlabLocal(vec3 p, vec3 slabPos, float slabAngle) {
    vec3 sp = p - slabPos;
    sp.y += HALF;
    float ca = cos(slabAngle), sa = sin(slabAngle);
    sp = vec3(sp.x, sp.y * ca + sp.z * sa, -sp.y * sa + sp.z * ca);
    sp.y -= HALF;
    return sp;
}

vec3 slabCenterWS() {
    vec3 hinge = u_slabPos - vec3(0.0, HALF, 0.0);
    return hinge + vec3(0.0, HALF * cos(u_slabAngle), HALF * sin(u_slabAngle));
}

vec2 mapScene(vec3 p, bool testSlab) {
    float doorOuter = sdRoundBox(p, vec3(4.5, 2.8, HALF_THICK), 0.012);
    float doorD = doorOuter;

    if (u_slabActive > 0.5) {
        float hole = sdBox(p, vec3(HALF - 0.008, HALF - 0.008, HALF_THICK + 0.08));
        doorD = max(doorOuter, -hole);
    }
    vec2 res = vec2(doorD, 1.0);

    float pillarL = sdRoundBox(p - vec3(-1.95, 0.0, 0.14), vec3(0.28, 1.9, 0.30), 0.02);
    float pillarR = sdRoundBox(p - vec3( 1.95, 0.0, 0.14), vec3(0.28, 1.9, 0.30), 0.02);
    float header  = sdRoundBox(p - vec3( 0.0,  1.42, 0.14), vec3(2.5, 0.24, 0.30), 0.02);
    float sill    = sdRoundBox(p - vec3( 0.0, -1.24, 0.14), vec3(2.5, 0.16, 0.30), 0.02);
    float floorP  = sdBox(p - vec3( 0.0, FLOOR_Y - 0.10, 2.00), vec3(5.0, 0.10, 2.80));
    float ceilP   = sdBox(p - vec3( 0.0,  1.62, 2.00), vec3(5.0, 0.10, 2.80));
    float frameD  = min(min(pillarL, pillarR), min(header, sill));
    frameD = min(frameD, min(floorP, ceilP));

    float ribZ = mod(p.z + 0.60, 1.20) - 0.60;
    float ribL = sdBox(vec3(p.x + 2.45, p.y, ribZ), vec3(0.26, 2.2, 0.12));
    float ribR = sdBox(vec3(p.x - 2.45, p.y, ribZ), vec3(0.26, 2.2, 0.12));
    frameD = min(frameD, min(ribL, ribR));
    if (frameD < res.x) res = vec2(frameD, 2.0);

    float stripD = min(sdBox(p - vec3(-2.15, -1.08, 1.9), vec3(0.03, 0.025, 2.4)),
                       sdBox(p - vec3( 2.15, -1.08, 1.9), vec3(0.03, 0.025, 2.4)));
    if (stripD < res.x) res = vec2(stripD, 5.0);

    if (testSlab && u_slabActive > 0.5) {
        vec3 sp = toSlabLocal(p, u_slabPos, u_slabAngle);
        float slabD = sdRoundBox(sp, vec3(HALF - 0.008, HALF - 0.008, HALF_THICK), 0.006);
        if (slabD < res.x) {
            float onEdge = max(abs(sp.x), abs(sp.y)) - (HALF - 0.032);
            res = vec2(slabD, (onEdge > 0.0 && abs(sp.z) < HALF_THICK - 0.003) ? 4.0 : 3.0);
        }
    }

    return res;
}

vec3 calcNormal(vec3 p, bool testSlab) {
    const float e = 0.0022;
    vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * mapScene(p + k.xyy * e, testSlab).x +
                     k.yyx * mapScene(p + k.yyx * e, testSlab).x +
                     k.yxy * mapScene(p + k.yxy * e, testSlab).x +
                     k.xxx * mapScene(p + k.xxx * e, testSlab).x);
}

float calcContactShadow(vec3 ro, vec3 rd, float mint, float maxt,
                        float hardness, bool testSlab) {
    float res = 1.0;
    float t = mint;
    int maxI = (u_quality < 0.5) ? 12 : ((u_quality < 1.5) ? 20 : 28);
    for (int i = 0; i < 28; ++i) {
        if (i >= maxI) break;
        float h = mapScene(ro + rd * t, testSlab).x;
        if (h < 0.0012) return 0.0;
        float pen = clamp(h / max(t * 0.85, 0.001), 0.0, 1.0);
        pen = pow(pen, hardness);
        res = min(res, pen);
        if (res < 0.008) return 0.0;
        t += clamp(h * 0.85, 0.018, 0.22);
        if (t > maxt) break;
    }
    return smoothstep(0.0, 1.0, res);
}

float calcHemisphereAO(vec3 p, vec3 n, bool testSlab) {
    vec3 up = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t  = normalize(cross(up, n));
    vec3 b  = cross(n, t);

    float occ = 0.0;
    for (int i = 0; i < 6; ++i) {
        vec3 d;
        if (i == 0)      d = vec3( 0.0,  0.0,  1.0);
        else if (i == 1) d = vec3( 0.55, 0.0,  0.83);
        else if (i == 2) d = vec3(-0.55, 0.0,  0.83);
        else if (i == 3) d = vec3( 0.0,  0.55, 0.83);
        else if (i == 4) d = vec3( 0.0, -0.55, 0.83);
        else             d = vec3( 0.35, 0.35, 0.87);
        d = normalize(t * d.x + b * d.y + n * d.z);
        float h = 0.032 + 0.052 * float(i);
        float dist = mapScene(p + d * h, testSlab).x;
        occ += clamp(1.0 - dist / h, 0.0, 1.0);
    }
    occ /= 6.0;
    return clamp(1.0 - occ * 1.48, 0.04, 1.0);
}

float calcAO(vec3 p, vec3 n, bool testSlab) {
    float occ = 0.0, sca = 1.0;
    for (int i = 0; i < 6; ++i) {
        float h = 0.018 + 0.085 * float(i);
        float d = mapScene(p + n * h, testSlab).x;
        occ += (h - d) * sca;
        sca *= 0.72;
    }
    float ao = clamp(1.0 - 1.72 * occ, 0.04, 1.0);

    float cav = 0.0;
    for (int i = 0; i < 3; ++i) {
        float h = 0.010 + 0.028 * float(i);
        float d = mapScene(p + n * h, testSlab).x;
        cav += (h - d) * (1.0 - float(i) / 3.0);
    }
    float cavity = clamp(1.0 - 3.6 * cav, 0.0, 1.0);
    return ao * mix(0.48, 1.0, cavity);
}

float sdHilt(vec3 p, vec3 hiltBase, vec3 hiltAxis, out float outMat) {
    vec3 rel = p - hiltBase;
    float along = dot(rel, hiltAxis);
    vec3 radial = rel - hiltAxis * along;
    float r = length(radial);

    float d = max(r - 0.042, max(-along, along - 0.44));
    outMat = 1.0;

    if (along > 0.14 && along < 0.36) {
        float rib = 0.0035 * sin(along * 165.0);
        d = max(r - (0.044 + rib), max(0.14 - along, along - 0.36));
        outMat = 2.0;
    }
    if (along >= 0.0 && along < 0.095) {
        float flare = mix(0.052, 0.041, along / 0.095);
        d = min(d, max(r - flare, max(-along, along - 0.095)));
        outMat = (along > 0.03 && along < 0.075) ? 3.0 : 1.0;
    }
    vec3 boxCenter = hiltBase + hiltAxis * 0.21 + vec3(0.045, 0.0, 0.0);
    float ctrl = sdBox(p - boxCenter, vec3(0.016, 0.020, 0.042));
    if (ctrl < d) { d = ctrl; outMat = 3.0; }
    float pommel = sdCylinder(p, hiltBase + hiltAxis * 0.40, hiltBase + hiltAxis * 0.47, 0.048);
    if (pommel < d) { d = pommel; outMat = 2.0; }

    return d;
}

vec3 sampleEnvReflection(vec3 ro, vec3 rd, float roughness) {
    vec3 col = vec3(0.0);
    vec3 sunDir = normalize(length(u_sunDir) > 1e-4 ? u_sunDir : SUN_DIR);
    vec3 sunCol = (length(u_sunColor) > 1e-4) ? u_sunColor : vec3(1.35, 0.70, 0.36);
    float sunDot = max(dot(rd, sunDir), 0.0);
    float r = clamp(roughness, 0.0, 1.0);

    vec3 horizon = mix(vec3(0.045, 0.075, 0.13), sunCol * 0.68, pow(sunDot, mix(2.6, 1.1, r)));
    col += horizon * mix(0.30, 0.14, r) * (0.32 + 0.68 * u_slabFall) * u_envIntensity;

    float sunPow = mix(32.0, 5.0, r);
    col += sunCol * 1.25 * pow(sunDot, sunPow) * mix(0.58, 0.10, r) * (0.20 + 0.80 * u_slabFall);

    if (u_saberAlpha > 0.01) {
        vec3 ba = u_hilt - u_tip, oc = ro - u_tip;
        float a = dot(rd, rd), b = dot(rd, ba), c = dot(ba, ba);
        float denom = a * c - b * b;
        float tRay = (denom > 1e-8) ? max(0.0, (b * dot(ba, oc) - c * dot(rd, oc)) / denom) : 0.0;
        float segT = (denom > 1e-8) ? clamp((a * dot(ba, oc) - b * dot(rd, oc)) / denom, 0.0, 1.0) : 0.0;
        float falloff = mix(7.2, 2.4, r);
        col += vec3(0.18, 0.68, 1.0) * exp(-length((ro + rd * tRay) - mix(u_tip, u_hilt, segT)) * falloff)
             * mix(2.6, 1.0, r) * u_saberAlpha;
    }

    col += vec3(0.22, 0.32, 0.48) * pow(max(dot(rd, normalize(vec3(0.0, 0.9, 0.4))), 0.0), mix(8.0, 2.5, r)) * 0.78 * u_envIntensity;
    col += vec3(0.065, 0.09, 0.14) * 0.38 * u_envIntensity;
    return col;
}

vec3 shadeHilt(vec3 p, vec3 N, vec3 V, float hMat) {
    vec3 albedo = vec3(0.66, 0.69, 0.75);
    float rough = 0.16;
    float metal = 0.96;
    if (hMat > 1.5 && hMat < 2.5) {
        albedo = vec3(0.045, 0.050, 0.058);
        rough = 0.50;
        metal = 0.35;
    } else if (hMat >= 2.5) {
        albedo = vec3(0.86, 0.62, 0.25);
        rough = 0.20;
        metal = 0.94;
    }

    vec3 col = vec3(0.0);
    vec3 keyL = normalize(KEY_LIGHT_DIR);
    vec3 keyR = vec3(2.35, 2.45, 2.75);
    col += evalPBR(N, V, keyL, albedo, metal, rough, keyR);
    col += evalPBR(N, V, normalize(u_tip - p), albedo, metal, rough, vec3(0.22, 0.72, 1.0) * 6.8 * u_saberAlpha);
    vec3 F = fresnelSchlick(max(dot(N, V), 0.0), mix(vec3(0.04), albedo, metal));
    col += sampleEnvReflection(p + N * 0.015, reflect(-V, N), rough) * F * (1.0 - rough * 0.75) * 0.85;
    return col;
}

struct SteelSample {
    vec3  albedo;
    float roughness;
    float metallic;
    float clearcoat;
    vec3  normalPerturb;
    float microRough;
    float creaseShadow;
};

SteelSample sampleSteelPlane(vec2 uv, bool isDoor, bool isFloor, float minD, float age) {
    SteelSample s;

    float streak = brushedStreak(uv);
    float grain  = fineGrain(uv);

    float macroTex = 0.5;
    float fineTex  = 0.5;
    vec2  texGrad  = vec2(0.0);
    sampleImageSurface(uv, macroTex, fineTex, texGrad);

    float macroMod = (macroTex - 0.5) * 2.0;
    float fineMod  = (fineTex  - 0.5) * 2.0;
    float pitMask  = smoothstep(0.36, 0.12, fineTex);

    float cellW = isDoor ? 1.16 : 1.35;
    float cellH = isDoor ? 0.92 : 1.15;
    vec2 cellLocal = vec2(
        mod(uv.x + cellW * 0.5, cellW) - cellW * 0.5,
        mod(uv.y + cellH * 0.5, cellH) - cellH * 0.5
    );
    float dxSeam = abs(cellLocal.x);
    float dySeam = abs(cellLocal.y);

    float seamX = smoothstep(0.0022, 0.009, dxSeam);
    float seamY = smoothstep(0.0022, 0.009, dySeam);
    float seamGroove = 1.0 - (seamX * seamY);

    float bevelX = (1.0 - smoothstep(0.008, 0.022, dxSeam)) * seamX;
    float bevelY = (1.0 - smoothstep(0.008, 0.022, dySeam)) * seamY;
    float bevel = max(bevelX, bevelY);

    float grooveDepth = 0.0;
    float ridgeBoost  = 0.0;
    vec2 grooveGrad   = vec2(0.0);
    if (u_quality > 0.5) {
        metalGrooves3D(cellLocal, cellW, cellH, isDoor, grooveDepth, ridgeBoost, grooveGrad);
    }

    float boltRelief = 0.0;
    vec2 boltGrad    = vec2(0.0);
    if (u_quality > 0.5 && !isFloor) {
        bolt3D(cellLocal, cellW, cellH, boltRelief, boltGrad);
    }

    float panel = seamX * seamY;

    float tread = 0.0;
    vec2 treadGrad = vec2(0.0);
    if (isFloor && u_quality > 0.5) {
        tread = treadPlate(uv, treadGrad);
    }

    float texBlend = (1.0 + macroMod * 0.24 + fineMod * 0.14) * (1.0 - pitMask * 0.26);

    vec3 baseSteel = isDoor
        ? mix(vec3(0.022, 0.026, 0.033),
              vec3(0.128, 0.145, 0.172) * texBlend * (1.0 + streak * 0.085 + grain * 0.045),
              panel)
        : (isFloor
            ? mix(vec3(0.025, 0.029, 0.036),
                  vec3(0.106, 0.120, 0.138) * texBlend * (1.0 + streak * 0.065 + grain * 0.04 + tread * 0.085),
                  panel)
            : mix(vec3(0.022, 0.026, 0.033),
                  vec3(0.100, 0.114, 0.132) * texBlend * (1.0 + streak * 0.065 + grain * 0.04),
                  panel));

    baseSteel *= (1.0 - 0.18 * seamGroove);
    baseSteel *= (1.0 - 0.24 * grooveDepth);
    baseSteel *= (1.0 + 0.14 * bevel + 0.08 * ridgeBoost);
    baseSteel *= (1.0 + 0.22 * boltRelief);

    float roughness = isDoor ? 0.23 : (isFloor ? 0.34 : 0.365);
    roughness += streak * 0.035 + grain * 0.025 - tread * 0.04
               - macroMod * 0.045 - fineMod * 0.030 + pitMask * 0.12
               - bevel * 0.045 - ridgeBoost * 0.030
               + (seamGroove + grooveDepth) * 0.09
               - max(boltRelief, 0.0) * 0.06 + max(-boltRelief, 0.0) * 0.10;
    roughness = clamp(roughness, 0.11, 0.82);

    float metallic = isDoor ? 0.93 : (isFloor ? 0.87 : 0.845);
    metallic = clamp(metallic - pitMask * 0.18 - max(-macroMod, 0.0) * 0.08, 0.55, 0.96);

    float clearcoat = clamp((0.28 + bevel * 0.42 + ridgeBoost * 0.25 + max(boltRelief, 0.0) * 0.35 - pitMask * 0.25) * panel, 0.0, 0.85);

    float eY = 1.0 / 250.0;
    float dStreakY = (brushedStreak(uv + vec2(0.0, eY)) - streak) / eY;
    float dGrainX  = (fineGrain(uv + vec2(0.004, 0.0)) - grain) / 0.004;
    float dGrainY  = (fineGrain(uv + vec2(0.0, 0.004)) - grain) / 0.004;

    float bevelGradX = -sign(cellLocal.x) * bevelX * 16.0;
    float bevelGradY = -sign(cellLocal.y) * bevelY * 16.0;

    float amp = (u_quality > 0.5 && u_microDetail > 0.01) ? (0.00108 * u_microDetail) : 0.0;

    s.normalPerturb = vec3(
        -(dGrainX * amp * 0.55 + texGrad.x * 0.0048 * u_microDetail + treadGrad.x * 0.19 + bevelGradX * 0.10 + grooveGrad.x * 0.105 + boltGrad.x * 0.08),
        -(dStreakY * amp * 0.45 + dGrainY * amp * 0.50 + texGrad.y * 0.0048 * u_microDetail + treadGrad.y * 0.19 + bevelGradY * 0.10 + grooveGrad.y * 0.105 + boltGrad.y * 0.08),
        0.0);
    s.albedo = baseSteel;
    s.roughness = roughness;
    s.metallic = metallic;
    s.clearcoat = clearcoat;
    s.microRough = (grain * 0.022 - fineMod * 0.018) * u_microDetail;

    float recessShadow = clamp(seamGroove * 0.36 + grooveDepth * 0.46 + max(-boltRelief, 0.0) * 0.34 + pitMask * 0.22, 0.0, 0.72);
    float lipHighlight = clamp(bevel * 0.18 + ridgeBoost * 0.14 + max(boltRelief, 0.0) * 0.16, 0.0, 0.35);
    s.creaseShadow = clamp(1.0 - recessShadow + lipHighlight, 0.28, 1.15);

    if (minD < 0.16) {
        float heatT = (1.0 - smoothstep(0.038, 0.16, minD)) * 0.62;
        s.albedo = mix(s.albedo, s.albedo * temperTint(minD) * 1.26, heatT);
    }
    return s;
}

SteelSample sampleSteelTriplanar(vec3 p, vec3 N, bool isDoor, bool isFloor, float minD, float age) {
    vec3 w = pow(abs(N), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-5);

    SteelSample sXY = sampleSteelPlane(p.xy, isDoor, false, minD, age);
    SteelSample sXZ = sampleSteelPlane(p.xz, isDoor, isFloor, minD, age);
    SteelSample sYZ = sampleSteelPlane(p.yz, isDoor, false, minD, age);

    SteelSample outS;
    outS.albedo       = sXY.albedo * w.z + sXZ.albedo * w.y + sYZ.albedo * w.x;
    outS.roughness    = sXY.roughness * w.z + sXZ.roughness * w.y + sYZ.roughness * w.x;
    outS.metallic     = sXY.metallic * w.z + sXZ.metallic * w.y + sYZ.metallic * w.x;
    outS.clearcoat    = sXY.clearcoat * w.z + sXZ.clearcoat * w.y + sYZ.clearcoat * w.x;
    outS.microRough   = sXY.microRough * w.z + sXZ.microRough * w.y + sYZ.microRough * w.x;
    outS.creaseShadow = sXY.creaseShadow * w.z + sXZ.creaseShadow * w.y + sYZ.creaseShadow * w.x;

    vec3 nXY = normalize(vec3(sXY.normalPerturb.x, sXY.normalPerturb.y, 1.0));
    vec3 nXZ = normalize(vec3(sXZ.normalPerturb.x, 1.0, sXZ.normalPerturb.y));
    vec3 nYZ = normalize(vec3(1.0, sYZ.normalPerturb.y, sYZ.normalPerturb.x));
    outS.normalPerturb = (nXY * w.z + nXZ * w.y + nYZ * w.x) - N;
    return outS;
}

vec3 shadeSurface(vec3 p, vec3 N, vec3 V, float matID, bool testSlab) {
    vec2 hp = p.xy;
    float aoAxial = calcAO(p, N, testSlab);
    float aoHemi  = calcHemisphereAO(p, N, testSlab);
    float ao = clamp(mix(aoAxial, aoHemi, 0.65) * u_aoStrength, 0.03, 1.0);

    if (matID > 4.5 && matID < 5.5) {
        return vec3(0.45, 0.75, 1.25) * 3.8;
    }
    if (matID > 3.5 && matID < 4.5) {
        float cool = exp(-max(0.0, u_time - 4.80) * 0.24);
        float boil = 0.76 + 0.44 * fbm2(p.xy * 22.0 + vec2(0.0, u_time * 1.6));
        return blackbody(4500.0 * cool * boil);
    }

    bool isDoor = (matID < 1.5 || (matID > 2.5 && matID < 3.5));
    bool isFloor = abs(N.y) > 0.85 && abs(p.y - FLOOR_Y) < 0.02;

    float minD = 1e9, age = 1e9;
    if (matID < 1.5) {
        querySquareKerf(hp, minD, age);
    } else if (matID > 2.5 && matID < 3.5) {
        vec3 sp = toSlabLocal(p, u_slabPos, u_slabAngle);
        minD = min(HALF - abs(sp.x), HALF - abs(sp.y));
        age = max(0.0, u_time - 4.80);
    }

    SteelSample S = sampleSteelTriplanar(p, N, isDoor, isFloor, minD, age);

    N = normalize(N + S.normalPerturb);
    S.roughness = clamp(S.roughness + S.microRough, 0.10, 0.85);
    float localAO = clamp(ao * S.creaseShadow, 0.03, 1.08);

    vec3 T = normalize(cross(abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
    vec3 B = cross(N, T);

    float upFac   = 0.5 + 0.5 * N.y;
    float downFac = 0.5 - 0.5 * N.y;
    vec3 ambientCool = vec3(0.10, 0.135, 0.21);
    vec3 ambientWarm = vec3(0.09, 0.095, 0.12);
    vec3 ambient = (ambientCool * upFac + ambientWarm * downFac) * 1.38 * u_envIntensity;
    vec3 fill = vec3(0.032, 0.040, 0.058) * sqrt(max(localAO, 0.0001)) * u_envIntensity;
    vec3 col = S.albedo * (ambient * localAO + fill);

    vec3 keyL = normalize(KEY_LIGHT_DIR);
    float keyShadow = (dot(N, keyL) > 0.0)
        ? calcContactShadow(p + N * 0.015, keyL, 0.04, 4.5,
                            9.2 * u_shadowSoftness, testSlab) : 0.0;
    vec3 keyRadiance = vec3(0.56, 0.68, 0.94) * 2.15;
    col += evalPBRAniso(N, V, keyL, T, B, S.albedo, S.metallic, S.roughness, 0.48, S.clearcoat, keyRadiance)
         * localAO * keyShadow;

    vec3 sunL = normalize(length(u_sunDir) > 1e-4 ? u_sunDir : SUN_DIR);
    vec3 sunCol = (length(u_sunColor) > 1e-4) ? u_sunColor : vec3(1.35, 0.70, 0.36);

    if (u_slabFall > 0.01 && u_reveal > 0.001) {
        if (dot(N, sunL) > 0.0) {
            float sunShadow = calcContactShadow(p + N * 0.02, sunL, 0.06, 5.0,
                                                11.5 * u_shadowSoftness, testSlab);
            float dSun = length(vec3(0.0, 0.0, -1.6) - p);
            vec3 sunRad = sunCol * u_sunIntensity
                        * (1.0 / (0.35 + dSun * dSun * 0.50)) * u_reveal * 1.05;
            col += evalPBRAniso(N, V, sunL, T, B, S.albedo, S.metallic, S.roughness, 0.48, S.clearcoat, sunRad)
                 * localAO * sunShadow;
        }
    }

    if (u_saberAlpha > 0.01) {
        float segT = 0.0;
        float dBlade = distToSeg(p, u_tip, u_hilt, segT);
        vec3 bladePt = mix(u_tip, u_hilt, segT);
        vec3 bladeL = normalize(bladePt - p);
        float bladeShadow = (dot(N, bladeL) > 0.0)
            ? calcContactShadow(p + N * 0.015, bladeL, 0.03, 3.2, 8.5 * u_shadowSoftness, testSlab) : 0.25;
        col += evalPBRAniso(N, V, bladeL, T, B,
                           S.albedo, S.metallic, S.roughness, 0.48, S.clearcoat,
                           vec3(0.18, 0.70, 1.0) * 9.5 * (1.0 / (0.045 + dBlade * dBlade * 1.15)) * u_saberAlpha)
             * localAO * mix(0.45, 1.0, bladeShadow);

        float dCut = length(u_cutPoint - p);
        float cutPulse = 1.0 + 0.22 * sin(u_time * 55.0);
        col += evalPBRAniso(N, V, normalize(u_cutPoint - p), T, B,
                           S.albedo, S.metallic, S.roughness, 0.48, S.clearcoat,
                           vec3(4.0, 2.1, 0.80) * 7.2 * cutPulse * (1.0 / (0.032 + dCut * dCut * 2.0)) * u_saberAlpha)
             * localAO;
    }

    if (u_slabFall > 0.01 && u_reveal > 0.001) {
        vec3 toP = vec3(0.0, 0.0, 0.30) - p;
        float d2 = max(dot(toP, toP), 0.02);
        vec3 Lp = toP * inversesqrt(d2);
        vec3 portalRad = sunCol * u_reveal * 2.25 / (0.25 + d2 * 0.90);
        col += evalPBRAniso(N, V, Lp, T, B, S.albedo, S.metallic, S.roughness, 0.48, S.clearcoat, portalRad) * localAO;
    }

    if (u_quality > 1.5) {
        for (int k = 0; k < 2; ++k) {
            vec3 c = vec3(k == 0 ? -2.15 : 2.15, -1.08, clamp(p.z, -0.5, 4.3));
            vec3 tl = c - p;
            float sd2 = max(dot(tl, tl), 0.02);
            col += evalPBRAniso(N, V, tl * inversesqrt(sd2), T, B, S.albedo, S.metallic, S.roughness, 0.48, S.clearcoat,
                                vec3(0.35, 0.62, 1.20) * 1.7 / (0.10 + sd2 * 1.40)) * localAO;
        }
    }

    vec3 F = fresnelSchlick(max(dot(N, V), 0.0), mix(vec3(0.04), S.albedo, S.metallic));
    vec3 R = reflect(-V, N);
    col += sampleEnvReflection(p + N * 0.02, R, S.roughness)
         * F * (1.0 - S.roughness * 0.72) * 0.60 * localAO;
    col += sampleEnvReflection(p + N * 0.02, R, 0.12)
         * fresnelSchlick(max(dot(N, V), 0.0), vec3(0.04)) * S.clearcoat * 0.25 * localAO;

    col += sunGlare(N, V, sunL, sunCol) * localAO;
    col += floorBounce(p, N, S.albedo) * localAO;

    float grazing = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    col += vec3(0.045, 0.065, 0.095) * grazing * (1.0 - u_saberAlpha) * localAO;

    if (isFloor) {
        float wet = smoothstep(0.62, 0.90, noise2D(p.xz * 2.2 + vec2(0.0, 3.7)));
        if (wet > 0.01) {
            vec3 fR = reflect(-V, vec3(0.0, 1.0, 0.0));
            vec3 refl = sampleEnvReflection(p, fR, 0.26);
            if (u_saberAlpha > 0.01) {
                vec3 ba = u_hilt - u_tip;
                vec3 oc = p - u_tip;
                float a = dot(fR, fR), b = dot(fR, ba), c = dot(ba, ba);
                float denom = a * c - b * b;
                float tRay = (denom > 1e-8) ? max(0.0, (b * dot(ba, oc) - c * dot(fR, oc)) / denom) : 0.0;
                float segT = (denom > 1e-8) ? clamp((a * dot(ba, oc) - b * dot(fR, oc)) / denom, 0.0, 1.0) : 0.0;
                float dR = length((p + fR * tRay) - mix(u_tip, u_hilt, segT));
                refl += vec3(0.18, 0.70, 1.0) * exp(-dR * 5.5) * 2.9 * u_saberAlpha;
            }
            float fres = fresnelSchlick(max(dot(N, V), 0.0), vec3(0.04)).x;
            col += refl * wet * (0.20 + 0.65 * fres) * 0.72 * localAO;
        }
        if (u_slabActive > 0.5) {
            float dImpact = length(p.xz - vec2(0.0, 0.62 + HALF));
            float scuff = (1.0 - smoothstep(0.25, 1.15, dImpact)) * smoothstep(0.35, 1.0, u_slabFall);
            col *= (1.0 - 0.28 * scuff);
        }
    }

    float slagEdge = 0.024 + 0.012 * fbm2(hp * 24.0 + vec2(0.0, u_time * 0.32));
    if (minD < slagEdge * 2.1) {
        float coolFactor = exp(-age * 0.28);
        float edgeHeat = 1.0 - smoothstep(0.004, slagEdge * 2.1, minD);
        float convection = 0.86 + 0.24 * noise2D(hp * 68.0 + u_time * 4.5);
        col += blackbody(4450.0 * coolFactor * edgeHeat * convection);
    }

    if (minD < 0.16) {
        float soot = (1.0 - smoothstep(0.030, 0.16, minD)) * (0.70 + 0.30 * fbm2(hp * 18.0));
        col *= (1.0 - 0.55 * soot);
    }

    return col;
}

float hgPhase(float cosT, float g) {
    float g2 = g * g;
    return (1.0 - g2) / pow(1.0 + g2 - 2.0 * g * cosT, 1.5);
}

vec3 addVolumetrics(vec3 ro, vec3 rd, float maxT, bool testSlab) {
    vec3 acc = vec3(0.0);
    int steps = (u_quality < 0.5) ? 8 : ((u_quality < 1.5) ? 16 : 24);
    float stepLen = min(maxT, 7.0) / float(steps);
    float jitter = ign(gl_FragCoord.xy + fract(u_time) * 37.0);
    vec3 sunL = normalize(length(u_sunDir) > 1e-4 ? u_sunDir : SUN_DIR);
    vec3 sunCol = (length(u_sunColor) > 1e-4) ? u_sunColor : vec3(1.50, 0.80, 0.37);

    float phase  = 0.27 + 0.14 * hgPhase(dot(rd, sunL), 0.62);
    float reveal = smoothstep(0.30, 0.85, max(u_slabFall, u_reveal));
    float skyView = (maxT > 8.0) ? 0.17 : 1.0;

    for (int i = 0; i < 24; ++i) {
        if (i >= steps) break;
        vec3 p = ro + rd * ((float(i) + jitter) * stepLen);
        float haze = 0.010 + 0.018 * fbm2(p.xy * 1.4 + vec2(u_time * 0.10, -u_time * 0.07));

        acc += vec3(0.010, 0.013, 0.020) * haze * stepLen * 0.50;

        if (u_saberAlpha > 0.01) {
            float segT = 0.0;
            float dB = distToSeg(p, u_tip, u_hilt, segT);
            acc += vec3(0.12, 0.50, 1.0) * (haze * stepLen * 1.75 / (0.15 + dB * dB * 3.2)) * u_saberAlpha;
        }

        if (p.z > 0.0 && p.z < 2.2 && u_progress > 0.02) {
            float kDist = 1e9, kAge = 1e9;
            querySquareKerf(p.xy - vec2(p.z * 0.16, -p.z * 0.10), kDist, kAge);
            float seamRay = exp(-kDist * 28.0) * (1.0 - u_slabFall * 0.5) * exp(-p.z * 1.4);
            acc += vec3(1.4, 0.78, 0.34) * haze * stepLen * seamRay * 6.0;
        }

        if (reveal > 0.001 && p.z > 0.0) {
            vec2 holeUV = p.xy + sunL.xy * (p.z / max(-sunL.z, 0.1));
            float pen = 0.03 + 0.035 * p.z;
            float inHole = 1.0 - smoothstep(HALF - pen, HALF + pen, max(abs(holeUV.x), abs(holeUV.y)));
            if (inHole > 0.001) {
                float dust = 0.55 + 0.85 * noise2D(vec2(p.x * 2.6 + p.z * 1.9 + u_time * 0.05,
                                                        p.y * 2.6 - p.z * 1.3 - u_time * 0.04));
                float shaft = inHole * reveal * exp(-p.z * 0.42) * dust;
                acc += sunCol * 1.18 * haze * stepLen * shaft * 2.15 * phase * skyView;
            }
        }
    }
    return acc;
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / (0.5 * u_resolution.y);
    vec3 rd = normalize(u_forward * 1.65 + u_right * uv.x + u_up * uv.y);
    vec3 V  = -rd;

    vec3 color = vec3(0.0);

    bool slabOn   = (u_slabActive > 0.5);
    bool testSlab = slabOn && hitSphere(u_ro, rd, slabCenterWS(), HALF * 1.52);

    float t = 0.05, hitMat = -1.0;
    const float MAX_T = 8.2;
    for (int i = 0; i < 72; ++i) {
        vec2 h = mapScene(u_ro + rd * t, testSlab);
        if (h.x < 0.0022 + t * 0.0005) { hitMat = h.y; break; }
        t += h.x * 1.02;
        if (t > MAX_T) break;
    }

    float closestT = MAX_T;
    if (hitMat > 0.0) {
        closestT = t;
        vec3 hitP = u_ro + rd * t;
        color = shadeSurface(hitP, calcNormal(hitP, slabOn), V, hitMat, slabOn);
    } else {
        color = renderBeyondScene(u_ro, rd);
    }

    if (u_saberAlpha > 0.01) {
        vec3 ba = u_hilt - u_tip;
        vec3 hiltAxis = normalize(ba);

        if (hitSphere(u_ro, rd, u_hilt + hiltAxis * 0.22, 0.34)) {
            float ht = 0.05, hMat = 1.0;
            for (int i = 0; i < 24; ++i) {
                vec3 hp = u_ro + rd * ht;
                float hd = sdHilt(hp, u_hilt, hiltAxis, hMat);
                if (hd < 0.002 && ht < closestT) {
                    closestT = ht;
                    float dummy = 0.0;
                    vec3 e = vec3(0.0012, 0.0, 0.0);
                    vec3 hN = normalize(vec3(
                        sdHilt(hp + e.xyy, u_hilt, hiltAxis, dummy) - sdHilt(hp - e.xyy, u_hilt, hiltAxis, dummy),
                        sdHilt(hp + e.yxy, u_hilt, hiltAxis, dummy) - sdHilt(hp - e.yxy, u_hilt, hiltAxis, dummy),
                        sdHilt(hp + e.yyx, u_hilt, hiltAxis, dummy) - sdHilt(hp - e.yyx, u_hilt, hiltAxis, dummy)
                    ));
                    color = shadeHilt(hp, hN, V, hMat);
                    break;
                }
                ht += max(hd, 0.006);
                if (ht > closestT) break;
            }
        }

        vec3 oc = u_ro - u_tip;
        float a = dot(rd, rd), b = dot(rd, ba), c = dot(ba, ba);
        float denom = a * c - b * b;
        float tRaw = (denom > 1e-8) ? (b * dot(ba, oc) - c * dot(rd, oc)) / denom : 0.0;
        float tRay = min(max(0.0, tRaw), closestT);
        float segT = (denom > 1e-8) ? clamp((a * dot(ba, oc) - b * dot(rd, oc)) / denom, 0.0, 1.0) : 0.0;
        vec3 bladePt = mix(u_tip, u_hilt, segT);
        if (dot(rd, bladePt - u_ro) < 0.0) segT = 0.0;
        bladePt = mix(u_tip, u_hilt, segT);
        float distBlade = length((u_ro + rd * tRay) - bladePt);

        float flicker = 0.92 + 0.08 * sin(u_time * 92.0 + segT * 26.0);
        float plasma  = 0.82 + 0.30 * fbm2(vec2(segT * 16.0 - u_time * 10.0, distBlade * 70.0));
        float ripple  = 0.0028 * sin(segT * 52.0 - u_time * 72.0);
        float d       = max(0.0, distBlade + ripple);
        float tipRound = smoothstep(0.0, 0.02, segT) * (1.0 - smoothstep(0.97, 1.0, segT));
        vec3 bladeCore = vec3(1.0)               * exp(-d * d * 4200.0) * 32.0;
        vec3 bladeBody = vec3(0.10, 0.64, 1.0)   * exp(-d * d * 460.0) * 8.5 * plasma;
        vec3 bladeHalo = vec3(0.05, 0.36, 1.0)   * (exp(-d * 19.0) * 2.2 + exp(-d * 5.0) * 0.75);
        color += (bladeCore + bladeBody + bladeHalo) * flicker * mix(0.35, 1.0, tipRound) * u_saberAlpha;

        float nearContact = exp(-length(bladePt - u_cutPoint) * 4.5);
        float arcWave = abs(sin(segT * 115.0 - u_time * 92.0 + sin(u_time * 45.0) * 3.0));
        float arcDist = abs(distBlade - (0.020 + 0.018 * arcWave));
        float arc = exp(-arcDist * 145.0) * smoothstep(0.65, 0.98, sin(segT * 60.0 + u_time * 62.0));
        color += vec3(0.78, 0.95, 1.0) * arc * nearContact * 5.5 * u_saberAlpha;

        float dCutRay = length((u_ro + rd * min(max(0.0, dot(u_cutPoint - u_ro, rd)), closestT)) - u_cutPoint);
        color += vec3(1.0, 0.85, 0.55) * exp(-dCutRay * dCutRay * 1050.0) * 7.0 * u_saberAlpha;

        if (u_trailAmt > 0.001) {
            vec3 pba = u_prevHilt - u_prevTip, poc = u_ro - u_prevTip;
            float pa = dot(rd, rd), pb = dot(rd, pba), pc = dot(pba, pba);
            float pdenom = pa * pc - pb * pb;
            if (pdenom > 1e-8) {
                float ptRay = min(max(0.0, (pb * dot(pba, poc) - pc * dot(rd, poc)) / pdenom), closestT);
                float psegT = clamp((pa * dot(pba, poc) - pb * dot(rd, poc)) / pdenom, 0.0, 1.0);
                float pDist = length((u_ro + rd * ptRay) - mix(u_prevTip, u_prevHilt, psegT));
                color += vec3(0.14, 0.58, 1.0) * exp(-pDist * 19.0) * 1.15 * u_saberAlpha * u_trailAmt;
            }
        }
    }

    color += addVolumetrics(u_ro, rd, closestT, slabOn);
    float expBoost = 1.0 + u_impactPulse * 0.07;
    finalColor = vec4(max(color * u_exposure * expBoost, vec3(0.0)), 1.0);
}
)glsl";

static const char* BRIGHT_FS = R"glsl(
#version 330
in vec2 fragTexCoord;
out vec4 finalColor;
uniform sampler2D texture0;
uniform float u_threshold;
uniform vec2  u_texel;
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    vec3 s0 = texture(texture0, fragTexCoord + u_texel * vec2(-1.0, -1.0)).rgb;
    vec3 s1 = texture(texture0, fragTexCoord + u_texel * vec2( 1.0, -1.0)).rgb;
    vec3 s2 = texture(texture0, fragTexCoord + u_texel * vec2(-1.0,  1.0)).rgb;
    vec3 s3 = texture(texture0, fragTexCoord + u_texel * vec2( 1.0,  1.0)).rgb;
    float w0 = 1.0 / (1.0 + luma(s0));
    float w1 = 1.0 / (1.0 + luma(s1));
    float w2 = 1.0 / (1.0 + luma(s2));
    float w3 = 1.0 / (1.0 + luma(s3));
    vec3 c = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) / (w0 + w1 + w2 + w3);
    float soft = clamp((luma(c) - u_threshold) / 0.65, 0.0, 1.0);
    finalColor = vec4(c * soft, 1.0);
}
)glsl";

static const char* BLUR_FS = R"glsl(
#version 330
in vec2 fragTexCoord;
out vec4 finalColor;
uniform sampler2D texture0;
uniform vec2 u_dir;
void main() {
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(texture0, fragTexCoord).rgb * w[0];
    for (int i = 1; i < 5; ++i) {
        res += texture(texture0, fragTexCoord + u_dir * float(i) * 1.25).rgb * w[i];
        res += texture(texture0, fragTexCoord - u_dir * float(i) * 1.25).rgb * w[i];
    }
    finalColor = vec4(res, 1.0);
}
)glsl";

static const char* COMPOSITE_FS = R"glsl(
#version 330
in vec2 fragTexCoord;
out vec4 finalColor;
uniform sampler2D texture0;
uniform sampler2D u_bloom1;
uniform sampler2D u_bloom2;
uniform sampler2D u_bloom3;
uniform float u_bloomInt;
uniform float u_vignette;
uniform float u_chroma;
uniform float u_time;
uniform float u_slabFall;
uniform vec2  u_cutScreenUV;
uniform float u_shimmerAmt;
uniform float u_fadeIn;
uniform vec2  u_sunUV;
uniform float u_rayAmt;
uniform float u_grainAmt;
uniform float u_grainBias;

vec3 acesToneMap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hashGrain(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233)) + u_time * 13.37) * 43758.5453);
}

void main() {
    vec2 uv = fragTexCoord;

    if (u_shimmerAmt > 0.001) {
        float dCut = length(uv - u_cutScreenUV);
        float mask = exp(-dCut * dCut * 52.0) * u_shimmerAmt;
        uv.x += sin(uv.y * 104.0 - u_time * 26.0) * 0.0035 * mask;
        uv.y += cos(uv.x * 92.0  - u_time * 22.0) * 0.0025 * mask;
    }

    vec2 centered = uv - 0.5;
    float distSq = dot(centered, centered);

    vec2 off = centered * distSq * u_chroma * 2.2;
    vec3 hdr;
    hdr.r = texture(texture0, uv + off).r;
    hdr.g = texture(texture0, uv).g;
    hdr.b = texture(texture0, uv - off).b;

    vec3 b1 = texture(u_bloom1, uv).rgb;
    vec3 b2 = texture(u_bloom2, uv).rgb;
    vec3 b3 = texture(u_bloom3, uv).rgb;
    vec3 bloom = b1 * 0.38 + b2 * 0.35 + b3 * 0.27;
    hdr += bloom * u_bloomInt;

    vec3 flare = vec3(0.0);
    for (int i = -4; i <= 4; ++i) {
        vec2 fUV = vec2(clamp(uv.x + float(i) * 0.024, 0.0, 1.0), uv.y);
        flare += texture(u_bloom2, fUV).rgb * (1.0 - abs(float(i)) / 5.0);
    }
    float revealRamp = smoothstep(0.15, 0.85, u_slabFall);
    vec3 flareTint = mix(vec3(0.22, 0.64, 1.25), vec3(1.10, 0.68, 0.32), clamp(revealRamp, 0.0, 1.0));
    hdr += flare * flareTint * 0.015;

    if (u_rayAmt > 0.001) {
        const int RN = 28;
        vec2 delta = (uv - u_sunUV) / float(RN) * 0.90;
        vec2 suv = uv - delta * hashGrain(gl_FragCoord.xy + 7.0);
        float decay = 1.0;
        float rays = 0.0;
        for (int i = 0; i < RN; ++i) {
            suv -= delta;
            vec3 sm = texture(u_bloom1, clamp(suv, 0.0, 1.0)).rgb;
            rays += dot(sm, vec3(0.2126, 0.7152, 0.0722)) * decay;
            decay *= 0.949;
        }
        rays /= float(RN);
        float nearSun = 1.0 - 0.64 * smoothstep(0.0, 1.05, length(uv - u_sunUV));
        float ownLuma = dot(texture(u_bloom1, uv).rgb, vec3(0.2126, 0.7152, 0.0722));
        float srcMask = 1.0 / (1.0 + ownLuma * 3.8);
        hdr += vec3(1.28, 0.74, 0.38) * rays * nearSun * srcMask * u_rayAmt * 0.54;
    }

    if (u_shimmerAmt > 0.001) {
        float dy = abs(uv.y - u_cutScreenUV.y);
        float dx = abs(uv.x - u_cutScreenUV.x);
        float streak = exp(-dy * dy * 3200.0) * exp(-dx * 4.5) * u_shimmerAmt;
        float core   = exp(-(dx * dx + dy * dy) * 580.0) * u_shimmerAmt;
        hdr += vec3(0.68, 0.92, 1.38) * streak * 0.72 + vec3(2.5, 2.2, 1.65) * core * 0.62;
    }

    vec3 col = acesToneMap(hdr);
    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(l), col, 1.13);
    col *= mix(vec3(0.96, 1.0, 1.05), vec3(1.04, 1.0, 0.96), smoothstep(0.08, 0.7, l));
    col = pow(col, vec3(1.0 / 2.2));
    col *= clamp(1.0 - distSq * u_vignette * 2.0, 0.0, 1.0);

    float grain = (hashGrain(gl_FragCoord.xy) - 0.5);
    col += grain * u_grainAmt * (1.0 - u_grainBias * l);

    col *= u_fadeIn;

    finalColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
)glsl";

// ============================================================================
// HOST SIDE
// ============================================================================
struct Spark    { Vector3 pos, vel; float life, maxLife, size; };
struct SlagDrip { Vector3 pos, vel; float life, maxLife; };
struct Ember    { Vector3 pos, vel; float life, maxLife, phase, size; };
struct Smoke    { Vector3 pos, vel; float life, maxLife, radius, curl; };
struct DustPuff { Vector3 pos, vel; float life, maxLife, radius; };

struct View { Vector3 ro, fwd, right, up; int w, h; };
struct Box  { Vector3 c, h; };

static Texture2D gGlowTex;

static constexpr std::array<Box, 4> kFrameBoxes = {{
    {{-1.95f,  0.00f, 0.14f}, {0.28f, 1.90f, 0.30f}},
    {{ 1.95f,  0.00f, 0.14f}, {0.28f, 1.90f, 0.30f}},
    {{ 0.00f,  1.42f, 0.14f}, {2.50f, 0.24f, 0.30f}},
    {{ 0.00f, -1.24f, 0.14f}, {2.50f, 0.16f, 0.30f}},
}};

static float smoothstep(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static float Rand01(std::mt19937& r) {
    return std::uniform_real_distribution<float>(0.0f, 1.0f)(r);
}

template <class T> static void SwapErase(std::vector<T>& v, size_t i) {
    v[i] = v.back();
    v.pop_back();
}

static Texture2D LoadSurfaceTexture(const char* path) {
    Image img{};
    if (FileExists(path)) {
        img = LoadImage(path);
    }
    if (img.data == nullptr) {
        TraceLog(LOG_WARNING, "Could not load '%s' from working folder; generating fallback mottled surface.", path);
        const int w = 512, h = 384;
        img = GenImageColor(w, h, Color{72, 74, 78, 255});
        std::mt19937 rng(5462);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float nx = x * 0.015f, ny = y * 0.015f;
                float patch = std::sin(nx * 2.3f) * std::cos(ny * 2.1f) * 0.5f + 0.5f;
                float pit = (Rand01(rng) < 0.025f) ? -32.0f : (Rand01(rng) - 0.5f) * 28.0f;
                float v = std::clamp(58.0f + patch * 34.0f + pit, 18.0f, 155.0f);
                unsigned char b = static_cast<unsigned char>(v);
                ImageDrawPixel(&img, x, y, Color{b, b, static_cast<unsigned char>(std::min(255.0f, v + 3.0f)), 255});
            }
        }
    }
    ImageMipmaps(&img);
    Texture2D tex = LoadTextureFromImage(img);
    UnloadImage(img);
    SetTextureFilter(tex, TEXTURE_FILTER_TRILINEAR);
    SetTextureWrap(tex, TEXTURE_WRAP_REPEAT);
    return tex;
}

static Vector3 squareCurve(float u) {
    constexpr float H = Config::HOLE_HALF;
    float s = std::clamp(u, 0.0f, 1.0f) * 4.0f;
    if (s < 1.0f) return {-H + 2.0f * H * s,  H, 0.0f};
    if (s < 2.0f) return { H,  H - 2.0f * H * (s - 1.0f), 0.0f};
    if (s < 3.0f) return { H - 2.0f * H * (s - 2.0f), -H, 0.0f};
    return {-H, -H + 2.0f * H * (s - 3.0f), 0.0f};
}

static Vector2 project3D(Vector3 p, const View& v, float& outZ) {
    Vector3 rel = Vector3Subtract(p, v.ro);
    float z = Vector3DotProduct(rel, v.fwd);
    outZ = z;
    if (z <= 0.05f) return {-9999.0f, -9999.0f};
    float x = Vector3DotProduct(rel, v.right) / (z / 1.65f);
    float y = Vector3DotProduct(rel, v.up)    / (z / 1.65f);
    return { v.w * 0.5f + x * v.h * 0.5f, v.h * 0.5f - y * v.h * 0.5f };
}

static void DrawGlow(Vector2 c, float radius, Color tint) {
    if (radius < 0.5f) return;
    DrawTexturePro(gGlowTex, {0, 0, (float)gGlowTex.width, (float)gGlowTex.height},
                   {c.x - radius, c.y - radius, radius * 2.0f, radius * 2.0f}, {0, 0}, 0.0f, tint);
}

struct SlabState { Vector3 pos; float angle; float fall; };

static SlabState ComputeSlab(float time) {
    using namespace Config;
    SlabState s{{0.0f, 0.0f, 0.0f}, 0.0f, 0.0f};
    if (time < T_SLAB_DETACH) return s;

    float u = 0.0f, shake = 0.0f;
    if (time < T_CREAK_END) {
        float c = (time - T_SLAB_DETACH) / (T_CREAK_END - T_SLAB_DETACH);
        shake = std::sin(time * 72.0f) * 0.008f * c;
        u = c * 0.035f;
    } else {
        float f = std::clamp((time - T_CREAK_END) / (T_SLAB_IMPACT - T_CREAK_END), 0.0f, 1.0f);
        u = 0.035f + 0.965f * f;
    }

    float theta  = (std::numbers::pi_v<float> * 0.5f) * std::pow(u, 2.3f);
    float kick   = smoothstep(0.0f, 0.55f, u);
    float drop   = smoothstep(0.45f, 1.0f, u);
    float hingeY = Lerp(-HOLE_HALF, FLOOR_Y + DOOR_HALF_THICK, drop);

    if (time > T_SLAB_IMPACT) {
        float tb = time - T_SLAB_IMPACT;
        theta -= 0.13f * std::abs(std::sin(tb * 11.0f)) * std::exp(-tb * 5.0f);
    }

    s.pos   = {shake * 0.5f, hingeY + HOLE_HALF, SLAB_KICK_Z * kick};
    s.angle = theta + shake;
    s.fall  = u;
    return s;
}

struct Particles {
    std::vector<Spark>    sparks;
    std::vector<SlagDrip> drips;
    std::vector<Ember>    embers;
    std::vector<Smoke>    smoke;
    std::vector<DustPuff> dust;
    float sparkAcc = 0.0f, dripAcc = 0.0f, emberAcc = 0.0f, smokeAcc = 0.0f;

    Particles() {
        sparks.reserve(Config::MAX_SPARKS);
        drips.reserve(Config::MAX_DRIPS);
        embers.reserve(Config::MAX_EMBERS);
        smoke.reserve(Config::MAX_SMOKE);
        dust.reserve(Config::MAX_DUST);
    }

    void Clear() {
        sparks.clear(); drips.clear(); embers.clear(); smoke.clear(); dust.clear();
        sparkAcc = dripAcc = emberAcc = smokeAcc = 0.0f;
    }

    void EmitCut(float dt, Vector3 cut, float p, std::mt19937& rng) {
        using namespace Config;
        const float pi2 = std::numbers::pi_v<float> * 2.0f;
        const bool onBottomHoriz = (p > 0.50f && p < 0.75f);
        const bool onTopHoriz    = (p < 0.25f);
        const float dripRate = (onBottomHoriz ? 0.30f : (onTopHoriz ? 0.20f : 0.08f)) * 80.0f;

        sparkAcc += 760.0f * dt;
        dripAcc  += dripRate * dt;
        emberAcc += 95.0f * dt;
        smokeAcc += 48.0f * dt;

        for (; sparkAcc >= 1.0f; sparkAcc -= 1.0f) {
            if (sparks.size() >= MAX_SPARKS) { sparkAcc = 0.0f; break; }
            float angle = Rand01(rng) * pi2;
            float speed = 1.15f + Rand01(rng) * 4.2f;
            Vector3 vel = { std::cos(angle) * speed * 0.85f,
                            std::sin(angle) * speed * 0.85f + 0.70f,
                            0.95f + Rand01(rng) * 3.0f };
            sparks.push_back({{cut.x, cut.y, 0.10f}, vel, 0.0f,
                              0.32f + Rand01(rng) * 0.55f, 1.5f + Rand01(rng) * 1.4f});
        }
        for (; dripAcc >= 1.0f; dripAcc -= 1.0f) {
            if (drips.size() >= MAX_DRIPS) { dripAcc = 0.0f; break; }
            drips.push_back({{cut.x + (Rand01(rng) - 0.5f) * 0.03f, cut.y - 0.01f, 0.10f},
                             {(Rand01(rng) - 0.5f) * 0.05f, -0.06f - Rand01(rng) * 0.14f, 0.05f},
                             0.0f, 0.80f + Rand01(rng) * 0.60f});
        }
        for (; emberAcc >= 1.0f; emberAcc -= 1.0f) {
            if (embers.size() >= MAX_EMBERS) { emberAcc = 0.0f; break; }
            embers.push_back({{cut.x + (Rand01(rng) - 0.5f) * 0.08f, cut.y + (Rand01(rng) - 0.5f) * 0.08f, 0.12f},
                              {(Rand01(rng) - 0.5f) * 0.45f, 0.35f + Rand01(rng) * 0.75f, 0.10f + Rand01(rng) * 0.55f},
                              0.0f, 1.2f + Rand01(rng) * 1.1f, Rand01(rng) * 6.28f, 1.3f + Rand01(rng) * 1.4f});
        }
        for (; smokeAcc >= 1.0f; smokeAcc -= 1.0f) {
            if (smoke.size() >= MAX_SMOKE) { smokeAcc = 0.0f; break; }
            smoke.push_back({{cut.x + (Rand01(rng) - 0.5f) * 0.05f, cut.y + 0.03f, 0.12f},
                             {(Rand01(rng) - 0.5f) * 0.18f, 0.38f + Rand01(rng) * 0.35f, 0.08f + Rand01(rng) * 0.20f},
                             0.0f, 1.9f + Rand01(rng) * 1.4f, 0.07f + Rand01(rng) * 0.08f, Rand01(rng) * 6.28f});
        }
    }

    void EmitImpactDust(std::mt19937& rng) {
        using namespace Config;
        const float cz = SLAB_KICK_Z + HOLE_HALF;
        for (int i = 0; i < 130 && dust.size() < MAX_DUST; ++i) {
            float a = Rand01(rng) * std::numbers::pi_v<float> * 2.0f;
            float c = std::cos(a), s = std::sin(a);
            float k = HOLE_HALF / std::max(std::abs(c), std::abs(s));
            float spd = 0.70f + Rand01(rng) * 2.5f;
            dust.push_back({{c * k, FLOOR_Y + 0.04f, cz + s * k},
                            {c * spd, 0.18f + Rand01(rng) * 0.48f, s * spd * 0.85f},
                            0.0f, 1.8f + Rand01(rng) * 1.3f, 0.18f + Rand01(rng) * 0.24f});
        }
    }

    static void CollideBox(Spark& s, const Box& b) {
        float dx = s.pos.x - b.c.x, dy = s.pos.y - b.c.y, dz = s.pos.z - b.c.z;
        float px = b.h.x - std::abs(dx), py = b.h.y - std::abs(dy), pz = b.h.z - std::abs(dz);
        if (px <= 0.0f || py <= 0.0f || pz <= 0.0f) return;
        if (px <= py && px <= pz) { s.pos.x += (dx >= 0.0f ? px : -px); s.vel.x *= -0.35f; }
        else if (py <= pz)        { s.pos.y += (dy >= 0.0f ? py : -py); s.vel.y *= -0.35f; s.vel.x *= 0.8f; s.vel.z *= 0.8f; }
        else                      { s.pos.z += (dz >= 0.0f ? pz : -pz); s.vel.z *= -0.35f; }
    }

    void Step(float h) {
        using namespace Config;
        for (size_t i = 0; i < sparks.size();) {
            Spark& s = sparks[i];
            s.life += h;
            if (s.life >= s.maxLife) { SwapErase(sparks, i); continue; }
            s.vel.y -= 9.4f * h;
            s.pos = Vector3Add(s.pos, Vector3Scale(s.vel, h));
            if (s.pos.z < 0.095f) { s.pos.z = 0.095f; s.vel.z *= -0.35f; }
            if (s.pos.y < FLOOR_Y) {
                s.pos.y = FLOOR_Y;
                s.vel.y *= -0.42f; s.vel.x *= 0.76f; s.vel.z *= 0.76f;
            }
            if (s.pos.y > 1.52f) { s.pos.y = 1.52f; s.vel.y *= -0.3f; }
            for (const Box& b : kFrameBoxes) CollideBox(s, b);
            ++i;
        }
        for (size_t i = 0; i < drips.size();) {
            SlagDrip& d = drips[i];
            d.life += h;
            if (d.life >= d.maxLife) { SwapErase(drips, i); continue; }
            d.vel.y -= 4.2f * h;
            d.pos = Vector3Add(d.pos, Vector3Scale(d.vel, h));
            ++i;
        }
        for (size_t i = 0; i < embers.size();) {
            Ember& e = embers[i];
            e.life += h;
            if (e.life >= e.maxLife) { SwapErase(embers, i); continue; }
            e.vel.x += std::sin(e.life * 6.0f + e.phase) * 0.9f * h;
            e.vel.y += 0.25f * h;
            e.pos = Vector3Add(e.pos, Vector3Scale(e.vel, h));
            ++i;
        }
        for (size_t i = 0; i < smoke.size();) {
            Smoke& m = smoke[i];
            m.life += h;
            if (m.life >= m.maxLife) { SwapErase(smoke, i); continue; }
            m.vel.x += std::sin(m.life * 2.4f + m.curl) * 0.24f * h;
            m.vel = Vector3Scale(m.vel, std::pow(0.992f, h * 120.0f));
            m.pos = Vector3Add(m.pos, Vector3Scale(m.vel, h));
            m.radius += 0.17f * h;
            ++i;
        }
        for (size_t i = 0; i < dust.size();) {
            DustPuff& d = dust[i];
            d.life += h;
            if (d.life >= d.maxLife) { SwapErase(dust, i); continue; }
            d.vel = Vector3Scale(d.vel, std::pow(0.97f, h * 120.0f));
            d.pos = Vector3Add(d.pos, Vector3Scale(d.vel, h));
            d.radius += 0.24f * h;
            ++i;
        }
    }
};

static RenderTexture2D LoadRenderTextureHDR(int width, int height) {
    RenderTexture2D target = {};
    target.id = rlLoadFramebuffer();
    if (target.id > 0) {
        rlEnableFramebuffer(target.id);
        target.texture.id = rlLoadTexture(nullptr, width, height, PIXELFORMAT_UNCOMPRESSED_R16G16B16A16, 1);
        target.texture.width = width;
        target.texture.height = height;
        target.texture.format = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16;
        target.texture.mipmaps = 1;
        rlFramebufferAttach(target.id, target.texture.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0);
        rlDisableFramebuffer();
    }
    return target;
}

struct Gfx {
    int winW = 0, winH = 0, rtW = 0, rtH = 0;
    float scale = 1.0f;
    RenderTexture2D scene{}, b1A{}, b1B{}, b2A{}, b2B{}, b3A{}, b3B{};
    bool created = false;

    static RenderTexture2D Make(int w, int h) {
        RenderTexture2D rt = LoadRenderTextureHDR(std::max(1, w), std::max(1, h));
        SetTextureFilter(rt.texture, TEXTURE_FILTER_BILINEAR);
        SetTextureWrap(rt.texture, TEXTURE_WRAP_CLAMP);
        return rt;
    }
    void Destroy() {
        if (!created) return;
        for (RenderTexture2D* rt : {&scene, &b1A, &b1B, &b2A, &b2B, &b3A, &b3B}) UnloadRenderTexture(*rt);
        created = false;
    }
    void Create(int w, int h, float s) {
        Destroy();
        winW = w; winH = h; scale = s;
        rtW = std::max(2, static_cast<int>(w * s + 0.5f));
        rtH = std::max(2, static_cast<int>(h * s + 0.5f));
        scene = Make(rtW, rtH);
        b1A = Make(w / 2, h / 2); b1B = Make(w / 2, h / 2);
        b2A = Make(w / 4, h / 4); b2B = Make(w / 4, h / 4);
        b3A = Make(w / 8, h / 8); b3B = Make(w / 8, h / 8);
        created = true;
    }
};

static void BlurPass(RenderTexture2D& src, RenderTexture2D& tmp, Shader blurShader, int locDir) {
    float dirH[2] = {1.0f / src.texture.width, 0.0f};
    float dirV[2] = {0.0f, 1.0f / src.texture.height};

    BeginTextureMode(tmp);
    ClearBackground(BLACK);
    SetShaderValue(blurShader, locDir, dirH, SHADER_UNIFORM_VEC2);
    BeginShaderMode(blurShader);
    DrawTexturePro(src.texture, {0, 0, (float)src.texture.width, -(float)src.texture.height},
                   {0, 0, (float)tmp.texture.width, (float)tmp.texture.height}, {0, 0}, 0, WHITE);
    EndShaderMode();
    EndTextureMode();

    BeginTextureMode(src);
    ClearBackground(BLACK);
    SetShaderValue(blurShader, locDir, dirV, SHADER_UNIFORM_VEC2);
    BeginShaderMode(blurShader);
    DrawTexturePro(tmp.texture, {0, 0, (float)tmp.texture.width, -(float)tmp.texture.height},
                   {0, 0, (float)src.texture.width, (float)src.texture.height}, {0, 0}, 0, WHITE);
    EndShaderMode();
    EndTextureMode();
}

static void Downsample(const RenderTexture2D& from, RenderTexture2D& to) {
    BeginTextureMode(to);
    ClearBackground(BLACK);
    DrawTexturePro(from.texture, {0, 0, (float)from.texture.width, -(float)from.texture.height},
                   {0, 0, (float)to.texture.width, (float)to.texture.height}, {0, 0}, 0, WHITE);
    EndTextureMode();
}

struct ScaleGovernor {
    static constexpr std::array<float, 7> kSteps = {0.60f, 0.75f, 0.90f, 1.00f, 1.15f, 1.25f, 1.50f};
    int   idx = 3;
    bool  enabled = true;
    float emaMs = 0.0f, over = 0.0f, stable = 0.0f;
    float cooldown = 2.0f, sinceUp = 99.0f, upWait = 3.0f;

    float Scale() const { return kSteps[idx]; }

    bool Shift(int d) {
        int n = std::clamp(idx + d, 0, static_cast<int>(kSteps.size()) - 1);
        if (n == idx) return false;
        idx = n; over = stable = 0.0f; cooldown = 1.0f;
        return true;
    }

    void Update(float frameMs, float dt, float targetMs) {
        if (frameMs > 100.0f) return;
        emaMs = (emaMs == 0.0f) ? frameMs : emaMs + (frameMs - emaMs) * 0.08f;
        cooldown = std::max(0.0f, cooldown - dt);
        sinceUp += dt;
        if (!enabled) return;

        if (emaMs > targetMs * 1.10f)      { over += dt; stable = 0.0f; }
        else if (emaMs < targetMs * 1.04f) { stable += dt; over = std::max(0.0f, over - dt); }
        else                               { over = std::max(0.0f, over - dt); }

        if (over > 0.5f && cooldown <= 0.0f) {
            if (sinceUp < 6.0f) upWait = std::min(upWait * 2.0f, 48.0f);
            Shift(-1);
        } else if (stable > upWait && cooldown <= 0.0f) {
            if (Shift(+1)) sinceUp = 0.0f;
        }
    }
};

static const char* GetPhaseLabel(float t) {
    if (t < Config::T_PLUNGE_END)  return "Plunge";
    if (t < Config::T_CUT_END)     return "Cutting Kerf";
    if (t < Config::T_RETRACT_END) return "Retracting";
    if (t < Config::T_CREAK_END)   return "Creaking";
    if (t < Config::T_SLAB_IMPACT) return "Slab Collapse";
    return "Sunset Reveal";
}

int main() {
    using namespace Config;

    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(WINDOW_W, WINDOW_H, "Lightsaber Blast-Door Cut v9.10 [120 FPS HDR PBR] - Raylib C++20");
    SetWindowMinSize(640, 360);
    SetTargetFPS(TARGET_FPS);

    {
        Image g = GenImageGradientRadial(128, 128, 0.0f, WHITE, BLANK);
        gGlowTex = LoadTextureFromImage(g);
        UnloadImage(g);
        SetTextureFilter(gGlowTex, TEXTURE_FILTER_BILINEAR);
    }

    Texture2D surfaceTex = LoadSurfaceTexture("image_5d46c2.jpg");

    Shader sceneShader     = LoadShaderFromMemory(nullptr, SCENE_FS);
    Shader brightShader    = LoadShaderFromMemory(nullptr, BRIGHT_FS);
    Shader blurShader      = LoadShaderFromMemory(nullptr, BLUR_FS);
    Shader compositeShader = LoadShaderFromMemory(nullptr, COMPOSITE_FS);

    const unsigned int defaultId = rlGetShaderIdDefault();
    if (sceneShader.id == defaultId || brightShader.id == defaultId ||
        blurShader.id == defaultId  || compositeShader.id == defaultId) {
        TraceLog(LOG_ERROR, "A shader failed to compile - see the SHADER log lines above.");
        UnloadTexture(surfaceTex);
        UnloadTexture(gGlowTex);
        CloseWindow();
        return 1;
    }

    const int locTexSurface  = GetShaderLocation(sceneShader, "u_texSurface");
    const int locRes         = GetShaderLocation(sceneShader, "u_resolution");
    const int locTime        = GetShaderLocation(sceneShader, "u_time");
    const int locRo          = GetShaderLocation(sceneShader, "u_ro");
    const int locFwd         = GetShaderLocation(sceneShader, "u_forward");
    const int locRight       = GetShaderLocation(sceneShader, "u_right");
    const int locUp          = GetShaderLocation(sceneShader, "u_up");
    const int locTip         = GetShaderLocation(sceneShader, "u_tip");
    const int locHilt        = GetShaderLocation(sceneShader, "u_hilt");
    const int locPrevTip     = GetShaderLocation(sceneShader, "u_prevTip");
    const int locPrevHilt    = GetShaderLocation(sceneShader, "u_prevHilt");
    const int locCutPt       = GetShaderLocation(sceneShader, "u_cutPoint");
    const int locProg        = GetShaderLocation(sceneShader, "u_progress");
    const int locAlpha       = GetShaderLocation(sceneShader, "u_saberAlpha");
    const int locSlabAct     = GetShaderLocation(sceneShader, "u_slabActive");
    const int locSlabFall    = GetShaderLocation(sceneShader, "u_slabFall");
    const int locImpactPulse = GetShaderLocation(sceneShader, "u_impactPulse");
    const int locSPos        = GetShaderLocation(sceneShader, "u_slabPos");
    const int locSAng        = GetShaderLocation(sceneShader, "u_slabAngle");
    const int locExp         = GetShaderLocation(sceneShader, "u_exposure");
    const int locTrail       = GetShaderLocation(sceneShader, "u_trailAmt");
    const int locQuality     = GetShaderLocation(sceneShader, "u_quality");
    const int locReveal      = GetShaderLocation(sceneShader, "u_reveal");

    const int locSunDir       = GetShaderLocation(sceneShader, "u_sunDir");
    const int locSunColor     = GetShaderLocation(sceneShader, "u_sunColor");
    const int locSunIntensity = GetShaderLocation(sceneShader, "u_sunIntensity");
    const int locEnvIntensity = GetShaderLocation(sceneShader, "u_envIntensity");
    const int locAoStrength   = GetShaderLocation(sceneShader, "u_aoStrength");
    const int locShadowSoft   = GetShaderLocation(sceneShader, "u_shadowSoftness");
    const int locMicroDetail  = GetShaderLocation(sceneShader, "u_microDetail");
    const int locGlarePower   = GetShaderLocation(sceneShader, "u_sunGlarePower");
    const int locGlareGain    = GetShaderLocation(sceneShader, "u_sunGlareGain");
    const int locFloorBounce  = GetShaderLocation(sceneShader, "u_floorBounce");

    const int locBrightThresh = GetShaderLocation(brightShader, "u_threshold");
    const int locBrightTexel  = GetShaderLocation(brightShader, "u_texel");
    const int locBlurDir      = GetShaderLocation(blurShader, "u_dir");
    const int locCompB1       = GetShaderLocation(compositeShader, "u_bloom1");
    const int locCompB2       = GetShaderLocation(compositeShader, "u_bloom2");
    const int locCompB3       = GetShaderLocation(compositeShader, "u_bloom3");
    const int locCompInt      = GetShaderLocation(compositeShader, "u_bloomInt");
    const int locCompVig      = GetShaderLocation(compositeShader, "u_vignette");
    const int locCompChroma   = GetShaderLocation(compositeShader, "u_chroma");
    const int locCompTime     = GetShaderLocation(compositeShader, "u_time");
    const int locCompFall     = GetShaderLocation(compositeShader, "u_slabFall");
    const int locCompCutUV    = GetShaderLocation(compositeShader, "u_cutScreenUV");
    const int locCompShimmer  = GetShaderLocation(compositeShader, "u_shimmerAmt");
    const int locCompFadeIn   = GetShaderLocation(compositeShader, "u_fadeIn");
    const int locCompSunUV    = GetShaderLocation(compositeShader, "u_sunUV");
    const int locCompRayAmt   = GetShaderLocation(compositeShader, "u_rayAmt");
    const int locCompGrainAmt = GetShaderLocation(compositeShader, "u_grainAmt");
    const int locCompGrainBia = GetShaderLocation(compositeShader, "u_grainBias");

    float bloomThreshold = BLOOM_THRESHOLD;
    float bloomIntensity = BLOOM_INTENSITY;
    float vignettePower  = VIGNETTE_POWER;
    float chromaAberr    = CHROMA_ABERR;
    float grainAmt       = GRAIN_AMOUNT;
    float grainBias      = GRAIN_LUMA_BIAS;
    SetShaderValue(brightShader, locBrightThresh, &bloomThreshold, SHADER_UNIFORM_FLOAT);
    SetShaderValue(compositeShader, locCompInt,      &bloomIntensity, SHADER_UNIFORM_FLOAT);
    SetShaderValue(compositeShader, locCompVig,      &vignettePower,  SHADER_UNIFORM_FLOAT);
    SetShaderValue(compositeShader, locCompChroma,   &chromaAberr,    SHADER_UNIFORM_FLOAT);
    SetShaderValue(compositeShader, locCompGrainAmt, &grainAmt,       SHADER_UNIFORM_FLOAT);
    SetShaderValue(compositeShader, locCompGrainBia, &grainBias,      SHADER_UNIFORM_FLOAT);

    {
        float sunDir[3] = {0.24f, 0.22f, -1.0f};
        float len = std::sqrt(sunDir[0]*sunDir[0] + sunDir[1]*sunDir[1] + sunDir[2]*sunDir[2]);
        sunDir[0] /= len; sunDir[1] /= len; sunDir[2] /= len;
        float sunColor[3] = {1.35f, 0.70f, 0.36f};
        float sunIntensity = SUN_INTENSITY;
        float envIntensity = ENV_INTENSITY;
        float aoStrength   = AO_STRENGTH;
        float shadowSoft   = SHADOW_SOFTNESS;
        float microDetail  = MICRO_DETAIL;
        float glarePower   = SUN_GLARE_POWER;
        float glareGain    = SUN_GLARE_GAIN;
        float floorBounceV = FLOOR_BOUNCE;

        SetShaderValue(sceneShader, locSunDir,       sunDir,       SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locSunColor,     sunColor,     SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locSunIntensity, &sunIntensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locEnvIntensity, &envIntensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locAoStrength,   &aoStrength,   SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locShadowSoft,   &shadowSoft,   SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locMicroDetail,  &microDetail,  SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locGlarePower,   &glarePower,   SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locGlareGain,    &glareGain,    SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locFloorBounce,  &floorBounceV, SHADER_UNIFORM_FLOAT);
    }

    ScaleGovernor gov;
    Gfx gfx;
    auto rebuildTargets = [&]() {
        gfx.Create(std::max(2, GetScreenWidth()), std::max(2, GetScreenHeight()), gov.Scale());
        float res[2]   = {(float)gfx.rtW, (float)gfx.rtH};
        float texel[2] = {1.0f / gfx.rtW, 1.0f / gfx.rtH};
        SetShaderValue(sceneShader, locRes, res, SHADER_UNIFORM_VEC2);
        SetShaderValue(brightShader, locBrightTexel, texel, SHADER_UNIFORM_VEC2);
    };
    rebuildTargets();

    std::mt19937 rng(2026);
    Particles parts;

    static constexpr std::array<float, 6> kSpeeds = {0.1f, 0.25f, 0.5f, 1.0f, 1.5f, 2.0f};
    static constexpr const char* kQualityNames[3] = {"Low", "Med", "High"};
    int   speedIdx = 3;
    int   quality  = 2;
    float time = 0.0f;
    bool  paused = false, showHUD = true, dustDone = false, scrubbing = false;
    int   camMode = 0;
    Vector3 prevTip = squareCurve(0.0f), prevHilt = prevTip;

    std::array<float, 120> frameGraph{};
    size_t graphIdx = 0;
    const float targetMs = 1000.0f / TARGET_FPS;

    while (!WindowShouldClose()) {
        const float rawDt = GetFrameTime();
        frameGraph[graphIdx++ % frameGraph.size()] = rawDt * 1000.0f;
        gov.Update(rawDt * 1000.0f, rawDt, targetMs);

        if (GetScreenWidth() != gfx.winW || GetScreenHeight() != gfx.winH || gov.Scale() != gfx.scale)
            rebuildTargets();

        const int winW = gfx.winW, winH = gfx.winH;

        if (IsKeyPressed(KEY_SPACE)) paused = !paused;
        if (IsKeyPressed(KEY_H))     showHUD = !showHUD;
        if (IsKeyPressed(KEY_C))     camMode = (camMode + 1) % 3;
        if (IsKeyPressed(KEY_Q))     quality = (quality + 1) % 3;
        if (IsKeyPressed(KEY_A))     gov.enabled = !gov.enabled;
        if (IsKeyPressed(KEY_F11))   ToggleBorderlessWindowed();
        if (IsKeyPressed(KEY_UP))    { gov.enabled = false; gov.Shift(+1); }
        if (IsKeyPressed(KEY_DOWN))  { gov.enabled = false; gov.Shift(-1); }
        if (IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT)) speedIdx = std::max(0, speedIdx - 1);
        if (IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD))      speedIdx = std::min((int)kSpeeds.size() - 1, speedIdx + 1);

        bool seeked = false;
        auto seekTo = [&](float t) {
            time = std::clamp(t, 0.0f, DURATION - 0.001f);
            parts.Clear();
            dustDone = time > T_SLAB_IMPACT + 0.5f;
            seeked = true;
        };
        const float seekStep = (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT)) ? 2.0f : 0.5f;
        if (IsKeyPressed(KEY_LEFT))  seekTo(time - seekStep);
        if (IsKeyPressed(KEY_RIGHT)) seekTo(time + seekStep);

        const Rectangle bar = {24.0f, (float)winH - 30.0f, (float)winW - 48.0f, 10.0f};
        if (showHUD) {
            Vector2 m = GetMousePosition();
            Rectangle hit = {bar.x, bar.y - 12.0f, bar.width, bar.height + 24.0f};
            if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && CheckCollisionPointRec(m, hit)) scrubbing = true;
            if (!IsMouseButtonDown(MOUSE_BUTTON_LEFT)) scrubbing = false;
            if (scrubbing) seekTo(std::clamp((m.x - bar.x) / bar.width, 0.0f, 1.0f) * DURATION);
        } else {
            scrubbing = false;
        }

        float simDt = 0.0f;
        if (!paused && !scrubbing)                   simDt = std::min(rawDt, 0.033f) * kSpeeds[speedIdx];
        else if (paused && IsKeyPressed(KEY_PERIOD)) simDt = 1.0f / 60.0f;
        time += simDt;

        if (IsKeyPressed(KEY_R) || time >= DURATION) {
            time = 0.0f;
            dustDone = false;
            parts.Clear();
            seeked = true;
        }

        const float p = std::clamp((time - T_CUT_START) / (T_CUT_END - T_CUT_START), 0.0f, 1.0f);
        const float progress = p * p * (3.0f - 2.0f * p);
        const Vector3 cut = squareCurve(progress);
        const float plunge  = smoothstep(0.0f, T_PLUNGE_END, time);
        const float retract = smoothstep(T_CUT_END, T_RETRACT_END, time);
        const float saberAlpha = 1.0f - retract;

        const Vector3 bladeDir = Vector3Normalize({0.26f + 0.05f * std::sin(time * 2.0f), -0.28f, 0.92f});
        const Vector3 cutPoint = {cut.x, cut.y, 0.0f};
        const Vector3 tip  = Vector3Subtract(cutPoint, Vector3Scale(bladeDir, 0.46f * plunge - retract * 1.45f));
        const Vector3 hilt = Vector3Add(cutPoint, Vector3Scale(bladeDir, 1.08f + retract * 0.55f));

        const float slabActive = (time >= T_SLAB_DETACH) ? 1.0f : 0.0f;
        const SlabState slab = ComputeSlab(time);
        const float trailAmt = (!seeked && time > T_CUT_START + 0.02f && time < T_CUT_END) ? saberAlpha : 0.0f;
        const float impactPulse = (time >= T_SLAB_IMPACT)
                                ? std::exp(-(time - T_SLAB_IMPACT) * 8.5f) : 0.0f;

        const float breathX = std::sin(time * 1.4f) * 0.018f;
        const float breathY = std::cos(time * 1.8f) * 0.014f;
        const float impactShake = (time > T_SLAB_IMPACT && time < T_SLAB_IMPACT + 0.65f)
                                ? std::exp(-(time - T_SLAB_IMPACT) * 5.2f) * 0.065f : 0.0f;
        const float cutShake = (time > T_CUT_START && time < T_CUT_END) ? 0.008f : 0.002f;
        const float shakeX = std::sin(time * 58.0f) * (cutShake + impactShake);
        const float shakeY = std::cos(time * 67.0f) * (cutShake + impactShake);

        Vector3 ro{}, target = {0.0f, 0.0f, 0.0f};
        if (camMode == 1) {
            ro = {cut.x * 0.55f - 0.18f + shakeX, cut.y * 0.55f + 0.08f + shakeY, 1.85f};
            target = {cut.x * 0.75f, cut.y * 0.75f, 0.0f};
        } else if (camMode == 2) {
            ro = {-0.55f + breathX + shakeX, 0.22f + breathY + shakeY, 3.95f};
            target = {0.0f, -0.10f, 0.0f};
        } else {
            const float toWide = smoothstep(T_CUT_END, T_SLAB_DETACH + 0.4f, time);
            const float dolly  = 3.30f - 0.45f * smoothstep(0.0f, T_CUT_END, time);
            Vector3 roCut  = {-0.32f + cut.x * 0.25f + breathX, 0.14f + cut.y * 0.20f + breathY, dolly};
            Vector3 roWide = {-0.22f + breathX, 0.08f + breathY, 3.95f};
            ro = Vector3Add(Vector3Lerp(roCut, roWide, toWide), {shakeX, shakeY, 0.0f});
            target = Vector3Lerp({cut.x * 0.35f, cut.y * 0.35f, 0.0f}, {0.0f, -0.18f, 0.0f}, toWide);
        }

        View view{};
        view.ro = ro;
        view.fwd = Vector3Normalize(Vector3Subtract(target, ro));
        view.right = Vector3Normalize(Vector3CrossProduct(view.fwd, {0.0f, 1.0f, 0.0f}));
        view.up = Vector3CrossProduct(view.right, view.fwd);
        view.w = gfx.rtW;
        view.h = gfx.rtH;

        float cutZ = 1.0f;
        Vector2 cutScr = project3D(cutPoint, view, cutZ);
        float cutUV[2] = {cutScr.x / gfx.rtW, 1.0f - cutScr.y / gfx.rtH};
        float sunZ = 1.0f;
        const Vector3 sunDirW = Vector3Normalize({0.24f, 0.22f, -1.0f});
        Vector2 sunScr = project3D(Vector3Add(view.ro, Vector3Scale(sunDirW, 60.0f)), view, sunZ);
        float sunUV[2] = {sunScr.x / gfx.rtW, 1.0f - sunScr.y / gfx.rtH};
        const float rayAmt = (sunZ > 0.05f) ? 0.42f * smoothstep(0.05f, 0.75f, slab.fall) : 0.0f;
        const float shimmerAmt = (time > T_CUT_START && time < T_RETRACT_END) ? saberAlpha : 0.0f;
        const float fade = smoothstep(0.0f, 0.35f, time) * (1.0f - smoothstep(DURATION - 0.45f, DURATION, time));
        const float reveal = smoothstep(0.10f, 0.90f, slab.fall);
        const float exposure = BASE_EXPOSURE * (1.0f - 0.14f * reveal);

        if (simDt > 0.0f) {
            if (time > T_CUT_START - 0.04f && time < T_CUT_END + 0.04f)
                parts.EmitCut(simDt, cut, p, rng);
            if (!dustDone && time >= T_SLAB_IMPACT) {
                dustDone = true;
                parts.EmitImpactDust(rng);
            }
            const int n = std::max(1, static_cast<int>(std::ceil(simDt * SIM_HZ)));
            for (int i = 0; i < n; ++i) parts.Step(simDt / n);
        }

        const float qf = static_cast<float>(quality);
        if (seeked) { prevTip = tip; prevHilt = hilt; }
        SetShaderValue(sceneShader, locTime,        &time,         SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locProg,        &progress,     SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locAlpha,       &saberAlpha,   SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locSlabAct,     &slabActive,   SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locSlabFall,    &slab.fall,    SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locImpactPulse, &impactPulse,  SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locSPos,        &slab.pos,     SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locSAng,        &slab.angle,   SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locExp,         &exposure,     SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locReveal,      &reveal,       SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locRo,          &view.ro,      SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locFwd,         &view.fwd,     SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locRight,       &view.right,   SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locUp,          &view.up,      SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locTip,         &tip,          SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locHilt,        &hilt,         SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locPrevTip,     &prevTip,      SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locPrevHilt,    &prevHilt,     SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locCutPt,       &cutPoint,     SHADER_UNIFORM_VEC3);
        SetShaderValue(sceneShader, locTrail,       &trailAmt,     SHADER_UNIFORM_FLOAT);
        SetShaderValue(sceneShader, locQuality,     &qf,           SHADER_UNIFORM_FLOAT);
        if (simDt > 0.0f) { prevTip = tip; prevHilt = hilt; }

        const float S = gfx.scale;
        BeginTextureMode(gfx.scene);
        ClearBackground(BLACK);
        BeginShaderMode(sceneShader);
        SetShaderValueTexture(sceneShader, locTexSurface, surfaceTex);
        DrawRectangle(0, 0, gfx.rtW, gfx.rtH, WHITE);
        EndShaderMode();

        BeginBlendMode(BLEND_ADDITIVE);
        for (const auto& s : parts.sparks) {
            float zH, zT;
            Vector2 pH = project3D(s.pos, view, zH);
            Vector2 pT = project3D(Vector3Subtract(s.pos, Vector3Scale(s.vel, 0.028f)), view, zT);
            if (zH <= 0.05f || zT <= 0.05f) continue;
            float a = std::clamp(1.0f - (s.life / s.maxLife), 0.0f, 1.0f);
            Color c = {255, static_cast<unsigned char>(130 + 125 * a),
                       static_cast<unsigned char>(35 + 190 * a * a),
                       static_cast<unsigned char>(255 * a)};
            DrawLineEx(pT, pH, (s.size * a + 0.5f) * S, c);
            DrawGlow(pH, (s.size * 2.2f + 2.5f) * (0.5f + a) * S, Fade(c, 0.45f * a));
        }
        for (const auto& d : parts.drips) {
            float zH, zT;
            Vector2 pH = project3D(d.pos, view, zH);
            Vector2 pT = project3D(Vector3Subtract(d.pos, Vector3Scale(d.vel, 0.040f)), view, zT);
            if (zH <= 0.05f || zT <= 0.05f) continue;
            float a = std::clamp(1.0f - (d.life / d.maxLife), 0.0f, 1.0f);
            Color c = {255, static_cast<unsigned char>(105 + 135 * a), 22, static_cast<unsigned char>(255 * a)};
            DrawLineEx(pT, pH, (2.2f * a + 0.7f) * S, c);
            DrawGlow(pH, (4.5f * a + 2.0f) * S, Fade(c, 0.42f * a));
        }
        for (const auto& eb : parts.embers) {
            float z;
            Vector2 pE = project3D(eb.pos, view, z);
            if (z <= 0.05f) continue;
            float frac = std::clamp(eb.life / eb.maxLife, 0.0f, 1.0f);
            float pulse = 0.65f + 0.35f * std::sin(eb.life * 14.0f + eb.phase);
            float a = (1.0f - frac) * pulse;
            Color c = {255, static_cast<unsigned char>(90 + 120 * (1.0f - frac)), 25,
                       static_cast<unsigned char>(255 * a)};
            DrawGlow(pE, (eb.size * 3.0f / std::max(z, 0.5f)) * S, Fade(c, 0.65f * a));
        }
        EndBlendMode();

        BeginBlendMode(BLEND_ALPHA);
        for (const auto& st : parts.smoke) {
            float z;
            Vector2 pS = project3D(st.pos, view, z);
            if (z <= 0.05f) continue;
            float a = std::sin(std::clamp(st.life / st.maxLife, 0.0f, 1.0f) * std::numbers::pi_v<float>) * 0.22f;
            DrawGlow(pS, (st.radius / z) * gfx.rtH * 0.72f, Color{225, 175, 145, static_cast<unsigned char>(255 * a)});
        }
        for (const auto& dp : parts.dust) {
            float z;
            Vector2 pD = project3D(dp.pos, view, z);
            if (z <= 0.05f) continue;
            float a = std::sin(std::clamp(dp.life / dp.maxLife, 0.0f, 1.0f) * std::numbers::pi_v<float>) * 0.32f;
            DrawGlow(pD, (dp.radius / z) * gfx.rtH * 0.72f, Color{195, 170, 150, static_cast<unsigned char>(255 * a)});
        }
        EndBlendMode();
        EndTextureMode();

        BeginTextureMode(gfx.b1A);
        ClearBackground(BLACK);
        BeginShaderMode(brightShader);
        DrawTexturePro(gfx.scene.texture, {0, 0, (float)gfx.scene.texture.width, -(float)gfx.scene.texture.height},
                       {0, 0, (float)gfx.b1A.texture.width, (float)gfx.b1A.texture.height}, {0, 0}, 0, WHITE);
        EndShaderMode();
        EndTextureMode();
        BlurPass(gfx.b1A, gfx.b1B, blurShader, locBlurDir);

        Downsample(gfx.b1A, gfx.b2A);
        BlurPass(gfx.b2A, gfx.b2B, blurShader, locBlurDir);
        Downsample(gfx.b2A, gfx.b3A);
        BlurPass(gfx.b3A, gfx.b3B, blurShader, locBlurDir);

        BeginDrawing();
        ClearBackground(BLACK);
        SetShaderValue(compositeShader, locCompTime,    &time,           SHADER_UNIFORM_FLOAT);
        SetShaderValue(compositeShader, locCompFall,    &slab.fall,      SHADER_UNIFORM_FLOAT);
        SetShaderValue(compositeShader, locCompCutUV,   cutUV,           SHADER_UNIFORM_VEC2);
        SetShaderValue(compositeShader, locCompShimmer, &shimmerAmt,     SHADER_UNIFORM_FLOAT);
        SetShaderValue(compositeShader, locCompFadeIn,  &fade,           SHADER_UNIFORM_FLOAT);
        SetShaderValue(compositeShader, locCompSunUV,   sunUV,           SHADER_UNIFORM_VEC2);
        SetShaderValue(compositeShader, locCompRayAmt,  &rayAmt,         SHADER_UNIFORM_FLOAT);
        BeginShaderMode(compositeShader);
        SetShaderValueTexture(compositeShader, locCompB1, gfx.b1A.texture);
        SetShaderValueTexture(compositeShader, locCompB2, gfx.b2A.texture);
        SetShaderValueTexture(compositeShader, locCompB3, gfx.b3A.texture);
        DrawTexturePro(gfx.scene.texture, {0, 0, (float)gfx.scene.texture.width, -(float)gfx.scene.texture.height},
                       {0, 0, (float)winW, (float)winH}, {0, 0}, 0, WHITE);
        EndShaderMode();

        if (showHUD) {
            static constexpr const char* camNames[3] = {"Auto", "Close-Up", "Wide"};
            DrawRectangleRounded({14, 12, 820, 56}, 0.2f, 6, Fade(BLACK, 0.45f));
            DrawText(TextFormat("%3d FPS (%.2f ms)  |  %s  |  Cam: %s  |  %.2fx %dx%d %s  |  Q: %s  |  Speed %.2gx",
                                GetFPS(), rawDt * 1000.0f, GetPhaseLabel(time), camNames[camMode],
                                gfx.scale, gfx.rtW, gfx.rtH, gov.enabled ? "(auto)" : "(manual)",
                                kQualityNames[quality], kSpeeds[speedIdx]),
                     26, 18, 17, Fade(RAYWHITE, 0.90f));
            DrawText("[SPACE] pause  [.] step  [</>] seek  [R] replay  [C] camera  [Q] quality  [A] auto-res  [UP/DN] scale  [-/=] speed  [F11] fullscreen",
                     26, 42, 12, Fade(RAYWHITE, 0.62f));

            const float gx = (float)winW - 262.0f, gy = 14.0f, gw = 240.0f, gh = 44.0f;
            DrawRectangleRounded({gx - 8, gy - 4, gw + 16, gh + 8}, 0.2f, 6, Fade(BLACK, 0.45f));
            for (size_t i = 0; i < frameGraph.size(); ++i) {
                float ms = frameGraph[(graphIdx + i) % frameGraph.size()];
                float hh = std::min(ms / (targetMs * 3.0f), 1.0f) * gh;
                Color c = ms <= targetMs * 1.1f ? Color{90, 220, 140, 220} : (ms <= targetMs * 2.0f ? Color{240, 200, 80, 220} : Color{240, 90, 80, 220});
                DrawRectangleRec({gx + i * (gw / frameGraph.size()), gy + gh - hh, gw / frameGraph.size() - 0.5f, hh}, c);
            }
            DrawLineEx({gx, gy + gh - gh / 3.0f}, {gx + gw, gy + gh - gh / 3.0f}, 1.0f, Fade(WHITE, 0.35f));

            DrawRectangleRounded(bar, 1.0f, 4, Fade(WHITE, 0.18f));
            DrawRectangleRounded({bar.x, bar.y, std::max(bar.height, bar.width * (time / DURATION)), bar.height}, 1.0f, 4, Fade(Color{80, 190, 255, 255}, 0.85f));
            for (float t : {T_CUT_START, T_CUT_END, T_RETRACT_END, T_SLAB_DETACH, T_SLAB_IMPACT})
                DrawRectangleRec({bar.x + bar.width * (t / DURATION) - 1.0f, bar.y - 3.0f, 2.0f, bar.height + 6.0f}, Fade(WHITE, 0.55f));
            DrawCircleV({bar.x + bar.width * (time / DURATION), bar.y + bar.height * 0.5f}, 7.0f, RAYWHITE);
        }
        EndDrawing();
    }

    gfx.Destroy();
    UnloadTexture(surfaceTex);
    UnloadTexture(gGlowTex);
    UnloadShader(sceneShader);
    UnloadShader(brightShader);
    UnloadShader(blurShader);
    UnloadShader(compositeShader);
    CloseWindow();
    return 0;
}