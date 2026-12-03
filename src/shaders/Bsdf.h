#pragma once
// ============================================================================
//  Principled (Disney-style) BSDF for UsdPreviewSurface materials
//    - Lambert diffuse            (dielectric base)
//    - GGX specular, VNDF sampled (metal / dielectric Fresnel, Schlick)
//    - GGX clearcoat              (F0 = 0.04)
//    - Transmission (UsdPreviewSurface: weight = 1 - opacity, with ior and roughness)
//        thin + smooth : delta reflection / straight-through (null-scattering) transmission,
//                        so sunlight passes panes cleanly and shadow rays see through them
//        thin + rough  : GGX reflection + mirrored GGX transmission through the sheet
//                        (frosted panes, translucent curtains)
//        solid + smooth: delta Fresnel reflection / Snell refraction, total internal reflection
//        solid + rough : GGX microfacet reflection / refraction (Walter et al. 2007)
//  All directions are in the local shading frame (z = shading normal).
// ============================================================================
#include "shaders/DeviceMath.h"

namespace gpt {

struct ShadingMaterial {
    float3 baseColor;
    float3 emission;
    float  metallic;
    float  alpha;        // GGX alpha = roughness^2 (clamped)
    float  ior;
    float  transmission; // transmission weight in [0,1] (thin or solid)
    float  clearcoat;
    float  ccAlpha;
    float  opacity;
    bool   solid;        // transmission refracts (solid object) instead of crossing a thin sheet
    float  eta;          // solid: n_transmitted / n_incident for this hit (ior entering, 1/ior leaving)
};

struct BsdfSample {
    float3 wi;          // local
    float3 weight;      // f * |cos| / pdf  (or delta weight)
    float  pdf;         // continuous pdf, 0 for delta events
    bool   isDelta;
    bool   passThrough; // smooth thin transmission straight through (null-scattering event)
    bool   refracted;   // solid refraction: wi is on the opposite side of the surface
    bool   transmitted; // rough thin transmission: wi is on the opposite side (non-delta)
    bool   noMis;       // rough solid refraction: never sampled by NEE, so no MIS weighting
    bool   wide;        // sampled from a wide lobe (see wideLobe())
};

// ---- Fresnel ------------------------------------------------------------------
GPT_INLINE float schlickWeight(float cosTheta) {
    const float m = saturate(1.0f - cosTheta);
    const float m2 = m * m;
    return m2 * m2 * m;
}
GPT_INLINE float3 fresnelSchlick(float3 f0, float cosTheta) { return f0 + (f3(1.0f) - f0) * schlickWeight(cosTheta); }
GPT_INLINE float  fresnelSchlick(float f0, float cosTheta) { return f0 + (1.0f - f0) * schlickWeight(cosTheta); }

// Exact unpolarised dielectric Fresnel reflectance, eta = n_t / n_i.
GPT_INLINE float fresnelDielectric(float cosI, float eta) {
    cosI = saturate(cosI);
    const float sin2T = (1.0f - cosI * cosI) / (eta * eta);
    if (sin2T >= 1.0f) return 1.0f;
    const float cosT = sqrtf(1.0f - sin2T);
    const float rs = (cosI - eta * cosT) / (cosI + eta * cosT);
    const float rp = (eta * cosI - cosT) / (eta * cosI + cosT);
    return 0.5f * (rs * rs + rp * rp);
}

// Thin slab with infinite internal reflections: R' = 2R / (1 + R).
GPT_INLINE float thinSlabReflectance(float cosI, float ior) {
    const float r = fresnelDielectric(cosI, ior);
    return 2.0f * r / (1.0f + r);
}

GPT_INLINE float f0FromIor(float ior) {
    const float r = (ior - 1.0f) / (ior + 1.0f);
    return r * r;
}

// ---- GGX / Trowbridge-Reitz ----------------------------------------------------
GPT_INLINE float ggxD(float3 h, float alpha) {
    const float a2 = alpha * alpha;
    const float d  = h.z * h.z * (a2 - 1.0f) + 1.0f;
    return a2 / (kPi * d * d);
}
GPT_INLINE float ggxLambda(float3 w, float alpha) {
    const float cos2 = w.z * w.z;
    if (cos2 <= 0.0f) return 0.0f;
    const float tan2 = fmaxf(1.0f - cos2, 0.0f) / cos2;
    return 0.5f * (-1.0f + sqrtf(1.0f + alpha * alpha * tan2));
}
GPT_INLINE float ggxG1(float3 w, float alpha) { return 1.0f / (1.0f + ggxLambda(w, alpha)); }
GPT_INLINE float ggxG2(float3 wo, float3 wi, float alpha) {
    return 1.0f / (1.0f + ggxLambda(wo, alpha) + ggxLambda(wi, alpha));
}

// Visible-normal sampling (Heitz 2018, "Sampling the GGX Distribution of Visible Normals").
GPT_INLINE float3 sampleGgxVndf(float3 wo, float alpha, float2 u) {
    const float3 vh = normalize(make_float3(alpha * wo.x, alpha * wo.y, wo.z));
    const float lensq = vh.x * vh.x + vh.y * vh.y;
    const float3 t1 = lensq > 0.0f ? make_float3(-vh.y, vh.x, 0.0f) * rsqrtf(lensq) : make_float3(1.f, 0.f, 0.f);
    const float3 t2 = cross(vh, t1);
    const float r   = sqrtf(u.x);
    const float phi = kTwoPi * u.y;
    const float p1  = r * cosf(phi);
    float       p2  = r * sinf(phi);
    const float s   = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1)) + s * p2;
    const float3 nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1 - p2 * p2));
    return normalize(make_float3(alpha * nh.x, alpha * nh.y, fmaxf(1e-6f, nh.z)));
}

// pdf of a reflected direction generated by VNDF sampling.
GPT_INLINE float ggxReflectionPdf(float3 wo, float3 h, float alpha) {
    if (wo.z <= 0.0f) return 0.0f;
    return ggxG1(wo, alpha) * ggxD(h, alpha) / (4.0f * wo.z);
}

GPT_INLINE float3 sampleCosineHemisphere(float2 u) {
    const float r = sqrtf(u.x);
    const float phi = kTwoPi * u.y;
    return make_float3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.0f, 1.0f - u.x)));
}

// ---- Lobe weights ----------------------------------------------------------------
struct LobeProbs {
    float diffuse, specular, clearcoat, glass;
    float coatAtten;  // energy left for layers below the clearcoat
};

GPT_INLINE LobeProbs computeLobeProbs(const ShadingMaterial& m, float cosO) {
    LobeProbs p;
    const float wTrans   = (1.0f - m.metallic) * m.transmission;
    const float wDiffuse = (1.0f - m.metallic) * (1.0f - m.transmission);
    const float3 f0      = lerp(f3(f0FromIor(m.ior)), m.baseColor, m.metallic);
    p.coatAtten  = 1.0f - m.clearcoat * fresnelSchlick(0.04f, cosO);
    p.diffuse    = wDiffuse * luminance(m.baseColor) * p.coatAtten;
    p.specular   = (1.0f - wTrans) * fmaxf(luminance(fresnelSchlick(f0, cosO)), 0.1f) * p.coatAtten;
    p.clearcoat  = m.clearcoat * fresnelSchlick(0.04f, cosO);
    p.glass      = wTrans * p.coatAtten;
    const float sum = p.diffuse + p.specular + p.clearcoat + p.glass;
    if (sum <= 0.0f) {
        p.diffuse = 1.0f; p.specular = p.clearcoat = p.glass = 0.0f;
    } else {
        const float inv = 1.0f / sum;
        p.diffuse *= inv; p.specular *= inv; p.clearcoat *= inv; p.glass *= inv;
    }
    return p;
}

// Transmission is treated as smooth (delta) below this GGX alpha (roughness ~0.1).
constexpr float kRoughTransmissionAlpha = 0.01f;

GPT_INLINE float transmissionWeight(const ShadingMaterial& m) { return (1.0f - m.metallic) * m.transmission; }
GPT_INLINE bool  roughTransmission(const ShadingMaterial& m) {
    return transmissionWeight(m) > 0.0f && m.alpha >= kRoughTransmissionAlpha;
}
// Rough thin transmission scatters light through the sheet: next-event estimation must
// also sample lights on the far side.
GPT_INLINE bool transmitsThroughSheet(const ShadingMaterial& m) { return roughTransmission(m) && !m.solid; }

// Shadow rays pass straight through thin sheets up to this GGX alpha (roughness 0.5):
// clear and frosted panes, but not diffusing fabric such as a curtain (roughness ~1).
// For a frosted sheet this is an approximation - the light that reaches the far side is
// spread over a cone a few degrees wide, which a straight shadow ray ignores - but it lets
// next-event estimation find the sun through a small frosted window instead of waiting for
// a BSDF path to hit the sun through it.
//
// The approximation is only used where the blur doesn't matter: for the receiver's WIDE
// lobes (diffuse, or GGX at least as rough as the sheet threshold).  Light through a frosted
// sheet is split between the two routes with one-sample MIS over the receiver's lobes:
//   * NEE through the sheet is weighted by pdfWide / pdf (the wide lobes' share);
//   * a BSDF sample from a wide lobe that then scatters through the sheet doesn't collect
//     the lights behind it (tracePath: sheetsCovered / lightsCovered); one from a narrow
//     (glossy) lobe follows the sheet's exact scattering, so a glossy floor still reflects
//     the frosted glow.
constexpr float kShadowSheetAlpha = 0.25f;
GPT_INLINE bool wideLobe(float alpha) { return alpha >= kShadowSheetAlpha; }
GPT_INLINE bool shadowPassesSheet(const ShadingMaterial& m) {
    return !m.solid && transmissionWeight(m) > 0.0f && m.alpha <= kShadowSheetAlpha;
}
// ... and of those, the ones that really scatter (frosted): NEE through them is weighted
// by the receiver's wide-lobe share instead of MIS.
GPT_INLINE bool scatteringShadowSheet(const ShadingMaterial& m) { return shadowPassesSheet(m) && roughTransmission(m); }

// Does the material have any non-delta lobe (=> next-event estimation is useful)?
GPT_INLINE bool hasContinuousLobes(const ShadingMaterial& m) {
    return transmissionWeight(m) < 0.999f || m.clearcoat > 0.0f || roughTransmission(m);
}

// ---- Evaluation of the continuous part -------------------------------------------
// Returns f(wo, wi) (without cosine) and the mixture pdf of the continuous lobes, and
// optionally the part of that pdf contributed by wide lobes (wideLobe()).
// wi below the surface (wi.z < 0) only has a value for rough thin transmission.
GPT_INLINE float3 evalBsdf(const ShadingMaterial& m, float3 wo, float3 wi, float& pdf, float* pdfWide = nullptr) {
    pdf = 0.0f;
    if (pdfWide) *pdfWide = 0.0f;
    if (wo.z <= 0.0f || wi.z == 0.0f) return f3(0.0f);

    const LobeProbs lp = computeLobeProbs(m, wo.z);
    const float wTrans   = transmissionWeight(m);
    const bool  rough    = roughTransmission(m);

    if (wi.z < 0.0f) {
        if (!rough || m.solid) return f3(0.0f);
        // Rough thin transmission: the GGX reflection lobe mirrored through the sheet.
        const float3 wm  = make_float3(wi.x, wi.y, -wi.z);
        const float3 h   = normalize(wo + wm);
        const float  F   = fresnelDielectric(fmaxf(dot(wo, h), 0.0f), m.ior);
        const float  D   = ggxD(h, m.alpha);
        const float  G   = ggxG2(wo, wm, m.alpha);
        pdf = lp.glass * (1.0f - F) * ggxReflectionPdf(wo, h, m.alpha);
        if (pdfWide && wideLobe(m.alpha)) *pdfWide = pdf;
        return m.baseColor * (lp.coatAtten * wTrans * (1.0f - F) * D * G / (4.0f * wo.z * wm.z));
    }

    const float wDiffuse = (1.0f - m.metallic) * (1.0f - m.transmission);
    const float f0d      = f0FromIor(m.ior);
    const float3 f0      = lerp(f3(f0d), m.baseColor, m.metallic);

    const float3 h   = normalize(wo + wi);
    const float  woh = fmaxf(dot(wo, h), 0.0f);

    // Diffuse (reduced by the specular Fresnel at the view angle).
    const float3 fd = m.baseColor * (kInvPi * wDiffuse * (1.0f - fresnelSchlick(f0d, wo.z)));

    // Base GGX specular.
    float3 fs = f3(0.0f);
    if (wTrans < 1.0f) {
        const float  D = ggxD(h, m.alpha);
        const float  G = ggxG2(wo, wi, m.alpha);
        const float3 F = fresnelSchlick(f0, woh);
        fs = F * ((1.0f - wTrans) * D * G / (4.0f * wo.z * wi.z));
    }

    // Rough transmission's reflection part (dielectric Fresnel on the microfacet).
    float3 fg = f3(0.0f);
    float  pdfGlass = 0.0f;
    if (rough) {
        const float F = fresnelDielectric(woh, m.solid ? m.eta : m.ior);
        const float D = ggxD(h, m.alpha);
        const float G = ggxG2(wo, wi, m.alpha);
        fg = f3(wTrans * F * D * G / (4.0f * wo.z * wi.z));
        pdfGlass = F * ggxReflectionPdf(wo, h, m.alpha);
    }

    // Clearcoat.
    float3 fc = f3(0.0f);
    float  pdfCoat = 0.0f;
    if (m.clearcoat > 0.0f) {
        const float D = ggxD(h, m.ccAlpha);
        const float G = ggxG2(wo, wi, m.ccAlpha);
        const float F = fresnelSchlick(0.04f, woh);
        fc = f3(m.clearcoat * D * G * F / (4.0f * wo.z * wi.z));
        pdfCoat = ggxReflectionPdf(wo, h, m.ccAlpha);
    }

    const float pDiffuse = lp.diffuse * (wi.z * kInvPi);
    const float pBase    = lp.specular * ggxReflectionPdf(wo, h, m.alpha) + lp.glass * pdfGlass;
    const float pCoat    = lp.clearcoat * pdfCoat;
    pdf = pDiffuse + pBase + pCoat;
    if (pdfWide)
        *pdfWide = pDiffuse + (wideLobe(m.alpha) ? pBase : 0.0f) + (wideLobe(m.ccAlpha) ? pCoat : 0.0f);
    return (fd + fs + fg) * lp.coatAtten + fc;
}

// ---- Sampling ----------------------------------------------------------------------
GPT_INLINE bool sampleBsdf(const ShadingMaterial& m, float3 wo, float uLobe, float2 u, BsdfSample& s) {
    s.isDelta = false;
    s.passThrough = false;
    s.refracted = false;
    s.transmitted = false;
    s.noMis = false;
    s.wide  = false;
    if (wo.z <= 0.0f) return false;

    const LobeProbs lp = computeLobeProbs(m, wo.z);

    auto finishContinuous = [&](float3 wi, bool wide) {
        s.wide = wide;
        float pdf;
        const float3 f = evalBsdf(m, wo, wi, pdf);
        if (pdf <= 0.0f) return false;
        s.wi     = wi;
        s.pdf    = pdf;
        s.weight = f * (fabsf(wi.z) / pdf);
        return isFinite3(s.weight);
    };

    if (uLobe < lp.glass) {
        const float wTrans = transmissionWeight(m);
        const float scale  = lp.coatAtten * wTrans / lp.glass;

        if (roughTransmission(m)) {
            // Microfacet transmission: pick a visible GGX normal, then reflect or transmit
            // with the dielectric Fresnel term of that microfacet.
            const float  uBranch = uLobe / lp.glass;
            const float3 h   = sampleGgxVndf(wo, m.alpha, u);
            const float  woh = dot(wo, h);
            if (woh <= 0.0f) return false;
            const float eta = m.solid ? m.eta : m.ior;
            const float F   = fresnelDielectric(woh, eta);
            if (uBranch < F) {
                const float3 wi = reflect(-wo, h);
                if (wi.z <= 0.0f) return false;
                return finishContinuous(wi, wideLobe(m.alpha));
            }
            if (!m.solid) {
                // Thin sheet: the reflected microfacet direction mirrored to the far side.
                const float3 wr = reflect(-wo, h);
                if (wr.z <= 0.0f) return false;
                s.transmitted = true;
                return finishContinuous(make_float3(wr.x, wr.y, -wr.z), wideLobe(m.alpha));
            }
            // Solid: Snell refraction through the microfacet (Walter et al. 2007).  With VNDF
            // sampling and branch probability (1 - F) the weight reduces to G2 / G1.
            const float inv   = 1.0f / eta;
            const float cosT2 = 1.0f - inv * inv * (1.0f - woh * woh);
            if (cosT2 <= 0.0f) return false;  // total internal reflection (F == 1 already reflects)
            const float3 wi = normalize(-wo * inv + h * (inv * woh - sqrtf(cosT2)));
            if (wi.z >= 0.0f) return false;
            const float g = ggxG2(wo, wi, m.alpha) / ggxG1(wo, m.alpha);
            s.wi        = wi;
            s.pdf       = 0.0f;
            s.weight    = m.baseColor * (scale * g / (eta * eta));  // (n_i / n_t)^2 radiance scaling
            s.refracted = true;
            s.noMis     = true;
            return isFinite3(s.weight);
        }

        if (m.solid) {
            // Smooth solid dielectric: Fresnel-weighted choice between mirror reflection and
            // Snell refraction (eta = n_t / n_i).  fresnelDielectric() returns 1 beyond the
            // critical angle, so total internal reflection falls out naturally.
            const float eta  = m.eta;
            const float cosI = wo.z;
            const float F    = fresnelDielectric(cosI, eta);
            s.isDelta = true;
            s.pdf     = 0.0f;
            if (u.x < F) {
                s.wi     = make_float3(-wo.x, -wo.y, wo.z);
                s.weight = f3(scale);
            } else {
                const float sin2T = (1.0f - cosI * cosI) / (eta * eta);
                const float cosT  = sqrtf(fmaxf(0.0f, 1.0f - sin2T));
                s.wi = make_float3(-wo.x / eta, -wo.y / eta, -cosT);
                // Radiance is scaled by (n_i / n_t)^2 across the interface (cancels on exit).
                s.weight    = m.baseColor * (scale / (eta * eta));
                s.refracted = true;
            }
            return true;
        }

        // Smooth thin sheet: delta reflection or straight-through transmission.
        const float R = thinSlabReflectance(wo.z, m.ior);
        s.isDelta = true;
        s.pdf = 0.0f;
        if (u.x < R) {
            s.wi = make_float3(-wo.x, -wo.y, wo.z);
            s.weight = f3(scale);
        } else {
            s.wi = -wo;
            s.weight = m.baseColor * scale;
            s.passThrough = true;
        }
        return true;
    }
    uLobe -= lp.glass;

    float3 wi;
    bool   wide;
    if (uLobe < lp.diffuse) {
        wi   = sampleCosineHemisphere(u);
        wide = true;
    } else if (uLobe < lp.diffuse + lp.specular) {
        const float3 h = sampleGgxVndf(wo, m.alpha, u);
        wi   = reflect(-wo, h);
        wide = wideLobe(m.alpha);
    } else {
        const float3 h = sampleGgxVndf(wo, m.ccAlpha, u);
        wi   = reflect(-wo, h);
        wide = wideLobe(m.ccAlpha);
    }
    if (wi.z <= 0.0f) return false;
    return finishContinuous(wi, wide);
}

// Shadow-ray transmittance of a smooth thin sheet (the opaque fraction blocks).
GPT_INLINE float3 thinTransmittance(const ShadingMaterial& m, float cosI) {
    const float T = 1.0f - thinSlabReflectance(fabsf(cosI), m.ior);
    return m.baseColor * (transmissionWeight(m) * T * (1.0f - m.clearcoat * fresnelSchlick(0.04f, fabsf(cosI))));
}

}  // namespace gpt
