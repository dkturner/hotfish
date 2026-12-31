// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <hotfish/shaders/graph.hpp>
#include <optional>

namespace hotfish::shader {

class PbrBuilder;
/// Called synchronously while wiring the graph. No callback is retained by the shader.
using PbrModifier = std::function<void(PbrBuilder&)>;

/// World-space values valid inside one sumLights expression. Radiance includes
/// distance and cone attenuation, but excludes visibility and the surface cosine.
struct LightSample {
    OutputRef<Vec3f> direction, radiance;
    OutputRef<float> visibility, cosine;
};

/// Fragment operations on an ordinary ShaderGraph. Colours are linear vec3 values.
/// Microfacet distributions and visibility take alpha (squared perceptual roughness).
class Fragment {
public:
    using F = OutputRef<float>;
    using V = OutputRef<Vec3f>;
    ShaderGraph& graph;
    explicit Fragment(ShaderGraph& graph) : graph(graph) {}

    HOTFISH_PUBLIC V view() const;
    /// Project a world point to top-left-origin texture coordinates for an earlier scene pass.
    HOTFISH_PUBLIC OutputRef<Vec2f> screenUV(V position) const;
    HOTFISH_PUBLIC V splat(F value) const;
    HOTFISH_PUBLIC V rgb(OutputRef<RGB> color) const;
    HOTFISH_PUBLIC V rgb(OutputRef<RGBA> color) const;
    HOTFISH_PUBLIC OutputRef<RGBA> rgba(V color, F alpha) const;
    HOTFISH_PUBLIC V tangent(V normal, V axis, F rotation) const;
    HOTFISH_PUBLIC V uvTangent(V normal, OutputRef<Vec2f> uv) const;
    HOTFISH_PUBLIC V halfVector(V view, V light) const;
    HOTFISH_PUBLIC V lambert(V color) const;
    HOTFISH_PUBLIC V burley(V color, F roughness, F nv, F nl, F vh) const;
    HOTFISH_PUBLIC V orenNayar(V color, F sigma, F nv, F nl, F lv) const;
    HOTFISH_PUBLIC F ggx(F nh, F alpha) const;
    HOTFISH_PUBLIC F smithGGX(F nv, F nl, F alpha) const;
    HOTFISH_PUBLIC F anisotropicGGX(V normal, V tangent, V half, F ax, F ay) const;
    HOTFISH_PUBLIC F anisotropicSmith(V normal, V tangent, V view, V light, F ax, F ay) const;
    HOTFISH_PUBLIC F charlie(F nh, F roughness) const;
    HOTFISH_PUBLIC F ashikhmin(F nv, F nl) const;
    HOTFISH_PUBLIC F gtr1(F nh, F alpha) const;
    HOTFISH_PUBLIC V schlick(V f0, F cosine) const;
    HOTFISH_PUBLIC F dielectric(F cosine, F from, F to) const;
    HOTFISH_PUBLIC V conductor(F cosine, V eta, V extinction) const;
    HOTFISH_PUBLIC V irradiance(V normal) const;
    HOTFISH_PUBLIC V radiance(V direction, F roughness) const;
    HOTFISH_PUBLIC OutputRef<Vec2f> brdfLookup(F nv, F roughness) const;
    HOTFISH_PUBLIC V environmentSpecular(V reflection, F nv, F roughness, V f0) const;
    HOTFISH_PUBLIC F ambientVisibility(V normal) const;
    HOTFISH_PUBLIC V refract(V incident, V normal, F eta) const;
    HOTFISH_PUBLIC V beerLambert(V color, F distance, F pathLength) const;

    /// Build the body once. Only expressions depending on the sample run per light.
    /// The caller supplies the entire contribution, including any cosine and visibility.
    HOTFISH_PUBLIC V sumLights(V normal, const std::function<V(LightSample)>& body) const;

    /// Finish a configured material. Set its inputs before calling this function.
    HOTFISH_PUBLIC OutputRef<RGBA> pbr(PhysicallyBasedMaterial& material,
                                       const std::vector<PbrModifier>& modifiers = {}) const;
    HOTFISH_PUBLIC PbrModifier anisotropy(F strength, F rotation, V tangent) const;
    HOTFISH_PUBLIC PbrModifier sheen(V color, F roughness, F weight) const;
    HOTFISH_PUBLIC PbrModifier clearcoat(F weight, F roughness, F ior) const;
    /// Thin dielectric transmission. Supply incident radiance to override the refracted environment.
    HOTFISH_PUBLIC PbrModifier transmission(F weight, std::optional<V> incident = {}) const;
    HOTFISH_PUBLIC PbrModifier absorption(V color, F distance, F pathLength) const;
};

/// A transient set of graph pins for the metallic-roughness model. Modifiers can
/// read and replace individual expressions. Direct terms are BRDFs, indirect
/// terms are radiance. The builder applies incident light and shadows once.
class PbrBuilder {
    friend class Fragment;
    friend void expandPbr(ShaderGraph&, PhysicallyBasedMaterial&);
    using V = Fragment::V;
    using F = Fragment::F;
    PbrBuilder(ShaderGraph&, PhysicallyBasedMaterial&);
    void finish(PhysicallyBasedMaterial&);
    bool replacedSpecular = false, layered = false;
    V throughput;
    std::optional<V> transmitted;

public:
    ShaderGraph& graph;
    const V normal, view, baseColor;
    const F roughness, metallic, ior, microfacetAlpha;
    const LightSample light;
    const V halfVector, f0;
    const F nv, nh, vh;
    V diffuse, specular, indirectDiffuse, indirectSpecular, emission;

    /// Install a different base specular response before applying any layers.
    HOTFISH_PUBLIC void replaceSpecular(V reflection, V environment);
    /// Replace a fraction of diffuse reflection with transmitted radiance.
    HOTFISH_PUBLIC void transmit(F weight, V radiance);
    /// Filter transmitted light, independently of modifier order.
    void attenuate(V filter) { throughput = throughput * filter; }
    /// Apply an ordered outer layer to both direct and environment lighting.
    HOTFISH_PUBLIC void layer(V reflection, V attenuation, V environment, V environmentAttenuation);
    void addEmission(V color) { emission = emission + color; }
};

}  // namespace hotfish::shader
