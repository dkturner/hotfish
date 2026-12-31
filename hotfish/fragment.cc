// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "fragment.hpp"

namespace hotfish::shader {
namespace {
using F = Fragment::F;
using V = Fragment::V;

// Keep shader spellings private. Public functions below own the typed signatures.
template <class Result, class... Args>
OutputRef<Result> call(ShaderGraph& graph, std::string_view name, OutputRef<Args>... args) {
    if (((args->node()->owner() != &graph) || ...))
        throw std::invalid_argument("fragment inputs belong to different graphs");
    auto* op = graph.add<FragmentOp>(name);
    size_t index = 0;
    ((op->argument<Args>("arg" + std::to_string(index++)) = args.output), ...);
    return op->result<Result>();
}

// Share one source with the G-buffer writer, including implicit bindings and
// default values. The bridge also converts RGB pins to numeric vec3 expressions.
template <class T>
auto surfaceInput(ShaderGraph& graph, Input<T>& input) {
    using R = std::conditional_t<std::is_same_v<T, RGB>, Vec3f, T>;
    FragmentOp* op = graph.add<FragmentOp>(glType<R>().baseType);
    auto& arg = op->argument<T>(input.name(), input.defaultValue());
    if (auto* source = input.source())
        graph.link(source, &arg);
    else if (input.binding())
        arg = *input.binding();
    auto result = op->result<R>();
    graph.link(result.output, &input);
    return result;
}

V shadingNormal(ShaderGraph& g, PhysicallyBasedMaterial& m) {
    using Facing = PhysicallyBasedMaterial::Facing;
    V n = m.facing != Facing::AsSupplied && !m.normal.source() && !m.normal.binding()
              ? g.add<FragmentOp>("geometricNormal(xVertexPosition, mat3(pc.model))", FragmentOp::Variable)
                    ->result<Vec3f>()
              : surfaceInput(g, m.normal);
    if (m.facing == Facing::TwoSided)
        n = call<Vec3f>(g, "hfFacingNormal", n,
                        g.add<FragmentOp>("determinant(mat3(pc.model))", FragmentOp::Variable)->result<float>());
    return g.intrinsic<Vec3f>(Intrinsic::normalize, n);
}

LightSample beginLights(ShaderGraph& g, V normal) {
    if (normal->node()->owner() != &g) throw std::invalid_argument("normal belongs to another graph");
    auto* light = g.add<FragmentOp>("Light sample", FragmentOp::Light);
    light->argument<Vec3f>("normal") = normal;
    return {light->result<Vec3f>("direction"), light->result<Vec3f>("radiance"), light->result<float>("visibility"),
            light->result<float>("cosine")};
}

V endLights(ShaderGraph& g, LightSample light, V contribution) {
    if (contribution->node()->owner() != &g) throw std::invalid_argument("light result belongs to another graph");
    auto* sum = g.add<FragmentOp>("Sum lights", FragmentOp::Sum);
    sum->argument<Vec3f>("scope") = light.direction;
    sum->argument<Vec3f>("contribution") = contribution;
    return sum->result<Vec3f>();
}

F unit(ShaderGraph& g, F x) { return g.intrinsic<float>(Intrinsic::clamp, x, 0.f, 1.f); }
V reflection(ShaderGraph& g, V n, V v) { return g.intrinsic<Vec3f>(Intrinsic::reflect, g.k(Vec3f(0)) - v, n); }
F roughnessAlpha(ShaderGraph& g, F roughness) {
    auto r = g.intrinsic<float>(Intrinsic::clamp, roughness, .04f, 1.f);
    return r * r;
}
}  // namespace

V Fragment::view() const { return graph.add<FragmentOp>("V", FragmentOp::Variable)->result<Vec3f>(); }
OutputRef<Vec2f> Fragment::screenUV(V position) const { return call<Vec2f>(graph, "hfScreenUV", position); }
V Fragment::splat(F v) const { return call<Vec3f>(graph, "vec3", v); }
V Fragment::rgb(OutputRef<RGB> c) const { return call<Vec3f>(graph, "vec3", c); }
V Fragment::rgb(OutputRef<RGBA> c) const { return call<Vec3f>(graph, "vec3", c); }
OutputRef<RGBA> Fragment::rgba(V c, F a) const { return call<RGBA>(graph, "vec4", c, a); }
V Fragment::tangent(V n, V axis, F rotation) const { return call<Vec3f>(graph, "hfTangent", n, axis, rotation); }
V Fragment::uvTangent(V n, OutputRef<Vec2f> uv) const {
    return call<Vec3f>(graph, "hfUvTangent", graph.worldPosition(), n, uv);
}
V Fragment::halfVector(V v, V l) const { return call<Vec3f>(graph, "hfHalfVector", v, l); }
V Fragment::lambert(V c) const { return call<Vec3f>(graph, "diffuseLambert", c); }
V Fragment::burley(V c, F r, F nv, F nl, F vh) const { return call<Vec3f>(graph, "hfBurley", c, r, nv, nl, vh); }
V Fragment::orenNayar(V c, F s, F nv, F nl, F lv) const { return call<Vec3f>(graph, "hfOrenNayar", c, s, nv, nl, lv); }
F Fragment::ggx(F nh, F a) const { return call<float>(graph, "D_GGX", nh, a); }
F Fragment::smithGGX(F nv, F nl, F a) const { return call<float>(graph, "V_SmithGGXCorrelated", nv, nl, a); }
F Fragment::anisotropicGGX(V n, V t, V h, F ax, F ay) const {
    return call<float>(graph, "hfAnisotropicGGX", n, t, h, ax, ay);
}
F Fragment::anisotropicSmith(V n, V t, V v, V l, F ax, F ay) const {
    return call<float>(graph, "hfAnisotropicSmith", n, t, v, l, ax, ay);
}
F Fragment::charlie(F nh, F r) const { return call<float>(graph, "hfCharlie", nh, r); }
F Fragment::ashikhmin(F nv, F nl) const { return call<float>(graph, "hfAshikhmin", nv, nl); }
F Fragment::gtr1(F nh, F a) const { return call<float>(graph, "hfGtr1", nh, a); }
V Fragment::schlick(V f0, F cosine) const { return call<Vec3f>(graph, "F_Schlick", f0, cosine); }
F Fragment::dielectric(F c, F from, F to) const { return call<float>(graph, "hfDielectric", c, from, to); }
V Fragment::conductor(F c, V eta, V k) const { return call<Vec3f>(graph, "hfConductor", c, eta, k); }
V Fragment::irradiance(V n) const { return call<Vec3f>(graph, "hfIrradiance", n); }
V Fragment::radiance(V d, F r) const { return call<Vec3f>(graph, "hfRadiance", d, r); }
OutputRef<Vec2f> Fragment::brdfLookup(F nv, F r) const { return call<Vec2f>(graph, "hfBrdf", nv, r); }
F Fragment::ambientVisibility(V n) const { return call<float>(graph, "hfAmbientVisibility", graph.worldPosition(), n); }
V Fragment::refract(V i, V n, F eta) const { return call<Vec3f>(graph, "refract", i, n, eta); }
V Fragment::beerLambert(V c, F d, F path) const { return call<Vec3f>(graph, "hfBeerLambert", c, d, path); }
V Fragment::environmentSpecular(V direction, F nv, F r, V f0) const {
    auto* lut = graph.add<Vec2Split>();
    lut->xy = brdfLookup(nv, r);
    return radiance(direction, r) * (f0 * splat(&lut->x) + splat(&lut->y));
}
V Fragment::sumLights(V normal, const std::function<V(LightSample)>& body) const {
    auto sample = beginLights(graph, normal);
    return endLights(graph, sample, body(sample));
}

PbrBuilder::PbrBuilder(ShaderGraph& g, PhysicallyBasedMaterial& m)
    : throughput(g.k(Vec3f(1))),
      graph(g),
      normal(shadingNormal(g, m)),
      view(Fragment(g).view()),
      baseColor(surfaceInput(g, m.baseColor)),
      roughness(surfaceInput(g, m.roughness)),
      metallic(surfaceInput(g, m.metallic)),
      ior(surfaceInput(g, m.IOR)),
      microfacetAlpha(roughnessAlpha(g, roughness)),
      light(beginLights(g, normal)),
      halfVector(Fragment(g).halfVector(view, light.direction)),
      f0(call<Vec3f>(g, "mix", Fragment(g).splat(call<float>(g, "hfF0", ior)), baseColor, metallic)),
      nv(unit(g, g.dot(normal, view))),
      nh(unit(g, g.dot(normal, halfVector))),
      vh(unit(g, g.dot(view, halfVector))),
      diffuse(nullptr),
      specular(nullptr),
      indirectDiffuse(nullptr),
      indirectSpecular(nullptr),
      emission(surfaceInput(g, m.emission)) {
    Fragment f(g);
    auto one = g.k(Vec3f(1));
    auto dielectric = f.splat(g.k(1.f) - metallic);
    auto fresnel = f.schlick(f0, vh);
    diffuse = f.lambert(baseColor) * ((one - fresnel) * dielectric);
    specular = f.splat(f.ggx(nh, microfacetAlpha) * f.smithGGX(nv, light.cosine, microfacetAlpha)) * fresnel;

    auto ao = surfaceInput(g, m.occlusion) * f.ambientVisibility(normal);
    auto ambient = f.irradiance(normal) * baseColor * ((one - f0) * dielectric);
    indirectDiffuse = (ambient + call<Vec3f>(g, "hfFallback", normal)) * f.splat(ao);
    indirectSpecular = f.environmentSpecular(reflection(g, normal, view), nv, roughness, f0);
}

void PbrBuilder::replaceSpecular(V reflection, V environment) {
    if (replacedSpecular || layered)
        throw std::invalid_argument("replace base specular once, before reflection layers");
    replacedSpecular = true;
    specular = reflection;
    indirectSpecular = environment;
}

void PbrBuilder::transmit(F weight, V radiance) {
    if (transmitted) throw std::invalid_argument("only one transmission modifier is allowed");
    Fragment f(graph);
    auto w = unit(graph, weight);
    auto keep = f.splat(graph.k(1.f) - w);
    diffuse = diffuse * keep;
    indirectDiffuse = indirectDiffuse * keep;
    transmitted = radiance * f.splat(w);
}

void PbrBuilder::layer(V reflected, V attenuation, V environment, V environmentAttenuation) {
    layered = true;
    diffuse = diffuse * attenuation;
    specular = specular * attenuation + reflected;
    indirectDiffuse = indirectDiffuse * environmentAttenuation;
    indirectSpecular = indirectSpecular * environmentAttenuation + environment;
    attenuate(environmentAttenuation);
}

void PbrBuilder::finish(PhysicallyBasedMaterial& m) {
    Fragment f(graph);
    auto incident = light.radiance * f.splat(light.visibility * light.cosine);
    auto direct = endLights(graph, light, (diffuse + specular) * incident);
    auto indirect = indirectDiffuse + indirectSpecular;
    if (transmitted) indirect = indirect + *transmitted * throughput;
    m.lighting = indirect + direct + emission;
}

OutputRef<RGBA> Fragment::pbr(PhysicallyBasedMaterial& m, const std::vector<PbrModifier>& modifiers) const {
    if (m.owner() != &graph) throw std::invalid_argument("material belongs to another graph");
    if (m.lighting.source()) throw std::invalid_argument("material lighting already built");
    if (!modifiers.empty()) {
        PbrBuilder p(graph, m);
        for (const auto& modifier : modifiers) modifier(p);
        p.finish(m);
    }
    return &m.color;
}

void expandPbr(ShaderGraph& graph, PhysicallyBasedMaterial& m) {
    if (!m.lighting.source()) PbrBuilder(graph, m).finish(m);
}

PbrModifier Fragment::anisotropy(F strength, F rotation, V axis) const {
    return [=](PbrBuilder& p) {
        auto& g = p.graph;
        Fragment f(g);
        auto t = f.tangent(p.normal, axis, rotation);
        auto s = unit(g, strength);
        auto ax = p.microfacetAlpha + (g.k(1.f) - p.microfacetAlpha) * (s * s);
        auto d = f.anisotropicGGX(p.normal, t, p.halfVector, ax, p.microfacetAlpha);
        auto v = f.anisotropicSmith(p.normal, t, p.view, p.light.direction, ax, p.microfacetAlpha);
        auto direct = f.splat(d * v) * f.schlick(p.f0, p.vh);
        auto bent = call<Vec3f>(g, "hfBentNormal", p.normal, t, p.view, s, p.roughness);
        p.replaceSpecular(direct, f.environmentSpecular(reflection(g, bent, p.view), p.nv, p.roughness, p.f0));
    };
}

PbrModifier Fragment::sheen(V color, F roughness, F weight) const {
    return [=](PbrBuilder& p) {
        auto& g = p.graph;
        Fragment f(g);
        auto tint = color * f.splat(unit(g, weight));
        auto d = f.charlie(p.nh, roughness);
        auto visibility = f.ashikhmin(p.nv, p.light.cosine);
        auto nv = call<float>(g, "hfSheenAlbedo", p.nv, roughness);
        auto nl = call<float>(g, "hfSheenAlbedo", p.light.cosine, roughness);
        auto one = g.k(Vec3f(1));
        auto env = tint * f.splat(nv);
        p.layer(tint * f.splat(d * visibility), one - tint * f.splat(g.max(nv, nl)), env * f.irradiance(p.normal),
                one - env);
    };
}

PbrModifier Fragment::clearcoat(F weight, F roughness, F ior) const {
    return [=](PbrBuilder& p) {
        auto& g = p.graph;
        Fragment f(g);
        auto a = roughnessAlpha(g, roughness);
        auto f0 = f.splat(call<float>(g, "hfF0", ior));
        auto w = f.splat(unit(g, weight));
        auto fresnel = w * f.schlick(f0, p.vh);
        auto reflected = fresnel * f.splat(f.ggx(p.nh, a) * f.smithGGX(p.nv, p.light.cosine, a));
        auto env = f.environmentSpecular(reflection(g, p.normal, p.view), p.nv, roughness, f0);
        auto one = g.k(Vec3f(1));
        p.layer(reflected, one - fresnel, w * env, one - w * f.schlick(f0, p.nv));
    };
}

PbrModifier Fragment::transmission(F weight, std::optional<V> incident) const {
    return [=](PbrBuilder& p) {
        auto& g = p.graph;
        Fragment f(g);
        auto refracted =
            incident ? *incident
                     : f.radiance(f.refract(g.k(Vec3f(0)) - p.view, p.normal, call<float>(g, "hfInverseIor", p.ior)),
                                  p.roughness);
        p.transmit(weight, refracted * (g.k(Vec3f(1)) - f.schlick(p.f0, p.nv)) * f.splat(g.k(1.f) - p.metallic));
    };
}

PbrModifier Fragment::absorption(V color, F distance, F pathLength) const {
    return [=](PbrBuilder& p) {
        p.attenuate(Fragment(p.graph).beerLambert(color, distance, pathLength));
    };
}
}  // namespace hotfish::shader
