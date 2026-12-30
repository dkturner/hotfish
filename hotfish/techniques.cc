// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "techniques.hpp"
#include "rendergraph_build.hpp"
#include <cstring>

using namespace hotfish::shader;

namespace hotfish::scene {

namespace {

class GeneratedTechnique final : public Technique {
public:
    GeneratedTechnique(Scene* scene, const ShaderDef& def, const PipelineConfiguration& config,
                       const ShaderDef* fallback = nullptr)
        : Technique(scene, def, config), originalVertex(shader(ShaderType::vertex)),
          originalFragment(shader(ShaderType::fragment)), vertexSource(source(def, config, ShaderType::vertex)),
          fragmentSource(source(def, config, ShaderType::fragment)),
          solidSource(fallback ? source(*fallback, config, ShaderType::fragment) : std::string{}),
          deferredPbr(def.deferredPbr && !fallback), alphaTested(def.alphaTested) {}

    bool supportsDeferredLighting() const {
        return deferredPbr && !blended() && unchanged(ShaderType::fragment);
    }

    bool exportsWorldPosition() const { return unchanged(ShaderType::vertex); }

    bool alphaTests() const { return alphaTested; }

    std::optional<Shader> fallbackShader(const IVulkanDevice& device, size_t textureCount, ShaderType stage,
                                         SceneShaderOptions options) const {
        const bool vertex = stage == ShaderType::vertex;
        if (vertex && !options.caster && vertexSource.find("#define HOTFISH_VERTEX_TEXTURES\n") == std::string::npos)
            return std::nullopt;
        const bool solid = !vertex && !device.features.fragmentShaderBarycentric && !solidSource.empty();
        if (options.sensors.empty() && !options.gbuffer && !options.shadowBase && !options.environment &&
            !options.caster && !solid && device.features.runtimeDescriptorArray && device.features.sampledImageArrayDynamicIndexing)
            return std::nullopt;
        if (!unchanged(stage))
            return std::nullopt;
        const auto& glsl = vertex ? vertexSource : (solid ? solidSource : fragmentSource);
        return _compileSceneShader(glsl, device, textureCount, stage, options);
    }

private:
    Shader originalVertex;
    Shader originalFragment;
    std::string vertexSource;
    std::string fragmentSource;
    std::string solidSource;
    bool deferredPbr;
    bool alphaTested;

    bool unchanged(ShaderType stage) const {
        const auto& current = shader(stage);
        const auto& original = stage == ShaderType::vertex ? originalVertex : originalFragment;
        return current.sizeBytes() == original.sizeBytes() &&
            std::memcmp(current.data(), original.data(), current.sizeBytes()) == 0;
    }

    static std::string source(const ShaderDef& def, const PipelineConfiguration& config, ShaderType type) {
        for (const auto& stage : def.stages)
            if (ShaderType(stage.type) == type)
                return stage.bind(config).glsl();
        throw std::logic_error("generated technique is missing a shader stage");
    }
};

}  // namespace

static Technique* guardBuild(Scene* s, const ShaderGraph& g, const VertexParameters& p,
                             const PipelineConfiguration& c, const ShaderDef* fallback = nullptr) {
    ShaderDef def;
    try {
        def = g.compile(p);
    } catch (const hotfish::ShaderCompileError& err) {
        hf_dbg("shader", "\033[91mShader compile error: {0}\033[0m", err.what());
        throw;
    }
    try {
        return s->add<GeneratedTechnique>(def, c, fallback);
    } catch (const hotfish::ShaderCompileError& err) {
        hf_dbg("shader",
               "\033[91mShader compile "
               "error:\033[0m\n{0}\n\n\033[97mCode:\033[0m\n\n{1}\n\n"
               "\033[97mDOT:\033[0m\n\n{2}",
            err.what(), err.code(), def.dotGraph()
        );
        throw;
    } catch (const ShaderDefinitionError& err) {
        hf_dbg("shader",
               "\033[91mShader compile "
               "error:\033[0m\n{0}\n\n\033[97mCode:\033[0m\n\n{1}\n\n"
               "\033[97mDOT:\033[0m\n\n{2}",
               err.what(), err.compileError.code(), def.dotGraph());
        throw;
    }
}

Technique* makePbr(Scene* scene, const VertexParameters& vertexParams, const GltfSurface* gltf) {
    auto pipeline = PipelineConfiguration::builtIn();
    auto& params = pipeline.parameters;
    params.add<RGBA>("baseColorFactor");
    params.add<float>("metallicFactor");
    params.add<float>("roughnessFactor");
    const auto uv = std::ranges::find(vertexParams, "texcoord", &VertexParameter::name);
    const bool indexed = uv != vertexParams.end() && !uv->type.arrayDims.empty();
    ShaderGraph g;
    auto texture = [&](std::string_view slot) {
        const auto name = std::string(slot);
        params.add<int>(name);
        pipeline.textureSlots.push_back(name);
        if (uv == vertexParams.end()) return g.makeVec2(0, 0);
        if (!indexed) return g.vertexAttr<Vec2f>("texcoord");
        params.add<int>(name + "UV");
        return g.lookup<Vec2f>(binding("texcoord"), binding(name + "UV"));
    };
    auto sample = [&](std::string_view slot) { return g.tex(slot, texture(slot)); };
    auto has = [&](std::string_view name) {
        return std::ranges::find(vertexParams, name, &VertexParameter::name) != vertexParams.end();
    };
    auto base = sample("baseColorTexture") * g.param<RGBA>("baseColorFactor");
    if (gltf && has("color"))
        base = base * g.lookup<RGBA>(binding("color"), 0);
    auto mr = g.split(sample("metallicRoughnessTexture"));
    auto* surface = g.add<PhysicallyBasedMaterial>();
    surface->baseColor = g.toRGB(base);
    surface->metallic = g.pin(mr->b) * g.param<float>("metallicFactor");
    surface->roughness = g.pin(mr->g) * g.param<float>("roughnessFactor");
    surface->IOR = 1.4f;
    auto* output = g.add<FragmentColor>();
    output->color = &surface->color;
    if (gltf) {
        using Facing = PhysicallyBasedMaterial::Facing;
        surface->facing = gltf->doubleSided ? Facing::TwoSided : Facing::FrontOnly;
        if (!has("normal")) surface->normal = InputBinding{};
        params.add<RGB>("emissiveFactor");
        params.add<float>("occlusionStrength");
        surface->emission = g.mul(g.toRGB(sample("emissiveTexture")), g.param<RGB>("emissiveFactor"));
        auto visibility = g.pin(g.split(sample("occlusionTexture"))->r);
        surface->occlusion = g.k(1) + g.param<float>("occlusionStrength") * (visibility - g.k(1));
        if (gltf->normalMap) {
            auto coordinates = texture("normalTexture");
            auto* map = g.add<NormalMap>();
            map->rgb = g.toRGB(g.tex("normalTexture", coordinates));
            map->uv = coordinates;
            map->tangent = InputBinding{};
            if (!has("normal")) map->normal = InputBinding{};
            if (has("tangent")) map->signedTangent = binding("tangent");
            params.add<float>("normalScale");
            map->strength = g.param<float>("normalScale");
            surface->normal = &map->mappedNormal;
        }
        output->coverage = gltf->coverage;
        if (gltf->coverage != FragmentColor::Coverage::Solid)
            surface->alpha = &g.split(base)->a;
        if (gltf->coverage == FragmentColor::Coverage::Clip) {
            params.add<float>("alphaCutoff");
            output->maskCutoff = g.param<float>("alphaCutoff");
        }
    }
    return guardBuild(scene, g, vertexParams, pipeline);
}

static Technique* makeSkybox(Scene* scene) {
    auto pipeline = PipelineConfiguration::builtIn();
    auto vertexParams = VertexParameters();
    pipeline.parameters.add<float>("groundZ");
    ShaderGraph hg;
    auto clr = hg.skybox(hg.cameraPos(), hg.horizonPlane(), "groundZ");
    hg.frag(hg.makeRGBA(clr, 1));
    return guardBuild(scene, hg, vertexParams, pipeline);
}

static Technique* makeWireframe(Scene* scene) {
    auto pipeline = PipelineConfiguration::builtIn();
    pipeline.parameters.add<RGBA>("baseColorFactor");
    pipeline.textureSlots.push_back("baseColorTexture");
    auto vertexParams = VertexParameters();
    vertexParams.emplace_back(glType<Vec3f>(), "position");
    vertexParams.emplace_back(glType<Vec3f>(), "normal");
    vertexParams.emplace_back(glType<Vec2f>(), "texcoord");
    auto graph = [](bool drawEdges) {
        ShaderGraph g;
        auto one = g.k(1);
        auto w = g.max(g.k(0), one - g.dot(binding("normal"), g.cameraRay()));
        auto baseColor = g.split(g.param<RGBA>("baseColorFactor"));
        auto color = g.makeRGB(&baseColor->r, &baseColor->g, &baseColor->b);
        if (drawEdges) {
            auto bc = g.split(g.barycentric(true));
            auto u = g.pow(one - g.min(&bc->x, g.min(&bc->y, &bc->z)), g.k(200));
            auto v = g.k(5) * u * (one - u);
            auto z = w * (one - v);
            auto shaded = g.makeRGB(v, v, v) + g.mul(g.makeRGB(z, z, z), color);
            g.frag(g.makeRGBA(shaded, 1));
        } else {
            g.frag(g.makeRGBA(g.mul(g.makeRGB(w, w, w), color), 1));
        }
        return g;
    };
    const auto fallback = graph(false).compile(vertexParams);
    return guardBuild(scene, graph(true), vertexParams, pipeline, &fallback);
}

static Technique* buildTechnique(Scene* scene, std::string_view name) {
    if (name == "pbr")
        return makePbr(scene, {{glType<Vec3f>(), "position"}, {glType<Vec3f>(), "normal"},
                               {glType<Vec2f>(), "texcoord"}});
    if (name == "skybox") return makeSkybox(scene);
    if (name == "wireframe") return makeWireframe(scene);
    throw std::out_of_range(std::string("unknown technique ") + std::string(name));
}

class BuiltinTechnique : public SceneMetadata {
public:
    Technique* technique;
    BuiltinTechnique(Technique* t) : technique(t) {}
};

HOTFISH_PUBLIC Technique* Scene::builtinTechnique(std::string_view name) {
    std::string metaname = "teq:_builtin:" + std::string(name);
    auto existing = getMetadata<BuiltinTechnique>(metaname);
    if (existing != nullptr) return existing->technique;
    auto teq = buildTechnique(this, name);
    setMetadata(metaname, std::make_unique<BuiltinTechnique>(teq));
    return teq;
}

Technique* Scene::addTechnique(const ShaderDef& definition, const PipelineConfiguration& configuration) {
    auto* technique = add<GeneratedTechnique>(definition, configuration);
    technique->strictVertexInputs = true;
    return technique;
}

const Technique& resolveTechnique(const Technique* technique) {
    if (technique) return *technique;
    // Keep the implicit technique independent of edits to a scene's public
    // "pbr" node. Compile it once without mutating scenes during graph builds.
    static Scene defaults;
    static const Technique* const pbr = defaults.builtinTechnique("pbr");
    return *pbr;
}

}  // namespace hotfish::scene

Technique* _addImportedTechnique(Scene& scene, const shader::ShaderDef& definition,
                                 const shader::PipelineConfiguration& configuration) {
    return scene.add<hotfish::scene::GeneratedTechnique>(definition, configuration);
}

std::optional<hotfish::Shader> _fallbackSceneShader(
    const Technique& technique, const IVulkanDevice& device, size_t textureCount, hotfish::ShaderType stage,
    SceneShaderOptions options) {
    if (const auto* generated = dynamic_cast<const hotfish::scene::GeneratedTechnique*>(&technique))
        return generated->fallbackShader(device, textureCount, stage, options);
    return std::nullopt;
}

bool _supportsDeferredLighting(const Technique& technique) {
    const auto* generated = dynamic_cast<const hotfish::scene::GeneratedTechnique*>(&technique);
    return generated && generated->supportsDeferredLighting();
}

bool _exportsWorldPosition(const Technique& technique) {
    const auto* generated = dynamic_cast<const hotfish::scene::GeneratedTechnique*>(&technique);
    return generated && generated->exportsWorldPosition();
}

bool _alphaTests(const Technique& technique) {
    const auto* generated = dynamic_cast<const hotfish::scene::GeneratedTechnique*>(&technique);
    return generated && generated->alphaTests();
}
