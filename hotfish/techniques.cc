// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>
#include "debug.hpp"

using namespace hotfish::shader;

namespace hotfish::scene {

static Technique* guardBuild(Scene* s, const ShaderGraph& g, const VertexParameters& p, const PipelineConfiguration& c) {
    ShaderDef def;
    try {
        def = g.compile(p);
    } catch (const hotfish::ShaderCompileError& err) {
        hf_dbg("shader", "\033[91mShader compile error: {0}\033[0m", err.what());
        throw;
    }
    try {
        return s->add<Technique>(def, c);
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

static Technique* makePbr(Scene* scene) {
    auto pipeline = PipelineConfiguration::builtIn();
    pipeline.parameters.add<RGBA>("baseColorFactor");
    pipeline.parameters.add<float>("metallicFactor");
    pipeline.parameters.add<float>("roughnessFactor");
    pipeline.parameters.add<int>("baseColorTexture");
    pipeline.parameters.add<int>("metallicRoughnessTexture");
    pipeline.textureSlots.push_back("baseColorTexture");
    pipeline.textureSlots.push_back("metallicRoughnessTexture");
    auto vertexParams = VertexParameters();
    vertexParams.emplace_back(glType<Vec3f>(), "position");
    vertexParams.emplace_back(glType<Vec3f>(), "normal");
    vertexParams.emplace_back(glType<Vec2f>(), "texcoord");
    auto g = ShaderGraph();
    auto mrTex = g.split(g.tex("metallicRoughnessTexture", "texcoord"));
    g.frag(g.pbr(
        g.tex("baseColorTexture", "texcoord") * g.param<RGBA>("baseColorFactor"),
        g.pin(mrTex->b) * g.param<float>("metallicFactor"),
        g.pin(mrTex->g) * g.param<float>("roughnessFactor"), 1.4f, 1.0f,
        binding("normal")));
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
    auto g = ShaderGraph();
    auto one = g.k(1);
    auto bc = g.split(g.barycentric(true));
    auto u = g.pow(one - g.min(&bc->x, g.min(&bc->y, &bc->z)), g.k(200));
    auto v = g.k(5) * u * (one - u);
    auto w = g.max(g.k(0), one - g.dot(binding("normal"), g.cameraRay()));
    auto bcf = g.split(g.param<RGBA>("baseColorFactor"));
    auto b = g.makeRGB(&bcf->r, &bcf->g, &bcf->b);
    auto z = w * (one - v);
    auto clr = g.makeRGB(v, v, v) + g.mul(g.makeRGB(z, z, z), b);
    g.frag(g.makeRGBA(clr, 1));
    return guardBuild(scene, g, vertexParams, pipeline);
}

static Technique* buildTechnique(Scene* scene, std::string_view name) {
    if (name == "pbr") return makePbr(scene);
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


}