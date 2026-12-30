// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_RENDERGRAPH_BUILD_HPP
#define INC_HOTFISH_RENDERGRAPH_BUILD_HPP

#include <map>
#include <vector>
#include "debug.hpp"
#include "rendergraph.hpp"
#include "techniques.hpp"

struct SceneShaderOptions {
    bool gbuffer = false;
    std::optional<size_t> shadowBase;
    std::optional<size_t> cameraDepth;
    bool environment = false;
    bool caster = false;
    std::span<const SensorChannel> sensors{};
};
hotfish::Shader _compileSceneShader(std::string_view source, const IVulkanDevice& device,
                                   size_t textureCount, hotfish::ShaderType stage, SceneShaderOptions = {});
std::optional<hotfish::Shader> _fallbackSceneShader(
    const Technique& technique, const IVulkanDevice& device, size_t textureCount, hotfish::ShaderType stage,
    SceneShaderOptions = {});
bool _supportsDeferredLighting(const Technique&);
bool _alphaTests(const Technique&);
bool _exportsWorldPosition(const Technique&);
Technique* _addImportedTechnique(Scene& scene, const shader::ShaderDef& definition,
                                 const shader::PipelineConfiguration& configuration);

/// A texture's encoded image data, or the GPU image it samples instead.
struct ImageDataRef {
    const char* data;
    size_t size;
    bool srgb;
    hotfish::Image* image = nullptr;
};

struct RenderGraphBuildData {
    struct Buffer {
        StreamPtr stream;
        int group;
        BufferRegion external{};
    };

    struct BufGroup {
        BufferUpdateModel model;
        BufferUsage usage;
        constexpr bool operator==(const BufGroup& that) const noexcept {
            return model == that.model && usage == that.usage;
        }
    };

    struct BufAnimation {
        animation_id animid;
        build_buffer_id bufidx;
        bool async;
    };

    struct SkinPrimitive {
        Mesh* mesh;
        std::array<int, 3> outputs{-1, -1, -1};
    };
    struct RigBuild {
        std::shared_ptr<const Skin> skin;
        std::shared_ptr<const MorphWeights> morph;
        std::vector<SkinPrimitive> primitives;
    };

    struct VertexAttrBufIdx {
        std::string name;
        build_buffer_id buffer;
        DTypeVec attributeType;
        DTypeVec shaderType;
    };
    using VertexAttrBufIndices = std::vector<VertexAttrBufIdx>;

    struct DrawableBuild {
        SceneNode* root;
        FlatDrawList list;
        std::uint64_t revision;
        std::vector<RigUse> rigs;
        size_t firstLight;
        size_t lightCount;
    };

    Scene* scene;
    std::vector<DrawableBuild> drawables;
    std::unordered_map<Texture*, int> texIndices;
    std::unordered_map<Material*, int> matIndices;
    std::vector<Technique*> techniqueOrder;  // by slot; nullptr is the default technique
    std::unordered_map<const Technique*, uint32_t> techniqueSlots;
    std::unordered_map<const Material*, std::pair<MaterialSlot, const Technique*>> materialSlots;
    std::vector<MeshBuffers<build_buffer_id>> meshes;
    std::unordered_map<MeshKey, int32_t, MeshKeyHash> meshSlots;
    std::unordered_map<const Mesh*, std::array<glm::vec3, 2>> meshBoundsOverrides;
    std::vector<ImageDataRef> images;
    std::unordered_map<Technique*, DynamicGLSLStructArray> mas;
    std::vector<Buffer> buffers;
    std::vector<BufGroup> bufgroups;
    std::vector<BufAnimation> bufanims;
    std::vector<RigBuild> rigs;
    std::unordered_map<Mesh*, VertexAttrBufIndices> vabufs;
    std::vector<LightInstance> lights;
    animation_id nextanimid = 1;

    RenderGraphBuildData(Scene* scene);

    /// The pipeline slot of a technique, in the order the scene first uses them.
    uint32_t techniqueSlot(Technique* technique) {
        const auto [found, added] = techniqueSlots.try_emplace(technique, uint32_t(techniqueOrder.size()));
        if (added)
            techniqueOrder.push_back(technique);
        return found->second;
    }

    int getBufGroup(BufferUpdateModel model, BufferUsage usage) {
        auto grp = BufGroup { model, usage };
        for (int i = 0; i < bufgroups.size(); ++ i)
            if (bufgroups[i] == grp) return i;
        int idx = bufgroups.size();
        bufgroups.emplace_back(grp);
        return idx;
    }

    int32_t textureIndex(Texture* tex) {
        if (tex == nullptr) return -1;
        auto it = texIndices.find(tex);
        if (it != texIndices.end()) return it->second;
        int32_t idx = images.size() + 1;
        texIndices[tex] = idx;
        if (auto* image = tex->image()) {
            images.push_back(ImageDataRef{nullptr, 0, false, image});
            return idx;
        }
        auto view = scene->resources[tex->imageResource()];
        images.push_back(ImageDataRef{view.data, view.size, tex->usesSRGB()});
        return idx;
    }

    int textureIndex(Material* material, std::string_view name) {
        auto tex = material->texture(name);
        if (tex == nullptr) return -1;
        return textureIndex(tex);
    }

    static DynamicGLSLStruct defaultMaterialParameters() {
        auto params = resolveTechnique(nullptr).configuration.parameters.createStruct();
        params.member<RGBA>("baseColorFactor") = RGBA(1, 1, 1, 1);
        params.member<float>("roughnessFactor") = 0.5f;
        params.member<float>("metallicFactor") = 0.f;
        params.member<int>("baseColorTexture") = -1;
        params.member<int>("metallicRoughnessTexture") = -1;
        return params;
    }

    DynamicGLSLStructArray& materialArray(Technique* technique) {
        auto [it, inserted] = mas.try_emplace(technique, resolveTechnique(technique).configuration.parameters);
        if (inserted) {
            techniqueSlot(technique);
            if (!technique)
                it->second.append(defaultMaterialParameters());  // Row zero for draws without a material.
        }
        return it->second;
    }

    int materialIndex(Material* mat) {
        const auto teq = mat->technique();
        auto it = matIndices.find(mat);
        if (it != matIndices.end()) return it->second;
        auto& ma = materialArray(teq);
        int idx = ma.size();
        matIndices[mat] = idx;
        DynamicGLSLStruct mp = teq ? mat->params() : defaultMaterialParameters();
        if (!teq) {
            // A legacy material can supply a partial parameter layout in any order.
            mp.copyFrom(mat->params());
        } else {
            auto& teqSlots = teq->configuration.textureSlots;
            for (int i = 0; i < teqSlots.size(); ++ i) {
                auto tex = mat->texture(teqSlots[i]);
                try {
                    mp.member<int32_t>(teqSlots[i]) = textureIndex(tex);
                } catch (std::out_of_range) {
                    hf_dbg("rendergraph", "warning: no shader parameter for texture {0}", tex);
                }
            }
        }
        ma.append(mp);
        return idx;
    }

    build_buffer_id addBuffer(BufferUsageFlag type, std::unique_ptr<DataStream>&& stream) {
        int id = buffers.size();
        auto group = BufGroup { BufferUpdateModel::Static, type | BufferUsageFlag::Writable };
        int group_index = indexOf(bufgroups, group);
        if (group_index < 0) {
            group_index = bufgroups.size();
            bufgroups.push_back(group);
        }
        // TODO: edge case - what if we want to reuse data blocks?
        buffers.emplace_back(std::move(stream), group_index);
        return id;
    }

    build_buffer_id addSkinBuffer(std::unique_ptr<DataStream> stream) {
        const auto id = buffers.size();
        const auto group = static_cast<int>(bufgroups.size());
        // A dedicated region at offset zero in every frame slot meets storage alignment requirements.
        bufgroups.push_back({BufferUpdateModel::FrameSync, BufferUsageFlag::Storage | BufferUsageFlag::Vertices});
        buffers.emplace_back(std::move(stream), group);
        return id;
    }
};

// Immutable basis vertices followed by target deltas, shared by instances in one graph.
struct MeshRestBuffer {
    BufferRegion region;
    uint32_t vertexCount;
};
using MeshRestBuffers = std::unordered_map<const Mesh*, MeshRestBuffer>;

std::unique_ptr<Rig> createRig(RenderResources&, const RenderGraphBuildData::RigBuild&,
                               const std::vector<BufferRegionRef>&, MeshRestBuffers&);

#endif  // INC_HOTFISH_RENDERGRAPH_BUILD_HPP
