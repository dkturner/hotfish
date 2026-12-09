// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_RENDERGRAPH_BUILD_HPP
#define INC_HOTFISH_RENDERGRAPH_BUILD_HPP

#include <map>
#include <vector>
#include "debug.hpp"
#include "rendergraph.hpp"
#include "rendergraph_drawcommand.hpp"

hotfish::Shader _compileSceneShader(std::string_view source, const IVulkanDevice& device,
                                   size_t textureCount, hotfish::ShaderType stage);
std::optional<hotfish::Shader> _fallbackSceneShader(
    const Technique& technique, const IVulkanDevice& device, size_t textureCount, hotfish::ShaderType stage);
Technique* _addImportedTechnique(Scene& scene, const shader::ShaderDef& definition,
                                 const shader::PipelineConfiguration& configuration);

struct ImageDataRef {
    const char* data;
    size_t size;
    bool srgb;
};

typedef uint32_t BakedCommandId;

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
        std::vector<SkinPrimitive> primitives;
    };

    struct VertexAttrBufIdx {
        std::string name;
        build_buffer_id buffer;
        DTypeVec attributeType;
        DTypeVec shaderType;
    };
    using VertexAttrBufIndices = std::vector<VertexAttrBufIdx>;

    Scene* scene;
    std::vector<BakedCommandId> drawables;
    std::unordered_map<Texture*, int> texIndices;
    std::unordered_map<Material*, int> matIndices;
    std::unordered_map<Technique*, int> teqSubpassIds;
    std::vector<ImageDataRef> images;
    std::unordered_map<Technique*, DynamicGLSLStructArray> mas;
    std::vector<Buffer> buffers;
    std::vector<BufGroup> bufgroups;
    std::vector<BufAnimation> bufanims;
    std::vector<RigBuild> rigs;
    std::unordered_map<drawable_id, std::pair<size_t, size_t>> rigRanges;
    std::unordered_map<Mesh*, VertexAttrBufIndices> vabufs;
    std::set<Technique*> techniques;
    std::vector<LightInstance> lights;
    std::vector<char> drawBakes;
    std::vector<std::function<DrawCommandPtr (Hydrator*)>> drawCons;
    std::vector<BakedCommandId> childLists;
    bool requireDefaultTechnique = false;
    animation_id nextanimid = 1;

    RenderGraphBuildData(Scene* scene);

    template <typename CommandBake>
    BakedCommandId bakeCommand(const CommandBake& pod) {
        using Command = typename CommandBake::Command;
        std::array<uint32_t, 2> typeAndSize = { uint32_t(Command::TypeId), sizeof(pod) };
        drawBakes.reserve(drawBakes.size() + 8 + sizeof(pod));
        const char* start = reinterpret_cast<const char*>(typeAndSize.data());
        drawBakes.insert(drawBakes.end(), start, start + 8);
        int ofs = drawBakes.size();
        int size = sizeof(pod);
        start = reinterpret_cast<const char*>(&pod);
        drawBakes.insert(drawBakes.end(), start, start + sizeof(pod));
        BakedCommandId id = drawCons.size();
        drawCons.push_back([this, ofs, size](Hydrator* h) {
            return std::make_unique<Command>(
                h, reinterpret_cast<CommandBake*>(drawBakes.data() + ofs));
        });
        return id;
    }

    template <typename Data>
    BakedStructList bakeDataArray(const std::vector<Data>& data) {
        uint32_t typeId = uint32_t(structTypeId<Data>());
        auto bytes = sizeof(Data) * data.size();
        std::array<uint32_t, 2> typeAndSize = { typeId | 0x80000000, uint32_t(bytes) };
        auto ptr = reinterpret_cast<const char*>(typeAndSize.data());
        drawBakes.insert(drawBakes.end(), ptr, ptr + 8);
        uint32_t offset = drawBakes.size();
        ptr = reinterpret_cast<const char*>(data.data());
        drawBakes.insert(drawBakes.end(), ptr, ptr + bytes);
        return BakedStructList {
            typeId,
            sizeof(Data),
            offset,
            uint32_t(data.size())
        };
    }

    static int makeId() {
        static std::atomic<int> nextId {0};
        return ++nextId;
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
        auto view = scene->resources[tex->imageResource()];
        images.push_back(ImageDataRef{view.data, view.size, tex->usesSRGB()});
        return idx;
    }

    int textureIndex(Material* material, std::string_view name) {
        auto tex = material->texture(name);
        if (tex == nullptr) return -1;
        return textureIndex(tex);
    }

    DynamicGLSLStructArray& materialArray(Technique* technique) {
        auto it = mas.find(technique);
        if (it != mas.end()) return it->second;
        if (technique) { 
            techniques.emplace(technique);
            auto [it2, win] = mas.emplace(technique, technique->configuration.parameters);
            return it2->second;
        } else {
            // default technique
            requireDefaultTechnique = true;
            auto layout = defaultTechniqueParameters();
            auto [it2, win] = mas.emplace(nullptr, layout);
            auto defaults = layout.createStruct();
            defaults.member<RGBA>("baseColorFactor") = RGBA(1, 1, 1, 1);
            defaults.member<float>("roughnessFactor") = 0.5f;
            defaults.member<int>("baseColorTexture") = -1;
            defaults.member<int>("metallicRoughnessTexture") = -1;
            it2->second.append(defaults);
            return it2->second;
        }
    }

    int subpassId(Technique* technique) {
        if (technique == nullptr) return 0;
        auto it = teqSubpassIds.find(technique);
        if (it == teqSubpassIds.end()) {
            techniques.emplace(technique);
            return teqSubpassIds.emplace(technique, makeId()).first->second;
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
        DynamicGLSLStruct mp = mat->params();
        if (teq) {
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
        if (teq == nullptr)
            ma.appendMatch(mp);
        else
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

std::unique_ptr<Rig> createRig(RenderResources&, const RenderGraphBuildData::RigBuild&,
                               const std::vector<BufferRegionRef>&);

#endif  // INC_HOTFISH_RENDERGRAPH_BUILD_HPP
