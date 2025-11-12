#ifndef INC_HOTFISH_RENDERGRAPH_BUILD_HPP
#define INC_HOTFISH_RENDERGRAPH_BUILD_HPP

#include <map>
#include <vector>
#include "rendergraph.hpp"
#include "rendergraph_drawcommand.hpp"

struct BufferBuildData {
    resource_t resource;
    size_t byteOffset;
    size_t stride;
    size_t byteLength;
    DType sourceDType;
    size_t sourceDim;
    DType destDType;
    size_t destDim;
};

struct ImageDataRef {
    const char* data;
    size_t size;
};

struct DrawableBuildData {
    std::list<RigNode> rigRoots;
    DrawCommandPtr drawCommands;

    void compile(std::vector<Buffer*>& bufs) {
        auto rd = compile(drawCommands.get(), bufs);
        if (rd.replacement) drawCommands = std::move(rd.replacement);
    }

   private:
    struct ReplacementData {
        DrawCommandPtr replacement;
        bool anyGeometry;
    };

    ReplacementData compile(DrawCommand* cmd, std::vector<Buffer*>& bufs);

    template <typename List>
    ReplacementData compileList(List* list, std::vector<Buffer*>& bufs);

    ReplacementData compileJointTransform(DrawJointTransform* xf,
                                          std::vector<Buffer*>& bufs);

    ReplacementData compileMesh(DrawMeshPlaceholder* mesh,
                                std::vector<Buffer*>& bufs);
};

struct RenderGraphBuildData {
    Scene* scene;
    std::unordered_map<Texture*, int> texIndices;
    std::unordered_map<Material*, int> matIndices;
    std::unordered_map<Technique*, int> teqSubpassIds;
    std::unordered_map<resource_t, int> resourceBuffers;
    std::unordered_map<Skin*, int> skinJointListBegin;
    std::unordered_map<SceneNode*, int> jointIndices;
    std::map<std::string, int> jointNames;
    std::vector<ImageDataRef> images;
    std::unordered_map<Technique*, DynamicStructArray> mas;
    std::vector<BufferBuildData> buffers;
    std::vector<glm::mat4> jointMatrices;
    std::vector<joint_id> jointParents;
    std::vector<glm::mat4> inverseBinds;
    std::vector<uint32_t> jointLut;
    std::set<Technique*> techniques;
    std::vector<LightData> lights;
    bool requireDefaultTechnique = false;

    RenderGraphBuildData(Scene* scene);
    
    static int makeId() {
        static std::atomic<int> nextId {0};
        return ++nextId;
    }

    int32_t textureIndex(Texture* tex) {
        if (tex == nullptr) return -1;
        auto it = texIndices.find(tex);
        if (it != texIndices.end()) return it->second;
        int32_t idx = images.size() + 1;
        texIndices[tex] = idx;
        auto view = scene->resources[tex->imageResource()];
        images.push_back(ImageDataRef{view.data, view.size});
        return idx;
    }

    int textureIndex(Material* material, std::string_view name) {
        auto tex = material->texture(name);
        if (tex == nullptr) return -1;
        return textureIndex(tex);
    }

    DynamicStructArray& materialArray(Technique* technique) {
        auto it = mas.find(technique);
        if (it != mas.end()) return it->second;
        if (technique) { 
            techniques.emplace(technique);
            auto [it2, win] = mas.emplace(technique, technique->configuration.parameters);
            return it2->second;
        } else {
            // default technique
            requireDefaultTechnique = true;
            auto [it2, win] = mas.emplace(nullptr, defaultTechniqueParameters());
            return it2->second;
        }
    }

    int subpassId(Technique* technique) {
        if (technique == nullptr) return 0;
        auto it = teqSubpassIds.find(technique);
        if (it == teqSubpassIds.end())
            return teqSubpassIds.emplace(technique, makeId()).first->second;
        return it->second;
    }

    int materialIndex(Material* mat) {
        const auto teq = mat->technique();
        auto it = matIndices.find(mat);
        if (it != matIndices.end()) return it->second;
        auto& ma = materialArray(teq);
        int idx = ma.size();
        matIndices[mat] = idx;
        auto mp = mat->params();
        if (teq) {
            auto& teqSlots = teq->configuration.textureSlots;
            for (int i = 0; i < teqSlots.size(); ++ i) {
                auto tex = mat->texture(teqSlots[i]);
                mp.member<int32_t>(teqSlots[i]) = textureIndex(tex);
            }
        }
        if (teq == nullptr)
            ma.appendMatch(mp);
        else
            ma.append(mp);
        return idx;
        //props.as<int>("")
        // PbrMaterial cfg{
        //     .baseColorTexture = textureIndex(mat, TextureName::baseColor),
        //     .metallicRoughnessTexture =
        //         textureIndex(mat, TextureName::metallicRoughness),
        //     .normalTexture = textureIndex(mat, TextureName::normal),
        // };
        // auto pbr = mat->get<PhysicallyBasedMaterial>();
        // if (pbr != nullptr) {
        //     cfg.baseColor = rgba(pbr->baseColor);
        //     cfg.roughness = pbr->roughness;
        //     cfg.metallic = pbr->metallic;
        //     if (pbr->metallicRoughnessTexture.size() > 0)
        //         cfg.metallicRoughnessTexture =
        //             textureIndex(mat, pbr->metallicRoughnessTexture);
        //     if (pbr->baseColorTexture.size() > 0)
        //         cfg.baseColorTexture = textureIndex(mat, pbr->baseColorTexture);
        // }
        // pbrMaterials.push_back(cfg);
        // matIndices[mat] = idx;
        //return idx;
    }

    int bufferIndex(resource_t resource) {
        auto it = resourceBuffers.find(resource);
        if (it != resourceBuffers.end()) return it->second;
        int index = buffers.size();
        buffers.emplace_back(BufferBuildData{
            .resource = resource,
        });
        resourceBuffers[resource] = index;
        return index;
    }

    int bufferIndex(resource_t resource, size_t byteOffset, size_t stride,
                    size_t byteLength, DType sourceDType, size_t sourceDim,
                    DType destDType, size_t destDim) {
        int index = buffers.size();
        buffers.emplace_back(BufferBuildData{.resource = resource,
                                             .byteOffset = byteOffset,
                                             .stride = stride,
                                             .byteLength = byteLength,
                                             .sourceDType = sourceDType,
                                             .sourceDim = sourceDim,
                                             .destDType = destDType,
                                             .destDim = destDim});
        return index;
    }

    int jointIndex(SceneNode* joint) {
        auto it = jointIndices.find(joint);
        if (it != jointIndices.end()) return it->second;
        int index = jointIndices.size();
        jointIndices[joint] = index;
        jointMatrices.push_back(glm::mat4(1));
        jointParents.push_back(invalidJoint);
        return index;
    }

    int skinLutIndex(Skin* skin) {
        auto it = skinJointListBegin.find(skin);
        if (it != skinJointListBegin.end()) return it->second;
        int index = jointLut.size();
        skinJointListBegin[skin] = index;
        for (int i = 0; i < skin->jointCount(); ++i) {
            int j = jointIndex(skin->joint(i));
            jointLut.push_back(j);
            inverseBinds.push_back(skin->inverseBind(j)->get<glm::mat4>());
        }
        return index;
    }
};

#endif  // INC_HOTFISH_RENDERGRAPH_BUILD_HPP
