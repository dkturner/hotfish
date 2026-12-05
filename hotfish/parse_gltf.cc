// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#define GLM_ENABLE_EXPERIMENTAL
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <cstring>

using json = nlohmann::json;
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::shader;

inline static std::string toLower(const std::string& str) {
    std::string r;
    r.reserve(str.size());
    for (int i = 0; i < str.size(); ++ i)
        r += std::tolower(str[i]);
    return r;
}

class Reader {
   public:
    Reader(Scene* scene, std::istream& stream, resource_resolver_t resolver, bool flipCoordinates=true) :
        scene(scene), resolver(resolver), flipCoordinates(flipCoordinates) {
        if (stream.peek() == 'g')
            readGlb(stream);
        else
            this->document = json::parse(stream);
    }

    union CharOrUint {
        char chars[4];
        uint32_t value;
    };

    void readGlb(std::istream& stream) {
        CharOrUint token;
        stream.read(token.chars, 4);
        if (token.value != 0x46546C67)
            throw std::runtime_error("unrecognized file format");
        stream.read(token.chars, 4); // version
        stream.read(token.chars, 4);
        auto totalLength = token.value;
        stream.read(token.chars, 4);
        auto jsonLength = token.value;
        stream.read(token.chars, 4);
        if (token.value != 0x4E4F534A)
            throw std::runtime_error("unrecognized file format");
        std::string jsonText;
        jsonText.resize(jsonLength);
        stream.read(jsonText.data(), jsonLength);
        if (totalLength - jsonLength > 20) {
            stream.read(token.chars, 4);
            auto binaryLength = token.value;
            stream.read(token.chars, 4);
            if (token.value != 0x004E4942)
                throw std::runtime_error("unrecognized file format");
            std::istreambuf_iterator<char> start(stream), end;
            auto res = scene->resources.add(start, end);
            buffers.push_back(res);
        }
        this->document = json::parse(jsonText);
    }

    SceneNode* buildGraph() {
        readBuffers();
        readVertexAttributes();
        readImages();
        readTextures();
        readMaterials();
        readMeshes();
        readSkins();
        readNodes();
        for (auto it : document["scenes"]) {
            auto node = scene->add<Container>();
            node->name = it.contains("name") ? std::string(it["name"]) : std::string();
            for (auto ci : it["nodes"]) {
                node->add(nodes[ci]);
            }
            return node;
        }
        return nullptr;
    }

    void readBuffers() {
        for (auto buf : document["buffers"]) {
            if (!buf.contains("uri"))
                continue; // GLB first buffer is pre-defined
            std::string uri = buf["uri"];
            if (uri.compare(0, 5, "data:") == 0) {
                auto content = decode_data_uri(uri);
                auto res = scene->resources.add(content.begin(), content.end());
                buffers.push_back(res);
            } else {
                auto file = resolver(uri, binary);
                std::istreambuf_iterator<char> start(*file), end;
                auto res = scene->resources.add(start, end);
                buffers.push_back(res);
            }
        }
    }

    void readImages() {
        if (!document.contains("images"))
            return;
        auto dump = document["images"].dump();
        for (auto img : document["images"]) {
            if (img.contains("uri")) {
                std::string uri = img["uri"];
                if (uri.compare(0, 5, "data:") == 0) {
                    auto content = decode_data_uri(uri);
                    auto res = scene->resources.add(content.begin(), content.end());
                    images.push_back(res);
                } else {
                    auto file = resolver(uri, binary);
                    std::istreambuf_iterator<char> start(*file), end;
                    auto res = scene->resources.add(start, end);
                    images.push_back(res);
                }
            } else if (img.contains("bufferView")) {
                int i = img["bufferView"];
                auto bv = document["bufferViews"][i];
                int bufidx = bv["buffer"];
                int byteofs = bv["byteOffset"];
                int bytelen = bv["byteLength"];
                if (byteofs == 0)
                    images.push_back(buffers[bufidx]);
                else
                    images.push_back(scene->resources.addView(buffers[bufidx], byteofs, bytelen));
            } else {
                throw std::logic_error("unrecognized image node: " + img.dump());
            }
        }
    }

    void readTextures() {
        for (auto t : document["textures"]) {
            if (t.contains("source")) {
                auto res = images[t["source"]];
                auto node = scene->add<Texture>(res);
                textures.push_back(node);
            }
        }
    }

    void readMaterials() {
        for (auto m : document["materials"]) {
            auto node = scene->add<Material>(getOpaqueTechnique());
            // pbrMetallicRoughness
            auto p = m["pbrMetallicRoughness"];
            if (p.contains("baseColorFactor"))
                node->setParam<RGBA>("baseColorFactor", readRGBA(p["baseColorFactor"]));
            else
                node->setParam<RGBA>("baseColorFactor", RGBA(1));
            if (p.contains("metallicFactor"))
                node->setParam<float>("metallicFactor", p["metallicFactor"]);
            if (p.contains("roughnessFactor"))
                node->setParam<float>("roughnessFactor", p["roughnessFactor"]);
            if (p.contains("baseColorTexture")) {
                if (p["baseColorTexture"].contains("texCoord"))
                    node->setParam<int>("baseColorTextureUV", p["baseColorTexture"]["texCoord"]);
                node->bindTexture("baseColorTexture", textures[p["baseColorTexture"]["index"]]);
            }
            if (p.contains("metallicRoughnessTexture")) {
                if (p["metallicRoughnessTexture"].contains("texCoord"))
                    node->setParam<int>("metallicRoughnessTextureUV", p["metallicRoughnessTexture"]["texCoord"]);
                node->bindTexture("metallicRoughnessTexture", textures[p["metallicRoughnessTexture"]["index"]]);
            }
#if false
            // normal texture and emissive factor
            if (m.contains("normalTexture")) {
                if (m["normalTexture"].contains("texCoord"))
                    pbr.normalTextureUV = m["normalTexture"]["texCoord"];
                pbr.normalTexture = TextureName::normal;
                node->setTexture("normal", textures[m["normalTexture"]["index"]]);
            }
            if (m.contains("emissiveFactor"))
                pbr.emissive = readRGB(m["emissiveFactor"]);

            node->set(pbr);

            // KHR_materials_transmission
            if (m.contains("KHR_materials_transmission")) {
                p = m["KHR_materials_transmission"];
                TransmissiveMaterial tr {};
                tr.transmission = p["transmissionFactor"];
                if (p.contains("transmissionTexture")) {
                    if (p["transmissionTexture"].contains("texCoord"))
                        tr.transmissionTextureUV = p["transmissionTexture"]["texCoord"];
                    tr.transmissionTexture = TextureName::transmission;
                    node->setTexture("transmission", textures[p["transmissionTexture"]["index"]]);
                }
                node->set(tr);
            }
#endif
            materials.push_back(node);
        }
    }

    RGBA readRGBA(const json& node) {
        return RGBA { node[0], node[1], node[2], node[3] };
    }

    RGB readRGB(const json& node) {
        return RGB { node[0], node[1], node[2] };
    }

    glm::mat4 convertBasis(const glm::mat4& matrix) const {
        const glm::mat4 basis(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
        return flipCoordinates ? basis * matrix * glm::transpose(basis) : matrix;
    }

    template <size_t N>
    static std::array<float, N> copyFloats(const float* data) {
        std::array<float, N> values;
        std::copy_n(data, N, values.begin());
        return values;
    }

    glm::mat4 nodeLocal(const json& node) const {
        if (node.contains("matrix")) {
            const auto values = node["matrix"].get<Skin::Matrix>();
            return convertBasis(glm::make_mat4(values.data()));
        }
        const auto t = node.value("translation", std::array<float, 3>{});
        const auto q = node.value("rotation", std::array<float, 4>{0, 0, 0, 1});
        const auto s = node.value("scale", std::array<float, 3>{1, 1, 1});
        return convertBasis(glm::translate(glm::mat4(1), glm::make_vec3(t.data())) *
                            glm::mat4_cast(glm::quat(q[3], q[0], q[1], q[2])) *
                            glm::scale(glm::mat4(1), glm::make_vec3(s.data())));
    }

    void readSkins() {
        if (!document.contains("skins") || document["skins"].empty())
            return;
        const auto& sourceNodes = document.at("nodes");
        parents.assign(sourceNodes.size(), -1);
        for (size_t i = 0; i < sourceNodes.size(); ++i) {
            locals.push_back(nodeLocal(sourceNodes[i]));
            if (sourceNodes[i].contains("children"))
                for (int child : sourceNodes[i]["children"]) {
                    if (parents.at(child) >= 0)
                        throw std::runtime_error("glTF node has more than one parent");
                    parents[child] = i;
                }
        }
        for (const auto& item : document["skins"]) {
            const auto ids = item.at("joints").get<std::vector<int>>();
            std::unordered_map<int, int> palette;
            for (size_t i = 0; i < ids.size(); ++i)
                if (!palette.emplace(ids[i], i).second)
                    throw std::runtime_error("glTF skin contains a duplicate joint");
            std::vector<Skin::Matrix> inverseBinds;
            if (item.contains("inverseBindMatrices")) {
                inverseBinds = readInverseBinds(item["inverseBindMatrices"]);
                if (inverseBinds.size() < ids.size())
                    throw std::runtime_error("glTF skin has too few inverse bind matrices");
            }
            auto& skin = skins.emplace_back();
            for (size_t i = 0; i < ids.size(); ++i) {
                const auto id = ids[i];
                auto& joint = skin.joints.emplace_back();
                joint.name = sourceNodes.at(id).value("name", std::string{});
                glm::vec3 t, s, skew;
                glm::vec4 perspective;
                glm::quat q;
                if (!glm::decompose(locals.at(id), s, q, t, skew, perspective))
                    throw std::runtime_error("cannot decompose the glTF joint's rest transform");
                joint.restPose = {copyFloats<3>(glm::value_ptr(t)), {q.x, q.y, q.z, q.w},
                                  copyFloats<3>(glm::value_ptr(s))};
                auto prefix = glm::mat4(1);
                auto parent = parents[id];
                size_t depth = 0;
                for (; parent >= 0 && !palette.contains(parent); parent = parents[parent]) {
                    if (++depth > parents.size())
                        throw std::runtime_error("cycle in a glTF skin hierarchy");
                    prefix = locals[parent] * prefix;
                }
                if (parent >= 0)
                    joint.parent = palette.at(parent);
                joint.parentTransform = copyFloats<16>(glm::value_ptr(prefix));
                if (!inverseBinds.empty())
                    joint.inverseBind = inverseBinds[i];
            }
        }
    }

    void readNodes() {
        size_t nodeIndex = 0;
        for (auto n : document["nodes"]) {
            bool hasXform = n.contains("matrix") || n.contains("translation") 
                         || n.contains("rotation") || n.contains("scale");
            bool hasMesh = n.contains("mesh");
            bool hasCamera = n.contains("camera");
            bool hasSkin = n.contains("skin");
            bool hasWeights = n.contains("weights");
            bool hasChildren = n.contains("children") && n["children"].size() > 0;
            if (hasWeights)
                throw std::runtime_error("morph targets not implemented");
            std::vector<SceneNode*> states;
            std::vector<SceneNode*> actions;
            std::string name;
            if (n.contains("name")) name = n["name"];
            if (hasCamera)
                throw std::runtime_error("camera not implemented");
            if (hasXform) {
                const auto local = locals.empty() ? nodeLocal(n) : locals.at(nodeIndex);
                states.push_back(scene->add<Transform>(glm::value_ptr(local)));
            }
            if (hasSkin && !hasMesh)
                throw std::runtime_error("glTF skin requires a mesh");
            if (hasMesh) {
                auto* mesh = meshes.at(n["mesh"].get<size_t>());
                if (hasSkin) {
                    auto skin = std::make_shared<Skin>(skins.at(n["skin"].get<size_t>()));
                    glm::mat4 meshToScene(1);
                    size_t depth = 0;
                    for (int current = nodeIndex; current >= 0; current = parents.at(current)) {
                        if (++depth > parents.size())
                            throw std::runtime_error("cycle in a glTF mesh hierarchy");
                        meshToScene = locals.at(current) * meshToScene;
                    }
                    if (glm::determinant(meshToScene) == 0)
                        throw std::runtime_error("glTF skinned mesh transform is singular");
                    const auto sceneToMesh = glm::inverse(meshToScene);
                    skin->sceneToMesh = copyFloats<16>(glm::value_ptr(sceneToMesh));
                    auto* skinned = scene->add<Apply>();
                    skinned->setSkin(std::move(skin));
                    mesh = skinned->then(mesh);
                }
                actions.push_back(mesh);
            }
            if (hasChildren) {
                auto cc = scene->add<Parallel>();
                cc->name = "children";
                actions.push_back(cc);
            }
            if (states.size() > 0 && actions.size() > 0) {
                auto n = scene->add<Apply>();
                for (auto s : states) n->set(s);
                for (auto a : actions) n->then(a);
                n->name = name;
                nodes.push_back(n);
            } else if (states.size() > 0) {
                if (states.size() == 1) {
                    states[0]->name = name;
                    nodes.push_back(states[0]);
                } else  { // unusual case...
                    auto n = scene->add<Container>(states);
                    n->name = name;
                    nodes.push_back(n);
                }
            } else {
                if (actions.size() == 1) {
                    actions[0]->name = name;
                    nodes.push_back(actions[0]);
                } else {
                    auto n = scene->add<Parallel>(actions);
                    n->name = name;
                    nodes.push_back(n);
                }
            }
            ++nodeIndex;
        }
        auto it = nodes.begin();
        for (auto n : document["nodes"]) {
            if (n.contains("children") && n["children"].size() > 0) {
                SceneNode* sn = *it;
                auto cc = dynamic_cast<ContainerBase*>(sn);
                Parallel* children;
                if (cc->size() == 0)
                    children = dynamic_cast<Parallel*>(cc);
                else
                    children = cc->child<Parallel>("children");
                for (auto idx : n["children"])
                    children->add(nodes[idx]);
            }
            ++it;
        }
    }

    void readVertexAttributes() {
        bool pos = false, norm = false, tan = false;
        int n_uv = 0, n_color = 0;
        for (auto mesh : document["meshes"]) {
            for (auto prim : mesh["primitives"]) {
                for (auto& a : prim["attributes"].items()) {
                    if (a.key() == "POSITION") pos = true;
                    else if (a.key() == "NORMAL") norm = true;
                    else if (a.key() == "TANGENT") tan = true;
                    else if (a.key().starts_with("TEXCOORD"))
                        n_uv = std::max(n_uv, std::stoi(a.key().substr(9)) + 1);
                    else if (a.key().starts_with("COLOR"))
                        n_color = std::max(n_color, std::stoi(a.key().substr(6)) + 1);
                }
            }
        }
        if (pos) vertexAttrs.emplace_back(VertexParameter::position());
        if (norm) vertexAttrs.emplace_back(VertexParameter::normal());
        if (tan) vertexAttrs.emplace_back(VertexParameter::tangent());
        if (n_uv > 0) vertexAttrs.emplace_back(glArray<Vec2f>(n_uv), "texcoord");
        if (n_color > 0) vertexAttrs.emplace_back(glArray<Vec4f>(n_color), "color");
    }

    void readMeshes() {
        for (auto mesh : document["meshes"]) {
            Container* container = nullptr;
            if (mesh["primitives"].size() > 1) {
                container = scene->add<Container>();
                container->name = mesh["name"];
                meshes.push_back(container);
            }
            for (auto prim : mesh["primitives"]) {
                auto m = readPrimitive(prim);
                if (container == nullptr) {
                    m->name = mesh.contains("name") ? std::string(mesh["name"]) : std::string();
                    meshes.push_back(m);
                } else {
                    container->add(m);
                }
            }
        }
    }

    SceneNode* readPrimitive(json data) {
        std::vector<VertexData> vertexData;
        IndexData indexData{};
        for (auto& a : data["attributes"].items()) {
            int bufferView, count;
            auto attr = readVertexAccessor(a.key(), a.value(), bufferView, count);
            auto& vd = vertexData.emplace_back();
            auto bv = document["bufferViews"][bufferView];
            vd.type = { attr.dtype, attr.elementCount };
            vd.name = toLower(a.key());
            if (vd.name.starts_with("texcoord_"))
                vd.name = "texcoord[" + vd.name.substr(9) + "]";
            if (vd.name.starts_with("color_"))
                vd.name = "color[" + vd.name.substr(6) + "]";
            if (vd.name.starts_with("joints_"))
                vd.name = "joints[" + vd.name.substr(7) + "]";
            if (vd.name.starts_with("weights_"))
                vd.name = "weights[" + vd.name.substr(8) + "]";
            vd.resource = buffers[bv["buffer"]];
            vd.byteOffset = bv.contains("byteOffset") ? (int)bv["byteOffset"] : 0;
            vd.byteOffset += attr.byteOffset;
            vd.stride =
                bv.contains("byteStride")
                    ? (int)bv["byteStride"]
                    : attr.elementCount * dtype_size(attr.dtype);
            vd.count = count;
        }
        PrimitiveTopology topology = PrimitiveTopology::TRIANGLE_LIST;
        if (data.contains("mode"))
            topology = modeToTopology(data["mode"]);
        if (data.contains("indices")) {
            auto acc = document["accessors"][(int)data["indices"]];
            auto bv = document["bufferViews"][(int)acc["bufferView"]];
            auto dt = componentTypeToDType(acc["componentType"]);
            indexData = {
                .dtype = dt,
                .resource = buffers[bv["buffer"]],
                .byteOffset = 0,
                .stride = hotfish::dtype_size(dt),
                .count = acc["count"]
            };
            if (bv.contains("byteOffset"))
                indexData.byteOffset += (int)bv["byteOffset"];
            if (acc.contains("byteOffset"))
                indexData.byteOffset += (int)acc["byteOffset"];
        }
        SceneNode* result = scene->add<Mesh>(topology, std::move(vertexData), std::move(indexData));
        if (data.contains("material"))
            result = scene->add<Apply>()->set(materials[data["material"]])->then(result);
        return result;
    }

    DType componentTypeToDType(int componentType) {
        switch (componentType) {
            case 5120: return hotfish::DType::int8;
            case 5121: return hotfish::DType::uint8;
            case 5122: return hotfish::DType::int16;
            case 5123: return hotfish::DType::uint16;
            case 5124: return hotfish::DType::int32;
            case 5125: return hotfish::DType::uint32;
            case 5126: return hotfish::DType::float32;
            default: throw std::runtime_error("invalid componentType");
        }
    }

    int typeToSize(std::string_view type) {
        if (type == "SCALAR")
            return 1;
        else if (type == "VEC2")
            return 2;
        else if (type == "VEC3")
            return 3;
        else if (type == "VEC4" || type == "MAT2")
            return 4;
        else if (type == "MAT3")
            return 9;
        else if (type == "MAT4")
            return 16;
        throw std::runtime_error("invalid data type");
    }

    VertexLayout readVertexAccessor(const std::string& vertexType, int idx, int& bufferView, int& count) {
        auto acc = document["accessors"][idx];
        VertexLayout va {};
        va.dtype = componentTypeToDType(acc["componentType"]);
        std::string type = acc["type"];
        bool isVec3or4 = (type == "VEC3") || (type == "VEC4");
        va.elementCount = typeToSize(type);
        bufferView = acc["bufferView"];
        count = acc["count"];
        if (acc.contains("byteOffset"))
            va.byteOffset = acc["byteOffset"];
        if (acc.contains("sparse"))
            throw std::runtime_error("sparse not implemented");
        if (flipCoordinates && isVec3or4 && flippedAccessors.find(idx) == flippedAccessors.end()) {
            if (vertexType == "NORMAL" || vertexType == "POSITION" || vertexType == "TANGENT")
                flipAccessorVertices(idx, bufferView, va.byteOffset, count, va.elementCount, va.dtype); // TODO: can accessors overlap? spec is unclear on this
        }
        // TODO: bbox?
        return va;
    }

    std::vector<Skin::Matrix> readInverseBinds(size_t idx) {
        const auto& acc = document.at("accessors").at(idx);
        if (acc.at("type") != "MAT4" || acc.at("componentType") != 5126 || acc.contains("sparse"))
            throw std::runtime_error("expected a non-sparse float32 glTF inverse bind matrix accessor");
        const auto& bv = document.at("bufferViews").at(acc.at("bufferView").get<size_t>());
        const auto view = scene->resources[buffers.at(bv.at("buffer").get<size_t>())];
        const auto base = bv.value("byteOffset", size_t{0});
        const auto length = bv.at("byteLength").get<size_t>();
        const auto offset = acc.value("byteOffset", size_t{0});
        constexpr auto bytes = sizeof(Skin::Matrix);
        const auto stride = bv.value("byteStride", bytes);
        const auto count = acc.at("count").get<size_t>();
        if (base > view.size || length > view.size - base || offset > length || stride < bytes ||
            (count && (length - offset < bytes || count - 1 > (length - offset - bytes) / stride)))
            throw std::runtime_error("glTF inverse bind accessor exceeds its buffer view");
        std::vector<Skin::Matrix> matrices;
        for (size_t i = 0; i < count; ++i) {
            Skin::Matrix values;
            std::memcpy(values.data(), view.data + base + offset + i * stride, bytes);
            const auto converted = convertBasis(glm::make_mat4(values.data()));
            matrices.push_back(copyFloats<16>(glm::value_ptr(converted)));
        }
        return matrices;
    }

    static hotfish::PrimitiveTopology modeToTopology(int mode) {
        switch (mode) {
            case 0: return hotfish::PrimitiveTopology::POINT_LIST;
            case 1: return hotfish::PrimitiveTopology::LINE_LIST;
            case 2: throw std::runtime_error("line loops not supported");
            case 3: return hotfish::PrimitiveTopology::LINE_STRIP;
            case 4: return hotfish::PrimitiveTopology::TRIANGLE_LIST;
            case 5: return hotfish::PrimitiveTopology::TRIANGLE_STRIP;
            case 6: return hotfish::PrimitiveTopology::TRIANGLE_FAN;
            default: throw std::runtime_error("unrecognized topology mode");
        }
    }

    void flipAccessorVertices(int accIdx, int bvIdx, size_t byteOffset,
                              int count, int elementCount, DType dtype) {
        if (!dtype_is_float(dtype))
            throw std::runtime_error("vertices of non-float type are not supported");
        void (*flip)(char*);
        switch (dtype_size(dtype)) {
            case 4: flip = flipVertex<float>; break;
            case 8: flip = flipVertex<double>; break;
            default: throw std::runtime_error("only float and double vertex types are supported");
        }
        flippedAccessors.emplace(accIdx);
        auto bv = document["bufferViews"][bvIdx];
        int stride = elementCount * dtype_size(dtype);
        if (bv.contains("byteStride")) stride = bv["byteStride"];
        if (bv.contains("byteOffset")) byteOffset += (int)bv["byteOffset"];
        int bufIdx = bv["buffer"];
        auto view = scene->resources[buffers[bufIdx]];
        for (int i = 0; i < count; ++i) {
            if (byteOffset >= view.size)
                throw std::runtime_error("gltf binary resource is too small");
            flip(const_cast<char*>(view.data) + byteOffset);
            byteOffset += stride;
        }
    }

    template<typename T>
    static void flipVertex(char* data) {
        T* v = reinterpret_cast<T*>(data);
        T x = v[0], y = -v[2], z = v[1];
        v[0] = x;
        v[1] = y;
        v[2] = z;
    }

    bool haveVertexAttr(std::string_view name) {
        for (auto& va : vertexAttrs)
            if (va.name == name) return true;
        return false;
    }

    class TeqMeta : public SceneMetadata {
    public:
        Technique* technique;
        TeqMeta(Technique* t): technique(t) {}
    };

    Technique* getOpaqueTechnique() {
        if (opaqueTechnique == nullptr) {
            pipeline.parameters.add<RGBA>("baseColorFactor");
            pipeline.parameters.add<float>("metallicFactor");
            pipeline.parameters.add<float>("roughnessFactor");
            pipeline.parameters.add<int>("baseColorTexture");
            pipeline.parameters.add<int>("metallicRoughnessTexture");
            pipeline.parameters.add<int>("baseColorTextureUV");
            pipeline.parameters.add<int>("metallicRoughnessTextureUV");
            pipeline.textureSlots.push_back("baseColorTexture");
            pipeline.textureSlots.push_back("metallicRoughnessTexture");
            std::string metaname = "teq:GLTF_opaque";
            bool texcoords = haveVertexAttr("texcoord");
            if (!texcoords) metaname += "_nouv";
            auto cur = scene->getMetadata<TeqMeta>(metaname);
            if (cur) return cur->technique;
            auto g = ShaderGraph();
            auto mrUv = texcoords ? 
                  g.lookup<Vec2f>(binding("texcoord"), binding("metallicRoughnessTextureUV"))
                : g.makeVec2(0, 0);
            auto mrTex = g.split(g.tex("metallicRoughnessTexture", mrUv));
            auto texUv = texcoords ?
                  g.lookup<Vec2f>(binding("texcoord"), binding("baseColorTextureUV"))
                : g.makeVec2(0, 0);
            g.frag(g.pbr(
                g.tex("baseColorTexture", texUv) * g.param<RGBA>("baseColorFactor"),
                g.pin(mrTex->b) * g.param<float>("metallicFactor"),
                g.pin(mrTex->g) * g.param<float>("roughnessFactor"),
                1.4f, 1.0f,
                binding("normal")
            ));
            
            auto def = g.compile(vertexAttrs);
            // auto tq = scene->add<Technique>(def, pipeline);
            auto tq = scene->add<Technique>();
            tq->configuration = pipeline;
            tq->vertexInputs = def.vertexInputs;
            for (auto& stg : def.stages) {
                auto bound = stg.bind(pipeline);
                try {
                    tq->setShader(ShaderType(stg.type), bound);
                } catch(const hotfish::ShaderCompileError& err) {
                    std::cerr << "Shader compile error in stage " << stg.type << ":" << std::endl;
                    std::cerr << err.what() << std::endl;
                    std::cerr << std::setfill('-') << std::setw(80) << '-' << std::endl;
                    std::cout << bound.glsl() << std::endl;
                    std::cerr << std::setfill('-') << std::setw(80) << '-' << std::endl;
                    std::cerr << def.dotGraph() << std::endl;
                    std::terminate();
                }
            }
            opaqueTechnique = tq;
            scene->setMetadata(metaname, std::make_unique<TeqMeta>(tq));
        }
        return opaqueTechnique;
    }

    Scene* scene;
    json document;
    resource_resolver_t resolver;
    std::vector<resource_t> buffers;
    std::vector<resource_t> images;
    std::vector<Texture*> textures;
    std::vector<Material*> materials;
    std::vector<SceneNode*> meshes;
    std::vector<SceneNode*> nodes;
    std::vector<int> parents;
    std::vector<glm::mat4> locals;
    std::vector<Skin> skins;
    std::set<int> flippedAccessors;
    bool flipCoordinates;
    PipelineConfiguration pipeline = PipelineConfiguration::builtIn();
    VertexParameters vertexAttrs;
    Technique* opaqueTechnique = nullptr;
};

namespace hotfish {

HOTFISH_PUBLIC SceneNode* Scene::loadglTF(std::istream& stream, resource_resolver_t resolver) {
    Reader reader(this, stream, resolver, true);
    return reader.buildGraph();
}

} // namespace hotfish
