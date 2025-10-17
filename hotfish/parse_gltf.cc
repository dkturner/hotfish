#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using namespace hotfish;
using namespace hotfish::scene;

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
            auto res = scene->addResource(start, end);
            buffers.push_back(res);
        }
        this->document = json::parse(jsonText);
    }

    SceneNode* buildGraph() {
        readBuffers();
        readImages();
        readTextures();
        readMaterials();
        readMeshes();
        readSkins();
        readNodes();
        resolveSkins();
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
                auto res = scene->addResource(content.begin(), content.end());
                buffers.push_back(res);
            } else {
                auto file = resolver(uri, binary);
                std::istreambuf_iterator<char> start(*file), end;
                auto res = scene->addResource(start, end);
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
                    auto res = scene->addResource(content.begin(), content.end());
                    images.push_back(res);
                } else {
                    auto file = resolver(uri, binary);
                    std::istreambuf_iterator<char> start(*file), end;
                    auto res = scene->addResource(start, end);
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
                    images.push_back(scene->addResourceView(buffers[bufidx], byteofs, bytelen));
            } else {
                throw std::logic_error("unrecognized image node: " + img.dump());
            }
        }
    }

    void readTextures() {
        for (auto t : document["textures"]) {
            if (t.contains("source")) {
                auto res = images[t["source"]];
                auto view = scene->resources[res];
                auto node = scene->add<Texture>(res, view.size);
                textures.push_back(node);
            }
        }
    }

    void readMaterials() {
        for (auto m : document["materials"]) {
            auto node = scene->add<Material>();
            auto pbr = PhysicallyBasedMaterial {};
            // pbrMetallicRoughness
            auto p = m["pbrMetallicRoughness"];
            if (p.contains("baseColorFactor"))
                pbr.baseColor = readRGBA(p["baseColorFactor"]);
            if (p.contains("metallicFactor"))
                pbr.metallic = p["metallicFactor"];
            if (p.contains("roughnessFactor"))
                pbr.roughness = p["roughnessFactor"];
            if (p.contains("baseColorTexture")) {
                if (p["baseColorTexture"].contains("texCoord"))
                    pbr.baseColorTextureUV = p["baseColorTexture"]["texCoord"];
                pbr.baseColorTexture = TextureName::baseColor;
                node->setTexture("baseColor", textures[p["baseColorTexture"]["index"]]);
            }
            if (p.contains("metallicRoughnessTexture")) {
                if (p["metallicRoughnessTexture"].contains("texCoord"))
                    pbr.metallicRoughnessTextureUV = p["metallicRoughnessTexture"]["texCoord"];
                pbr.metallicRoughnessTexture = TextureName::metallicRoughness;
                node->setTexture("metallicRoughness", textures[p["metallicRoughnessTexture"]["index"]]);
            }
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
            materials.push_back(node);
        }
    }

    RGBA readRGBA(const json& node) {
        return RGBA {
            .r = node[0],
            .g = node[1],
            .b = node[2],
            .a = node[3]
        };
    }

    RGB readRGB(const json& node) {
        return RGB {
            .r = node[0],
            .g = node[1],
            .b = node[2]
        };
    }

    void readSkins() {
        // called before the nodes list is populated
        if (!document.contains("skins"))
            return;
        for (auto skin : document["skins"]) {
            skins.emplace_back(scene->add<Skin>());
        }
    }

    struct SkinRefs {
        SceneNode* joint;
        Transform* inverseBind;
    };
    void resolveSkins() {
        // called after the nodes list is populated
        if (!document.contains("skins")) return;
        int i = 0;
        for (auto skin : document["skins"]) {
            auto skinNode = skins[i];
            std::vector<SkinRefs> refs;
            for (int j : skin["joints"])
                refs.emplace_back(SkinRefs {.joint = transformNodes[j]});
            if (skin.contains("inverseBindMatrices")) {
                int ibm = skin["inverseBindMatrices"];
                auto xf = readMatrixAccessor(ibm);
                if (xf.size() < refs.size())
                    throw std::runtime_error("inverse bind matrix list smaller than joint list");
                for (int j = 0; j < refs.size(); ++j)
                    refs[j].inverseBind = xf[j];
            }
            for (auto& sr : refs)
                skinNode->addJoint(sr.joint, sr.inverseBind);
            if (skin.contains("skeleton"))
                skinNode->pivot = nodes[skin["skeleton"]];
            ++i;
        }
    }

    void readNodes() {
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
            Transform* xformNode = nullptr;
            std::vector<SceneNode*> states;
            std::vector<SceneNode*> actions;
            std::string name;
            if (n.contains("name")) name = n["name"];
            if (hasCamera)
                throw std::runtime_error("camera not implemented");
            if (hasXform) {
                if (n.contains("matrix")) {
                    std::vector<float> m = n["matrix"];
                    states.push_back(xformNode = createMatrix(m.data()));
                } else {
                    auto t = xformNode = scene->add<Transform>();
                    if (flipCoordinates) {
                        if (n.contains("scale"))
                            t->scale(n["scale"][0], n["scale"][2], n["scale"][1]);
                        if (n.contains("rotation"))
                            t->rotate(n["rotation"][0], -(float)n["rotation"][2], n["rotation"][1], n["rotation"][3]);
                        if (n.contains("translation"))
                            t->translate(n["translation"][0], -(float)n["translation"][2], n["translation"][1]);
                    } else {
                        if (n.contains("scale"))
                            t->scale(n["scale"][0], n["scale"][1], n["scale"][2]);
                        if (n.contains("rotation"))
                            t->rotate(n["rotation"][0], n["rotation"][1],
                                    n["rotation"][2], n["rotation"][3]);
                        if (n.contains("translation"))
                            t->translate(n["translation"][0], n["translation"][1],
                                        n["translation"][2]);
                    }
                    states.push_back(t);
                }
            }
            if (hasMesh)
                actions.push_back(meshes[n["mesh"]]);
            if (hasSkin)
                states.push_back(skins[n["skin"]]);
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
            if (xformNode == nullptr) // keep track of the transform nodes for skinning
                transformNodes.push_back(nodes.back());
            else
                transformNodes.push_back(xformNode);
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
        auto mesh = scene->add<Mesh>();
        std::map<int, int> bindingIndices;
        for (auto& a : data["attributes"].items()) {
            int bufferView, count;
            auto attr = readVertexAccessor(a.key(), a.value(), bufferView, count);
            auto it = bindingIndices.find(bufferView);
            if (it == bindingIndices.end()) {
                int index = mesh->vertexBindings.size();
                bindingIndices[bufferView] = index;
                mesh->vertexBindings.emplace_back(VertexBinding{});
                VertexBinding& binding = mesh->vertexBindings[index];
                auto bv = document["bufferViews"][bufferView];
                binding.resource = buffers[bv["buffer"]];
                binding.byteLength = bv["byteLength"];
                binding.byteOffset = bv.contains("byteOffset") ? (int)bv["byteOffset"] : 0;
                binding.stride =
                    bv.contains("byteStride")
                        ? (int)bv["byteStride"]
                        : attr.elementCount * dtype_size(attr.dtype);
                binding.attributes.push_back(
                    {.attribute = attr, .name = a.key()});
            } else {
                VertexBinding& binding = mesh->vertexBindings[it->second];
                binding.attributes.push_back({.attribute=attr, .name=a.key()});
            }
        }
        if (data.contains("mode"))
            mesh->topology = modeToTopology(data["mode"]);
        if (data.contains("indices")) {
            auto acc = document["accessors"][(int)data["indices"]];
            auto bv = document["bufferViews"][(int)acc["bufferView"]];
            mesh->indexBinding = {
                .resource = buffers[bv["buffer"]],
                .byteOffset = 0,
                .indexCount = acc["count"],
                .dtype = componentTypeToDType(acc["componentType"])
            };
            if (bv.contains("byteOffset"))
                mesh->indexBinding.byteOffset += (int)bv["byteOffset"];
            if (acc.contains("byteOffset"))
                mesh->indexBinding.byteOffset += (int)acc["byteOffset"];
        }
        SceneNode* result = mesh;
        if (data.contains("material"))
            result = scene->add<Apply>()->set(materials[data["material"]])->then(result);
        return result;
    }

    DType componentTypeToDType(int componentType) {
        switch (componentType) {
            case 5120: return hotfish::int8;
            case 5121: return hotfish::uint8;
            case 5122: return hotfish::int16;
            case 5123: return hotfish::uint16;
            case 5124: return hotfish::int32;
            case 5125: return hotfish::uint32;
            case 5126: return hotfish::float32;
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

    VertexAttribute readVertexAccessor(const std::string& vertexType, int idx, int& bufferView, int& count) {
        auto acc = document["accessors"][idx];
        VertexAttribute va {};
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
            if (vertexType == VERTEX_NORMAL || vertexType == VERTEX_POSITION || vertexType == VERTEX_TANGENT)
                flipAccessorVertices(idx, bufferView, va.byteOffset, count, va.elementCount, va.dtype); // TODO: can accessors overlap? spec is unclear on this
        }
        // TODO: bbox?
        return va;
    }

    std::vector<Transform*> readMatrixAccessor(int idx) {
        auto acc = document["accessors"][idx];
        auto dtype = componentTypeToDType(acc["componentType"]);
        std::string type = acc["type"];
        if (type != "MAT4")
            throw std::runtime_error("expected a matrix accessor, found type " + type);
        int count = acc["count"];
        auto bufferView = document["bufferViews"][int(acc["bufferView"])];
        size_t byteOffset = bufferView.contains("byteOffset") ? int(bufferView["byteOffset"]) : 0;
        if (acc.contains("byteOffset")) byteOffset = acc["byteOffset"];
        if (acc.contains("sparse"))
            throw std::runtime_error("sparse not implemented");
        size_t stride = dtype_size(dtype) * 16;
        auto view = scene->resources[buffers[bufferView["buffer"]]];
        auto data = view.data + byteOffset;
        std::vector<Transform*> transforms;
        for (int i = 0; i < count; ++ i) {
            if (dtype == DType::float32)
                transforms.push_back(createMatrix(reinterpret_cast<const float*>(data)));
            else
                transforms.push_back(createMatrix(reinterpret_cast<const double*>(data)));
            data += stride;
        }
        return std::move(transforms);
    }

    template <typename Float>
    Transform* createMatrix(const Float* m) {
        if (flipCoordinates) {
            return scene->add<Transform>(
                m[0], -m[2], m[1], m[3], -m[8], m[10], -m[9], -m[11], m[4],
                -m[6], m[5], m[7], m[12], -m[14], m[13], m[15]);
        } else {
            return scene->add<Transform>(m);
        }
    }

    static hotfish::PrimitiveTopology modeToTopology(int mode) {
        switch (mode) {
            case 0: return hotfish::POINT_LIST;
            case 1: return hotfish::LINE_LIST;
            case 2: throw std::runtime_error("line loops not supported");
            case 3: return hotfish::LINE_STRIP;
            case 4: return hotfish::TRIANGLE_LIST;
            case 5: return hotfish::TRIANGLE_STRIP;
            case 6: return hotfish::TRIANGLE_FAN;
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

    Scene* scene;
    json document;
    resource_resolver_t resolver;
    std::vector<resource_t> buffers;
    std::vector<resource_t> images;
    std::vector<Texture*> textures;
    std::vector<Material*> materials;
    std::vector<SceneNode*> meshes;
    std::vector<SceneNode*> nodes;
    std::vector<SceneNode*> transformNodes;
    std::vector<Skin*> skins;
    std::set<int> flippedAccessors;
    bool flipCoordinates;
};

namespace hotfish {

HOTFISH_PUBLIC SceneNode* Scene::loadglTF(std::istream& stream, resource_resolver_t resolver) {
    Reader reader(this, stream, resolver, true);
    return reader.buildGraph();
}

} // namespace hotfish