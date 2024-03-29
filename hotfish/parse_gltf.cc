#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using namespace hotfish;

class Reader {
   public:
    Reader(Scene* scene, json& document, resource_resolver_t resolver, bool flipCoordinates=true) :
        scene(scene), document(document), resolver(resolver), flipCoordinates(flipCoordinates) {
    }

    SceneNode* buildGraph() {
        readBuffers();
        readMeshes();
        readNodes();
        for (auto it : document["scenes"]) {
            auto node = scene->add<Container>();
            node->name = it["name"];
            for (auto ci : it["nodes"]) {
                node->add(nodes[ci]);
            }
            return node;
        }
        return nullptr;
    }

    void readBuffers() {
        for (auto buf : document["buffers"]) {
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

    void readNodes() {
        for (auto n : document["nodes"]) {
            bool hasXform = n.contains("matrix") || n.contains("translation") 
                         || n.contains("rotation") || n.contains("scale");
            bool hasMesh = n.contains("mesh");
            bool hasCamera = n.contains("camera");
            bool hasSkin = n.contains("skin");
            bool hasWeights = n.contains("weights");
            if (hasSkin || hasWeights)
                throw std::runtime_error("skins and weights not implemented");
            auto content = scene->add<Container>();
            nodes.push_back(content);
            if (n.contains("name")) content->name = n["name"];
            if (hasCamera)
                throw std::runtime_error("camera not implemented");
            if (hasXform) {
                if (n.contains("matrix")) {
                    auto m = n["matrix"];
                    content->add(scene->add<Transform>(m));
                } else {
                    auto t = scene->add<Transform>();
                    if (n.contains("scale"))
                        t->scale(n["scale"][0], n["scale"][1], n["scale"][2]);
                    if (n.contains("rotation"))
                        t->rotate(n["rotation"][0], n["rotation"][1],
                                  n["rotation"][2], n["rotation"][3]);
                    if (n.contains("translation"))
                        t->translate(n["translation"][0], n["translation"][1],
                                     n["translation"][2]);
                    content->add(t);
                }
            }
            if (hasMesh) {
                content->add(meshes[n["mesh"]]);
            }
        }
        auto it = nodes.begin();
        for (auto n : document["nodes"]) {
            if (n.contains("children") && n["children"].size() > 0) {
                auto children = scene->add<Container>();
                children->name = "children";
                (*it)->add(children);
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
                    m->name = mesh["name"];
                    meshes.push_back(m);
                } else {
                    container->add(m);
                }
            }
        }
    }

    Mesh* readPrimitive(json data) {
        auto mesh = scene->add<Mesh>();
        std::map<int, int> bindingIndices;
        for (auto& a : data["attributes"].items()) {
            int bufferView, count;
            auto attr = readVertexAccessor(a.value(), bufferView, count);
            auto it = bindingIndices.find(bufferView);
            if (it == bindingIndices.end()) {
                int index = mesh->vertexBindings.size();
                bindingIndices[bufferView] = index;
                mesh->vertexBindings.emplace_back(VertexBinding{});
                VertexBinding& binding = mesh->vertexBindings[index];
                auto bv = document["bufferViews"][bufferView];
                binding.resource = buffers[bv["buffer"]];
                binding.byteLength = bv["byteLength"];
                binding.byteOffset = bv["byteOffset"];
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
        // TODO: material
        return mesh;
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

    VertexAttribute readVertexAccessor(int idx, int& bufferView, int& count) {
        auto acc = document["accessors"][idx];
        VertexAttribute va {};
        va.dtype = componentTypeToDType(acc["componentType"]);
        std::string type = acc["type"];
        va.elementCount = typeToSize(type);
        bufferView = acc["bufferView"];
        count = acc["count"];
        if (acc.contains("byteOffset"))
            va.byteOffset = acc["byteOffset"];
        if (acc.contains("sparse"))
            throw std::runtime_error("sparse not implemented");
        // TODO: bbox?
        return va;

        /*
    {
      "bufferView": 1,
      "componentType": 5126,
      "count": 1572,
      "max": [
        -126.97132873535156,
        -302.76168823242188,
        30.550861358642578
      ],
      "min": [
        -185.09550476074219,
        -398.29177856445312,
        -31.817121505737305
      ],
      "type": "VEC3"
    },

        */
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

    Scene* scene;
    json& document;
    resource_resolver_t resolver;
    std::vector<resource_t> buffers;
    std::vector<SceneNode*> meshes;
    std::vector<Container*> nodes;
    bool flipCoordinates;
};

namespace hotfish {

HOTFISH_PUBLIC SceneNode* Scene::loadglTF(std::istream& stream, resource_resolver_t resolver) {
    json data = json::parse(stream);
    Reader reader(this, data, resolver);
    return reader.buildGraph();
}

} // namespace hotfish