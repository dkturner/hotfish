#define HOTFISH_SAUCE
#include <fstream>
#include <glm/glm.hpp>
#include <sstream>

#include "common.hpp"
#include <hotfish/scenegraph.hpp>

class WavefrontObjReader {
   public:
    WavefrontObjReader(std::istream &stream) { parse(stream); }

    WavefrontObjReader(std::string_view filename) {
        auto stream = std::ifstream(filename.data(), std::ios::in);
        parse(stream);
    }

    int vertexCount() const { return vertices.size(); }
    int faceCount() const { return faces.size(); }

    hotfish::scene::SceneNode* addToScene(hotfish::scene::Scene* scene) const {
        std::map<std::string, MeshBuilder> meshes;
        extractMeshBuilders(meshes);
        auto resource = createBuffer(scene, meshes);
        auto container = scene->add<hotfish::scene::Container>();
        for (auto kv : meshes) {
            auto mesh = scene->add<hotfish::scene::Mesh>();
            mesh->name = kv.first;
            container->add(mesh);
            mesh->indexBinding = {
                .resource = scene->addResource(kv.second.triangles.begin(),
                                               kv.second.triangles.end()),
                .byteOffset = 0,
                .indexCount = kv.second.triangles.size(),
                .dtype = hotfish::int32
            };
            mesh->vertexBindings.emplace_back(hotfish::scene::VertexBinding {
                .resource = resource,
                .stride = 3 * sizeof(float),
                .byteOffset = kv.second.vertexOffset,
                .byteLength = kv.second.vertexData.size() * 3 * 4,
                .attributes = { {
                    .attribute = { 
                        .location = 0,
                        .byteOffset = 0,
                        .elementCount = 3,
                        .dtype=hotfish::DType::float32
                    },
                    .name = hotfish::scene::VERTEX_POSITION
                } }
            });
            if (kv.second.normalData.size() > 0) {
                mesh->vertexBindings.emplace_back(hotfish::scene::VertexBinding {
                    .resource = resource,
                    .stride = 3 * sizeof(float),
                    .byteOffset = kv.second.normalOffset,
                    .byteLength = kv.second.normalData.size() * 3 * 4,
                    .attributes = { {
                        .attribute = { 
                            .location = 1,
                            .byteOffset = 0,
                            .elementCount = 3,
                            .dtype=hotfish::DType::float32
                        },
                        .name = hotfish::scene::VERTEX_NORMAL
                    } }
                });
            }
            size_t texCoordSize = tex2 ? 2 : 3;
            if (kv.second.textureData.size() > 0) {
                mesh->vertexBindings.emplace_back(hotfish::scene::VertexBinding {
                    .resource = resource,
                    .stride = texCoordSize * sizeof(float),
                    .byteOffset = kv.second.textureOffset,
                    .byteLength = kv.second.textureData.size() * texCoordSize,
                    .attributes = { {
                        .attribute = { 
                            .location = 2,
                            .byteOffset = 0,
                            .elementCount = texCoordSize,
                            .dtype = hotfish::DType::float32
                        },
                        .name = hotfish::scene::VERTEX_TEXCOORD_0
                    } }
                });
            }
        }
        return container;
    }

   private:
    struct FaceDef {
        std::string group;
        std::vector<int> vertices;
        std::optional<std::vector<int>> texCoords;
        std::optional<std::vector<int>> normals;
    };

    struct MeshBuilder {
        std::vector<float> vertexData;
        std::vector<float> normalData;
        std::vector<float> textureData;
        std::vector<uint32_t> triangles;
        std::map<std::tuple<int, int, int>, int> bufLoc;
        int locsUsed;
        size_t vertexOffset;
        size_t normalOffset;
        size_t textureOffset;
    };
    std::vector<glm::vec3> vertices;
    std::vector<glm::vec3> texCoords;
    std::vector<glm::vec3> normals;
    std::vector<FaceDef> faces;
    std::string currentGroup = "object";
    bool tex2 = true;

    void parse(std::istream &stream) {
        std::string line;
        while (std::getline(stream, line)) {
            if (line.length() == 0) continue;
            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd >> std::ws;
            if (cmd.length() == 0 || cmd[0] == '#') continue;
            if (cmd == "v")
                readVertex(vertices, iss);
            else if (cmd == "vt")
                readVertex(texCoords, iss);
            else if (cmd == "vn")
                readVertex(normals, iss);
            else if (cmd == "f")
                readFace(iss);
            else if (cmd == "g")
                std::getline(iss, currentGroup);
        }
        transformVertices(vertices);
        transformVertices(normals);
        for (int i = 0; i < texCoords.size(); ++ i) {
            texCoords[i].y = 1 - texCoords[i].y;
            if (texCoords[i].z != 0)
                tex2 = false;
        }
    }

    void transformVertices(std::vector<glm::vec3>& list) {
        for (int i = 0; i < list.size(); ++ i) {
            auto v = list[i];
            list[i] = glm::vec3(v.x, -v.z, v.y);
        }
    }

    void readVertex(std::vector<glm::vec3>& list, std::istream &stream) {
        glm::vec3 vertex;
        stream >> vertex.x >> vertex.y >> vertex.z;
        list.push_back(vertex);
    }

    void readFace(std::istream &stream) {
        FaceDef face;
        face.group = currentGroup;
        int index = -1;
        while (!stream.eof()) {
            ++index;
            int v;
            stream >> v;
            if (v < 0)
                v += vertices.size();
            else
                v -= 1;
            face.vertices.push_back(v);
            if (stream.eof()) break;
            if (stream.peek() != '/') continue;
            char ch;
            stream >> ch;
            if (stream.eof()) break;
            if (stream.peek() != '/') {
                stream >> v;
                if (v < 0)
                    v += texCoords.size();
                else
                    v -= 1;
                if (!face.texCoords.has_value()) {
                    face.texCoords = std::vector<int>();
                    face.texCoords->resize(index);
                }
                face.texCoords->push_back(v);
            }
            if (stream.eof()) break;
            if (stream.peek() != '/') continue;
            stream >> ch;
            if (stream.eof()) break;
            stream >> v;
            if (v < 0)
                v += normals.size();
            else
                v -= 1;
            if (!face.normals.has_value()) {
                face.normals = std::vector<int>();
                face.normals->resize(index);
            }
            face.normals->push_back(v);
        }
        faces.push_back(face);
    }

    hotfish::scene::resource_t createBuffer(hotfish::scene::Scene* scene, std::map<std::string, MeshBuilder>& meshes) const {
        std::vector<float> data;
        for (auto it = meshes.begin(); it != meshes.end(); ++ it) {
            it->second.vertexOffset = data.size() * 4;
            data.insert(data.end(), it->second.vertexData.begin(), it->second.vertexData.end());
            it->second.normalOffset = data.size() * 4;
            if (it->second.normalData.size() > 0)
                data.insert(data.end(), it->second.normalData.begin(), it->second.normalData.end());
            it->second.textureOffset = data.size() * 4;
            if (it->second.textureData.size() > 0)
                data.insert(data.end(), it->second.textureData.begin(), it->second.textureData.end());
        }
        return scene->addResource(data.begin(), data.end());
    }

    void extractMeshBuilders(std::map<std::string, MeshBuilder>& meshes) const {
        int created = 0;
        int reused = 0;
        for (auto fd : faces) {
            int n = std::size(fd.vertices);
            if (n != 3)
                throw std::runtime_error(
                    "don't yet support non-triangular faces for OBJ files");
            auto mesh = &meshes.try_emplace(fd.group).first->second;
            for (int i = 0; i < n; ++i) {
                auto key = std::tuple(
                    fd.vertices[i],
                    fd.texCoords.has_value() ? fd.texCoords.value()[i] : 0,
                    fd.normals.has_value() ? fd.normals.value()[i] : 0);
                auto locPtr = mesh->bufLoc.find(key);
                int loc;
                if (locPtr == mesh->bufLoc.end()) {
                    loc = mesh->locsUsed;
                    ++mesh->locsUsed;
                    mesh->bufLoc[key] = loc;
                    auto& vtx = vertices[fd.vertices[i]];
                    mesh->vertexData.push_back(vtx.x);
                    mesh->vertexData.push_back(vtx.y);
                    mesh->vertexData.push_back(vtx.z);
                    if (fd.normals.has_value()) {
                        auto& nml = normals[fd.normals.value()[i]];
                        mesh->normalData.push_back(nml.x);
                        mesh->normalData.push_back(nml.y);
                        mesh->normalData.push_back(nml.z);
                    }
                    if (fd.texCoords.has_value()) {
                        auto& tuv = texCoords[fd.texCoords.value()[i]];
                        mesh->textureData.push_back(tuv.x);
                        mesh->textureData.push_back(tuv.y);
                        if (!tex2)
                            mesh->textureData.push_back(tuv.z);
                    }
                    // if (stride != mesh->stride && mesh->stride > 0) {
                    //     int nOld = mesh->stride / (3 * 4);
                    //     int nInsert = (stride - mesh->stride) / (3 * 4);
                    //     for (int j = loc - 1; j >= 0; --j)
                    //         for (int k = 0; k < nInsert; ++k)
                    //             mesh->meshData.insert(
                    //                 mesh->meshData.begin() + (j * nOld + 1),
                    //                 glm::vec3(0));
                    // }
                    // mesh->stride = stride;
                    ++created;
                } else {
                    ++reused;
                    loc = locPtr->second;
                }
                mesh->triangles.push_back(loc);
            }
        }
        // std::cout << created << " / " << reused << std::endl;
    }
};

namespace hotfish {
namespace scene {

HOTFISH_PUBLIC SceneNode* Scene::loadWavefrontObj(std::istream &stream) {
    auto reader = WavefrontObjReader(stream);
    return reader.addToScene(this);
}

HOTFISH_PUBLIC SceneNode* Scene::loadWavefrontObj(std::string_view filename) {
    std::ifstream stream(filename.data(), std::ios::in);
    return loadWavefrontObj(stream);
}

}  // namespace scene
}  // namespace hotfish