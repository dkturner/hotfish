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

    hotfish::SceneNode* addToScene(hotfish::Scene* scene) const {
        std::map<std::string, MeshBuilder> meshes;
        extractMeshBuilders(meshes);
        auto container = scene->add<hotfish::Container>();
        for (auto kv : meshes) {
            auto mesh = scene->add<hotfish::Mesh>();
            mesh->name = kv.first;
            container->add(mesh);
            hotfish::VertexBinding vb {};
            vb.resource = scene->addResource(
                kv.second.meshData.begin(), kv.second.meshData.end());
            mesh->indexResource = scene->addResource(
                kv.second.triangles.begin(), kv.second.triangles.end());
            vb.stride = kv.second.stride;
            int nAttrs = vb.stride / (3 * 4);
            for (int i = 0; i < nAttrs; ++i) {
                vb.attributes.push_back(hotfish::VertexAttribute{
                    .location = i,
                    .offset = i * (3 * 4),
                    .size = 3 * 4,
                    .dtype = hotfish::DType::float32
                });
            }
            mesh->vertexBindings.emplace_back(std::move(vb));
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
        std::vector<glm::vec3> meshData;
        std::vector<uint32_t> triangles;
        std::map<std::tuple<int, int, int>, int> bufLoc;
        int locsUsed;
        int stride;
    };
    std::vector<glm::vec3> vertices;
    std::vector<glm::vec3> texCoords;
    std::vector<glm::vec3> normals;
    std::vector<FaceDef> faces;
    std::string currentGroup = "object";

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
        for (int i = 0; i < texCoords.size(); ++ i)
            texCoords[i].y = 1 - texCoords[i].y;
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
                    int stride = 3 * 4;
                    mesh->meshData.push_back(vertices[fd.vertices[i]]);
                    if (fd.texCoords.has_value()) {
                        stride += 3 * 4;
                        mesh->meshData.push_back(
                            texCoords[fd.texCoords.value()[i]]);
                    }
                    if (fd.normals.has_value()) {
                        stride += 3 * 4;
                        mesh->meshData.push_back(
                            normals[fd.normals.value()[i]]);
                    }
                    if (stride != mesh->stride && mesh->stride > 0) {
                        int nOld = mesh->stride / (3 * 4);
                        int nInsert = (stride - mesh->stride) / (3 * 4);
                        for (int j = loc - 1; j >= 0; --j)
                            for (int k = 0; k < nInsert; ++k)
                                mesh->meshData.insert(
                                    mesh->meshData.begin() + (j * nOld + 1),
                                    glm::vec3(0));
                    }
                    mesh->stride = stride;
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
HOTFISH_PUBLIC SceneNode* Scene::loadWavefrontObj(std::istream &stream) {
    auto reader = WavefrontObjReader(stream);
    return reader.addToScene(this);
}

HOTFISH_PUBLIC SceneNode* Scene::loadWavefrontObj(std::string_view filename) {
    std::ifstream stream(filename.data(), std::ios::in);
    return loadWavefrontObj(stream);
}

}  // namespace hotfish