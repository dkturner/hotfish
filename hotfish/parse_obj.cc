#define HOTFISH_SAUCE
#include <fstream>
#include <glm/glm.hpp>
#include <sstream>

#include "common.hpp"

class WavefrontObjReader {
   public:
    WavefrontObjReader(std::istream &stream) { parse(stream); }

    WavefrontObjReader(std::string_view filename) {
        auto stream = std::ifstream(filename.data());
        parse(stream);
    }

    int vertexCount() const { return vertices.size(); }
    int faceCount() const { return faces.size(); }

   private:
    struct FaceDef {
        std::vector<int> vertices;
        std::optional<std::vector<int>> texCoords;
        std::optional<std::vector<int>> normalCoords;
    };
    std::vector<glm::vec4> vertices;
    std::vector<FaceDef> faces;

    void parse(std::istream &stream) {
        std::string line;
        while (std::getline(stream, line)) {
            if (line.length() == 0) continue;
            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd;
            if (cmd.length() == 0 || cmd[0] == '#') continue;
            if (cmd == "v")
                readVertex(iss);
            else if (cmd == "f")
                readFace(iss);
        }
    }

    void readVertex(std::istream &stream) {
        glm::vec4 vertex;
        stream >> vertex.x >> vertex.y >> vertex.z;
        if (stream.eof())
            vertex.w = 1;
        else
            stream >> vertex.w;
        vertices.push_back(vertex);
    }

    void readFace(std::istream &stream) {
        FaceDef face;
        int index = -1;
        while (!stream.eof()) {
            ++index;
            int v;
            stream >> v;
            if (v < 0) v += vertices.size();
            face.vertices.push_back(v);
            if (stream.eof()) break;
            if (stream.peek() != '/') continue;
            char ch;
            stream >> ch;
            if (stream.eof()) break;
            if (stream.peek() != '/') {
                stream >> v;
                if (v < 0) v += vertices.size();
                if (!face.texCoords.has_value()) {
                    face.texCoords = std::vector<int>();
                    face.texCoords->resize(index + 1);
                }
                face.texCoords.value()[index] = v;
            }
            if (stream.eof()) break;
            if (stream.peek() != '/') continue;
            stream >> ch;
            if (stream.eof()) break;
            stream >> v;
            if (v < 0) v += vertices.size();
            if (!face.normalCoords.has_value()) {
                face.normalCoords = std::vector<int>();
                face.normalCoords->resize(index + 1);
            }
            face.normalCoords.value()[index] = v;
        }
        faces.push_back(face);
    }
};

namespace hotfish {
std::unique_ptr<Scene> Scene::loadObj(std::istream &stream) {
    auto reader = WavefrontObjReader(stream);
    return nullptr;
}

std::unique_ptr<Scene> Scene::loadObj(std::string_view filename) {
    std::ifstream stream(filename.data());
    return loadObj(stream);
}

}  // namespace hotfish