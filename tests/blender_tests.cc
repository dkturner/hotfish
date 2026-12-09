// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/scenegraph.hpp>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <bit>
#include <fstream>
#include <sstream>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::scene;

template<typename Predicate>
static bool containsInstruction(const Shader& shader, uint16_t opcode, Predicate predicate) {
    // SPIR-V instruction words encode the word count in their high 16 bits.
    const auto* words = shader.data();
    const auto size = shader.sizeBytes() / sizeof(uint32_t);
    for (size_t i = 5; i < size;) {
        const auto count = words[i] >> 16;
        if (count == 0 || i + count > size) throw std::runtime_error("Malformed generated SPIR-V");
        if (uint16_t(words[i]) == opcode && predicate(words + i, count)) return true;
        i += count;
    }
    return false;
}

int main() {
    using namespace boost::ut;

    "blender_5_compressed_mesh_and_relative_texture"_test = [] {
        // Blender 5.3 saved this cube with compression, two material slots, and two UV maps.
        // ChosenUV is the render UV, with a constant value of (0.25, 0.125).
        const auto filename = std::filesystem::relative(HOTFISH_BLENDER_5_TEST_ASSET).string();
        Scene scene;
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(filename));
        auto* cube = root ? root->child<Apply>("Cube") : nullptr;
        const auto* mesh = cube ? cube->child<Mesh>("") : nullptr;
        const auto* geometry = mesh ? mesh->polygonGeometry() : nullptr;
        if (!geometry) throw std::runtime_error("Blender 5 import is missing the cube mesh");
        expect(geometry->numVertices() == 8_i);
        expect(geometry->numPolygons() == 6_i);
        expect(mesh->indexCount() == 36_i);
        auto uvStream = mesh->getVertexStream("texcoord");
        std::vector<float> uv(uvStream->bytesRemaining() / sizeof(float));
        expect(!uv.empty());
        expect(uvStream->fetchChunk(reinterpret_cast<char*>(uv.data()), uv.size() * sizeof(float)) ==
               uv.size() * sizeof(float));
        for (size_t i = 0; i + 1 < uv.size(); i += 2) {
            expect(uv[i] == 0.25f);
            expect(uv[i + 1] == 0.875f);
        }
        auto* material = cube->child<Material>("");
        auto* texture = material ? material->texture("tex_1") : nullptr;
        if (!texture) throw std::runtime_error("Blender 5 import is missing the image texture");
        const auto image = scene.resources[texture->imageResource()];
        expect(image.size == 69_u);
        expect(std::string_view(image.data, 8) == "\x89PNG\r\n\x1a\n");

        std::ifstream stream(HOTFISH_BLENDER_5_TEST_ASSET, std::ios::binary);
        std::string imagePath;
        expect(throws<std::runtime_error>([&] {
            scene.loadBlender(stream, [&](std::string_view path, ResourceResolveMode) {
                imagePath = path;
                return std::make_unique<std::istringstream>();
            });
        }));
        expect(imagePath == "textures/color.png");
    };

    "blender_shader_fan_out_colors_and_displacement"_test = [] {
        auto containsConstant = [](const Shader& shader, float value) {
            constexpr uint16_t opConstant = 43;
            return containsInstruction(shader, opConstant, [value](const uint32_t* words, uint32_t count) {
                return count == 4 && words[3] == std::bit_cast<uint32_t>(value);
            });
        };

        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "materials.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        if (!root) throw std::runtime_error("Blender material test has no scene root");
        auto material = [&](std::string_view name) {
            auto* object = root->child<Apply>(name);
            auto* result = object ? object->child<Material>("") : nullptr;
            if (!result) throw std::runtime_error("Blender material is missing for " + std::string(name));
            return result;
        };
        const auto* red = material("Red")->technique();
        const auto* blue = material("Blue")->technique();
        expect(red != blue);
        expect(containsConstant(red->shader(ShaderType::fragment), 0.75f));
        expect(containsConstant(blue->shader(ShaderType::fragment), 0.875f));

        // A single Color output feeds two fragment sockets and the vertex height.
        const auto* textured = material("TextureDisplacement");
        auto* texture = textured->texture("tex_1");
        expect(texture && texture == textured->texture("tex_2"));
        expect(texture && !texture->usesSRGB());
        const auto& fragment = textured->technique()->shader(ShaderType::fragment);
        const auto& vertex = textured->technique()->shader(ShaderType::vertex);
        constexpr uint16_t opSampleImplicitLod = 87;
        constexpr uint16_t opSampleExplicitLod = 88;
        const auto any = [](const uint32_t*, uint32_t) { return true; };
        expect(containsInstruction(fragment, opSampleImplicitLod, any));
        expect(containsInstruction(vertex, opSampleExplicitLod, any));
        expect(!containsConstant(fragment, 0.296875f)); // Base Color fallback
        expect(!containsConstant(fragment, 0.3125f));   // Roughness fallback

        auto* vectorObject = root->child<Apply>("VectorDisplacement");
        auto* vectorMesh = vectorObject ? vectorObject->child<Mesh>("") : nullptr;
        if (!vectorMesh) throw std::runtime_error("Blender vector displacement mesh is missing");
        const auto tangentBytes = vectorMesh->getVertexStream("tangent")->bytesRemaining();
        expect(tangentBytes > 0_u);
        expect(tangentBytes * 3 == vectorMesh->getVertexStream("position")->bytesRemaining() * 4);
        const auto& vectorVertex = material("VectorDisplacement")->technique()->shader(ShaderType::vertex);
        // Compilers may fold the authored component and its scale into a single literal.
        expect(containsConstant(vectorVertex, 0.75f) || containsConstant(vectorVertex, 0.375f));
    };

    "blender_rejects_truncated_blocks_and_invalid_dna"_test = [] {
        auto check = [](const std::string& data, std::string_view message) {
            Scene scene;
            std::istringstream stream(data);
            try {
                scene.loadBlender(stream);
                expect(false) << "import accepted invalid Blender data";
            } catch (const std::runtime_error& error) {
                expect(std::string_view(error.what()).find(message) != std::string_view::npos) << error.what();
            }
        };
        auto block = [](std::string code, int size) {
            code.resize(24, '\0');
            code[4] = static_cast<char>(size);
            return code;
        };
        const std::string header = "BLENDER-v405";
        check("BLENDER17-01v", "Truncated Blender file header");
        check(header + block("DATA", 64), "Truncated Blender block data");
        check(header + block("GLOB", 0) + block("DNA1", 4) + "SDNA" + block("ENDB", 0),
              "Truncated Blender SDNA record");

        std::ifstream fixture(HOTFISH_BLENDER_5_TEST_ASSET, std::ios::binary);
        std::string compressed{std::istreambuf_iterator<char>(fixture), {}};
        check(compressed.substr(0, compressed.size() / 2), "Truncated compressed Blender file");
    };

    "blender_armature_and_vertex_weights"_test = [] {
        Scene scene;
        std::ifstream file(HOTFISH_BLENDER_TEST_ASSET, std::ios::binary);
        if (!file)
            throw std::runtime_error("could not open the Blender test asset");
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(file));
        if (!root)
            throw std::runtime_error("Blender import has no scene root");
        auto* human = root->child<Apply>("Human");
        if (!human)
            throw std::runtime_error("Blender import is missing the armature object");
        for (const auto name : {"Body", "Jeans", "Shirt", "Eyes", "Hair", "Eyebrows"}) {
            auto* object = human->child<Apply>(name);
            auto* skinned = object ? object->child<Apply>("") : nullptr;
            if (!skinned || !skinned->skin())
                throw std::runtime_error(std::string("missing skin for ") + name);
            const std::string_view objectName(name);
            if (objectName == "Body" || objectName == "Hair" || objectName == "Eyebrows") {
                const auto* material = object->child<Material>("");
                if (!material) throw std::runtime_error(std::string("missing material for ") + name);
                const auto& shader = material->technique()->shader(ShaderType::fragment);
                constexpr uint16_t opKill = 252;
                constexpr uint16_t opTerminateInvocation = 4416;
                const auto any = [](const uint32_t*, uint32_t) { return true; };
                const bool discards = containsInstruction(shader, opKill, any) ||
                                      containsInstruction(shader, opTerminateInvocation, any);
                expect(discards == (objectName != "Body")) << name;
            }
            const auto& skin = *skinned->skin();
            expect(skin.joints.size() == 31_u);
            std::vector<glm::mat4> globals;
            const auto sceneToMesh = glm::make_mat4(skin.sceneToMesh.data());
            for (const auto& joint : skin.joints) {
                const auto& p = joint.restPose;
                const auto local = glm::make_mat4(joint.parentTransform.data())
                    * glm::translate(glm::mat4(1), glm::make_vec3(p.translation.data()))
                    * glm::mat4_cast(glm::quat(p.rotation[3], p.rotation[0], p.rotation[1], p.rotation[2]))
                    * glm::scale(glm::mat4(1), glm::make_vec3(p.scale.data()));
                const auto global = joint.parent < 0 ? local : globals.at(joint.parent) * local;
                globals.push_back(global);
                const auto restSkin = sceneToMesh * global * glm::make_mat4(joint.inverseBind.data());
                for (int col = 0; col < 4; ++col)
                    expect(glm::length(restSkin[col] - glm::mat4(1)[col]) < 1e-4f) << name << joint.name;
            }
            if (std::string_view(name) == "Eyes") {
                const auto meshToScene = glm::inverse(sceneToMesh);
                expect(std::abs(meshToScene[1][2] - 0.09912f) < 1e-5f);
                expect(std::abs(meshToScene[3][2] - 1.78895f) < 1e-5f);
            }
            if (std::string_view(name) == "Shirt") {
                auto* mesh = skinned->child<Mesh>("");
                if (!mesh)
                    throw std::runtime_error("Blender import is missing the shirt mesh");
                auto positions = mesh->getVertexStream("position");
                auto weights = mesh->getVertexStream("weights[1]");
                auto indices = mesh->getVertexStream("joints[1]");
                const auto vertices = positions->bytesRemaining() / (3 * sizeof(float));
                expect(indices->bytesRemaining() == vertices * 4 * sizeof(uint32_t));
                std::vector<float> values(vertices * 4);
                const auto bytes = values.size() * sizeof(float);
                expect(weights->bytesRemaining() == bytes);
                expect(weights->fetchChunk(reinterpret_cast<char*>(values.data()), bytes) == bytes);
                expect(std::ranges::any_of(values, [](float weight) { return weight > 0; }));
            }
        }
    };
}
