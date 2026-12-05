// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/scenegraph.hpp>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <fstream>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::scene;

int main() {
    using namespace boost::ut;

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
