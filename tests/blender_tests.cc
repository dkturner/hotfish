// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/scenegraph.hpp>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <array>
#include <bit>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <tuple>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::scene;

// The material an imported object applies, which is named after the Blender material.
static Material* materialOf(ContainerBase* object) {
    for (auto* child : object->children)
        if (auto* material = dynamic_cast<Material*>(child))
            return material;
    return nullptr;
}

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

static bool containsConstant(const Shader& shader, float value) {
    constexpr uint16_t opConstant = 43;
    return containsInstruction(shader, opConstant, [value](const uint32_t* words, uint32_t count) {
        return count == 4 && words[3] == std::bit_cast<uint32_t>(value);
    });
}

static const Skin* findSkin(SceneNode* node) {
    if (auto* apply = dynamic_cast<Apply*>(node); apply && apply->skin()) return apply->skin().get();
    if (auto* container = dynamic_cast<ContainerBase*>(node))
        for (auto* child : container->children)
            if (const auto* skin = findSkin(child)) return skin;
    return nullptr;
}

// Scene-space joint matrices for a pose, or for the rest pose.
static std::vector<glm::mat4> poseGlobals(const Skin& skin, const Skin::Pose* pose) {
    std::vector<glm::mat4> globals;
    for (size_t i = 0; i < skin.joints.size(); ++i) {
        const auto& joint = skin.joints[i];
        const auto& p = pose ? pose->joints.at(i) : joint.restPose;
        const auto local = glm::make_mat4(joint.parentTransform.data())
            * glm::translate(glm::mat4(1), glm::make_vec3(p.translation.data()))
            * glm::mat4_cast(glm::quat(p.rotation[3], p.rotation[0], p.rotation[1], p.rotation[2]))
            * glm::scale(glm::mat4(1), glm::make_vec3(p.scale.data()));
        globals.push_back(joint.parent < 0 ? local : globals.at(joint.parent) * local);
    }
    return globals;
}

// For each joint, the map from a rest point in the scene to its posed position. Unlike the joint matrices,
// these do not depend on how a format orients each joint's local axes or binds its mesh.
static std::vector<glm::mat4> poseDeforms(const Skin& skin, const Skin::Pose& pose) {
    auto deforms = poseGlobals(skin, &pose);
    const auto rest = poseGlobals(skin, nullptr);
    for (size_t i = 0; i < deforms.size(); ++i) deforms[i] = deforms[i] * glm::inverse(rest[i]);
    return deforms;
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
        auto* material = materialOf(cube);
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
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "materials.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        if (!root) throw std::runtime_error("Blender material test has no scene root");
        auto material = [&](std::string_view name) {
            auto* object = root->child<Apply>(name);
            auto* result = object ? materialOf(object) : nullptr;
            if (!result) throw std::runtime_error("Blender material is missing for " + std::string(name));
            return result;
        };
        // Unlinked Principled inputs belong to the material. Red and Blue
        // can share a pipeline while keeping distinct, editable colours.
        auto* red = material("Red");
        auto* blue = material("Blue");
        expect(red->technique() == blue->technique());
        expect(red->param<RGB>("baseColor").r == .75f);
        expect(blue->param<RGB>("baseColor").b == .875f);
        expect(red->param<float>("roughness") == .5f);
        red->setParam("roughness", .25f);
        expect(blue->param<float>("roughness") == .5f);

        // A single Color output feeds two fragment sockets and the vertex height.
        const auto* textured = material("TextureDisplacement");
        expect(!std::get<0>(textured->technique()->configuration.parameters.find("baseColor")));
        expect(!std::get<0>(textured->technique()->configuration.parameters.find("roughness")));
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

    "blender_mirrored_tangents"_test = [] {
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "tangents.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string(), MorphMode::retain));
        if (!root) throw std::runtime_error("tangents.blend has no scene root");
        auto* object = root->child<Apply>("Mirrored");
        auto* mesh = object ? object->child<Mesh>("") : nullptr;
        if (!mesh || !mesh->polygonGeometry()) throw std::runtime_error("Missing poncho pattern");
        const auto& geometry = *mesh->polygonGeometry();
        const auto* frames = geometry.corners.data<geom::Vec4f>("tangent");
        const auto* uv = geometry.corners.data<geom::Vec2f>("texcoord");
        if (!frames || !uv) throw std::runtime_error("Missing tangents or render UVs");
        auto* material = materialOf(object);
        auto* image = material ? material->texture("tex_1") : nullptr;
        expect(image && !image->usesSRGB());

        // Print is the render UV layer. Weave controls the tangent, including both sides
        // of the shared seam where positions, normals and texture coordinates coincide.
        bool positive = false, negative = false;
        for (int i = 0; i < geometry.numCorners(); ++i) {
            const auto p = geometry.positions()[geometry.c2v()[i]];
            expect(std::abs(uv[i].y - (.5f + .5f * p.y)) < 1e-6f);
            const auto t = frames[i];
            expect(std::abs(t.x) == 1.f && t.y == 0 && t.z == 0 && t.w == t.x);
            if (p.x == 0) {
                positive |= t.w > 0;
                negative |= t.w < 0;
            } else {
                expect(t.w * p.x < 0);
            }
        }
        expect(positive && negative);

        auto* folded = root->child<Apply>("Fold");
        auto* scope = folded ? folded->child<Apply>("") : nullptr;
        auto* shape = scope ? scope->child<Mesh>("") : nullptr;
        if (!shape || shape->morphTargets().size() != 1) throw std::runtime_error("Missing Fold shape key");
        // Both tangents point down the slope towards the centre when folded.
        const auto& deltas = shape->morphTargets()[0].tangents;
        expect(std::ranges::any_of(deltas, [](auto d) { return d.z < -.44f && d.x > .1f; }));
        expect(std::ranges::any_of(deltas, [](auto d) { return d.z < -.44f && d.x < -.1f; }));
        expect(std::ranges::none_of(deltas, [](auto d) { return d.z > .001f; }));
    };

    "blender_5_mix_rgb_factor_socket"_test = [] {
        // Blender 5 names the MixRGB "Fac" socket "Factor"; its identifier is still "Fac".
        // Each object mixes white with a texture, so a lost factor leaves the surface white.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "mix_factor.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        if (!root) throw std::runtime_error("Blender MixRGB test has no scene root");
        auto fragment = [&](std::string_view name) -> const Shader& {
            auto* object = root->child<Apply>(name);
            auto* material = object ? materialOf(object) : nullptr;
            if (!material || !material->texture("tex_1"))
                throw std::runtime_error("Blender MixRGB material is missing for " + std::string(name));
            return material->technique()->shader(ShaderType::fragment);
        };
        expect(containsConstant(fragment("MixDefault"), 0.6875f)); // unlinked Fac default
        expect(containsConstant(fragment("MixLinked"), 0.8125f));  // Value node linked to Fac
    };

    "blender_lights"_test = [] {
        // See make_lights.py. Blender spreads point and spot power over the sphere, and area power over
        // the front hemisphere of a Lambertian disk; a sun's strength is its irradiance.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "lights.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        if (!root) throw std::runtime_error("lights.blend has no scene root");
        auto light = [&](std::string_view name) -> const LightParameters& {
            auto* object = root->child<Apply>(name);
            auto* result = object ? object->child<Light>(name) : nullptr;
            if (!result) throw std::runtime_error("lights.blend is missing light " + std::string(name));
            return result->parameters();
        };
        auto near = [](float actual, float expected) {
            return std::abs(actual - expected) <= 1e-5f * std::max(1.0f, std::abs(expected));
        };
        constexpr float pi = std::numbers::pi_v<float>;
        size_t count = 0;
        for (auto* child : root->children)
            if (auto* apply = dynamic_cast<Apply*>(child))
                for (auto* grandchild : apply->children) count += dynamic_cast<Light*>(grandchild) != nullptr;
        expect(count == 6_u);
        // The scene's color management comes with it.
        expect(scene.viewSettings == ViewSettings{ViewSettings::Transform::khronosPbrNeutral, 1.5f, 1.25f});

        const auto& sun = light("Sun");
        expect(sun.type == LightType::directional);
        expect(near(sun.intensity, 2.5f));
        expect(near(sun.color[1], 0.875f) && near(sun.color[2], 0.75f));
        expect(sun.direction == std::array<float, 3>{0, 0, -1}); // the object's transform turns it

        const auto& bulb = light("Bulb");
        expect(bulb.type == LightType::point);
        expect(near(bulb.intensity, 314 / (4 * pi))) << bulb.intensity;
        expect(near(bulb.radius, 0.5f)) << bulb.radius; // scaled with the object
        expect(bulb.range == 0.0f);

        const auto& hard = light("Hard");
        expect(near(hard.intensity, 50 / (4 * pi)));
        expect(hard.radius == 0.0f); // without soft falloff, a sphere lights like a point
        expect(near(hard.range, 12));

        const auto& spot = light("Spot");
        expect(spot.type == LightType::spot);
        expect(near(spot.intensity, 80 / (4 * pi)));
        expect(near(spot.outerAngle, 0.6f));
        expect(near(std::cos(spot.innerAngle), std::cos(0.6f) + (1 - std::cos(0.6f)) * 0.25f)) << spot.innerAngle;

        const auto& disk = light("Disk");
        expect(disk.type == LightType::area);
        expect(near(disk.intensity, 40 / pi));
        expect(near(disk.radius, 1.5f));

        // A 2 x 1.5 rectangle after scaling, unnormalized so its power grows with its area, at exposure 1.
        const auto& panel = light("Panel");
        expect(panel.type == LightType::area);
        expect(near(panel.intensity, 30 * 2 / pi * 3)) << panel.intensity;
        expect(near(panel.radius, std::sqrt(3 / pi))) << panel.radius;
    };

    "blender_blended_materials"_test = [] {
        // See make_translucent.py. Blended materials that let light through draw blended; their
        // materials and images keep their Blender names, so a program can find a placeholder image.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "translucent.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        if (!root) throw std::runtime_error("translucent.blend has no scene root");
        // Blender's default view transform for a new file.
        expect(scene.viewSettings == ViewSettings{ViewSettings::Transform::agx});
        auto material = [&](std::string_view name) {
            auto* object = root->child<Apply>(name);
            auto* result = object ? object->child<Material>(name) : nullptr;
            if (!result || !result->technique())
                throw std::runtime_error("translucent.blend is missing material " + std::string(name));
            return result;
        };
        auto discards = [](const Material* material) {
            const auto& shader = material->technique()->shader(ShaderType::fragment);
            constexpr uint16_t opKill = 252;
            constexpr uint16_t opTerminateInvocation = 4416;
            const auto any = [](const uint32_t*, uint32_t) { return true; };
            return containsInstruction(shader, opKill, any) || containsInstruction(shader, opTerminateInvocation, any);
        };

        const auto* screen = material("Screen");
        expect(screen->technique()->blended());
        expect(!discards(screen));
        const auto* placeholder = screen->texture("tex_1");
        if (!placeholder) throw std::runtime_error("translucent.blend screen has no texture");
        expect(placeholder->name == "RT | Screen");
        expect(placeholder->image() == nullptr);
        expect(scene.resources[placeholder->imageResource()].size > 0_u);
        // Materials with the same nodes share a technique, and so a pipeline.
        const auto* monitor = material("Monitor");
        expect(monitor->technique() == screen->technique());
        expect(monitor->texture("tex_1") && monitor->texture("tex_1")->name == "RT | Monitor");
        expect(material("Glass")->technique()->blended());
        expect(!material("Frosted")->technique()->blended());
        expect(discards(material("Frosted")));
        // Blended and solid materials with the same nodes draw with different pipelines.
        const auto* panel = material("Panel");
        expect(!panel->technique()->blended());
        expect(!discards(panel));
        expect(panel->technique() != material("Glass")->technique());
    };

    "blender_procedural_textures_and_shader_mixing"_test = [] {
        // See make_procedural.py for how each object's material is built.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "procedural.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        if (!root) throw std::runtime_error("procedural.blend has no scene root");
        auto object = [&](std::string_view name) {
            auto* result = root->child<Apply>(name);
            auto* material = result ? materialOf(result) : nullptr;
            auto* mesh = result ? result->child<Mesh>("") : nullptr;
            if (!material || !mesh || !mesh->polygonGeometry())
                throw std::runtime_error("procedural.blend is missing " + std::string(name));
            return std::pair{material, mesh->polygonGeometry()};
        };
        auto fragment = [&](std::string_view name) -> const Shader& {
            return object(name).first->technique()->shader(ShaderType::fragment);
        };
        auto discards = [](const Shader& shader) {
            constexpr uint16_t opKill = 252;
            constexpr uint16_t opTerminateInvocation = 4416;
            const auto any = [](const uint32_t*, uint32_t) { return true; };
            return containsInstruction(shader, opKill, any) || containsInstruction(shader, opTerminateInvocation, any);
        };
        // Generated coordinates map the texture space onto [0, 1] on each corner.
        auto checkGenerated = [&](std::string_view name, glm::vec3 location, glm::vec3 size) {
            const auto* geometry = object(name).second;
            const auto* generated = geometry->corners.data<geom::Vec3f>("generated");
            if (!generated) throw std::runtime_error(std::string(name) + " has no generated coordinates");
            const auto* positions = geometry->positions();
            const auto* c2v = geometry->c2v();
            float worst = 0;
            for (int c = 0; c < geometry->numCorners(); ++c) {
                const auto& p = positions[c2v[c]];
                const auto expected = (glm::vec3(p.x, p.y, p.z) - location) / size * 0.5f + 0.5f;
                worst = std::max(worst, glm::length(glm::vec3(generated[c].x, generated[c].y, generated[c].z) - expected));
            }
            expect(worst < 1e-6f) << name << "generated error" << worst;
        };

        checkGenerated("Bronze", {1, 0, 0.5f}, {2, 2, 0.5f}); // automatic: the bounding box
        const auto& bronze = fragment("Bronze");
        expect(containsConstant(bronze, 180.0f));     // Vector Math scale
        expect(containsConstant(bronze, 2.75f));      // Noise scale
        expect(containsConstant(bronze, 0.21875f));   // Map Range minimum
        expect(containsConstant(bronze, 0.390625f));  // Map Range maximum
        expect(!discards(bronze));

        checkGenerated("Manual", {0.5f, 0, 0.25f}, {2, 4, 0.5f});
        expect(containsConstant(fragment("Manual"), 1.625f));

        const auto* marble = object("Marble").second;
        expect(!marble->corners.data<geom::Vec3f>("generated") && !marble->vertices.data<geom::Vec3f>("generated"));
        const auto& veins = fragment("Marble");
        expect(containsConstant(veins, 0.65625f));    // Wave scale
        expect(containsConstant(veins, 0.40625f));    // Color Ramp stop position
        expect(containsConstant(veins, 0.828125f));   // Color Ramp stop color
        expect(containsConstant(veins, 1.5625f));     // Noise scale for the bump height
        expect(containsConstant(veins, 0.0703125f));  // Bump strength

        const auto& glazing = fragment("Glazing");
        expect(containsConstant(glazing, 0.0546875f)); // Mix Shader factor
        expect(discards(glazing));

        expect(containsConstant(fragment("Glow"), 3.5f)); // Emission Strength

        const auto [screen, screenGeometry] = object("Screen");
        expect(screen->texture("tex_1") != nullptr);
        const auto& screenShader = screen->technique()->shader(ShaderType::fragment);
        expect(containsConstant(screenShader, 1.25f)); // Emission Strength
        for (float control : {0.09375f, 0.46875f, 1.53125f, 0.78125f})
            expect(containsConstant(screenShader, control)) << "missing HSV input" << control;
        const auto* display = screenGeometry->corners.data<geom::Vec2f>("uv:DisplayUV");
        if (!display) throw std::runtime_error("Screen lost its DisplayUV map");
        const auto* positions = screenGeometry->positions();
        const auto* c2v = screenGeometry->c2v();
        float worstUv = 0;
        for (int c = 0; c < screenGeometry->numCorners(); ++c) {
            const auto& p = positions[c2v[c]];
            // DisplayUV is (1/4 + x/8, 3/4 - y/8); the loader flips V as it does for texcoord.
            const glm::vec2 expected(0.25f + p.x / 8, 0.25f + p.y / 8);
            worstUv = std::max(worstUv, glm::length(glm::vec2(display[c].x, display[c].y) - expected));
        }
        expect(worstUv < 1e-6f) << "DisplayUV error" << worstUv;
    };

    "blender_imports_mesh_with_baked_point_cache"_test = [] {
        // PTCacheMem stores its raw vertex data through an inline array of pointers.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "point_cache.blend";
        auto* root = scene.loadBlender(fixture.string());
        auto* plane = root->find<Apply>("Plane");
        auto* mesh = plane ? plane->find<Mesh>("") : nullptr;
        expect(mesh && mesh->indexCount() == 6);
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
        auto block = [](std::string code, uint32_t size) {
            code.resize(24, '\0');
            for (int i = 0; i < 4; ++i)
                code[4 + i] = static_cast<char>(size >> (8 * i));
            return code;
        };
        const std::string header = "BLENDER-v405";
        check("BLENDER17-01v", "Truncated Blender file header");
        check(header + block("DATA", 64), "Truncated Blender block data");
        check(header + block("DATA", 0x7fffffff) + std::string(65536, '\0'), "Truncated Blender block data");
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
                const auto* material = materialOf(object);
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
            if (objectName == "Body") expect(!skin.poses) << "basic-male-cc.blend has no actions";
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

    "blender_mask_modifiers_and_action_poses"_test = [] {
        // make_poses.py builds this file and prints the values below from Blender's own evaluation.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "poses.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        auto* rig = root ? root->child<Apply>("Rig") : nullptr;
        auto* body = rig ? rig->child<Apply>("Body") : nullptr;
        auto* skinned = body ? body->child<Apply>("") : nullptr;
        const auto* mesh = skinned ? skinned->child<Mesh>("") : nullptr;
        const auto* geometry = mesh ? mesh->polygonGeometry() : nullptr;
        if (!geometry || !skinned->skin()) throw std::runtime_error("poses.blend is missing the skinned body");
        // Keep drops vertices with weight 0.5 or none; Cut (inverted) drops the top rows.
        expect(geometry->numVertices() == 18_i);
        expect(geometry->numPolygons() == 8_i);
        // Shape keys Lift (0.5), OnLift (relative to Lift), and Widen (weighted by the "soft" group) apply
        // before the masks; Muted does not.
        const std::vector<glm::vec3> shaped{
            {-0.550000f, 0.3f, 0.200f}, {-0.183333f, 0.3f, 0.200f}, {0.183333f, 0.3f, 0.200f},
            {-0.550000f, 0.3f, 0.325f}, {-0.183333f, 0.3f, 0.325f}, {0.183333f, 0.3f, 0.325f},
            {-0.550000f, 0.3f, 0.700f}, {-0.183333f, 0.3f, 0.700f}, {0.183333f, 0.3f, 0.700f},
            {-0.550000f, 0.3f, 0.825f}, {-0.183333f, 0.3f, 0.825f}, {0.183333f, 0.3f, 0.825f},
            {-0.500000f, 0.3f, 0.950f}, {-0.166667f, 0.3f, 0.950f}, {0.166667f, 0.3f, 0.950f},
            {-0.500000f, 0.3f, 1.075f}, {-0.166667f, 0.3f, 1.075f}, {0.166667f, 0.3f, 1.075f},
        };
        for (int v = 0; v < std::min<int>(geometry->numVertices(), shaped.size()); ++v) {
            const auto& p = geometry->positions()[v];
            expect(glm::length(glm::vec3(p.x, p.y, p.z) - shaped[v]) < 1e-5f) << "vertex" << v;
        }

        const auto& skin = *skinned->skin();
        if (!skin.poses) throw std::runtime_error("poses.blend has no poses");
        const auto& poses = *skin.poses;
        struct Expected {
            std::string_view joint;
            glm::vec3 translation;
            glm::quat rotation;
            glm::vec3 scale;
        };
        auto q = [](float x, float y, float z, float w) { return glm::quat(w, x, y, z); };
        const std::vector<std::tuple<std::string_view, float, std::vector<Expected>>> expected{
            {"Point", 0.0f, {
                {"root", {0, 0, 0}, q(0.707107f, 0, 0, 0.707107f), {1, 1, 1}},
                {"spine", {0, 0.5f, 0}, q(0, 0, 0, 1), {1, 1, 1}},
                {"arm", {0, 0.6f, 0}, q(-0.764961f, -0.325057f, -0.102381f, 0.546526f), {1, 1, 1}},
                {"hand", {0, 0.6f, 0}, q(0.011816f, 0.462135f, 0.287206f, 0.838930f), {1, 1, 1}},
            }},
            {"Wave", 0.0f, {
                {"root", {0, 0, 0}, q(0.707107f, 0, 0, 0.707107f), {1.2f, 0.9f, 1.1f}},
                {"spine", {0, 0.5f, 0}, q(0, 0, 0, 1), {1, 1, 1}},
                {"arm", {0, 0.6f, 0}, q(-0.360754f, -0.360754f, -0.608158f, 0.608158f), {1, 1, 1}},
                {"hand", {0, 0.6f, 0}, q(-0.004755f, 0.149362f, 0.413828f, 0.898006f), {1, 1, 1}},
            }},
            {"Wave", 0.5f, {
                {"root", {0.1f, -0.15f, -0.05f}, q(0.718631f, -0.129318f, 0.258636f, 0.632419f), {1.2f, 0.9f, 1.1f}},
                {"spine", {0, 0.5f, 0}, q(0.168491f, -0.058857f, 0.257859f, 0.949555f), {1, 1, 1}},
                {"arm", {0, 0.6f, 0}, q(-0.524668f, -0.420757f, -0.270726f, 0.688763f), {1, 1, 1}},
                {"hand", {0, 0.6f, 0}, q(-0.139043f, 0.588997f, 0.182903f, 0.774788f), {1, 1, 1}},
            }},
            {"Wave", 1.0f, {
                {"root", {0.2f, -0.3f, -0.1f}, q(0.665962f, -0.247085f, 0.494169f, 0.501239f), {1.2f, 0.9f, 1.1f}},
                {"spine", {0, 0.5f, 0}, q(-0.068547f, 0.192540f, 0.107601f, 0.972960f), {1, 1, 1}},
                {"arm", {0, 0.6f, 0}, q(-0.706778f, -0.349882f, 0.099046f, 0.606826f), {1, 1, 1}},
                {"hand", {0, 0.6f, 0}, q(-0.139043f, 0.588997f, 0.182903f, 0.774788f), {1, 1, 1}},
            }},
        };
        // The fixture's "Other" action animates the body object, not the rig.
        expect(poses.size() == expected.size()) << "pose count" << poses.size();
        auto jointIndex = [&](std::string_view name) {
            for (size_t i = 0; i < skin.joints.size(); ++i)
                if (skin.joints[i].name == name) return i;
            throw std::runtime_error("poses.blend is missing joint " + std::string(name));
        };
        for (size_t p = 0; p < std::min(poses.size(), expected.size()); ++p) {
            const auto& pose = poses[p];
            const auto& [name, time, joints] = expected[p];
            expect(pose.name == name) << pose.name;
            expect(std::abs(pose.time - time) < 1e-5f) << name << pose.time;
            expect(pose.joints.size() == skin.joints.size() && pose.animated.size() == skin.joints.size());
            for (const auto& want : joints) {
                const auto j = jointIndex(want.joint);
                const auto& got = pose.joints.at(j);
                const auto translation = glm::make_vec3(got.translation.data());
                const glm::quat rotation(got.rotation[3], got.rotation[0], got.rotation[1], got.rotation[2]);
                const auto scale = glm::make_vec3(got.scale.data());
                expect(glm::length(translation - want.translation) < 1e-4f) << name << time << want.joint;
                expect(std::abs(glm::dot(rotation, want.rotation)) > 1 - 1e-5f) << name << time << want.joint;
                expect(glm::length(scale - want.scale) < 1e-4f) << name << time << want.joint;
                const bool animated = name == "Wave" || want.joint == "arm" || want.joint == "hand";
                expect(pose.animated.at(j) == animated) << name << want.joint;
            }
        }
    };

    "blender_constraints_pose_as_blender"_test = [] {
        // make_constraints.py builds this file and prints the posed joints from Blender's own evaluation.
        Scene scene;
        const auto fixture = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path() / "constraints.blend";
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender(fixture.string()));
        auto* rig = root ? root->child<Apply>("Rig") : nullptr;
        auto* body = rig ? rig->child<Apply>("Body") : nullptr;
        auto* skinned = body ? body->child<Apply>("") : nullptr;
        if (!skinned || !skinned->skin() || !skinned->skin()->poses)
            throw std::runtime_error("constraints.blend is missing the skinned body or its pose");
        const auto& skin = *skinned->skin();
        const std::vector<std::string_view> names{"root", "upper", "lower", "hand", "goal", "tail", "ear"};
        expect(skin.joints.size() == names.size());
        for (size_t j = 0; j < std::min(names.size(), skin.joints.size()); ++j)
            expect(skin.joints[j].name == names[j]) << j;
        if (skin.joints.size() != names.size())
            return;

        // IK locks, stiffness and limits, in radians.
        constexpr float inf = std::numeric_limits<float>::infinity();
        const auto& upper = skin.joints[1].ik, &lower = skin.joints[2].ik;
        expect(upper.stiffness == std::array<float, 3>{0.2f, 1, 0.1f});
        expect(upper.minimum == std::array<float, 3>{-inf, -inf, -inf});
        expect(lower.stiffness == std::array<float, 3>{0, 1, 1});
        expect(std::abs(lower.minimum[0] + 170 * std::numbers::pi_v<float> / 180) < 1e-5f);
        expect(std::abs(lower.maximum[0] - 5 * std::numbers::pi_v<float> / 180) < 1e-5f);
        expect(lower.maximum[1] == inf && lower.minimum[2] == -inf);

        // The muted constraint is left out; the others keep their order.
        using Space = Skin::CopyRotation::Space;
        using Mix = Skin::CopyRotation::Mix;
        expect(skin.constraints.size() == 4_u);
        if (skin.constraints.size() != 4)
            return;
        const auto* ik = std::get_if<Skin::InverseKinematics>(&skin.constraints[0]);
        expect(ik && ik->root == 1 && ik->iterations == 500 && ik->goals.size() == 1);
        if (ik && ik->goals.size() == 1) {
            const auto& goal = ik->goals[0];
            // Without use_tail off, the chain's last bone reaches with its tail for the target bone's head.
            expect(goal.joint == 2 && goal.target == 4 && goal.weight == 1);
            expect(std::abs(goal.effector[1] - 0.512348f) < 1e-5f && goal.effector[0] == 0 && goal.effector[2] == 0);
            expect(goal.point == std::array<float, 3>{0, 0, 0});
        }
        const auto* hand = std::get_if<Skin::CopyRotation>(&skin.constraints[1]);
        expect(hand && hand->joint == 3 && hand->target == 4 && hand->ownerSpace == Space::local &&
               hand->targetSpace == Space::local && hand->order == std::array<uint8_t, 3>{1, 2, 0} &&
               hand->axes == std::array<bool, 3>{true, false, true} &&
               hand->invert == std::array<bool, 3>{false, false, true} && hand->mix == Mix::add &&
               std::abs(hand->influence - 0.7f) < 1e-6f);
        // An AUTO Euler order takes the owner's rotation mode, here XZY.
        const auto* tail = std::get_if<Skin::CopyRotation>(&skin.constraints[2]);
        expect(tail && tail->joint == 5 && tail->target == 1 && tail->ownerSpace == Space::world &&
               tail->targetSpace == Space::world && tail->order == std::array<uint8_t, 3>{0, 2, 1} &&
               tail->axes == std::array<bool, 3>{true, true, true} && tail->mix == Mix::before &&
               tail->influence == 1);
        const auto* ear = std::get_if<Skin::CopyRotation>(&skin.constraints[3]);
        expect(ear && ear->joint == 6 && ear->target == 5 && ear->ownerSpace == Space::world &&
               ear->targetSpace == Space::local && ear->order == std::array<uint8_t, 3>{2, 1, 0} &&
               ear->axes == std::array<bool, 3>{false, true, true} && ear->mix == Mix::after &&
               std::abs(ear->influence - 0.5f) < 1e-6f);

        // The loaded pose has the constraints applied, as Blender evaluates it.
        auto q = [](float x, float y, float z, float w) { return glm::quat(w, x, y, z); };
        struct Expected {
            std::string_view joint;
            glm::vec3 translation;
            glm::quat rotation;
            glm::vec3 scale;
        };
        const std::vector<Expected> expected{
            {"root", {0.000000f, 0.000000f, 0.000000f}, q(0.751754f, -0.248221f, -0.035460f, 0.609914f), {1.000000f, 1.000000f, 1.000000f}},
            {"upper", {0.000000f, 1.000000f, 0.000000f}, q(-0.553738f, -0.287418f, -0.594624f, 0.507136f), {1.000000f, 1.000000f, 1.000000f}},
            {"lower", {0.000000f, 0.504975f, -0.000000f}, q(-0.189219f, -0.187710f, -0.121959f, 0.956079f), {1.000000f, 1.000000f, 1.000000f}},
            {"hand", {0.000000f, 0.512348f, 0.000000f}, q(0.296779f, -0.019488f, 0.227703f, 0.927197f), {1.000000f, 1.000000f, 1.000000f}},
            {"goal", {0.850000f, 0.500000f, -0.100000f}, q(0.299626f, 0.199750f, -0.249688f, 0.898877f), {1.000000f, 1.000000f, 1.000000f}},
            {"tail", {-0.000000f, 0.400000f, 0.200000f}, q(0.504895f, -0.501292f, 0.532316f, 0.458723f), {1.000000f, 1.000000f, 1.000000f}},
            {"ear", {0.000000f, 0.412311f, 0.000000f}, q(-0.511686f, -0.223702f, 0.081185f, 0.825557f), {1.000000f, 1.000000f, 1.000000f}},
        };
        const auto& poses = *skin.poses;
        expect(poses.size() == 1_u);
        if (poses.empty())
            return;
        expect(poses[0].name == "Reach");
        for (size_t j = 0; j < expected.size(); ++j) {
            const auto& got = poses[0].joints.at(j);
            const auto& want = expected[j];
            const glm::quat rotation(got.rotation[3], got.rotation[0], got.rotation[1], got.rotation[2]);
            expect(glm::length(glm::make_vec3(got.translation.data()) - want.translation) < 1e-5f) << want.joint;
            expect(std::abs(glm::dot(rotation, want.rotation)) > 1 - 1e-6f) << want.joint;
            expect(glm::length(glm::make_vec3(got.scale.data()) - want.scale) < 1e-5f) << want.joint;
            // Every joint is keyed or moved by a constraint that responds to a keyed joint.
            expect(poses[0].animated.at(j)) << want.joint;
        }
    };

    "blender_subdivision_surface_matches_blender"_test = [] {
        // make_subdivision.py saved subdivision.txt from Blender's evaluation of each object.
        const auto directory = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path();
        struct Expected {
            int polygons = 0;
            std::vector<glm::vec3> vertices;
            std::vector<std::pair<glm::vec3, glm::vec2>> corners;
        };
        std::map<std::string, Expected> expected;
        std::ifstream text(directory / "subdivision.txt");
        Expected* current = nullptr;
        for (std::string line; std::getline(text, line);) {
            std::istringstream in(line);
            std::string kind;
            in >> kind;
            if (kind == "object") {
                std::string name;
                int vertices, corners;
                current = &expected[(in >> name, name)];
                in >> vertices >> current->polygons >> corners;
            } else if (kind == "v") {
                glm::vec3 p;
                in >> p.x >> p.y >> p.z;
                current->vertices.push_back(p);
            } else if (kind == "c") {
                glm::vec3 p;
                glm::vec2 uv;
                in >> p.x >> p.y >> p.z >> uv.x >> uv.y;
                current->corners.emplace_back(p, uv);
            }
        }
        expect(expected.size() == 4_u) << "subdivision.txt objects";

        Scene scene;
        auto* root = dynamic_cast<Parallel*>(scene.loadBlender((directory / "subdivision.blend").string()));
        if (!root) throw std::runtime_error("subdivision.blend has no scene root");
        for (const auto& [name, want] : expected) {
            auto* object = root->child<Apply>(name);
            const auto* mesh = object ? object->child<Mesh>("") : nullptr;
            const auto* geometry = mesh ? mesh->polygonGeometry() : nullptr;
            if (!geometry) throw std::runtime_error("subdivision.blend is missing " + name);
            expect(geometry->numVertices() == int(want.vertices.size())) << name << geometry->numVertices();
            expect(geometry->numPolygons() == want.polygons) << name << geometry->numPolygons();
            expect(geometry->numCorners() == int(want.corners.size())) << name << geometry->numCorners();
            const auto* positions = geometry->positions();
            auto position = [&](int v) { return glm::vec3(positions[v].x, positions[v].y, positions[v].z); };
            // Blender numbers vertices differently, so compare as sets.
            float worst = 0;
            for (int v = 0; v < geometry->numVertices(); ++v) {
                float nearest = std::numeric_limits<float>::max();
                for (const auto& p : want.vertices) nearest = std::min(nearest, glm::length(position(v) - p));
                worst = std::max(worst, nearest);
            }
            expect(worst < 1e-4f) << name << "vertex error" << worst;
            const auto* uv = geometry->corners.data<geom::Vec2f>("texcoord");
            if (!uv) throw std::runtime_error(name + " lost its UVs");
            const auto* c2v = geometry->c2v();
            float worstUv = 0;
            for (int c = 0; c < geometry->numCorners(); ++c) {
                const glm::vec2 texcoord(uv[c].x, 1 - uv[c].y); // the loader flips V
                float nearest = std::numeric_limits<float>::max();
                for (const auto& [p, t] : want.corners)
                    if (glm::length(position(c2v[c]) - p) < 1e-4f) nearest = std::min(nearest, glm::length(texcoord - t));
                worstUv = std::max(worstUv, nearest);
            }
            expect(worstUv < 1e-4f) << name << "UV error" << worstUv;
        }
    };

    "gltf_nested_import_in_resource_resolver"_test = [] {
        Scene scene;
        std::istringstream outer(R"({
            "asset":{"version":"2.0"}, "scenes":[{"name":"outer","nodes":[0]}], "nodes":[{}],
            "buffers":[{"uri":"buffer.bin","byteLength":4}]
        })");
        SceneNode* innerRoot = nullptr;
        auto* root = scene.loadglTF(outer, [&](std::string_view, ResourceResolveMode) {
            std::istringstream inner(R"({"asset":{"version":"2.0"},"scenes":[{"name":"inner"}]})");
            innerRoot = scene.loadglTF(inner);
            std::istringstream malformed(R"({"nodes":[{"name":"unfinished"})");
            expect(throws([&] { scene.loadglTF(malformed); }));
            return std::make_unique<std::istringstream>("data");
        });
        expect(root && root->name == "outer");
        expect(innerRoot && innerRoot->name == "inner");
        const auto buffer = scene.resources[0];
        expect(std::string_view(buffer.data, buffer.size) == "data");
    };

    "gltf_animation_poses_match_blender"_test = [] {
        // Blender exported poses.glb from poses.blend, sampling Wave at every frame.
        const auto directory = std::filesystem::path(HOTFISH_BLENDER_5_TEST_ASSET).parent_path();
        Scene scene;
        const auto* blend = findSkin(scene.loadBlender((directory / "poses.blend").string()));
        const auto* gltf = findSkin(scene.loadglTF((directory / "poses.glb").string()));
        if (!blend || !gltf || !blend->poses || !gltf->poses)
            throw std::runtime_error("poses.blend or poses.glb is missing its skinned poses");
        const auto& poses = *gltf->poses;
        expect(poses.size() == 26_u) << "Point, then Wave at 25 frames";
        expect(std::ranges::none_of(poses, [](const auto& pose) { return pose.name == "Other"; }));
        auto find = [](const Skin& skin, std::string_view name, float time) -> const Skin::Pose& {
            for (const auto& pose : *skin.poses)
                if (pose.name == name && std::abs(pose.time - time) < 1e-4f) return pose;
            throw std::runtime_error("missing pose " + std::string(name) + " at " + std::to_string(time));
        };
        for (const auto& [name, time] : {std::pair{"Point", 0.0f}, {"Wave", 0.0f}, {"Wave", 0.5f}, {"Wave", 1.0f}}) {
            const auto& gltfPose = find(*gltf, name, time);
            const auto expected = poseDeforms(*blend, find(*blend, name, time));
            const auto actual = poseDeforms(*gltf, gltfPose);
            for (size_t i = 0; i < gltf->joints.size(); ++i) {
                size_t b = 0;
                while (b < blend->joints.size() && blend->joints[b].name != gltf->joints[i].name) ++b;
                if (b == blend->joints.size()) throw std::runtime_error("poses.glb has an unknown joint");
                for (int col = 0; col < 4; ++col)
                    expect(glm::length(actual[i][col] - expected[b][col]) < 1e-4f)
                        << name << time << gltf->joints[i].name << col;
            }
        }
        // Point keys every joint in glTF; the animated flags follow the channels.
        expect(std::ranges::all_of(find(*gltf, "Point", 0).animated, std::identity{}));
    };
}
