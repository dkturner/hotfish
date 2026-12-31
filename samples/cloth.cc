// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>

#include "cloth_collision.hpp"
#include "cloth_walk.hpp"

#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace hotfish;
using namespace hotfish::geom;
using namespace hotfish::scene;

namespace {

constexpr int width = 40, height = 40;
constexpr int stride = width + 1;
constexpr float spacing = 2.0f / width;
constexpr float releaseHeight = 2.0f;

Vec3f startingPosition(int x, int y) {
    return {(x - width / 2.0f) * spacing, (y - height / 2.0f) * spacing, releaseHeight};
}
constexpr auto timeStep = std::chrono::duration<double>(1.0 / 480);
constexpr uint32_t maxSubsteps = 24;
constexpr float epsilon = 1e-6f;
constexpr std::array axes{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};

std::unique_ptr<TriangleMesh> makeMesh() {
    auto mesh = std::make_unique<TriangleMesh>();
    mesh->vertices.resize((width + 1) * (height + 1));
    mesh->triangles.resize(2 * width * height);
    auto positions = mesh->positions();
    auto normals = mesh->vertices.addProperty<Vec3f>("normal").data();
    auto uv = mesh->vertices.addProperty<Vec2f>("texcoord").data();
    for (int y = 0; y <= height; ++y) {
        for (int x = 0; x <= width; ++x) {
            const auto vertex = y * stride + x;
            positions[vertex] = startingPosition(x, y);
            normals[vertex] = {0, 0, 1};
            uv[vertex] = {float(x) / width, float(y) / height};
        }
    }
    auto triangles = mesh->indices();
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto v = y * stride + x;
            *triangles++ = {v, v + 1, v + stride};
            *triangles++ = {v + 1, v + stride + 1, v + stride};
        }
    }
    return mesh;
}

struct Topology {
    std::vector<uint32_t> springSources, springNeighbours;
    std::vector<std::array<float, 3>> springProperties;
    std::vector<std::array<uint32_t, 3>> triangles;
    std::vector<std::array<uint32_t, 2>> corners;

    explicit Topology(const TriangleMesh& mesh) {
        struct Spring {
            int dx, dy;
            float stiffness, damping;
        };
        // Structural, shear, and bend springs. Stiffness and damping include inverse mass.
        constexpr Spring connections[] = {
            {1, 0, 9000, 20}, {0, 1, 9000, 20}, {1, 1, 4500, 8}, {1, -1, 4500, 8},
            {2, 0, 650, 4}, {0, 2, 650, 4},
        };
        for (int y = 0; y <= height; ++y) {
            for (int x = 0; x <= width; ++x) {
                const auto from = static_cast<uint32_t>(y * stride + x);
                for (const auto& spring : connections) {
                    const auto nx = x + spring.dx, ny = y + spring.dy;
                    if (nx < 0 || nx > width || ny < 0 || ny > height)
                        continue;
                    const auto to = static_cast<uint32_t>(ny * stride + nx);
                    const std::array properties{(mesh.positions()[to] - mesh.positions()[from]).norm(),
                                                spring.stiffness, spring.damping};
                    // Each directed spring contributes to one endpoint, so one scatter accumulates all forces.
                    springSources.insert(springSources.end(), {from, to});
                    springNeighbours.insert(springNeighbours.end(), {to, from});
                    springProperties.push_back(properties);
                    springProperties.push_back(properties);
                }
            }
        }
        const auto count = static_cast<uint32_t>(mesh.numTriangles());
        triangles.reserve(count);
        corners.reserve(3 * count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto [a, b, c] = mesh.indices()[i];
            const std::array face{static_cast<uint32_t>(a), static_cast<uint32_t>(b), static_cast<uint32_t>(c)};
            triangles.push_back(face);
            for (auto vertex : face)
                corners.push_back({vertex, i});
        }
    }
};

tensor::Expr column(const tensor::Expr& values, uint32_t axis) {
    return tensor::unsqueeze(tensor::select(values, 1, axis), 1);
}

tensor::Expr normalizedRows(const tensor::Expr& values) {
    return values / tensor::maximum(tensor::unsqueeze(tensor::norm(values, 1), 1), epsilon);
}

tensor::Program compileStep(ResourceGroup& resources, uint32_t vertices, const Topology& topology) {
    const auto springs = static_cast<uint32_t>(topology.springSources.size());
    const auto x = tensor::input("position", {vertices, 3});
    const auto v = tensor::input("velocity", {vertices, 3});
    const auto properties = tensor::input("springProperties", {springs, 3});
    const auto basis = tensor::input("basis", {3, 3});
    const auto up = tensor::select(basis, 0, 2);
    const auto from = tensor::constant({springs}, topology.springSources);
    const auto to = tensor::constant({springs}, topology.springNeighbours);
    const auto displacement = x[to] - x[from];
    const auto length = tensor::norm(displacement, 1);
    const auto direction = displacement / tensor::unsqueeze(tensor::maximum(length, epsilon), 1);
    const auto relativeSpeed = tensor::sum((v[to] - v[from]) * direction, 1);
    const auto extension = length - tensor::select(properties, 1, 0);
    const auto springForce = extension * tensor::select(properties, 1, 1) +
                             relativeSpeed * tensor::select(properties, 1, 2);
    const auto contribution = tensor::materialize(direction * tensor::unsqueeze(springForce, 1));
    const auto acceleration = tensor::scatter_sum(from, contribution, vertices)
                              - 9.81f * up - 1.5f * v;

    const auto dt = static_cast<float>(timeStep.count());
    const auto predicted = x + dt * (v + dt * acceleration);
    return tensor::compile(resources, std::array{x, v, properties, basis}, std::array{predicted});
}

class Cloth {
public:
    Cloth(ResourceGroup& resources, const TriangleMesh& mesh, const Topology& topology)
        : vertexCount(mesh.numVertices()), springCount(topology.springSources.size()), faceCount(topology.triangles.size()),
          position(resources, {vertexCount, 3}), velocity(resources, {vertexCount, 3}),
          predicted(resources, {vertexCount, 3}),
          normal(resources, {vertexCount, 3}), faceNormal(resources, {faceCount, 3}),
          springProperties(resources, {springCount, 3}),
          triangles(resources, {faceCount, 3}, {}, DType::uint32),
          corners(resources, {3 * faceCount, 2}, {}, DType::uint32), basis(resources, {3, 3}),
          integrate(compileStep(resources, vertexCount, topology)) {
        static_assert(sizeof(Vec3f) == 3 * sizeof(float));
        position.view().region().buffer->setData(mesh.positions(), mesh.positions() + vertexCount);
        upload(velocity, std::vector<float>(3 * vertexCount, 0));
        upload(springProperties, topology.springProperties);
        upload(triangles, topology.triangles);
        upload(corners, topology.corners);
        upload(basis, axes);

        const auto x = tensor::input("position", {vertexCount, 3});

        const auto faces = tensor::input("triangles", {faceCount, 3}, DType::uint32);
        const auto unit = tensor::input("basis", {3, 3});
        const auto a = x[tensor::select(faces, 1, 0)];
        const auto b = x[tensor::select(faces, 1, 1)] - a;
        const auto c = x[tensor::select(faces, 1, 2)] - a;
        const auto cross = (column(b, 1) * column(c, 2) - column(b, 2) * column(c, 1)) * tensor::select(unit, 0, 0)
                         + (column(b, 2) * column(c, 0) - column(b, 0) * column(c, 2)) * tensor::select(unit, 0, 1)
                         + (column(b, 0) * column(c, 1) - column(b, 1) * column(c, 0)) * tensor::select(unit, 0, 2);
        auto computeFaces = tensor::compile(resources, std::array{x, faces, unit}, std::array{normalizedRows(cross)});
        const auto faceVectors = tensor::input("faceNormals", {faceCount, 3});
        const auto incidence = tensor::input("corners", {3 * faceCount, 2}, DType::uint32);
        const auto vertexIds = tensor::select(incidence, 1, 0), faceIds = tensor::select(incidence, 1, 1);
        const auto averaged = normalizedRows(tensor::scatter_sum(vertexIds, faceVectors[faceIds], vertexCount));
        auto computeNormals = tensor::compile(resources, std::array{faceVectors, incidence}, std::array{averaged});
        shade.append(computeFaces, std::array<tensor::Argument, 3>{position.view(), triangles.view(), basis.view()},
                     std::array{faceNormal.view()});
        shade.append(computeNormals, std::array<tensor::Argument, 2>{faceNormal.view(), corners.view()},
                     std::array{normal.view()});
    }

    BufferRegion positions() const { return position.view().region(); }
    BufferRegion normals() const { return normal.view().region(); }

    void attach(Device& resources, const Rig& rig,
                std::span<const std::array<uint32_t, 3>> faces) {
        jointCount = static_cast<uint32_t>(rig.joints().size());
        auto fields = cloth_demo::loadFields("basic-male-collision.sdf", rig);
        const auto lo = startingPosition(0, 0);
        const auto hi = startingPosition(width, height);
        std::array<physics::Vec3, 2> bounds{{{lo.x - .12f, lo.y - .12f, -.02f},
                                            {hi.x + .12f, hi.y + .12f, hi.z + .15f}}};
        body.emplace(resources, std::move(fields), maxSubsteps, bounds);
        collision.emplace(*body, physics::Triangles(faces.begin(), faces.end()), position.view(), velocity.view(),
                          predicted.view(), .009f, .009f);
    }

    void record(DrawContext& frame, uint32_t substeps, std::span<const glm::mat4> poses) {
        if (!substeps)
            return;
        body->prepare(frame.frameSlot(), cloth_demo::jointPoses(poses, jointCount));
        const std::array<tensor::Argument, 4> inputs{
            position.view(), velocity.view(), springProperties.view(), basis.view(),
        };
        for (uint32_t substep = 1; substep <= substeps; ++substep) {
            integrate.record(frame, inputs, std::array{predicted.view()});
            collision->record(frame, substep, static_cast<float>(timeStep.count()));
        }
        shade.record(frame);
    }

private:
    template <typename Range>
    static void upload(const tensor::Tensor& target, const Range& values) {
        target.view().region().buffer->setData(values.begin(), values.end());
    }

    const uint32_t vertexCount, springCount, faceCount;
    tensor::Tensor position, velocity, predicted, normal, faceNormal;
    tensor::Tensor springProperties, triangles, corners, basis;
    tensor::Program integrate;
    tensor::Sequence shade;
    std::optional<physics::SDFCollection> body;
    std::optional<physics::SurfaceProjection> collision;
    uint32_t jointCount = 0;
};

int frameLimit(int argc, char** argv) {
    if (argc == 1)
        return 0;
    if (argc != 3 || std::string_view(argv[1]) != "--frames")
        throw std::invalid_argument("usage: cloth [--frames count]");
    auto text = std::string_view(argv[2]);
    int frames = 0;
    auto result = std::from_chars(text.begin(), text.end(), frames);
    if (result.ec != std::errc{} || result.ptr != text.end() || frames <= 0)
        throw std::invalid_argument("expected a positive frame count");
    return frames;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--test-collision") {
        std::unique_ptr<Window> window;
        try {
            window = Window::create(validationEnabled, "Cloth collision test", 160, 120);
        } catch (const std::runtime_error& error) {
            const std::string_view message(error.what());
            if (message == "failed to initialize GLFW" || message == "failed to create GLFW window" ||
                message == "no suitable devices found" || message == "failed to find GPUs with Vulkan support!")
                return 77;
            throw;
        }
        cloth_demo::testMovingCollision(*window);
        return 0;
    }
    const auto frames = frameLimit(argc, argv);
    Diagnostics::enable(std::cerr);
    auto window = Window::create(validationEnabled, "Cloth demo", 1600, 900);
    Scene scene;
    auto* riggedModel = scene.loadBlender("basic-male-cc.blend");
    auto* backgroundNode = scene.add<Parallel>();
    backgroundNode->add(scene.add<Horizon>(scene.builtinTechnique("skybox")));
    backgroundNode->add(scene.add<Light>(LightParameters{
        .color = {1.0f, 0.95f, 0.85f},
        .intensity = 3.14f,
        .direction = {0.2f, 0.1f, -0.99f}
    }));
    backgroundNode->add(scene.add<Light>(LightParameters{
        .intensity = 1.3f,
        .direction = {0.0f, 1.0f, 0.0f}
    }));
    auto meshData = makeMesh();
    const Topology topology(*meshData);
    Cloth simulation(*window, *meshData, topology);
    auto* mesh = scene.add<Mesh>(std::move(meshData));
    auto* material = scene.builtinTechnique("wireframe")->createMaterial();
    material->params().member<RGBA>("baseColorFactor") = RGBA(0.2f, 0.3f, 0.9f, 1.0f);
    auto* node = scene.add<Apply>("Cloth")->set(material)->then(mesh);
    auto builder = scene.addRenderer();
    const auto [bgId, modelId, clothId] = builder->addDrawables(backgroundNode, riggedModel, node);
    builder->bindVertexBuffer(mesh, "position", simulation.positions());
    builder->bindVertexBuffer(mesh, "normal", simulation.normals());
    auto graph = builder->create(window.get());
    const glm::vec3 eye(2.15f, -3.35f, 1.9f), target(0, 0, 0.9f);
    graph->camera(eye, target, glm::vec3(0, 0, 1));
    std::vector<Rig*> rigs;
    for (size_t i = 0; i < graph->rigCount(modelId); ++i)
        rigs.push_back(graph->rig(modelId, i));
    if (rigs.empty())
        throw std::runtime_error("the cloth model has no imported armature");
    auto& rig = *rigs.front();
    cloth_demo::Walk walk(*window, rig);
    simulation.attach(*window, rig, topology.triangles);
    auto* background = graph->drawable(bgId);
    auto* model = graph->drawable(modelId);
    auto* cloth = graph->drawable(clothId);

    OrbitControl view(graph.get(), glm::length(eye - target));
    auto last = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed{};
    uint64_t simulatedSteps = 0;
    std::vector<glm::mat4> collisionPoses;
    for (int frameNumber = 0; !window->shouldClose() && (!frames || frameNumber < frames); ++frameNumber) {
        window->pollEvents();
        view.update();
        DrawScope frame(window.get());
        const auto now = std::chrono::steady_clock::now();
        elapsed += now - last;
        elapsed = std::min(elapsed, maxSubsteps * timeStep);
        last = now;
        const auto substeps = static_cast<uint32_t>(elapsed / timeStep);
        elapsed -= substeps * timeStep;
        if (substeps)
            walk.sampleSubsteps(rig, simulatedSteps * timeStep.count(), timeStep.count(), substeps, collisionPoses);
        simulatedSteps += substeps;
        walk.record(*frame, simulatedSteps * timeStep.count(), rigs);
        simulation.record(*frame, substeps, collisionPoses);
        background->draw(frame);
        model->draw(frame);
        cloth->draw(frame);
    }
    window->waitIdle();
    return 0;
}
