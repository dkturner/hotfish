// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "cloth_collision.hpp"
#include <hotfish/physics.hpp>

#include <hotfish/scenegraph.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include <bit>
#include <cmath>
#include <fstream>
#include <numeric>
#include <utility>

namespace cloth_demo {
namespace {

using namespace hotfish;
using namespace hotfish::geom;

struct CollisionStep {
    glm::vec4 boundsMin, boundsMax;
    uint32_t step, candidates, vertices;
    float dt;
    uint32_t surfacePass;
    float clearance, floorClearance, friction;
};
static_assert(sizeof(CollisionStep) == 64 && sizeof(CollisionFields::Grid) == 32);

void readBytes(std::istream& input, char* destination, size_t size) {
    if (!input.read(destination, size))
        throw std::runtime_error("truncated cloth collision fields");
}

uint32_t readWord(std::istream& input) {
    std::array<unsigned char, 4> bytes;
    readBytes(input, reinterpret_cast<char*>(bytes.data()), bytes.size());
    return uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 | uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
}

float readFloat(std::istream& input) {
    return std::bit_cast<float>(readWord(input));
}

BufferRegion allocate(ResourceGroup& resources, size_t size,
                      BufferUsage usage = BufferUsageFlag::Storage | BufferUsageFlag::Writable) {
    return {resources.allocateBuffer(size, usage), 0, size};
}

template <typename Range>
void upload(BufferRegion buffer, const Range& values) {
    const auto bytes = std::as_bytes(std::span(values));
    if (!bytes.empty())
        buffer.buffer->setData(buffer.byteOffset, reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

BoundingVolumeHierarchy<uint32_t> makeTree(const std::vector<BoundingBox>& bounds) {
    std::vector<uint32_t> ids(bounds.size());
    std::iota(ids.begin(), ids.end(), 0);
    return {ids.begin(), ids.end(), [&bounds](uint32_t i) { return bounds[i]; }};
}

// Each vertex links to the other two corners of its incident faces and to each
// incident edge. A repeated index marks the edge case in the collision shader.
std::vector<uint32_t> makeSurfaceLinks(size_t vertices, std::span<const std::array<uint32_t, 3>> faces,
                                       std::span<const std::array<uint32_t, 2>> segments) {
    std::vector<std::vector<std::array<uint32_t, 2>>> neighbors(vertices);
    for (const auto& face : faces) {
        for (size_t i = 0; i < face.size(); ++i) {
            const auto a = face[(i + 1) % 3], b = face[(i + 2) % 3];
            auto& links = neighbors.at(face[i]);
            links.push_back({std::min(a, b), std::max(a, b)});
            links.push_back({a, a});
            links.push_back({b, b});
        }
    }

    for (auto [a, b] : segments) {
        neighbors.at(a).push_back({b, b});
        neighbors.at(b).push_back({a, a});
    }
    std::vector<uint32_t> packed(vertices + 1);
    for (size_t vertex = 0; vertex < vertices; ++vertex) {
        auto& links = neighbors[vertex];
        std::sort(links.begin(), links.end());
        const auto end = std::unique(links.begin(), links.end());
        packed[vertex] = static_cast<uint32_t>(packed.size());
        for (auto i = links.begin(); i != end; ++i)
            packed.insert(packed.end(), i->begin(), i->end());
    }
    packed[vertices] = static_cast<uint32_t>(packed.size());
    return packed;
}

BoundingBox gridBounds(const CollisionFields::Grid& grid, const glm::mat4& transform, float clearance) {
    const glm::vec3 lower = glm::vec3(grid.originAndInverseSpacing) - clearance;
    const glm::vec3 upper = glm::vec3(grid.originAndInverseSpacing) + clearance
        + glm::vec3(glm::uvec3(grid.sizeAndOffset) - 1u) / grid.originAndInverseSpacing.w;
    BoundingBox box;
    for (int corner = 0; corner < 8; ++corner) {
        const glm::vec4 local(corner & 1 ? upper.x : lower.x, corner & 2 ? upper.y : lower.y,
                              corner & 4 ? upper.z : lower.z, 1);
        const auto world = transform * local;
        box |= Vec3f(world.x, world.y, world.z);
    }
    return box;
}

} // namespace

CollisionFields CollisionFields::load(const char* filename, const scene::Rig& rig) {
    std::ifstream input(filename, std::ios::binary);
    if (!input)
        throw std::runtime_error(std::string("cannot open cloth collision fields: ") + filename);
    std::array<char, 8> magic;
    readBytes(input, magic.data(), magic.size());
    if (std::string_view(magic.data(), magic.size()) != "HFCLSDF1")
        throw std::runtime_error("unrecognized cloth collision field file");
    const auto count = readWord(input);
    if (count == 0 || count > rig.joints().size())
        throw std::runtime_error("invalid cloth collision field count");

    CollisionFields result;
    for (uint32_t i = 0; i < count; ++i) {
        const auto length = readWord(input);
        if (length == 0 || length > 64)
            throw std::runtime_error("invalid cloth collision bone name");
        std::string name(length, '\0');
        readBytes(input, name.data(), name.size());
        result.joints.push_back(rig.jointIndex(name));

        auto& grid = result.grids.emplace_back();
        size_t voxels = 1;
        for (int axis = 0; axis < 3; ++axis) {
            const auto size = readWord(input);
            if (size < 2 || size > 256)
                throw std::runtime_error("invalid cloth collision grid dimensions");
            grid.sizeAndOffset[axis] = size;
            voxels *= size;
        }
        const auto spacing = readFloat(input);
        grid.originAndInverseSpacing.w = 1.0f / spacing;
        if (!(spacing > 0) || !std::isfinite(spacing) || !std::isfinite(grid.originAndInverseSpacing.w))
            throw std::runtime_error("invalid cloth collision grid spacing");
        for (int axis = 0; axis < 3; ++axis) {
            grid.originAndInverseSpacing[axis] = readFloat(input);
            if (!std::isfinite(grid.originAndInverseSpacing[axis]))
                throw std::runtime_error("invalid cloth collision grid origin");
        }
        const auto offset = result.distances.size();
        if (offset + voxels > 16 * 1024 * 1024)
            throw std::runtime_error("cloth collision field data is too large");
        grid.sizeAndOffset.w = static_cast<uint32_t>(offset);
        result.distances.resize(offset + voxels);
        for (size_t index = offset; index < result.distances.size(); ++index) {
            const auto distance = readFloat(input);
            if (!std::isfinite(distance))
                throw std::runtime_error("invalid cloth collision distance");
            result.distances[index] = distance;
        }
    }
    return result;
}

ClothCollision::ClothCollision(Device& resources, const CollisionFields& fields,
                               uint32_t vertexCount, uint32_t maxSubsteps,
                               std::span<const std::array<uint32_t, 3>> faces,
                               std::span<const std::array<uint32_t, 2>> segments, ContactSettings settings)
    : grids(fields.grids), joints(fields.joints),
      sweptBounds([&] {
          std::vector<BoundingBox> result;
          const auto identity = glm::mat4(1);
          for (const auto& grid : grids)
              result.push_back(gridBounds(grid, identity, settings.clearance));
          return result;
      }()), tree(makeTree(sweptBounds)),
      gridBuffer(allocate(resources, grids.size() * sizeof(CollisionFields::Grid))),
      distanceBuffer(allocate(resources, fields.distances.size() * sizeof(float))),
      pipeline(physics::surfaceSdfPipeline(resources)),
      frames(resources.frameSlotCount()), vertexCount(vertexCount),
      hasLinks(!faces.empty() || !segments.empty()), settings(settings) {
    upload(gridBuffer, grids);
    upload(distanceBuffer, fields.distances);
    const auto links = makeSurfaceLinks(vertexCount, faces, segments);
    surfaceLinks = allocate(resources, links.size() * sizeof(uint32_t));
    surfacePositions = allocate(resources, vertexCount * 3 * sizeof(float));
    upload(surfaceLinks, links);
    const size_t poseCount = (maxSubsteps + 1) * grids.size();
    colliderPoses.reserve(poseCount);
    candidateIds.reserve(grids.size());
    for (auto& frame : frames) {
        frame.poses = allocate(resources, poseCount * sizeof(glm::mat4));
        frame.candidates = allocate(resources, grids.size() * sizeof(uint32_t));
    }
}

void ClothCollision::prepare(size_t frameSlot, std::span<const glm::mat4> poses, uint32_t jointCount,
                             const BoundingBox& clothBounds) {
    auto& frame = frames.at(frameSlot);
    if (jointCount == 0 || poses.empty() || poses.size() % jointCount != 0 ||
        std::ranges::any_of(joints, [jointCount](uint32_t joint) { return joint >= jointCount; }))
        throw std::invalid_argument("invalid cloth collision pose layout");
    const auto poseCount = poses.size() / jointCount;
    if (poseCount > frame.poses.byteSize / (sizeof(glm::mat4) * grids.size()))
        throw std::invalid_argument("too many cloth collision pose samples for a frame");
    frame.substeps = static_cast<uint32_t>(poseCount - 1);
    frame.clothBounds = clothBounds;
    std::fill(sweptBounds.begin(), sweptBounds.end(), BoundingBox());
    colliderPoses.clear();
    for (size_t step = 0; step < poseCount; ++step) {
        const auto jointsAtStep = poses.subspan(step * jointCount, jointCount);
        for (size_t i = 0; i < grids.size(); ++i) {
            const auto& pose = jointsAtStep[joints[i]];
            sweptBounds[i] |= gridBounds(grids[i], pose, settings.clearance);
            colliderPoses.push_back(pose);
        }
    }
    tree.refit();
    candidateIds.clear();
    tree.visitOverlaps(clothBounds, [&](uint32_t index) { candidateIds.push_back(index); });
    std::sort(candidateIds.begin(), candidateIds.end());
    frame.candidateCount = static_cast<uint32_t>(candidateIds.size());
    upload(frame.candidates, candidateIds);
    upload(frame.poses, colliderPoses);
}

void ClothCollision::record(DrawContext& draw, uint32_t substep, float dt, BufferRegion predicted,
                            BufferRegion positions, BufferRegion velocities) const {
    const auto& frame = frames.at(draw.frameSlot());
    if (substep == 0 || substep > frame.substeps)
        throw std::out_of_range("cloth collision substep is outside the uploaded pose interval");
    using Access = ComputeAccess;
    std::array bindings{
        ComputeBinding{predicted, Access::read}, ComputeBinding{positions, Access::readWrite},
        ComputeBinding{velocities, Access::readWrite}, ComputeBinding{gridBuffer, Access::read},
        ComputeBinding{distanceBuffer, Access::read}, ComputeBinding{frame.poses, Access::read},
        ComputeBinding{frame.candidates, Access::read},
        ComputeBinding{surfaceLinks, Access::read}, ComputeBinding{surfacePositions, Access::write},
    };
    const auto& bounds = frame.clothBounds;
    CollisionStep params{{bounds.min.x, bounds.min.y, bounds.min.z, 0},
                         {bounds.max.x, bounds.max.y, bounds.max.z, 0},
                         substep, frame.candidateCount, vertexCount, dt, 0,
                         settings.clearance, settings.floor, settings.friction};
    draw.dispatch({pipeline, bindings, std::as_bytes(std::span(&params, 1)), {(vertexCount + 63) / 64, 1, 1}});
    // Jacobi passes read a stable snapshot of neighboring vertices.
    const uint32_t passes = hasLinks ? 3 : 1;
    for (uint32_t pass = 1; pass <= passes; ++pass) {
        params.surfacePass = pass;
        bindings[8].access = pass % 2 ? Access::read : Access::write;
        bindings[1].access = pass % 2 ? Access::write : Access::read;
        draw.dispatch({pipeline, bindings, std::as_bytes(std::span(&params, 1)), {(vertexCount + 63) / 64, 1, 1}});
    }
}

void testMovingCollision(Window& window) {
    constexpr float clearance = ContactSettings{}.clearance;
    CollisionFields fields;
    fields.grids.push_back({glm::vec4(-0.1f, -0.1f, -0.1f, 10.0f), glm::uvec4(3, 3, 3, 0)});
    fields.joints.push_back(0);
    // A plane at local y = 0. Trilinear interpolation must reproduce this field.
    for (int z = 0; z < 3; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                fields.distances.push_back((y - 1) * 0.1f);

    ClothCollision collision(window, fields, 1, 1);
    constexpr auto usage = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
    using Points = std::array<float, 3>;
    auto predicted = allocate(window, sizeof(Points), usage);
    auto positions = allocate(window, sizeof(Points), usage);
    auto velocities = allocate(window, sizeof(Points), usage);
    const auto old = glm::translate(glm::mat4(1), glm::vec3(0, 0, 1));
    const auto advanced = glm::translate(glm::mat4(1), glm::vec3(0, 0.06f, 1));
    constexpr float dt = 0.01f;

    auto solve = [&](const glm::mat4& from, const glm::mat4& to, const BoundingBox& bounds,
                     const Points& previous, const Points& prediction) {
        upload(predicted, prediction);
        upload(positions, previous);
        {
            DrawScope frame(&window);
            const std::array poses{from, to};
            collision.prepare(frame->frameSlot(), poses, 1, bounds);
            collision.record(*frame, 1, dt, predicted, positions, velocities);
        }
        window.waitIdle();
        Points output{}, velocity{};
        positions.buffer->getData(0, reinterpret_cast<char*>(output.data()), sizeof(output));
        velocities.buffer->getData(0, reinterpret_cast<char*>(velocity.data()), sizeof(velocity));
        return std::pair{output, velocity};
    };
    const auto close = [](float actual, float expected) { return std::abs(actual - expected) < 1e-4f; };
    auto check = [&](const glm::mat4& from, const glm::mat4& to, const BoundingBox& bounds,
                     float y, float expectedY, float expectedVelocity) {
        const Points input{0, y, 1};
        const auto [output, velocity] = solve(from, to, bounds, input, input);
        if (!close(output[1], expectedY) || !close(velocity[1], expectedVelocity))
            throw std::runtime_error("moving cloth collision did not preserve clearance or contact velocity");
    };

    BoundingBox bounds;
    bounds |= Vec3f(-1, -1, 0);
    bounds |= Vec3f(1, 1, 2);
    check(old, advanced, bounds, 0.04f, 0.06f + clearance, 0.06f / dt);
    check(advanced, old, bounds, 0.06f + clearance, 0.06f + clearance, 0);
    BoundingBox distant;
    distant |= Vec3f(1, 1, 2);
    distant |= Vec3f(2, 2, 3);
    check(old, advanced, distant, 0.04f, 0.06f + clearance, 0.06f / dt);

    const Points aboveFloor{0, 0, 2 * clearance};
    const Points nearFloor{dt, 0, 0.5f * clearance};
    const auto [floorPosition, floorVelocity] = solve(old, old, bounds, aboveFloor, nearFloor);
    if (!close(floorPosition[2], clearance) || !close(floorVelocity[2], 0) || !close(floorVelocity[0], 1))
        throw std::runtime_error("cloth floor contact did not preserve clearance or tangential velocity");

    // The three corners clear the sphere while the edge between the first
    // two cuts through it. Vertex contacts alone leave the triangle unchanged.
    constexpr float radius = 0.06f;
    CollisionFields sphere;
    sphere.grids.push_back({glm::vec4(-0.1f, -0.1f, -0.1f, 100.0f), glm::uvec4(24, 24, 24, 0)});
    sphere.joints.push_back(0);
    for (int z = 0; z < 24; ++z)
        for (int y = 0; y < 24; ++y)
            for (int x = 0; x < 24; ++x)
                sphere.distances.push_back(glm::length(glm::vec3(x, y, z) * 0.01f - 0.1f) - radius);
    const std::array<std::array<uint32_t, 3>, 1> triangle{{{0, 1, 2}}};
    ClothCollision surface(window, sphere, 3, 1, triangle);
    const std::array contacts{-0.08f, 0.03f, 1.0f, 0.08f, 0.03f, 1.0f, 0.0f, 0.11f, 1.0f};
    auto surfacePrediction = allocate(window, sizeof(contacts), usage);
    auto surfaceResult = allocate(window, sizeof(contacts), usage);
    auto surfaceVelocity = allocate(window, sizeof(contacts), usage);
    upload(surfacePrediction, contacts);
    upload(surfaceResult, contacts);
    {
        DrawScope frame(&window);
        const std::array poses{old, old};
        surface.prepare(frame->frameSlot(), poses, 1, bounds);
        surface.record(*frame, 1, dt, surfacePrediction, surfaceResult, surfaceVelocity);
    }
    window.waitIdle();
    std::array<float, contacts.size()> result;
    surfaceResult.buffer->getData(0, reinterpret_cast<char*>(result.data()), sizeof(result));
    if (0.5f * (result[1] + result[4]) < radius + clearance * 0.5f)
        throw std::runtime_error("a cloth edge passed through the sphere between clear vertices");
}

} // namespace cloth_demo
