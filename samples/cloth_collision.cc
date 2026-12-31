// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "cloth_collision.hpp"

#include <hotfish/scenegraph.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include <bit>
#include <cmath>
#include <fstream>
#include <utility>

namespace cloth_demo {
namespace {

using namespace hotfish;
using namespace hotfish::geom;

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

BufferRegion allocate(ResourceGroup& resources, size_t size, BufferUsage usage) {
    return {resources.allocateBuffer(size, usage), 0, size};
}

template <typename Range>
void upload(BufferRegion buffer, const Range& values) {
    const auto bytes = std::as_bytes(std::span(values));
    if (!bytes.empty())
        buffer.buffer->setData(buffer.byteOffset, reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

} // namespace

std::vector<physics::DistanceField> loadFields(const char* filename, const scene::Rig& rig) {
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

    std::vector<physics::DistanceField> result;
    size_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto length = readWord(input);
        if (length == 0 || length > 64)
            throw std::runtime_error("invalid cloth collision bone name");
        std::string name(length, '\0');
        readBytes(input, name.data(), name.size());
        const auto joint = uint32_t(rig.jointIndex(name));
        SignedDistanceField::Size dimensions;
        size_t voxels = 1;
        for (int axis = 0; axis < 3; ++axis) {
            const auto size = readWord(input);
            if (size < 2 || size > 256)
                throw std::runtime_error("invalid cloth collision grid dimensions");
            dimensions[axis] = size;
            voxels *= size;
        }
        const auto spacing = readFloat(input);
        Vec3f origin;
        if (!(spacing > 0) || !std::isfinite(spacing) || !std::isfinite(1.f / spacing))
            throw std::runtime_error("invalid cloth collision grid spacing");
        for (int axis = 0; axis < 3; ++axis) {
            origin[axis] = readFloat(input);
            if (!std::isfinite(origin[axis]))
                throw std::runtime_error("invalid cloth collision grid origin");
        }
        total += voxels;
        if (total > 16 * 1024 * 1024)
            throw std::runtime_error("cloth collision field data is too large");
        std::vector<float> values(voxels);
        for (auto& value : values) {
            value = readFloat(input);
            if (!std::isfinite(value))
                throw std::runtime_error("invalid cloth collision distance");
        }
        result.push_back({joint, SignedDistanceField(origin, dimensions, spacing, std::move(values))});
    }
    return result;
}

physics::Poses jointPoses(std::span<const glm::mat4> poses, uint32_t jointCount) {
    if (!jointCount || poses.empty() || poses.size() % jointCount)
        throw std::invalid_argument("invalid cloth collision pose layout");
    physics::Poses result(poses.size() / jointCount, std::vector<linalg::Mat4f>(jointCount));
    for (size_t i = 0; i < poses.size(); ++i) {
        auto& target = result[i / jointCount][i % jointCount];
        for (int column = 0; column < 4; ++column)
            for (int row = 0; row < 4; ++row)
                target[column][row] = poses[i][column][row];
    }
    return result;
}

void testMovingCollision(Window& window) {
    constexpr float clearance = .009f;
    std::vector<float> values;
    // A plane at local y = 0. Trilinear interpolation must reproduce this field.
    for (int z = 0; z < 3; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                values.push_back((y - 1) * 0.1f);

    physics::SDFCollection fields(window, {{0, SignedDistanceField({-.1f, -.1f, -.1f}, {3, 3, 3}, .1f,
                                                                   std::move(values))}}, 1);
    constexpr auto usage = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
    using Points = std::array<float, 3>;
    auto predicted = allocate(window, sizeof(Points), usage);
    auto positions = allocate(window, sizeof(Points), usage);
    auto velocities = allocate(window, sizeof(Points), usage);
    physics::SurfaceProjection collision(fields, {}, {positions, {1, 3}}, {velocities, {1, 3}},
                                         {predicted, {1, 3}}, clearance, clearance);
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
            fields.region = std::array<physics::Vec3, 2>{{{bounds.min.x, bounds.min.y, bounds.min.z},
                                                         {bounds.max.x, bounds.max.y, bounds.max.z}}};
            fields.prepare(frame->frameSlot(), jointPoses(poses, 1));
            collision.record(*frame, 1, dt);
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
    std::vector<float> distances;
    for (int z = 0; z < 24; ++z)
        for (int y = 0; y < 24; ++y)
            for (int x = 0; x < 24; ++x)
                distances.push_back(glm::length(glm::vec3(x, y, z) * 0.01f - 0.1f) - radius);
    physics::SDFCollection sphere(window, {{0, SignedDistanceField({-.1f, -.1f, -.1f}, {24, 24, 24}, .01f,
                                                                   std::move(distances))}}, 1);
    const std::array contacts{-0.08f, 0.03f, 1.0f, 0.08f, 0.03f, 1.0f, 0.0f, 0.11f, 1.0f};
    auto surfacePrediction = allocate(window, sizeof(contacts), usage);
    auto surfaceResult = allocate(window, sizeof(contacts), usage);
    auto surfaceVelocity = allocate(window, sizeof(contacts), usage);
    physics::SurfaceProjection surface(sphere, {{0, 1, 2}}, {surfaceResult, {3, 3}}, {surfaceVelocity, {3, 3}},
                                       {surfacePrediction, {3, 3}}, clearance, clearance);
    upload(surfacePrediction, contacts);
    upload(surfaceResult, contacts);
    {
        DrawScope frame(&window);
        const std::array poses{old, old};
        sphere.prepare(frame->frameSlot(), jointPoses(poses, 1));
        surface.record(*frame, 1, dt);
    }
    window.waitIdle();
    std::array<float, contacts.size()> result;
    surfaceResult.buffer->getData(0, reinterpret_cast<char*>(result.data()), sizeof(result));
    if (0.5f * (result[1] + result[4]) < radius + clearance * 0.5f)
        throw std::runtime_error("a cloth edge passed through the sphere between clear vertices");
}

} // namespace cloth_demo
