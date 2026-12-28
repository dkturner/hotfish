// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hotfish/hotfish.hpp>
#include <hotfish/linalg.hpp>

namespace hotfish {
namespace geom { struct TriangleMesh; }

/// Object-space triangles or a bounded procedural primitive. Shared by instances.
class RayGeometry {
public:
    /// Copy triangle positions and optional vertex normals from a mesh.
    HOTFISH_PUBLIC explicit RayGeometry(const geom::TriangleMesh& mesh);
    /// Replace mesh vertex data and indices, preserving the triangle count.
    HOTFISH_PUBLIC void update(const geom::TriangleMesh& mesh);
    /// A sphere in local coordinates.
    HOTFISH_PUBLIC static std::shared_ptr<RayGeometry> sphere(linalg::Vec3f center, float radius);
    /// An axis-aligned solid box in local coordinates.
    HOTFISH_PUBLIC static std::shared_ptr<RayGeometry> box(linalg::Vec3f lower, linalg::Vec3f upper);
    /// A local bounding box and a GLSL intersection function body.
    HOTFISH_PUBLIC static std::shared_ptr<RayGeometry> procedural(
        linalg::Vec3f lower, linalg::Vec3f upper, std::string body);
private:
    friend class RayScene;
    RayGeometry() = default;
    RayGeometry(const RayGeometry&) = delete;
    RayGeometry& operator=(const RayGeometry&) = delete;
    uint64_t revision = 0;
    std::vector<linalg::Vec3f> vertices;
    std::vector<uint32_t> packedNormals;
    std::string intersection;
};

/// An instanced scene for inline queries. Build once, then rebuild after edits.
/// Storage belongs to the supplied group. Rebuilds preserve the buffer binding.
class RayScene {
public:
    HOTFISH_PUBLIC explicit RayScene(ResourceGroup& resources, bool software = false);
    HOTFISH_PUBLIC ~RayScene();
    /// Append an instance before the first build and return its zero-based ID.
    HOTFISH_PUBLIC uint32_t addInstance(std::shared_ptr<RayGeometry> geometry,
        linalg::Mat4f transform = linalg::Mat4f::I(), uint32_t material = 0, uint8_t mask = 255);
    /// Replace the local-to-world transform of one instance.
    HOTFISH_PUBLIC void setTransform(uint32_t instance, linalg::Mat4f transform);
    /// Build acceleration structures and wait for completion outside a frame.
    HOTFISH_PUBLIC void build();
    /// Whether this scene uses VK_KHR_ray_query.
    HOTFISH_PUBLIC bool native() const;
    /// Read-only storage binding for the built scene.
    HOTFISH_PUBLIC Buffer& buffer() const;
    /// Shader declarations and query functions. Insert just after the GLSL 460 version directive.
    HOTFISH_PUBLIC std::string glsl(uint32_t set = 0, uint32_t binding = 0) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
