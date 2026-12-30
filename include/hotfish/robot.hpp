// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <filesystem>
#include <hotfish/physics.hpp>
#include <map>

namespace hotfish::physics {
struct BodyMesh {
    RigidBody body;
    geom::TriangleMesh mesh;
    std::string label;
};

/// Named handles for one assembly. A standalone robot owns its model.
/// For importURDF the caller owns the destination model.
struct URDFRobot {
    std::string name, rootLink;
    std::unique_ptr<Model> owned;
    Model* model;
    std::map<std::string, RigidBody> links;
    std::map<std::string, Joint> joints;
    std::map<std::string, uint32_t> motors;
    std::vector<BodyMesh> meshes;
};

struct URDFOptions {
    bool fixedBase = true;
    Pose basePose = {};
    ContactMaterial contact = {};
    Vec3 gravity = {0, 0, -9.81f};
};

HOTFISH_PUBLIC URDFRobot parseURDF(std::string_view xml, URDFOptions options = {});
HOTFISH_PUBLIC URDFRobot loadURDF(const std::filesystem::path&, URDFOptions options = {});
/// Validate the entire tree before appending to the destination.
HOTFISH_PUBLIC URDFRobot importURDF(Model&, URDFRobot robot);
HOTFISH_PUBLIC URDFRobot importURDF(Model&, const std::filesystem::path&, URDFOptions options = {});

/// Batched segmentation and camera-axis depth from (batch,bodies,7) XYZW poses.
class PoseCamera {
public:
    HOTFISH_PUBLIC PoseCamera(ResourceGroup&, tensor::TensorView poses, std::span<const BodyMesh>, uint32_t width = 160,
                              uint32_t height = 120, BufferUsage usage = {});
    HOTFISH_PUBLIC ~PoseCamera();
    HOTFISH_PUBLIC void setView(uint32_t instance, Vec3 position, Vec3 target, Vec3 up = {0, 0, 1});
    HOTFISH_PUBLIC tensor::Tensor& record(DrawContext&);
    HOTFISH_PUBLIC tensor::Tensor& observations();
    HOTFISH_PUBLIC const std::map<std::string, uint32_t>& labels() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class RobotCamera : public PoseCamera {
public:
    RobotCamera(ResourceGroup& r, const URDFRobot& robot, const World& world, uint32_t width = 160,
                uint32_t height = 120, BufferUsage usage = {})
        : PoseCamera(r, world.poseTensor().view(), robot.meshes, width, height, usage) {}
};
}  // namespace hotfish::physics
