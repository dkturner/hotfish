// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <hotfish/robot.hpp>

#include "bindings.hpp"

namespace hotfish::python {
namespace {
using namespace physics;
BufferUsage cameraUsage(bool host, bool cuda) {
    BufferUsage usage{};
    if (host) usage = usage | BufferUsageFlag::Shared;
    if (cuda) usage = usage | BufferUsageFlag::CudaShared;
    return usage;
}

URDFRobot readRobot(py::object path, bool fixed, std::optional<Pose> pose, Vec3 gravity,
                    std::optional<ContactMaterial> contact) {
    URDFOptions options{fixed, pose.value_or(Pose{}), contact.value_or(ContactMaterial{}), gravity};
    if (py::hasattr(path, "read")) return parseURDF(path.attr("read")().cast<std::string>(), options);
    return loadURDF(path.cast<std::filesystem::path>(), options);
}

py::object mapping(py::object d) { return py::module_::import("types").attr("MappingProxyType")(d); }
}  // namespace

void bindRobot(py::module_& m) {
    using namespace pybind11::literals;
    using Policy = py::return_value_policy;
    py::class_<BodyMesh>(m, "BodyMesh", "Body-local triangle mesh with a segmentation label.")
        .def(py::init([](py::object body, const geom::TriangleMesh& mesh, std::string label) {
                 return BodyMesh{RigidBody(py::int_(body).cast<uint32_t>()), mesh, label};
             }),
             "body"_a, "mesh"_a, "label"_a)
        .def_readonly("body", &BodyMesh::body)
        .def_readonly("mesh", &BodyMesh::mesh)
        .def_readonly("label", &BodyMesh::label);
    py::class_<URDFRobot>(m, "URDFRobot", "Imported model and named link, joint and motor handles.")
        .def_readonly("name", &URDFRobot::name)
        .def_readonly("root_link", &URDFRobot::rootLink)
        .def_property_readonly(
            "model", [](URDFRobot& r) -> Model& { return *r.model; }, Policy::reference_internal)
        .def_property_readonly("links",
                               [](const URDFRobot& r) {
                                   py::dict d;
                                   for (auto& mesh : r.meshes) d[py::str(mesh.label)] = mesh.body;
                                   return mapping(d);
                               })
        .def_property_readonly("joints", [](const URDFRobot& r) { return mapping(py::cast(r.joints)); })
        .def_property_readonly("motors", [](const URDFRobot& r) { return mapping(py::cast(r.motors)); })
        .def_property_readonly("meshes", [](const URDFRobot& r) { return py::tuple(py::cast(r.meshes)); });
    m.def("load_urdf", &readRobot, "Load a URDF tree with one primitive collider per physical link.", "path"_a,
          py::kw_only(), "fixed_base"_a = true, "base_pose"_a = py::none(), "gravity"_a = Vec3{0, 0, -9.81f},
          "contact"_a = py::none());
    m.def(
        "import_urdf",
        [](Model& model, py::object path, bool fixed, std::optional<Pose> pose,
           std::optional<ContactMaterial> contact) {
            return importURDF(model, readRobot(path, fixed, pose, {}, contact));
        },
        "Validate a URDF tree and append it to an existing model.", "model"_a, "path"_a, py::kw_only(),
        "fixed_base"_a = true, "base_pose"_a = py::none(), "contact"_a = py::none(), py::keep_alive<0, 1>());
    py::class_<PoseCamera>(m, "PoseCamera",
                           "Render (label, depth, zero, validity) from a (batch, bodies, 7) pose view.")
        .def(py::init([](ResourceGroup& r, tensor::TensorView v, const std::vector<BodyMesh>& meshes, uint32_t w,
                         uint32_t h, bool host, bool cuda) {
                 return std::make_unique<PoseCamera>(r, v, meshes, w, h, cameraUsage(host, cuda));
             }),
             "resources"_a, "poses"_a, "meshes"_a, py::kw_only(), "width"_a = 160, "height"_a = 120,
             "host_visible"_a = false, "cuda_shared"_a = false, py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def_property_readonly("observations", &PoseCamera::observations, Policy::reference_internal)
        .def_property_readonly("labels", [](const PoseCamera& c) { return mapping(py::cast(c.labels())); })
        .def("set_view", &PoseCamera::setView, "instance"_a, "position"_a, "target"_a, "up"_a = Vec3{0, 0, 1})
        .def(
            "record", [](PoseCamera& c, PythonDrawContext& frame) -> tensor::Tensor& { return c.record(frame.get()); },
            "frame"_a, Policy::reference_internal);
    py::class_<RobotCamera, PoseCamera>(m, "RobotCamera", "Render the collision geometry from a robot world's poses.")
        .def(py::init([](ResourceGroup& r, const URDFRobot& robot, const World& world, uint32_t w, uint32_t h,
                         bool host, bool cuda) {
                 return std::make_unique<RobotCamera>(r, robot, world, w, h, cameraUsage(host, cuda));
             }),
             "resources"_a, "robot"_a, "world"_a, py::kw_only(), "width"_a = 160, "height"_a = 120,
             "host_visible"_a = false, "cuda_shared"_a = false, py::keep_alive<1, 2>(), py::keep_alive<1, 4>());
}
}  // namespace hotfish::python
