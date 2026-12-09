// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/physics.hpp>
#include <pybind11/stl.h>

namespace hotfish::python {
namespace {

using namespace physics;

Pose initialPose(const std::optional<Pose>& pose, const std::optional<Vec3>& position) {
    if (pose && position)
        throw py::value_error("supply pose or position");
    return pose.value_or(Pose{position.value_or(Vec3{})});
}

} // namespace

void bindPhysics(py::module_& root) {
    using namespace physics;
    using namespace pybind11::literals;
    auto module = root.def_submodule("physics", "Coupled rigid and deformable simulation.");
    py::class_<Pose>(module, "Pose", "Body-frame origin and XYZW orientation.")
        .def(py::init<Vec3, Quaternion>(), "position"_a = Vec3{}, "orientation"_a = Quaternion{0, 0, 0, 1})
        .def_readwrite("position", &Pose::position)
        .def_readwrite("orientation", &Pose::orientation);
    py::class_<Box>(module, "Box", "Box described by its full side lengths.")
        .def(py::init<Vec3>(), "size"_a)
        .def_readonly("size", &Box::size);
    py::class_<Sphere>(module, "Sphere", "Sphere described by its radius.")
        .def(py::init<float>(), "radius"_a)
        .def_readonly("radius", &Sphere::radius);
    py::class_<Plane>(module, "Plane", "Half space below the local XY plane.")
        .def(py::init<>());
    py::class_<SDFCollider>(module, "SDFCollider", "A reusable signed distance grid in collider-local coordinates.")
        .def(py::init<const geom::SignedDistanceField&, float>(), "field"_a, "margin"_a = 0.f)
        .def_property_readonly("margin", &SDFCollider::margin);
    py::class_<MassProperties>(module, "MassProperties", "Mass, local centre of mass, and symmetric inertia.")
        .def(py::init<float, Vec3, Vec3, Vec3>(), "mass"_a, "inertia"_a, "center"_a = Vec3{},
             "inertia_products"_a = Vec3{})
        .def_static("from_mesh", py::overload_cast<const geom::TriangleMesh&, float>(&MassProperties::fromMesh),
                    "mesh"_a, "mass"_a)
        .def_static("from_mesh", py::overload_cast<const geom::PolygonMesh&, float>(&MassProperties::fromMesh),
                    "mesh"_a, "mass"_a)
        .def_readonly("mass", &MassProperties::mass)
        .def_readonly("inertia", &MassProperties::inertia)
        .def_readonly("center", &MassProperties::center)
        .def_readonly("inertia_products", &MassProperties::inertiaProducts);
    py::class_<ContactMaterial>(module, "ContactMaterial")
        .def(py::init<float>(), "friction"_a = ContactMaterial{}.friction)
        .def_readonly("friction", &ContactMaterial::friction);
    py::class_<ElasticMaterial>(module, "ElasticMaterial", "Isotropic elastic material for shells and solids.")
        .def(py::init<float, float, float>(), py::kw_only(),
             "density"_a = ElasticMaterial{}.density, "young_modulus"_a = ElasticMaterial{}.youngModulus,
             "poisson_ratio"_a = ElasticMaterial{}.poissonRatio)
        .def_readonly("density", &ElasticMaterial::density)
        .def_readonly("young_modulus", &ElasticMaterial::youngModulus)
        .def_readonly("poisson_ratio", &ElasticMaterial::poissonRatio);
    module.def("elastic_energy_density", &elasticEnergyDensity,
               "St. Venant–Kirchhoff energy density from packed Green strain.",
               "strain"_a, "young_modulus"_a, "poisson_ratio"_a, "plane_stress"_a = false);
    py::class_<AVBD>(module, "AVBD", "Augmented vertex block descent solver settings.")
        .def(py::init<uint32_t, uint32_t, bool>(), "iterations"_a = AVBD{}.iterations, py::kw_only(),
             "contact_capacity"_a = AVBD{}.contactCapacity, "broad_phase"_a = AVBD{}.broadPhase)
        .def_readonly("iterations", &AVBD::iterations)
        .def_readonly("contact_capacity", &AVBD::contactCapacity)
        .def_readonly("broad_phase", &AVBD::broadPhase);
    py::class_<PlanarGround>(module, "PlanarGround", "Penalty contact and friction at height zero.")
        .def(py::init<float, float, float, float>(), py::kw_only(), "stiffness"_a = PlanarGround{}.stiffness,
             "damping"_a = PlanarGround{}.damping, "friction"_a = PlanarGround{}.friction,
             "slip_speed"_a = PlanarGround{}.slipSpeed)
        .def_readonly("stiffness", &PlanarGround::stiffness)
        .def_readonly("damping", &PlanarGround::damping)
        .def_readonly("friction", &PlanarGround::friction)
        .def_readonly("slip_speed", &PlanarGround::slipSpeed);
    py::class_<PlanarModel>(module, "PlanarModel", "Differentiable planar masses, links, hinges and motors.")
        .def(py::init<PlanarModel::Point, float, std::optional<PlanarGround>>(), py::kw_only(),
             "gravity"_a = PlanarModel::Point{0, -9.81f}, "drag"_a = 0.f, "ground"_a = py::none())
        .def("add_particle", &PlanarModel::addParticle, "rest_position"_a, "mass"_a, "radius"_a = 0.f)
        .def("add_link", &PlanarModel::addLink, "a"_a, "b"_a, "stiffness"_a, "damping"_a = 0.f)
        .def("add_hinge", &PlanarModel::addHinge, "a"_a, "pivot"_a, "b"_a, "stiffness"_a = 0.f, "damping"_a = 0.f)
        .def("add_motor", &PlanarModel::addMotor, "hinge"_a, "max_torque"_a)
        .def_property_readonly("rest_positions", &PlanarModel::restPositions)
        .def_property_readonly("action_count", &PlanarModel::actionCount)
        .def("step", &PlanarModel::step, "Build symbolic next positions and velocities for one step.",
             "positions"_a, "velocities"_a, "actions"_a, "dt"_a);
    py::enum_<RigidBody>(module, "RigidBody", "Model-local rigid body handle.");
    py::enum_<DeformableBody>(module, "DeformableBody", "Model-local deformable body handle.");
    py::enum_<Joint>(module, "Joint", "Model-local rigid joint handle.");
    py::enum_<JointType>(module, "JointType")
        .value("FIXED", JointType::fixed).value("HINGE", JointType::hinge).value("SLIDER", JointType::slider);
    py::class_<JointSettings>(module, "JointSettings", "Joint compliance and damping.")
        .def(py::init<float, float, float, float, bool>(), py::kw_only(),
             "stiffness"_a = JointSettings{}.stiffness, "damping"_a = JointSettings{}.damping,
             "angular_stiffness"_a = JointSettings{}.angularStiffness, "angular_damping"_a = JointSettings{}.angularDamping,
             "collide_connected"_a = false)
        .def_readonly("stiffness", &JointSettings::stiffness)
        .def_readonly("damping", &JointSettings::damping)
        .def_readonly("angular_stiffness", &JointSettings::angularStiffness)
        .def_readonly("angular_damping", &JointSettings::angularDamping)
        .def_readonly("collide_connected", &JointSettings::collideConnected);
    py::class_<RigidContactSettings>(module, "RigidContactSettings", "Differentiable rigid penalty contact and friction.")
        .def(py::init<float, float, float, float>(), py::kw_only(),
             "stiffness"_a = RigidContactSettings{}.stiffness, "damping"_a = RigidContactSettings{}.damping,
             "slip_speed"_a = RigidContactSettings{}.slipSpeed, "normal_smoothing"_a = RigidContactSettings{}.normalSmoothing)
        .def_readonly("stiffness", &RigidContactSettings::stiffness)
        .def_readonly("damping", &RigidContactSettings::damping)
        .def_readonly("slip_speed", &RigidContactSettings::slipSpeed)
        .def_readonly("normal_smoothing", &RigidContactSettings::normalSmoothing);

    py::class_<World>(module, "World", "Batched Vulkan physics state and solver.")
        .def("step", [](World& world, float dt, uint32_t substeps, const std::optional<tensor::TensorView>& commands) {
            py::gil_scoped_release release;
            if (commands) world.step(dt, substeps, *commands);
            else world.step(dt, substeps);
        }, "dt"_a, "substeps"_a = 1, "commands"_a = py::none())
        .def("submit", &World::submit, "dt"_a, "substeps"_a = 1, "commands"_a = py::none(),
             py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("record", [](World& world, PythonDrawContext& frame, float dt, uint32_t substeps,
                          const std::optional<tensor::TensorView>& commands) {
            if (commands) world.record(frame.get(), dt, substeps, *commands);
            else world.record(frame.get(), dt, substeps);
        }, "frame"_a, "dt"_a, "substeps"_a = 1, "commands"_a = py::none())
        .def("reset", [](World& world, const std::optional<std::vector<uint32_t>>& instances) {
            py::gil_scoped_release release;
            if (instances)
                world.reset(*instances);
            else
                world.reset();
        }, "instances"_a = py::none())
        .def("set_kinematic_pose", &World::setKinematicPose, "body"_a, "pose"_a,
             "linear_velocity"_a = Vec3{}, "angular_velocity"_a = Vec3{}, "instance"_a = 0)
        .def("set_rigid_state", &World::setRigidState, "body"_a, "pose"_a,
             "linear_velocity"_a = Vec3{}, "angular_velocity"_a = Vec3{}, "instance"_a = 0)
        .def("set_elasticity", &World::setElasticity, "body"_a, "young_modulus"_a, "poisson_ratio"_a, "instance"_a = 0)
        .def("set_motor_commands", [](World& world, const std::vector<float>& commands, uint32_t instance) {
            world.setMotorCommands(commands, instance);
        }, "commands"_a, "instance"_a = 0)
        .def("joint_state", &World::jointState, "joint"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("positions", &World::positions, "body"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("pose", &World::pose, "body"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("rigid_velocity", &World::rigidVelocity, "body"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def_property_readonly("position_tensor", &World::positionTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("pose_tensor", &World::poseTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("joint_tensor", &World::jointTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("contact_force_tensor", &World::contactForceTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("collision_stats_tensor", &World::collisionStatsTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("contact_capacity", &World::contactCapacity)
        .def("reserve_contacts", &World::reserveContacts, "capacity"_a, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("batch_size", &World::batchSize);

    py::class_<Model>(module, "Model", "Declare rigid colliders, deformable rest meshes, and attachments.")
        .def(py::init<Vec3>(), "gravity"_a = Vec3{0, 0, -9.81f})
        .def("add_rigid", [](Model& model, Collider collider, const std::optional<float>& mass,
                             const std::optional<MassProperties>& massProperties, const std::optional<Pose>& pose,
                             const std::optional<Vec3>& position, ContactMaterial contact) {
            if (mass.has_value() == massProperties.has_value())
                throw py::value_error("supply mass or mass_properties");
            const auto initial = initialPose(pose, position);
            if (mass)
                return model.addRigid(std::move(collider), *mass, initial, contact);
            return model.addRigid(std::move(collider), *massProperties, initial, contact);
        }, "collider"_a, py::kw_only(), "mass"_a = py::none(), "mass_properties"_a = py::none(),
           "pose"_a = py::none(), "position"_a = py::none(), "contact"_a = ContactMaterial{})
        .def("add_static", [](Model& model, Collider collider, const std::optional<Pose>& pose,
                             const std::optional<Vec3>& position, ContactMaterial contact) {
            return model.addStatic(std::move(collider), initialPose(pose, position), contact);
        }, "collider"_a, py::kw_only(), "pose"_a = py::none(), "position"_a = py::none(), "contact"_a = ContactMaterial{})
        .def("add_joint", &Model::addJoint, "type"_a, "parent"_a, "child"_a, "anchor"_a,
             "axis"_a = Vec3{0, 0, 1}, "limits"_a = py::none(), "settings"_a = JointSettings{})
        .def("add_motor", &Model::addMotor, "joint"_a, "max_effort"_a)
        .def_property_readonly("action_count", &Model::actionCount)
        .def_property_readonly("rigid_rest_poses", &Model::rigidRestPoses)
        .def_property_readonly("deformable_rest_positions", &Model::deformableRestPositions)
        .def("rigid_step", &Model::rigidStep, "Build differentiable rigid state expressions for one timestep.",
             "positions"_a, "orientations"_a, "linear_velocity"_a, "angular_velocity"_a, "actions"_a, "dt"_a,
             py::kw_only(), "contact"_a = RigidContactSettings{}, "friction_scale"_a = py::none())
        .def("coupled_step", [](const Model& model, const std::vector<tensor::Expr>& state,
                               const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact,
                               const std::optional<tensor::Expr>& frictionScale, const std::optional<tensor::Expr>& elasticityScale) {
            if (state.size() != 6) throw py::value_error("coupled_step requires six state expressions");
            py::gil_scoped_release release;
            return model.coupledStep({state[0], state[1], state[2], state[3], state[4], state[5]}, actions, dt,
                                     contact, frictionScale, elasticityScale);
        }, "Build differentiable rigid and deformable state expressions for one timestep.",
             "state"_a, "actions"_a, "dt"_a, py::kw_only(), "contact"_a = RigidContactSettings{},
             "friction_scale"_a = py::none(), "elasticity_scale"_a = py::none())
        .def("joint_coordinates", &Model::jointCoordinates, "positions"_a, "orientations"_a)
        .def("add_kinematic", [](Model& model, Collider collider, const std::optional<Pose>& pose,
                                const std::optional<Vec3>& position, ContactMaterial contact) {
            return model.addKinematic(std::move(collider), initialPose(pose, position), contact);
        }, "collider"_a, py::kw_only(), "pose"_a = py::none(), "position"_a = py::none(), "contact"_a = ContactMaterial{})
        .def("add_shell", &Model::addShell, "rest_mesh"_a, "material"_a = ElasticMaterial{},
             "thickness"_a = 0.001f, "pose"_a = Pose{}, "contact"_a = ContactMaterial{})
        .def("add_solid", [](Model& model, const std::vector<Vec3>& vertices, const std::vector<Tetrahedron>& tetrahedra,
                            ElasticMaterial material, Pose pose, ContactMaterial contact) {
            return model.addSolid(vertices, tetrahedra, material, pose, contact);
        }, "vertices"_a, "tetrahedra"_a, "material"_a = ElasticMaterial{}, "pose"_a = Pose{}, "contact"_a = ContactMaterial{})
        .def("pin_vertices", [](Model& model, DeformableBody body, const std::vector<uint32_t>& vertices) {
            model.pinVertices(body, vertices);
        }, "body"_a, "vertices"_a)
        .def("attach_vertex", &Model::attachVertex, "body"_a, "vertex"_a, "rigid"_a, "local_point"_a)
        .def("elastic_energy", &Model::elasticEnergy, "Membrane or solid strain energy at the supplied positions.",
             "body"_a, "positions"_a, "young_modulus"_a, "poisson_ratio"_a)
        .def("compile", &Model::compile, "resources"_a.none(false), "solver"_a = AVBD{}, "batch_size"_a = 1,
             "cuda_shared"_a = false, py::keep_alive<0, 2>());
}

} // namespace hotfish::python
