// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/physics.hpp>
#include <pybind11/stl.h>

namespace hotfish::python {
void bindVertex(py::module_&);
void bindRobot(py::module_&);
void bindParticles(py::module_&);
void bindSurface(py::module_&);
void bindSolid(py::module_&);
void bindFabric(py::module_&, py::class_<physics::Model>&, py::class_<physics::World>&);
namespace {

using namespace physics;

Pose initialPose(const std::optional<Pose>& pose, const std::optional<Vec3>& position) {
    if (pose && position)
        throw py::value_error("supply pose or position");
    return pose.value_or(Pose{position.value_or(Vec3{})});
}

// Use ordinary tuples so named state can go straight into tensor.compile and compile_rollout.
struct StateTypes {
    py::object rigid, deformable, coupled, binding;

    py::object pack(const StateExpressions& state) const {
        auto fields = py::tuple(py::cast(state.fields()));
        if (state.rigid) return (state.deformable ? coupled : rigid)(*fields);
        if (state.deformable) return deformable(*fields);
        throw py::value_error("state requires a nonempty model");
    }
};

StateExpressions unpackState(const std::vector<tensor::Expr>& fields) {
    StateExpressions result;
    if (fields.size() == 4 || fields.size() == 6)
        result.rigid = {fields[0], fields[1], fields[2], fields[3]};
    if (fields.size() == 6)
        result.deformable = {fields[4], fields[5]};
    if (fields.size() == 2)
        result.deformable = {fields[0], fields[1]};
    if (!result.rigid && !result.deformable)
        throw py::value_error("expected rigid, coupled or deformable state fields");
    return result;
}

} // namespace

void bindPhysics(py::module_& root) {
    using namespace physics;
    using namespace pybind11::literals;
    auto module = root.def_submodule("physics", "Coupled rigid and deformable simulation.");
    const auto namedTuple = py::module_::import("collections").attr("namedtuple");
    const auto declare = [&](const char* name, const char* fields) {
        auto cls = namedTuple(name, fields, "module"_a = "hotfish.physics");
        module.attr(name) = cls;
        return cls;
    };
    StateTypes states{
        declare("RigidState", "origin orientation linear_velocity angular_velocity"),
        declare("DeformableState", "deformable_position deformable_velocity"),
        declare("CoupledState", "origin orientation linear_velocity angular_velocity deformable_position deformable_velocity"),
        declare("StateBinding", "state inputs views")
    };
    const auto response = declare("ParticleResponse", "positions velocities forces torques");
    const auto loads = declare("ParticleLoads", "particles forces torques");
    py::class_<ParticleContacts>(module, "ParticleContacts", "One row of particle queries per rigid body.")
        .def_readonly("distance", &ParticleContacts::distance)
        .def_readonly("gap", &ParticleContacts::gap)
        .def_readonly("active", &ParticleContacts::active)
        .def_readonly("normal", &ParticleContacts::normal)
        .def_readonly("point", &ParticleContacts::point)
        .def_readonly("velocity", &ParticleContacts::velocity)
        .def_readonly("arm", &ParticleContacts::arm)
        .def_readonly("particle_indices", &ParticleContacts::particleIndices)
        .def("couple", [loads](const ParticleContacts& contacts, const tensor::Expr& force) {
            const auto result = contacts.couple(force);
            return loads(result.particles, result.forces, result.torques);
        }, "Reduce active forces on particles and opposite loads on rigid bodies.", "force"_a);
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
        .def(py::init<const geom::SignedDistanceField&, float, std::optional<float>>(),
             "field"_a, "margin"_a = 0.f, py::kw_only(), "sample_spacing"_a = py::none())
        .def_property_readonly("margin", &SDFCollider::margin)
        .def_property_readonly("sample_spacing", &SDFCollider::sampleSpacing)
        .def_property_readonly("sample_count", [](const SDFCollider& collider) {
            return collider.surfaceSamples().size();
        })
        .def("surface_samples", [](const SDFCollider& collider) {
            std::vector<Vec3> points;
            for (const auto& sample : collider.surfaceSamples()) points.push_back(sample.point);
            return points;
        }, "Return the rigid contact probes in collider-local coordinates.");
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
    py::enum_<ElasticLaw>(module, "ElasticLaw")
        .value("STVK", ElasticLaw::StVK)
        .value("STABLE_NEO_HOOKEAN", ElasticLaw::StableNeoHookean);
    py::class_<ElasticMaterial>(module, "ElasticMaterial", "Isotropic elastic material for shells and solids.")
        .def(py::init<float, float, float, ElasticLaw, float>(), py::kw_only(),
             "density"_a = ElasticMaterial{}.density, "young_modulus"_a = ElasticMaterial{}.youngModulus,
             "poisson_ratio"_a = ElasticMaterial{}.poissonRatio, "law"_a = ElasticLaw::StVK, "damping"_a = 0.f)
        .def_readonly("law", &ElasticMaterial::law)
        .def_readonly("damping", &ElasticMaterial::damping)
        .def_readonly("density", &ElasticMaterial::density)
        .def_readonly("young_modulus", &ElasticMaterial::youngModulus)
        .def_readonly("poisson_ratio", &ElasticMaterial::poissonRatio);
    module.def("elastic_energy_density", &elasticEnergyDensity,
               "St. Venant–Kirchhoff energy density from packed Green strain.",
               "strain"_a, "young_modulus"_a, "poisson_ratio"_a, "plane_stress"_a = false);
    py::class_<AVBD>(module, "AVBD", "Augmented vertex block descent solver settings.")
        .def(py::init<uint32_t, uint32_t, bool, bool, bool, float, bool, bool, uint32_t>(),
             "iterations"_a = AVBD{}.iterations, py::kw_only(), "contact_capacity"_a = AVBD{}.contactCapacity,
             "broad_phase"_a = AVBD{}.broadPhase, "continuous"_a = false, "warm_start"_a = false,
             "soft_contact_distance"_a = 0.f, "self_contact"_a = false, "multi_workgroup"_a = false,
             "fabric_linear_iterations"_a = AVBD{}.fabricLinearIterations)
        .def_readonly("fabric_linear_iterations", &AVBD::fabricLinearIterations)
        .def_readonly("soft_contact_distance", &AVBD::softContactDistance)
        .def_readonly("self_contact", &AVBD::selfContact)
        .def_readonly("multi_workgroup", &AVBD::multiWorkgroup)
        .def_readonly("continuous", &AVBD::continuous)
        .def_readonly("warm_start", &AVBD::warmStart)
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
    py::class_<ContactPoint>(module, "ContactPoint", "One contact with a world-space surface point on each body.")
        .def_readonly("body_a", &ContactPoint::bodyA)
        .def_readonly("body_b", &ContactPoint::bodyB)
        .def_readonly("point_a", &ContactPoint::pointA)
        .def_readonly("point_b", &ContactPoint::pointB)
        .def_readonly("impact_fraction", &ContactPoint::impactFraction);
    py::class_<CollisionStatus>(module, "CollisionStatus")
        .def_readonly("rolled_back", &CollisionStatus::rolledBack)
        .def_readonly("overflowing_instances", &CollisionStatus::overflowingInstances);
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
    py::class_<AttachmentSettings>(module, "AttachmentSettings", "Point attachment spring response in differentiable rollouts.")
        .def(py::init<float, float>(), py::kw_only(), "stiffness"_a = AttachmentSettings{}.stiffness,
             "damping"_a = AttachmentSettings{}.damping)
        .def_readonly("stiffness", &AttachmentSettings::stiffness)
        .def_readonly("damping", &AttachmentSettings::damping);
    py::class_<RigidContactSettings>(module, "RigidContactSettings", "Differentiable rigid penalty contact and friction.")
        .def(py::init<float, float, float, float>(), py::kw_only(),
             "stiffness"_a = RigidContactSettings{}.stiffness, "damping"_a = RigidContactSettings{}.damping,
             "slip_speed"_a = RigidContactSettings{}.slipSpeed, "normal_smoothing"_a = RigidContactSettings{}.normalSmoothing)
        .def_readonly("stiffness", &RigidContactSettings::stiffness)
        .def_readonly("damping", &RigidContactSettings::damping)
        .def_readonly("slip_speed", &RigidContactSettings::slipSpeed)
        .def_readonly("normal_smoothing", &RigidContactSettings::normalSmoothing);

    py::class_<KinematicTargets>(module, "KinematicTargets", "Batched prescribed poses and velocities in world.kinematic_bodies order.")
        .def(py::init<tensor::TensorView, tensor::TensorView>(), "poses"_a, "velocities"_a,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def_readonly("poses", &KinematicTargets::poses)
        .def_readonly("velocities", &KinematicTargets::velocities);

    auto worldType = py::class_<World>(module, "World", "Batched Vulkan physics state and solver.");
    worldType
        .def("step", [](World& world, float dt, uint32_t substeps, const std::optional<tensor::TensorView>& commands,
                        const std::optional<KinematicTargets>& targets, const std::optional<tensor::TensorView>& loads) {
            world.stepWithInputs(dt, substeps, StepInputs{commands, targets, loads});
        }, "dt"_a, "substeps"_a = 1, "commands"_a = py::none(), py::kw_only(),
           "kinematic_targets"_a = py::none(), "loads"_a = py::none(),
           py::call_guard<py::gil_scoped_release>())
        .def("collision_status", &World::collisionStatus, "Read the last completed batch's rollback and overflow flags.")
        .def("retry_overflow", [](World& world, float dt, uint32_t substeps,
                                  const std::optional<tensor::TensorView>& commands,
                                  const std::optional<KinematicTargets>& targets, const std::optional<tensor::TensorView>& loads) {
            return world.retryOverflow(dt, substeps, StepInputs{commands, targets, loads});
        }, "Retry a rolled-back step with its original inputs. Return false without advancing otherwise.",
           "dt"_a, "substeps"_a = 1, "commands"_a = py::none(), py::kw_only(),
           "kinematic_targets"_a = py::none(), "loads"_a = py::none(), py::call_guard<py::gil_scoped_release>())
        .def("submit", [](World& world, float dt, uint32_t substeps, const std::optional<tensor::TensorView>& commands,
                          const std::optional<KinematicTargets>& targets, const std::optional<tensor::TensorView>& loads) {
            return world.submitWithInputs(dt, substeps, StepInputs{commands, targets, loads});
        }, "dt"_a, "substeps"_a = 1, "commands"_a = py::none(), py::kw_only(),
           "kinematic_targets"_a = py::none(), "loads"_a = py::none(),
           py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("record", [](World& world, PythonDrawContext& frame, float dt, uint32_t substeps,
                          const std::optional<tensor::TensorView>& commands, const std::optional<KinematicTargets>& targets,
                          const std::optional<tensor::TensorView>& loads) {
            world.recordWithInputs(frame.get(), dt, substeps, StepInputs{commands, targets, loads});
        }, "frame"_a, "dt"_a, "substeps"_a = 1, "commands"_a = py::none(), py::kw_only(),
           "kinematic_targets"_a = py::none(), "loads"_a = py::none())
        .def("graph_state", [states](const World& world, tensor::StreamGraph& graph) {
            return states.pack(world.graphState(graph));
        }, "Bind the live world in a stream graph.", "graph"_a, py::keep_alive<2, 1>())
        .def("append_step", [](World& world, tensor::Sequence& sequence, float dt, uint32_t substeps,
                               const std::optional<tensor::TensorView>& commands,
                               const std::optional<KinematicTargets>& targets,
                               const std::optional<tensor::TensorView>& loads) {
            world.appendStep(sequence, dt, substeps, StepInputs{commands, targets, loads});
        }, "Append a forward step, reserving maximum contact capacity.",
           "sequence"_a, "dt"_a, "substeps"_a = 1, py::kw_only(), "commands"_a = py::none(),
           "kinematic_targets"_a = py::none(), "loads"_a = py::none(),
           py::keep_alive<2, 1>(), py::keep_alive<2, 5>(), py::keep_alive<2, 6>(), py::keep_alive<2, 7>())
        .def_property_readonly("kinematic_bodies", [](const World& world) {
            const auto bodies = world.kinematicBodies();
            return std::vector<RigidBody>(bodies.begin(), bodies.end());
        })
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
        .def("set_vertex_velocities", [](World& world, DeformableBody body,
                                         const std::vector<Vec3>& velocities, uint32_t instance) {
            world.setVertexVelocities(body, velocities, instance);
        }, HF_DOC(hotfish::physics::World::setVertexVelocities), "body"_a, "velocities"_a, "instance"_a = 0)
        .def("set_elasticity", &World::setElasticity, "body"_a, "young_modulus"_a, "poisson_ratio"_a, "instance"_a = 0)
        .def("set_motor_commands", [](World& world, const std::vector<float>& commands, uint32_t instance) {
            world.setMotorCommands(commands, instance);
        }, "commands"_a, "instance"_a = 0)
        .def("joint_state", &World::jointState, "joint"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("positions", &World::positions, "body"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("pose", &World::pose, "body"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("rigid_velocity", &World::rigidVelocity, "body"_a, "instance"_a = 0, py::keep_alive<0, 1>())
        .def("bind_state", [states](py::object owner, std::string_view prefix) {
            auto binding = owner.cast<const World&>().bindState(prefix);
            py::tuple views(binding.views.size());
            for (size_t i = 0; i < binding.views.size(); ++i) {
                auto view = py::cast(std::move(binding.views[i]));
                py::detail::keep_alive_impl(view, owner);
                views[i] = std::move(view);
            }
            return states.binding(states.pack(binding.state), py::tuple(py::cast(binding.inputs)), views);
        }, "Bind named, entity-major expressions to live world buffers for a tensor program.", "name_prefix"_a = "")
        .def_property_readonly("position_tensor", &World::positionTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("pose_tensor", &World::poseTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("joint_tensor", &World::jointTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("contact_force_tensor", &World::contactForceTensor, py::return_value_policy::reference_internal)
        .def("contact_report", &World::contactReport, HF_DOC(hotfish::physics::World::contactReport),
             "instance"_a = 0, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("collision_stats_tensor", &World::collisionStatsTensor, py::return_value_policy::reference_internal)
        .def_property_readonly("solver_stats_tensor", &World::solverStatsTensor, py::return_value_policy::reference_internal,
                               HF_DOC(hotfish::physics::World::solverStatsTensor))
        .def_property_readonly("contact_capacity", &World::contactCapacity)
        .def("reserve_contacts", &World::reserveContacts, "capacity"_a, py::call_guard<py::gil_scoped_release>())
        .def("reserve_max_contacts", &World::reserveMaxContacts, HF_DOC(hotfish::physics::World::reserveMaxContacts),
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("batch_size", &World::batchSize);

    auto modelType = py::class_<Model>(module, "Model", "Declare rigid colliders, deformable rest meshes, and attachments.");
    modelType
        .def(py::init<Vec3>(), "gravity"_a = Vec3{0, 0, -9.81f})
        .def("append_rigid_assembly", &Model::appendRigidAssembly, "assembly"_a,
             "Append a separate rigid-only model and return its body, joint and motor index offsets.")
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
        .def("state_inputs", [states](const Model& model, uint32_t batch, std::string_view prefix) {
            return states.pack(model.stateInputs(batch, prefix));
        }, "Declare named functional state inputs with model-derived shapes.", "batch_size"_a = 1, py::kw_only(), "name_prefix"_a = "")
        .def("initial_state", [states](const Model& model, uint32_t batch) {
            return states.pack(model.initialState(batch));
        }, "Named constant expressions for rest positions, orientations and zero velocities.", "batch_size"_a = 1)
        .def("resolve_particles", [response](const Model& model, const std::vector<tensor::Expr>& state,
                                     const tensor::Expr& x, const tensor::Expr& v, float dt, float mass,
                                     float radius, float friction, float restitution, uint32_t steps) {
            const auto r = model.resolveParticles(unpackState(state), x, v, dt, mass, radius, friction, restitution, steps);
            return response(r.positions, r.velocities, r.forces, r.torques);
        }, "Project proposed particle states and return rigid reaction forces and torques.",
           "state"_a, "positions"_a, "velocities"_a, "dt"_a, py::kw_only(), "mass"_a,
           "radius"_a = 0.f, "friction"_a = 0.f, "restitution"_a = 0.f, "sweep_steps"_a = 1)
        .def("particle_bounds", &Model::particleBounds)
        .def("indexed_particle_contacts", [](const Model& model, const std::vector<tensor::Expr>& state,
                  const tensor::Expr& positions, const tensor::Expr& indices, float threshold, float radius) {
            return model.indexedParticleContacts(unpackState(state), positions, indices, threshold, radius);
        }, "state"_a, "positions"_a, "indices"_a, "threshold"_a = 0.f, py::kw_only(), "radius"_a = 0.f)
        .def("particle_contacts", [](const Model& model, const std::vector<tensor::Expr>& state,
                                     const tensor::Expr& positions, float threshold, float radius) {
            return model.particleContacts(unpackState(state), positions, threshold, radius);
        }, "Query particle centres against each rigid collider in model order.",
           "state"_a, "positions"_a, "threshold"_a = 0.f, py::kw_only(), "radius"_a = 0.f)
        .def(
            "fabric_step",
            [states](const Model& model, const std::vector<tensor::Expr>& fields, float dt, uint32_t iterations,
                     std::optional<tensor::Expr> material, std::optional<tensor::Expr> weights,
                     std::optional<tensor::Expr> targets, std::optional<tensor::Expr> acceleration,
                     std::optional<tensor::Expr> correction, std::optional<tensor::Expr> impulse,
                     uint32_t linearIterations) {
                if (fields.size() != 2) throw py::value_error("expected a deformable state");
                StateExpressions next;
                next.deformable =
                    model.fabricStep({fields[0], fields[1]}, dt, iterations,
                                     {material, weights, targets, acceleration, correction, impulse, linearIterations});
                return states.pack(next);
            },
            "Build a differentiable spline substep. Material columns are warp, weft, shear, bending, damping, "
            "coupling, optionally followed by bending damping, warp/weft bending, twist and warp/weft compression.",
            "state"_a, "dt"_a, py::kw_only(), "iterations"_a = 1, "material"_a = py::none(), "weights"_a = py::none(),
            "targets"_a = py::none(), "acceleration"_a = py::none(), "position_correction"_a = py::none(),
            "velocity_impulse"_a = py::none(), "linear_iterations"_a = FabricInputs{}.linearIterations)
        .def("step_state", [states](const Model& model, const std::vector<tensor::Expr>& fields,
                                   const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact,
                                   const std::optional<tensor::Expr>& friction, const std::optional<tensor::Expr>& elasticity,
                                   const std::optional<tensor::Expr>& forces, const std::optional<tensor::Expr>& torques) {
            return states.pack(model.stepState(unpackState(fields), actions, dt, contact, friction, elasticity, forces, torques));
        }, "Build a functional step returning named fields.", "state"_a, "actions"_a, "dt"_a, py::kw_only(),
           "contact"_a = RigidContactSettings{}, "friction_scale"_a = py::none(), "elasticity_scale"_a = py::none(),
           "forces"_a = py::none(), "torques"_a = py::none())
        .def("rigid_step", &Model::rigidStep, "Build differentiable rigid state expressions for one timestep.",
             "positions"_a, "orientations"_a, "linear_velocity"_a, "angular_velocity"_a, "actions"_a, "dt"_a,
             py::kw_only(), "contact"_a = RigidContactSettings{}, "friction_scale"_a = py::none(),
             "forces"_a = py::none(), "torques"_a = py::none())
        .def("coupled_step", [](const Model& model, const std::vector<tensor::Expr>& state,
                               const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact,
                               const std::optional<tensor::Expr>& frictionScale, const std::optional<tensor::Expr>& elasticityScale,
                               const std::optional<tensor::Expr>& forces, const std::optional<tensor::Expr>& torques) {
            if (state.size() != 6) throw py::value_error("coupled_step requires six state expressions");
            py::gil_scoped_release release;
            return model.coupledStep({state[0], state[1], state[2], state[3], state[4], state[5]}, actions, dt,
                                     contact, frictionScale, elasticityScale, forces, torques);
        }, "Build differentiable rigid and deformable state expressions for one timestep.",
             "state"_a, "actions"_a, "dt"_a, py::kw_only(), "contact"_a = RigidContactSettings{},
             "friction_scale"_a = py::none(), "elasticity_scale"_a = py::none(),
             "forces"_a = py::none(), "torques"_a = py::none())
        .def("joint_coordinates", &Model::jointCoordinates, "positions"_a, "orientations"_a)
        .def("add_kinematic", [](Model& model, Collider collider, const std::optional<Pose>& pose,
                                const std::optional<Vec3>& position, ContactMaterial contact) {
            return model.addKinematic(std::move(collider), initialPose(pose, position), contact);
        }, "collider"_a, py::kw_only(), "pose"_a = py::none(), "position"_a = py::none(), "contact"_a = ContactMaterial{})
        .def("add_shell", py::overload_cast<const geom::TriangleMesh&, ElasticMaterial, float, Pose, ContactMaterial>(&Model::addShell), "rest_mesh"_a, "material"_a = ElasticMaterial{},
             "thickness"_a = 0.001f, "pose"_a = Pose{}, "contact"_a = ContactMaterial{})
        .def("add_solid", [](Model& model, const std::vector<Vec3>& vertices, const std::vector<Tetrahedron>& tetrahedra,
                            ElasticMaterial material, Pose pose, ContactMaterial contact) {
            return model.addSolid(vertices, tetrahedra, material, pose, contact);
        }, "vertices"_a, "tetrahedra"_a, "material"_a = ElasticMaterial{}, "pose"_a = Pose{}, "contact"_a = ContactMaterial{})
        .def("pin_vertices", [](Model& model, DeformableBody body, const std::vector<uint32_t>& vertices) {
            model.pinVertices(body, vertices);
        }, "body"_a, "vertices"_a)
        .def("attach_vertex", &Model::attachVertexWithSettings,
             "body"_a, "vertex"_a, "rigid"_a, "local_point"_a, py::kw_only(), "settings"_a = AttachmentSettings{})
        .def("elastic_energy", &Model::elasticEnergy, "Membrane or solid strain energy at the supplied positions.",
             "body"_a, "positions"_a, "young_modulus"_a, "poisson_ratio"_a)
        .def("compile", [](const Model& model, ResourceGroup& resources, AVBD solver, uint32_t batchSize,
                           bool cudaShared, bool contactReport) {
            if (contactReport) return model.compileWithContactReport(resources, solver, batchSize, cudaShared);
            return model.compile(resources, solver, batchSize, cudaShared);
        }, "resources"_a.none(false), "solver"_a = AVBD{}, "batch_size"_a = 1,
             "cuda_shared"_a = false, py::kw_only(), "contact_report"_a = false, py::keep_alive<0, 2>());
    bindSolid(module);
    bindParticles(module);
    bindRobot(module);
    bindVertex(module);
    bindSurface(module);
    bindFabric(module, modelType, worldType);
}

} // namespace hotfish::python
