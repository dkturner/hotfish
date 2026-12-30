// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include <hotfish/particles.hpp>

#include "bindings.hpp"

namespace hotfish::python {
namespace {
using namespace physics;
using namespace tensor;
using Exprs = std::vector<Expr>;
StateExpressions unpack(const Exprs& f) {
    if (f.size() != 4) throw py::value_error("expected rigid state");
    return {StateExpressions::Rigid{f[0], f[1], f[2], f[3]}, {}};
}

template <class P>
auto law(py::function fn) {
    return [fn](P p, Exprs vars) {
        auto result = fn(std::move(p), *py::tuple(py::cast(vars)));
        return py::isinstance<Expr>(result) ? result.template cast<Expr>() : Expr(result.template cast<float>());
    };
}

ParticleOptions options(py::object loads, float friction, float restitution, uint32_t steps, py::kwargs kwargs,
                        bool world = false) {
    ParticleOptions o;
    o.friction = friction;
    o.restitution = restitution;
    o.sweepSteps = steps;
    if (!loads.is_none())
        o.loads = ParticleLoads{loads.attr("particles").cast<Expr>(), loads.attr("forces").cast<Expr>(),
                                loads.attr("torques").cast<Expr>()};
    auto read = [&](const char* name, auto& field) {
        if (kwargs.contains(name)) field = kwargs.attr("pop")(name).cast<std::decay_t<decltype(field)>>();
    };
    if (world) {
        read("substeps", o.substeps);
        read("commands", o.step.commands);
        read("kinematic_targets", o.step.kinematicTargets);
    } else {
        read("actions", o.actions);
        read("contact", o.contact);
        read("friction_scale", o.frictionScale);
        read("elasticity_scale", o.elasticityScale);
    }
    if (kwargs.size()) throw py::type_error("unexpected particle step keyword");
    return o;
}

Views views(py::object graph, py::iterable fields) {
    Views result;
    for (auto f : fields) {
        py::detail::keep_alive_impl(graph, f);
        result.push_back(py::isinstance<Tensor>(f) ? f.cast<Tensor&>().view() : f.cast<TensorView>());
    }
    return result;
}
}  // namespace

void bindParticles(py::module_& m) {
    using namespace pybind11::literals;
    auto state = m.attr("RigidState"), loads = m.attr("ParticleLoads");
    using Policy = py::return_value_policy;
    py::class_<ParticlePairs>(m, "ParticlePairs", "Directed pairs with particle and neighbour axes.")
        .def(py::init<Expr, Expr, Expr, Expr, Expr>(), "i"_a, "j"_a, "delta"_a, "squared_distance"_a, "active"_a)
        .def_readonly("i", &ParticlePairs::i)
        .def_readonly("j", &ParticlePairs::j)
        .def_readonly("delta", &ParticlePairs::delta)
        .def_readonly("squared_distance", &ParticlePairs::squaredDistance)
        .def_readonly("active", &ParticlePairs::active)
        .def_property_readonly("distance", &ParticlePairs::distance)
        .def("relative", &ParticlePairs::relative, "values"_a);
    py::class_<ParticleIndex>(m, "_ParticleIndex")
        .def(py::init<ResourceGroup&, Tensor&, float, std::optional<float>, uint32_t>(), py::keep_alive<1, 2>(),
             py::keep_alive<1, 3>())
        .def_property_readonly(
            "positions", [](ParticleIndex& i) { return &i.positions; }, Policy::reference_internal)
        .def_readonly("radius", &ParticleIndex::radius)
        .def_readonly("query_radius", &ParticleIndex::queryRadius)
        .def_readonly("capacity", &ParticleIndex::capacity)
        .def_readonly("count", &ParticleIndex::count)
        .def_property_readonly(
            "reference", [](ParticleIndex& i) { return i.reference.get(); }, Policy::reference_internal)
        .def_property_readonly(
            "candidates", [](ParticleIndex& i) { return i.candidates.get(); }, Policy::reference_internal)
        .def("_refresh", [](ParticleIndex& i, StreamGraph& g) { i.query(g); }, py::keep_alive<2, 1>());
    py::class_<ParticleQuery>(m, "_ParticleQuery")
        .def(py::init<StreamGraph, ParticleIndex&>(), py::keep_alive<1, 3>())
        .def("read", &ParticleQuery::read)
        .def("_sum", [](ParticleQuery& q, py::object g, py::function fn, py::args fields) {
            auto t = py::cast(q.sum(law<ParticlePairs>(fn), views(g, fields)));
            py::detail::keep_alive_impl(g, t);
            return t;
        });
    py::class_<Particles>(m, "_Particles")
        .def(py::init<ResourceGroup&, std::vector<Vec3>, float, std::optional<std::vector<Vec3>>, float, bool>(),
             py::keep_alive<1, 2>())
        .def_property_readonly(
            "resources", [](Particles& p) { return &p.resources; }, Policy::reference_internal)
        .def_readonly("count", &Particles::count)
        .def_readonly("mass", &Particles::mass)
        .def_readonly("radius", &Particles::radius)
        .def_readonly("positions", &Particles::positions)
        .def_readonly("velocities", &Particles::velocities)
        .def("reset", &Particles::reset)
        .def(
            "integrate",
            [](Particles& p, StreamGraph& graph, Expr force, float dt,
               const std::optional<Particles::Project>& project) {
                p.integrate(graph, force, dt, project.value_or(Particles::Project{}));
            },
            "Semi-implicit Euler with optional projected positions and velocities.", "graph"_a, "force"_a, "dt"_a,
            py::kw_only(), "project"_a = py::none(), py::keep_alive<2, 1>());
    py::class_<ParticleRigidQuery>(m, "_ParticleRigidQuery")
        .def(
            py::init([](StreamGraph& g, Particles& p, Model& m, Exprs s, float threshold, uint32_t capacity, float dt) {
                return std::make_unique<ParticleRigidQuery>(g, p, m, unpack(s), threshold, capacity, dt);
            }),
            py::keep_alive<2, 1>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>())
        .def("read", &ParticleRigidQuery::read)
        .def_readonly("capacity", &ParticleRigidQuery::capacity)
        .def_readonly("threshold", &ParticleRigidQuery::threshold)
        .def_property_readonly(
            "state", [](ParticleRigidQuery& q) { return q.state.get(); }, Policy::reference_internal)
        .def_property_readonly(
            "indices", [](ParticleRigidQuery& q) { return q.indices.get(); }, Policy::reference_internal)
        .def_property_readonly(
            "counts", [](ParticleRigidQuery& q) { return q.counts.get(); }, Policy::reference_internal)
        .def_property_readonly(
            "bounds", [](ParticleRigidQuery& q) { return q.bounds.get(); }, Policy::reference_internal)
        .def_property_readonly(
            "overflow", [](ParticleRigidQuery& q) { return q.overflow.get(); }, Policy::reference_internal)
        .def("_sum", [](ParticleRigidQuery& q, py::object g, py::function fn,
                        py::args fields) { return q.sum(law<ParticleContacts>(fn), views(g, fields)); })
        .def("_couple", [loads](ParticleRigidQuery& q, py::object g, py::function fn, py::object out, py::args fields) {
            auto r = q.couple(law<ParticleContacts>(fn), views(g, fields), out.is_none() ? Views{} : views(g, out));
            return loads(r.particles, r.forces, r.torques);
        });
    py::class_<ParticleCoupling>(m, "ParticleCoupling", "A particle set and rigid model on a shared stream graph.")
        .def(py::init<Particles&, Model&, std::optional<AVBD>, bool>(), "particles"_a, "model"_a, py::kw_only(),
             "solver"_a = py::none(), "host_visible"_a = false, py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def_property_readonly(
            "particles", [](ParticleCoupling& c) { return &c.particles; }, Policy::reference_internal)
        .def_property_readonly(
            "model", [](ParticleCoupling& c) { return &c.model; }, Policy::reference_internal)
        .def_property_readonly(
            "world", [](ParticleCoupling& c) { return c.world.get(); }, Policy::reference_internal)
        .def_property_readonly(
            "rigid", [](ParticleCoupling& c) { return c.rigid.get(); }, Policy::reference_internal)
        .def("reset", &ParticleCoupling::reset)
        .def("contacts", &ParticleCoupling::contacts, "graph"_a, "threshold"_a = 0.f, py::keep_alive<2, 1>())
        .def(
            "state",
            [state](const ParticleCoupling& c, StreamGraph& g) {
                return state(*py::tuple(py::cast(c.state(g).fields())));
            },
            "graph"_a, py::keep_alive<2, 1>())
        .def(
            "step",
            [](ParticleCoupling& c, py::object g, Expr force, float dt, py::object loads, float f, float e,
               uint32_t steps, py::kwargs kw) {
                for (auto item : kw) py::detail::keep_alive_impl(g, item.second);
                c.step(g.cast<StreamGraph&>(), force, dt, options(loads, f, e, steps, kw, bool(c.world)));
            },
            "graph"_a, "force"_a, "dt"_a, py::kw_only(), "loads"_a = py::none(), "friction"_a = 0.f,
            "restitution"_a = 0.f, "sweep_steps"_a = 1, py::keep_alive<2, 1>());
    m.def(
        "particle_step",
        [state](Model& m, Exprs s, Expr x, Expr v, Expr force, float dt, float mass, float radius, py::object loads,
                py::object actions, float f, float e, uint32_t steps, py::kwargs kw) {
            auto o = options(loads, f, e, steps, kw);
            o.actions = actions.cast<std::optional<Expr>>();
            auto r = particleStep(m, unpack(s), x, v, force, dt, mass, radius, o);
            return py::make_tuple(r.positions, r.velocities, state(*py::tuple(py::cast(r.state.fields()))));
        },
        "Functional two-way particle and rigid update.", "model"_a, "state"_a, "x"_a, "v"_a, "force"_a, "dt"_a,
        py::kw_only(), "mass"_a, "radius"_a = 0.f, "loads"_a = py::none(), "actions"_a = py::none(), "friction"_a = 0.f,
        "restitution"_a = 0.f, "sweep_steps"_a = 1);
}
}  // namespace hotfish::python
