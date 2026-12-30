// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <set>
#include <stdexcept>

#include "physics_fabric.hpp"
#include "tensor_stream.hpp"

extern "C" {
extern uint8_t element_schedule_glsl_data[], quaternion_glsl_data[];
extern unsigned element_schedule_glsl_size, quaternion_glsl_size;
}

namespace hotfish::physics::detail {
using namespace tensor;
using List = std::vector<Expr>;
using V = std::array<Expr, 3>;
using M = std::array<Expr, 6>;

Energy::Energy(const FabricLaw& law, FabricTangent t) : tangent(t) {
    for (auto name : {"warp", "weft", "shear", "kuu", "kuv", "kvv", "E1", "E2", "G", "B", "tau", "C"})
        inputs.push_back(parameter(name));
    auto& x = inputs;
    FabricStrain s{1, x[0], x[1], x[2], x[3], x[4], x[5]};
    FabricCoefficients m{x[6], x[7], x[8], x[9], x[10], x[11]};
    density = law ? law(s, m) : s.energy(m.warp, m.weft, m.shear, m.bending, m.coupling);
    // Reject captured tensor inputs and non-pointwise expressions at declaration.
    mapElements(inputs, std::array{density}, inputs);
}

Expr Energy::evaluate(const FabricStrain& s, const FabricMaterial& m) const {
    List args{s.warp,
              s.weft,
              s.shear,
              s.kuu,
              s.kuv,
              s.kvv,
              m.warpStiffness,
              m.weftStiffness,
              m.shearStiffness,
              m.bendingStiffness,
              m.damping,
              m.coupling};
    return sum(s.area * mapElements(inputs, std::array{density}, args).front(), 0);
}

namespace {
V operator+(V a, V b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V operator-(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V operator*(Expr a, V b) { return {a * b[0], a * b[1], a * b[2]}; }
Expr dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V cross(V a, V b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

// Use a diagonal shift only when a non-convex law or geometric stiffness
// violates Sylvester's criterion. The shifted matrix is strictly dominant.
V solve(M H, V r) {
    auto [a, b, c, d, e, f] = H;
    auto aa = d * f - e * e, ab = c * e - b * f, ac = b * e - c * d;
    auto positive = greater(a, 0) * greater(a * d - b * b, 0) * greater(a * aa + b * ab + c * ac, 1e-14f);
    auto shift =
        where(positive, 0,
              maximum(1e-5f, 1e-4f + maximum(abs(b) + abs(c) - a, maximum(abs(b) + abs(e) - d, abs(c) + abs(e) - f))));
    a = a + shift;
    d = d + shift;
    f = f + shift;
    aa = d * f - e * e;
    ab = c * e - b * f;
    ac = b * e - c * d;
    auto bb = a * f - c * c, bc = b * c - a * e, cc = a * d - b * b;
    auto inv = 1.f / maximum(a * aa + b * ab + c * ac, 1e-20f);
    return inv * V{dot({aa, ab, ac}, r), dot({ab, bb, bc}, r), dot({ac, bc, cc}, r)};
}

// One scalar DAG can run on tensor batches or be inlined at an indexed
// gather. Stores are emitted only after all input expressions are evaluated.
struct Kernel {
    List inputs, outputs;
    std::vector<std::string> sources, destinations;
    Expr in(std::string source) {
        sources.push_back(source);
        inputs.push_back(parameter("a" + std::to_string(inputs.size())));
        return inputs.back();
    }
    V vec(std::string source) { return {in(source + ".x"), in(source + ".y"), in(source + ".z")}; }
    M mat(std::string source) {
        return {in(source + "[0][0]"), in(source + "[0][1]"), in(source + "[0][2]"),
                in(source + "[1][1]"), in(source + "[1][2]"), in(source + "[2][2]")};
    }
    void out(std::string name, Expr x) {
        outputs.push_back(x);
        destinations.push_back(name);
    }
    void out(std::string name, V x) {
        for (int i = 0; i < 3; ++i) out(name + "[" + std::to_string(i) + "]", x[i]);
    }
    std::string code() const { return ElementEmitter::emit(inputs, sources, outputs, destinations); }
};

Kernel element(const Energy& law) {
    Kernel k;
    auto U = k.vec("U"), Vv = k.vec("V"), A = k.vec("A"), B = k.vec("B"), C = k.vec("C");
    auto du = k.vec("dU"), dv = k.vec("dV");
    auto w = k.vec("w");
    V dd{w[2], k.in("secondWeights.x"), k.in("secondWeights.y")};
    auto rest = k.vec("ref.yzw");
    auto scale = k.in("ref.x") * k.in("im");
    auto h = k.in("h");
    auto mod = k.vec("k");
    auto bending = k.in("k.w"), damping = k.in("material.x"), coupling = k.in("material.y");
    auto beta = damping / h;
    // A virtual displacement of the incident control only. Strain and the
    // shape operator both depend on its displacement, including d(normal).
    V dx{parameter("dx"), parameter("dy"), parameter("dz")};
    auto u = U + w[0] * dx, v = Vv + w[1] * dx;
    auto normal = cross(u, v);
    auto jac2 = dot(normal, normal);
    auto n = (1.f / sqrt(maximum(jac2, 1e-16f))) * normal;
    auto valid = greater(jac2, 1e-16f);
    List strain{.5f * (dot(u, u) - 1.f), .5f * (dot(v, v) - 1.f), dot(u, v)};
    int j = 0;
    for (auto z : {A, B, C}) {
        strain.push_back(valid * (dot(n, z + dd[j] * dx) - rest[j]));
        ++j;
    }
    // Linearise kinematics for Gauss-Newton. The exact option retains
    // geometric stiffness. Viscous strain uses the current strain rate.
    V rate{dot(U, du), dot(Vv, dv), dot(U, dv) + dot(Vv, du)};
    List values;
    StreamInputIndex displacements(dx);
    auto atZero = [&](std::span<const Expr> outputs) {
        return displacements.substitute(outputs, [](size_t) { return Expr(0); });
    };
    for (int i = 0; i < 6; ++i) {
        auto s = strain[i];
        if (law.tangent == FabricTangent::GaussNewton) {
            auto atRest = atZero(std::array{s})[0];
            auto J = vjp(std::array{s}, dx, std::array{Expr(1)});
            auto grad = atZero(J);
            auto linear = dot({grad[0], grad[1], grad[2]}, dx);
            s = atRest + linear;
        }
        if (i < 3) s = s + beta * rate[i];
        values.push_back(s);
    }
    values.insert(values.end(), {mod[0], mod[1], mod[2], bending, damping, coupling});
    auto energy = mapElements(law.inputs, std::array{law.density}, values)[0];
    auto d = elementDerivatives(energy, dx);
    auto g = atZero(d.gradient), H = atZero(d.hessian);
    // Damping multiplies only the membrane tangent. Compute its contribution
    // from the same law with curvatures held fixed.
    for (int i = 3; i < 6; ++i) values[i] = atZero(std::array{values[i]})[0];
    auto membrane = mapElements(law.inputs, std::array{law.density}, values)[0];
    auto viscous = atZero(elementDerivatives(membrane, dx).hessian);
    auto a = scale * h * h;
    for (int i = 0; i < 3; ++i) k.out("dg[" + std::to_string(i) + "]", a * g[i]);
    int l = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j, ++l)
            k.out("dH[" + std::to_string(i) + "][" + std::to_string(j) + "]", a * (H[l] + beta * viscous[l]));
    k.outputs = ElementEmitter::optimize(k.outputs);
    return k;
}

// Tensor elements for interpolation, mass-weighted contact transfer and XPBD
// constraints. Indirect incidence and row ordering are handled by the schedule.
Kernel interpolation() {
    Kernel k;
    auto w = k.in("uintBitsToFloat(w.y)");
    auto p = k.vec("point(w.x)"), v = k.vec("state[base+3*w.x+2]");
    k.out("dp", w * p);
    k.out("dv", w * v);
    return k;
}

Kernel contactTransfer() {
    Kernel k;
    auto a = k.in("model[2*i].w") * k.in("uintBitsToFloat(w.y)");
    auto y = k.vec("state[base+stride-total+w.x]"), predicted = k.vec("state[p+1]");
    auto velocity = k.vec("state[p+2]"), old = k.vec("state[p]");
    auto h = k.in("h");
    k.out("dp", a * (y - predicted));
    k.out("dv", a * (velocity - (1.f / h) * (y - old)));
    return k;
}

std::pair<Expr, Expr> compliance(Expr w, Expr stiffness, Expr damping, Expr h) {
    auto alpha = (1.f - w) / maximum(w * stiffness * h * h, 1e-30f);
    return {alpha, where(equal(w, 1), 0, damping / h)};
}

Kernel pinParameters() {
    Kernel k;
    auto w = k.in("w"), stiffness = k.in("params.x"), damping = k.in("params.y"), h = k.in("h");
    auto [alpha, gamma] = compliance(w, stiffness, damping, h);
    k.out("alpha", alpha);
    k.out("gamma", gamma);
    return k;
}

Expr impulse(Expr error, Expr delta, Expr lambda, Expr alpha, Expr gamma, Expr mobility) {
    return -(error + gamma * delta + alpha * lambda) / maximum((1.f + gamma) * mobility + alpha, 1e-30f);
}

Kernel constraint(bool rigid) {
    Kernel k;
    auto e = k.vec("error"), delta = k.vec("delta"), lambda = k.vec("lambda");
    auto a = k.in("alpha"), g = k.in("gamma"), m = k.in("mobility");
    if (!rigid) {
        for (int i = 0; i < 3; ++i)
            k.out("impulse[" + std::to_string(i) + "]", impulse(e[i], delta[i], lambda[i], a, g, m));
    } else {
        auto H = k.mat("rotational");
        for (int i : {0, 3, 5}) H[i] = H[i] + m + a / (1.f + g);
        k.out("impulse", solve(H, (-1.f / (1.f + g)) * (e + g * delta + a * lambda)));
    }
    return k;
}

Kernel dihedral() {
    Kernel k;
    auto u = k.vec("D[0]"), v = k.vec("D[1]"), edge = k.vec("D[2]");
    auto rest = k.in("angle");
    auto t = (1.f / sqrt(maximum(dot(edge, edge), 1e-20f))) * edge;
    auto a = u - dot(t, u) * t, b = v - dot(t, v) * t;
    auto angle = atan2(dot(t, cross(b, a)), -dot(a, b)) - rest;
    auto valid = greater(dot(a, a), 1e-12f) * greater(dot(b, b), 1e-12f) * greater(dot(edge, edge), 1e-12f);
    k.out("error", atan2(sin(angle), cos(angle)));
    k.out("valid", valid);
    // Normalize the dot pair to keep atan2 derivatives accurate for short edges.
    auto inv = 1.f / sqrt(maximum(dot(a, a) * dot(b, b), 1e-30f));
    auto theta = atan2(inv * dot(t, cross(b, a)), -inv * dot(a, b));
    auto jac = vjp(std::array{theta}, std::span(k.inputs).first(9), std::array{Expr(1)});
    for (int i = 0; i < 9; ++i) k.out("J[" + std::to_string(i / 3) + "][" + std::to_string(i % 3) + "]", jac[i]);
    return k;
}

Kernel foldImpulse() {
    Kernel k;
    auto e = k.in("error"), a = k.in("compliance"), lambda = k.in("lambda"), den = k.in("denom");
    k.out("step", -(e + a * lambda) / den);
    return k;
}

Kernel blockSolve() {
    Kernel k;
    auto H = k.mat("hessian[0]");
    for (int i : {0, 3, 5}) H[i] = H[i] + 1;
    auto x = k.vec("x"), target = k.vec("target"), g = k.vec("gradient[0]");
    k.out("change", solve(H, target - x - g));
    return k;
}
}  // namespace

namespace {
using Ids = std::vector<uint32_t>;
using Floats = std::vector<float>;

void columns(List& args, Expr values) {
    auto axis = values.shape().size() - 1;
    for (uint32_t i = 0; i < values.shape()[axis]; ++i) args.push_back(select(values, axis, i));
}

struct Support {
    struct Color {
        Ids ids;
        Floats weights;
    };
    Kernel kernel;
    uint32_t first, points, width;
    Ids indices;
    Floats weights, rest;
    std::vector<Color> colors;
    List coefficients;
    bool hasField;
    Support(const Panel& p, uint32_t offset, const std::optional<Expr>& field, bool panelLocal = false)
        : kernel(element(p.energy)),
          first(panelLocal ? 0 : p.first),
          points(p.quadrature.size()),
          width(p.quadrature.front().basis.size()),
          colors(panelLocal ? 0 : width),
          hasField(field.has_value()) {
        auto degree = p.surface.degree();
        for (const auto& q : p.quadrature) {
            rest.insert(rest.end(), q.curvature.begin(), q.curvature.end());
            rest.push_back(q.area);
            for (auto w : q.basis) {
                indices.push_back(w.index + first);
                auto nu = p.surface.shape()[0];
                auto c = (w.index % nu) % (degree[0] + 1) + (degree[0] + 1) * ((w.index / nu) % (degree[1] + 1));
                auto components = {w.du, w.dv, w.duu, w.duv, w.dvv};
                weights.insert(weights.end(), components);
                if (panelLocal) continue;
                colors[c].ids.push_back(w.index + first);
                colors[c].weights.insert(colors[c].weights.end(), components);
            }
        }
        if (field) {
            auto m = *field;
            if (m.shape().size() > 1) {
                Ids rows(points);
                for (uint32_t i = 0; i < points; ++i) rows[i] = offset + i;
                m = gather(m, constant({points}, rows));
                if (m.shape().size() == 2) m = unsqueeze(m, 1);
            }
            columns(coefficients, m);
        } else {
            auto m = p.fabric;
            coefficients = {m.warpStiffness,    m.weftStiffness, m.shearStiffness,
                            m.bendingStiffness, m.damping,       m.coupling};
        }
    }

    Expr sweep(Expr x, Expr old, Expr target, Expr massInv, Expr free, float dt) const {
        auto ids = constant({points, width}, indices);
        auto basis = constant({points, width, 5}, weights);
        auto ref = constant({points, 1, 4}, rest);
        auto n = x.shape()[0];
        auto block = blockSolve();
        for (const auto& color : colors) {
            // Bound reverse-mode fan-in on devices with small descriptor sets.
            target = materialize(target);
            old = materialize(old);
            // Each quadrature point has precisely one incident control of this color.
            auto control = constant({points}, color.ids);
            auto row = constant({points, 1, 5}, color.weights);
            auto values = materialize(gather(x, ids));
            auto motion = materialize(values - gather(old, ids));
            List args;
            for (uint32_t i = 0; i < 7; ++i) {
                auto w = reshape(select(basis, 2, i % 5), {points, width, 1, 1});
                columns(args, materialize(sum(w * (i < 5 ? values : motion), 1)));
            }
            columns(args, row);
            columns(args, ref);
            args.push_back(gather(massInv, control));
            args.push_back(dt);
            // Store the broadcast field per color. Its adjoint then reduces a
            // compact (points,batch,6) array instead of inlining every color's
            // entire block graph into a single parameter-gradient dispatch.
            if (hasField) {
                auto field = stack(coefficients) + full({points, x.shape()[1], 6}, 0);
                columns(args, materialize(field));
            } else
                args.insert(args.end(), coefficients.begin(), coefficients.end());
            auto terms = mapElements(kernel.inputs, kernel.outputs, args);
            auto blocks = materialize(scatter_sum(control, materialize(stack(terms)), n));
            List solveArgs;
            for (int i = 3; i < 9; ++i) solveArgs.push_back(select(blocks, 2, i));
            columns(solveArgs, x);
            columns(solveArgs, target);
            for (int i = 0; i < 3; ++i) solveArgs.push_back(select(blocks, 2, i));
            auto dx = stack(mapElements(block.inputs, block.outputs, solveArgs));
            Floats active(n);
            for (auto i : color.ids) active[i] = 1;
            x = materialize(x + dx * unsqueeze(free * constant({n, 1}, active), 2));
        }
        return x;
    }
};

// Direct anchors in an edge or a painted field are independent unless
// the caller repeated an index. Gather the entire field in one operation.
struct PinBatch {
    Expr ids, weight, target, alpha, gamma, lambda;
    PinBatch(std::span<const Anchor> rows, uint32_t first, const FabricInputs& fields, float dt, uint32_t batch)
        : ids(0), weight(0), target(0), alpha(0), gamma(0), lambda(0) {
        uint32_t n = rows.size();
        Ids vertices, indices;
        Floats weights, targets, k, d;
        for (auto& row : rows) {
            vertices.push_back(row.controls.begin()->first);
            indices.push_back(first++);
            weights.push_back(row.pin.weight);
            targets.insert(targets.end(), row.target.begin(), row.target.end());
            k.push_back(row.pin.stiffness);
            d.push_back(row.pin.damping);
        }
        ids = constant({n}, vertices);
        auto index = constant({n}, indices);
        auto w = fields.weights ? minimum(1, maximum(0, gather(*fields.weights, index))) : constant({n}, weights);
        weight = reshape(w, {n, 1, 1});
        target = reshape(fields.targets ? gather(*fields.targets, index) : constant({n, 3}, targets), {n, 1, 3});
        std::tie(alpha, gamma) = compliance(weight, constant({n, 1, 1}, k), constant({n, 1, 1}, d), dt);
        lambda = full({n, batch, 3}, 0);
    }
    void freeze(Expr& x, Expr& mobile, Expr inv) const {
        auto n = x.shape()[0];
        auto mask = equal(weight, 1) * greater(unsqueeze(gather(inv, ids), 2), 0);
        x = materialize(x + scatter_sum(ids, mask * (target - gather(x, ids)), n));
        mobile = materialize(mobile * (1.f - reshape(scatter_sum(ids, mask, n), {n, 1})));
    }
    Expr project(Expr x, Expr old, Expr inv) {
        auto p = materialize(gather(x, ids));
        auto m = unsqueeze(gather(inv, ids), 2);
        auto step = where(greater(weight, 0) * greater(m, 0),
                          impulse(p - target, p - gather(old, ids), lambda, alpha, gamma, m), 0);
        lambda = materialize(lambda + step);
        return materialize(x + scatter_sum(ids, m * step, x.shape()[0]));
    }
};

struct Projection {
    uint32_t width;
    Expr ids, basis, weight, target, alpha, gamma, lambda;
    bool fold;
    float angle;
    Projection(const Anchor& a, uint32_t index, const FabricInputs& fields, float dt, uint32_t batch)
        : width(a.controls.size()),
          ids(0),
          basis(0),
          weight(a.pin.weight),
          target(constant({3}, a.target)),
          alpha(0),
          gamma(0),
          lambda(full({batch, 3}, 0)),
          fold(a.fold),
          angle(a.angle) {
        Ids indices;
        Floats coefficients;
        for (auto [i, w] : a.controls) {
            indices.push_back(i);
            coefficients.insert(coefficients.end(), w.begin(), w.end());
        }
        ids = constant({width}, indices);
        basis = constant({width, 3}, coefficients);
        if (fields.weights) weight = minimum(1, maximum(0, select(*fields.weights, 0, index)));
        if (fields.targets) target = select(*fields.targets, 0, index);
        std::tie(alpha, gamma) = compliance(weight, a.pin.stiffness, a.pin.damping, dt);
    }
    Expr project(Expr x, Expr old, Expr inv) {
        auto n = x.shape()[0];
        auto p = materialize(gather(x, ids));
        auto mass = reshape(gather(inv, ids), {width, 1, 1});
        auto coeff = [&](int j) { return reshape(select(basis, 1, j), {width, 1, 1}); };
        auto times = [&](int j) { return materialize(sum(coeff(j) * p, 0)); };
        Expr correction(0);
        if (!fold) {
            auto a = coeff(0);
            auto err = times(0) - target;
            auto delta = sum(a * (p - gather(old, ids)), 0);
            auto m = sum(mass * a * a, 0);
            auto step = where(greater(weight, 0) * greater(m, 0), impulse(err, delta, lambda, alpha, gamma, m), 0);
            lambda = materialize(lambda + step);
            correction = mass * a * step;
        } else {
            auto f = dihedral();
            List args;
            for (int i = 0; i < 3; ++i) columns(args, times(i));
            args.push_back(angle);
            auto jac = mapElements(f.inputs, f.outputs, args);
            Expr d(0);
            for (int j = 0; j < 3; ++j) d = d + coeff(j) * stack(std::span(jac).subspan(2 + 3 * j, 3));
            d = materialize(d);
            auto denom = alpha + sum(sum(mass * d * d, 0), 1);
            auto prev = select(lambda, 1, 0);
            auto step = where(greater(weight, 0) * jac[1] * greater(denom, 0),
                              -(jac[0] + alpha * prev) / maximum(denom, 1e-30f), 0);
            lambda = materialize(lambda + unsqueeze(step, 1));
            correction = mass * d * unsqueeze(step, 1);
        }
        return materialize(x + scatter_sum(ids, correction, n));
    }
};
}  // namespace

VertexBlock fabricBlocks(const Panel& panel, Expr x, Expr previous, float dt) {
    // All incidences see the same iterate, including those on shared seams.
    Support s(panel, 0, {}, true);
    auto ids = constant({s.points, s.width}, s.indices);
    auto basis = constant({s.points, s.width, 5}, s.weights);
    auto values = materialize(gather(x, ids));
    auto motion = materialize(values - gather(previous, ids));
    List args;
    for (uint32_t i = 0; i < 7; ++i) {
        auto w = unsqueeze(select(basis, 2, i % 5), 2);
        columns(args, unsqueeze(materialize(sum(w * (i < 5 ? values : motion), 1)), 1));
    }
    columns(args, basis);
    columns(args, constant({s.points, 1, 4}, s.rest));
    args.emplace_back(1.f);
    args.emplace_back(dt);
    args.insert(args.end(), s.coefficients.begin(), s.coefficients.end());
    auto terms = materialize(stack(mapElements(s.kernel.inputs, s.kernel.outputs, args)));
    auto n = x.shape()[0];
    auto blocks = materialize(scatter_sum(ids, terms, n));
    auto b = VertexBlock::unpack(reshape(blocks, {n, 3, 3}));
    return {-b.force, b.hessian};
}

StateExpressions::Deformable fabricStep(const FabricModel& model, const SoftTopology& topology, Vec3 gravity,
                                        const StateExpressions::Deformable& state, float dt, uint32_t iterations,
                                        const FabricInputs& fields) {
    auto [old, v] = state;
    uint32_t n = topology.vertices.size(), points = 0, rows = 0;
    for (auto& [id, p] : model.panels) points += p.quadrature.size();
    for (auto& set : model.constraints) rows += set.size();
    if (old.shape().size() != 3) throw std::invalid_argument("expected (controls,batch,3) fabric positions");
    auto batch = old.shape()[1];
    Shape shape{n, batch, 3};
    auto require = [](const std::optional<Expr>& t, Shape expected) {
        if (t && (t->shape() != expected || t->dtype() != DType::float32))
            throw std::invalid_argument("invalid fabric input shape or dtype");
    };
    require(old, shape);
    require(v, shape);
    require(fields.acceleration, shape);
    require(fields.positionCorrection, shape);
    require(fields.velocityImpulse, shape);
    require(fields.weights, {rows});
    require(fields.targets, {rows, 3});
    if (fields.material) {
        auto s = fields.material->shape();
        if (s != Shape{6} && s != Shape{points, 6} && s != Shape{points, batch, 6})
            throw std::invalid_argument("expected material columns (warp,weft,shear,bending,damping,coupling)");
    }
    Floats masses;
    for (auto& vertex : topology.vertices) masses.push_back(vertex.inverseMass);
    auto inv = constant({n, 1}, masses);
    auto mobile = greater(inv, 0);
    auto x = materialize(old + unsqueeze(mobile, 2) *
                                   (dt * (v + dt * (constant({3}, gravity) + fields.acceleration.value_or(0))) +
                                    fields.positionCorrection.value_or(0)));
    auto target = materialize(x);
    std::vector<std::variant<PinBatch, Projection>> constraints;
    uint32_t start = 0;
    for (auto& set : model.constraints) {
        std::set<uint32_t> seen;
        auto independent = [&](const Anchor& a) {
            return !a.fold && a.controls.size() == 1 && a.controls.begin()->second[0] == 1 &&
                   seen.insert(a.controls.begin()->first).second;
        };
        if (std::ranges::all_of(set, independent)) {
            PinBatch pins(set, start, fields, dt, batch);
            pins.freeze(x, mobile, inv);
            constraints.emplace_back(std::move(pins));
        } else {
            for (uint32_t j = 0; j < set.size(); ++j) {
                const auto& a = set[j];
                if (!a.fold && a.controls.size() == 1 && a.controls.begin()->second[0] == 1) {
                    PinBatch pins(std::span(&a, 1), start + j, fields, dt, batch);
                    pins.freeze(x, mobile, inv);
                    constraints.emplace_back(std::move(pins));
                } else
                    constraints.emplace_back(Projection(a, start + j, fields, dt, batch));
            }
        }
        start += set.size();
    }
    std::vector<Support> panels;
    uint32_t offset = 0;
    for (auto& [id, p] : model.panels) {
        panels.emplace_back(p, offset, fields.material);
        offset += p.quadrature.size();
    }
    for (uint32_t i = 0; i < iterations; ++i)
        for (auto& panel : panels) x = panel.sweep(x, old, target, inv, mobile, dt);
    auto mobility = materialize(inv * mobile);
    for (uint32_t i = 0; i < iterations; ++i)
        for (auto& row : constraints) {
            x = std::visit([&](auto& r) { return r.project(x, old, mobility); }, row);
        }
    return {x, (x - old) / dt + fields.velocityImpulse.value_or(0)};
}

std::string elementShader(const FabricModel& fabric, bool elastic) {
    std::string source = "#version 450\n" + ElementEmitter::helpers();
    if (elastic) {
        std::set<size_t> widths;
        for (const auto& [id, panel] : fabric.panels) widths.insert(panel.quadrature.front().basis.size());
        source += "#define ELASTIC 1\n#define SUPPORT_WIDTH ";
        source += widths.size() == 1 ? std::to_string(*widths.begin()) + "u\n" : "record.z\n";
    } else {
        bool rigid = false, folds = false;
        for (const auto& set : fabric.constraints)
            for (const auto& a : set) {
                rigid |= a.rigid != UINT32_MAX;
                folds |= a.fold;
            }
        source += rigid ? "#define HAS_RIGID true\n" : "#define HAS_RIGID false\n";
        source += folds ? "#define HAS_FOLDS true\n" : "#define HAS_FOLDS false\n";
    }
    source.append(reinterpret_cast<const char*>(quaternion_glsl_data), quaternion_glsl_size);
    source.append(reinterpret_cast<const char*>(element_schedule_glsl_data), element_schedule_glsl_size);
    auto insert = [&](std::string key, const std::string& code) { source.replace(source.find(key), key.size(), code); };
    if (elastic) {
        std::string body = "vec3 dg; mat3 dH=mat3(0);\n";
        std::map<std::string, std::vector<size_t>> laws;
        size_t index = 0;
        for (auto& [id, p] : fabric.panels) laws[element(p.energy).code()].push_back(index++);
        for (auto& [code, ids] : laws) {
            if (laws.size() > 1) {
                std::string cond;
                for (auto id : ids)
                    cond += (cond.empty() ? "" : " || ") + std::string("record.y==") + std::to_string(id) + "u";
                body += "if (" + cond + ") ";
            }
            body += code;
        }
        if (!laws.empty()) body += "g+=dg; H+=dH;";
        insert("// @element", body);
        insert("// @solve", blockSolve().code());
    } else {
        insert("// @interpolate", interpolation().code());
        insert("// @contact", contactTransfer().code());
        insert("// @dihedral", dihedral().code());
        insert("// @fold", foldImpulse().code());
        insert("// @parameters", pinParameters().code());
        insert("// @point", constraint(false).code());
        insert("// @rigid", constraint(true).code());
    }
    return source;
}
}  // namespace hotfish::physics::detail
