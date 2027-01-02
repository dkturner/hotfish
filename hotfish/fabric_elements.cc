// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <hotfish/vertex.hpp>
#include <numeric>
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
    for (auto name : {"warp", "weft", "shear", "kuu", "kuv", "kvv", "E1", "E2", "G", "B", "tau", "C", "tauB", "B1",
                      "B2", "Bt", "C1", "C2"})
        inputs.push_back(parameter(name));
    auto& x = inputs;
    FabricStrain s{1, x[0], x[1], x[2], x[3], x[4], x[5]};
    FabricCoefficients m{x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], x[16], x[17]};
    density = law ? law(s, m) : s.energy(m);
    // Reject captured tensor inputs and non-pointwise expressions at declaration.
    mapElements(inputs, std::array{density}, inputs);
}

Expr Energy::evaluate(const FabricStrain& s, const FabricMaterial& m) const {
    List args{s.warp, s.weft, s.shear, s.kuu, s.kuv, s.kvv};
    for (auto c : m.coefficients()) args.emplace_back(c);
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

// First and second surface derivatives in the reference grain frame.
using Jet = std::array<V, 5>;

List strains(const Jet& jet, const V& rest) {
    const auto& [u, v, a, b, c] = jet;
    auto normal = cross(u, v);
    auto jac2 = dot(normal, normal);
    auto n = (1.f / sqrt(maximum(jac2, 1e-16f))) * normal;
    auto valid = greater(jac2, 1e-16f);
    return {.5f * (dot(u, u) - 1.f),       .5f * (dot(v, v) - 1.f),       dot(u, v),
            valid * (dot(n, a) - rest[0]), valid * (dot(n, b) - rest[1]), valid * (dot(n, c) - rest[2])};
}

// The tangent product is the mixed derivative with respect to one control
// displacement and a simultaneous perturbation of every incident control.
Kernel element(const Energy& law, bool product = false) {
    Kernel k;
    auto jet = [&](std::string prefix) -> Jet {
        return {k.vec(prefix + "U"), k.vec(prefix + "V"), k.vec(prefix + "A"), k.vec(prefix + "B"),
                k.vec(prefix + "C")};
    };
    auto current = jet(""), previous = jet("old");
    auto w = k.vec("w");
    std::array<Expr, 5> weights{w[0], w[1], w[2], k.in("secondWeights.x"), k.in("secondWeights.y")};
    auto rest = k.vec("ref.yzw");
    auto scale = k.in("ref.x") * k.in("im");
    auto h = k.in("h");
    List material;
    for (auto word : {"k", "material", "extra"})
        for (auto channel : {".x", ".y", ".z", ".w"}) material.push_back(k.in(std::string(word) + channel));

    V dx{parameter("dx"), parameter("dy"), parameter("dz")};
    List variables(dx.begin(), dx.end());
    for (int j = 0; j < 5; ++j) current[j] = current[j] + weights[j] * dx;
    if (product) {
        auto direction = jet("p");
        variables.push_back(parameter("step"));
        for (int j = 0; j < 5; ++j) current[j] = current[j] + variables.back() * direction[j];
    }
    StreamInputIndex displacements(variables);
    auto atZero = [&](std::span<const Expr> outputs) {
        return displacements.substitute(outputs, [](size_t) { return Expr(0); });
    };
    auto now = strains(current, rest), old = strains(previous, rest);
    if (law.tangent == FabricTangent::GaussNewton) {
        for (auto& s : now) {
            auto grad = atZero(vjp(std::array{s}, variables, std::array{Expr(1)}));
            s = atZero(std::array{s})[0];
            for (size_t i = 0; i < variables.size(); ++i) s = s + grad[i] * variables[i];
        }
    }
    auto evaluate = [&](List values, std::span<const Expr> outputs) {
        values.insert(values.end(), material.begin(), material.end());
        return mapElements(law.inputs, outputs, values);
    };
    auto density = std::array{law.density};
    auto energy = evaluate(now, density)[0];
    // Incremental potential E(s) - E'(s_old).s, up to a constant. For a
    // quadratic law this is exactly half the squared strain increment
    // weighted by the modulus. A rigid motion changes neither fundamental
    // form. Freeze the other group at its old value for mixed custom laws.
    auto stress = evaluate(old, vjp(density, std::span(law.inputs).first(6), std::array{Expr(1)}));
    for (int start : {0, 3}) {
        List values = old;
        Expr linear(0);
        for (int i = start; i < start + 3; ++i) {
            values[i] = now[i];
            linear = linear + stress[i] * now[i];
        }
        auto tau = material[start == 0 ? 4 : 6];
        energy = energy + (tau / h) * (evaluate(values, density)[0] - linear);
    }

    auto a = scale * h * h;
    if (product) {
        auto derivative = vjp(std::array{energy}, std::array{variables.back()}, std::array{Expr(1)});
        auto action = atZero(vjp(derivative, dx, std::array{Expr(1)}));
        for (int i = 0; i < 3; ++i) k.out("dg[" + std::to_string(i) + "]", a * action[i]);
    } else {
        auto d = elementDerivatives(energy, dx);
        auto g = atZero(d.gradient), H = atZero(d.hessian);
        for (int i = 0; i < 3; ++i) k.out("dg[" + std::to_string(i) + "]", a * g[i]);
        int l = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j, ++l)
                k.out("dH[" + std::to_string(i) + "][" + std::to_string(j) + "]", a * H[l]);
    }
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
    auto H = k.mat("block");
    k.out("change", solve(H, k.vec("rhs")));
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

// Batched tensor assembly, with rows (quadrature point, support, batch).
// Keep the five derivatives of the current and previous surfaces fixed
// while PCG applies the tangent to successive search directions.
struct Support {
    Expr ids, weights;
    List args;
    Kernel diagonal, action;

    List derivatives(Expr x) const {
        // Contract all five basis derivatives with the same gathered xyz row.
        // A single materialized vector sum shares the support traversal, with
        // no intermediate (points, support, batch, 3) position buffer.
        auto points = ids.shape()[0], width = ids.shape()[1], batch = x.shape()[1];
        auto terms = unsqueeze(weights, 4) * unsqueeze(gather(x, ids), 3);
        auto vectors = batch == 1 ? reshape(terms, {points, width, 15}) : terms;
        auto jet = reshape(materialize(sum(vectors, 1)), {points, 1, batch, 15});
        // Broadcast once before extracting components so the adjoint sums over
        // the support once, instead of at every use inside the element law.
        jet = jet + full({1, width, 1, 1}, 0);
        List columnsOfJet;
        columns(columnsOfJet, jet);
        return columnsOfJet;
    }

    Support(const Panel& p, uint32_t offset, std::span<const uint32_t> mapping, Expr x, Expr old, float dt,
            const std::optional<Expr>& field = {})
        : ids(0), weights(0), diagonal(element(p.energy)), action(element(p.energy, true)) {
        uint32_t points = p.quadrature.size(), width = p.quadrature.front().basis.size();
        Ids indices;
        Floats basis, ref;
        for (const auto& q : p.quadrature) {
            ref.insert(ref.end(), q.curvature.begin(), q.curvature.end());
            ref.push_back(q.area);
            for (auto w : q.basis) {
                indices.push_back(mapping.empty() ? w.index : mapping[w.index]);
                basis.insert(basis.end(), {w.du, w.dv, w.duu, w.duv, w.dvv});
            }
        }
        ids = constant({points, width}, indices);
        weights = constant({points, width, 1, 5}, basis);
        args = derivatives(x);
        auto previous = derivatives(old);
        args.insert(args.end(), previous.begin(), previous.end());
        columns(args, weights);
        columns(args, constant({points, 1, 1, 4}, ref));
        args.emplace_back(1.f);
        args.emplace_back(dt);
        if (field) {
            auto m = *field;
            if (m.shape().size() > 1) {
                Ids rows(points);
                for (uint32_t i = 0; i < points; ++i) rows[i] = offset + i;
                m = gather(m, constant({points}, rows));
                if (m.shape().size() == 2) m = unsqueeze(m, 1);
                m = unsqueeze(m, 1);
            }
            // Share the reverse reduction for material coefficients in the same way as the jet.
            m = m + full({points, width, x.shape()[1], 1}, 0);
            List coefficients;
            columns(coefficients, m);
            if (coefficients.size() == 6) {
                auto bend = coefficients[3], warp = coefficients[0], weft = coefficients[1];
                coefficients.insert(coefficients.end(), {0, bend, bend, bend, warp, weft});
            }
            args.insert(args.end(), coefficients.begin(), coefficients.end());
        } else {
            for (auto value : p.fabric.coefficients()) args.emplace_back(value);
        }
    }

    Expr assemble(uint32_t n, const std::optional<Expr>& direction = {}, const std::optional<Expr>& active = {}) const {
        auto inputs = args;
        const auto& kernel = direction ? action : diagonal;
        if (direction) {
            auto d = derivatives(*direction);
            inputs.insert(inputs.end(), d.begin(), d.end());
        }
        auto terms = stack(mapElements(kernel.inputs, kernel.outputs, inputs));
        if (active) terms = where(*active, terms, 0.f);
        return scatter_sum(ids, materialize(terms), n);
    }
};

VertexBlock unpackElastic(Expr rows) {
    auto b = VertexBlock::unpack(reshape(rows, {rows.shape()[0], rows.shape()[1], 3, 3}));
    return {-b.force, b.hessian};
}

Expr applySymmetric(Expr H, Expr x) {
    auto a = select(H, 2, 0), b = select(H, 2, 1), c = select(H, 2, 2);
    auto d = select(H, 2, 3), e = select(H, 2, 4), f = select(H, 2, 5);
    auto u = select(x, 2, 0), v = select(x, 2, 1), w = select(x, 2, 2);
    return stack(std::array{a * u + b * v + c * w, b * u + d * v + e * w, c * u + e * v + f * w});
}

Expr coupled(const std::vector<Support>& panels, const VertexBlock& external, Expr mobile, uint32_t iterations,
             float tolerance, const std::optional<Expr>& initial) {
    if (!iterations) throw std::invalid_argument("expected positive fabric linear iterations");
    auto n = external.force.shape()[0];
    auto assemble = [&](const std::optional<Expr>& direction = {}, const std::optional<Expr>& active = {}) {
        auto rows = panels.front().assemble(n, direction, active);
        for (size_t j = 1; j < panels.size(); ++j) rows = rows + panels[j].assemble(n, direction, active);
        return panels.size() == 1 ? rows : materialize(rows);
    };
    auto block = unpackElastic(assemble()) + external;
    auto H = materialize(block.hessian);
    auto solveBlock = blockSolve();
    // Scale out units before the positive-definiteness check.
    auto scale = materialize(maximum(1e-20f, maximum(select(H, 2, 0), maximum(select(H, 2, 3), select(H, 2, 5)))));
    auto precondition = [&](Expr rhs) {
        List inputs;
        columns(inputs, H / unsqueeze(scale, 2));
        columns(inputs, rhs / unsqueeze(scale, 2));
        return materialize(mobile * stack(mapElements(solveBlock.inputs, solveBlock.outputs, inputs)));
    };
    auto inner = [](Expr a, Expr b) { return materialize(unsqueeze(sum(sum(a * b, 2), 0), 1)); };
    auto apply = [&](Expr d, const std::optional<Expr>& active = {}) {
        return materialize(applySymmetric(external.hessian, d) + assemble(d, active));
    };
    Expr delta = initial ? materialize(*initial) : Expr(0);
    auto r = materialize((initial ? block.force - apply(delta) : block.force) * mobile);
    auto p = precondition(r);
    auto rho = inner(r, p);
    auto threshold = rho * (tolerance * tolerance);
    std::optional<Expr> active;
    for (uint32_t j = 0; j < iterations; ++j) {
        auto Ap = apply(p, active);
        auto curvature = inner(p, Ap);
        // Truncate at non-positive curvature for indefinite exact tangents.
        auto alpha =
            materialize(where(greater(curvature, 1e-25f), rho / maximum(curvature, 1e-25f), j == 0 ? 1.f : 0.f));
        delta = materialize(delta + alpha * p);
        if (j + 1 == iterations) break;
        r = materialize((r - alpha * Ap) * mobile * greater(curvature, 1e-25f));
        auto z = precondition(r);
        auto next = inner(r, z);
        auto direction = z + (next / maximum(rho, 1e-25f)) * p;
        if (tolerance > 0) {
            active = materialize(greater(next, threshold));
            direction = where(*active, direction, 0.f);
        }
        p = materialize(direction);
        rho = next;
    }
    return delta;
}

Expr solvePanels(const FabricModel& model, Expr x, Expr old, float dt, const VertexBlock& external, Expr mobile,
                 std::span<const uint32_t> mapping, uint32_t iterations, const std::optional<Expr>& field = {},
                 float tolerance = 0, const std::optional<Expr>& initial = {}) {
    std::vector<Support> panels;
    uint32_t offset = 0;
    for (const auto& [id, p] : model.panels) {
        panels.emplace_back(p, offset, mapping.subspan(p.first, p.areas.size()), x, old, dt, field);
        offset += p.quadrature.size();
    }
    return coupled(panels, external, mobile, iterations, tolerance, initial);
}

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
    Support s(panel, 0, {}, unsqueeze(x, 1), unsqueeze(previous, 1), dt);
    auto b = unpackElastic(s.assemble(x.shape()[0]));
    return {select(b.force, 1, 0), select(b.hessian, 1, 0)};
}

Expr fabricTangentProduct(const Panel& panel, Expr x, Expr old, Expr direction, float dt) {
    Support s(panel, 0, {}, unsqueeze(x, 1), unsqueeze(old, 1), dt);
    return select(s.assemble(x.shape()[0], unsqueeze(direction, 1)), 1, 0);
}

Expr fabricSolve(const FabricModel& model, Expr x, Expr old, float dt, const VertexBlock& ext,
                 std::span<const uint32_t> mapping, uint32_t iterations, float tolerance, std::optional<Expr> initial) {
    if (!(tolerance >= 0 && tolerance < 1))
        throw std::invalid_argument("expected fabric relative tolerance in [0, 1)");
    if (initial) {
        if (initial->shape() != x.shape() || initial->dtype() != DType::float32)
            throw std::invalid_argument("expected a float32 initial displacement matching the positions");
        initial = unsqueeze(*initial, 1);
    }
    if (x.shape().size() != 2 || x.shape()[1] != 3 || x.shape() != old.shape() || x.shape() != ext.force.shape() ||
        ext.hessian.shape() != Shape{x.shape()[0], 6} || x.dtype() != DType::float32 || old.dtype() != DType::float32 ||
        ext.force.dtype() != DType::float32 || ext.hessian.dtype() != DType::float32)
        throw std::invalid_argument("expected float32 positions, forces (N, 3) and Hessians (N, 6)");
    uint32_t size = 0;
    for (const auto& [id, p] : model.panels) size += p.areas.size();
    Ids identity;
    if (mapping.empty()) {
        if (size != x.shape()[0]) throw std::invalid_argument("expected one position per spline control");
        identity.resize(size);
        std::iota(identity.begin(), identity.end(), 0);
        mapping = identity;
    }
    if (mapping.size() != size || std::ranges::any_of(mapping, [&](auto i) { return i >= x.shape()[0]; }))
        throw std::invalid_argument("invalid spline control mapping");
    VertexBlock external{unsqueeze(ext.force, 1), unsqueeze(ext.hessian, 1)};
    return select(solvePanels(model, unsqueeze(x, 1), unsqueeze(old, 1), dt, external, 1, mapping, iterations,
                              {}, tolerance, initial), 1, 0);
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
        auto valid = [&](uint32_t c) { return s == Shape{c} || s == Shape{points, c} || s == Shape{points, batch, c}; };
        if ((!valid(6) && !valid(12)) || fields.material->dtype() != DType::float32)
            throw std::invalid_argument("expected 6 or 12 float32 material columns");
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
    Ids ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    auto mass = unsqueeze(1.f / maximum(inv, 1e-30f), 2);
    auto free = unsqueeze(mobile, 2);
    for (uint32_t i = 0; i < iterations; ++i) {
        auto inertia = inertiaBlock(x, target);
        VertexBlock external{mass * inertia.force, mass * inertia.hessian};
        auto change = solvePanels(model, x, old, dt, external, free, ids, fields.linearIterations, fields.material);
        x = materialize(x + change);
    }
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
        for (auto& [id, p] : fabric.panels) {
            auto code = "if (mode==6) " + element(p.energy, true).code() + " else " + element(p.energy).code();
            laws[code].push_back(index++);
        }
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
