// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/vertex.hpp>

namespace hotfish::physics {
using namespace tensor;
namespace {
Expr col(Expr x, uint32_t i) { return select(x, x.shape().size() - 1, i); }

Expr row(Expr x) { return unsqueeze(x, x.shape().size()); }

Expr iso(Expr d) {
    auto z = full(d.shape(), 0);
    return stack(std::array{d, z, z, d, z, d});
}

Expr outer(Expr v) {
    auto x = col(v, 0), y = col(v, 1), z = col(v, 2);
    return stack(std::array{x * x, x * y, x * z, y * y, y * z, z * z});
}
}  // namespace

VertexBlock VertexBlock::operator+(const VertexBlock& b) const { return {force + b.force, hessian + b.hessian}; }

Expr VertexBlock::solve() const { return solveSymmetric3x3(hessian, force); }

VertexBlock VertexBlock::scatter(const Expr& ids, uint32_t n) const {
    return {scatter_sum(ids, force, n), scatter_sum(ids, hessian, n)};
}

Expr VertexBlock::packed() const {
    auto shape = force.shape();
    shape.push_back(3);
    return reshape(concat(std::array{force, hessian}, -1), shape);
}

VertexBlock VertexBlock::unpack(const Expr& rows) {
    auto axis = rows.shape().size() - 2;
    return {select(rows, axis, 0), concat(std::array{select(rows, axis, 1), select(rows, axis, 2)}, -1)};
}

VertexBlock inertiaBlock(Expr p, Expr target, float mass) {
    auto shape = p.shape();
    if (shape.empty()) throw std::invalid_argument("expected position rows");
    shape.pop_back();
    return {(target - p) * mass, iso(full(shape, mass))};
}

VertexBlock springBlock(Expr s, Expr old, Expr material, float dt) {
    auto rest = col(material, 0), k = dt * dt * col(material, 1), d = dt * col(material, 2);
    auto axis = s.shape().size() - 1;
    auto length = norm(s, axis), safe = maximum(length, 1e-6f), n = s / row(safe);
    auto load = k * (length - rest) + d * sum((s - old) * n, axis), t = k * maximum(0.f, 1.f - rest / safe);
    return {row(load) * n, iso(t) + row(k + d - t) * outer(n)};
}

VertexBlock localBlock(Expr energy, Expr position) {
    auto shape = position.shape();
    if (shape.size() != 2 || shape[1] != 3 || energy.shape() != Shape{shape[0]})
        throw std::invalid_argument("expected independent (N,) energies and (N, 3) positions");
    auto derivative = [&](Expr x) {
        return vjp(std::array{x}, std::array{position}, std::array{full(x.shape(), 1)})[0];
    };
    auto gradient = derivative(energy);
    std::vector<Expr> h;
    for (int i = 0; i < 3; i++) {
        auto r = derivative(col(gradient, i));
        for (int j = i; j < 3; j++) h.push_back(col(r, j));
    }
    return {-gradient, stack(h)};
}

NormalBarrier::NormalBarrier(float k) : stiffness(k) {
    if (!(k >= 0 && std::isfinite(k))) throw std::invalid_argument("expected finite nonnegative stiffness");
}

std::tuple<VertexBlock, Expr, Expr> NormalBarrier::response(Expr delta, float radius) const {
    return response(delta, Expr(radius));
}

std::tuple<VertexBlock, Expr, Expr> NormalBarrier::response(Expr delta, Expr radius) const {
    auto distance = materialize(norm(delta, 1)), n = materialize(delta / maximum(row(distance), 1e-20f)),
         d = maximum(distance, 2e-6f);
    auto tau = radius * .5f, k = stiffness * tau * tau;
    auto active = greater(distance, 0.f) * less(distance, radius);
    auto load = materialize(active * where(less(d, tau), k / d, stiffness * (radius - d)));
    auto curvature = active * where(less(d, tau), k / (d * d), stiffness);
    return {VertexBlock{row(load) * n, row(curvature) * outer(n)}, n, load};
}

Coulomb::Coulomb(float c, float s) : coefficient(c), speed(s) {
    if (!(c >= 0 && s > 0 && std::isfinite(c) && std::isfinite(s)))
        throw std::invalid_argument("expected nonnegative friction and positive regularization speed");
}

VertexBlock Coulomb::response(Expr relative, Expr normal, Expr load, float dt) const {
    auto slip = materialize(relative - row(sum(relative * normal, 1)) * normal);
    auto inverse = materialize(1.f / sqrt(sum(slip * slip, 1) + dt * speed * dt * speed));
    auto direction = materialize(row(inverse) * slip), limit = coefficient * load;
    return {-row(limit) * direction,
            row(limit * inverse) * (iso(full(load.shape(), 1)) - outer(normal) - outer(direction))};
}

Expr floorContact(VertexBlock block, Expr position, Expr previous, float height, float friction) {
    auto p = materialize(position + block.solve()), h = block.hessian;
    auto xx = col(h, 0), xy = col(h, 1), xz = col(h, 2), yy = col(h, 3), yz = col(h, 4), zz = col(h, 5);
    auto det = maximum(xx * yy - xy * xy, 1e-6f), rx = (yy * xz - xy * yz) / det, ry = (xx * yz - xy * xz) / det;
    auto lift = height - col(p, 2), load = lift * maximum(0.f, zz - xz * rx - yz * ry);
    auto sx = col(p, 0) - lift * rx - col(previous, 0), sy = col(p, 1) - lift * ry - col(previous, 1);
    auto force = norm(stack(std::array{xx * sx + xy * sy, xy * sx + yy * sy}), 1);
    auto slide = maximum(0.f, force - friction * load) / maximum(force, 1e-20f);
    return where(
        greater(row(lift), 0.f),
        stack(std::array{col(previous, 0) + sx * slide, col(previous, 1) + sy * slide, full(lift.shape(), height)}), p);
}

static Expr safeFraction(Expr step, Expr distances, float fraction, float margin) {
    if (!(fraction >= 0 && fraction < .5f && margin >= 0))
        throw std::invalid_argument("expected a fraction in [0, 0.5) and a nonnegative margin");
    auto bound = fraction * maximum(0.f, sqrt(distances) - margin);
    return minimum(1.f, bound / maximum(norm(step, 1), 1e-20f));
}

Expr boundDisplacement(Expr ref, Expr candidate, Expr distances, float fraction, float margin) {
    auto step = candidate - ref;
    return ref + row(safeFraction(step, distances, fraction, margin)) * step;
}

Expr boundDisplacement(Expr ref, Expr candidate, Expr distances, Expr groups, float fraction, float margin) {
    auto step = candidate - ref;
    auto alpha = safeFraction(step, distances, fraction, margin);
    if (groups.shape().size() != 1 || groups.shape() != alpha.shape())
        throw std::invalid_argument("expected one displacement group per control");
    return ref + row(scatter_min(groups, alpha, groups.shape()[0])[groups]) * step;
}
}  // namespace hotfish::physics
