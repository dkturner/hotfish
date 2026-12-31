// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <hotfish/geometry.hpp>
#include <hotfish/tensor.hpp>
#include <limits>
#include <numeric>

namespace hotfish::geom {
namespace {
using S = BSplineSurface;
constexpr auto maxSize = std::numeric_limits<int>::max();

void checkGrid(uint64_t u, uint64_t v) {
    if (!u || !v || u > maxSize || v > maxSize || u * v > maxSize)
        throw std::invalid_argument("invalid B-spline grid dimensions");
}

void checkDegree(uint32_t p) {
    if (p != 2 && p != 3) throw std::invalid_argument("B-spline degree must be two or three");
}

uint32_t validate(std::vector<float>& k, uint32_t p) {
    checkDegree(p);
    if (k.size() < 2 * p + 2 || k.size() > maxSize || !std::is_sorted(k.begin(), k.end()) ||
        !std::ranges::all_of(k, [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("expected a finite nondecreasing clamped knot vector");
    const uint32_t n = uint32_t(k.size()) - p - 1;
    if (k[p] != k.front() || k[n] != k.back() || k.front() >= k.back())
        throw std::invalid_argument("knots must be clamped with positive domain length");
    const double a = k.front(), length = k.back() - a;
    for (auto& t : k) t = float((t - a) / length);
    if (k[n - 1] == k[n]) throw std::invalid_argument("excessive end knot multiplicity");
    for (uint32_t i = p + 1; i <= n; ++i)
        if (k[i] == k[i - p]) throw std::invalid_argument("excessive B-spline knot multiplicity");
    return n;
}

struct Jet {
    double x, d, dd;
};
struct Row {
    uint32_t first;
    std::array<Jet, 4> b{};
};

// Differentiate the Cox-de Boor recursion on one nonempty span. At a knot
// use the right limit, except for the final endpoint.
Row row(const std::vector<float>& k, uint32_t p, float t) {
    if (!(t >= 0 && t <= 1)) throw std::invalid_argument("surface coordinates must be in [0,1]");
    const uint32_t span =
        t == 1 ? uint32_t(k.size()) - p - 2 : uint32_t(std::upper_bound(k.begin(), k.end(), t) - k.begin()) - 1;
    Row out{span - p};
    out.b[p].x = 1;
    for (uint32_t degree = 1; degree <= p; ++degree) {
        auto prev = out.b;
        out.b = {};
        for (uint32_t j = p - degree + 1; j <= p; ++j) {
            uint32_t i = out.first + j;
            double inv = 1.0 / (double(k[i + degree]) - k[i]);
            double a = (double(t) - k[i]) * inv;
            auto add = [&](Jet& dst, double value, double deriv) {
                dst.x += value * prev[j].x;
                dst.d += value * prev[j].d + deriv * prev[j].x;
                dst.dd += value * prev[j].dd + 2 * deriv * prev[j].d;
            };
            add(out.b[j - 1], 1 - a, -inv);
            add(out.b[j], a, inv);
        }
    }
    return out;
}
}  // namespace

BSplineSurface::BSplineSurface(std::vector<Point> points, std::vector<float> u, std::vector<float> v, Size degree)
    : controls(std::move(points)),
      knots{std::move(u), std::move(v)},
      degrees(degree),
      counts{validate(knots[0], degree[0]), validate(knots[1], degree[1])} {
    checkGrid(counts[0], counts[1]);
    if (controls.size() != size_t(counts[0]) * counts[1] || !std::ranges::all_of(controls, [](auto p) {
            return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
        }))
        throw std::invalid_argument("expected finite XYZ controls matching the knot vectors");
}

BSplineSurface BSplineSurface::rectangle(float width, float height, Size spans, Size degree) {
    if (!std::isfinite(width) || !std::isfinite(height) || width <= 0 || height <= 0)
        throw std::invalid_argument("rectangle dimensions must be finite and positive");
    checkGrid(spans[0], spans[1]);
    checkGrid(uint64_t(spans[0]) + degree[0], uint64_t(spans[1]) + degree[1]);
    std::vector<float> k[2], grid[2];
    for (int a = 0; a < 2; ++a) {
        auto p = degree[a], n = spans[a];
        checkDegree(p);
        k[a].resize(n + 2 * p + 1);
        for (uint32_t i = 0; i <= n + p; ++i) k[a][p + i] = float(std::min(i, n)) / n;
        // Greville abscissae reproduce the linear map, even near clamped ends.
        for (uint32_t i = 0; i < n + p; ++i)
            grid[a].push_back(std::accumulate(k[a].begin() + i + 1, k[a].begin() + i + p + 1, 0.f) / p);
    }
    std::vector<Point> points;
    for (float y : grid[1])
        for (float x : grid[0]) points.push_back({width * x, height * y, 0});
    return {std::move(points), std::move(k[0]), std::move(k[1]), degree};
}

std::vector<S::Weight> BSplineSurface::basis(float u, float v) const {
    auto a = row(knots[0], degrees[0], u), b = row(knots[1], degrees[1], v);
    std::vector<Weight> weights;
    weights.reserve((degrees[0] + 1) * (degrees[1] + 1));
    for (uint32_t j = 0; j <= degrees[1]; ++j)
        for (uint32_t i = 0; i <= degrees[0]; ++i) {
            auto x = a.b[i], y = b.b[j];
            weights.push_back({(b.first + j) * counts[0] + a.first + i, float(x.x * y.x), float(x.d * y.x),
                               float(x.x * y.d), float(x.dd * y.x), float(x.d * y.d), float(x.x * y.dd)});
        }
    return weights;
}

SplineBasis BSplineSurface::basis(std::span<const std::array<float, 2>> samples) const {
    const uint32_t width = (degrees[0] + 1) * (degrees[1] + 1);
    if (samples.empty() || samples.size() > UINT32_MAX / width)
        throw std::invalid_argument("invalid spline sample count");
    SplineBasis b;
    std::array<SparseBasis*, 6> ops{&b, &b.du, &b.dv, &b.duu, &b.duv, &b.dvv};
    for (auto op : ops) {
        op->size = uint32_t(controls.size());
        op->count = uint32_t(samples.size());
        op->width = width;
        op->indices.reserve(width * samples.size());
        op->weights.reserve(width * samples.size());
    }
    for (auto [u, v] : samples)
        for (auto w : basis(u, v)) {
            size_t j = 0;
            for (float a : {w.value, w.du, w.dv, w.duu, w.duv, w.dvv}) {
                ops[j]->indices.push_back(w.index);
                ops[j++]->weights.push_back(a);
            }
        }
    return b;
}

tensor::Expr SparseBasis::apply(const tensor::Expr& x, bool transpose) const {
    using namespace tensor;
    auto shape = x.shape();
    if (shape.empty() || shape[0] != (transpose ? count : size))
        throw std::invalid_argument("wrong number of basis rows");
    const auto n = width * count;
    Shape scale(shape.size(), 1);
    scale[0] = n;
    auto coeff = constant(scale, weights), ids = constant({n}, indices);
    if (transpose) {
        std::vector<uint32_t> rows(n);
        for (uint32_t i = 0; i < n; ++i) rows[i] = i / width;
        // Store weighted samples once so the tensor planner can reduce each
        // control in fixed sample order, including repeated knots and seams.
        return scatter_sum(ids, materialize(gather(x, constant({n}, rows)) * coeff), size);
    }
    shape[0] = count;
    shape.insert(shape.begin() + 1, width);
    return sum(reshape(gather(x, ids) * coeff, shape), 1);
}
tensor::Expr SparseBasis::transposeApply(const tensor::Expr& x) const { return apply(x, true); }
std::unique_ptr<tensor::Tensor> SparseBasis::apply(Device& device, const tensor::TensorView& view,
                                                   bool transpose) const {
    using namespace tensor;
    auto x = input("rows", view.shape()), y = apply(x, transpose);
    auto result = std::make_unique<Tensor>(device, y.shape(), BufferUsageFlag::Storage | BufferUsageFlag::Shared);
    compile(device, std::array{x}, std::array{y})
        .run(device, std::array<Argument, 1>{view}, std::array{result->view()});
    return result;
}
std::unique_ptr<tensor::Tensor> SparseBasis::transposeApply(Device& device, const tensor::TensorView& x) const {
    return apply(device, x, true);
}

S::Derivatives BSplineSurface::derivatives(float u, float v) const {
    Derivatives d{};
    for (auto w : basis(u, v))
        for (int i = 0; i < 3; ++i) {
            float x = controls[w.index][i];
            d.position[i] += w.value * x;
            d.du[i] += w.du * x;
            d.dv[i] += w.dv * x;
            d.duu[i] += w.duu * x;
            d.duv[i] += w.duv * x;
            d.dvv[i] += w.dvv * x;
        }
    return d;
}

S::Point BSplineSurface::normal(float u, float v) const {
    auto d = derivatives(u, v);
    const auto& a = d.du;
    const auto& b = d.dv;
    Point n{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    float length = std::hypot(n[0], n[1], n[2]);
    if (!(length > 0)) throw std::invalid_argument("singular B-spline surface");
    for (auto& x : n) x /= length;
    return n;
}

TriangleMesh BSplineSurface::tessellate(uint32_t nu, uint32_t nv) const {
    checkGrid(nu, nv);
    checkGrid(uint64_t(nu) + 1, uint64_t(nv) + 1);
    if (uint64_t(nu)*nv > maxSize/2) throw std::invalid_argument("too many tessellation triangles");
    std::vector<Vec3f> points;
    std::vector<Vec3i> triangles;
    for (uint32_t j = 0; j <= nv; ++j)
        for (uint32_t i = 0; i <= nu; ++i) {
            auto p = evaluate(float(i) / nu, float(j) / nv);
            int r = int(points.size()), l = r - int(nu) - 1;
            points.push_back({p[0], p[1], p[2]});
            if (i && j) {
                triangles.push_back({l - 1, l, r});
                triangles.push_back({l - 1, r, r - 1});
            }
        }
    return TriangleMesh::fromTriangles(points, triangles);
}

void BSplineSurface::insert(unsigned axis, float t) {
    auto& k = knots[axis];
    auto p = degrees[axis];
    if (!(t > 0 && t < 1) || std::count(k.begin(), k.end(), t) >= p)
        throw std::invalid_argument("insert an interior knot of multiplicity below degree");
    const auto at = uint32_t(std::upper_bound(k.begin(), k.end(), t) - k.begin());
    Size next = counts;
    ++next[axis];
    checkGrid(next[0], next[1]);
    std::vector<Point> output(size_t(next[0]) * next[1]);
    for (uint32_t v = 0; v < next[1]; ++v)
        for (uint32_t u = 0; u < next[0]; ++u) {
            uint32_t i = axis ? v : u, stride = axis ? counts[0] : 1;
            auto src = size_t(v) * counts[0] + u;
            auto& target = output[v * next[0] + u];
            if (i < at - p)
                target = controls[src];
            else if (i >= at)
                target = controls[src - stride];
            else {
                float alpha = (t - k[i]) / (k[i + p] - k[i]);
                for (int j = 0; j < 3; ++j) target[j] = std::lerp(controls[src - stride][j], controls[src][j], alpha);
            }
        }
    k.insert(k.begin() + at, t);
    controls = std::move(output);
    counts = next;
}

void BSplineSurface::refine(uint32_t u, uint32_t v) {
    checkGrid(u, v);
    for (unsigned axis = 0; axis < 2; ++axis) {
        auto k = knots[axis];
        const auto n = axis ? v : u;
        for (size_t i = 1; i < k.size(); ++i)
            if (k[i] > k[i - 1])
                for (uint32_t j = 1; j < n; ++j) insert(axis, std::lerp(k[i - 1], k[i], float(j) / n));
    }
}
}  // namespace hotfish::geom
