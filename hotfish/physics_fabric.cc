// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#define HOTFISH_SAUCE
#include "physics_fabric.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <glm/glm.hpp>
#include <numeric>

#include "common.hpp"

extern "C" {
extern uint8_t spline_sample_comp_spv_data[];
extern unsigned spline_sample_comp_spv_size;
}

namespace hotfish::physics {
namespace {
using namespace detail;
using Flag = BufferUsageFlag;
using Index = uint32_t;
using Words = std::vector<Word>;
Index size32(size_t size) {
    if (size >= UINT32_MAX) throw std::length_error("fabric table exceeds 32-bit addressing");
    return Index(size);
}
Index bits(float x) { return std::bit_cast<Index>(x); }
glm::vec3 vec(Vec3 v) { return {v[0], v[1], v[2]}; }
Vec3 xyz(glm::vec3 v) { return {v.x, v.y, v.z}; }

template <class T>
BufferRegion store(ResourceGroup& group, const std::vector<T>& data, bool shared = false) {
    const size_t bytes = std::max<size_t>(16, data.size() * sizeof(T));
    auto* buffer = group.allocateBuffer(bytes, Flag::Storage | (shared ? Flag::Shared : Flag::Writable));
    if (!data.empty()) buffer->setData(0, data.begin(), data.end());
    return {buffer, 0, bytes};
}

void validateMaterial(const FabricMaterial& m) {
    for (auto x : {m.areaDensity, m.warpStiffness, m.weftStiffness, m.shearStiffness, m.bendingStiffness, m.damping})
        if (!(x >= 0 && std::isfinite(x))) throw std::invalid_argument("invalid fabric coefficient");
    if (m.areaDensity == 0 || !std::isfinite(m.grainAngle) || !std::isfinite(m.coupling) ||
        m.coupling * m.coupling > m.warpStiffness * m.weftStiffness)
        throw std::invalid_argument("invalid density, grain angle or membrane coupling");
}

// Four Gauss points integrate products of cubic basis functions on each span.
std::vector<std::pair<float, float>> gauss(const std::vector<float>& knots) {
    std::vector<std::pair<float, float>> points;
    for (size_t i = 1; i < knots.size(); ++i) {
        float r = (knots[i] - knots[i - 1]) * .5f, c = knots[i - 1] + r;
        if (r == 0) continue;
        for (float sign : {-1.f, 1.f}) {
            points.emplace_back(c + sign * r * .86113631f, r * .34785485f);
            points.emplace_back(c + sign * r * .33998104f, r * .65214515f);
        }
    }
    return points;
}
}  // namespace

std::vector<float> surfaceWeights(const geom::BSplineSurface& panel, std::span<const char> encoded) {
    ImageReader image(encoded.data(), encoded.size());
    auto pixel = [&](int x, int y) {
        const auto* p = reinterpret_cast<const unsigned char*>(image.pixels) + 4 * (size_t(y) * image.width + x);
        return (77 * p[0] + 150 * p[1] + 29 * p[2]) / (255.f * 256);
    };
    return surfaceWeights(panel, [&](double u, double v) {
        const double x = u * (image.width - 1), y = (1 - v) * (image.height - 1);
        int a = int(x), b = int(y), c = std::min(a + 1, image.width - 1), d = std::min(b + 1, image.height - 1);
        return std::lerp(std::lerp(pixel(a, b), pixel(c, b), x - a), std::lerp(pixel(a, d), pixel(c, d), x - a), y - b);
    });
}

std::vector<float> surfaceWeights(const geom::BSplineSurface& panel,
                                  const std::function<float(double, double)>& field) {
    auto site = [](const auto& knots, Index i, Index degree) {
        return std::accumulate(knots.begin() + i + 1, knots.begin() + i + degree + 1, 0.) / degree;
    };
    const auto [nu, nv] = panel.shape();
    std::vector<float> result;
    for (Index j = 0; j < nv; ++j)
        for (Index i = 0; i < nu; ++i) {
            double u = site(panel.knotsU(), i, panel.degree()[0]);
            double v = site(panel.knotsV(), j, panel.degree()[1]);
            result.push_back(field(u, v));
        }
    return result;
}

detail::Panel::Panel(Surface patch, FabricMaterial material, uint32_t start, ContactMaterial contact, float thickness,
                     Surface::Size sampling)
    : surface(std::move(patch)),
      fabric(material),
      first(start),
      contact(contact),
      thickness(thickness),
      resolution(sampling),
      areas(surface.controlPoints().size()) {
    const auto& m = fabric;
    validateMaterial(m);
    auto size = surface.shape(), degree = surface.degree();
    for (int axis = 0; axis < 2; ++axis) {
        const auto& k = axis ? surface.knotsV() : surface.knotsU();
        for (uint32_t i = degree[axis] + 1; i < size[axis]; ++i)
            if (k[i] == k[i - degree[axis] + 1]) throw std::invalid_argument("spline shells require C1 continuity");
        if (!resolution[axis]) resolution[axis] = 2 * (size[axis] - degree[axis]);
    }
    if (resolution[0] == UINT32_MAX || (uint64_t(resolution[0]) + 1) * (uint64_t(resolution[1]) + 1) > UINT32_MAX / 16)
        throw std::invalid_argument("collision resolution too large");
    auto us = gauss(surface.knotsU()), vs = gauss(surface.knotsV());
    for (auto [v, b] : vs)
        for (auto [u, a] : us) {
            auto d = surface.derivatives(u, v);
            auto U = vec(d.du), V = vec(d.dv), N = glm::cross(U, V);
            float jac = glm::length(N);
            if (!(jac > 0 && std::isfinite(jac))) throw std::invalid_argument("singular fabric rest metric");
            N /= jac;
            auto X = glm::normalize(U);
            X = std::cos(m.grainAngle) * X + std::sin(m.grainAngle) * glm::cross(N, X);
            auto Y = glm::cross(N, X);
            // Pull reference warp/weft directions back to the parameter plane.
            auto dualU = glm::cross(V, N) / jac, dualV = glm::cross(N, U) / jac;
            glm::vec2 x(glm::dot(X, dualU), glm::dot(X, dualV)), y(glm::dot(Y, dualU), glm::dot(Y, dualV));
            auto basis = surface.basis(u, v);
            glm::vec3 curvature(0);
            for (auto& w : basis) {
                glm::vec2 g(w.du, w.dv);
                glm::mat2 H(w.duu, w.duv, w.duv, w.dvv);
                w.du = glm::dot(g, x);
                w.dv = glm::dot(g, y);
                w.duu = glm::dot(x, H * x);
                w.duv = glm::dot(x, H * y);
                w.dvv = glm::dot(y, H * y);
                curvature += glm::vec3(w.duu, w.duv, w.dvv) * glm::dot(vec(surface.controlPoints()[w.index]), N);
                areas[w.index] += w.value * jac * a * b;
            }
            quadrature.push_back({jac * a * b, xyz(curvature), std::move(basis)});
        }
}

Constraint detail::FabricModel::add(std::vector<Anchor> rows) {
    if (rows.empty()) throw std::invalid_argument("empty constraint");
    for (auto& row : rows) {
        auto [weight, k, d] = row.pin;
        if (!(weight >= 0 && weight <= 1 && k > 0 && d >= 0 && std::isfinite(k) && std::isfinite(d)) ||
            !std::ranges::all_of(row.target, [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument(
                "expected finite targets, weights in [0,1], positive stiffness and nonnegative damping");
    }
    auto handle = Constraint(size32(constraints.size()));
    constraints.push_back(std::move(rows));
    return handle;
}

detail::FabricPass::FabricPass(ResourceGroup& group, const FabricModel& fabric, SoftTopology& topology, uint32_t batch,
                               bool collision)
    : realCount(size32(topology.vertices.size())) {
    Words samples, data(2), field;
    std::vector<Words> incident(realCount), transfer(realCount);
    std::array<Words, 16> colors;
    for (const auto& [id, p] : fabric.panels) {
        const auto& m = p.fabric;
        const auto& cp = p.surface.controlPoints();
        const auto nu = p.surface.shape()[0];
        const auto [du, dv] = p.surface.degree();
        for (Index i = 0; i < cp.size(); ++i)
            colors[(i % nu) % (du + 1) + (du + 1) * ((i / nu) % (dv + 1))].push_back({p.first + i});
        auto law = size32(fields.size());
        fields.emplace(id, Field{{size32(field.size() / 2), size32(p.quadrature.size())}, m});
        for (const auto& q : p.quadrature) {
            const Index at = size32(data.size());
            data.push_back({bits(q.area), bits(q.curvature[0]), bits(q.curvature[1]), bits(q.curvature[2])});
            data.push_back({size32(field.size()), law, size32(q.basis.size())});
            field.push_back(
                {bits(m.warpStiffness), bits(m.weftStiffness), bits(m.shearStiffness), bits(m.bendingStiffness)});
            field.push_back({bits(m.damping), bits(m.coupling)});
            for (auto w : q.basis) {
                auto i = p.first + w.index;
                incident[i].push_back({at, size32(data.size())});
                data.push_back({i, bits(w.du), bits(w.dv), bits(w.duu)});
                data.push_back({bits(w.duv), bits(w.dvv)});
            }
        }
        if (!collision) continue;
        // Sample masses partition the physical mass. These are collision witnesses,
        // never additional degrees of freedom in the public position tensor.
        auto [u, v] = p.resolution;
        auto mesh = p.surface.tessellate(u, v);
        auto first = size32(topology.vertices.size());
        std::vector<float> mass(mesh.numVertices());
        for (int f = 0; f < mesh.numTriangles(); ++f) {
            auto t = mesh.indices()[f];
            std::array<Index, 3> face{Index(t[0]), Index(t[1]), Index(t[2])};
            auto get = [&](Index i) {
                auto a = mesh.positions()[i];
                return glm::vec3(a.x, a.y, a.z);
            };
            auto A = get(face[0]), B = get(face[1]), C = get(face[2]);
            float share = glm::length(glm::cross(B - A, C - A)) * m.areaDensity / 6;
            for (auto& i : face) {
                mass[i] += share;
                i += first;
            }
            topology.faces.push_back({face, id, p.contact.friction, p.thickness * .5f});
        }
        for (Index j = 0; j <= v; ++j)
            for (Index i = 0; i <= u; ++i) {
                auto basis = p.surface.basis(float(i) / u, float(j) / v);
                Index r = j * (u + 1) + i, sample = first + r;
                if (!(mass[r] > 0 && std::isfinite(1 / mass[r])))
                    throw std::invalid_argument("degenerate collision mesh");
                auto point = mesh.positions()[r];
                bool fixed = true;
                samples.push_back({size32(data.size()), size32(basis.size())});
                for (auto w : basis) {
                    auto k = p.first + w.index;
                    data.push_back({k, bits(w.value)});
                    if (w.value == 0) continue;
                    fixed &= topology.vertices[k].inverseMass == 0;
                    transfer[k].push_back({sample, bits(w.value * mass[r])});
                }
                topology.vertices.push_back({{point.x, point.y, point.z}, fixed ? 0.f : 1 / mass[r]});
            }
    }
    auto append = [&](const Words& rows) {
        auto at = size32(data.size());
        data.insert(data.end(), rows.begin(), rows.end());
        return at;
    };
    Index samplesAt = append(samples);
    Words controls;
    for (Index i = 0; i < realCount; ++i)
        controls.push_back(
            {append(incident[i]), size32(incident[i].size()), append(transfer[i]), size32(transfer[i].size())});
    Index controlsAt = append(controls);
    Words buckets;
    for (auto& rows : colors)
        if (!rows.empty()) {
            buckets.push_back({append(rows), size32(rows.size())});
            colorSizes.push_back(size32(rows.size()));
        }
    Index colorsAt = append(buckets);
    std::vector<Vec3> target;
    std::vector<float> weight;
    Words rows;
    for (const auto& set : fabric.constraints) {
        ranges.push_back({size32(weight.size()), size32(set.size())});
        for (auto& row : set) {
            target.push_back(row.target);
            weight.push_back(row.pin.weight);
            rows.push_back({size32(data.size()), size32(row.controls.size()), row.rigid, Index(row.fold)});
            rows.push_back({bits(row.pin.stiffness), bits(row.pin.damping), bits(row.angle)});
            for (auto [i, w] : row.controls) data.push_back({i, bits(w[0]), bits(w[1]), bits(w[2])});
        }
    }
    rowCount = size32(weight.size());
    Index rowsAt = append(rows);
    data[0] = {realCount, samplesAt, size32(samples.size()), controlsAt};
    data[1] = {colorsAt, size32(buckets.size()), rowsAt, rowCount};
    this->data = store(group, data);
    targets = store(group, target, true);
    weights = store(group, weight, true);
    size_t bytes = std::max<size_t>(1, size32(size_t(batch) * rowCount)) * sizeof(Word);
    multipliers = {group.allocateBuffer(bytes, Flag::Storage | Flag::Writable), 0, bytes};
    coefficients = store(group, field, true);
    auto shader = Shader::compile(elementShader(fabric, false), ShaderType::compute);
    pipeline = group.addComputePipeline(shader, 11, 32);
    if (!colorSizes.empty()) {
        auto blocks = Shader::compile(elementShader(fabric, true), ShaderType::compute);
        elastic = group.addComputePipeline(blocks, 11, 32);
    }
}

void detail::FabricPass::update(uint32_t body, std::span<const FabricMaterial> field) {
    const auto& [range, rest] = fields.at(body);
    if (field.size() != 1 && field.size() != range.count)
        throw std::invalid_argument("expected one material or one per quadrature point");
    Words words;
    for (uint32_t i = 0; i < range.count; ++i) {
        const auto& m = field[field.size() == 1 ? 0 : i];
        validateMaterial(m);
        if (rest.areaDensity != m.areaDensity || rest.grainAngle != m.grainAngle)
            throw std::invalid_argument("density and grain angle require rebuilding the rest geometry");
        words.push_back(
            {bits(m.warpStiffness), bits(m.weftStiffness), bits(m.shearStiffness), bits(m.bendingStiffness)});
        words.push_back({bits(m.damping), bits(m.coupling)});
    }
    coefficients.buffer->setData(2 * sizeof(Word) * range.first, words.begin(), words.end());
}

struct SampledSurface::Impl {
    std::unique_ptr<ResourceGroup> resources;
    Device* device;
    ComputePipeline* pipeline;
    std::array<ComputeBinding, 5> bindings;
    std::array<Index, 3> pc;
    std::array<std::unique_ptr<tensor::Tensor>, 3> attributes;
    std::vector<Vec3> rest, normals;
    std::vector<detail::UV> uv;
    std::vector<std::array<Index, 3>> triangles;
    ComputeDispatch command() const {
        auto groups = (pc[0] + 63) / 64, x = std::min(groups, 65535u);
        return {pipeline, bindings, std::as_bytes(std::span(pc)), {x, (groups + x - 1) / x, 1}};
    }
};

std::unique_ptr<SampledSurface> detail::sample(ResourceGroup& resources, const Surface& surface,
                                               const tensor::Tensor& positions, Index offset,
                                               Surface::Size resolution) {
    auto [u, v] = resolution;
    if (!u || !v || u == UINT32_MAX || (uint64_t(u) + 1) * (uint64_t(v) + 1) > UINT32_MAX / 16)
        throw std::invalid_argument("invalid surface sampling resolution");
    auto s = std::make_unique<SampledSurface::Impl>();
    s->resources = resources.addResourceGroup();
    s->device = resources.ownerDevice();
    auto& group = *s->resources;
    Words table;
    for (Index j = 0; j <= v; ++j)
        for (Index i = 0; i <= u; ++i) {
            float x = float(i) / u, y = float(j) / v;
            for (auto w : surface.basis(x, y)) table.push_back({w.index, bits(w.value), bits(w.du), bits(w.dv)});
            s->rest.push_back(surface.evaluate(x, y));
            s->normals.push_back(surface.normal(x, y));
            s->uv.push_back({x, y});
            if (i && j) {
                Index r = j * (u + 1) + i, l = r - u - 1;
                s->triangles.push_back({l - 1, l, r});
                s->triangles.push_back({l - 1, r, r - 1});
            }
        }
    auto n = size32(s->rest.size());
    s->pc = {n, size32(table.size() / n), offset};
    s->bindings[0] = {positions.view().region(), ComputeAccess::read};
    s->bindings[1] = {store(group, table), ComputeAccess::read};
    for (Index i = 0; i < 3; ++i) {
        auto& t = s->attributes[i];
        t = std::make_unique<tensor::Tensor>(group, tensor::Shape{n, 3}, Flag::Storage | Flag::Vertices | Flag::Shared);
        s->bindings[2 + i] = {t->view().region(), ComputeAccess::write};
    }
    s->pipeline = group.addComputePipeline(Shader(spline_sample_comp_spv_data, spline_sample_comp_spv_size), 5, 12);
    auto result = std::make_unique<SampledSurface>(std::move(s));
    result->update();
    return result;
}

SampledSurface::SampledSurface(std::unique_ptr<Impl> data) : impl(std::move(data)) {}
SampledSurface::~SampledSurface() = default;
void SampledSurface::record(DrawContext& frame) const {
    if (frame.ownerDevice() != impl->device) throw std::invalid_argument("surface belongs to another device");
    frame.dispatch(impl->command());
}
void SampledSurface::update() const { impl->device->dispatch(impl->command()); }
const tensor::Tensor& SampledSurface::positions() const { return *impl->attributes[0]; }
const tensor::Tensor& SampledSurface::normals() const { return *impl->attributes[1]; }
const tensor::Tensor& SampledSurface::tangents() const { return *impl->attributes[2]; }
const std::vector<Vec3>& SampledSurface::restPositions() const { return impl->rest; }
const std::vector<Vec3>& SampledSurface::restNormals() const { return impl->normals; }
const std::vector<detail::UV>& SampledSurface::texcoords() const { return impl->uv; }
const std::vector<std::array<Index, 3>>& SampledSurface::triangles() const { return impl->triangles; }

}  // namespace hotfish::physics
