// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/physics.hpp>
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>

namespace hotfish::physics {

// Bound surface storage independently of the input grid. Refinement can
// otherwise turn even a tiny field into billions of probes.
static constexpr std::size_t maxSurfaceSamples = 32 * 1024 * 1024;

struct SDFCollider::SampleCache {
    std::once_flag once;
    std::vector<SurfaceSample> samples;
};

SDFCollider::SDFCollider(const geom::SignedDistanceField& field, float margin, std::optional<float> sampleSpacing)
    : grid(std::make_shared<geom::SignedDistanceField>(field)), cache(std::make_shared<SampleCache>()),
      clearance(margin), spacing(sampleSpacing.value_or(field.voxelSize())) {
    if (!std::isfinite(spacing) || !(spacing > 0))
        throw std::invalid_argument("SDF sample spacing must be finite and positive");
    const double divisions = std::ceil(double(field.voxelSize()) / spacing);
    if (divisions * divisions > maxSurfaceSamples)
        throw std::invalid_argument("SDF sample spacing requires too many subdivisions per voxel face");
    if (!(margin >= 0) || !std::isfinite(margin))
        throw std::invalid_argument("SDF margin must be nonnegative and finite");
    const auto [nx, ny, nz] = field.size();
    const auto values = field.values();
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < ny; ++y)
            for (uint32_t x = 0; x < nx; ++x)
                if ((x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1) &&
                    values[(std::size_t(z) * ny + y) * nx + x] <= margin)
                    throw std::invalid_argument("SDF contact margin must fit inside the positive grid boundary");
    if (std::ranges::none_of(values, [](float d) { return d < 0; }))
        throw std::invalid_argument("SDF collider must contain an interior");
}

namespace {

using Sample = SDFCollider::SurfaceSample;

// Intersect lines parallel to each grid axis with the trilinear zero set.
// Every sign-changing lattice edge participates, including cavities and
// disconnected components. Only mixed cells need sub-voxel subdivision.
std::vector<Sample> sampleSurface(const geom::SignedDistanceField& field, float spacing) {
    const auto [nx, ny, nz] = field.size();
    const auto values = field.values();
    const auto origin = field.origin();
    const double h = field.voxelSize();
    const auto divisions = uint32_t(std::ceil(h / spacing));
    const uint32_t stride[] = {1, nx, nx*ny};
    std::vector<Sample> result;
    struct Bin { std::size_t index; double error; };
    std::map<std::array<int, 4>, Bin> bins;

    const auto emit = [&](std::array<double, 3> cell, int axis, bool outward) {
        Vec3 point;
        for (int k = 0; k < 3; ++k)
            point[k] = float(origin[k] + h * cell[k]);
        // The three projected sampling densities add in proportion to
        // |nx| + |ny| + |nz| for a unit normal. Compensate for that bias.
        const auto n = field.sample({point[0], point[1], point[2]}).gradient;
        const double sum = std::abs(double(n.x)) + std::abs(double(n.y)) + std::abs(double(n.z));
        const double step = h / divisions;
        const float weight = float(step * step * (sum > 0 ? std::hypot(double(n.x), n.y, n.z) / sum : 1.));
        if (spacing > h) {
            // Coarsen after finding crossings. Retain a real surface point
            // and keep opposing sides of a thin wall in separate bins.
            std::array<int, 4> key{0, 0, 0, 2*axis + int(outward)};
            double error = 0;
            for (int k = 0; k < 3; ++k) {
                const double x = cell[k] * h / spacing;
                key[k] = int(std::floor(x));
                const double offset = x - key[k] - .5;
                error += offset * offset;
            }
            auto [it, fresh] = bins.try_emplace(key, Bin{result.size(), error});
            if (!fresh) {
                auto& sample = result[it->second.index];
                sample.weight += weight;
                if (error < it->second.error) {
                    sample.point = point;
                    it->second.error = error;
                }
                return;
            }
        }
        if (result.size() == maxSurfaceSamples)
            throw std::length_error("SDF surface exceeds 32M probes, increase sample spacing");
        result.push_back({point, weight});
    };

    for (uint32_t z = 0; z + 1 < nz; ++z)
        for (uint32_t y = 0; y + 1 < ny; ++y)
            for (uint32_t x = 0; x + 1 < nx; ++x) {
                const auto* v = values.data() + x + nx*(y + ny*z);
                if (divisions > 1) {
                    // Trilinear interpolation cannot change sign within a uniform cell.
                    const auto same = [&](uint32_t i) { return (v[i] < 0) == (v[0] < 0); };
                    const auto layer = stride[2];
                    if (same(1) && same(nx) && same(nx+1) && same(layer) &&
                        same(layer+1) && same(layer+nx) && same(layer+nx+1))
                        continue;
                }
                const std::array<double, 3> cell{double(x), double(y), double(z)};
                for (int axis = 0; axis < 3; ++axis) {
                    const int u = (axis + 1) % 3, w = (axis + 2) % 3;
                    const auto a = stride[axis], b = stride[u], c = stride[w];
                    const auto cross = [&](double f, double g, double lo, double hi) {
                        if ((lo < 0) == (hi < 0)) return;
                        auto p = cell;
                        p[u] += f;
                        p[w] += g;
                        p[axis] += lo / (lo - hi);
                        emit(p, axis, lo < 0);
                    };
                    if (divisions == 1) {
                        cross(0, 0, v[0], v[a]);
                        continue;
                    }
                    // Half-open faces assign each line to exactly one cell.
                    // The omitted upper grid boundaries are strictly positive.
                    for (uint32_t i = 0; i < divisions; ++i) {
                        const double f = double(i) / divisions;
                        const auto lerp = [&](uint32_t j) { return std::lerp(double(v[j]), double(v[j+b]), f); };
                        const double l0 = lerp(0), l1 = lerp(c), h0 = lerp(a), h1 = lerp(a+c);
                        for (uint32_t j = 0; j < divisions; ++j) {
                            const double g = double(j) / divisions;
                            cross(f, g, std::lerp(l0,l1,g), std::lerp(h0,h1,g));
                        }
                    }
                }
            }
    return result;
}

} // namespace

std::span<const SDFCollider::SurfaceSample> SDFCollider::surfaceSamples() const {
    std::call_once(cache->once, [&] { cache->samples = sampleSurface(*grid, spacing); });
    return cache->samples;
}

} // namespace hotfish::physics
