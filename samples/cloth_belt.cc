// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// A freely draped B-spline poncho with a pre-threaded elastic rope belt.
// Run with --headless for measurements.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <hotfish/physics.hpp>
#include <hotfish/surface.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "cloth_collision.hpp"
#include "cloth_walk.hpp"

namespace {
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::geom;
using namespace cloth_demo;
using namespace tensor;
using physics::Face;

static_assert(sizeof(glm::vec3) == 3 * sizeof(float));
constexpr double dt = 1. / 360, settling = .4, walkStart = 1.10;
constexpr uint32_t maxSteps = 8, stepsPerFrame = 6, sides = 12;
constexpr float radius = .009f;
constexpr double pi = std::numbers::pi;
constexpr double shoulder = .40;
constexpr glm::dvec3 center(.028, -.044, 0);

struct Pattern {
    std::vector<glm::vec3> seed, points, ropeRest;
    std::vector<SparseBasis> bases;
    std::vector<float> areas, controlAreas;
    std::vector<uint32_t> controls, samples;
    std::vector<BSplineSurface> panels, patterns;
    std::vector<uint32_t> mapping;
    std::vector<Face> faces;
    physics::Segments segments;
    std::vector<bool> waist;
    std::array<std::vector<uint32_t>, 2> shoulderSamples;

    Pattern() {
        garment();
        contactGrid();
        belt();
    }

    void garment() {
        // Join the lower side edges below the armholes as well as the shoulders.
        // The two panels surround both thighs even when the legs cross in projection.
        constexpr uint32_t width = 16, length = 23;
        auto flat = BSplineSurface::rectangle(1, 1, {width - 1, length - 1}, {2, 2});
        for (bool back : {false, true}) {
            std::vector<BSplineSurface::Point> panel, pattern;
            for (uint32_t j = 0; j <= length; ++j) {
                auto row = back ? length - j : j;
                for (uint32_t i = 0; i <= width; ++i) {
                    double u = 2. * i / width - 1, x, z;
                    // Slope the starting panels over the arms without changing the flat cut.
                    double drop = .095 * u * u, depth = .205 - .035 * u * u;
                    if (row < 18) {
                        z = .83 + .036 * row - drop * std::max(0., (row - 12.) / 6);
                        double wrap = std::min(1., (18 - row) / 7.);
                        wrap *= wrap;
                        double flare = std::max(0., 1 - row / 11.);
                        x = (1 - wrap) * shoulder * u + wrap * (.215 + .072 * flare) * std::sin(pi / 2 * u);
                        depth = (1 - wrap) * depth + wrap * (.175 + .103 * flare) * std::cos(pi / 2 * u);
                    } else {
                        // Shorten the arc towards each sleeve and stop short of the neck.
                        double neck = std::max(0., 1 - 4 * u * u);
                        double angle = (row - 18.) / (length - 18) * (pi / 2 - .75 * neck);
                        x = shoulder * u;
                        depth *= std::cos(angle);
                        if (row == length - 1 && std::abs(u) >= .5)
                            angle = pi / 2;  // Horizontal cross-seam tangent.
                        z = 1.48 - drop + (.242 - .16 * u * u) * std::sin(angle);
                    }
                    const bool side = (i == 0 || i == width) && row <= 11;
                    if (back && (side || (j == 0 && std::abs(u) >= .5))) {
                        mapping.push_back(mapping[row * (width + 1) + i]);
                    } else {
                        mapping.push_back(seed.size());
                        seed.emplace_back(center + glm::dvec3(x, back ? depth : -depth, z));
                    }
                    auto p = seed[mapping.back()];
                    panel.push_back({p.x, p.y, p.z});
                    // Flat cutting pattern in metres with a flared hem and collar cutout.
                    double halfWidth = .26 + .186 * std::max(0., 1 - row / 11.)
                                       + (.35 - .26) * std::clamp((row - 11.) / 7, 0., 1.);
                    double y = .038 * std::min(row, 18u) + .052 * std::max(0., row - 18.);
                    y -= .086 * std::max(0., 1 - 4 * u * u) * std::max(0., (row - 18.) / 5);
                    y -= .038 * 18 + .052 * 5;
                    y += .065 * u * u * std::min(1., (length - row) / 5.);  // Taper the sleeve edge.
                    pattern.push_back({float(halfWidth * u), float(back ? -y : y), 0});
                }
            }
            patterns.emplace_back(std::move(pattern), flat.knotsU(), flat.knotsV(), flat.degree());
            panels.emplace_back(std::move(panel), flat.knotsU(), flat.knotsV(), flat.degree());
        }
    }

    // Keep the collision tessellation independent of both controls and rendering.
    void contactGrid() {
        constexpr uint32_t w = 25, h = 33;
        std::vector<uint32_t> grid;
        std::vector<glm::vec3> rest;
        for (auto& panel : panels) {
            std::vector<std::array<float, 2>> uv;
            for (uint32_t j = 0; j <= h; ++j) {
                for (uint32_t i = 0; i <= w; ++i) {
                    float u = float(i) / w, v = float(j) / h;
                    auto [x, y, z] = panel.evaluate(u, v);
                    glm::vec3 point(x, y, z);
                    // The back runs from shoulders to hem, opposite to the front.
                    // Keep both flat pattern positions even when the seam has one collision vertex.
                    auto front = (h - j) * (w + 1) + i;
                    auto k = uint32_t(grid.size());
                    auto flat = patterns[bases.size()].evaluate(u, v);
                    rest.emplace_back(flat[0], flat[1], flat[2]);
                    if (!bases.empty() && glm::distance(point, points[front]) < 1e-6f) {
                        grid.push_back(front);
                    } else {
                        grid.push_back(points.size());
                        points.push_back(point);
                        uv.push_back({u, v});
                    }
                    if ((bases.empty() ? h - j : j) <= 4 && std::min(i, w - i) <= 4)
                        shoulderSamples[i > w / 2].push_back(grid.back());
                    if (i && j) {
                        auto a = k - w - 2, b = k - w - 1, c = k, d = k - 1;
                        faces.push_back({a, b, c});
                        faces.push_back({a, c, d});
                    }
                }
            }
            bases.push_back(panel.basis(uv));
        }
        // Density cancels in the mass-weighted transfer of corrections.
        areas.resize(points.size());
        for (auto& face : faces) {
            auto [a, b, c] = face;
            auto share = glm::length(glm::cross(rest[b] - rest[a], rest[c] - rest[a])) / 6.f;
            for (auto& i : face) {
                i = grid[i];
                areas[i] += share;
            }
        }
        // Collect the nonzero support of each sample for local motion bounds.
        uint32_t offset = 0, first = 0;
        controlAreas.resize(seed.size());
        for (auto& b : bases) {
            for (uint32_t j = 0; j < b.controlIndices().size(); ++j) {
                auto weight = b.coefficients()[j];
                if (weight <= 0)
                    continue;
                auto control = mapping[first + b.controlIndices()[j]], sample = offset + j / b.rowWidth();
                controls.push_back(control);
                samples.push_back(sample);
                controlAreas[control] += weight * areas[sample];
            }
            offset += b.sampleCount();
            first += b.controlCount();
        }
        if (std::ranges::min(controlAreas) <= 0)
            throw std::runtime_error("contact grid must cover every control");
    }

    void belt() {
        // Trace one continuous strand from the left tip, around the waist,
        // then twice through the first loop in opposite directions.
        const glm::dvec3 left[] = {{-.125, -.025, .03}, {-.064, 0, .033},   {.025, 0, .033},  {.058, 0, .025},
                                   {.074, 0, 0},        {.058, 0, -.025},   {.025, 0, -.033}, {-.068, 0, -.033},
                                   {-.14, .016, -.065}, {-.255, .026, -.375}};
        const glm::dvec3 right[] = {
            {.125, -.025, .03},  {.091, .034, .018},   {.02, .034, .014},     {0, 0, .014},     {-.015, -.030, .014},
            {-.034, -.032, .05}, {-.043, 0, .067},     {-.052, .032, .051},   {-.055, .034, 0}, {-.052, .032, -.051},
            {-.043, 0, -.067},   {-.034, -.032, -.05}, {-.015, -.030, -.014}, {0, 0, -.014},    {.02, .034, -.014},
            {.088, .034, -.02},  {.15, .045, -.10},    {.235, .045, -.40}};
        constexpr glm::dvec3 bight(.70, .8, .86);
        std::vector<glm::dvec3> curve;
        for (auto it = std::rbegin(left); it != std::rend(left); ++it)
            curve.push_back(bight * *it);
        const auto begin = curve.size() - 1;
        constexpr int intervals = 34;
        constexpr double gap = .325;
        for (int i = 1; i < intervals; ++i) {
            double a = gap + (2 * pi - 2 * gap) * i / intervals;
            curve.emplace_back(-.273 * std::sin(a), .233 * std::cos(a) - .233, .03);
        }
        const auto end = curve.size();
        for (auto point : right)
            curve.push_back(bight * point);
        auto append = [&](glm::dvec3 p, bool ring) {
            // Start below the armholes, clear of both flared panel edges.
            auto world = [](glm::dvec3 v) { return center + glm::dvec3(v.x, -.233 - v.y, 1.19 + v.z); };
            const auto id = uint32_t(points.size());
            if (!ropeRest.empty())
                segments.push_back({id - 1, id});
            points.emplace_back(world(p));
            ropeRest.emplace_back(world(ring ? glm::dvec3(.53 * p.x, .53 * (p.y + .233) - .233, p.z)
                                             : glm::dvec3(.71 * p.x, .86 * p.y - .09, .9 * p.z)));
            waist.push_back(ring);
        };
        for (size_t i = 0; i + 1 < curve.size(); ++i) {
            auto delta = curve[i + 1] - curve[i];
            // A subdivided waist segment would shorten to less than a rope diameter.
            bool ring = begin <= i && i < end;
            int steps = ring ? 1 : std::max(1, int(std::nearbyint(glm::length(delta) / .030)));
            for (int k = 0; k < steps; ++k)
                append(curve[i] + delta * (double(k) / steps), ring);
        }
        append(curve.back(), false);
    }
};

TensorView storage(ResourceGroup& resources, Shape shape) {
    const size_t size = std::accumulate(shape.begin(), shape.end(), sizeof(float), std::multiplies<>());
    return {{resources.allocateBuffer(size, {}), 0, size}, std::move(shape)};
}

std::vector<physics::Vec3> coordinates(std::span<const glm::vec3> points) {
    std::vector<physics::Vec3> result;
    result.reserve(points.size());
    for (auto p : points)
        result.push_back({p.x, p.y, p.z});
    return result;
}

void put(const TensorView& view, const auto& data) { view.region().buffer->setData(data.begin(), data.end()); }

Expr rows(uint32_t start, uint32_t count) {
    std::vector<uint32_t> ids(count);
    std::iota(ids.begin(), ids.end(), start);
    return constant({count}, ids);
}

std::vector<float> contactRadii(uint32_t cloth, uint32_t rope) {
    std::vector<float> radii(cloth, .003f);
    radii.resize(cloth + rope, radius);
    return radii;
}

struct Outfit {
    uint32_t nc, nr, n;
    Tensor positions, state, ropeGoal, ropeBlocks;
    physics::Surface topology;
    physics::SurfaceIndex index;
    physics::Rods rope;
    TensorView velocity, projected, controlX;
    Sequence begin, sweep, project, finish;
    Outfit(Device& device, const Pattern& p)
        : nc(p.points.size() - p.ropeRest.size()),
          nr(p.ropeRest.size()),
          n(nc + nr),
          positions(device, {n, 3}),
          state(device, {n, 3}),
          ropeGoal(device, {nr, 3}),
          ropeBlocks(device, {nr, 3, 3}),
          topology(device, coordinates(p.points), p.faces, p.segments),
          index(topology.index(state, contactRadii(nc, nr), 64, -INFINITY, .046f)),
          rope(device, coordinates(p.ropeRest), {}, 70, .00009f, .026f),
          velocity(storage(device, {n, 3})),
          projected(storage(device, {n, 3})),
          controlX(storage(device, {uint32_t(p.seed.size()), 3})) {
        const auto clock = storage(device, {1});
        rope.setPose(coordinates(std::span(p.points).subspan(nc)));
        put(positions.view(), p.points);
        put(velocity, std::vector<float>(3 * n));
        put(clock, std::array{0.f});

        physics::Model model;
        // At 2% Green strain this cloth carries 12 N/m in warp and 17 N/m in weft.
        // Low compression moduli approximate buckling into sub-grid wrinkles.
        physics::FabricMaterial material{.32f, 600, 850, 2, .000045f, .005f};
        material.bendingDamping = .003f;
        material.warpBendingStiffness = .000035f;
        material.weftBendingStiffness = .000060f;
        material.twistStiffness = .000040f;
        material.warpCompressionStiffness = .6f;
        material.weftCompressionStiffness = .85f;
        uint32_t k = p.seed.size(), w = p.panels.front().shape()[0], half = p.mapping.size() / 2;
        std::vector<float> masses(k), factors;
        std::vector<uint32_t> seamIds, groups(k);
        std::iota(groups.begin(), groups.end(), 0);
        std::array<physics::DeformableBody, 2> bodies;
        for (uint32_t side = 0; side < 2; ++side) {
            bodies[side] = model.addShell(p.patterns[side], material);
            auto index = side * half;
            for (float m : model.fabricMasses(bodies[side]))
                masses[p.mapping[index++]] += m;
        }
        for (uint32_t i = 0; i < w; ++i) {
            auto a = p.mapping[half - 2 * w + i], b = p.mapping[half - w + i], c = p.mapping[half + w + i];
            // For matching clamped knots, C1 requires a - 2b + c = 0.
            // Project in the lumped mass metric and truncate the triple together.
            if (b == p.mapping[half + i]) {
                seamIds.insert(seamIds.end(), {a, b, c});
                auto denom = 1 / masses[a] + 4 / masses[b] + 1 / masses[c];
                factors.insert(factors.end(), {1 / masses[a] / denom, -2 / masses[b] / denom, 1 / masses[c] / denom});
                groups[a] = groups[c] = b;
            }
        }
        uint32_t count = seamIds.size() / 3;
        auto triples = constant({3 * count}, seamIds), projection = constant({count, 3, 1}, factors);
        auto groupIds = constant({k}, groups);
        auto controlV = storage(device, {k, 3});
        auto target = storage(device, {k, 3}), accepted = storage(device, {k, 3});
        put(controlX, p.seed);
        put(controlV, std::vector<float>(3 * k));
        auto clothIds = rows(0, nc), ropeIds = rows(nc, nr);
        auto panelIds = constant({uint32_t(p.mapping.size())}, p.mapping);
        // Sample each unique vertex once. Accumulate loads at shared controls.
        auto sample = [&](Expr q) {
            auto panels = reshape(q[panelIds], {2, uint32_t(p.mapping.size() / 2), 3});
            return concat(std::array{p.bases[0].apply(select(panels, 0, 0)), p.bases[1].apply(select(panels, 0, 1))});
        };
        auto split = p.bases[0].sampleCount();
        auto front = rows(0, split), back = rows(split, nc - split);
        auto transpose = [&](Expr values) {
            auto a = p.bases[0].transposeApply(values[front]), b = p.bases[1].transposeApply(values[back]);
            return scatter_sum(panelIds, concat(std::array{a, b}), k);
        };
        auto areas = constant({nc, 1}, p.areas);
        auto controlAreas = constant({k, 1}, p.controlAreas);
        auto controlIds = constant({uint32_t(p.controls.size())}, p.controls);
        auto sampleIds = constant({uint32_t(p.samples.size())}, p.samples);

        StreamGraph graph(device);
        auto x = graph.input(positions.view()), v = graph.input(velocity);
        auto up = constant({3}, std::array{0.f, 0.f, 1.f});
        auto old = graph.input(controlX), speed = graph.input(controlV);
        // Integrate near the SDFs in a frame accelerating along -Y at startup.
        auto u = minimum(1, maximum(0, (graph.input(clock) - walkStart) / Walk::ramp));
        auto acceleration = (6 * Walk::speed / Walk::ramp) * u * (1 - u);
        auto backward = constant({3}, std::array{0.f, 1.f, 0.f});
        auto kick = dt * (acceleration * backward - 9.81f * up);
        // Integrate linear air resistance (N s/m³) per unit area.
        float drag = 1 + dt * 3.5 / material.areaDensity;
        graph.output(old + dt * (speed + kick) / drag, target);
        graph.output(old, accepted);
        // Dissipate the initial elastic recoil without prescribing any positions.
        auto damping = 2 + 65 * maximum(0, 1 - graph.input(clock) / settling);
        auto goal = x[ropeIds] + dt * (v[ropeIds] + kick) / (1 + dt * damping);
        graph.output(x, state.view());
        graph.output(goal, ropeGoal.view());
        graph.output(graph.input(clock) + dt, clock);
        auto move = [&](StreamGraph& g, Expr candidate, Expr strandGoal) {
            // Every sample is a convex combination of its controls. Give each
            // control the tightest motion bound of the samples it influences.
            auto dist2 = g.input(index.squaredDistances->view()), q = g.input(accepted);
            auto bounds = scatter_min(controlIds, dist2[sampleIds], k);
            candidate = materialize(candidate);
            auto tri = reshape(candidate[triples], {count, 3, 3});
            auto error = select(tri, 1, 0) - 2 * select(tri, 1, 1) + select(tri, 1, 2);
            auto change = reshape(projection * unsqueeze(error, 1), {3 * count, 3});
            auto smooth = candidate - scatter_sum(triples, change, k);
            g.output(physics::boundDisplacement(q, smooth, bounds, groupIds), accepted);
            auto strand = physics::boundDisplacement(g.input(state.view())[ropeIds], strandGoal, dist2[ropeIds]);
            g.output(concat(std::array{sample(q), strand}), state.view());
        };
        graph.stage(index.bounds());
        // Inertial transport. Gravity enters through the residual so that
        // equilibrium is a fixed point even with a finite sweep budget.
        // Warm-start sticking contacts with the strand's mean velocity.
        // This preserves translation even for close links inside the knot.
        // All links retain their individual inertial targets in the solve.
        auto gap2 = graph.input(index.squaredDistances->view())[ropeIds] - 4 * radius * radius;
        auto flight = minimum(1, maximum(0, gap2 / .00015f));
        auto drift = x[ropeIds] + (dt / nr) * sum(v[ropeIds], 0);
        auto prediction = drift + unsqueeze(flight, 1) * (goal - drift);
        move(graph, old + dt * speed / drag, prediction);
        begin = graph.compile();

        StreamGraph step(device);
        step.stage(index.contacts(positions, dt, physics::NormalBarrier(3400), physics::Coulomb(.75f, .008f)));
        auto current = step.input(state.view()), contact = step.input(index.blocks->view());
        auto position = step.input(accepted);
        // Assemble external blocks on shared rows. The shell tangent couples
        // all overlapping basis functions, including across the shared seam.
        auto blocks = transpose(contact[clothIds]);
        auto inertia = physics::inertiaBlock(position, step.input(target), drag);
        blocks = blocks + inertia.packed() * constant({k, 1, 1}, masses);
        auto external = physics::VertexBlock::unpack(materialize(blocks));
        auto response = position + .35f * model.fabricSolve(position, step.input(controlX), dt, external, p.mapping);
        step.output(current[ropeIds], rope.positions->view());
        step.output(contact[ropeIds], ropeBlocks.view());
        step.stage(rope.positionSweep(ropeGoal, dt, nullptr, &ropeBlocks));
        auto strand = current[ropeIds];
        move(step, response, strand + .8f * (step.input(rope.positions->view()) - strand));
        step.output(current[ropeIds], rope.positions->view());
        step.stage(rope.orientationSweep());
        step.output(step.input(positions.view()), projected);
        sweep = step.compile();

        // Return only the character's correction and friction impulse to the
        // controls. Transferring absolute positions would smooth out the folds.
        StreamGraph end(device);
        end.stage(index.bounds());
        auto correction = [&](Expr change) { return transpose(change * areas) / controlAreas; };
        auto body = end.input(projected), before = end.input(index.reference->view()), surface = end.input(state.view());
        auto surfaceVelocity = (before - end.input(positions.view())) / dt;
        auto impulse = end.input(velocity) - surfaceVelocity;
        auto q = end.input(accepted), oldQ = end.snapshot(q);
        // Resample the correction and transfer the unmet normal displacement
        // so that the area average does not dilute isolated edge contacts.
        auto required = end.snapshot((body - before)[clothIds]);
        auto change = end.snapshot(correction(required));
        auto depth2 = sum(required * required, 1);
        auto ratio = sum(sample(change) * required, 1) / maximum(depth2, 1e-20f);
        auto unmet = required * unsqueeze(maximum(0.f, 1.f - ratio), 1);
        // Normalize the residual by contacting area. Cap the amplification
        // for controls with only a sliver of support in contact.
        auto support = transpose(unsqueeze(greater(depth2, 0), 1) * areas);
        auto residual = transpose(unmet * areas) / maximum(.15f * controlAreas, support);
        change = end.snapshot(change + residual);
        move(end, oldQ + change, body[ropeIds]);
        auto reached = [](Expr actual, Expr requested) {
            auto error = norm(actual - requested, 1);
            return unsqueeze(maximum(0, 1 - error / maximum(norm(requested, 1), 1e-7f)), 1);
        };
        auto clothVelocity = (oldQ - end.input(controlX)) / dt + reached(q - oldQ, change) * correction(impulse[clothIds]);
        end.output(clothVelocity, controlV);
        auto ropeFraction = reached((surface - before)[ropeIds], (body - before)[ropeIds]);
        auto ropeVelocity = surfaceVelocity[ropeIds] + ropeFraction * impulse[ropeIds];
        end.output(concat(std::array{sample(end.input(controlV)), ropeVelocity}), velocity);
        project = end.compile();
        StreamGraph commit(device);
        commit.output(commit.input(accepted), controlX);
        commit.output(commit.input(state.view()), positions.view());
        commit.output(commit.input(state.view())[ropeIds], rope.positions->view());
        finish = commit.compile();
    }

    void advance(DrawContext& frame, physics::SurfaceProjection& collision, uint64_t tick, uint32_t steps) {
        for (uint32_t i = 1; i <= steps; ++i) {
            // A stationary floor moves along +Y in the walker's frame.
            double t = (tick + i - 1) * dt - walkStart;
            collision.floorVelocity = {0, float(Walk::speed * (Walk::gaitTime(t + dt) - Walk::gaitTime(t)) / dt)};
            begin.record(frame);
            for (int iteration = 0; iteration < 3; ++iteration) {
                sweep.record(frame);
                collision.record(frame, i, dt);
                project.record(frame);
            }
            finish.record(frame);
        }
    }

    void report(Device& device, const Pattern& p, int frame, const physics::SDFCollection& body,
                std::span<const glm::mat4> pose, bool check) {
        Tensor host(device, {n, 3}, BufferUsageFlag::Shared);
        StreamGraph read(device);
        read.output(read.input(positions.view()), host.view());
        auto pairs = index.pairs(read, 4096, true, true, true);
        Tensor total(device, {1}, BufferUsageFlag::Shared, DType::uint32);
        Tensor ids(device, pairs.vertices.shape(), BufferUsageFlag::Shared, DType::uint32);
        read.output(read.input(pairs.count), total.view());
        read.output(read.input(pairs.vertices), ids.view());
        read.compile().run(device);
        uint32_t size;
        total.view().region().buffer->getData(0, reinterpret_cast<char*>(&size), sizeof(size));
        if (size > pairs.capacity())
            throw std::runtime_error("contact diagnostic overflow");
        std::vector<std::array<uint32_t, 4>> rows(size);
        if (size)
            ids.view().region().buffer->getData(0, reinterpret_cast<char*>(rows.data()), size * sizeof(rows.front()));
        std::vector<glm::vec3> data(n);
        host.view().region().buffer->getData(0, reinterpret_cast<char*>(data.data()), n * sizeof(glm::vec3));
        double height = 0;
        int count = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (!std::isfinite(glm::dot(data[i], data[i])))
                throw std::runtime_error("nonfinite garment or rope");
            if (i >= nc && p.waist[i - nc]) {
                height += data[i].z;
                ++count;
            }
        }
        // Count contacts between opposite bights, excluding near neighbours
        // on the same end of the strand.
        auto first = nc + (std::find(p.waist.begin(), p.waist.end(), true) - p.waist.begin());
        auto last = first + count;
        int mixed = 0, knot = 0;
        for (const auto& pair : rows) {
            auto [lo, hi] = std::ranges::minmax(pair);
            mixed += lo < nc && nc <= hi;
            knot += nc <= lo && lo < first && last <= hi;
        }
        // Sample the same bone-local fields as the solver at the end of this frame.
        auto distance = [&](glm::vec3 point) {
            float result = INFINITY;
            for (const auto& field : body.fields) {
                const auto& transform = pose[field.joint];
                auto local = glm::transpose(glm::mat3(transform)) * (point - glm::vec3(transform[3]));
                const auto& grid = field.grid;
                bool inside = true;
                for (int axis = 0; axis < 3; ++axis) {
                    float offset = local[axis] - grid.origin()[axis];
                    inside &= offset >= 0 && offset <= grid.voxelSize() * (grid.size()[axis] - 1);
                }
                if (inside)
                    result = std::min(result, grid.sample({local.x, local.y, local.z}).distance);
            }
            return result;
        };
        auto median = [](std::vector<float>& values) {
            auto mid = values.begin() + values.size() / 2;
            std::nth_element(values.begin(), mid, values.end());
            return *mid;
        };
        float shoulderGap = 0;
        for (const auto& side : p.shoulderSamples) {
            std::vector<float> gaps;
            for (auto id : side)
                gaps.push_back(distance(data[id]));
            shoulderGap = std::max(shoulderGap, median(gaps));
        }
        std::vector<float> band;
        for (auto i = first; i < last; ++i) {
            band.push_back(distance(data[i]));
            if (i + 1 < last)
                band.push_back(distance(.5f * (data[i] + data[i + 1])));
        }
        float beltGap = median(band);
        double time = frame / 60.;
        auto phase = time < walkStart ? "settle" : "walk";
        std::cout << std::fixed << std::setprecision(2) << time << " s · " << phase << std::setprecision(3)
                  << " · end span " << glm::distance(data[nc], data.back()) << " m · waist height " << height / count
                  << " m · " << mixed << " cloth–rope contacts · " << knot << " knot contacts"
                  << " · shoulder gap " << shoulderGap * 1000 << " mm · belt centre " << beltGap * 1000 << " mm from body"
                  << std::endl;
        if (check && time >= walkStart) {
            if (!mixed || !knot || height / count < 1.13 || height / count > 1.30)
                throw std::runtime_error("belt lost contact or slipped off the waist");
            // Allow the cloth to lift briefly as the arms swing.
            if (shoulderGap > .030f || beltGap > .033f || *std::min_element(band.begin(), band.end()) < radius)
                throw std::runtime_error("poor fit at the shoulders or waist");
        }
    }
};

using Color = std::array<int, 3>;

Color fabric(int x, int y) {
    int u = std::min(x, 255 - x), v = std::min(y, 799 - y), neck = std::max(51 - u, 399 - v);
    constexpr Color gold{242, 204, 129}, navy{12, 47, 67};
    Color rgb{20, 96, 124};
    if (u < 4 || (u >= 6 && u < 8) || v < 6 || (v >= 12 && v < 15) || (v >= 33 && v < 36) || (neck >= 0 && neck < 6)) {
        rgb = gold;
    } else if (v >= 15 && v < 33) {
        int diamond = std::abs(x % 16 - 8) + std::abs(v - 24);
        rgb = diamond >= 4 && diamond <= 7 ? gold : navy;
    } else if (u < 12 || v < 41 || (neck >= 0 && neck < 10)) {
        rgb = navy;
    }
    for (int& c : rgb)
        c = int(c * (.86 + .07 * (x % 2) + .07 * (y % 2)));
    return rgb;
}

Color braid(int x, int y) {
    int stripe = x % 32;
    Color rgb{243, 91, 20};
    if (stripe < 9)
        rgb = stripe < 2 || stripe > 6 ? Color{22, 45, 69} : Color{255, 239, 180};
    if (std::min(y, 1023 - y) < 24)
        rgb = {22, 45, 69};
    double weave = .85 + .15 * std::cos((x + (x / 4 % 2 ? y : -y)) * pi / 4);
    for (int& c : rgb)
        c = int(c * weave);
    return rgb;
}

Material* textile(Scene& scene, int width, int height, Color (*pixel)(int, int), float roughness) {
    std::string data = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    data.reserve(data.size() + 3 * width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c : pixel(x, y))
                data.push_back(char(c));
    auto texture = scene.add<Texture>(scene.resources.add(data.begin(), data.end()));
    auto material = scene.builtinTechnique("pbr")->createMaterial();
    material->params().member<RGBA>("baseColorFactor") = RGBA(1, 1, 1, 1);
    material->params().member<float>("roughnessFactor") = roughness;
    material->params().member<float>("metallicFactor") = 0;
    return material->bindTexture("baseColorTexture", texture);
}

drawable_id drawable(Scene& scene, RenderGraphBuilder& builder, const char* name, Material* material,
                     std::span<const glm::vec2> uv, std::span<const Face> faces, const TensorView& positions,
                     const TensorView& normals) {
    auto data = std::make_unique<TriangleMesh>();
    data->vertices.resize(uv.size());
    data->triangles.resize(faces.size());
    auto texcoords = data->vertices.addProperty<Vec2f>("texcoord").data();
    auto normal = data->vertices.addProperty<Vec3f>("normal").data();
    for (size_t i = 0; i < uv.size(); ++i) {
        data->positions()[i] = {0, 0, 0};
        normal[i] = {0, 0, 1};
        texcoords[i] = {uv[i].x, uv[i].y};
    }
    auto indices = data->indices();
    for (auto [a, b, c] : faces)
        *indices++ = {int(a), int(b), int(c)};
    auto mesh = scene.add<Mesh>(std::move(data));
    auto id = builder.addDrawable(scene.add<Apply>(name)->set(material)->then(mesh));
    builder.bindVertexBuffer(mesh, "position", positions.region());
    builder.bindVertexBuffer(mesh, "normal", normals.region());
    return id;
}

Expr unit(Expr v) { return v / unsqueeze(maximum(norm(v, 1), 1e-8f), 1); }

// Evaluate both panels on a finer grid than the one used for contact.
drawable_id poncho(Device& device, Scene& scene, RenderGraphBuilder& builder, StreamGraph& graph,
                   const BSplineSurface& panel, Expr controls) {
    constexpr uint32_t w = 45, h = 72;
    std::vector<std::array<float, 2>> samples;
    std::vector<glm::vec2> uv;
    std::vector<Face> faces;
    for (uint32_t side = 0; side < 2; ++side) {
        for (uint32_t j = 0; j <= h; ++j) {
            for (uint32_t i = 0; i <= w; ++i) {
                float u = float(i) / w, v = float(j) / h;
                if (!side) samples.push_back({u, v});
                uint32_t a = uv.size();
                uv.emplace_back(u, (side + v) / 2);
                if (i < w && j < h) {
                    faces.push_back({a, a + 1, a + w + 2});
                    faces.push_back({a, a + w + 2, a + w + 1});
                }
            }
        }
    }
    auto positions = storage(device, {uint32_t(uv.size()), 3}), normals = storage(device, positions.shape());
    auto basis = panel.basis(samples);
    auto sample = [&](const SparseBasis& op) {
        return materialize(concat(std::array{op.apply(select(controls, 0, 0)), op.apply(select(controls, 0, 1))}));
    };
    auto u = sample(basis.du), v = sample(basis.dv);
    auto component = [&](int i, int j) {
        return select(u, 1, i) * select(v, 1, j) - select(u, 1, j) * select(v, 1, i);
    };
    graph.output(sample(basis), positions);
    graph.output(unit(stack(std::array{component(1, 2), component(2, 0), component(0, 1)})), normals);
    return drawable(scene, builder, "Poncho", textile(scene, 256, 800, fabric, .85f), uv, faces, positions, normals);
}

// Sweep a tube using the transverse directors of the simulated material frames.
void tube(StreamGraph& graph, const physics::Rods& rope, const TensorView& positions, const TensorView& normals) {
    auto q = graph.input(rope.orientations->view());
    uint32_t n = q.shape()[0] + 1;
    auto x = select(q, 1, 0), y = select(q, 1, 1), z = select(q, 1, 2), w = select(q, 1, 3);
    auto u = stack(std::array{1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)});
    auto v = stack(std::array{2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)});
    auto average = [n](Expr axis) {
        auto a = materialize(axis);
        auto left = concat(std::array{unsqueeze(select(a, 0, 0), 0), a});
        auto right = concat(std::array{a, unsqueeze(select(a, 0, n - 2), 0)});
        return unsqueeze(materialize(left + right), 1);
    };
    std::array<float, sides + 1> cosine, sine;
    for (uint32_t j = 0; j <= sides; ++j) {
        cosine[j] = std::cos(2 * pi * j / sides);
        sine[j] = std::sin(2 * pi * j / sides);
    }
    auto radial = average(u) * constant({1, sides + 1, 1}, cosine) + average(v) * constant({1, sides + 1, 1}, sine);
    graph.output(unit(materialize(reshape(radial, normals.shape()))), normals);
    auto rings = reshape(graph.input(normals), {n, sides + 1, 3});
    graph.output(reshape(unsqueeze(graph.input(rope.positions->view()), 1) + radius * rings, positions.shape()), positions);
}

struct Display {
    drawable_id background, cloth, belt;
    Sequence update;

    Display(Device& device, Scene& scene, RenderGraphBuilder& builder, const Pattern& pattern, Outfit& outfit) {
        auto sky = scene.add<Parallel>();
        sky->add(scene.add<Horizon>(scene.builtinTechnique("skybox")));
        sky->add(scene.add<Light>(
            LightParameters{.color = {1, .95f, .85f}, .intensity = 3.14f, .direction = {.2f, .1f, -.99f}}));
        sky->add(scene.add<Light>(LightParameters{.intensity = 1.3f, .direction = {0, 1, 0}}));
        background = builder.addDrawable(sky);

        StreamGraph graph(device);
        auto count = uint32_t(pattern.mapping.size());
        auto controls = reshape(graph.input(outfit.controlX)[constant({count}, pattern.mapping)], {2, count / 2, 3});
        cloth = poncho(device, scene, builder, graph, pattern.panels.front(), controls);

        std::vector<glm::vec2> uv;
        std::vector<Face> faces;
        uint32_t end = (outfit.nr - 1) * (sides + 1);
        for (uint32_t i = 0; i < outfit.nr; ++i) {
            for (uint32_t j = 0; j <= sides; ++j) {
                uv.emplace_back(float(j) / sides, float(i) / (outfit.nr - 1));
                if (i + 1 < outfit.nr && j < sides) {
                    uint32_t a = i * (sides + 1) + j, b = a + sides + 1;
                    faces.push_back({a, a + 1, b});
                    faces.push_back({b, a + 1, b + 1});
                }
            }
        }
        for (uint32_t j = 1; j < sides - 1; ++j) {
            faces.push_back({0, j + 1, j});
            faces.push_back({end, end + j, end + j + 1});
        }
        auto positions = storage(device, {uint32_t(uv.size()), 3}), normals = storage(device, positions.shape());
        tube(graph, outfit.rope, positions, normals);
        belt = drawable(scene, builder, "Belt", textile(scene, 64, 1024, braid, .62f), uv, faces, positions, normals);
        update = graph.compile();
    }
};

struct Options {
    bool headless = false, check = false;
    int frames = 0;
    std::filesystem::path assets;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--headless") {
            options.headless = true;
        } else if (flag == "--check") {
            options.check = options.headless = true;
        } else if (flag == "--frames" && i + 1 < argc) {
            const std::string_view number(argv[++i]);
            auto [end, error] = std::from_chars(number.begin(), number.end(), options.frames);
            if (error != std::errc{} || end != number.end() || options.frames <= 0)
                throw std::invalid_argument("expected a positive frame count");
        } else {
            throw std::invalid_argument("usage: cloth_belt [--headless | --check] [--frames count]");
        }
    }
    if (options.headless && !options.frames)
        options.frames = 150;
    if (options.check && options.frames <= int(60 * walkStart))
        throw std::invalid_argument("--check needs at least one walking frame");
    options.assets = std::filesystem::path(argv[0]).parent_path();
    // Multi-configuration generators put executables one level below the assets.
    if (!std::filesystem::exists(options.assets / "basic-male-cc.blend") &&
        std::filesystem::exists(options.assets / "../basic-male-cc.blend"))
        options.assets /= "..";
    return options;
}

void run(Device& device, Window* window, const Options& options) {
    Pattern pattern;
    Outfit outfit(device, pattern);
    Scene scene;
    auto builder = scene.addRenderer();
    auto* person = scene.loadBlender((options.assets / "basic-male-cc.blend").string());
    auto model = builder->addDrawable(person);
    std::optional<Display> display;
    if (window)
        display.emplace(device, scene, *builder, pattern, outfit);
    auto graph = builder->create(&device, window ? nullptr : device.addRenderPass(device.allocateImage(64, 64)));
    std::optional<OrbitControl> orbit;
    if (window) {
        glm::vec3 eye(.62f, -2.82f, 1.34f), target(0, -.05f, .99f);
        graph->camera(eye, target, glm::vec3(0, 0, 1));
        orbit.emplace(graph.get(), glm::length(eye - target));
    }
    std::vector<Rig*> rigs;
    for (size_t i = 0; i < graph->rigCount(model); ++i)
        rigs.push_back(graph->rig(model, i));
    if (rigs.empty())
        throw std::runtime_error("character has no armature");
    auto& rig = *rigs.front();
    Walk walk(device, rig, true);
    auto fields = loadFields((options.assets / "basic-male-collision.sdf").string().c_str(), rig);
    std::array<physics::Vec3, 2> bounds{{{-1, -1, .2f}, {1, 1, 2}}};
    physics::SDFCollection body(device, std::move(fields), maxSteps, bounds);
    physics::SurfaceProjection collision(body, pattern.faces, outfit.projected, outfit.velocity, outfit.state.view(),
                                         .008f, .01f, .38f, pattern.segments);
    collision.floorFriction = .75f;
    std::vector<glm::mat4> poses;
    uint64_t tick = 0;
    auto last = std::chrono::steady_clock::now();
    double remainder = 0;
    for (int frame = 1; !options.frames || frame <= options.frames; ++frame) {
        if (window) {
            if (window->shouldClose())
                break;
            window->pollEvents();
            orbit->update();
        }
        auto now = std::chrono::steady_clock::now();
        uint32_t steps = stepsPerFrame;
        if (!options.frames && frame > 1) {
            remainder = std::min(remainder + std::chrono::duration<double>(now - last).count(), maxSteps * dt);
            steps = uint32_t(remainder / dt);
            remainder -= steps * dt;
        }
        last = now;
        DrawScope draw(&device);
        if (steps) {
            walk.sampleSubsteps(rig, tick * dt - walkStart, dt, steps, poses);
            body.prepare(draw->frameSlot(), jointPoses(poses, rig.joints().size()));
            outfit.advance(*draw, collision, tick, steps);
            tick += steps;
        }
        if (window) {
            if (steps)
                display->update.record(*draw);
            double seconds = std::max(0., tick * dt - walkStart);
            walk.record(*draw, seconds, rigs);
            // Keep orbit controls local to the walker. Track forward travel only.
            const float travel = Walk::speed * Walk::gaitTime(seconds);
            auto world = glm::translate(glm::mat4(1), glm::vec3(0, -travel, 0));
            auto localView = graph->view<glm::mat4>();
            graph->camera(glm::translate(localView, glm::vec3(0, travel, 0)));
            graph->drawable(display->background)->draw(draw);
            for (auto id : {model, display->cloth, display->belt})
                graph->drawable(id)->draw(draw, world);
            graph->camera(localView);
        } else {
            draw.submit()->wait();
            if (frame == int(60 * settling) || frame == int(60 * walkStart) - 1 || frame == options.frames)
                outfit.report(device, pattern, frame, body, std::span(poses).last(rig.joints().size()), options.check);
        }
    }
    device.waitIdle();
}
}  // namespace

int main(int argc, char** argv) try {
    auto options = parse(argc, argv);
    if (options.headless) {
        auto device = Device::create(true, true);
        run(*device, nullptr, options);
    } else {
        auto window = Window::create(validationEnabled, "Hotfish · Poncho and rope belt", 1000, 850);
        run(*window, window.get(), options);
    }
} catch (const hotfish::feature_not_available& error) {
    std::cerr << "cloth_belt: " << error.what() << '\n';
    return 77;
} catch (const std::exception& error) {
    std::cerr << "cloth_belt: " << error.what() << '\n';
    return 1;
}
