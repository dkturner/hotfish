// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// A poncho and a pre-threaded reef knot. Hold, cinch, then release the
// entire strand as the walk begins. Run with --headless for measurements.
#include "cloth_collision.hpp"
#include "cloth_solvers.hpp"
#include "cloth_walk.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::geom;
using namespace cloth_demo;
using namespace tensor;

static_assert(sizeof(glm::vec3) == 3 * sizeof(float));
constexpr double dt = 1. / 360, hold = .32, release = 1.10;
constexpr uint32_t maxSteps = 8, stepsPerFrame = 6, sides = 12;
constexpr float mass = .002f, radius = .009f;
constexpr double pi = std::numbers::pi;
constexpr glm::dvec3 center(.028, -.044, 0);

struct Pattern {
    std::vector<glm::vec3> points, ropeRest;
    std::vector<glm::vec2> uv;
    std::vector<Face> faces;
    std::vector<cloth_demo::Edge> segments;
    SpringMesh cloth;
    std::vector<bool> waist;

    Pattern() {
        garment();
        belt();
    }

    void garment() {
        // Fold the panels over the shoulders, wrapping them in towards the waist.
        constexpr int width = 16, length = 50;
        int grid[width + 1][length + 1];
        for (auto& column : grid)
            std::ranges::fill(column, -1);
        for (int j = 0; j <= length; ++j) {
            const int row = std::min(j, length - j);
            for (int i = 0; i <= width; ++i) {
                if (std::abs(i - 8) < 3 && std::abs(j - 25) < 2)
                    continue;
                double u = (i - 8) / 8., x, y, z;
                if (row < 18) {
                    z = .76 + .04 * row;
                    double wrap = std::clamp((1.48 - z) / .20, 0., 1.);
                    double flare = std::max(0., (1.18 - z) / .42);
                    x = (1 - wrap) * .30 * u + wrap * (.224 + .11 * flare) * std::sin(1.28 * u);
                    double depth = (1 - wrap) * .213 + wrap * (.180 + .14 * flare) * std::cos(1.28 * u);
                    y = j < length / 2 ? -depth : depth;
                } else {
                    double angle = (j - 18) * pi / 14;
                    x = .30 * u;
                    y = -.213 * std::cos(angle);
                    z = 1.48 + .208 * std::sin(angle);
                }
                grid[i][j] = points.size();
                points.emplace_back(center + glm::dvec3(x, y, z));
                uv.emplace_back(float(i) / width, float(j) / length);
                if (i && j && grid[i - 1][j - 1] >= 0 && grid[i][j - 1] >= 0 && grid[i - 1][j] >= 0) {
                    uint32_t a = grid[i - 1][j - 1], b = grid[i][j - 1], c = grid[i][j], d = grid[i - 1][j];
                    faces.push_back({a, b, c});
                    faces.push_back({a, c, d});
                }
            }
        }
        cloth.links.resize(points.size());
        cloth.colors.resize(5);
        struct Link {
            int dx, dy;
            float k, damping;
        };
        constexpr Link links[] = {{1, 0, 80000, 65},  {0, 1, 80000, 65}, {1, 1, 32000, 30},
                                  {1, -1, 32000, 30}, {2, 0, 2400, 4},   {0, 2, 2400, 4},
                                  {0, 4, 16000, 40},  {4, 0, 16000, 40}, {0, 8, 9000, 22}};
        for (int j = 0; j <= length; ++j) {
            for (int i = 0; i <= width; ++i) {
                if (grid[i][j] < 0)
                    continue;
                uint32_t a = grid[i][j];
                cloth.colors[(i + 2 * j) % 5].push_back(a);
                for (auto [dx, dy, k, damping] : links) {
                    if (i + dx > width || j + dy < 0 || j + dy > length || grid[i + dx][j + dy] < 0)
                        continue;
                    // Neither shear nor long-range springs may bridge the cutout.
                    if (dx && dy && (grid[i + dx][j] < 0 || grid[i][j + dy] < 0))
                        continue;
                    bool cut = false;
                    for (int step = 1; step < std::max(dx, dy); ++step)
                        cut |= grid[i + std::min(step, dx)][j + std::min(step, dy)] < 0;
                    if (cut)
                        continue;
                    if (std::abs(i - 8) <= 4 && std::abs(j - 25) <= 4)
                        k *= 3;
                    uint32_t b = grid[i + dx][j + dy];
                    float distance = glm::distance(points[a], points[b]);
                    cloth.links[a].push_back({b, distance, k, damping});
                    cloth.links[b].push_back({a, distance, k, damping});
                }
            }
        }
    }

    void belt() {
        // Trace one continuous strand from the left tip, around the waist,
        // then twice through the first loop in opposite directions.
        const glm::dvec3 left[] = {{-.125, -.025, .03}, {-.064, 0, .033},   {.025, 0, .033},  {.058, 0, .025},
                                   {.074, 0, 0},        {.058, 0, -.025},   {.025, 0, -.033}, {-.068, 0, -.033},
                                   {-.14, .016, -.065}, {-.205, .026, -.21}};
        const glm::dvec3 right[] = {
            {.125, -.025, .03},  {.091, .034, .018},   {.02, .034, .014},     {0, 0, .014},     {-.015, -.030, .014},
            {-.034, -.032, .05}, {-.043, 0, .067},     {-.052, .032, .051},   {-.055, .034, 0}, {-.052, .032, -.051},
            {-.043, 0, -.067},   {-.034, -.032, -.05}, {-.015, -.030, -.014}, {0, 0, -.014},    {.02, .034, -.014},
            {.088, .034, -.02},  {.15, .045, -.10},    {.175, .045, -.26}};
        std::vector<glm::dvec3> curve(std::rbegin(left), std::rend(left));
        const auto begin = curve.size() - 1;
        for (int i = 1; i < 50; ++i) {
            double a = .475 + (2 * pi - .95) * i / 50;
            curve.emplace_back(-.273 * std::sin(a), .233 * std::cos(a) - .233, .03);
        }
        const auto end = curve.size();
        curve.insert(curve.end(), std::begin(right), std::end(right));
        auto append = [&](glm::dvec3 p, bool ring) {
            auto world = [](glm::dvec3 v) { return center + glm::dvec3(v.x, -.233 - v.y, 1.238 + v.z); };
            const auto id = uint32_t(points.size());
            if (!ropeRest.empty())
                segments.push_back({id - 1, id});
            points.emplace_back(world(p));
            ropeRest.emplace_back(world(ring ? glm::dvec3(.61 * p.x, .62 * (p.y + .233) - .233, p.z)
                                             : glm::dvec3(.71 * p.x, .8 * p.y - .075, .82 * p.z)));
            waist.push_back(ring);
        };
        for (size_t i = 0; i + 1 < curve.size(); ++i) {
            auto delta = curve[i + 1] - curve[i];
            int steps = std::max(1, int(std::nearbyint(glm::length(delta) / .030)));
            for (int k = 0; k < steps; ++k)
                append(curve[i] + delta * (double(k) / steps), begin <= i && i < end);
        }
        append(curve.back(), false);
    }
};

void put(const TensorView& view, const auto& data) { view.region().buffer->setData(data.begin(), data.end()); }

Expr rows(uint32_t start, uint32_t count) {
    std::vector<uint32_t> ids(count);
    std::iota(ids.begin(), ids.end(), start);
    return constant({count}, ids);
}

struct Outfit {
    uint32_t nc, nr, n;
    SurfaceIndex index;
    Strand rope;
    TensorView positions, velocity, projected, cloth;
    Sequence solve, finish;

    Outfit(Device& device, const Pattern& p)
        : nc(p.uv.size()),
          nr(p.ropeRest.size()),
          n(nc + nr),
          index(device, p.points, p.faces, p.segments, {.0165f, .046f, 1800, .98f, .006f}),
          rope(device, p.ropeRest, std::span(p.points).subspan(nc), .035f, 85, .00015f, dt),
          positions(storage(device, {n, 3})),
          velocity(storage(device, {n, 3})),
          projected(storage(device, {n, 3})),
          cloth(storage(device, {nc, 3})) {
        const auto start = storage(device, {n, 3}), trial = storage(device, {n, 3});
        const auto grip = storage(device, {n, 3}), pull = storage(device, {n, 3});
        const auto strand = storage(device, {n, 1}), clock = storage(device, {1});
        std::vector<glm::vec3> controls(n, glm::vec3(0)), offsets = controls;
        std::vector<float> mask(n);
        for (uint32_t i = nc; i < n; ++i) {
            mask[i] = 1;
            offsets[i] = p.ropeRest[i - nc] - p.points[i];
            if (p.waist[i - nc])
                controls[i] = {.025f, .025f, .08f};
        }
        controls[nc] = controls.back() = glm::vec3(.35f);
        offsets[nc] = {-.100f, .055f, .227f};
        offsets.back() = {.120f, .066f, .27f};
        put(positions, p.points);
        put(start, p.points);
        put(velocity, std::vector<float>(3 * n));
        put(clock, std::array{0.f});
        put(grip, controls);
        put(pull, offsets);
        put(strand, mask);
        // Fade the full grip to light waist support and a pull on both tips.
        // All weights, including those along the waist, vanish at release.
        auto hands = [&](StreamGraph& graph, Expr proposed) {
            auto time = graph.input(clock);
            auto u = maximum(0, minimum(1, (time - hold) / (release - hold)));
            auto support = maximum(0, 1 - 3 * u);
            auto weight = less(time, release) * maximum(support * graph.input(strand), graph.input(grip));
            auto handle = graph.input(start) + u * u * (3 - 2 * u) * graph.input(pull);
            return proposed + weight * (handle - proposed);
        };

        const auto previous = storage(device, {nc, 3}), target = storage(device, {nc, 3});
        const auto blocks = storage(device, {nc, 3, 3});
        auto clothIds = rows(0, nc), ropeIds = rows(nc, nr);
        StreamGraph graph(device);
        auto x = graph.input(positions), v = graph.input(velocity);
        auto goal = x + dt * (.985f * v - (9.81 * dt) * constant({3}, std::array{0.f, 0.f, 1.f}));
        graph.output(x, index.state);
        graph.output(x[clothIds], previous);
        graph.output(goal[clothIds], target);
        graph.output(goal[ropeIds], rope.goal);
        graph.output(graph.input(clock) + dt, clock);
        graph.output(hands(graph, goal), trial);
        graph.stage(index.truncate(trial));

        // Both solvers receive the reaction from the same OGC contact query.
        // Only the spring sweep assumes unit mass.
        StreamGraph step(device);
        step.stage(index.contacts(positions, dt));
        auto current = step.input(index.state), contact = step.input(index.blocks);
        step.output(current[clothIds], cloth);
        step.output(contact[clothIds] * (1 / mass), blocks);
        step.output(current[ropeIds], rope.positions);
        step.output(contact[ropeIds], rope.blocks);
        step.stage(p.cloth.sweep(device, dt, cloth, previous, target, blocks));
        step.stage(rope.positionSweep);
        auto joined = concat(std::array{step.input(cloth), step.input(rope.positions)});
        step.output(hands(step, joined), trial);
        step.stage(index.truncate(trial));
        step.output(current[ropeIds], rope.positions);
        step.stage(rope.orientationSweep);
        graph.stage(step.compile(), 3);
        graph.output(x, projected);
        solve = graph.compile();

        // Limit the character projection too. Keep the accepted fraction
        // of its friction impulse when restoring the velocity.
        StreamGraph end(device);
        end.stage(index.truncate(projected));
        auto before = end.input(index.reference), after = end.input(index.state), body = end.input(projected);
        auto reached = 1 - norm(after - body, 1) / maximum(norm(body - before, 1), 1e-7f);
        auto speed = (before - end.input(positions)) / dt;
        end.output(speed + unsqueeze(maximum(0, reached), 1) * (end.input(velocity) - speed), velocity);
        end.output(after, positions);
        end.output(after[clothIds], cloth);
        end.output(after[ropeIds], rope.positions);
        finish = end.compile();
    }

    void advance(DrawContext& frame, ClothCollision& collision, uint32_t steps) {
        for (uint32_t i = 1; i <= steps; ++i) {
            solve.record(frame);
            collision.record(frame, i, dt, index.state.region(), projected.region(), velocity.region());
            finish.record(frame);
        }
    }

    void report(Device& device, const Pattern& p, int frame) {
        Tensor host(device, {n, 3}, BufferUsageFlag::Shared);
        StreamGraph read(device);
        read.output(read.input(positions), host.view());
        read.compile().run(device);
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
        double time = frame / 60.;
        auto phase = time < hold ? "hold" : time < release ? "pull" : "free";
        std::cout << std::fixed << std::setprecision(2) << time << " s · " << phase << std::setprecision(3)
                  << " · end span " << glm::distance(data[nc], data.back()) << " m · waist height " << height / count
                  << " m · " << index.mixedContacts(device, nc) << " cloth–rope contacts" << std::endl;
    }
};

using Color = std::array<int, 3>;

Color fabric(int x, int y) {
    int u = std::min(x, 255 - x), v = std::min(y, 799 - y), neck = std::max(80 - u, 368 - v);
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

// Compute flat normals, then average the incident faces at each vertex.
Expr clothNormals(Expr cloth, const Pattern& pattern) {
    std::vector<uint32_t> a, b, c, vertices, faces;
    for (uint32_t i = 0; i < pattern.faces.size(); ++i) {
        auto f = pattern.faces[i];
        a.push_back(f[0]);
        b.push_back(f[1]);
        c.push_back(f[2]);
        for (auto v : f) {
            vertices.push_back(v);
            faces.push_back(i);
        }
    }
    auto ids = [](const auto& values) { return constant({uint32_t(values.size())}, values); };
    auto u = materialize(cloth[ids(b)] - cloth[ids(a)]);
    auto v = materialize(cloth[ids(c)] - cloth[ids(a)]);
    auto component = [&](int i, int j) {
        return select(u, 1, i) * select(v, 1, j) - select(u, 1, j) * select(v, 1, i);
    };
    auto flat = materialize(unit(stack(std::array{component(1, 2), component(2, 0), component(0, 1)})));
    return unit(scatter_sum(ids(vertices), flat[ids(faces)], cloth.shape()[0]));
}

// Sweep a tube using the transverse directors of the simulated material frames.
void tube(StreamGraph& graph, const Strand& rope, const TensorView& positions, const TensorView& normals) {
    auto q = graph.input(rope.orientations);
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
    graph.output(reshape(unsqueeze(graph.input(rope.positions), 1) + radius * rings, positions.shape()), positions);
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
        auto normal = storage(device, {outfit.nc, 3});
        graph.output(clothNormals(graph.input(outfit.cloth), pattern), normal);
        cloth = drawable(scene, builder, "Poncho", textile(scene, 256, 800, fabric, .85f), pattern.uv, pattern.faces,
                         outfit.cloth, normal);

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
    bool headless = false;
    int frames = 0;
    std::filesystem::path assets;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--headless") {
            options.headless = true;
        } else if (flag == "--frames" && i + 1 < argc) {
            const std::string_view number(argv[++i]);
            auto [end, error] = std::from_chars(number.begin(), number.end(), options.frames);
            if (error != std::errc{} || end != number.end() || options.frames <= 0)
                throw std::invalid_argument("expected a positive frame count");
        } else {
            throw std::invalid_argument("usage: cloth_belt [--headless] [--frames count]");
        }
    }
    if (options.headless && !options.frames)
        options.frames = 150;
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
    Walk walk(device, rig);
    auto fields = CollisionFields::load((options.assets / "basic-male-collision.sdf").string().c_str(), rig);
    ClothCollision collision(device, fields, outfit.n, maxSteps, pattern.faces, pattern.segments, {.014f, .01f, .65f});
    BoundingBox bounds;
    bounds |= Vec3f(-1, -1, .2f);
    bounds |= Vec3f(1, 1, 2);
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
            walk.sampleSubsteps(rig, tick * dt - release, dt, steps, poses);
            collision.prepare(draw->frameSlot(), poses, rig.joints().size(), bounds);
            outfit.advance(*draw, collision, steps);
            tick += steps;
        }
        if (window) {
            if (steps)
                display->update.record(*draw);
            walk.record(*draw, std::max(0., tick * dt - release), rigs);
            for (auto id : {display->background, model, display->cloth, display->belt})
                graph->drawable(id)->draw(draw);
        } else {
            draw.submit()->wait();
            if (frame == int(60 * hold) || frame == int(60 * release) - 1 || frame == options.frames)
                outfit.report(device, pattern, frame);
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
