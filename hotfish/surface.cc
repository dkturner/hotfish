// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <bit>
#include <hotfish/surface.hpp>
#include <map>
#include <set>

namespace hotfish::physics {
using namespace tensor;
namespace {
using Error = std::invalid_argument;
using Ids = std::vector<uint32_t>;
using Bindings = std::vector<ComputeBinding>;
constexpr auto readOnly = ComputeAccess::read, writeOnly = ComputeAccess::write, rw = ComputeAccess::readWrite;
constexpr auto storage = BufferUsageFlag::Storage | BufferUsageFlag::Writable;
BufferRegion region(Buffer* b) { return {b, 0, b->size()}; }

ComputeBinding bind(Buffer* b, ComputeAccess a = readOnly) { return {region(b), a}; }

ComputeBinding bind(const Tensor& t, ComputeAccess a = readOnly) { return {t.view().region(), a}; }

template <class T>
void upload(Tensor& t, const std::vector<T>& v) {
    auto r = t.view().region();
    if (v.size() * sizeof(T) != r.byteSize) throw Error("inconsistent upload size");
    r.buffer->setData(0, reinterpret_cast<const char*>(v.data()), r.byteSize);
}

template <class T>
auto data(ResourceGroup& r, Shape shape, const std::vector<T>& v, DType type = DType::float32) {
    auto t = std::make_unique<Tensor>(r, shape, BufferUsage{}, type);
    upload(*t, v);
    return t;
}

void require(const Tensor& t, Shape shape, DType type = DType::float32) {
    if (t.view().shape() != shape || t.view().dtype() != type) throw Error("unexpected tensor shape or dtype");
}

void positive(float x) {
    if (!(x > 0 && std::isfinite(x))) throw Error("expected positive finite time step");
}

uint32_t groups(uint32_t n) { return n ? 1 + (n - 1) / 64 : 0; }

template <class T>
void dispatch(Sequence& seq, ComputePipeline* pipeline, const Bindings& bindings, uint32_t n, const T& step,
              size_t bytes = sizeof(T)) {
    auto w = std::min(65535u, n);
    if (w)
        seq.appendDispatch(*pipeline, bindings, {w, (n + w - 1) / w, 1},
                           std::as_bytes(std::span(&step, 1)).first(bytes));
}

void validate(const std::vector<Vec3>& p) {
    if (p.empty()) throw Error("expected nonempty vertex array");
    for (auto v : p)
        for (auto f : v)
            if (!std::isfinite(f)) throw Error("expected finite 3D points");
}

Edge key(uint32_t a, uint32_t b) { return {std::min(a, b), std::max(a, b)}; }
}  // namespace

Surface::Surface(ResourceGroup& r, const std::vector<Vec3>& rest, Triangles faces, Segments segments)
    : SurfaceTopology(r) {
    validate(rest);
    uint32_t n = rest.size();
    if (faces.empty()) throw Error("expected nonempty triangle mesh");
    for (auto [a, b, c] : faces)
        if (std::max({a, b, c}) >= n || a == b || a == c || b == c) throw Error("invalid triangle indices");
    auto low = rest.front(), high = low;
    for (auto v : rest)
        for (int i = 0; i < 3; i++) {
            low[i] = std::min(low[i], v[i]);
            high[i] = std::max(high[i], v[i]);
        }
    double scale = 512. / std::max({1e-12f, high[0] - low[0], high[1] - low[1], high[2] - low[2]});
    auto morton = [&](auto primitive) {
        uint32_t code = 0;
        for (int i = 0; i < 3; i++) {
            double x = 0;
            for (auto v : primitive) x += (rest[v][i] - low[i]) * scale;
            auto f = uint32_t(x / primitive.size());
            for (int bit = 0; bit < 10; bit++) code |= ((f >> bit) & 1) << (3 * bit + i);
        }
        return code;
    };
    auto sort = [&](auto& v) {
        std::stable_sort(v.begin(), v.end(), [&](auto a, auto b) { return morton(a) < morton(b); });
    };
    sort(faces);
    struct Info {
        Ids across;
        uint32_t owner, id;
    };
    std::map<Edge, Info> info;
    Segments edges;
    Ids owners(n, UINT32_MAX);
    for (uint32_t i = 0; i < faces.size(); i++)
        for (int j = 0; j < 3; j++) {
            auto f = faces[i];
            auto e = key(f[j], f[(j + 1) % 3]);
            auto [it, added] = info.emplace(e, Info{{}, i, 0});
            if (added) edges.push_back(e);
            it->second.across.push_back(f[(j + 2) % 3]);
            owners[f[j]] = std::min(i, owners[f[j]]);
        }
    for (auto [a, b] : segments) {
        auto e = key(a, b);
        if (a == b || std::max(a, b) >= n || !info.emplace(e, Info{{}, UINT32_MAX, 0}).second)
            throw Error("expected distinct, in-range segments outside the triangle edges");
        edges.push_back(e);
    }
    sort(edges);
    for (uint32_t i = 0; i < edges.size(); i++) info.at(edges[i]).id = i;
    Ids packed;
    for (auto [a, b, c] : faces)
        packed.insert(packed.end(), {a, b, c, info.at(key(a, b)).id, info.at(key(b, c)).id, info.at(key(c, a)).id});
    offsets[0] = packed.size();
    std::vector<Ids> incident(n);
    for (auto e : edges) {
        auto& [opp, owner, id] = info.at(e);
        packed.insert(packed.end(),
                      {e[0], e[1], opp.empty() ? UINT32_MAX : opp[0], opp.size() == 2 ? opp[1] : UINT32_MAX, owner});
        for (auto i : e) incident[i].push_back(id);
    }
    offsets[1] = packed.size();
    packed.resize(packed.size() + n + 1);
    for (uint32_t i = 0; i < n; i++) {
        packed[offsets[1] + i] = packed.size();
        packed.push_back(owners[i]);
        packed.insert(packed.end(), incident[i].begin(), incident[i].end());
    }
    packed[offsets[1] + n] = packed.size();
    counts = {n, uint32_t(faces.size()), uint32_t(edges.size())};
    topology = data(r, {uint32_t(packed.size())}, packed, DType::uint32);
}

SurfaceIndex Surface::index(Tensor& t, float radius, uint32_t cap, float floor, std::optional<float> q) {
    return {*this, t, radius, cap, floor, q};
}

SurfaceIndex Surface::index(Tensor& t, const std::vector<float>& radii, uint32_t cap, float floor,
                            std::optional<float> q) {
    return {*this, t, radii, cap, floor, q};
}

DAT::DAT(Mode m, float r) : mode(m), relaxation(r) {
    if (!(r > 0 && r < 1)) throw Error("DAT relaxation must lie strictly between zero and one");
}

Features ContactPairs::read(StreamGraph& g) const {
    auto d = g.input(geometry), p = select(d, 1, 1);
    return {g.input(vertices), select(d, 1, 0), stack(std::array{select(p, 1, 0), select(p, 1, 1), select(p, 1, 2)}),
            select(p, 1, 3)};
}

Expr Features::relative(Expr x) const { return sum(unsqueeze(weights, 2) * x[vertices], 1); }

VertexBlock Features::accumulate(VertexBlock b, uint32_t n) const {
    auto w = unsqueeze(weights, 2), k = unsqueeze(unsqueeze(mollifier, 1), 2);
    return VertexBlock{k * w * unsqueeze(b.force, 1), k * w * w * unsqueeze(b.hessian, 1)}.scatter(vertices, n);
}

static float maxDiameter(const SurfaceTopology& s, const std::vector<float>& radii) {
    if (radii.size() != s.counts[0] || radii.empty() ||
        !std::all_of(radii.begin(), radii.end(), [](float r) { return r > 0 && std::isfinite(r); }))
        throw Error("expected one finite positive radius per vertex");
    return 2 * *std::max_element(radii.begin(), radii.end());
}

SurfaceIndex::SurfaceIndex(SurfaceTopology& s, Tensor& t, const std::vector<float>& radii, uint32_t cap, float floor,
                           std::optional<float> q)
    : SurfaceIndex(s, t, maxDiameter(s, radii), cap, floor, q) {
    vertexRadii = data(s.resources, {s.counts[0]}, radii);
}

Expr SurfaceIndex::contactDistance(StreamGraph& g, const Features& f) const {
    if (!vertexRadii) return radius;
    return sum(abs(f.weights) * g.input(vertexRadii->view())[f.vertices], 1);
}

SurfaceIndex::SurfaceIndex(SurfaceTopology& s, Tensor& t, float rad, uint32_t cap, float floor, std::optional<float> q)
    : surface(s), state(t), radius(rad), queryRadius(q.value_or(2.5f * rad)), floor(floor) {
    if (!(rad > 0 && queryRadius >= rad && std::isfinite(queryRadius)))
        throw Error("query radius must be finite and at least the positive contact radius");
    auto [n, f, e] = s.counts;
    require(t, {n, 3});
    auto& r = s.resources;
    leaves = {f ? std::bit_ceil(f) : 0, std::bit_ceil(e)};
    hierarchy = r.allocateBuffer(64ull * (leaves[0] + leaves[1]), storage);
    // State, overflow flag, dirty-cell filter (256 words + fallback), anchors and dirty flags.
    auto words = 259ull + 4ull * n + (uint64_t(n) + e) * (1ull + cap);
    capacity = words <= 8 * 1024 * 1024 ? cap : 0;
    cache = r.allocateBuffer(capacity ? words * 4 : 8, storage);
    uint64_t zero = 0;
    cache->setData(0, reinterpret_cast<const char*>(&zero), 8);
    blocks = std::make_unique<Tensor>(r, Shape{n, 3, 3});
    reference = std::make_unique<Tensor>(r, Shape{n, 3});
    squaredDistances = std::make_unique<Tensor>(r, Shape{n});
}

Sequence SurfaceIndex::query(Mode mode, Tensor* updates, Tensor* previous, std::array<float, 4> law,
                             ContactPairs* pairs, bool vf, bool ee, bool isolated, std::optional<DAT> dat) {
    auto [n, f, e] = surface.counts;
    vf = vf && f;
    if (!vf && !ee) throw Error("select at least one pair type");
    auto& r = surface.resources;
    auto unused = bind(*surface.topology);
    auto cap = mode != partialBounds && (vf || !f) && ee ? capacity : 0;
    auto cached = cap ? bind(cache, rw) : unused;
    auto dist = squaredDistances->view().region(), anchor = reference->view().region();
    if (isolated) {
        if (!isolatedDistances) isolatedDistances = r.allocateBuffer(n * 4ull, storage);
        if (!isolatedReference) isolatedReference = r.allocateBuffer(n * 12ull, storage);
        dist = region(isolatedDistances);
        anchor = region(isolatedReference);
    }
    ComputeBinding output = unused;
    if (mode == contactsMode) {
        // Ten signed limbs plus nonfinite flags per scalar. Keep the scratch
        // bounded for very large surfaces, as with the candidate cache.
        const size_t bytes = 11ull * 9 * sizeof(uint32_t) * n;
        if (bytes <= 32 * 1024 * 1024) {
            mode = orderedContacts;
            if (!contactSums) contactSums = r.allocateBuffer(bytes, storage);
            output = bind(contactSums, writeOnly);
        } else {
            output = bind(*blocks, writeOnly);
        }
    }
    if (pairs) output = bind(pairs->count.region().buffer, rw);
    if (dat) {
        if (!fractions) fractions = r.allocateBuffer(n * 4ull, storage);
        output = bind(fractions, writeOnly);
    }
    auto update = unused, old = unused;
    if (updates) {
        require(*updates, {n, 3});
        update = bind(*updates);
    }
    if (previous) {
        require(*previous, {n, 3});
        old = bind(*previous);
    }
    struct Push {
        Face counts;
        Edge leaves, offsets;
        float radius, query;
        std::array<float, 4> law;
        float floor;
        uint32_t pass, a, b, capacity, mode, pairs;
        union {
            float relaxation;
            uint32_t hasRadii;
        };
    };
    static_assert(sizeof(Push) == 84);
    Sequence seq;
    auto run = [&](uint32_t pass, Edge count, Bindings bindings) {
        bool basic = pass == 4 || pass == 1;
        auto pairCount = !basic && pairs ? pairs->capacity() : 0;
        auto& pipeline = dat && !basic ? truncatePipeline : (pairCount ? emitPairs : proximity);
        if (!pipeline) pipeline = dat && !basic ? datPipeline(r) : proximityPipeline(r, pairCount != 0);
        Push p{surface.counts,
               leaves,
               surface.offsets,
               radius,
               queryRadius,
               pass == 2 ? law : std::array<float, 4>{},
               floor,
               pass,
               count[0],
               count[1],
               pass == 3 ? 0u : cap,
               basic ? 0u : mode,
               pairCount,
               {}};
        if (dat && !basic) {
            p.relaxation = dat->relaxation;
        } else {
            p.hasRadii = bool(vertexRadii);
            bindings.push_back(vertexRadii ? bind(*vertexRadii) : unused);
        }
        // Eight lanes cooperate on a query. All other passes use one lane per item.
        auto workgroups = [pass](uint32_t items) { return pass == 2 ? (items + 7) / 8 : groups(items); };
        dispatch(seq, pipeline, bindings, workgroups(count[0]) + workgroups(count[1]) + (pass == 0 ? groups(n) : 0), p);
    };
    if (mode != commitOnly) {
        if (cap) run(4, {1, 0}, {bind(state), unused, unused, unused, unused, unused, unused, unused, cached});
        run(0, leaves,
            {bind(state),
             unused,
             bind(hierarchy, writeOnly),
             output,
             {dist, writeOnly},
             {anchor, writeOnly},
             update,
             unused,
             cached});
        auto level = leaves;
        while (std::max(level[0], level[1]) > 64) {
            for (auto& x : level) x = x > 64 ? x / 64 : 0;
            run(1, level,
                {unused, unused, bind(hierarchy, rw), unused, unused, unused, unused, unused,
                 cap ? bind(cache) : unused});
        }
        if (mode != boundsMode && mode != partialBounds) output.access = rw;
        run(2, {vf ? n : 0, ee ? e : 0},
            {bind(state), unused, bind(hierarchy), output, {dist, rw}, unused, update, old, cached});
    }
    if (mode == orderedContacts)
        run(5, {9 * n, 0}, {unused, unused, unused, bind(contactSums), bind(*blocks, writeOnly),
                             unused, unused, unused, unused});
    if (dat || mode == commitOnly) {
        if (dat)
            output.access = readOnly;
        else
            mode = contactsMode;
        run(3, {n, 0},
            {bind(state, writeOnly), unused, unused, output, bind(*squaredDistances), bind(*reference), update, unused,
             unused});
    }
    return seq;
}

Sequence SurfaceIndex::contacts(Tensor& previous, float dt, NormalBarrier b, std::optional<Coulomb> c) {
    positive(dt);
    return query(contactsMode, nullptr, &previous,
                 {dt * dt, c ? c->coefficient : 0.f, c ? dt * c->speed : 0.f, b.stiffness});
}

Sequence SurfaceIndex::bounds(Tensor* t) { return query(t ? partialBounds : boundsMode, t); }

Sequence SurfaceIndex::commit(Tensor& t) { return query(commitOnly, &t); }

Sequence SurfaceIndex::truncate(Tensor& t, DAT d) {
    if (&t == &state || &t == reference.get()) throw Error("DAT needs a separate candidate tensor");
    return query(d.mode == DAT::planar ? planarDAT : isotropicDAT, &t, nullptr, {}, nullptr, true, true, false, d);
}

ContactPairs SurfaceIndex::pairs(StreamGraph& g, uint32_t cap, bool vf, bool ee, bool ogc, bool diff) {
    if (!cap || cap >= (1u << 28)) throw Error("invalid pair capacity");
    size_t offset = 256ull + 256ull * ((cap + 15) / 16);
    auto buf = surface.resources.allocateBuffer(offset + 32ull * cap, storage);
    ContactPairs result{TensorView({buf, 0, 4}, {1}, {}, DType::uint32),
                        TensorView({buf, 256, 16ull * cap}, {cap, 4}, {}, DType::uint32),
                        TensorView({buf, offset, 32ull * cap}, {cap, 2, 4})};
    auto seq = query(ogc ? ogcMode : pairsMode, nullptr, nullptr, {}, &result, vf, ee, diff);
    if (!diff)
        g.stage(seq);
    else {
        auto backward = [this, cap, offset, ogc](StreamGraph& back, const Views& inputs, const Views& outputs,
                                                 const Seeds& seeds) {
            auto dx = back.temporary({cap, 4, 3});
            Sequence seq;
            if (!adjoint) adjoint = pairAdjointPipeline(surface.resources);
            dispatch(seq, adjoint,
                     {{inputs[0].region(), readOnly},
                      bind(outputs[0].region().buffer),
                      {seeds[2]->region(), readOnly},
                      {dx.region(), writeOnly}},
                     groups(cap), Face{cap, uint32_t(offset / 4), uint32_t(ogc && surface.counts[1])});
            back.stage(seq);
            return Gradients{scatter_sum(back.input(outputs[1]), back.input(dx), surface.counts[0])};
        };
        g.stageWithVJP(seq, {{state.view()}, {result.count, result.vertices, result.geometry}, backward, false, {}});
    }
    return result;
}

ContactPairs SurfaceIndex::contactBlocks(StreamGraph& g, Tensor& previous, float dt, NormalBarrier barrier,
                                         std::optional<Coulomb> friction, uint32_t capacity) {
    positive(dt);
    require(previous, {surface.counts[0], 3});
    auto result = pairs(g, capacity, true, true, true, true);
    auto features = result.read(g);
    auto [block, normal, load] = barrier.response(features.delta, contactDistance(g, features));
    if (friction)
        block = block + friction->response(features.relative(g.input(state.view()) - g.input(previous.view())), normal,
                                           load, dt);
    g.output(features.accumulate(block, surface.counts[0]).packed() * (dt * dt), blocks->view());
    return result;
}

namespace {
std::vector<Quaternion> frames(const std::vector<Vec3>& points, const Segments& edges) {
    std::vector<Quaternion> result;
    uint32_t previous = UINT32_MAX;
    std::array<double, 3> tangent{};
    std::array<double, 4> q{};
    for (auto [a, b] : edges) {
        if (a != previous) {
            tangent = {0, 0, 1};
            q = {0, 0, 0, 1};
        }
        auto [u, v, w] = tangent;
        for (int i = 0; i < 3; i++) tangent[i] = double(points[b][i]) - points[a][i];
        double length = std::hypot(tangent[0], tangent[1], tangent[2]);
        if (!length) throw Error("rod segments must have positive length");
        for (auto& f : tangent) f /= length;
        auto [x, y, z] = tangent;
        auto [X, Y, Z, W] = q;
        double i = v * z - w * y, j = w * x - u * z, k = u * y - v * x, r = 1 + u * x + v * y + w * z;
        if (std::hypot(std::hypot(i, j), std::hypot(k, r)) < 1e-10)
            q = {W, Z, -Y, -X};
        else {
            q = {r * X + W * i + j * Z - k * Y, r * Y + W * j + k * X - i * Z, r * Z + W * k + i * Y - j * X,
                 r * W - i * X - j * Y - k * Z};
            auto norm = std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
            for (auto& f : q) f /= norm;
        }
        result.push_back({float(q[0]), float(q[1]), float(q[2]), float(q[3])});
        previous = b;
    }
    return result;
}

Segments schedule(Ids& packed, const std::vector<Ids>& adjacency, const Ids& fixed) {
    std::vector<Ids> groups;
    Ids colors(adjacency.size(), UINT32_MAX);
    for (auto i : fixed) {
        if (i >= colors.size()) throw Error("fixed index outside rod topology");
        colors[i] = UINT32_MAX - 1;
    }
    for (uint32_t i = 0; i < colors.size(); i++)
        if (colors[i] == UINT32_MAX) {
            std::set<uint32_t> used;
            for (auto j : adjacency[i]) used.insert(colors[j]);
            uint32_t c = 0;
            while (used.contains(c)) ++c;
            colors[i] = c;
            if (c == groups.size()) groups.emplace_back();
            groups[c].push_back(i);
        }
    Segments result;
    for (auto& ids : groups) {
        result.push_back({uint32_t(packed.size()), uint32_t(ids.size())});
        packed.insert(packed.end(), ids.begin(), ids.end());
    }
    return result;
}
}  // namespace

Rods::Rods(ResourceGroup& r, const std::vector<Vec3>& rest, std::optional<Segments> segmentsIn, float stretch,
           float bend, float density, Ids pinned, Ids fixed)
    : SurfaceTopology(r) {
    validate(rest);
    positive(density);
    uint32_t n = rest.size();
    if (segmentsIn)
        edges = std::move(*segmentsIn);
    else
        for (uint32_t i = 1; i < n; i++) edges.push_back({i - 1, i});
    uint32_t m = edges.size();
    std::vector<Ids> incident(n), neighbors(n), adjacent(m);
    std::set<Edge> seen;
    std::vector<float> values(n + m);
    for (uint32_t s = 0; s < m; s++) {
        auto [a, b] = edges[s];
        if (a >= n || b >= n || a == b || !seen.insert(key(a, b)).second)
            throw Error("expected distinct in-range rod segments");
        auto x = rest[a], y = rest[b];
        auto l = std::hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
        values[n + s] = l;
        for (auto i : edges[s]) {
            incident[i].push_back(s);
            values[i] += .5f * density * l;
        }
        neighbors[a].push_back(b);
        neighbors[b].push_back(a);
    }
    for (auto& row : incident)
        if (row.empty()) throw Error("isolated rod vertex");
    auto q = frames(rest, edges);
    for (uint32_t i = 0; i < m; i++)
        for (auto v : edges[i])
            for (auto j : incident[v])
                if (j != i) adjacent[i].push_back(j);
    Ids packed(n + m + 1);
    for (uint32_t i = 0; i < n + m; i++) {
        auto& row = i < n ? incident[i] : adjacent[i - n];
        packed[i] = packed.size();
        packed.insert(packed.end(), row.begin(), row.end());
    }
    packed[n + m] = packed.size();
    vertices = schedule(packed, neighbors, pinned);
    segments = schedule(packed, adjacent, fixed);
    counts = {n, 0, m};
    material = std::make_unique<Tensor>(r, Shape{2}, BufferUsage{} | BufferUsageFlag::Shared);
    setStretch(stretch);
    setBend(bend);
    topology = data(r, {m, 2}, edges, DType::uint32);
    links = data(r, {uint32_t(packed.size())}, packed, DType::uint32);
    measures = data(r, {n + m}, values);
    positions = data(r, {n, 3}, rest);
    orientations = data(r, {m, 4}, q);
    restOrientations = data(r, {m, 4}, q);
}

void Rods::setPose(const std::vector<Vec3>& p) {
    validate(p);
    if (p.size() != counts[0]) throw Error("pose must match the rod vertex count");
    upload(*orientations, frames(p, edges));
    upload(*positions, p);
}

float Rods::stretch() const {
    float x;
    material->view().region().buffer->getData(0, reinterpret_cast<char*>(&x), 4);
    return x;
}

float Rods::bend() const {
    float x;
    material->view().region().buffer->getData(4, reinterpret_cast<char*>(&x), 4);
    return x;
}

void Rods::setStretch(float x) {
    if (!(x > 0 && std::isfinite(x))) throw Error("expected positive stretch");
    material->view().region().buffer->setData(0, reinterpret_cast<char*>(&x), 4);
}

void Rods::setBend(float x) {
    if (!(x >= 0 && std::isfinite(x))) throw Error("expected nonnegative bend");
    material->view().region().buffer->setData(4, reinterpret_cast<char*>(&x), 4);
}

SurfaceIndex Rods::index(float r, uint32_t c, float f, std::optional<float> q) {
    return {*this, *positions, r, c, f, q};
}

Sweep Rods::positionSweep(Tensor& target, float dt, Tensor* trial, Tensor* blocks) {
    positive(dt);
    if (!trial) trial = positions.get();
    auto n = counts[0];
    require(*trial, {n, 3});
    require(target, {n, 3});
    if (blocks) require(*blocks, {n, 3, 3});
    return sweep(*trial, target, dt, blocks, false, 0);
}

Sweep Rods::orientationSweep(uint32_t refinements) {
    return sweep(*positions, *measures, 0, nullptr, true, refinements);
}

Sweep Rods::sweep(Tensor& p, Tensor& target, float dt, Tensor* blocks, bool frame, uint32_t refinements) {
    Sweep seq;
    auto& inputs = seq.rule.inputs;
    inputs = {p.view(), orientations->view(), material->view(), frame ? restOrientations->view() : target.view()};
    if (blocks) inputs.push_back(blocks->view());
    seq.rule.outputs = {inputs[frame]};
    auto run = [this, frame, dt, refinements, hasBlocks = bool(blocks)](Sequence& seq, Views views, bool reverse) {
        Bindings bindings;
        for (size_t i = 0; i < views.size(); i++)
            bindings.push_back({views[i].region(), i == frame || i >= 9 ? rw : readOnly});
        auto& colors = frame ? segments : vertices;
        auto& pipeline = reverse ? backwardPipeline : forwardPipeline;
        if (!pipeline) pipeline = rodPipeline(resources, reverse);
        for (size_t i = 0; i < colors.size(); i++) {
            auto [offset, count] = colors[reverse ? colors.size() - 1 - i : i];
            struct Push {
                uint32_t count, offset, n, frame;
                float dt2;
                uint32_t blocks, refinements;
            };
            dispatch(seq, pipeline, bindings, groups(count),
                     Push{count, offset, counts[0], frame, dt * dt, hasBlocks, refinements});
        }
    };
    run(seq,
        {p.view(), orientations->view(), topology->view(), restOrientations->view(), measures->view(), links->view(),
         target.view(), blocks ? blocks->view() : measures->view(), material->view()},
        false);
    seq.rule.vjp = [this, run, frame](StreamGraph& g, const Views& before, const Views& after, const Seeds& seeds) {
        auto work = [&](TensorView t, std::optional<TensorView> source) {
            auto v = g.temporary(t.shape());
            g.output(source ? g.input(*source) : full(t.shape(), 0), v);
            return v;
        };
        Views state{before[0], before[1]}, grads;
        state[frame] = work(after[0], after[0]);
        for (size_t i = 0; i < before.size(); i++)
            grads.push_back(work(before[i], i == frame ? seeds[0] : std::nullopt));
        auto unused = grads[2];
        Sequence back;
        run(back,
            {state[0], state[1], topology->view(), frame ? before[3] : restOrientations->view(), measures->view(),
             links->view(), before[frame], before.size() > 4 ? before[4] : measures->view(), before[2],
             frame ? grads[3] : unused, grads[0], grads[1], frame ? unused : grads[3],
             before.size() > 4 ? grads[4] : unused, grads[2]},
            true);
        g.stage(back);
        Gradients result;
        for (auto t : grads) result.emplace_back(g.input(t));
        return result;
    };
    return seq;
}

Sweep springSweep(ResourceGroup& r, Tensor& state, Tensor& previous, Tensor& inertia, Tensor& neighbors,
                  Tensor& material, const Coloring& colors, Tensor& blocks, float dt, Tensor* reference,
                  Tensor* distances, float floor, float friction) {
    auto n = colors.size;
    if (neighbors.view().shape().size() != 2) throw Error("expected neighbor rows");
    auto degree = neighbors.view().shape()[1];
    for (auto t : {&state, &previous, &inertia}) require(*t, {n, 3});
    require(neighbors, {n, degree}, DType::uint32);
    require(material, {n, degree, 3});
    require(blocks, {n, 3, 3});
    if (bool(reference) != bool(distances)) throw Error("supply reference and squared_distances together");
    if (reference) {
        require(*reference, {n, 3});
        require(*distances, {n});
    }
    positive(dt);
    if (!(friction >= 0 && std::isfinite(friction))) throw Error("expected nonnegative floor friction");
    Sweep seq;
    auto& args = seq.rule.inputs;
    args = {state.view(), previous.view(), inertia.view(), neighbors.view(), material.view(), blocks.view()};
    if (reference) {
        args.push_back(reference->view());
        args.push_back(distances->view());
    }
    seq.rule.outputs = {state.view()};
    Ids ids;
    for (auto& row : colors.groups) ids.insert(ids.end(), row.begin(), row.end());
    auto buffer = r.allocateBuffer(ids.size() * 4, storage);
    buffer->setData(ids.begin(), ids.end());
    Bindings bindings{bind(state, rw),
                      bind(previous),
                      bind(inertia),
                      bind(neighbors),
                      bind(material),
                      bind(blocks),
                      bind(reference ? *reference : previous),
                      bind(distances ? *distances : previous),
                      bind(buffer)};
    struct Push {
        uint32_t size, degree, offset;
        float dt, friction, floor;
        uint32_t limited;
    };
    uint32_t offset = 0;
    auto pipeline = vertexPipeline(r);
    for (auto& row : colors.groups) {
        dispatch(seq, pipeline, bindings, groups(row.size()),
                 Push{uint32_t(row.size()), degree, offset, dt, friction, floor, uint32_t(reference != nullptr)});
        offset += row.size();
    }
    seq.rule.vjp = [colors, dt, floor, friction](StreamGraph& back, const Views& before, const Views&,
                                                 const Seeds& seeds) {
        StreamGraph graph(back.device());
        auto work = back.temporary(before[0].shape());
        back.output(back.input(before[0]), work);
        auto old = graph.input(before[1]), target = graph.input(before[2]), links = graph.input(before[3]),
             springs = graph.input(before[4]), packed = graph.input(before[5]);
        graph.colored(graph.state(work), colors, [&](Expr p, Expr ids) {
            auto rows = links[ids], x = p[ids];
            auto spring = springBlock(p[rows] - unsqueeze(x, 1), old[rows] - unsqueeze(old[ids], 1), springs[ids], dt);
            auto active = unsqueeze(1.f - equal(rows, unsqueeze(ids, 1)), 2);
            auto b = inertiaBlock(x, target[ids]) + VertexBlock::unpack(packed[ids]) +
                     VertexBlock{sum(active * spring.force, 1), sum(active * spring.hessian, 1)};
            b = {graph.snapshot(b.force), graph.snapshot(b.hessian)};
            auto point = std::isfinite(floor) ? floorContact(b, x, old[ids], floor, friction) : x + b.solve();
            if (before.size() > 6)
                point = boundDisplacement(graph.input(before[6])[ids], materialize(point), graph.input(before[7])[ids]);
            return point;
        });
        Views sources = before;
        sources[0] = work;
        Views targets, grads;
        Gradients result;
        // The nested VJP already adds aliases. Pass the sum back exactly once.
        std::set<std::pair<Buffer*, size_t>> seen;
        for (auto& v : sources) {
            if (v.dtype() != DType::float32) {
                result.push_back({});
                continue;
            }
            if (!seen.emplace(v.region().buffer, v.region().byteOffset).second) {
                result.emplace_back(full(v.shape(), 0));
                continue;
            }
            targets.push_back(v);
            grads.push_back(back.temporary(v.shape()));
            result.emplace_back(back.input(grads.back()));
        }
        back.stage(graph.compileVJP({work}, targets, {*seeds[0]}, grads));
        return result;
    };
    return seq;
}

std::pair<Vec3, Vec3> DistanceField::bounds() const {
    Vec3 c, e;
    for (int i = 0; i < 3; i++) {
        e[i] = .5f * (grid.size()[i] - 1) * grid.voxelSize();
        c[i] = grid.origin()[i] + e[i];
    }
    return {c, e};
}

namespace {
template <class T>
Buffer* buffer(ResourceGroup& r, const std::vector<T>& values) {
    size_t size = values.size() * sizeof(T);
    auto b = r.allocateBuffer(std::max(size, size_t(4)), storage);
    if (size) b->setData(0, reinterpret_cast<const char*>(values.data()), size);
    return b;
}
}  // namespace

SDFCollection::SDFCollection(Device& d, std::vector<DistanceField> fields, uint32_t steps,
                             std::optional<std::array<Vec3, 2>> region)
    : window(d), fields(std::move(fields)), maxSubsteps(steps), region(region) {
    if (!steps) throw Error("expected a positive step count");
    struct Grid {
        Vec3 origin;
        float inverse;
        Face size;
        uint32_t offset;
    };
    std::vector<Grid> meta;
    std::vector<float> values;
    for (auto& f : this->fields) {
        auto& g = f.grid;
        auto v = g.values();
        auto o = g.origin();
        if (values.size() + v.size() > UINT32_MAX) throw Error("SDF collection too large");
        meta.push_back({{o[0], o[1], o[2]}, 1 / g.voxelSize(), g.size(), uint32_t(values.size())});
        values.insert(values.end(), v.begin(), v.end());
    }
    grids = buffer(d, meta);
    samples = buffer(d, values);
    auto flags = BufferUsageFlag::Shared | BufferUsageFlag::Storage;
    // Up to 32 fields fit in a word per cell of the optional 16^3 broad phase.
    const auto candidateBytes = region && meta.size() <= 32 ? 4096 * sizeof(uint32_t)
                                                            : std::max<size_t>(4, 4 * meta.size());
    for (int i = 0; i < d.frameSlotCount(); i++) {
        slots.push_back({d.allocateBuffer(std::max<size_t>(4, 64 * meta.size() * (size_t(steps) + 1)), flags),
                         d.allocateBuffer(candidateBytes, flags)});
    }
}

void SDFCollection::prepare(uint32_t slot, const Poses& poses, bool floorOnly) {
    auto& s = slots.at(slot);
    if (poses.size() > size_t(maxSubsteps) + 1) throw Error("too many obstacle poses");
    std::vector<linalg::Mat4f> packed;
    std::set<uint32_t> candidates;
    bool spatial = region && !floorOnly && fields.size() <= 32 && s.candidates->size() >= 4096 * sizeof(uint32_t);
    if (spatial)
        for (int j = 0; j < 3; ++j) {
            float size = (*region)[1][j] - (*region)[0][j];
            if (!(size > 0 && std::isfinite(size))) spatial = false;
        }
    Ids masks(spatial ? 4096 : 0);
    for (auto& joints : poses)
        for (uint32_t i = 0; i < fields.size(); i++) {
            auto& field = fields[i];
            auto& matrix = joints.at(field.joint);
            packed.push_back(matrix);
            if (floorOnly) continue;
            bool overlaps = true;
            if (region) {
                auto [c, e] = field.bounds();
                Face lo{}, hi{};
                for (int j = 0; j < 3; j++) {
                    float center = matrix[3][j], radius = 0;
                    for (int k = 0; k < 3; k++) {
                        center += matrix[k][j] * c[k];
                        radius += std::abs(matrix[k][j]) * e[k];
                    }
                    const float lower = (*region)[0][j], upper = (*region)[1][j];
                    radius += 1e-5f * (1 + std::abs(center) + radius);
                    if (center + radius < lower || center - radius > upper) {
                        overlaps = false;
                        break;
                    }
                    if (spatial) {
                        auto cell = [&](float x) {
                            return uint32_t(std::clamp((x - lower) / (upper - lower) * 16, 0.f, 15.f));
                        };
                        lo[j] = cell(center - radius);
                        hi[j] = cell(center + radius);
                    }
                }
                // Union over every prepared pose. The shader tests exact grid membership.
                if (spatial && overlaps)
                    for (auto z = lo[2]; z <= hi[2]; ++z)
                        for (auto y = lo[1]; y <= hi[1]; ++y)
                            for (auto x = lo[0]; x <= hi[0]; ++x)
                                masks[x + 16 * y + 256 * z] |= 1u << i;
            }
            if (overlaps && !spatial) candidates.insert(i);
        }
    static_assert(sizeof(linalg::Mat4f) == 64);
    if (!packed.empty()) s.poses->setData(0, reinterpret_cast<const char*>(packed.data()), packed.size() * 64);
    Ids ids(candidates.begin(), candidates.end());
    if (spatial) s.candidates->setData(masks.begin(), masks.end());
    else if (!ids.empty()) s.candidates->setData(ids.begin(), ids.end());
    s.steps = poses.size();
    s.count = spatial ? UINT32_MAX : uint32_t(ids.size());
    s.floorOnly = floorOnly;
}

SurfaceProjection::SurfaceProjection(SDFCollection& c, const Triangles& faces, TensorView p, TensorView v, TensorView u,
                                     float clearance, float floor, float friction, const Segments& segments)
    : positions(p), velocities(v), predicted(u), collection(c), clearance(clearance), floor(floor), friction(friction) {
    uint32_t n = p.shape().at(0);
    for (auto& t : {p, v, u})
        if (t.shape() != Shape{n, 3} || t.dtype() != DType::float32 || !t.isPacked())
            throw Error("expected packed float32 (N, 3) views");
    std::vector<std::set<Edge>> neighbors(n);
    for (auto f : faces)
        for (int i = 0; i < 3; i++) {
            auto a = f[i], b = f[(i + 1) % 3], d = f[(i + 2) % 3];
            if (a >= n || b >= n || d >= n) throw Error("invalid surface index");
            neighbors[a].insert({{b, b}, {d, d}, key(b, d)});
        }
    for (auto [a, b] : segments) {
        if (a == b || a >= n || b >= n) throw Error("invalid surface segment");
        neighbors[a].insert(Edge{b, b});
        neighbors[b].insert(Edge{a, a});
    }
    // Canonical features let both endpoints (or all three triangle corners)
    // reuse a single field evaluation. Keep the original per-vertex tie order.
    std::map<Face, uint32_t> features;
    Ids packed(n + 2);
    for (uint32_t i = 0; i < n; i++) {
        packed[i] = packed.size();
        for (auto [a, b] : neighbors[i]) {
            Face feature{i, a, b};
            if (a == b) feature = {std::min(i, a), std::max(i, a), UINT32_MAX};
            else std::ranges::sort(feature);
            auto it = features.try_emplace(feature, uint32_t(features.size())).first;
            packed.insert(packed.end(), {it->second, a == b ? a : UINT32_MAX});
        }
    }
    packed[n] = packed.size();
    featureCount = features.size();
    packed[n + 1] = featureCount;
    packed.resize(packed[n] + 3ull * featureCount);
    for (const auto& [feature, id] : features)
        std::ranges::copy(feature, packed.begin() + packed[n] + 3ull * id);
    links = buffer(c.window, packed);
    scratch = c.window.allocateBuffer(12ull * n + 36ull * featureCount, storage);
    pipeline = surfaceSdfPipeline(c.window);
}

Sequence SurfaceProjection::stage(uint32_t slot, uint32_t step, float dt) const {
    auto& s = collection.slots.at(slot);
    positive(dt);
    if (!step || step >= s.steps) throw Error("expected a prepared pose step and positive dt");
    if (!(floorFriction >= 0 && std::isfinite(floorFriction) &&
          std::isfinite(floorVelocity[0]) && std::isfinite(floorVelocity[1])))
        throw Error("expected nonnegative finite floor friction and finite floor velocity");
    struct Push {
        std::array<float, 8> bounds;
        uint32_t step, count, n;
        float dt;
        uint32_t pass;
        float clearance, floor, friction;
        std::array<float, 2> floorVelocity;
        float floorFriction;
    };
    static_assert(sizeof(Push) == 76);
    uint32_t n = positions.shape()[0];
    Sequence seq;
    Push push{{-INFINITY, -INFINITY, -INFINITY, -INFINITY, INFINITY, INFINITY, INFINITY, INFINITY},
              step,
              s.count,
              n,
              dt,
              0,
              clearance,
              floor,
              friction,
              floorVelocity,
              floorFriction};
    if (!s.floorOnly && collection.region)
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++) push.bounds[4 * i + j] = (*collection.region)[i][j];
    auto run = [&](uint32_t pass, uint32_t count) {
        push.pass = pass;
        dispatch(seq, pipeline,
                 {{predicted.region(), readOnly},
                  {positions.region(), pass >= 4 ? readOnly : !pass ? rw : pass % 2 ? writeOnly : readOnly},
                  {velocities.region(), pass >= 4 ? readOnly : rw},
                  bind(collection.grids),
                  bind(collection.samples),
                  bind(s.poses),
                  bind(s.candidates),
                  bind(links),
                  bind(scratch, pass >= 4 || pass == 2 ? rw : pass ? readOnly : writeOnly)},
                 groups(count), push);
    };
    run(0, n);
    for (uint32_t i = 1; i < 4; ++i) {
        if (featureCount) run(i + 4, featureCount);
        run(i, n);
    }
    return seq;
}
}  // namespace hotfish::physics
