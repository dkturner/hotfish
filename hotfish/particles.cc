// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <hotfish/particles.hpp>
#include <numeric>

namespace hotfish::physics {
using namespace tensor;
namespace {
using Exprs = std::vector<Expr>;
using Error = std::invalid_argument;
BufferUsage usage(bool host) {
    BufferUsage u{};
    return host ? u | BufferUsageFlag::Shared : u;
}

uint32_t check(const std::vector<Vec3>& p) {
    if (p.empty() || p.size() > UINT32_MAX) throw Error("expected nonempty finite 3D points");
    for (auto row : p)
        for (auto x : row)
            if (!std::isfinite(x)) throw Error("expected nonempty finite 3D points");
    return p.size();
}

void positive(float x) {
    if (!(x > 0 && std::isfinite(x))) throw Error("expected positive finite mass and time step");
}

template <class T>
void upload(Tensor& t, const std::vector<T>& data) {
    t.view().region().buffer->setData(0, reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
}

auto integers(ResourceGroup& r, Shape shape) {
    return std::make_unique<Tensor>(r, std::move(shape), BufferUsage{}, DType::uint32);
}

Exprs readAll(StreamGraph& g, const Views& views) {
    Exprs x;
    for (auto& v : views) x.push_back(g.input(v));
    return x;
}

StateExpressions unpack(Expr x) {
    auto field = [&](int i, int n) {
        Exprs cols;
        for (int j = 0; j < n; j++) cols.push_back(select(x, 2, i + j));
        return stack(cols);
    };
    return {StateExpressions::Rigid{field(0, 3), field(3, 4), field(7, 3), field(10, 3)}, {}};
}

template <class Push>
void dispatch(Sequence& seq, ComputePipeline& pipeline, const Views& inputs, const Views& outputs, uint32_t n,
              const Push& push) {
    if (!n) return;
    std::vector<ComputeBinding> bindings;
    for (auto& v : inputs) bindings.push_back({v.region(), ComputeAccess::read});
    for (auto& v : outputs) bindings.push_back({v.region(), ComputeAccess::readWrite});
    uint32_t groups = 1 + (n - 1) / 64, width = std::min(65535u, groups);
    seq.appendDispatch(pipeline, bindings, {width, (groups + width - 1) / width, 1},
                       std::as_bytes(std::span(&push, 1)));
}

StageRule discrete(Views inputs, Views outputs) {
    return {inputs,
            outputs,
            [](StreamGraph&, const Views& inputs, const Views&, const Seeds&) {
                Gradients grads;
                for (auto& v : inputs) grads.emplace_back(full(v.shape(), 0));
                return grads;
            },
            false,
            {}};
}

ParticleResponse response(const Model& model, const StateExpressions& state, Expr x, Expr v, Expr force, float dt,
                          float mass, float radius, const ParticleOptions& o, StreamGraph* graph = nullptr) {
    positive(dt);
    positive(mass);
    if (o.loads) force = force + o.loads->particles;
    auto proposed = v + (dt / mass) * force;
    if (graph) proposed = graph->snapshot(proposed);
    auto r = model.resolveParticles(state, x + dt * proposed, proposed, dt, mass, radius, o.friction, o.restitution,
                                    o.sweepSteps);
    if (o.loads) {
        r.forces = r.forces + o.loads->forces;
        r.torques = r.torques + o.loads->torques;
    }
    return r;
}

StateExpressions advance(const Model& model, const StateExpressions& state, const ParticleResponse& r, float dt,
                         const ParticleOptions& o) {
    return model.stepState(state, o.actions, dt, o.contact, o.frictionScale, o.elasticityScale, r.forces, r.torques);
}

// Replace cached results on overflow. Only the branch taken during the
// forward pass receives cotangents, even if checkpointing replays the query.
using Scan = std::function<Sequence(const Views&, const Views&, const Seeds&)>;
void fallback(StreamGraph& graph, const Views& args, const Views& outputs, TensorView flag, Scan scan) {
    Views inputs = outputs;
    inputs.push_back(flag);
    inputs.insert(inputs.end(), args.begin(), args.end());
    auto backward = [scan](StreamGraph& g, const Views& all, const Views& results, const Seeds& seeds) {
        size_t n = results.size();
        Views data(all.begin() + n + 1, all.end()), targets;
        Gradients terms;
        auto overflow = select(g.input(all[n]), 0, 0);
        for (size_t j = 0; j < n; j++)
            terms.emplace_back(results[j].dtype() != DType::float32 ? std::optional<Expr>{}
                               : seeds[j]                           ? where(overflow, 0.f, g.input(*seeds[j]))
                                                                    : full(results[j].shape(), 0));
        terms.push_back({});
        bool active = std::ranges::any_of(seeds, [](auto& x) { return x.has_value(); });
        for (auto& t : data) {
            if (t.dtype() != DType::float32) {
                terms.push_back({});
                continue;
            }
            if (!active) {
                terms.emplace_back(full(t.shape(), 0));
                continue;
            }
            targets.push_back(g.temporary(t.shape()));
            terms.emplace_back(where(overflow, g.input(targets.back()), 0.f));
        }
        if (active) g.stage(scan(data, targets, seeds));
        return terms;
    };
    graph.stageWithVJP(scan(args, outputs, {}), {inputs, outputs, backward, true, {}});
}
}  // namespace

Particles::Particles(ResourceGroup& r, std::vector<Vec3> p, float m, std::optional<std::vector<Vec3>> v, float rad,
                     bool host)
    : rest(std::move(p)),
      initialVelocity(v ? std::move(*v) : std::vector<Vec3>(rest.size())),
      resources(r),
      mass(m),
      radius(rad),
      count(check(rest)),
      positions(r, {count, 3}, usage(host)),
      velocities(r, {count, 3}, usage(host)) {
    positive(m);
    if (!(std::isfinite(rad) && rad >= 0)) throw Error("expected nonnegative radius");
    if (check(initialVelocity) != count) throw Error("expected one initial velocity per particle");
    reset();
}

void Particles::reset() {
    upload(positions, rest);
    upload(velocities, initialVelocity);
}

void Particles::integrate(StreamGraph& g, Expr force, float dt, const Project& project) {
    positive(dt);
    auto v = g.input(velocities.view()) + (dt / mass) * force;
    if (v.shape() != positions.view().shape()) throw Error("force must broadcast to the particle velocity shape");
    v = g.snapshot(v);
    auto x = g.input(positions.view()) + dt * v;
    if (project) std::tie(x, v) = project(x, v);
    g.output(v, velocities.view());
    g.output(x, positions.view());
}

ParticleIndex Particles::index(float r, std::optional<float> q, uint32_t c) { return {resources, positions, r, q, c}; }

ParticleIndex::ParticleIndex(ResourceGroup& r, Tensor& p, float rad, std::optional<float> q, uint32_t c)
    : positions(p),
      radius(rad),
      queryRadius(q.value_or(rad)),
      count(p.view().shape().empty() ? 0 : p.view().shape()[0]),
      capacity(std::min(c, std::max(1u, count - 1))) {
    if (!count || p.view().shape() != Shape{count, 3} || p.view().dtype() != DType::float32)
        throw Error("expected float32 (N, 3) particle positions");
    if (!c || !(rad > 0 && queryRadius >= rad && std::isfinite(queryRadius)))
        throw Error("expected positive radius, capacity and a finite query radius at least as large");
    auto n = count;
    reference = std::make_unique<Tensor>(r, Shape{n, 3});
    if (queryRadius > rad) upload(*reference, std::vector<float>(3 * n, INFINITY));
    candidates = integers(r, {n, capacity});
    lengths = integers(r, {n});
    flags = integers(r, {2});
    rows = integers(r, {n});
    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    upload(*rows, ids);
    uint32_t buckets = 64;
    while (buckets < n) {
        if (buckets > UINT32_MAX / 8) throw Error("too many particles");
        buckets *= 8;
    }
    heads = integers(r, {buckets});
    links = integers(r, {n});
    auto& pipeline = *particlePipeline(r);
    struct Push {
        uint32_t mode, count, capacity;
        float radius, query;
    };
    uint32_t mode = 0;
    for (auto length : {1u, queryRadius > rad ? n : 0u, buckets, n, n})
        dispatch(refresh, pipeline, {p.view()},
                 {reference->view(), heads->view(), links->view(), candidates->view(), flags->view(), lengths->view()},
                 length, Push{mode++, n, capacity, radius, queryRadius});
}

ParticleQuery ParticleIndex::query(StreamGraph& g) {
    g.stageWithVJP(
        refresh, discrete({positions.view()}, {candidates->view(), lengths->view(), flags->view(), reference->view()}));
    return {g, *this};
}

namespace {
ParticlePairs pairs(Expr x, Expr rows, Expr j, float radius, bool cached, bool raw) {
    auto i = unsqueeze(rows, 1);
    auto n = x.shape()[0];
    auto valid = less(j, full({}, n, DType::uint32));
    if (!cached) valid = valid * (1.f - equal(i, j));
    if (!raw) j = minimum(j, full({}, n - 1, DType::uint32));
    auto delta = unsqueeze(x, 1) - x[j], d2 = sum(delta * delta, 2);
    return {i, j, delta, d2, valid * less(d2, radius * radius)};
}

Expr reducePairs(const ParticleQuery::Law& law, ParticlePairs p, const Exprs& args, std::optional<Expr> lengths = {}) {
    auto v = law(p, Exprs(args.begin() + 1, args.end()));
    auto shape = p.active.shape();
    shape.resize(std::max(size_t(2), v.shape().size()), 1);
    auto masked = where(reshape(p.active, shape), v, 0.f);
    return lengths ? sum_valid(masked, 1, *lengths) : sum(masked, 1);
}
}  // namespace

std::pair<ParticlePairs, Expr> ParticleQuery::read() {
    return {pairs(graph.input(index.positions.view()), graph.input(index.rows->view()),
                  graph.input(index.candidates->view()), index.radius, true, true),
            select(graph.input(index.flags->view()), 0, 0)};
}

std::unique_ptr<Tensor> ParticleQuery::sum(Law law, Views inputs) {
    inputs.insert(inputs.begin(), index.positions.view());
    auto args = readAll(graph, inputs);
    auto rows = index.rows->view(), flag = index.flags->view();
    float radius = index.radius;
    auto p = pairs(args[0], graph.input(rows), graph.input(index.candidates->view()), radius, true, false);
    auto result = reducePairs(law, p, args, graph.input(index.lengths->view()));
    auto& device = graph.device();
    auto output = std::make_unique<Tensor>(device, result.shape(), BufferUsage{}, result.dtype());
    graph.output(result, output->view());
    uint32_t n = index.count;
    if (index.capacity < n - 1)
        fallback(graph, inputs, {output->view()}, flag,
                 [=, &device](const Views& args, const Views& targets, const Seeds& seeds) {
                     StreamGraph fullGraph(device);
                     auto write = [&](StreamGraph& g, Expr j, bool accumulate) {
                         auto vars = readAll(g, args);
                         auto p = pairs(vars[0], g.input(rows), j, radius, false, false);
                         Exprs values{reducePairs(law, p, vars)};
                         if (!seeds.empty()) {
                             std::erase_if(vars, [](auto& x) { return x.dtype() != DType::float32; });
                             values = vjp(values, vars, std::array{g.input(*seeds[0])});
                         }
                         for (size_t i = 0; i < values.size(); i++)
                             g.output(accumulate ? g.input(targets.at(i)) + values[i] : values[i], targets.at(i));
                     };
                     if (n <= 4096)
                         write(fullGraph, unsqueeze(fullGraph.input(rows), 0), false);
                     else {
                         uint32_t width = std::max(1024u, 4096u * 4096 / n);
                         std::vector<uint32_t> cols(width);
                         std::iota(cols.begin(), cols.end(), 0);
                         auto offset = fullGraph.temporary({1}, DType::uint32);
                         fullGraph.output(full({1}, 0, DType::uint32), offset);
                         for (auto& t : targets) fullGraph.output(full(t.shape(), 0, t.dtype()), t);
                         StreamGraph tile(device);
                         auto start = tile.input(offset);
                         write(tile, unsqueeze(constant({width}, cols) + start, 0), true);
                         tile.output(start + full({}, width, DType::uint32), offset);
                         fullGraph.repeat(tile, 1 + (n - 1) / width);
                     }
                     Sequence seq;
                     seq.appendIf(flag, fullGraph.compile());
                     return seq;
                 });
    return output;
}

ParticleStep particleStep(const Model& m, const StateExpressions& state, Expr x, Expr v, Expr force, float dt,
                          float mass, float rad, ParticleOptions o) {
    auto r = response(m, state, x, v, force, dt, mass, rad, o);
    return {r.positions, r.velocities, advance(m, state, r, dt, o)};
}

ParticleCoupling::ParticleCoupling(Particles& p, Model& m, std::optional<AVBD> solver, bool host)
    : particles(p), model(m) {
    auto poses = m.rigidRestPoses();
    if (poses.empty() || !m.deformableRestPositions().empty())
        throw Error("particle coupling requires a nonempty rigid-only model");
    if (solver) {
        world = m.compile(p.resources, *solver);
        return;
    }
    rigid = std::make_unique<Tensor>(p.resources, Shape{uint32_t(poses.size()), 1, 13}, usage(host));
    for (auto pose : poses) {
        rest.insert(rest.end(), pose.position.begin(), pose.position.end());
        rest.insert(rest.end(), pose.orientation.begin(), pose.orientation.end());
        rest.insert(rest.end(), 6, 0);
    }
    upload(*rigid, rest);
}

void ParticleCoupling::reset() {
    particles.reset();
    if (world)
        world->reset();
    else
        upload(*rigid, rest);
}

StateExpressions ParticleCoupling::state(StreamGraph& g) const {
    return world ? world->graphState(g) : unpack(g.input(rigid->view()));
}

ParticleContacts ParticleCoupling::contacts(StreamGraph& g, float threshold) const {
    return model.particleContacts(state(g), g.input(particles.positions.view()), threshold, particles.radius);
}

void ParticleCoupling::step(StreamGraph& g, Expr force, float dt, ParticleOptions o) {
    auto s = state(g);
    auto x = particles.positions.view(), v = particles.velocities.view();
    auto r = response(model, s, g.input(x), g.input(v), force, dt, particles.mass, particles.radius, o, &g);
    auto corrected = g.snapshot(stack(std::array{r.positions, r.velocities}));
    if (!world)
        g.output(g.snapshot(concat(advance(model, s, r, dt, o).fields(), 2)), rigid->view());
    else {
        auto packed = transpose(concat(std::array{r.forces, r.torques}, 2), 0, 1);
        o.step.loads = g.temporary(packed.shape());
        g.output(packed, *o.step.loads);
        Sequence seq;
        world->appendStep(seq, dt, o.substeps, o.step);
        g.stage(seq);
    }
    g.output(select(corrected, 2, 1), v);
    g.output(select(corrected, 2, 0), x);
}

ParticleRigidQuery::ParticleRigidQuery(StreamGraph g, Particles& p, const Model& m, const StateExpressions& s,
                                       float threshold, uint32_t c, float dt)
    : graph(g), particles(p), model(m), threshold(threshold), capacity(std::min(p.count, c)) {
    auto data = m.particleBounds();
    uint32_t b = data.size(), n = p.count;
    if (!b || !capacity || b > UINT32_MAX / capacity ||
        !(dt >= 0 && std::isfinite(dt) && threshold >= 0 && std::isfinite(threshold)))
        throw Error("expected rigid bodies, positive capacity and finite nonnegative threshold and dt");
    auto& r = g.device();
    state = std::make_unique<Tensor>(r, Shape{b, 1, 13});
    g.output(concat(s.fields(), 2), state->view());
    bounds = std::make_unique<Tensor>(r, Shape{b, 4});
    upload(*bounds, data);
    indices = integers(r, {b, capacity});
    counts = integers(r, {b});
    overflow = integers(r, {1});
    Views inputs{p.positions.view(), p.velocities.view(), state->view(), bounds->view()},
        outputs{indices->view(), counts->view(), overflow->view()};
    struct Push {
        uint32_t reset, count, bodies, capacity;
        float distance, dt;
    };
    auto& pipeline = *candidatePipeline(r);
    Sequence seq;
    for (auto reset : {1u, 0u})
        dispatch(seq, pipeline, inputs, outputs, reset ? b * capacity : n,
                 Push{reset, n, b, capacity, threshold + p.radius, dt});
    g.stageWithVJP(seq, discrete(inputs, outputs));
}

std::tuple<Expr, ParticleContacts, Expr> ParticleRigidQuery::read() {
    auto ids = graph.input(indices->view());
    return {ids,
            model.indexedParticleContacts(unpack(graph.input(state->view())), graph.input(particles.positions.view()),
                                          ids, threshold, particles.radius),
            select(graph.input(overflow->view()), 0, 0)};
}

Exprs ParticleRigidQuery::reduce(Law law, Views fields, bool loads, Views outputs) {
    auto n = particles.count;
    Views args{state->view(), particles.positions.view()};
    for (auto& f : fields) {
        if (f.shape().empty() || f.shape()[0] != n || f.dtype() != DType::float32)
            throw Error("expected float32 particle fields");
        args.push_back(f);
    }
    auto evaluate = [this, n, law, loads](Exprs inputs, std::optional<Expr> ids = {}) {
        auto s = unpack(inputs[0]);
        auto x = inputs[1];
        auto hit = ids ? model.indexedParticleContacts(s, x, *ids, threshold, particles.radius)
                       : model.particleContacts(s, x, threshold, particles.radius);
        Exprs gathered;
        for (size_t i = 2; i < inputs.size(); i++)
            gathered.push_back(ids ? inputs[i][minimum(*ids, full({}, n - 1, DType::uint32))]
                                   : unsqueeze(inputs[i], 0));
        auto v = law(hit, gathered);
        if (loads) {
            auto r = hit.couple(v);
            return Exprs{r.particles, r.forces, r.torques};
        }
        auto masked = where(hit.active, v, 0.f);
        return Exprs{ids ? scatter_sum(*ids, masked, n) : tensor::sum(masked, 0)};
    };
    auto values = evaluate(readAll(graph, args), graph.input(indices->view()));
    if (capacity == n && outputs.empty()) return values;
    if (outputs.empty())
        for (auto& v : values) outputs.push_back(graph.temporary(v.shape()));
    if (outputs.size() != values.size()) throw Error("unexpected reduction output count");
    for (size_t i = 0; i < values.size(); i++) graph.output(values[i], outputs[i]);
    if (capacity < n)
        fallback(graph, args, outputs, overflow->view(),
                 [this, evaluate](const Views& inputs, const Views& targets, const Seeds& seeds) {
                     StreamGraph g(graph.device());
                     auto vars = readAll(g, inputs), values = evaluate(vars);
                     if (!seeds.empty()) {
                         Exprs weights;
                         for (size_t i = 0; i < values.size(); i++)
                             weights.push_back(seeds[i] ? g.input(*seeds[i]) : full(values[i].shape(), 0));
                         values = vjp(values, vars, weights);
                     }
                     for (size_t i = 0; i < values.size(); i++) g.output(values[i], targets.at(i));
                     Sequence seq;
                     seq.appendIf(overflow->view(), g.compile());
                     return seq;
                 });
    return readAll(graph, outputs);
}

ParticleLoads ParticleRigidQuery::couple(Law law, Views fields, Views out) {
    auto v = reduce(law, fields, true, out);
    return {v[0], v[1], v[2]};
}

Expr ParticleRigidQuery::sum(Law law, Views fields) { return reduce(law, fields, false, {})[0]; }
}  // namespace hotfish::physics
