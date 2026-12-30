// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <deque>
#include <hotfish/tensor.hpp>
#include <map>
#include <set>
#include <stdexcept>

namespace hotfish::tensor {
Expr solveSymmetric3x3(const Expr& m, const Expr& r, float floor) {
    auto shape = r.shape();
    if (shape.empty() || shape.back() != 3) throw std::invalid_argument("expected (..., 3) right hand sides");
    shape.back() = 6;
    if (m.shape() != shape) throw std::invalid_argument("expected (..., 6) matrices");
    auto col = [](Expr x, uint32_t i) { return select(x, x.shape().size() - 1, i); };
    auto a = col(m, 0), b = col(m, 1), c = col(m, 2), d = col(m, 3), e = col(m, 4), f = col(m, 5);
    auto x = col(r, 0), y = col(r, 1), z = col(r, 2);
    auto aa = d * f - e * e, ab = c * e - b * f, ac = b * e - c * d, bb = a * f - c * c, bc = b * c - a * e,
         cc = a * d - b * b;
    auto det = maximum(a * aa + b * ab + c * ac, floor);
    return stack(std::array{(aa * x + ab * y + ac * z) / det, (ab * x + bb * y + bc * z) / det,
                            (ac * x + bc * y + cc * z) / det});
}

Coloring::Coloring(std::vector<std::vector<uint32_t>> groups, uint32_t size) : groups(std::move(groups)), size(size) {
    std::set<uint32_t> seen;
    if (this->groups.empty()) throw std::invalid_argument("expected nonempty color groups");
    for (auto& rows : this->groups) {
        if (rows.empty()) throw std::invalid_argument("expected nonempty color groups");
        for (auto i : rows)
            if (i >= size || !seen.insert(i).second) throw std::invalid_argument("colors need distinct, in-range rows");
    }
}

std::unique_ptr<Tensor> Coloring::packedIndices(ResourceGroup& r) const {
    std::vector<uint32_t> data;
    for (auto& rows : groups) data.insert(data.end(), rows.begin(), rows.end());
    auto t = std::make_unique<Tensor>(r, Shape{uint32_t(data.size())}, BufferUsage{}, DType::uint32);
    t->view().region().buffer->setData(data.begin(), data.end());
    return t;
}

State StreamGraph::state(const TensorView& view) { return {*this, view, input(view)}; }

void StreamGraph::colored(const State& s, const Coloring& colors, const std::function<Expr(Expr, Expr)>& fn) {
    auto shape = s.value.shape();
    if (impl != s.graph.impl || shape.empty() || shape[0] != colors.size)
        throw std::invalid_argument("coloring must address this graph's state");
    for (auto& group : colors.groups) {
        shape[0] = group.size();
        auto rows = fn(s.value, constant({shape[0]}, group));
        if (rows.shape() != shape) throw std::invalid_argument("expected one replacement row per index");
        std::vector<uint32_t> inverse(colors.size);
        for (size_t i = 0; i < group.size(); i++) inverse.at(group[i]) = i + 1;
        auto map = constant({colors.size}, inverse);
        Shape mask(shape.size(), 1);
        mask[0] = colors.size;
        auto selected = reshape(greater(map, full({}, 0, DType::uint32)), mask);
        output(where(selected, rows[map - full({}, 1, DType::uint32)], s.value), s.storage);
    }
}

Expr StreamGraph::sampleSDF(const SignedDistanceSampler& sampler, const TensorView& p) {
    if (p.shape().empty()) throw std::invalid_argument("expected point rows");
    auto samples = temporary({p.shape()[0], 4});
    Sequence seq;
    sampler.append(seq, p, samples);
    stage(seq);
    return input(samples);
}

Expr StreamGraph::sampleSDF(const SignedDistanceSampler& sampler, const Expr& p) {
    auto points = temporary(p.shape());
    output(p, points);
    return sampleSDF(sampler, points);
}

void StreamGraph::repeat(const StreamGraph& body, uint32_t n) {
    if (!n) return;
    if (impl == body.impl) throw std::invalid_argument("a graph cannot contain itself");
    StageRule rule;
    rule.body = std::make_shared<StreamGraph>(body.frozen());
    stageWithVJP(body.compile(), std::move(rule), n);
}

namespace {
using Id = size_t;
using Ids = std::vector<Id>;
using Saved = std::map<Id, TensorView>;
using Set = std::set<Id>;
using Expressions = std::vector<Expr>;
bool floating(const TensorView& v) { return v.dtype() == DType::float32; }

bool contains(const Ids& ids, Id i) { return std::find(ids.begin(), ids.end(), i) != ids.end(); }

struct Step {
    StreamStep op;
    Ids reads, writes;
    Saved after;
    std::optional<Sequence> backward;
};

using Block = std::vector<Step*>;
struct Schedule {
    Views views;
    std::map<Buffer*, Ids> aliases;
    std::deque<Step> steps;
    Set written;
    Id bind(const TensorView& v) {
        if (!v.isPacked()) throw std::invalid_argument("stream VJP requires packed views");
        auto r = v.region();
        auto& ids = aliases[r.buffer];
        for (auto i : ids) {
            auto s = views[i].region();
            if (s.byteOffset == r.byteOffset && v.shape() == views[i].shape() && v.dtype() == views[i].dtype())
                return i;
            if (s.byteOffset < r.byteOffset + r.byteSize && r.byteOffset < s.byteOffset + s.byteSize)
                throw std::invalid_argument("stream VJP cannot differentiate partially overlapping views");
        }
        ids.push_back(views.size());
        views.push_back(v);
        return ids.back();
    }
    Ids bind(const Views& vv) {
        Ids ids;
        for (auto& v : vv) ids.push_back(bind(v));
        return ids;
    }
    Block expand(const StreamGraph& g) {
        Block block;
        for (auto& op : g.linearize()) {
            auto n = op.repetitions;
            if (op.rule.body) {
                auto nested = expand(*op.rule.body);
                while (n--) block.insert(block.end(), nested.begin(), nested.end());
                continue;
            }
            if (op.expressions.empty()) {
                if (!op.rule.vjp)
                    throw std::invalid_argument("bound stage has no VJP. Declare inputs, outputs and a vjp callback");
                op.inputs = op.rule.inputs;
                op.outputs = op.rule.outputs;
            }
            auto reads = bind(op.inputs), writes = bind(op.outputs);
            if (writes.empty() || Set(writes.begin(), writes.end()).size() != writes.size())
                throw std::invalid_argument("a custom VJP needs distinct output views");
            written.insert(writes.begin(), writes.end());
            steps.push_back({std::move(op), reads, writes, {}, {}});
            block.insert(block.end(), n, &steps.back());
        }
        return block;
    }
};

struct Checkpoint {
    Block block;
    Saved initial;
    std::map<size_t, Saved> retained;
};

using History = std::vector<std::pair<Step*, Saved>>;
struct Reverse : Schedule {
    StreamGraph graph;
    Saved adj;
    std::map<std::pair<Shape, DType>, Program> copies;
    std::map<std::pair<size_t, Id>, TensorView> tape;
    explicit Reverse(Device& d) : graph(d) {}
    TensorView storage(Id i) {
        auto& v = views[i];
        return graph.temporary(v.shape(), v.dtype());
    }
    void copy(TensorView from, TensorView to) {
        auto key = std::pair(from.shape(), from.dtype());
        if (!copies.contains(key)) {
            std::array x{input("copy", from.shape(), from.dtype())};
            copies.emplace(key, compile(graph.device(), x, x));
        }
        Sequence seq;
        seq.append(copies.at(key), std::array{Argument(from)}, std::array{to});
        graph.stage(seq);
    }
    void save(Saved& map, Id i) {
        if (!map.contains(i)) copy(views[i], map.emplace(i, storage(i)).first->second);
    }
    void restore(const Saved& map) {
        for (auto& [i, t] : map) copy(t, views[i]);
    }

    void derivative(Step& step) {
        if (step.backward) return;
        auto& op = step.op;
        StreamGraph back(graph.device());
        Seeds seeds;
        for (auto i : step.writes) seeds.push_back(adj.contains(i) ? std::optional(adj.at(i)) : std::nullopt);
        Gradients terms(step.reads.size());
        if (op.rule.vjp) {
            Views after;
            for (auto i : step.writes) {
                if (contains(step.reads, i)) step.after.emplace(i, storage(i));
                after.push_back(step.after.contains(i) ? step.after.at(i) : views[i]);
            }
            terms = op.rule.vjp(back, op.inputs, after, seeds);
            if (terms.size() != step.reads.size())
                throw std::invalid_argument("stage VJP must return one gradient per input");
        } else if (seeds.front()) {
            Expressions targets, cot, inputs = op.declarations;
            std::vector<Argument> args(op.inputs.begin(), op.inputs.end());
            Views local;
            for (size_t j = 0; j < inputs.size(); j++)
                if (floating(op.inputs[j])) {
                    targets.push_back(inputs[j]);
                    local.push_back(storage(step.reads[j]));
                    terms[j] = back.input(local.back());
                }
            if (!targets.empty()) {
                std::string prefix = "@seed";
                while (std::ranges::any_of(inputs, [&](auto& x) { return x.name().starts_with(prefix); }))
                    prefix = "@" + prefix;
                for (size_t i = 0; i < seeds.size(); i++) {
                    cot.push_back(input(prefix + std::to_string(i), op.expressions[i].shape()));
                    inputs.push_back(cot.back());
                    args.emplace_back(seeds[i].value());
                }
                auto gradients = vjp(op.expressions, targets, cot);
                auto program = compile(graph.device(), inputs, gradients);
                Sequence seq;
                seq.append(program, args, local);
                back.stage(seq);
            }
        }
        // Accumulate aliases before replacing any seed, including for in-place stages.
        std::map<Id, Expr> contributions;
        Set destinations(step.writes.begin(), step.writes.end());
        for (size_t j = 0; j < terms.size(); j++) {
            auto i = step.reads[j];
            auto& term = terms[j];
            if (!floating(views[i])) {
                if (term) throw std::invalid_argument("discrete stage inputs need None gradients");
                continue;
            }
            if (!term && !op.rule.vjp) continue;
            if (!term || term->shape() != views[i].shape() || term->dtype() != DType::float32)
                throw std::invalid_argument("stage VJP must return a float32 expression matching each float input");
            auto [it, added] = contributions.emplace(i, *term);
            if (!added) it->second = it->second + *term;
            destinations.insert(i);
        }
        if (op.rule.vjp)
            for (auto& [i, x] : contributions) x = back.snapshot(x);
        for (auto i : destinations)
            if (adj.contains(i)) {
                auto dest = adj.at(i);
                auto x = contributions.contains(i) ? contributions.at(i) : full(dest.shape(), 0);
                if (!contains(step.writes, i)) x = back.input(dest) + x;
                back.output(x, dest);
            }
        step.backward = back.compile();
    }
    History record(const Checkpoint& cp) {
        History history;
        Set seen;
        for (auto step : cp.block) {
            auto index = history.size();
            auto& old = history.emplace_back(step, Saved{}).second;
            seen.insert(step->reads.begin(), step->reads.end());
            for (auto i : step->writes)
                if (!seen.insert(i).second) {
                    auto key = std::pair(index, i);
                    if (!tape.contains(key)) tape.emplace(key, storage(i));
                    old.emplace(i, tape.at(key));
                    copy(views[i], tape.at(key));
                }
            if (cp.retained.contains(index))
                restore(cp.retained.at(index));
            else
                graph.stage(step->op.forward);
        }
        return history;
    }
    void reverse(History history) {
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            auto& [step, old] = *it;
            derivative(*step);
            for (auto& [i, t] : step->after) copy(views[i], t);
            for (auto& [i, t] : old)
                if (contains(step->reads, i)) copy(t, views[i]);
            graph.stage(*step->backward);
            for (auto& [i, t] : old)
                if (!contains(step->reads, i)) copy(t, views[i]);
        }
    }
    Sequence run(const StreamGraph& source, const Views& y, const Views& x, const Views& seeds, const Views& grads,
                 std::optional<uint32_t> interval) {
        auto block = expand(source);
        auto outputs = bind(y), wrt = bind(x);
        if (y.empty() || x.empty() || y.size() != seeds.size() || x.size() != grads.size())
            throw std::invalid_argument("supply one cotangent per output and one gradient destination per input");
        auto validate = [&](const Views& vars, const Views& other, bool grad) {
            for (size_t j = 0; j < vars.size(); j++) {
                if (!floating(vars[j]) || !floating(other[j]) || vars[j].shape() != other[j].shape())
                    throw std::invalid_argument("stream VJP bindings must be matching float32 views");
                auto size = views.size(), id = bind(other[j]);
                if (grad && id < size)
                    throw std::invalid_argument("gradient destinations must be distinct from other bindings");
                if (written.contains(id))
                    throw std::invalid_argument("cotangents must not be overwritten by the graph");
            }
        };
        for (Id i = 0; i < views.size(); i++) {
            auto type = views[i].dtype();
            if (type == DType::float16 || type == DType::bfloat16)
                throw std::invalid_argument("stream VJP currently supports float32 and discrete inputs");
            if (floating(views[i])) adj.emplace(i, storage(i));
        }
        validate(y, seeds, false);
        validate(x, grads, true);
        History history;
        std::vector<Checkpoint> checkpoints;
        if (!interval)
            history = record({block, {}, {}});
        else {
            if (!*interval) throw std::invalid_argument("checkpoint_interval must be positive");
            for (size_t start = 0; start < block.size(); start += *interval) {
                auto& cp = checkpoints.emplace_back();
                Set defined;
                for (size_t j = start; j < std::min(block.size(), start + *interval); j++) {
                    auto step = block[j];
                    cp.block.push_back(step);
                    for (auto i : step->reads)
                        if (written.contains(i) && !defined.contains(i)) save(cp.initial, i);
                    defined.insert(step->writes.begin(), step->writes.end());
                    graph.stage(step->op.forward);
                    if (!step->op.rule.replay)
                        for (auto i : step->writes) save(cp.retained[j - start], i);
                }
            }
        }
        Saved final;
        for (auto i : written) save(final, i);
        for (auto& [i, t] : adj) graph.output(full(t.shape(), 0), t);
        for (size_t j = 0; j < outputs.size(); j++) {
            auto t = adj.at(outputs[j]);
            graph.output(graph.input(t) + graph.input(seeds[j]), t);
        }
        if (!interval) reverse(std::move(history));
        for (auto it = checkpoints.rbegin(); it != checkpoints.rend(); ++it) {
            restore(it->initial);
            reverse(record(*it));
        }
        restore(final);
        for (size_t j = 0; j < wrt.size(); j++) copy(adj.at(wrt[j]), grads[j]);
        return graph.compile();
    }
};
}  // namespace

Sequence StreamGraph::compileVJP(Views outputs, Views wrt, Views seeds, Views gradients,
                                 std::optional<uint32_t> interval) const {
    return Reverse(device()).run(*this, outputs, wrt, seeds, gradients, interval);
}

void StreamGraph::fixedPoint(const StreamGraph& body, Views state, Views params, uint32_t iterations,
                             std::optional<uint32_t> adjointIterations) {
    auto n = state.size();
    auto count = adjointIterations.value_or(iterations);
    if (!n || !iterations || !count || impl == body.impl)
        throw std::invalid_argument("fixed_point needs state and positive iteration counts");
    StageRule rule;
    rule.inputs = state;
    rule.outputs = state;
    rule.inputs.insert(rule.inputs.end(), params.begin(), params.end());
    rule.vjp = [body = body.frozen(), n, count](StreamGraph& g, const Views& before, const Views& after,
                                                const Seeds& seeds) {
        Schedule schedule;
        schedule.expand(body);
        auto vars = schedule.bind(before);
        if (!std::ranges::all_of(before, floating) || Set(vars.begin(), vars.end()).size() != vars.size())
            throw std::invalid_argument("fixed-point state and parameters must be distinct float32 tensors");
        if (schedule.written != Set(vars.begin(), vars.begin() + n))
            throw std::invalid_argument("write only the declared state");
        for (auto& step : schedule.steps)
            for (auto i : step.reads)
                if (floating(schedule.views[i]) && !contains(vars, i))
                    throw std::invalid_argument("declare all fixed-point parameters");
        Views state(before.begin(), before.begin() + n), adj, derivatives;
        Expressions original;
        Gradients result;
        for (auto v : before) derivatives.push_back(g.temporary(v.shape()));
        StreamGraph loop(g.device());
        for (size_t i = 0; i < n; i++) {
            original.push_back(g.snapshot(g.input(state[i])));
            adj.push_back(g.temporary(state[i].shape()));
            g.output(g.input(*seeds[i]), adj.back());
            loop.output(loop.input(after[i]), state[i]);
        }
        loop.stage(body.compileVJP(state, before, adj, derivatives));
        for (size_t i = 0; i < n; i++) loop.output(loop.input(*seeds[i]) + loop.input(derivatives[i]), adj[i]);
        g.stage(loop.compile(), count);
        for (size_t i = 0; i < n; i++) {
            g.output(original[i], state[i]);
            result.emplace_back(full(state[i].shape(), 0));
        }
        for (size_t i = n; i < before.size(); i++) result.emplace_back(g.input(derivatives[i]));
        return result;
    };
    StreamGraph loop(device());
    loop.stage(body.compile(), iterations);
    stageWithVJP(loop.compile(), std::move(rule));
}
}  // namespace hotfish::tensor
