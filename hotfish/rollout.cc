// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <cmath>
#include <hotfish/rollout.hpp>
#include <stdexcept>

namespace hotfish::tensor {
namespace {
using Exprs = Rollout::Expressions;
template <class T>
std::vector<T> join(std::vector<T> a, const std::vector<T>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

Exprs auxiliary(const Exprs& inputs, const Exprs& outputs, std::string prefix) {
    while (std::ranges::any_of(inputs, [&](auto& x) { return x.name().starts_with(prefix); })) prefix = "@" + prefix;
    Exprs result;
    for (auto& x : outputs) result.push_back(input(prefix + std::to_string(result.size()), x.shape()));
    return result;
}

struct Batch {
    Device& device;
    Sequence sequence;
    size_t pending = 0;
    void flush() {
        if (pending) {
            sequence.run(device);
            sequence = Sequence();
            pending = 0;
        }
    }
    void append(const Program& program, const Views& inputs, const Views& outputs) {
        sequence.append(program, std::vector<Argument>(inputs.begin(), inputs.end()), outputs);
        if (++pending == 128) flush();
    }
};

Views allocate(StreamGraph& storage, const Exprs& exprs) {
    Views out;
    for (auto& x : exprs) out.push_back(storage.temporary(x.shape()));
    return out;
}

Views args(Views state, const TensorView& action, const Views& parameters) {
    state.push_back(action);
    return join(state, parameters);
}
}  // namespace

Rollout::Rollout(Device& d, Expressions state, Expr action, Expressions next, Expressions observations,
                 Expressions parameters, std::optional<uint32_t> interval)
    : device(d), state(state), observations(observations), parameters(parameters), interval(interval) {
    if (state.empty() || state.size() != next.size()) throw std::invalid_argument("rollout state count mismatch");
    for (size_t i = 0; i < state.size(); i++)
        if (state[i].shape() != next[i].shape()) throw std::invalid_argument("rollout state shape mismatch");
    if (interval && !*interval) throw std::invalid_argument("checkpoint_interval must be positive");
    auto inputs = join(join(state, Expressions{action}), parameters), outputs = join(next, observations);
    for (auto& x : join(inputs, outputs)) {
        if (x.dtype() != DType::float32)
            throw std::invalid_argument("rollout declarations and outputs must use float32");
        if (std::ranges::any_of(x.shape(), isDynamic))
            throw std::invalid_argument("rollout declarations and outputs need shapes known when they are compiled");
    }
    for (auto& x : inputs)
        if (x.isParameter()) throw std::invalid_argument("rollouts use scalar tensor inputs for parameters");
    for (auto& x : join(observations, Expressions{action}))
        if (x.shape().size() >= 8)
            throw std::invalid_argument("rollout actions and observations need room for a leading time axis");
    auto seeds = auxiliary(inputs, outputs, "@seed"), running = auxiliary(join(inputs, seeds), parameters, "@running");
    auto derivatives = vjp(outputs, inputs, seeds);
    for (size_t i = 0; i < running.size(); i++) {
        auto& v = derivatives[state.size() + 1 + i];
        v = v + running[i];
    }
    Expressions zeros;
    for (auto& x : join(join(state, observations), parameters)) zeros.push_back(full(x.shape(), 0));
    step.emplace(compile(d, inputs, outputs));
    reverse.emplace(compile(d, join(join(inputs, seeds), running), derivatives));
    zero.emplace(compile(d, {}, zeros));
}

Rollout::Tape Rollout::forward(Views current, Views actions, Views params, Views finalState, std::vector<Views> out,
                               bool checkpoints) const {
    size_t n = actions.size();
    if (!n || current.size() != state.size() || params.size() != parameters.size() ||
        (!finalState.empty() && finalState.size() != state.size()) || (!out.empty() && out.size() != n))
        throw std::invalid_argument("rollout binding count mismatch");
    Tape tape(device);
    tape.owner = this;
    tape.actions = actions;
    tape.parameters = params;
    tape.interval = std::min(n, interval ? size_t(*interval) : size_t(std::ceil(std::sqrt(n))));
    StreamGraph scratch(device);
    Batch batch{device, {}};
    Views work[] = {allocate(scratch, state), allocate(scratch, state)};
    auto discard = allocate(scratch, observations);
    for (size_t i = 0; i < n; i++) {
        if (checkpoints && i % tape.interval == 0) tape.saved.push_back(current);
        auto next = i + 1 == n && !finalState.empty()                          ? finalState
                    : checkpoints && i + 1 < n && (i + 1) % tape.interval == 0 ? allocate(tape.storage, state)
                                                                               : work[i % 2];
        batch.append(*step, args(current, actions[i], params), join(next, out.empty() ? discard : out[i]));
        current = next;
    }
    batch.flush();
    return tape;
}

void Rollout::backward(const Tape& t, Seeds seeds, std::vector<Seeds> obs, Views initial, Views actions,
                       Views params) const {
    size_t ns = state.size(), no = observations.size(), n = t.actions.size();
    if (t.owner != this || t.saved.empty() || seeds.size() != ns || initial.size() != ns || actions.size() != n ||
        params.size() != parameters.size() || (!obs.empty() && obs.size() != n))
        throw std::invalid_argument("invalid rollout tape or gradient counts");
    for (auto& row : obs)
        if (row.size() != no) throw std::invalid_argument("observation seed count mismatch");
    StreamGraph scratch(device);
    Batch batch{device, {}};
    auto zeros = allocate(scratch, join(join(state, observations), parameters));
    batch.append(*zero, {}, zeros);
    Views current, acc(zeros.begin() + ns + no, zeros.end());
    for (size_t i = 0; i < ns; i++) current.push_back(seeds[i].value_or(zeros[i]));
    auto discard = allocate(scratch, observations);
    Views work[] = {allocate(scratch, join(state, parameters)), allocate(scratch, join(state, parameters))};
    std::vector<Views> block(t.interval);
    for (size_t j = 1; j < t.interval; j++) block[j] = allocate(scratch, state);
    for (size_t k = t.saved.size(); k-- > 0;) {
        auto start = k * t.interval, end = std::min(start + t.interval, n);
        block[0] = t.saved[k];
        for (size_t i = start; i + 1 < end; i++)
            batch.append(*step, args(block[i - start], t.actions[i], t.parameters),
                         join(block[i - start + 1], discard));
        for (size_t i = end; i-- > start;) {
            auto inputs = join(args(block[i - start], t.actions[i], t.parameters), current);
            for (size_t j = 0; j < no; j++)
                inputs.push_back(obs.empty() ? zeros[ns + j] : obs[i][j].value_or(zeros[ns + j]));
            inputs = join(inputs, acc);
            if (!i) {
                current = initial;
                acc = params;
            } else {
                auto& w = work[i % 2];
                current.assign(w.begin(), w.begin() + ns);
                acc.assign(w.begin() + ns, w.end());
            }
            batch.append(*reverse, inputs, args(current, actions[i], acc));
        }
    }
    batch.flush();
}
}  // namespace hotfish::tensor
