// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include "tensor_stream.hpp"

#include <algorithm>
#include <map>
#include <queue>
#include <ranges>
#include <set>
#include <stdexcept>

namespace hotfish::tensor {
namespace {

// A chunk keeps its identity when its physical slot is reused.
struct ChunkId {
    size_t stream, version;
};

struct ChunkField {
    ChunkId chunk;
    bool count;
};

struct Operation {
    std::vector<Expr> values;
    std::variant<TensorView, ChunkId, std::shared_ptr<Sequence>> destination;
    uint32_t repetitions = 1;
};

struct Stage {
    std::vector<Expr> outputs;
    std::vector<size_t> inputs;
    std::optional<Program> program;
};

struct Schedule {
    std::vector<size_t> order;
    std::vector<std::set<size_t>> successors;
};

struct Stream {
    Expr layout;
    uint32_t slots;
    std::vector<size_t> producers;
    size_t reads = 0;
};

// Keep paired graph tables consistent if an allocation throws.
template<class T>
void reserveMore(std::vector<T>& table, size_t extra) {
    const auto size = table.size();
    if (extra > table.max_size() - size)
        throw std::length_error("too many tensor stream graph entries");
    if (size + extra > table.capacity())
        table.reserve(std::max(size + extra, size + std::min(size, table.max_size() - size)));
}

// Preserve declaration order for operations accessing overlapping ranges of user buffers.
// A covering write supersedes the earlier accesses after their dependencies are recorded.
struct Access {
    BufferRegion region;
    size_t operation;
};

struct AccessHistory {
    std::vector<Access> reads, writes;

    void record(BufferRegion region, size_t operation, bool write, auto&& dependency) {
        const auto depend = [&](const Access& prior) {
            if (prior.operation != operation && overlaps(prior.region, region))
                dependency(prior.operation, operation);
        };
        for (const auto& previous : writes) depend(previous);
        if (write) {
            for (const auto& previous : reads) depend(previous);
            const auto covered = [&](const Access& prior) {
                return region.byteOffset <= prior.region.byteOffset &&
                       region.byteOffset + region.byteSize >= prior.region.byteOffset + prior.region.byteSize;
            };
            std::erase_if(writes, covered);
            std::erase_if(reads, covered);
            writes.push_back({region, operation});
        } else {
            reads.push_back({region, operation});
        }
    }
};

} // namespace

struct StreamGraph::Impl {
    Device& device;
    std::map<size_t, StageRule> rules;
    std::vector<Stream> streams;
    std::vector<Expr> declarations;
    std::vector<std::variant<TensorView, ChunkField>> sources;
    std::vector<Operation> operations;
    std::vector<std::shared_ptr<Tensor>> snapshots;
    std::set<std::weak_ptr<ResourceGroupStorage>, std::owner_less<>> bufferGroups;

    explicit Impl(Device& device) : device(device) {}

    void bindView(const TensorView& view) {
        view.requireFrame(nullptr);
        auto* buffer = dynamic_cast<IBuffer*>(view.region().buffer);
        if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage))
            throw std::invalid_argument("tensor stream views require storage buffers");
        auto group = buffer->activeGroup();
        if (group->device->publicDevice() != &device)
            throw std::invalid_argument("tensor stream views must belong to the graph device");
        bufferGroups.insert(group);
    }

    Schedule schedule(const std::vector<Stage>& stages) const {
        std::vector<std::set<size_t>> next(operations.size());
        std::vector<size_t> pending(operations.size());
        auto dependency = [&](size_t before, size_t after) {
            if (next[before].insert(after).second) ++pending[after];
        };
        for (const auto& stream : streams) {
            if (stream.producers.size() != stream.reads)
                throw std::invalid_argument("tensor stream needs matching reads and writes in each graph execution");
            for (size_t i = 1; i < stream.producers.size(); ++i)
                dependency(stream.producers[i - 1], stream.producers[i]);
        }
        // A bound stage may modify persistent storage or private scratch. Order the
        // operations in each interval against its two endpoints, including FIFO users.
        std::optional<size_t> boundary;
        for (size_t i = 0; i < operations.size(); ++i) {
            if (boundary) dependency(*boundary, i);
            if (std::holds_alternative<std::shared_ptr<Sequence>>(operations[i].destination)) {
                for (size_t j = boundary ? *boundary + 1 : 0; j < i; ++j) dependency(j, i);
                boundary = i;
            }
        }
        std::map<Buffer*, AccessHistory> external;
        for (size_t i = 0; i < operations.size(); ++i) {
            for (const auto input : stages[i].inputs) {
                if (const auto* view = std::get_if<TensorView>(&sources[input])) {
                    const auto region = view->region();
                    external[region.buffer].record(region, i, false, dependency);
                } else {
                    const auto chunk = std::get<ChunkField>(sources[input]).chunk;
                    const auto& stream = streams[chunk.stream];
                    dependency(stream.producers[chunk.version], i);
                    // Wait for every fan-out consumer before overwriting this slot. A producer
                    // that itself consumes the previous occupant stages its overlapping output.
                    if (stream.producers.size() - chunk.version > stream.slots) {
                        const auto overwrite = stream.producers[chunk.version + stream.slots];
                        if (overwrite != i) dependency(i, overwrite);
                    }
                }
            }
            if (const auto* target = std::get_if<TensorView>(&operations[i].destination)) {
                const auto region = target->region();
                external[region.buffer].record(region, i, true, dependency);
            }
        }
        std::priority_queue<size_t, std::vector<size_t>, std::greater<>> ready;
        for (size_t i = 0; i < pending.size(); ++i)
            if (!pending[i]) ready.push(i);
        std::vector<size_t> order;
        while (!ready.empty()) {
            const auto i = ready.top();
            ready.pop();
            order.push_back(i);
            for (const auto after : next[i])
                if (--pending[after] == 0) ready.push(after);
        }
        if (order.size() != operations.size())
            throw std::invalid_argument("tensor stream graph has a dependency cycle: check FIFO dependencies and slot capacity");
        return {std::move(order), std::move(next)};
    }

    Program compileStage(const Stage& stage) const {
        std::vector<Expr> used;
        for (auto input : stage.inputs) used.push_back(declarations[input]);
        return tensor::compile(device, used, stage.outputs);
    }

    void fuse(const Schedule& schedule, const StreamInputIndex& index, std::vector<Stage>& stages) const {
        const auto count = stages.size();
        const auto shared = count + 1;
        std::vector<size_t> consumer(count, count), position(count), sink(count);
        for (size_t pos = 0; pos < count; ++pos) {
            const auto i = schedule.order[pos];
            position[i] = pos;
            sink[i] = i;
            for (auto input : stages[i].inputs) {
                if (const auto* field = std::get_if<ChunkField>(&sources[input])) {
                    auto& reader = consumer[streams[field->chunk.stream].producers[field->chunk.version]];
                    if (reader == count) reader = i;
                    else if (reader != i) reader = shared;
                }
            }
        }

        // Move a producer to the final consumer only if all earlier dependent operations
        // move with it. This includes writes to an input view and reuse of a FIFO slot.
        std::vector<std::vector<size_t>> members(count);
        for (auto i : schedule.order | std::views::reverse) {
            if (consumer[i] >= count) continue;
            const auto target = sink[consumer[i]];
            // Keep arbitrarily long FIFO chains from becoming one recursively lowered expression.
            constexpr size_t maxStagesPerProgram = 128;
            if (members[target].size() + 1 >= maxStagesPerProgram) continue;
            if (std::ranges::any_of(schedule.successors[i], [&](size_t after) {
                    return position[after] < position[target] && sink[after] != target;
                })) continue;
            sink[i] = target;
            members[target].push_back(i);
        }
        for (auto i : schedule.order) {
            if (members[i].empty()) continue;
            Stage fused;
            fused.outputs = index.substitute(stages[i].outputs, [&](size_t input) -> std::optional<Expr> {
                const auto* field = std::get_if<ChunkField>(&sources[input]);
                if (!field) return {};
                const auto source = streams[field->chunk.stream].producers[field->chunk.version];
                if (sink[source] != i) return {};
                return operations[source].values[field->count ? 1 : 0];
            });
            fused.inputs = index.used(fused.outputs);
            try {
                fused.program = compileStage(fused);
            } catch (const TensorStageLimit&) {
                continue; // Keep this group's original reads, writes and slots.
            }
            stages[i] = std::move(fused);
            for (auto member : members[i]) stages[member].outputs.clear();
        }
    }
};

StreamGraph::StreamGraph(Device& device) : impl(std::make_shared<Impl>(device)) {}

Expr StreamGraph::input(const TensorView& view) {
    impl->bindView(view);
    auto declaration = tensor::input("input" + std::to_string(impl->declarations.size()), view.shape(), view.dtype());
    reserveMore(impl->declarations, 1);
    impl->sources.emplace_back(view);
    impl->declarations.push_back(declaration);
    return declaration;
}

Expr StreamGraph::snapshot(const Expr& value) {
    auto storage = std::make_shared<Tensor>(impl->device, value.shape(), BufferUsage{}, value.dtype());
    impl->snapshots.push_back(storage);
    output(value, storage->view());
    return input(storage->view());
}

StreamGraph StreamGraph::frozen() const {
    StreamGraph copy(*this);
    copy.impl = std::make_shared<Impl>(*impl);
    return copy;
}

Device& StreamGraph::device() const { return impl->device; }

TensorView StreamGraph::temporary(Shape shape, DType dtype) {
    auto tensor = std::make_shared<Tensor>(device(), std::move(shape), BufferUsage{}, dtype);
    impl->snapshots.push_back(tensor);
    return tensor->view();
}

void StreamGraph::stageWithVJP(const Sequence& body, StageRule rule, uint32_t repetitions) {
    if (!repetitions) return;
    stage(body, repetitions);
    impl->rules.emplace(impl->operations.size()-1, std::move(rule));
}

void StreamGraph::stage(const Sequence& body, uint32_t repetitions) {
    if (!repetitions) return;
    auto bound = std::make_shared<Sequence>();
    bound->extend(body, 1, impl->device);
    impl->operations.push_back({{}, std::move(bound), repetitions});
}

TensorStream StreamGraph::stream(Shape shape, uint32_t slots, DType dtype) {
    if (!slots || shape.empty() || std::ranges::any_of(shape, isDynamic))
        throw std::invalid_argument("tensor stream needs positive slot capacity and a fixed non-scalar chunk shape");
    auto layout = tensor::input("items", std::move(shape), dtype);
    const auto index = impl->streams.size();
    impl->streams.push_back({std::move(layout), slots});
    return TensorStream(impl, index);
}

void StreamGraph::output(const Expr& value, const TensorView& target) {
    if (target.shape() != value.shape() || target.dtype() != value.dtype() || !target.isPacked())
        throw std::invalid_argument("tensor stream graph output needs a packed view of the expression shape and dtype");
    impl->bindView(target);
    impl->operations.push_back({{value}, target});
}

TensorStream::TensorStream(std::shared_ptr<StreamGraph::Impl> graph, size_t index)
    : graph(std::move(graph)), index(index) {}

void TensorStream::write(const Expr& items, const std::optional<Expr>& count) {
    auto& stream = graph->streams[index];
    if (items.shape() != stream.layout.shape() || items.dtype() != stream.layout.dtype())
        throw std::invalid_argument("tensor stream write must match the chunk shape and dtype");
    if (count && (!count->shape().empty() || count->dtype() != DType::uint32))
        throw std::invalid_argument("tensor stream count must be a scalar uint32 expression");
    const Expr height = full({}, items.shape().front(), DType::uint32);
    const auto id = graph->operations.size();
    reserveMore(stream.producers, 1);
    graph->operations.push_back({{items, count ? minimum(*count, height) : height}, ChunkId{index, stream.producers.size()}});
    stream.producers.push_back(id);
}

StreamChunk TensorStream::read() {
    auto& stream = graph->streams[index];
    const ChunkId chunk{index, stream.reads};
    const auto name = "stream" + std::to_string(index) + "_chunk" + std::to_string(chunk.version);
    StreamChunk result{tensor::input(name, stream.layout.shape(), stream.layout.dtype()),
                       tensor::input(name + "_count", {}, DType::uint32)};
    reserveMore(graph->declarations, 2);
    reserveMore(graph->sources, 2);
    graph->declarations.insert(graph->declarations.end(), {result, result.count});
    graph->sources.emplace_back(ChunkField{chunk, false});
    graph->sources.emplace_back(ChunkField{chunk, true});
    ++stream.reads;
    return result;
}

Sequence StreamGraph::compile() const { return compileImpl(nullptr); }

std::vector<StreamStep> StreamGraph::linearize() const {
    if (!impl->streams.empty())
        throw std::invalid_argument("stream VJP does not support FIFO streams");
    std::vector<StreamStep> steps;
    compileImpl(&steps);
    // A reverse sequence may outlive this graph, including nested solver graphs.
    if (!steps.empty())
        for (const auto& snapshot : impl->snapshots) steps.front().forward.retainTensor(snapshot);
    return steps;
}

Sequence StreamGraph::compileImpl(std::vector<StreamStep>* steps) const {
    // TensorViews borrow their buffers. Keep the resources live while resolving and binding them.
    std::vector<std::shared_ptr<ResourceGroupStorage>> retained;
    for (const auto& weak : impl->bufferGroups) {
        auto group = weak.lock();
        if (!group || group->closed) throw std::logic_error("a tensor stream graph buffer has been released");
        retained.push_back(std::move(group));
    }
    const StreamInputIndex declarations(impl->declarations);
    std::vector<Stage> stages;
    for (const auto& operation : impl->operations)
        stages.push_back({operation.values, declarations.used(operation.values)});
    const auto schedule = impl->schedule(stages);

    // Fixed-size consumers read only the payload. Leave the scalar count and its dispatch
    // out of the program unless a graph expression actually references that chunk's count.
    std::vector<bool> needsCount(impl->operations.size());
    for (auto i : schedule.order | std::views::reverse) {
        if (stages[i].outputs.size() == 2 && !needsCount[i]) {
            stages[i].outputs.pop_back();
            stages[i].inputs = declarations.used(stages[i].outputs);
        }
        for (auto input : stages[i].inputs)
            if (const auto* field = std::get_if<ChunkField>(&impl->sources[input]); field && field->count)
                needsCount[impl->streams[field->chunk.stream].producers[field->chunk.version]] = true;
    }
    impl->fuse(schedule, declarations, stages);

    Sequence result;
    for (const auto& snapshot : impl->snapshots) result.retainTensor(snapshot);
    auto allocate = [&](const Shape& shape, DType dtype) {
        auto tensor = std::make_shared<Tensor>(impl->device, shape, BufferUsage{}, dtype);
        auto view = tensor->view();
        result.retainTensor(std::move(tensor));
        return view;
    };
    struct Slot { TensorView items; std::optional<TensorView> count; };
    std::map<std::pair<size_t, size_t>, Slot> storage;
    auto slot = [&](ChunkId chunk) -> Slot& {
        const auto& stream = impl->streams[chunk.stream];
        const auto key = std::pair(chunk.stream, chunk.version % stream.slots);
        auto found = storage.find(key);
        if (found == storage.end())
            found = storage.emplace(key, Slot{allocate(stream.layout.shape(), stream.layout.dtype()), {}}).first;
        return found->second;
    };

    // Stage only outputs that alias inputs in this operation. Scratch and its identity copy
    // program are reusable across the whole sequence for each shape and dtype.
    struct Copy { std::shared_ptr<Tensor> scratch; Program program; };
    std::map<std::pair<Shape, DType>, Copy> copies;
    for (auto i : schedule.order) {
        auto& stage = stages[i];
        const auto& operation = impl->operations[i];
        auto* step = steps ? &steps->emplace_back() : nullptr;
        auto& sequence = step ? step->forward : result;
        if (const auto* body = std::get_if<std::shared_ptr<Sequence>>(&operation.destination)) {
            if (step) {
                step->repetitions = operation.repetitions;
                if (auto rule = impl->rules.find(i); rule != impl->rules.end()) step->rule = rule->second;
            }
            sequence.extend(**body, step ? 1 : operation.repetitions, impl->device);
            continue;
        }
        if (stage.outputs.empty()) continue;
        std::vector<Argument> bindings;
        for (auto input : stage.inputs) {
            const auto& source = impl->sources[input];
            if (const auto* view = std::get_if<TensorView>(&source)) {
                bindings.emplace_back(*view);
            } else {
                const auto& field = std::get<ChunkField>(source);
                const auto& physical = slot(field.chunk);
                bindings.emplace_back(field.count ? *physical.count : physical.items);
            }
        }
        std::vector<TensorView> targets;
        if (const auto* target = std::get_if<TensorView>(&operation.destination)) {
            targets.push_back(*target);
        } else {
            auto& physical = slot(std::get<ChunkId>(operation.destination));
            targets.push_back(physical.items);
            if (stage.outputs.size() == 2) {
                if (!physical.count) physical.count = allocate({}, DType::uint32);
                targets.push_back(*physical.count);
            }
        }
        std::vector<std::pair<const Copy*, TensorView>> deferredCopies;
        if (step) {
            step->expressions = stage.outputs;
            step->outputs = targets;
            for (auto input : stage.inputs) {
                step->declarations.push_back(impl->declarations[input]);
                step->inputs.push_back(std::get<TensorView>(impl->sources[input]));
            }
        }
        for (auto& target : targets) {
            const auto alias = [&](const Argument& input) { return overlaps(target.region(), std::get<TensorView>(input).region()); };
            if (!std::ranges::any_of(bindings, alias)) continue;
            const auto key = std::pair(target.shape(), target.dtype());
            auto found = copies.find(key);
            if (found == copies.end()) {
                const std::array identity{tensor::input("copy", target.shape(), target.dtype())};
                auto scratch = std::make_shared<Tensor>(impl->device, target.shape(), BufferUsage{}, target.dtype());
                found = copies.emplace(key, Copy{scratch, tensor::compile(impl->device, identity, identity)}).first;
                if (!step) result.retainTensor(scratch);
            }
            deferredCopies.emplace_back(&found->second, target);
            if (step) sequence.retainTensor(found->second.scratch);
            target = found->second.scratch->view();
        }
        if (!stage.program) stage.program = impl->compileStage(stage);
        sequence.append(*stage.program, bindings, targets);
        for (const auto& [copy, target] : deferredCopies)
            sequence.append(copy->program, std::array<Argument, 1>{copy->scratch->view()}, std::array{target});
    }
    return result;
}

} // namespace hotfish::tensor
