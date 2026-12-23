// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include "tensor_stream.hpp"

#include <algorithm>
#include <map>
#include <queue>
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
    std::variant<TensorView, ChunkId> destination;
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
    std::vector<Stream> streams;
    std::vector<Expr> declarations;
    std::vector<std::variant<TensorView, ChunkField>> sources;
    std::vector<Operation> operations;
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

    std::vector<size_t> schedule(const std::vector<std::vector<size_t>>& inputs) const {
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
        std::map<Buffer*, AccessHistory> external;
        for (size_t i = 0; i < operations.size(); ++i) {
            for (const auto input : inputs[i]) {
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
        return order;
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

Sequence StreamGraph::compile() const {
    // TensorViews borrow their buffers. Keep the resources live while resolving and binding them.
    std::vector<std::shared_ptr<ResourceGroupStorage>> retained;
    for (const auto& weak : impl->bufferGroups) {
        auto group = weak.lock();
        if (!group || group->closed) throw std::logic_error("a tensor stream graph buffer has been released");
        retained.push_back(std::move(group));
    }
    const StreamInputIndex declarations(impl->declarations);
    std::vector<std::vector<size_t>> inputs;
    for (const auto& operation : impl->operations)
        inputs.push_back(declarations.used(operation.values));
    const auto order = impl->schedule(inputs);

    // Fixed-size consumers read only the payload. Leave the scalar count and its dispatch
    // out of the program unless a graph expression actually references that chunk's count.
    std::vector<bool> needsCount(impl->operations.size());
    for (const auto& used : inputs)
        for (const auto input : used)
            if (const auto* field = std::get_if<ChunkField>(&impl->sources[input]); field && field->count)
                needsCount[impl->streams[field->chunk.stream].producers[field->chunk.version]] = true;

    Sequence result;
    auto allocate = [&](const Shape& shape, DType dtype) {
        auto tensor = std::make_shared<Tensor>(impl->device, shape, BufferUsage{}, dtype);
        auto view = tensor->view();
        result.retainTensor(std::move(tensor));
        return view;
    };
    struct Slot { TensorView items; std::optional<TensorView> count; };
    std::vector<std::vector<Slot>> storage(impl->streams.size());
    for (size_t i = 0; i < storage.size(); ++i) {
        const auto& stream = impl->streams[i];
        const auto slots = std::min<size_t>(stream.slots, stream.producers.size());
        for (size_t j = 0; j < slots; ++j)
            storage[i].push_back({allocate(stream.layout.shape(), stream.layout.dtype()), std::nullopt});
        for (size_t version = 0; version < stream.producers.size(); ++version) {
            auto& count = storage[i][version % slots].count;
            if (needsCount[stream.producers[version]] && !count) count = allocate({}, DType::uint32);
        }
    }
    auto slot = [&](ChunkId chunk) -> const Slot& {
        return storage[chunk.stream][chunk.version % storage[chunk.stream].size()];
    };

    // Stage only outputs that alias inputs in this operation. Scratch and its identity copy
    // program are reusable across the whole sequence for each shape and dtype.
    struct Copy { TensorView scratch; Program program; };
    std::map<std::pair<Shape, DType>, Copy> copies;
    for (auto i : order) {
        const auto& operation = impl->operations[i];
        std::span<const Expr> outputs = operation.values;
        if (outputs.size() == 2 && !needsCount[i]) {
            outputs = outputs.first(1);
            inputs[i] = declarations.used(outputs);
        }
        std::vector<Expr> used;
        std::vector<Argument> bindings;
        for (auto input : inputs[i]) {
            used.push_back(impl->declarations[input]);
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
            const auto& physical = slot(std::get<ChunkId>(operation.destination));
            targets.push_back(physical.items);
            if (needsCount[i]) targets.push_back(*physical.count);
        }
        std::vector<std::pair<const Copy*, TensorView>> deferredCopies;
        for (auto& target : targets) {
            const auto alias = [&](const Argument& input) { return overlaps(target.region(), std::get<TensorView>(input).region()); };
            if (!std::ranges::any_of(bindings, alias)) continue;
            const auto key = std::pair(target.shape(), target.dtype());
            auto found = copies.find(key);
            if (found == copies.end()) {
                const std::array identity{tensor::input("copy", target.shape(), target.dtype())};
                found = copies.emplace(key, Copy{allocate(target.shape(), target.dtype()),
                                                 tensor::compile(impl->device, identity, identity)}).first;
            }
            deferredCopies.emplace_back(&found->second, target);
            target = found->second.scratch;
        }
        auto program = tensor::compile(impl->device, used, outputs);
        result.append(program, bindings, targets);
        for (const auto& [copy, target] : deferredCopies)
            result.append(copy->program, std::array<Argument, 1>{copy->scratch}, std::array{target});
    }
    return result;
}

} // namespace hotfish::tensor
