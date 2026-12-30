// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <hotfish/tensor.hpp>
#include <stdexcept>
#include <unordered_map>

namespace hotfish::tensor {

inline bool overlaps(BufferRegion a, BufferRegion b) {
    return a.buffer == b.buffer && a.byteOffset < b.byteOffset + b.byteSize && b.byteOffset < a.byteOffset + a.byteSize;
}

// Resolve graph inputs once by node identity, including when user-supplied input names coincide.
class StreamInputIndex {
public:
    explicit StreamInputIndex(std::span<const Expr> declarations);
    std::vector<size_t> used(std::span<const Expr> outputs) const;
    std::vector<Expr> substitute(std::span<const Expr> outputs,
                                 const std::function<std::optional<Expr>(size_t)>& producer) const;

private:
    std::unordered_map<const ExprNode*, size_t> indices;
};

// Scalar subgraphs are lowered either over tensor lanes (including VJPs) or
// inline in a fused gather/reduce kernel. Inputs are matched by node identity.
struct ElementEmitter {
    static std::string emit(std::span<const Expr> inputs, std::span<const std::string> sources,
                            std::span<const Expr> outputs, std::span<const std::string> destinations);
    static std::string helpers();
    static std::vector<Expr> optimize(std::span<const Expr>);
};

// A fused stage can exceed the device limits even when its separate stages fit.
struct TensorStageLimit : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

}  // namespace hotfish::tensor
