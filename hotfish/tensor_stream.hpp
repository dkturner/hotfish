// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/tensor.hpp>
#include <unordered_map>

namespace hotfish::tensor {

inline bool overlaps(BufferRegion a, BufferRegion b) {
    return a.buffer == b.buffer && a.byteOffset < b.byteOffset + b.byteSize &&
           b.byteOffset < a.byteOffset + a.byteSize;
}

// Resolve graph inputs once by node identity, including when user-supplied input names coincide.
class StreamInputIndex {
public:
    explicit StreamInputIndex(std::span<const Expr> declarations);
    std::vector<size_t> used(std::span<const Expr> outputs) const;

private:
    std::unordered_map<const ExprNode*, size_t> indices;
};

} // namespace hotfish::tensor
