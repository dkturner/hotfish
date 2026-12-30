// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <hotfish/tensor.hpp>

namespace hotfish::tensor {
/// Repeated functional step with one action view per timestep. Keep all input
/// buffers alive and unchanged until the last backward call on the returned tape.
class Rollout {
public:
    using Expressions = std::vector<Expr>;
    struct Tape {
    private:
        friend class Rollout;
        explicit Tape(Device& device) : storage(device) {}
        StreamGraph storage;
        const Rollout* owner = nullptr;
        Views actions, parameters;
        std::vector<Views> saved;
        size_t interval = 0;
    };
    HOTFISH_PUBLIC Rollout(Device&, Expressions state, Expr action, Expressions next, Expressions observations = {},
                           Expressions parameters = {}, std::optional<uint32_t> checkpointInterval = {});
    /// Optional output rows are time-major, one view per observation per step.
    HOTFISH_PUBLIC Tape forward(Views initial, Views actions, Views parameters, Views finalState,
                                std::vector<Views> observations, bool checkpoints = true) const;
    /// Seed final state and observations, returning gradients in the input buffers supplied here.
    HOTFISH_PUBLIC void backward(const Tape&, Seeds finalSeeds, std::vector<Seeds> observationSeeds,
                                 Views initialGradients, Views actionGradients, Views parameterGradients) const;

private:
    Device& device;
    Expressions state, observations, parameters;
    std::optional<uint32_t> interval;
    std::optional<Program> step, reverse, zero;
};
}  // namespace hotfish::tensor
