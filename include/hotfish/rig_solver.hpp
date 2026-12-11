// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Evaluate skin constraints on the GPU with tensor programs.
///
/// This header joins the scene graph and tensor components: it compiles the constraint evaluation of
/// kinematics.hpp, instantiated with tensor expressions, into GPU programs. Neither component depends on it.

#ifndef INC_HOTFISH_RIG_SOLVER_HPP
#define INC_HOTFISH_RIG_SOLVER_HPP

#include <memory>
#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>

namespace hotfish::scene {

/// Adjusts batches of skin poses by the skin's constraints on the GPU, as Skin::applyConstraints does on
/// the CPU. Each batch entry is solved by one GPU invocation. Inverse kinematics iterates until every
/// entry's goals are reached or stop moving, testing on the GPU, so recording never waits on the host.
class GpuRigSolver {
public:
    /// Compile the skin's constraints for batches of `batch` poses. A solve takes at most `maxIterations`
    /// iterations, or fewer if its constraint allows fewer. Each pass of the loop runs two iterations, and
    /// every pass is recorded even after the solves finish, so a lower limit records less work.
    /// The solver keeps its own copy of the skin's joints and constraints.
    HOTFISH_PUBLIC GpuRigSolver(ResourceGroup& resources, const Skin& skin, uint32_t batch = 1,
                                uint32_t maxIterations = 32);
    HOTFISH_PUBLIC ~GpuRigSolver();
    GpuRigSolver(const GpuRigSolver&) = delete;
    GpuRigSolver& operator=(const GpuRigSolver&) = delete;

    /// Number of poses in a batch.
    HOTFISH_PUBLIC uint32_t batch() const;
    /// Number of solving loops, which run one after another.
    HOTFISH_PUBLIC uint32_t loops() const;

    /// Record the evaluation in this frame. Poses are packed float32 tensors of shape (batch, joints, 10),
    /// laid out as Rig::poseView, or (joints, 10) for a batch of one. The output may not overlap the input.
    HOTFISH_PUBLIC void record(DrawContext& frame, const tensor::TensorView& input,
                               const tensor::TensorView& output) const;
    /// Evaluate and wait for the result.
    HOTFISH_PUBLIC void run(Device& device, const tensor::TensorView& input, const tensor::TensorView& output) const;
    /// Upload the rig's CPU pose, adjust it on the GPU, and record skinning from the result, in place of
    /// Rig::record. The rig's CPU pose is unchanged. Requires a batch of one and a rig of the solver's skin.
    HOTFISH_PUBLIC void record(DrawContext& frame, Rig& rig) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace hotfish::scene

#endif
