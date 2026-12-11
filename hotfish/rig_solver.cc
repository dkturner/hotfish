// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/rig_solver.hpp>
#include <hotfish/kinematics.hpp>

#include <algorithm>

namespace hotfish::scene {

using tensor::Expr;

namespace {

Skin constraintsOf(const Skin& skin) {
    Skin copy;
    copy.joints = skin.joints;
    copy.constraints = skin.constraints;
    return copy;
}

} // namespace

// The state between programs holds each batch entry in a row: ten values per joint, as JointPose, then
// the iterations each solve has left.
struct GpuRigSolver::Impl {
    using Pose = std::vector<kinematics::LocalPose<Expr>>;

    Skin skin;
    kinematics::Plan plan;
    uint32_t entries, joints, solves = 0;
    std::vector<int64_t> counter;  // Index of each constraint's iteration counter among the solves, or -1.
    std::vector<float> iterations; // Each solve's iteration limit, by counter.
    std::optional<tensor::Program> first, last;
    tensor::Sequence loops;
    std::optional<tensor::Tensor> stateA, stateB, flag, solved;
    const tensor::Tensor* finalState = nullptr;

    Impl(ResourceGroup& resources, const Skin& source, uint32_t batch, uint32_t maxIterations)
        : skin(constraintsOf(source)), plan(skin), entries(batch), joints(uint32_t(skin.joints.size())),
          counter(skin.constraints.size(), -1) {
        if (batch == 0 || joints == 0)
            throw std::invalid_argument("a rig solver needs joints and a batch of at least one pose");
        for (const auto& step : plan.steps()) {
            if (!step.solve)
                continue;
            counter[step.constraint] = solves++;
            const auto limit = std::get<Skin::InverseKinematics>(skin.constraints[step.constraint]).iterations;
            iterations.push_back(float(std::min(limit, maxIterations)));
        }
        const uint32_t width = 10 * joints + solves, phases = plan.phases();
        if (batch == 1)
            solved.emplace(resources, tensor::Shape{joints, 10});

        // The first program applies the copies that precede every solve, and sets the iteration counters.
        const auto pose = tensor::input("pose", {entries, 10 * joints});
        {
            auto evaluator = evaluate(pose, false);
            apply(evaluator, 0);
            std::vector<Expr> counters;
            if (phases)
                for (const auto limit : iterations)
                    counters.push_back(tensor::full({entries}, limit));
            first.emplace(compile(resources, pose, write(evaluator.pose(), counters)));
        }
        if (!phases)
            return;

        stateA.emplace(resources, tensor::Shape{entries, width});
        stateB.emplace(resources, tensor::Shape{entries, width});
        flag.emplace(resources, tensor::Shape{1});
        const auto state = tensor::input("state", {entries, width});
        const tensor::Tensor* current = &*stateA;
        const tensor::Tensor* other = &*stateB;
        auto append = [](tensor::Sequence& sequence, const tensor::Program& program, const tensor::Tensor& input,
                         const tensor::Tensor& output) {
            sequence.append(program, std::array<tensor::Argument, 1>{input.view()}, std::array{output.view()});
        };
        for (uint32_t phase = 1; phase <= phases; ++phase) {
            // One iteration of each solve in the loop, and a test for whether any has iterations left.
            std::vector<Expr> counters;
            auto evaluator = evaluate(state, true, &counters);
            Expr remaining = tensor::full({entries}, 0);
            float limit = 0;
            for (const auto& step : plan.steps()) {
                if (!step.solve || step.phase != phase)
                    continue;
                auto& count = counters[counter[step.constraint]];
                count = evaluator.iterate(step.constraint, count);
                remaining = tensor::maximum(remaining, tensor::select(state, 1, 10 * joints + counter[step.constraint]));
                limit = std::max(limit, iterations[counter[step.constraint]]);
            }
            const auto iterate = compile(resources, state, write(evaluator.pose(), counters));
            const auto check = compile(resources, state,
                                       tensor::reshape(tensor::greater(tensor::amax(remaining, 0), 0.f), {1}));
            append(loops, check, *current, *flag);
            if (limit > 0) {
                tensor::Sequence body;
                append(body, iterate, *current, *other);
                append(body, iterate, *other, *current);
                append(body, check, *current, *flag);
                loops.appendWhile(flag->view(), body, uint32_t(std::ceil(limit / 2)));
            }
            // Then the copies that follow this loop's solves.
            auto copies = evaluate(state, true, &counters);
            apply(copies, phase);
            if (phase < phases) {
                append(loops, compile(resources, state, write(copies.pose(), counters)), *current, *other);
                std::swap(current, other);
            } else {
                last.emplace(compile(resources, state, write(copies.pose(), {})));
            }
        }
        finalState = current;
    }

    // An evaluator of the poses in a (batch, width) tensor, and the iteration counters if it has them.
    kinematics::Evaluator<Expr> evaluate(const Expr& state, bool hasCounters, std::vector<Expr>* counters = nullptr) const {
        auto at = [&](uint32_t column) { return tensor::select(state, 1, column); };
        Pose pose;
        for (uint32_t j = 0; j < joints; ++j) {
            const auto c = 10 * j;
            pose.push_back({{at(c), at(c + 1), at(c + 2)}, {at(c + 3), at(c + 4), at(c + 5), at(c + 6)},
                            {at(c + 7), at(c + 8), at(c + 9)}});
        }
        if (hasCounters && counters) {
            counters->clear();
            for (uint32_t s = 0; s < solves; ++s)
                counters->push_back(at(10 * joints + s));
        }
        return kinematics::Evaluator<Expr>(plan, std::move(pose));
    }

    void apply(kinematics::Evaluator<Expr>& evaluator, uint32_t segment) const {
        for (const auto& step : plan.steps())
            if (!step.solve && step.phase == segment)
                evaluator.apply(step.constraint);
    }

    // Stack poses and counters into rows of a (batch, width) tensor, one GPU invocation per row.
    Expr write(const Pose& pose, const std::vector<Expr>& counters) const {
        std::vector<Expr> columns;
        for (const auto& joint : pose)
            for (const auto& value : {joint.translation.x, joint.translation.y, joint.translation.z,
                                      joint.rotation.x, joint.rotation.y, joint.rotation.z, joint.rotation.w,
                                      joint.scale.x, joint.scale.y, joint.scale.z})
                columns.push_back(value);
        columns.insert(columns.end(), counters.begin(), counters.end());
        for (auto& column : columns)
            if (column.shape() != tensor::Shape{entries})
                column = column + tensor::full({entries}, 0);
        return tensor::stack(columns);
    }

    static tensor::Program compile(ResourceGroup& resources, const Expr& input, const Expr& output) {
        return tensor::compile(resources, std::array{input}, std::array{output});
    }

    // A pose tensor as the programs read it: (batch, joints * 10).
    tensor::TensorView rows(const tensor::TensorView& view, const DrawContext* frame) const {
        view.requireFrame(frame);
        const bool shaped = view.shape() == tensor::Shape{entries, joints, 10} ||
                            (entries == 1 && view.shape() == tensor::Shape{joints, 10});
        if (view.dtype() != DType::float32 || !view.isPacked() || !shaped)
            throw std::invalid_argument("rig solver poses must be packed float32 tensors of shape (batch, joints, 10)");
        return tensor::TensorView(view.region(), {entries, 10 * joints});
    }

    static void requireSeparate(const tensor::TensorView& input, const tensor::TensorView& output) {
        const auto a = input.region(), b = output.region();
        if (a.buffer == b.buffer && a.byteOffset < b.byteOffset + b.byteSize && b.byteOffset < a.byteOffset + a.byteSize)
            throw std::invalid_argument("rig solver output overlaps its input");
    }
};

GpuRigSolver::GpuRigSolver(ResourceGroup& resources, const Skin& skin, uint32_t batch, uint32_t maxIterations)
    : impl(std::make_unique<Impl>(resources, skin, batch, maxIterations)) {}

GpuRigSolver::~GpuRigSolver() = default;

uint32_t GpuRigSolver::batch() const { return impl->entries; }

uint32_t GpuRigSolver::loops() const { return impl->plan.phases(); }

void GpuRigSolver::record(DrawContext& frame, const tensor::TensorView& input, const tensor::TensorView& output) const {
    Impl::requireSeparate(input, output);
    const auto in = impl->rows(input, &frame), out = impl->rows(output, &frame);
    const std::array<tensor::Argument, 1> source{in};
    if (!impl->last) {
        impl->first->record(frame, source, std::array{out});
        return;
    }
    impl->first->record(frame, source, std::array{impl->stateA->view()});
    impl->loops.record(frame);
    impl->last->record(frame, std::array<tensor::Argument, 1>{impl->finalState->view()}, std::array{out});
}

void GpuRigSolver::run(Device& device, const tensor::TensorView& input, const tensor::TensorView& output) const {
    Impl::requireSeparate(input, output);
    const auto in = impl->rows(input, nullptr), out = impl->rows(output, nullptr);
    const std::array<tensor::Argument, 1> source{in};
    if (!impl->last) {
        impl->first->run(device, source, std::array{out});
        return;
    }
    impl->first->run(device, source, std::array{impl->stateA->view()});
    impl->loops.run(device);
    impl->last->run(device, std::array<tensor::Argument, 1>{impl->finalState->view()}, std::array{out});
}

void GpuRigSolver::record(DrawContext& frame, Rig& rig) const {
    if (!impl->solved)
        throw std::invalid_argument("recording a rig needs a solver for a batch of one pose");
    if (rig.joints().size() != impl->joints)
        throw std::invalid_argument("the rig's skin does not match the solver's");
    std::vector<JointPose> pose;
    for (uint32_t joint = 0; joint < impl->joints; ++joint)
        pose.push_back(rig.jointPose(joint));
    auto write = rig.poseAnimation().beginWrite(&frame);
    write.write(pose.begin(), pose.end());
    const auto input = tensor::TensorView::forFrame(frame, write.region, {impl->joints, 10});
    record(frame, input, impl->solved->view());
    rig.record(frame, impl->solved->view());
}

} // namespace hotfish::scene
