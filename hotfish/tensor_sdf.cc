// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/geometry.hpp>
#include <hotfish/tensor.hpp>

extern "C" {
extern uint8_t tensor_sdf_comp_spv_data[];
extern unsigned tensor_sdf_comp_spv_size;
}

namespace hotfish::tensor {

struct SignedDistanceSampler::Impl {
    struct Parameters {
        float x, y, z, spacing;
        uint32_t nx, ny, nz, count;
    };
    static_assert(sizeof(Parameters) == 32);

    std::unique_ptr<ResourceGroup> resources;
    ComputePipeline* pipeline;
    BufferRegion grid;
    Parameters parameters;

    Impl(ResourceGroup& owner, const geom::SignedDistanceField& field)
        : resources(owner.addResourceGroup()),
          pipeline(resources->addComputePipeline(Shader(tensor_sdf_comp_spv_data, tensor_sdf_comp_spv_size),
                                                 3, sizeof(Parameters))),
          parameters{field.origin().x, field.origin().y, field.origin().z, field.voxelSize(),
                     field.size()[0], field.size()[1], field.size()[2], 0} {
        const auto values = field.values();
        grid = {resources->allocateBuffer(values.size_bytes(), BufferUsageFlag::Storage | BufferUsageFlag::Writable),
                0, values.size_bytes()};
        grid.buffer->setData(values.begin(), values.end());
    }

    template <typename Target>
    void dispatch(Target& target, const TensorView& points, const TensorView& samples,
                  const DrawContext* frame = nullptr) const {
        points.requireFrame(frame);
        samples.requireFrame(frame);
        const auto& input = points.shape();
        const auto& output = samples.shape();
        if (points.dtype() != DType::float32 || samples.dtype() != DType::float32 ||
            !points.isPacked() || !samples.isPacked() || input.size() != 2 || output.size() != 2 ||
            input[1] != 3 || output[1] != 4 || input[0] != output[0])
            throw std::invalid_argument("SDF sampling needs packed float32 points (N, 3) and samples (N, 4)");
        const auto p = points.region(), s = samples.region();
        if (p.buffer == s.buffer && p.byteOffset < s.byteOffset + s.byteSize && s.byteOffset < p.byteOffset + p.byteSize)
            throw std::invalid_argument("SDF point and sample regions must be disjoint");

        auto constants = parameters;
        constants.count = input[0];
        const uint32_t total = (constants.count - 1) / 64 + 1;
        const uint32_t groupsX = std::min(total, 65535u);
        const std::array bindings{ComputeBinding{grid, ComputeAccess::read}, ComputeBinding{p, ComputeAccess::read},
                                  ComputeBinding{s, ComputeAccess::write}};
        const std::array<uint32_t, 3> groups{groupsX, (total - 1) / groupsX + 1, 1};
        const auto bytes = std::as_bytes(std::span(&constants, 1));
        if constexpr (std::is_same_v<Target, Sequence>)
            target.appendDispatch(*pipeline, bindings, groups, bytes);
        else
            target.dispatch({pipeline, bindings, bytes, groups});
    }
};

SignedDistanceSampler::SignedDistanceSampler(ResourceGroup& resources, const geom::SignedDistanceField& field)
    : impl(std::make_unique<Impl>(resources, field)) {}

SignedDistanceSampler::~SignedDistanceSampler() = default;

void SignedDistanceSampler::run(Device& device, const TensorView& points, const TensorView& samples) const {
    impl->dispatch(device, points, samples);
}

void SignedDistanceSampler::append(Sequence& sequence, const TensorView& points, const TensorView& samples) const {
    impl->dispatch(sequence, points, samples);
}

void SignedDistanceSampler::record(DrawContext& frame, const TensorView& points, const TensorView& samples) const {
    impl->dispatch(frame, points, samples, &frame);
}

} // namespace hotfish::tensor
