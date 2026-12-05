// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/physics/tensor.hpp>

#include "ut.hpp"
#include <typeinfo>

using namespace hotfish::physics;

int main() {
    using namespace boost::ut;

    "tensor_views"_test = [] {
       for (auto dev : Tensor::availableDevices()) {
           Tensor::defaultDevice(dev);
            auto a = Tensor({{0.1f, 0.2f, 0.3f}, {1.1f, 1.2f, 1.3f}, {2.1f, 2.2f, 2.3f}});
            auto b = a(all(), index(1));
            expect(b.shape().size() == 1_i);
            expect(b.data<float>() == std::vector<float>({0.2f, 1.2f, 2.2f}))
                << "Failed slice [:, 1]";
            auto step_slice = Tensor({0.f, 1.f, 2.f, 3.f, 4.f, 5.f})(range(0, 6, 2));
            expect(step_slice.shape() == std::vector<uint32_t>({3}));
            expect(step_slice.data<float>() == std::vector<float>({0.f, 2.f, 4.f}))
                << "Failed step slice [0:6:2]";
            auto subblock = Tensor({{0.f, 1.f, 2.f, 3.f},
                                    {4.f, 5.f, 6.f, 7.f},
                                    {8.f, 9.f, 10.f, 11.f}})(range(1, 3), all());
            expect(subblock.shape() == std::vector<uint32_t>({2, 4}));
            auto subblock_reshaped = subblock.reshape({4, 2});
            expect(subblock_reshaped.shape() == std::vector<uint32_t>({4, 2}));
            expect(subblock_reshaped.data<float>() == std::vector<float>({4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f}))
                << "Failed reshape on contiguous slice";
            auto c = Tensor({1.0f, 2.0f, 3.0f}).reshape({3, 1});
            expect(c.shape() == std::vector<uint32_t>({3, 1}));
            auto d = c.broadcast({3, 3});
            expect(d.data<float>() == std::vector<float>({1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f}))
                << "Failed broadcast";
            auto scalar_bc = Tensor({5.0f}).broadcast({2, 3});
            expect(scalar_bc.shape() == std::vector<uint32_t>({2, 3}));
            expect(scalar_bc.data<float>() == std::vector<float>({5.f, 5.f, 5.f, 5.f, 5.f, 5.f}))
                << "Failed scalar broadcast";
            expect(throws<std::invalid_argument>([] {
                Tensor({{1.f, 2.f}, {3.f, 4.f}}).broadcast({3, 2});
            })) << "Expected broadcast shape mismatch to throw";

            expect(throws<std::invalid_argument>([] {
                auto base = Tensor({{0.f, 1.f, 2.f, 3.f},
                                    {4.f, 5.f, 6.f, 7.f}});
                auto strided = base(all(), range(0, 4, 2));
                (void)strided.reshape({4});
            })) << "Reshape should fail on non-contiguous view";
       }
    };

    "tensor_basic_expr"_test = [] {
        for (auto dev : Tensor::availableDevices()) {
            Tensor::defaultDevice(dev);
            expect(sizeof(HfTeopBytecode) == 4_i);
            expect(sizeof(HfConstantValue) == 8_i);
            expect(sizeof(HfTensorElementOpsExpr) == 512_i);
            auto a = Tensor({{0.5f, 0.25f}, {0.125f, 0.0625f}});
            Tensor b({{1.0f, 2.0f}, {4.0f, 8.0f}});
            expect(b.data<float>() == std::vector<float>({ 1.0f, 2.0f, 4.0f, 8.0f }))
                << "Data didn't round-trip correctly";
            auto c = 2 * (a + b * a);
            expect(c.data<float>() == std::vector<float>({ 2.0f, 1.5f, 1.25f, 1.125f }));
            auto d = Tensor({1.0f, 2.0f}).reshape({2, 1});
            auto e = 2 * (a + b * d);
            expect(e.data<float>() == std::vector<float>({3.0f, 4.5f, 16.25f, 32.125f}));
            auto f = b - a;
            expect(f.data<float>() == std::vector<float>({0.5f, 1.75f, 3.875f, 7.9375f}));
            Tensor denom({{1.0f, 0.0f}, {0.5f, -2.0f}});
            auto g = b / denom;
            expect(g.data<float>() == std::vector<float>({1.0f, 0.0f, 8.0f, -4.0f}));
            auto h = 1.0f / Tensor({{2.0f, 0.0f}});
            expect(h.data<float>() == std::vector<float>({0.5f, 0.0f}));
            auto i = a / 2.0f;
            expect(i.data<float>() == std::vector<float>({0.25f, 0.125f, 0.0625f, 0.03125f}));
        }
    };
}
