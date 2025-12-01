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
            auto c = Tensor({{{1.0f}},{{2.0f}},{{3.0f}}});
            expect(c.shape() == std::vector<uint32_t>({3, 1}));
            auto d = c.broadcast({3, 3});
            expect(d.data<float>() == std::vector<float>({1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f}))
                << "Failed broadcast";
       }
    };
#if false
    "tensor_basic_expr"_test = [] {
        for (auto dev : Tensor::availableDevices()) {
            Tensor::defaultDevice(dev);
            expect(sizeof(HfTeopBytecode) == 4_i);
            expect(sizeof(HfConstantValue) == 8_i);
            expect(sizeof(HfTensorElementOpsExpr) == 512_i);
            auto a = Tensor({{0.2f, 0.3f}, {0.5f, 0.7f}});
            Tensor b({{0.8f, 0.7f}, {0.5f, 0.3f}});
            expect(b.data<float>() == std::vector<float>({ 0.8f, 0.7f, 0.5f, 0.3f }))
                << "Data didn't round-trip correctly";
            auto c = a + b * a;
            auto d = c.data<float>();
        }
    };
#endif
}
