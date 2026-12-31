// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <hotfish/shaders/fragment.hpp>

namespace hotfish::shader {

// Operations with heterogeneous signatures use the same typed pins and links
// as ordinary shader nodes. The implementation alone chooses GLSL spellings.
class FragmentOp final : public AbstractShaderNode {
    template <class>
    friend class NodeFactory;
    template <template <class> class Pin>
    using Pins = std::list<std::variant<Pin<float>, Pin<Vec2f>, Pin<Vec3f>, Pin<RGB>, Pin<RGBA>>>;
    Pins<Input> arguments;
    Pins<Output> results;
    FragmentOp(AbstractNodeContainer* g, const FragmentOp& src)
        : AbstractShaderNode(g, src.name()),
          arguments(src.arguments),
          results(src.results),
          function(src.function),
          kind(src.kind) {}

public:
    const std::string function;
    enum Kind { Function, Variable, Light, Sum } kind;
    FragmentOp(AbstractNodeContainer* g, std::string_view name, Kind kind = Function)
        : AbstractShaderNode(g, name), function(name), kind(kind) {}
    template <class T>
    Input<T>& argument(std::string_view name, T value = T{}) {
        return std::get<Input<T>>(arguments.emplace_back(std::in_place_type<Input<T>>, name, value));
    }
    template <class T>
    OutputRef<T> result(std::string_view name = "result") {
        return &std::get<Output<T>>(results.emplace_back(std::in_place_type<Output<T>>, name));
    }
    AbstractShaderNode* copy(AbstractNodeContainer* g) const override {
        return g->add(std::unique_ptr<FragmentOp>(new FragmentOp(g, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

void expandPbr(ShaderGraph&, PhysicallyBasedMaterial&);
const std::string& deferredLightingBody();
}  // namespace hotfish::shader
