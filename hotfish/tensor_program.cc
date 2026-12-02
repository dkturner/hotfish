#include <hotfish/tensor.hpp>

#include <algorithm>
#include <bit>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace hotfish::tensor {
namespace {

constexpr uint32_t workgroupSize = 64;
constexpr uint32_t maxRank = 8;

uint32_t elements(const Shape& shape) {
    if (shape.size() > maxRank)
        throw std::invalid_argument("tensor rank exceeds eight");
    uint64_t count = 1;
    for (auto extent : shape) {
        count *= extent;
        if (!extent || count > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("tensor extents must be positive with a 32-bit element count");
    }
    return static_cast<uint32_t>(count);
}

Shape packedStrides(const Shape& shape) {
    Shape strides(shape.size());
    uint32_t stride = 1;
    for (size_t i = shape.size(); i != 0;) {
        --i;
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

size_t viewBytes(const Shape& shape, const Shape& strides) {
    uint64_t count = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        uint64_t advance = uint64_t(shape[i] - 1) * strides[i];
        if (advance > std::numeric_limits<uint32_t>::max() - count)
            throw std::invalid_argument("tensor strides exceed the 32-bit address range");
        count += advance;
    }
    if (count > std::numeric_limits<size_t>::max() / sizeof(float))
        throw std::invalid_argument("tensor storage exceeds the host address range");
    return static_cast<size_t>(count) * sizeof(float);
}

Shape broadcast(const Shape& a, const Shape& b) {
    Shape result(std::max(a.size(), b.size()), 1);
    for (const auto* shape : {&a, &b}) {
        auto offset = result.size() - shape->size();
        for (size_t i = 0; i < shape->size(); ++i) {
            auto extent = (*shape)[i];
            auto& current = result[i + offset];
            if (current != 1 && extent != 1 && current != extent)
                throw std::invalid_argument("tensor shapes cannot broadcast");
            current = std::max(current, extent);
        }
    }
    elements(result);
    return result;
}

bool overlaps(BufferRegion a, BufferRegion b) {
    return a.buffer == b.buffer && a.byteOffset < b.byteOffset + b.byteSize &&
           b.byteOffset < a.byteOffset + a.byteSize;
}

} // namespace

TensorView::TensorView(BufferRegion region, Shape shape, Shape strides)
    : dimensions(std::move(shape)), elementStrides(std::move(strides)), storage(region) {
    elements(dimensions);
    if (elementStrides.empty())
        elementStrides = packedStrides(dimensions);
    if (elementStrides.size() != dimensions.size())
        throw std::invalid_argument("tensor view needs one stride per axis");
    auto bytes = viewBytes(dimensions, elementStrides);
    if (!region.buffer || region.byteOffset % sizeof(float) ||
        region.byteOffset > region.buffer->size() ||
        region.byteSize > region.buffer->size() - region.byteOffset || bytes > region.byteSize)
        throw std::invalid_argument("tensor view exceeds its buffer region or has an unaligned offset");
    storage.byteSize = bytes;
}

Tensor::Tensor(ResourceGroup& owner, Shape shape, BufferUsage usage)
    : resources(owner.addResourceGroup()), values([&] {
        elements(shape);
        auto bytes = viewBytes(shape, packedStrides(shape));
        return TensorView({resources->allocateBuffer(bytes, uint32_t(usage) | uint32_t(BufferUsageFlag::Storage)),
                           0, bytes}, std::move(shape));
    }()) {}

struct ExprNode {
    enum class Kind { input, parameter, constant, operation };

    Kind kind;
    Shape shape;
    std::string name;
    float value = 0;
    char op = 0;
    std::shared_ptr<const ExprNode> lhs, rhs;
};

Expr::Expr(float constant)
    : node(std::make_shared<ExprNode>(ExprNode{.kind = ExprNode::Kind::constant, .value = constant})) {}

const Shape& Expr::shape() const { return node->shape; }

Expr input(std::string name, Shape shape) {
    elements(shape);
    return Expr(std::make_shared<ExprNode>(ExprNode{
        .kind = ExprNode::Kind::input, .shape = std::move(shape), .name = std::move(name),
    }));
}

Expr parameter(std::string name) {
    return Expr(std::make_shared<ExprNode>(ExprNode{
        .kind = ExprNode::Kind::parameter, .name = std::move(name),
    }));
}

Expr Expr::binary(char op, const Expr& lhs, const Expr& rhs) {
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = ExprNode::Kind::operation,
        .shape = broadcast(lhs.shape(), rhs.shape()), .op = op, .lhs = lhs.node, .rhs = rhs.node,
    }));
}

Expr operator+(const Expr& lhs, const Expr& rhs) { return Expr::binary('+', lhs, rhs); }
Expr operator-(const Expr& lhs, const Expr& rhs) { return Expr::binary('-', lhs, rhs); }
Expr operator*(const Expr& lhs, const Expr& rhs) { return Expr::binary('*', lhs, rhs); }
Expr operator/(const Expr& lhs, const Expr& rhs) { return Expr::binary('/', lhs, rhs); }

struct Program::Impl {
    using Kind = ExprNode::Kind;

    struct Input {
        Kind kind;
        Shape shape;
        uint32_t buffer = 0;
        uint32_t pushOffset = 0;
    };

    struct Instruction {
        Kind kind;
        size_t a = 0, b = 0;
        char op = 0;
        float value = 0;
    };

    struct Invocation {
        std::vector<ComputeBinding> bindings;
        std::vector<uint32_t> constants;

        ComputeDispatch dispatch(ComputePipeline* pipeline, std::array<uint32_t, 3> groups) const {
            return {pipeline, bindings, std::as_bytes(std::span(constants)), groups};
        }
    };

    Shape shape;
    Shape strides;
    uint32_t count = 0, inputBuffers = 0, pushWords = 0;
    std::vector<Input> inputs;
    std::vector<Instruction> instructions;
    std::vector<size_t> outputs;
    std::unique_ptr<ResourceGroup> resources;
    ComputePipeline* pipeline = nullptr;
    std::string source;

    std::array<uint32_t, 3> workgroups() const { return {(count - 1) / workgroupSize + 1, 1, 1}; }

    size_t lower(const ExprNode& node, std::unordered_map<const ExprNode*, size_t>& values,
                 const std::unordered_map<const ExprNode*, size_t>& args) {
        if (auto found = values.find(&node); found != values.end())
            return found->second;
        Instruction step{.kind = node.kind, .op = node.op, .value = node.value};
        if (node.kind == Kind::operation) {
            step.a = lower(*node.lhs, values, args);
            step.b = lower(*node.rhs, values, args);
        } else if (node.kind != Kind::constant) {
            auto found = args.find(&node);
            if (found == args.end())
                throw std::invalid_argument("missing declaration for tensor input " + node.name);
            step.a = found->second;
        }
        auto index = instructions.size();
        instructions.push_back(step);
        values.emplace(&node, index);
        return index;
    }

    std::string shaderSource() const {
        std::ostringstream glsl;
        glsl.imbue(std::locale::classic());
        glsl << "#version 450\nlayout(local_size_x = " << workgroupSize << ") in;\n";
        for (uint32_t i = 0; i < inputBuffers + outputs.size(); ++i) {
            glsl << "layout(std430, binding = " << i << ") "
                 << (i < inputBuffers ? "readonly" : "writeonly")
                 << " buffer B" << i << " { float data[]; } b" << i << ";\n";
        }
        if (pushWords) {
            glsl << "layout(push_constant, std430) uniform Arguments {\n";
            for (uint32_t word = 0; word < pushWords; ++word)
                glsl << "    uint p" << word << ";\n";
            glsl << "} args;\n";
        }
        glsl << "void main() {\n    uint i = gl_GlobalInvocationID.x;\n"
             << "    if (i >= " << count << "u) return;\n";
        for (size_t i = 0; i < shape.size(); ++i)
            glsl << "    uint axis" << i << " = (i / " << strides[i] << "u) % " << shape[i] << "u;\n";
        for (size_t i = 0; i < instructions.size(); ++i) {
            const auto& step = instructions[i];
            glsl << "    float v" << i << " = ";
            switch (step.kind) {
            case Kind::constant:
                glsl << "uintBitsToFloat(" << std::bit_cast<uint32_t>(step.value) << "u)";
                break;
            case Kind::parameter:
                glsl << "uintBitsToFloat(args.p" << inputs[step.a].pushOffset << ")";
                break;
            case Kind::input: {
                const auto& in = inputs[step.a];
                auto shift = shape.size() - in.shape.size();
                glsl << "b" << in.buffer << ".data[0u";
                for (size_t axis = 0; axis < in.shape.size(); ++axis)
                    if (in.shape[axis] != 1)
                        glsl << " + axis" << axis + shift << " * args.p" << in.pushOffset + axis;
                glsl << "]";
                break;
            }
            case Kind::operation:
                glsl << "v" << step.a << " " << step.op << " v" << step.b;
                break;
            }
            glsl << ";\n";
        }
        for (size_t i = 0; i < outputs.size(); ++i)
            glsl << "    b" << inputBuffers + i << ".data[i] = v" << outputs[i] << ";\n";
        glsl << "}\n";
        return glsl.str();
    }

    Invocation bind(std::span<const Argument> args, std::span<const TensorView> targets) const {
        if (args.size() != inputs.size() || targets.size() != outputs.size())
            throw std::invalid_argument("tensor program argument count mismatch");
        Invocation result;
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].kind == Kind::parameter) {
                const auto* value = std::get_if<float>(&args[i]);
                if (!value)
                    throw std::invalid_argument("tensor program expected a scalar");
                result.constants.push_back(std::bit_cast<uint32_t>(*value));
            } else {
                const auto* view = std::get_if<TensorView>(&args[i]);
                if (!view || view->shape() != inputs[i].shape)
                    throw std::invalid_argument("tensor program input shape mismatch");
                result.constants.insert(result.constants.end(), view->strides().begin(), view->strides().end());
                result.bindings.push_back({view->region(), ComputeAccess::read});
            }
        }
        for (const auto& out : targets) {
            if (out.shape() != shape || out.strides() != strides)
                throw std::invalid_argument("tensor program requires packed outputs with the compiled shape");
            for (const auto& binding : result.bindings)
                if (overlaps(binding.region, out.region()))
                    throw std::invalid_argument("tensor program outputs must not overlap any other binding");
            result.bindings.push_back({out.region(), ComputeAccess::write});
        }
        return result;
    }
};

Program::Program(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;
Program::~Program() = default;
const std::string& Program::glsl() const { return impl->source; }
std::array<uint32_t, 3> Program::workgroups() const { return impl->workgroups(); }

Program Program::make(ResourceGroup& resources, std::span<const Expr> inputs, std::span<const Expr> outputs) {
    if (outputs.empty())
        throw std::invalid_argument("tensor program needs at least one output");
    auto program = std::make_unique<Impl>();
    program->shape = outputs.front().shape();
    program->count = elements(program->shape);
    program->strides = packedStrides(program->shape);
    std::unordered_map<const ExprNode*, size_t> arguments, values;
    std::unordered_set<std::string> names;
    for (const auto& input : inputs) {
        const auto& node = *input.node;
        if (node.kind != Impl::Kind::input && node.kind != Impl::Kind::parameter)
            throw std::invalid_argument("tensor program inputs must be declarations");
        if (node.name.empty() || !names.insert(node.name).second)
            throw std::invalid_argument("tensor program inputs need unique, nonempty names");
        arguments.emplace(&node, program->inputs.size());
        Impl::Input arg{.kind = node.kind, .shape = node.shape, .pushOffset = program->pushWords};
        if (node.kind == Impl::Kind::input) {
            arg.buffer = program->inputBuffers++;
            program->pushWords += arg.shape.size();
        } else {
            ++program->pushWords;
        }
        program->inputs.push_back(std::move(arg));
    }
    for (const auto& output : outputs) {
        if (output.shape() != program->shape)
            throw std::invalid_argument("fused tensor outputs must have the same shape");
        program->outputs.push_back(program->lower(*output.node, values, arguments));
    }
    program->source = program->shaderSource();
    auto shader = Shader::compile(program->source, ShaderType::compute);
    program->resources = resources.addResourceGroup();
    program->pipeline = program->resources->addComputePipeline(
        shader, program->inputBuffers + program->outputs.size(), program->pushWords * sizeof(uint32_t));
    return Program(std::move(program));
}

Program compile(ResourceGroup& resources, std::span<const Expr> inputs, std::span<const Expr> outputs) {
    return Program::make(resources, inputs, outputs);
}

std::vector<std::vector<float>> Program::evaluate(std::span<const HostArgument> args) const {
    using Kind = Impl::Kind;
    if (args.size() != impl->inputs.size())
        throw std::invalid_argument("tensor program argument count mismatch");
    std::vector<Shape> strides(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& input = impl->inputs[i];
        if (input.kind == Kind::parameter) {
            if (!std::holds_alternative<float>(args[i]))
                throw std::invalid_argument("tensor program expected a scalar");
        } else {
            const auto* values = std::get_if<std::span<const float>>(&args[i]);
            if (!values || values->size() != elements(input.shape))
                throw std::invalid_argument("tensor program input shape mismatch");
            strides[i] = packedStrides(input.shape);
        }
    }
    std::vector<std::vector<float>> outputs(impl->outputs.size(), std::vector<float>(impl->count));
    std::vector<float> values(impl->instructions.size());
    for (uint32_t element = 0; element < impl->count; ++element) {
        for (size_t i = 0; i < values.size(); ++i) {
            const auto& step = impl->instructions[i];
            switch (step.kind) {
            case Kind::constant:
                values[i] = step.value;
                break;
            case Kind::parameter:
                values[i] = std::get<float>(args[step.a]);
                break;
            case Kind::input: {
                const auto& shape = impl->inputs[step.a].shape;
                auto shift = impl->shape.size() - shape.size();
                uint32_t index = 0;
                for (size_t axis = 0; axis < shape.size(); ++axis) {
                    auto outputAxis = axis + shift;
                    auto coordinate = element / impl->strides[outputAxis] % impl->shape[outputAxis];
                    if (shape[axis] != 1)
                        index += coordinate * strides[step.a][axis];
                }
                values[i] = std::get<std::span<const float>>(args[step.a])[index];
                break;
            }
            case Kind::operation: {
                auto a = values[step.a], b = values[step.b];
                switch (step.op) {
                case '+': values[i] = a + b; break;
                case '-': values[i] = a - b; break;
                case '*': values[i] = a * b; break;
                case '/': values[i] = a / b; break;
                }
                break;
            }
            }
        }
        for (size_t i = 0; i < outputs.size(); ++i)
            outputs[i][element] = values[impl->outputs[i]];
    }
    return outputs;
}

void Program::run(Device& device, std::span<const Argument> inputs, std::span<const TensorView> outputs) const {
    auto invocation = impl->bind(inputs, outputs);
    device.dispatch(invocation.dispatch(impl->pipeline, workgroups()));
}

void Program::record(DrawContext& frame, std::span<const Argument> inputs, std::span<const TensorView> outputs) const {
    auto invocation = impl->bind(inputs, outputs);
    frame.dispatch(invocation.dispatch(impl->pipeline, workgroups()));
}

} // namespace hotfish::tensor
