// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/scenegraph.hpp>
#include <hotfish/shader_kernel.hpp>
#include <pybind11/stl.h>

#include <algorithm>
#include <map>
#include <variant>

namespace hotfish::python {
namespace {

using namespace hotfish::shader;
using namespace hotfish::linalg;
using scene::Scene;
using scene::Technique;

struct GraphData {
    ShaderGraph graph;
    VertexParameters vertices;
    PipelineConfiguration pipeline = PipelineConfiguration::builtIn();
    DynamicGLSLStruct defaults;
    bool vertexOutput = false;
    bool fragmentOutput = false;
};

struct Value {
    std::shared_ptr<GraphData> owner;
    AbstractOutput* pin;

    std::string_view type() const { return pin->glType().baseType; }
};

struct Program {
    ShaderDef definition;
    PipelineConfiguration pipeline;

    ExecutableShaderStage stage(ShaderType type) const {
        for (const auto& stage : definition.stages)
            if (ShaderType(stage.type) == type)
                return stage.bind(pipeline);
        throw py::value_error("shader graph has no stage of that type");
    }
};

template <typename T>
constexpr std::size_t components = std::is_same_v<T, float> ? 1
    : std::is_same_v<T, Vec2f> ? 2
    : std::is_same_v<T, Vec3f> || std::is_same_v<T, RGB> ? 3 : 4;

template <typename T>
T literal(py::handle value) {
    if constexpr (std::is_same_v<T, float>) {
        return value.cast<float>();
    } else {
        const auto values = value.cast<std::array<float, components<T>>>();
        return std::apply([](auto... x) { return T(x...); }, values);
    }
}

template <typename T>
using Argument = std::variant<T, AbstractOutput*>;

template <typename T>
Argument<T> read(const std::shared_ptr<GraphData>& graph, py::handle source) {
    if (py::isinstance<Value>(source)) {
        const auto& value = source.cast<const Value&>();
        if (value.owner != graph)
            throw py::value_error("shader values belong to different graphs");
        if (value.pin->glType() != glType<T>())
            throw py::type_error("shader input expects " + std::string(glType<T>().baseType) +
                                 ", got " + std::string(value.type()));
        return value.pin;
    }
    return literal<T>(source);
}

template <typename T>
void assign(GraphData& graph, Input<T>& input, const Argument<T>& argument) {
    if (const auto* value = std::get_if<T>(&argument)) {
        input = *value;
        input = InputBinding{};
    } else {
        graph.graph.link(std::get<AbstractOutput*>(argument), &input);
    }
}

template <typename Function>
decltype(auto) numericType(std::string_view type, const Function& function) {
    if (type == "float") return function.template operator()<float>();
    if (type == "vec2") return function.template operator()<Vec2f>();
    if (type == "vec3") return function.template operator()<Vec3f>();
    if (type == "vec4") return function.template operator()<Vec4f>();
    throw py::value_error("shader value type must be float, vec2, vec3, or vec4");
}

std::string_view typeOf(py::handle value) {
    if (py::isinstance<Value>(value))
        return value.cast<const Value&>().type();
    if (PySequence_Check(value.ptr()) && !PyUnicode_Check(value.ptr()) && !PyBytes_Check(value.ptr())) {
        switch (py::len(value)) {
        case 2: return "vec2";
        case 3: return "vec3";
        case 4: return "vec4";
        default: throw py::value_error("a shader vector must have two, three, or four components");
        }
    }
    return "float";
}

template <typename T>
Value compose(const std::shared_ptr<GraphData>& graph, const std::array<Argument<float>, components<T>>& args) {
    AbstractShaderNode* node;
    if constexpr (std::is_same_v<T, Vec2f>) node = graph->graph.add<MakeVec2>();
    else if constexpr (std::is_same_v<T, Vec3f>) node = graph->graph.add<MakeVec3>();
    else if constexpr (std::is_same_v<T, Vec4f>) node = graph->graph.add<MakeVec4>();
    else if constexpr (std::is_same_v<T, RGB>) node = graph->graph.add<MakeRGB>();
    else node = graph->graph.add<MakeRGBA>();
    for (std::size_t i = 0; i < args.size(); ++i)
        assign(*graph, static_cast<Input<float>&>(*node->inputs()[i]), args[i]);
    return {graph, node->outputs()[0]};
}

template <typename T, typename... Args>
Value vector(const std::shared_ptr<GraphData>& graph, Args... args) {
    return compose<T>(graph, {read<float>(graph, args)...});
}

template <typename T>
Argument<T> arithmeticArg(const std::shared_ptr<GraphData>& graph, py::handle source) {
    if constexpr (!std::is_same_v<T, float>) {
        if (typeOf(source) == "float") {
            std::array<Argument<float>, components<T>> args;
            args.fill(read<float>(graph, source));
            return compose<T>(graph, args).pin;
        }
    }
    return read<T>(graph, source);
}

Value binary(const std::shared_ptr<GraphData>& graph, BinaryOperator op, py::handle left, py::handle right) {
    const auto leftType = typeOf(left);
    const auto rightType = typeOf(right);
    if (leftType != rightType && leftType != "float" && rightType != "float")
        throw py::type_error("shader arithmetic requires equal vector widths or a scalar");
    return numericType(leftType == "float" ? rightType : leftType, [&]<typename T> {
        const auto a = arithmeticArg<T>(graph, left);
        const auto b = arithmeticArg<T>(graph, right);
        auto* node = graph->graph.add<TypedBinaryOperation<T>>(op);
        assign(*graph, node->in1, a);
        assign(*graph, node->in2, b);
        return Value{graph, &node->out};
    });
}

template <std::size_t Arity>
Value intrinsic(const std::shared_ptr<GraphData>& graph, Intrinsic operation,
                const std::array<py::handle, Arity>& sources) {
    const bool vectorOnly = operation == Intrinsic::normalize || operation == Intrinsic::reflect ||
                            operation == Intrinsic::cross;
    std::string_view type = "float";
    for (const auto& source : sources) {
        const auto operand = typeOf(source);
        if ((vectorOnly && operand == "float") || (operation == Intrinsic::cross && operand != "vec3"))
            throw py::type_error(std::string(IntrinsicNode::signature(operation).name) +
                                 (operation == Intrinsic::cross ? " requires 3-vectors" : " requires vectors"));
        if (operand == "float")
            continue;
        if (type != "float" && type != operand)
            throw py::type_error("shader intrinsic arguments must have matching vector widths");
        type = operand;
    }
    return numericType(type, [&]<typename T> {
        std::array<Argument<T>, Arity> args;
        for (std::size_t i = 0; i < Arity; ++i)
            args[i] = arithmeticArg<T>(graph, sources[i]);
        auto* node = graph->graph.add<TypedIntrinsic<T, Arity>>(operation);
        for (std::size_t i = 0; i < Arity; ++i)
            assign(*graph, node->arguments[i], args[i]);
        return Value{graph, &node->result};
    });
}

struct ShaderRay {
    Value origin, direction;
};

struct ShaderHit {
    std::shared_ptr<GraphData> owner;
    RayQuery* query;
};

void checkName(std::string_view name) {
    const auto letter = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
    if (name.empty() || !letter(name.front()) ||
        !std::ranges::all_of(name, [&](char c) { return letter(c) || (c >= '0' && c <= '9'); }))
        throw py::value_error("shader binding names must be ASCII identifiers");
}

void addAttribute(GraphData& graph, const VertexParameter& attr) {
    if (std::get<0>(graph.pipeline.parameters.find(attr.name)))
        throw py::value_error("attribute and material binding share a name: " + attr.name);
    const auto existing = std::ranges::find(graph.vertices, attr.name, &VertexParameter::name);
    if (existing == graph.vertices.end())
        graph.vertices.push_back(attr);
    else if (existing->type != attr.type)
        throw py::type_error("vertex attribute already has a different type: " + attr.name);
}

void requireAvailableBinding(GraphData& graph, const std::string& name) {
    checkName(name);
    if (std::ranges::find(graph.vertices, name, &VertexParameter::name) != graph.vertices.end())
        throw py::value_error("attribute and material binding share a name: " + name);
}

std::vector<Value> split(const std::shared_ptr<GraphData>& graph, const Value& value) {
    if (value.owner != graph)
        throw py::value_error("shader values belong to different graphs");
    AbstractShaderNode* node;
    if (value.type() == "vec2") node = graph->graph.add<Vec2Split>();
    else if (value.type() == "vec3") node = graph->graph.add<Vec3Split>();
    else if (value.type() == "vec4") node = graph->graph.add<Vec4Split>();
    else throw py::type_error("split requires a vector or color");
    graph->graph.link(value.pin, node->inputs()[0]);
    std::vector<Value> outputs;
    for (auto* pin : node->outputs())
        outputs.push_back({graph, pin});
    return outputs;
}

Argument<RGB> rgbArg(const std::shared_ptr<GraphData>& graph, py::handle rgb) {
    if (typeOf(rgb) != "vec4")
        return read<RGB>(graph, rgb);
    if (!py::isinstance<Value>(rgb)) {
        const auto rgba = literal<RGBA>(rgb);
        return RGB(rgba.r, rgba.g, rgba.b);
    }
    const auto parts = split(graph, rgb.cast<const Value&>());
    return compose<RGB>(graph, {parts[0].pin, parts[1].pin, parts[2].pin}).pin;
}

template <typename T>
Argument<T> optionalBinding(const std::shared_ptr<GraphData>& graph, py::handle value,
                            const VertexParameter& attribute) {
    if (!value.is_none())
        return read<T>(graph, value);
    addAttribute(*graph, attribute);
    return graph->graph.vertexAttr<T>(attribute.name).output;
}

// RGB and vec3 share a GLSL type but have distinct C++ pins.
template <class T>
OutputRef<T> expression(const std::shared_ptr<GraphData>& owner, py::handle x) {
    if constexpr (std::is_same_v<T, Vec3f>) {
        if (typeOf(x) == "vec4") {
            if (!py::isinstance<Value>(x)) {
                auto c = literal<RGBA>(x);
                return owner->graph.k(Vec3f(c.r, c.g, c.b));
            }
            auto* source = std::get<AbstractOutput*>(read<RGBA>(owner, x));
            if (auto* rgba = dynamic_cast<Output<RGBA>*>(source)) return Fragment(owner->graph).rgb(rgba);
            auto parts = split(owner, x.cast<const Value&>());
            return static_cast<Output<Vec3f>*>(compose<Vec3f>(owner, {parts[0].pin, parts[1].pin, parts[2].pin}).pin);
        }
    }
    if (typeOf(x) != glType<T>().baseType)
        throw py::type_error("fragment input expects " + std::string(glType<T>().baseType));
    auto arg = read<T>(owner, x);
    if (auto* pin = std::get_if<AbstractOutput*>(&arg)) {
        if (auto* typed = dynamic_cast<Output<T>*>(*pin)) return typed;
        if constexpr (std::is_same_v<T, Vec3f>) {
            if (auto* rgb = dynamic_cast<Output<RGB>*>(*pin)) return Fragment(owner->graph).rgb(rgb);
        }
        throw py::type_error("incompatible shader input");
    }
    auto v = std::get<T>(arg);
    if constexpr (std::is_same_v<T, Vec2f>)
        return owner->graph.makeVec2(v.x, v.y);
    else
        return owner->graph.k(v);
}

struct PythonLight {
    std::shared_ptr<GraphData> owner;
    LightSample light;
};

struct PythonBuilder {
    std::shared_ptr<GraphData> owner;
    py::object graph;
    PbrBuilder* active;
    PbrBuilder& get() const {
        if (!active) throw py::value_error("PbrBuilder is only valid inside its modifier");
        return *active;
    }
};

struct PythonModifier {
    std::shared_ptr<GraphData> owner;
    PbrModifier apply;
};

class PythonShaderGraph {
public:
    std::shared_ptr<GraphData> data = std::make_shared<GraphData>();

    Value constant(py::handle value) {
        if (py::isinstance<Value>(value))
            throw py::type_error("constant requires a number or sequence of numbers");
        return numericType(typeOf(value), [&]<typename T> {
            if constexpr (std::is_same_v<T, float>) {
                return Value{data, data->graph.k(literal<float>(value)).output};
            } else {
                const auto values = value.cast<std::array<float, components<T>>>();
                std::array<Argument<float>, components<T>> args;
                for (std::size_t i = 0; i < args.size(); ++i)
                    args[i] = values[i];
                return compose<T>(data, args);
            }
        });
    }

    Value param(const std::string& name, py::handle value) {
        requireAvailableBinding(*data, name);
        if (std::get<0>(data->pipeline.parameters.find(name)))
            throw py::value_error("material binding is already declared: " + name);
        return numericType(typeOf(value), [&]<typename T> {
            const auto initial = literal<T>(value);
            data->pipeline.parameters.add<T>(name);
            data->defaults.setOrAdd<T>(name, initial);
            return Value{data, data->graph.param<T>(name).output};
        });
    }

    Value attribute(const std::string& name, const std::optional<std::string>& type, bool raw) {
        checkName(name);
        auto attr = VertexParameter(glType<Vec3f>(), name);
        if (name == "position") attr = VertexParameter::position();
        else if (name == "normal") attr = VertexParameter::normal();
        else if (name == "tangent") attr = VertexParameter::tangent();
        else if (name == "bitangent") attr = VertexParameter::bitangent();
        else if (name == "texcoord") attr = VertexParameter::texCoord();
        else if (!type) throw py::value_error("a custom vertex attribute requires a type");
        if (type)
            attr.type = numericType(*type, []<typename T> { return glType<T>(); });
        addAttribute(*data, attr);
        return numericType(attr.type.baseType, [&]<typename T> {
            return Value{data, data->graph.vertexAttr<T>(name, raw).output};
        });
    }

    Value objectPosition() {
        addAttribute(*data, VertexParameter::position());
        return {data, data->graph.objectPosition().output};
    }

    Value texture(const std::string& slot, py::handle uv, py::handle fallback) {
        requireAvailableBinding(*data, slot);
        auto& pipeline = data->pipeline;
        if (std::ranges::find(pipeline.textureSlots, slot) == pipeline.textureSlots.end() &&
            std::get<0>(pipeline.parameters.find(slot)))
            throw py::value_error("material binding is already declared: " + slot);
        if (slot == "texcoord" && uv.is_none())
            throw py::value_error("texture slot and UV attribute share a name: " + slot);
        const auto color = read<RGBA>(data, fallback);
        const auto coords = optionalBinding<Vec2f>(data, uv, VertexParameter::texCoord());
        if (std::ranges::find(pipeline.textureSlots, slot) == pipeline.textureSlots.end()) {
            pipeline.parameters.add<int>(slot);
            pipeline.textureSlots.push_back(slot);
        }
        auto* node = data->graph.add<TextureSample>();
        node->image = binding(slot);
        assign(*data, node->uv, coords);
        assign(*data, node->defaultColor, color);
        return {data, &node->rgba};
    }

    Value pbr(py::handle color, py::handle metallic, py::handle roughness, py::handle ior,
              py::handle alpha, py::handle normal, py::handle emission, py::handle occlusion,
              const py::iterable& modifiers) {
        const auto bc = rgbArg(data, color);
        const auto e = rgbArg(data, emission);
        const auto ao = read<float>(data, occlusion);
        const auto m = read<float>(data, metallic);
        const auto r = read<float>(data, roughness);
        const auto i = read<float>(data, ior);
        const auto a = read<float>(data, alpha);
        const auto n = optionalBinding<Vec3f>(data, normal, VertexParameter::normal());
        auto* node = data->graph.add<PhysicallyBasedMaterial>();
        assign(*data, node->baseColor, bc);
        assign(*data, node->metallic, m);
        assign(*data, node->roughness, r);
        assign(*data, node->IOR, i);
        assign(*data, node->alpha, a);
        assign(*data, node->normal, n);
        assign(*data, node->emission, e);
        assign(*data, node->occlusion, ao);
        std::vector<PbrModifier> functions;
        for (auto item : modifiers) {
            if (!PyCallable_Check(item.ptr())) throw py::type_error("PBR modifiers must be callable");
            functions.emplace_back([this, fn = py::reinterpret_borrow<py::object>(item)](PbrBuilder& p) {
                auto handle = std::make_shared<PythonBuilder>(data, py::cast(this, py::return_value_policy::reference), &p);
                try {
                    fn(handle);
                } catch (...) {
                    handle->active = nullptr;
                    throw;
                }
                handle->active = nullptr;
            });
        }
        return {data, Fragment(data->graph).pbr(*node, functions).output};
    }

    py::tuple noise(py::handle vector, py::handle scale, py::handle detail, py::handle roughness,
                    py::handle lacunarity, py::handle distortion, bool normalize) {
        const auto co = optionalBinding<Vec3f>(data, vector, VertexParameter::position());
        const auto s = read<float>(data, scale);
        const auto d = read<float>(data, detail);
        const auto r = read<float>(data, roughness);
        const auto l = read<float>(data, lacunarity);
        const auto w = read<float>(data, distortion);
        auto* node = data->graph.add<NoiseTexture>();
        assign(*data, node->vector, co);
        assign(*data, node->scale, s);
        assign(*data, node->detail, d);
        assign(*data, node->roughness, r);
        assign(*data, node->lacunarity, l);
        assign(*data, node->distortion, w);
        node->normalized = normalize;
        return py::make_tuple(Value{data, &node->fac}, Value{data, &node->color});
    }

    Value wave(py::handle vector, py::handle scale, py::handle distortion, py::handle detail,
               py::handle detailScale, py::handle detailRoughness, py::handle phase,
               std::string_view type, std::string_view direction, std::string_view profile) {
        WaveTexture::Type waveType;
        if (type == "bands") waveType = WaveTexture::Type::Bands;
        else if (type == "rings") waveType = WaveTexture::Type::Rings;
        else throw py::value_error("wave type must be 'bands' or 'rings'");
        const auto all = waveType == WaveTexture::Type::Bands ? "diagonal" : "spherical";
        WaveTexture::Direction waveDirection;
        if (direction == "x") waveDirection = WaveTexture::Direction::X;
        else if (direction == "y") waveDirection = WaveTexture::Direction::Y;
        else if (direction == "z") waveDirection = WaveTexture::Direction::Z;
        else if (direction == all) waveDirection = WaveTexture::Direction::All;
        else throw py::value_error(std::string("wave direction must be 'x', 'y', 'z', or '") + all + "'");
        WaveTexture::Profile waveProfile;
        if (profile == "sine") waveProfile = WaveTexture::Profile::Sine;
        else if (profile == "saw") waveProfile = WaveTexture::Profile::Saw;
        else if (profile == "triangle") waveProfile = WaveTexture::Profile::Triangle;
        else throw py::value_error("wave profile must be 'sine', 'saw', or 'triangle'");
        const auto co = optionalBinding<Vec3f>(data, vector, VertexParameter::position());
        const auto s = read<float>(data, scale);
        const auto w = read<float>(data, distortion);
        const auto d = read<float>(data, detail);
        const auto ds = read<float>(data, detailScale);
        const auto dr = read<float>(data, detailRoughness);
        const auto ph = read<float>(data, phase);
        auto* node = data->graph.add<WaveTexture>();
        node->type = waveType;
        node->direction = waveDirection;
        node->profile = waveProfile;
        assign(*data, node->vector, co);
        assign(*data, node->scale, s);
        assign(*data, node->distortion, w);
        assign(*data, node->detail, d);
        assign(*data, node->detailScale, ds);
        assign(*data, node->detailRoughness, dr);
        assign(*data, node->phase, ph);
        return {data, &node->fac};
    }

    py::tuple colorRamp(py::handle factor, const std::vector<std::pair<float, py::object>>& stops,
                        std::string_view interpolation) {
        ColorRamp::Interpolation mode;
        if (interpolation == "linear") mode = ColorRamp::Interpolation::Linear;
        else if (interpolation == "ease") mode = ColorRamp::Interpolation::Ease;
        else if (interpolation == "constant") mode = ColorRamp::Interpolation::Constant;
        else throw py::value_error("color ramp interpolation must be 'linear', 'ease', or 'constant'");
        if (stops.empty()) throw py::value_error("a color ramp needs at least one stop");
        std::vector<ColorRamp::Stop> converted;
        for (const auto& [position, color] : stops) {
            const auto type = typeOf(color);
            if (py::isinstance<Value>(color) || (type != "vec3" && type != "vec4"))
                throw py::type_error("color ramp stops take RGB or RGBA colors");
            converted.push_back({position, type == "vec4" ? literal<RGBA>(color) : RGBA(literal<RGB>(color), 1.0f)});
        }
        std::ranges::stable_sort(converted, {}, &ColorRamp::Stop::position);
        const auto f = read<float>(data, factor);
        auto* node = data->graph.add<ColorRamp>();
        node->interpolation = mode;
        node->stops = std::move(converted);
        assign(*data, node->factor, f);
        return py::make_tuple(Value{data, &node->color}, Value{data, &node->alpha});
    }

    Value mapRange(py::handle value, py::handle fromMin, py::handle fromMax, py::handle toMin, py::handle toMax,
                   std::string_view interpolation, py::handle steps, bool clamp) {
        MapRange::Interpolation mode;
        if (interpolation == "linear") mode = MapRange::Interpolation::Linear;
        else if (interpolation == "stepped") mode = MapRange::Interpolation::Stepped;
        else if (interpolation == "smoothstep") mode = MapRange::Interpolation::Smoothstep;
        else if (interpolation == "smootherstep") mode = MapRange::Interpolation::Smootherstep;
        else throw py::value_error("map range interpolation must be 'linear', 'stepped', 'smoothstep', or 'smootherstep'");
        const auto v = read<float>(data, value);
        const auto a = read<float>(data, fromMin);
        const auto b = read<float>(data, fromMax);
        const auto c = read<float>(data, toMin);
        const auto d = read<float>(data, toMax);
        const auto n = read<float>(data, steps);
        auto* node = data->graph.add<MapRange>();
        node->interpolation = mode;
        node->clampResult = clamp;
        assign(*data, node->value, v);
        assign(*data, node->fromMin, a);
        assign(*data, node->fromMax, b);
        assign(*data, node->toMin, c);
        assign(*data, node->toMax, d);
        assign(*data, node->steps, n);
        return {data, &node->result};
    }

    void fragment(py::handle color, const std::string& coverage, float alphaCutoff) {
        if (data->fragmentOutput)
            throw py::value_error("shader graph already has a fragment output");
        static const std::map<std::string, FragmentColor::Coverage, std::less<>> modes{
            {"solid", FragmentColor::Coverage::Solid}, {"clip", FragmentColor::Coverage::Clip},
            {"dithered", FragmentColor::Coverage::Dithered}, {"blended", FragmentColor::Coverage::Blended}};
        const auto mode = modes.find(coverage);
        if (mode == modes.end())
            throw py::value_error("coverage must be 'solid', 'clip', 'dithered', or 'blended'");
        if (!(alphaCutoff >= 0 && alphaCutoff <= 1))
            throw py::value_error("alpha cutoff must be between 0 and 1");
        const auto source = read<RGBA>(data, color);
        auto* output = data->graph.add<FragmentColor>();
        assign(*data, output->color, source);
        output->coverage = mode->second;
        output->alphaCutoff = alphaCutoff;
        data->fragmentOutput = true;
    }

    void checkVertexOutput() const {
        if (data->vertexOutput)
            throw py::value_error("shader graph already has a vertex output");
    }

    void vertexPosition(py::handle position) {
        checkVertexOutput();
        const auto source = read<Vec4f>(data, position);
        assign(*data, data->graph.add<VertexPosition>()->position, source);
        data->vertexOutput = true;
    }

    Value horizonPlane() {
        checkVertexOutput();
        auto result = data->graph.horizonPlane();
        data->vertexOutput = true;
        return {data, result.output};
    }

    Program compile() const {
        if (!data->fragmentOutput)
            throw py::value_error("shader graph needs a fragment output");
        auto vertices = data->vertices;
        if (!data->vertexOutput) {
            const auto existing = std::ranges::find(vertices, "position", &VertexParameter::name);
            if (existing == vertices.end()) {
                if (std::get<0>(data->pipeline.parameters.find("position")))
                    throw py::value_error("position is reserved for the default vertex input");
                vertices.push_back(VertexParameter::position());
            }
        }
        auto definition = data->graph.compile(vertices);
        auto defaults = data->pipeline.parameters.createStruct();
        defaults.copyFrom(definition.defaultValues);
        defaults.copyFrom(data->defaults);
        definition.defaultValues = std::move(defaults);
        return {std::move(definition), data->pipeline};
    }
};

template <class>
using ShaderArgument = py::handle;

void bindFragments(py::module_& module, py::class_<PythonShaderGraph>& graph) {
    using namespace pybind11::literals;
    auto light = py::class_<PythonLight>(module, "LightSample", "One attenuated scene light within a light sum.");
    auto sample = [&](const char* name, auto member) {
        light.def_property_readonly(
            name, [member](const PythonLight& l) { return Value{l.owner, (l.light.*member).output}; });
    };
    sample("direction", &LightSample::direction);
    sample("radiance", &LightSample::radiance);
    sample("visibility", &LightSample::visibility);
    sample("cosine", &LightSample::cosine);

    auto builder = py::class_<PythonBuilder, std::shared_ptr<PythonBuilder>>(
        module, "PbrBuilder", "Graph expressions available while applying a PBR modifier.");
    auto input = [&](const char* name, auto member) {
        builder.def_property_readonly(
            name, [member](const PythonBuilder& p) { return Value{p.owner, (p.get().*member).output}; });
    };
    input("normal", &PbrBuilder::normal);
    input("view", &PbrBuilder::view);
    input("base_color", &PbrBuilder::baseColor);
    input("roughness", &PbrBuilder::roughness);
    input("metallic", &PbrBuilder::metallic);
    input("ior", &PbrBuilder::ior);
    input("microfacet_alpha", &PbrBuilder::microfacetAlpha);
    input("half_vector", &PbrBuilder::halfVector);
    input("f0", &PbrBuilder::f0);
    input("nv", &PbrBuilder::nv);
    input("nh", &PbrBuilder::nh);
    input("vh", &PbrBuilder::vh);
    auto term = [&](const char* name, auto member) {
        builder.def_property(
            name, [member](const PythonBuilder& p) { return Value{p.owner, (p.get().*member).output}; },
            [member](PythonBuilder& p, py::handle value) { p.get().*member = expression<Vec3f>(p.owner, value); });
    };
    term("diffuse", &PbrBuilder::diffuse);
    term("specular", &PbrBuilder::specular);
    term("indirect_diffuse", &PbrBuilder::indirectDiffuse);
    term("indirect_specular", &PbrBuilder::indirectSpecular);
    term("emission", &PbrBuilder::emission);
    builder
        .def_property_readonly(
            "graph", [](const PythonBuilder& p) -> PythonShaderGraph& { return p.graph.cast<PythonShaderGraph&>(); },
            py::return_value_policy::reference)
        .def_property_readonly("light", [](const PythonBuilder& p) { return PythonLight{p.owner, p.get().light}; })
        .def(
            "add_emission", [](PythonBuilder& p, py::handle c) { p.get().addEmission(expression<Vec3f>(p.owner, c)); },
            "color"_a, "Add linear RGB emission once per fragment.")
        .def("replace_specular", [](PythonBuilder& p, py::handle direct, py::handle env) {
            p.get().replaceSpecular(expression<Vec3f>(p.owner, direct), expression<Vec3f>(p.owner, env));
        }, "reflection"_a, "environment"_a, "Replace both base specular terms before applying reflection layers.")
        .def("transmit", [](PythonBuilder& p, py::handle weight, py::handle radiance) {
            p.get().transmit(expression<float>(p.owner, weight), expression<Vec3f>(p.owner, radiance));
        }, "weight"_a, "radiance"_a, "Replace a fraction of diffuse reflection with transmitted radiance.")
        .def("attenuate", [](PythonBuilder& p, py::handle filter) {
            p.get().attenuate(expression<Vec3f>(p.owner, filter));
        }, "filter"_a, "Filter transmitted light by a linear RGB factor.")
        .def(
            "layer",
            [](PythonBuilder& p, py::handle r, py::handle a, py::handle e, py::handle t) {
                p.get().layer(expression<Vec3f>(p.owner, r), expression<Vec3f>(p.owner, a),
                              expression<Vec3f>(p.owner, e), expression<Vec3f>(p.owner, t));
            },
            "reflection"_a, "attenuation"_a, "environment"_a, "environment_attenuation"_a,
            "Wrap the current direct BRDF and indirect radiance with an outer layer using four RGB expressions.");
    py::class_<PythonModifier>(module, "PbrModifier", "Graph-local function accepted by ShaderGraph.pbr.")
        .def(
            "__call__",
            [](const PythonModifier& m, PythonBuilder& p) {
                if (m.owner != p.owner) throw py::value_error("modifier and material belong to different graphs");
                m.apply(p.get());
            },
            "builder"_a);

    auto bind = [&]<class Result, class... Args, class... Options>(
                    const char* name, Result (Fragment::*method)(OutputRef<Args>...) const, Options... options) {
        graph.def(
            name,
            [method](PythonShaderGraph& g, ShaderArgument<Args>... args) {
                auto pins = std::tuple{expression<Args>(g.data, args)...};
                auto result =
                    std::apply([&](auto... pins) { return (Fragment(g.data->graph).*method)(pins...); }, pins);
                if constexpr (std::is_same_v<Result, PbrModifier>)
                    return PythonModifier{g.data, std::move(result)};
                else
                    return Value{g.data, result.output};
            },
            options...);
    };
    bind("view_direction", &Fragment::view, "Unit vector from the fragment towards the camera.");
    bind("screen_uv", &Fragment::screenUV, "position"_a,
         "Project a world point to texture coordinates for an earlier scene pass.");
    bind("tangent", &Fragment::tangent, "normal"_a, "axis"_a, "rotation"_a = 0.f,
         "Project a world-space axis onto the surface and rotate it in radians.");
    bind("uv_tangent", &Fragment::uvTangent, "normal"_a, "uv"_a,
         "Derive the world-space U tangent from UV derivatives.");
    bind("half_vector", &Fragment::halfVector, "view"_a, "light"_a);
    bind("lambert", &Fragment::lambert, "color"_a, "Lambert BRDF in linear RGB, excluding the incident cosine.");
    bind("burley", &Fragment::burley, "color"_a, "roughness"_a, "nv"_a, "nl"_a, "vh"_a);
    bind("oren_nayar", &Fragment::orenNayar, "color"_a, "sigma"_a, "nv"_a, "nl"_a, "lv"_a);
    bind("ggx", &Fragment::ggx, "nh"_a, "alpha"_a, "GGX distribution for N dot H and squared roughness.");
    bind("smith_ggx", &Fragment::smithGGX, "nv"_a, "nl"_a, "alpha"_a, "Correlated Smith visibility for GGX.");
    bind("anisotropic_ggx", &Fragment::anisotropicGGX, "normal"_a, "tangent"_a, "half_vector"_a, "ax"_a, "ay"_a);
    bind("anisotropic_smith", &Fragment::anisotropicSmith, "normal"_a, "tangent"_a, "view"_a, "light"_a, "ax"_a,
         "ay"_a);
    bind("charlie", &Fragment::charlie, "nh"_a, "roughness"_a);
    bind("ashikhmin", &Fragment::ashikhmin, "nv"_a, "nl"_a);
    bind("gtr1", &Fragment::gtr1, "nh"_a, "alpha"_a);
    bind("schlick", &Fragment::schlick, "f0"_a, "cosine"_a);
    bind("dielectric", &Fragment::dielectric, "cosine"_a, "ior_from"_a, "ior_to"_a);
    bind("conductor", &Fragment::conductor, "cosine"_a, "eta"_a, "extinction"_a);
    bind("irradiance", &Fragment::irradiance, "normal"_a, "Diffuse HDR environment response or zero without a map.");
    bind("radiance", &Fragment::radiance, "direction"_a, "roughness"_a = 0.f,
         "Prefiltered HDR radiance in world space.");
    bind("brdf_lookup", &Fragment::brdfLookup, "nv"_a, "roughness"_a);
    bind("environment_specular", &Fragment::environmentSpecular, "reflection"_a, "nv"_a, "roughness"_a, "f0"_a);
    bind("ambient_visibility", &Fragment::ambientVisibility, "normal"_a);
    bind("beer_lambert", &Fragment::beerLambert, "color"_a, "distance"_a, "path_length"_a);
    bind("sheen", &Fragment::sheen, "color"_a = std::array{1.f, 1.f, 1.f}, "roughness"_a = .5f, "weight"_a = 1.f,
         "Add a Charlie fabric layer with approximate directional albedo compensation.");
    bind("anisotropy", &Fragment::anisotropy, "strength"_a, "rotation"_a = 0.f, "tangent"_a = std::array{1.f, 0.f, 0.f},
         "Stretch GGX along a world-space axis. Rotation is in radians. Apply before layers.");
    bind("clearcoat", &Fragment::clearcoat, "weight"_a = 1.f, "roughness"_a = .1f, "ior"_a = 1.5f,
         "Add a dielectric GGX layer.");
    bind("absorption", &Fragment::absorption, "color"_a, "distance"_a, "path_length"_a = 1.f,
         "Attenuate transmitted light through a specified optical path using the Beer-Lambert law.");
    graph.def(
        "transmission",
        [](PythonShaderGraph& g, py::handle weight, py::handle incident) {
            std::optional<Fragment::V> source;
            if (!incident.is_none()) source = expression<Vec3f>(g.data, incident);
            return PythonModifier{g.data,
                                  Fragment(g.data->graph).transmission(expression<float>(g.data, weight), source)};
        },
        "weight"_a = 1.f, "incident"_a = py::none(),
        "Replace dielectric diffuse with refracted environment light or a supplied linear RGB radiance.");
    graph.def(
        "sum_lights",
        [](PythonShaderGraph& g, const py::function& body, py::handle normal) {
            auto n = normal.is_none() ? g.attribute("normal", {}, false)
                                      : Value{g.data, expression<Vec3f>(g.data, normal).output};
            auto unit = g.data->graph.intrinsic<Vec3f>(Intrinsic::normalize, static_cast<Output<Vec3f>*>(n.pin));
            auto sum = Fragment(g.data->graph).sumLights(unit, [&](LightSample sample) {
                return expression<Vec3f>(g.data, body(PythonLight{g.data, sample}));
            });
            return Value{g.data, sum.output};
        },
        "body"_a, "normal"_a = py::none(),
        "Build a light reduction once. Return each light's RGB contribution including radiance, visibility and "
        "cosine.");
}

Technique* addTechnique(Scene& scene, const Program& program, std::string name) {
    try {
        auto* technique = scene.addTechnique(program.definition, program.pipeline);
        technique->name = std::move(name);
        return technique;
    } catch (const ShaderDefinitionError& error) {
        throw error.compileError;
    }
}

} // namespace

void bindShaderKernel(py::module_&);

void bindShaderGraph(py::module_& module, py::class_<Scene>& scene) {
    using namespace pybind11::literals;
    using Policy = py::return_value_policy;

    py::enum_<VectorSpace>(module, "ShaderSpace", "Coordinate spaces for shader transforms.")
        .value("OBJECT", VectorSpace::Object)
        .value("WORLD", VectorSpace::World)
        .value("VIEW", VectorSpace::View);
    auto value = py::class_<Value>(module, "ShaderValue", "A typed output from a shader node.");
    value.def_property_readonly("type", &Value::type)
        .def("__neg__", [](py::object self) {
            return binary(self.cast<const Value&>().owner, BinaryOperator::multiply, self, py::float_(-1.));
        }, py::is_operator())
        .def("__getitem__", [](const Value& value, int index) {
            const auto count = value.type() == "float" ? 0 : int(value.type().back() - '0');
            if (index < 0) index += count;
            if (index < 0 || index >= count)
                throw py::index_error("shader component index is out of range");
            return split(value.owner, value)[index];
        });
    for (size_t i = 0; i < 4; ++i) {
        value.def_property_readonly(std::string(1, "xyzw"[i]).c_str(), [i](const Value& v) {
            if (v.type() == "float" || i >= size_t(v.type().back() - '0'))
                throw py::attribute_error("shader component out of range");
            return split(v.owner, v)[i];
        });
    }
    value.def_property_readonly("xyz", [](const Value& v) {
        if (v.type() == "vec3") return v;
        if (v.type() != "vec4") throw py::attribute_error("expected a vec3 or vec4");
        auto parts = split(v.owner, v);
        return compose<Vec3f>(v.owner, {parts[0].pin, parts[1].pin, parts[2].pin});
    });
    py::class_<ShaderRay>(module, "ShaderRay")
        .def_readonly("origin", &ShaderRay::origin)
        .def_readonly("direction", &ShaderRay::direction);
    auto hit = py::class_<ShaderHit>(module, "ShaderHit");
    auto field = [&hit](const char* name, auto member) {
        hit.def_property_readonly(name, [member](const ShaderHit& h) { return Value{h.owner, &(h.query->*member)}; });
    };
    field("hit", &RayQuery::hit);
    field("distance", &RayQuery::distance);
    field("position", &RayQuery::position);
    field("normal", &RayQuery::normal);
    field("shading_normal", &RayQuery::shadingNormal);
    field("barycentric", &RayQuery::barycentric);
    field("front_facing", &RayQuery::frontFacing);
    field("instance", &RayQuery::instance);
    field("primitive", &RayQuery::primitive);
    field("material", &RayQuery::material);

    py::class_<Program> programClass(module, "ShaderProgram", "A compiled shader graph and its material layout.");
    bindShaderKernel(module);
    auto graph = py::class_<PythonShaderGraph>(module, "ShaderGraph", HF_DOC(hotfish::shader::ShaderGraph));
    for (auto [op, method, reverse, name] : {
             std::tuple{BinaryOperator::add, "__add__", "__radd__", "add"},
             {BinaryOperator::subtract, "__sub__", "__rsub__", "subtract"},
             {BinaryOperator::multiply, "__mul__", "__rmul__", "multiply"},
             {BinaryOperator::divide, "__truediv__", "__rtruediv__", "divide"},
             {BinaryOperator::pow, "__pow__", "__rpow__", "pow"},
             {BinaryOperator::min, "", "", "min"},
             {BinaryOperator::max, "", "", "max"}}) {
        if (*method) {
            value.def(method, [op](py::object self, py::object other) -> py::object {
                // A structured expression must emit the operation in its local scope.
                if (py::hasattr(py::type::of(other), "_shader_local"))
                    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
                return py::cast(binary(self.cast<const Value&>().owner, op, self, other));
            }, py::is_operator());
            value.def(reverse, [op](py::object self, py::object other) {
                return binary(self.cast<const Value&>().owner, op, other, self);
            }, py::is_operator());
        }
        graph.def(name, [op](PythonShaderGraph& graph, py::handle a, py::handle b) {
            return binary(graph.data, op, a, b);
        }, "a"_a, "b"_a);
    }
    for (auto operation : {Intrinsic::floor, Intrinsic::fract, Intrinsic::fwidth, Intrinsic::normalize}) {
        graph.def(IntrinsicNode::signature(operation).name.data(), [operation](PythonShaderGraph& graph, py::handle x) {
            return intrinsic(graph.data, operation, std::array{x});
        }, "value"_a);
    }
    for (auto [name, kind, doc] : {
             std::tuple{"transform_point", VectorTransform::Point, "Transform a 3D point including translation."},
             {"transform_direction", VectorTransform::Vector, "Transform a 3D direction using the linear matrix."},
             {"transform_normal", VectorTransform::Covector, "Transform a normal using the inverse transpose."}}) {
        graph.def(name, [kind](PythonShaderGraph& graph, py::handle value, VectorSpace source, VectorSpace target) {
            const auto input = read<Vec3f>(graph.data, value);
            auto* node = graph.data->graph.add<CoordinateTransform>(source, target, kind);
            assign(*graph.data, node->value, input);
            return Value{graph.data, &node->result};
        }, "value"_a, "source"_a = VectorSpace::Object, "target"_a = VectorSpace::World, doc);
    }

    graph.def(py::init<>())
        .def("_block", [](PythonShaderGraph& g, const ShaderKernel& kernel, const std::vector<Value>& args,
                          const ShaderKernel::Values& values) {
            std::vector<AbstractOutput*> inputs;
            for (const auto& arg : args) {
                if (arg.owner != g.data) throw py::value_error("shader values belong to different graphs");
                inputs.push_back(arg.pin);
            }
            auto* node = kernel.block(g.data->graph, inputs, values);
            std::vector<Value> outputs;
            for (auto* pin : node->outputs()) outputs.push_back({g.data, pin});
            return outputs;
        }, py::keep_alive<1, 2>())
        .def("constant", &PythonShaderGraph::constant, "value"_a)
        .def("param", &PythonShaderGraph::param, "name"_a, "default"_a,
             "Declare a material parameter. Its type is inferred from its default value.")
        .def("attribute", &PythonShaderGraph::attribute, "name"_a, "type"_a = py::none(), py::kw_only(), "raw"_a = false,
             "Read a vertex attribute. Raw attributes keep their original coordinates in the fragment shader.")
        .def("object_position", &PythonShaderGraph::objectPosition, "Read the original mesh position in object space.")
        .def("world_position", [](PythonShaderGraph& g) { return Value{g.data, g.data->graph.worldPosition().output}; },
             "Read the shaded surface position in world space in the fragment shader.")
        .def("view_position", [](PythonShaderGraph& g) { return Value{g.data, g.data->graph.viewPosition().output}; },
             "Read the shaded surface position in view space in the fragment shader.")
        .def("mod", [](PythonShaderGraph& g, py::handle value, py::handle divisor) {
            return intrinsic(g.data, Intrinsic::mod, std::array{value, divisor});
        }, "value"_a, "divisor"_a, "Compute GLSL floor-based modulo.")
        .def("clamp", [](PythonShaderGraph& g, py::handle value, py::handle lower, py::handle upper) {
            return intrinsic(g.data, Intrinsic::clamp, std::array{value, lower, upper});
        }, "value"_a, "lower"_a, "upper"_a)
        .def("step", [](PythonShaderGraph& g, py::handle edge, py::handle value) {
            return intrinsic(g.data, Intrinsic::step, std::array{edge, value});
        }, "edge"_a, "value"_a)
        .def("smoothstep", [](PythonShaderGraph& g, py::handle edge0, py::handle edge1, py::handle value) {
            return intrinsic(g.data, Intrinsic::smoothstep, std::array{edge0, edge1, value});
        }, "edge0"_a, "edge1"_a, "value"_a)
        .def("cross", [](PythonShaderGraph& g, py::handle a, py::handle b) {
            return intrinsic(g.data, Intrinsic::cross, std::array{a, b});
        }, "a"_a, "b"_a)
        .def("ray", [](PythonShaderGraph& g, py::handle origin, py::handle direction) {
            auto vector = [&](py::handle input) {
                auto arg = read<Vec3f>(g.data, input);
                if (auto* pin = std::get_if<AbstractOutput*>(&arg))
                    return Value{g.data, *pin};
                return g.constant(input);
            };
            return ShaderRay{vector(origin), vector(direction)};
        }, "origin"_a, "direction"_a, "Construct a world-space ray.")
        .def("trace", [](PythonShaderGraph& g, const std::shared_ptr<RayScene>& scene, const ShaderRay& ray,
                         py::handle tMin, py::handle tMax, uint8_t mask) {
            if (ray.origin.owner != g.data) throw py::value_error("ray belongs to another shader graph");
            const auto lo = read<float>(g.data, tMin), hi = read<float>(g.data, tMax);
            auto* node = g.data->graph.rayQuery(scene, false, mask);
            g.data->graph.link(ray.origin.pin, &node->origin);
            g.data->graph.link(ray.direction.pin, &node->direction);
            assign(*g.data, node->tMin, lo);
            assign(*g.data, node->tMax, hi);
            return ShaderHit{g.data, node};
        }, "scene"_a, "ray"_a, "t_min"_a = .0001f, "t_max"_a = 1e30f, "mask"_a = 255,
           "Trace the nearest hit with world-space distance bounds.")
        .def("visible", [](PythonShaderGraph& g, const std::shared_ptr<RayScene>& scene, py::handle origin,
                           py::handle target, py::handle epsilon, uint8_t mask) {
            const auto a = read<Vec3f>(g.data, origin), b = read<Vec3f>(g.data, target);
            const auto bias = read<float>(g.data, epsilon);
            auto* node = g.data->graph.rayQuery(scene, true, mask);
            assign(*g.data, node->origin, a);
            assign(*g.data, node->direction, b);
            assign(*g.data, node->tMin, bias);
            return Value{g.data, &node->hit};
        }, "scene"_a, "origin"_a, "target"_a, "epsilon"_a = .0001f, "mask"_a = 255,
           "One for an unobstructed segment, zero for an occluded one.")
        .def("reflect", [](PythonShaderGraph& g, py::handle incident, py::handle normal) {
            return intrinsic(g.data, Intrinsic::reflect, std::array{incident, normal});
        }, "incident"_a, "normal"_a, "Reflect an incident vector about a unit normal.")
        .def("texture", &PythonShaderGraph::texture, "slot"_a, "uv"_a = py::none(),
             "fallback"_a = std::array<float, 4>{1, 1, 1, 1},
             "Sample a named material texture using the given UVs or the texcoord attribute.")
        .def("pbr", &PythonShaderGraph::pbr, "base_color"_a = std::array<float, 3>{.5f, .5f, .5f},
             "metallic"_a = .05f, "roughness"_a = .5f, "ior"_a = 1.5f, "alpha"_a = 1.f, "normal"_a = py::none(),
             "emission"_a = std::array<float, 3>{0, 0, 0}, "occlusion"_a = 1.f, "modifiers"_a = py::tuple(),
             "Build metallic-roughness PBR. Each modifier receives a PbrBuilder once, in order. Occlusion scales indirect diffuse light only. Emission is additive.")
        .def("noise", &PythonShaderGraph::noise, "vector"_a = py::none(), "scale"_a = 5.f, "detail"_a = 2.f,
             "roughness"_a = .5f, "lacunarity"_a = 2.f, "distortion"_a = 0.f, "normalize"_a = true,
             "Sample fractal Perlin noise as Blender's Noise Texture does in 3D fBM mode. Returns the noise "
             "factor and a color of three decorrelated noise values. The default coordinates are the mesh position.")
        .def("wave", &PythonShaderGraph::wave, "vector"_a = py::none(), "scale"_a = 5.f, "distortion"_a = 0.f,
             "detail"_a = 2.f, "detail_scale"_a = 1.f, "detail_roughness"_a = .5f, "phase"_a = 0.f,
             "type"_a = "bands", "direction"_a = "x", "profile"_a = "sine",
             "Sample bands or rings as Blender's Wave Texture does. The direction is 'x', 'y', 'z', or "
             "'diagonal' for bands or 'spherical' for rings. The default coordinates are the mesh position.")
        .def("color_ramp", &PythonShaderGraph::colorRamp, "factor"_a, "stops"_a, "interpolation"_a = "linear",
             "Map a factor to a color through (position, color) stops. Returns the RGB color and its alpha.")
        .def("map_range", &PythonShaderGraph::mapRange, "value"_a, "from_min"_a = 0.f, "from_max"_a = 1.f,
             "to_min"_a = 0.f, "to_max"_a = 1.f, "interpolation"_a = "linear", "steps"_a = 4.f, "clamp"_a = true,
             "Remap a value from one range to another as Blender's Map Range node does.")
        .def("fragment", &PythonShaderGraph::fragment, "color"_a, "coverage"_a = "solid", "alpha_cutoff"_a = .5f,
             "Set the RGBA fragment output. Coverage 'solid' ignores alpha; 'clip' discards fragments with alpha "
             "at or below the cutoff; 'dithered' discards them in a screen-space pattern as dense as alpha; and "
             "'blended' blends the color over what is behind it, in the render graph's translucent subpass.")
        .def("vertex_position", &PythonShaderGraph::vertexPosition, "position"_a,
             "Set the homogeneous model-space position. The default is the mesh position.")
        .def("vec2", [](PythonShaderGraph& g, py::handle x, py::handle y) {
            return vector<Vec2f>(g.data, x, y);
        }, "x"_a, "y"_a)
        .def("vec3", [](PythonShaderGraph& g, py::handle x, py::handle y, py::handle z) {
            return vector<Vec3f>(g.data, x, y, z);
        }, "x"_a, "y"_a, "z"_a)
        .def("vec4", [](PythonShaderGraph& g, py::handle x, py::handle y, py::handle z, py::handle w) {
            return vector<Vec4f>(g.data, x, y, z, w);
        }, "x"_a, "y"_a, "z"_a, "w"_a)
        .def("rgb", [](PythonShaderGraph& graph, py::handle r, py::handle g, py::handle b) {
            return vector<RGB>(graph.data, r, g, b);
        }, "r"_a, "g"_a, "b"_a)
        .def("rgba", [](PythonShaderGraph& graph, py::handle r, py::handle g, py::handle b, py::handle a) {
            return vector<RGBA>(graph.data, r, g, b, a);
        }, "r"_a, "g"_a, "b"_a, "a"_a = 1.f)
        .def("split", [](PythonShaderGraph& g, const Value& value) { return split(g.data, value); }, "value"_a)
        .def("dot", [](PythonShaderGraph& g, py::handle a, py::handle b) {
            const auto left = read<Vec3f>(g.data, a);
            const auto right = read<Vec3f>(g.data, b);
            auto* node = g.data->graph.add<DotProduct3>();
            assign(*g.data, node->v1, left);
            assign(*g.data, node->v2, right);
            return Value{g.data, &node->dot};
        }, "a"_a, "b"_a)
        .def("mix", [](PythonShaderGraph& g, py::handle a, py::handle b, py::handle factor) {
            const auto first = rgbArg(g.data, a);
            const auto second = rgbArg(g.data, b);
            const auto t = read<float>(g.data, factor);
            auto* node = g.data->graph.add<MixRGB>();
            assign(*g.data, node->rgb1, first);
            assign(*g.data, node->rgb2, second);
            assign(*g.data, node->factor, t);
            return Value{g.data, &node->rgb};
        }, "a"_a, "b"_a, "factor"_a)
        .def("normal_map", [](PythonShaderGraph& g, py::handle color, py::handle strength,
                              py::handle normal, py::handle tangent) {
            const auto rgb = rgbArg(g.data, color);
            const auto amount = read<float>(g.data, strength);
            const auto n = optionalBinding<Vec3f>(g.data, normal, VertexParameter::normal());
            const auto t = optionalBinding<Vec3f>(g.data, tangent, VertexParameter::tangent());
            auto* node = g.data->graph.add<NormalMap>();
            assign(*g.data, node->rgb, rgb);
            assign(*g.data, node->strength, amount);
            assign(*g.data, node->normal, n);
            assign(*g.data, node->tangent, t);
            return Value{g.data, &node->mappedNormal};
        }, "color"_a, "strength"_a = 1.f, "normal"_a = py::none(), "tangent"_a = py::none())
        .def("bump_map", [](PythonShaderGraph& g, py::handle height, py::handle strength, py::handle distance,
                            py::handle normal, py::handle tangent) {
            const auto h = read<float>(g.data, height);
            const auto s = read<float>(g.data, strength);
            const auto d = read<float>(g.data, distance);
            const auto n = optionalBinding<Vec3f>(g.data, normal, VertexParameter::normal());
            const auto t = optionalBinding<Vec3f>(g.data, tangent, VertexParameter::tangent());
            auto* node = g.data->graph.add<BumpMap>();
            assign(*g.data, node->height, h);
            assign(*g.data, node->strength, s);
            assign(*g.data, node->distance, d);
            assign(*g.data, node->normal, n);
            assign(*g.data, node->tangent, t);
            return Value{g.data, &node->bumpedNormal};
        }, "height"_a, "strength"_a = 1.f, "distance"_a = 1.f, "normal"_a = py::none(), "tangent"_a = py::none())
        .def("camera_position", [](PythonShaderGraph& g) { return Value{g.data, g.data->graph.cameraPos().output}; })
        .def("camera_ray", [](PythonShaderGraph& g) { return Value{g.data, g.data->graph.cameraRay().output}; })
        .def("horizon_plane", &PythonShaderGraph::horizonPlane,
             "Set a horizon vertex output and return the camera ray.")
        .def("skybox", [](PythonShaderGraph& g, py::handle origin, py::handle ray, py::handle groundZ) {
            const auto camera = read<Vec3f>(g.data, origin);
            const auto direction = read<Vec3f>(g.data, ray);
            const auto ground = read<float>(g.data, groundZ);
            auto* node = g.data->graph.add<Skybox>();
            assign(*g.data, node->origin, camera);
            assign(*g.data, node->ray, direction);
            assign(*g.data, node->groundZ, ground);
            return Value{g.data, &node->color};
        }, "origin"_a, "ray"_a, "ground_z"_a = 0.f)
        .def("barycentric", [](PythonShaderGraph& g, bool noPerspective) {
            return Value{g.data, g.data->graph.barycentric(noPerspective)};
        }, "no_perspective"_a = false)
        .def("compile", &PythonShaderGraph::compile, "Compile the graph to a reusable shader program.");

    bindFragments(module, graph);
    programClass
        .def_property_readonly("deferred_pbr", [](const Program& p) { return p.definition.deferredPbr; },
                               "Whether the default G-buffer can represent this material.")
        .def("glsl", [](const Program& p, ShaderType stage) { return p.stage(stage).glsl(); }, "stage"_a)
        .def("spirv", [](const Program& p, ShaderType stage) { return p.stage(stage).spirv(); }, "stage"_a)
        .def("shader", [](const Program& p, ShaderType stage) { return Shader(p.stage(stage)); }, "stage"_a)
        .def("dot_graph", [](const Program& p) { return p.definition.dotGraph(); })
        .def_property_readonly("parameters", [](const Program& p) {
            py::dict result;
            for (const auto& parameter : p.pipeline.parameters)
                result[py::str(parameter.name)] = py::str(parameter.type.baseType);
            return result;
        })
        .def_property_readonly("vertex_inputs", [](const Program& p) {
            py::dict result;
            for (const auto& input : p.definition.vertexInputs)
                result[py::str(input.name)] = py::str(input.type.baseType);
            return result;
        })
        .def_property_readonly("texture_slots", [](const Program& p) { return p.pipeline.textureSlots; })
        .def_property_readonly("blended", [](const Program& p) { return p.definition.blended; },
                               "Whether the fragment color blends over what is behind it.");

    scene.def("add_technique", &addTechnique, "program"_a, "name"_a = "",
              Policy::reference_internal, HF_DOC(hotfish::scene::Scene::addTechnique))
        .def("add_technique", [](Scene& scene, const PythonShaderGraph& graph, std::string name) {
            return addTechnique(scene, graph.compile(), std::move(name));
        }, "graph"_a, "name"_a = "", Policy::reference_internal);
}

} // namespace hotfish::python
