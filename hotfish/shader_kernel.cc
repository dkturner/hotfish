// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <cmath>
#include <hotfish/shader_kernel.hpp>
#include <iomanip>
#include <sstream>

namespace hotfish::shader {
namespace {
using K = ShaderKernel;
using V = K::Value;
using Error = std::invalid_argument;
using std::to_string;
std::string kind(uint32_t width) {
    if (!width || width > 4) throw Error("expected 1 to 4 components");
    return width == 1 ? "float" : "vec" + to_string(width);
}

std::string number(float x) {
    if (!std::isfinite(x)) throw Error("expected a finite value");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::showpoint << std::setprecision(9) << x;
    return out.str();
}

std::string triple(K::Dimensions x) {
    return "(" + to_string(x[0]) + ", " + to_string(x[1]) + ", " + to_string(x[2]) + ")";
}

std::string storageName(size_t i) { return "@storage" + to_string(i) + "@"; }

void replace(std::string& s, const std::string& before, const std::string& after) {
    for (size_t i = 0; (i = s.find(before, i)) != std::string::npos; i += after.size())
        s.replace(i, before.size(), after);
}

std::string common(V& a, V& b) {
    if (a.type == b.type) return a.type;
    if (a.type == "float" && b.type.starts_with("vec")) {
        a.name = b.type + "(" + a.name + ")";
        return b.type;
    }
    if (b.type == "float" && a.type.starts_with("vec")) {
        b.name = a.type + "(" + b.name + ")";
        return a.type;
    }
    throw Error("incompatible shader operands");
}
}  // namespace

K::ShaderKernel(Stage s, Dimensions d, Dimensions l) : stage(s), domain(d), local(l) {
    for (auto triple : {d, l})
        for (auto n : triple)
            if (!n || n > INT32_MAX) throw Error("expected positive 32-bit dimensions");
    scopes.push_back(std::make_shared<int>(0));
}

V K::invocation(uint32_t i) const {
    if (stage != Compute || i > 2) throw Error("expected a compute invocation axis");
    return ref("int", std::string("int(gl_GlobalInvocationID.") + "xyz"[i] + ")");
}

V K::pixel() const {
    if (stage != Fullscreen) throw Error("expected a full-screen shader");
    return ref("vec2", "gl_FragCoord.xy");
}

V K::ref(std::string t, std::string x) const { return {t, x, scopes.back()}; }

V K::literal(float x) const { return ref("float", number(x)); }

V K::integer(int32_t x) const { return ref("int", to_string(x)); }

V K::unsignedInteger(uint32_t x) const { return ref("uint", to_string(x) + "u"); }

V K::boolean(bool value) const { return ref("bool", value ? "true" : "false"); }

V K::member(V v, std::string field) const {
    check(v);
    if (v.type == "HfHit") {
        if (field == "normal" || field == "position" || field == "barycentric" || field == "shadingNormal")
            return ref("vec3", v.name + "." + field);
        if (field == "distance" || field == "instance" || field == "material" || field == "primitive" ||
            field == "hit" || field == "frontFacing")
            return ref("float", v.name + "." + field);
    } else if (v.type == "vec2" || v.type == "vec3" || v.type == "vec4") {
        auto components = std::string_view("xyzw").substr(0, v.type.back() - '0');
        if (field.size() <= 4 && field.find_first_not_of(components) == std::string::npos)
            return ref(kind(field.size()), v.name + "." + field);
    }
    throw Error("unknown " + v.type + " member " + field);
}

V K::unary(std::string op, V v) {
    check(v);
    if (op == "!")
        check(v, "bool");
    else if (op != "-" || v.type == "bool")
        throw Error("invalid unary operator for " + v.type);
    return let(v.type, op + "(" + v.name + ")");
}

V K::builtin(std::string fn, Values args) {
    for (const auto& v : args) check(v);
    auto arity = [&](size_t n) {
        if (args.size() != n) throw Error(fn + " expects " + to_string(n) + " operands");
    };
    auto vector = [](const std::string& t) { return t == "vec2" || t == "vec3" || t == "vec4"; };
    if (vector(fn)) {
        int width = 0;
        for (const auto& v : args) {
            if (v.type == "float")
                ++width;
            else if (vector(v.type))
                width += v.type.back() - '0';
            else
                throw Error("expected floating point vector components");
        }
        if (width != fn.back() - '0') throw Error("invalid component count for " + fn);
        return call(fn, fn, args);
    }
    if (fn == "float" || fn == "int" || fn == "uint") {
        arity(1);
        const auto& t = args.front().type;
        if (t != "float" && t != "int" && t != "uint" && t != "bool") throw Error("expected a scalar to convert");
        return call(fn, fn, args);
    }
    if (fn == "packUnorm4x8") {
        arity(1);
        check(args.front(), "vec4");
        return call(fn, "uint", args);
    }
    if (fn == "normalize" || fn == "length" || fn == "dot" || fn == "cross" || fn == "reflect") {
        arity(fn == "normalize" || fn == "length" ? 1 : 2);
        auto type = args.front().type;
        if (!vector(type) || (fn == "cross" && type != "vec3")) throw Error("invalid vector for " + fn);
        for (const auto& v : args) check(v, type);
        return call(fn, fn == "length" || fn == "dot" ? "float" : type, args);
    }
    if (fn == "clamp" || fn == "mix" || fn == "smoothstep")
        arity(3);
    else if (fn == "min" || fn == "max" || fn == "step" || fn == "pow" || fn == "mod")
        arity(2);
    else if (fn == "exp" || fn == "sin" || fn == "cos" || fn == "sqrt" || fn == "abs" || fn == "floor" ||
             fn == "ceil" || fn == "round" || fn == "fract")
        arity(1);
    else
        throw Error("unsupported shader function " + fn);

    auto type = args.front().type;
    for (const auto& v : args)
        if (v.type != "float") type = v.type;
    if (type == "int" || type == "uint") {
        if (fn == "abs" && type == "uint") return args.front();
        if (fn != "min" && fn != "max" && fn != "clamp" && fn != "abs")
            throw Error(fn + " expects floating point operands");
    } else if (!vector(type) && type != "float")
        throw Error("expected numeric operands");
    for (auto& v : args) {
        if (v.type == "float" && vector(type))
            v = ref(type, type + "(" + v.name + ")");
        else
            check(v, type);
    }
    return call(fn, type, args);
}

void K::check(const Value& v, std::string_view type) const {
    if (std::ranges::find(scopes, v.scope.lock()) == scopes.end())
        throw Error("shader value belongs to another graph or a closed scope");
    if (!type.empty() && v.type != type) throw Error("expected " + std::string(type) + ", got " + v.type);
}

std::string K::name() { return "v" + to_string(++serial); }

void K::emit(std::string line) { lines.push_back(std::string(scopes.size() * 4, ' ') + line + "\n"); }

V K::let(std::string type, std::string x) {
    auto id = name();
    emit(type + " " + id + " = " + x + ";");
    return ref(type, id);
}

V K::call(std::string fn, std::string type, Values values) {
    std::string text = fn + "(";
    bool first = true;
    for (auto& x : values) {
        check(x);
        if (!first) text += ", ";
        text += x.name;
        first = false;
    }
    return let(type, text + ")");
}

V K::binary(std::string op, V a, V b) {
    check(a);
    check(b);
    auto type = common(a, b);
    if (op == "==" || op == "!=" || op == "<" || op == ">" || op == "<=" || op == ">=") {
        if (type.starts_with("vec")) throw Error("expected scalar comparison");
        type = "bool";
    } else if (op == "&&" || op == "||") {
        check(a, "bool");
        check(b, "bool");
    } else if (op == "%" && type != "int" && type != "uint")
        throw Error("use mod for floating point operands");
    return let(type, a.name + " " + op + " " + b.name);
}

V K::condition(V v) {
    if (v.type == "float") return binary("!=", v, literal(0));
    check(v, "bool");
    return v;
}

V K::select(V c, V a, V b) {
    check(a);
    check(b);
    auto type = common(a, b);
    return let(type, condition(c).name + " ? " + a.name + " : " + b.name);
}

V K::uniform(uint32_t width) {
    if (stage == Scene) throw Error("push constants need a standalone graph");
    auto type = kind(width);
    Values parts;
    for (uint32_t i = 0; i < width; i++) parts.push_back(ref("float", "pc.data[" + to_string(constants++) + "]"));
    return width == 1 ? parts.front() : call(type, type, parts);
}

size_t K::bind(tensor::TensorView v, std::string type, ComputeAccess access) {
    if (access != ComputeAccess::read && stage != Compute)
        throw Error("only compute storage supports write and update access");
    auto region = v.region();
    size_t w = type == "vec4" ? 16 : 4;
    if (region.byteOffset % w) throw Error("unaligned shader storage");
    for (size_t i = 0; i < buffers.size(); i++) {
        auto& b = buffers[i];
        auto old = b.view.region();
        if (old.buffer == region.buffer && old.byteOffset == region.byteOffset && type == b.type) {
            if (b.access != access) throw Error("bind storage once with update access for reads and writes");
            return i;
        }
    }
    buffers.push_back({v, type, access, region.byteOffset / w});
    return buffers.size() - 1;
}

size_t K::storage(tensor::TensorView v, ComputeAccess access) {
    auto type = v.dtype();
    if (!v.isPacked() || (type != DType::float32 && type != DType::uint32 && type != DType::int32))
        throw Error("storage needs a contiguous float32, int32 or uint32 tensor");
    return bind(v, type == DType::float32 ? "float" : type == DType::uint32 ? "uint" : "int", access);
}

std::string K::address(size_t i, V index) const {
    check(index, "int");
    return storageName(i) + "[" + to_string(buffers.at(i).offset) + " + " + index.name + "]";
}

V K::load(size_t i, V index) {
    auto& b = buffers.at(i);
    if (b.access == ComputeAccess::write) throw Error("cannot read write-only shader storage");
    return let(b.type, address(i, index));
}

void K::store(size_t i, V index, V value, bool atomic) {
    auto& b = buffers.at(i);
    check(value, b.type);
    if (b.access == ComputeAccess::read) throw Error("cannot write read-only shader storage");
    if (atomic && (b.access != ComputeAccess::readWrite || (b.type != "int" && b.type != "uint")))
        throw Error("atomic additions require integer update storage");
    auto dest = address(i, index);
    emit(atomic ? "atomicAdd(" + dest + ", " + value.name + ");" : dest + " = " + value.name + ";");
}

V K::field(tensor::TensorView v, Bounds bounds) {
    auto shape = v.shape(), s = v.strides();
    if (v.dtype() != DType::float32 || (shape.size() != 3 && shape.size() != 4))
        throw Error("a field needs a float32 tensor shaped (z, y, x[, channels])");
    auto channels = shape.size() == 3 ? 1 : shape[3];
    auto type = kind(channels);
    auto [lo, hi] = bounds;
    for (int i = 0; i < 3; i++)
        if (!(lo[i] < hi[i])) throw Error("expected finite ordered field bounds");
    bool packed = channels == 4 && s[3] == 1 && v.region().byteOffset % 16 == 0 && (s[0] | s[1] | s[2]) % 4 == 0;
    auto slot = bind(v, packed ? "vec4" : "float", ComputeAccess::read);
    int unit = packed ? 4 : 1;
    auto corner = [&](std::string x, std::string y, std::string z) {
        auto at = storageName(slot) + "[" + to_string(buffers[slot].offset) + "+" + x + ".x*" + to_string(s[2] / unit) +
                  "+" + y + ".y*" + to_string(s[1] / unit) + "+" + z + ".z*" + to_string(s[0] / unit);
        if (packed || channels == 1) return at + "]";
        std::string result = type + "(";
        for (uint32_t i = 0; i < channels; i++) result += (i ? ", " : "") + at + "+" + to_string(i * s[3]) + "]";
        return result + ")";
    };
    auto vec = [](auto v) { return "vec3(" + number(v[0]) + "," + number(v[1]) + "," + number(v[2]) + ")"; };
    auto id = "@block@sample" + name();
    auto row = [&](auto y, auto z) { return "mix(" + corner("a", y, z) + "," + corner("b", y, z) + ",t.x)"; };
    helpers += type + " " + id + "(vec3 p) {\n    const ivec3 last = ivec3" +
               triple({shape[2] - 1, shape[1] - 1, shape[0] - 1}) + ";\n    vec3 v = clamp((p-" + vec(lo) + ")/(" +
               vec(hi) + "-" + vec(lo) +
               "),0.,1.)*vec3(last);\n"
               "    ivec3 a=ivec3(v), b=min(a+1,last);\n    vec3 t=fract(v);\n    return mix(mix(" +
               row("a", "a") + "," + row("b", "a") + ",t.y),mix(" + row("a", "b") + "," + row("b", "b") +
               ",t.y),t.z);\n}\n";
    return ref(type, id);
}

V K::sample(V f, V p) {
    check(f);
    check(p, "vec3");
    return call(f.name, f.type, {p});
}

V K::useScene(std::shared_ptr<RayScene> rays, uint32_t mask) {
    if (!rays || (scene && scene != rays)) throw Error("all queries in a shader must use the same ray scene");
    if (mask > 255) throw Error("expected an 8-bit visibility mask");
    scene = rays;
    return ref("uint", to_string(mask) + "u");
}

V K::trace(std::shared_ptr<RayScene> rays, V o, V d, V a, V b, uint32_t mask) {
    check(o, "vec3");
    check(d, "vec3");
    check(a, "float");
    check(b, "float");
    return call("hfTrace", "HfHit", {o, d, a, b, useScene(rays, mask)});
}

V K::visible(std::shared_ptr<RayScene> rays, V o, V t, V epsilon, uint32_t mask) {
    check(o, "vec3");
    check(t, "vec3");
    check(epsilon, "float");
    return call("hfVisible", "float", {o, t, epsilon, useScene(rays, mask)});
}

V K::refract(V d, V n, V eta) {
    check(d, "vec3");
    check(n, "vec3");
    check(eta, "float");
    return call("refract", "vec3", {d, n, eta});
}

V K::fresnel(V c, V a, V b) {
    check(c, "float");
    check(a, "float");
    check(b, "float");
    auto f = binary("/", binary("-", a, b), binary("+", a, b));
    auto k = binary("-", literal(1), call("clamp", "float", {c, literal(0), literal(1)}));
    return call("mix", "float", {binary("*", f, f), literal(1), call("pow", "float", {k, literal(5)})});
}

void K::begin(std::string header) {
    emit(header + " {");
    scopes.push_back(std::make_shared<int>(0));
}

void K::beginWhen(V c) { begin("if (" + condition(c).name + ")"); }

void K::end() {
    if (scopes.size() == 1) throw Error("no open scope");
    scopes.pop_back();
    emit("}");
}

void K::forRange(V start, V stop, const std::function<void(V)>& body) {
    check(start, "int");
    check(stop, "int");
    auto id = name();
    begin("for (int " + id + "=" + start.name + "; " + id + "<" + stop.name + "; ++" + id + ")");
    try {
        body(ref("int", id));
    } catch (...) {
        end();
        throw;
    }
    end();
}

K::Values K::branch(V test, const std::function<Values()>& yes, const std::function<Values()>& no) {
    auto at = lines.size();
    Values result;
    beginWhen(test);
    try {
        for (auto& v : yes()) {
            check(v);
            auto id = name();
            lines.insert(lines.begin() + at, std::string(4 * (scopes.size() - 1), ' ') + v.type + " " + id + ";\n");
            emit(id + " = " + v.name + ";");
            result.push_back({v.type, id, scopes[scopes.size() - 2]});
        }
        end();
        begin("else");
        auto right = no();
        if (right.size() != result.size()) throw Error("branch results changed structure");
        for (size_t i = 0; i < right.size(); i++) {
            check(right[i], result[i].type);
            emit(result[i].name + " = " + right[i].name + ";");
        }
    } catch (...) {
        end();
        throw;
    }
    end();
    return result;
}

K::Values K::iterate(Values state, uint32_t limit, const Body& body, const Condition& test) {
    if (limit > INT32_MAX) throw Error("expected a nonnegative 32-bit iteration limit");
    for (auto& v : state) {
        check(v);
        v = let(v.type, v.name);
    }
    auto id = name();
    begin("for (int " + id + "=0; " + id + "<" + to_string(limit) + "; ++" + id + ")");
    try {
        Values current;
        for (auto& v : state) current.push_back(ref(v.type, v.name));
        if (test) emit("if (!" + condition(test(current)).name + ") break;");
        auto next = body(current);
        if (next.size() != state.size()) throw Error("loop state changed structure");
        // Read every right-hand side before overwriting any loop variable.
        for (size_t i = 0; i < state.size(); i++) {
            check(next[i], state[i].type);
            next[i] = let(next[i].type, next[i].name);
        }
        for (size_t i = 0; i < state.size(); i++) emit(state[i].name + " = " + next[i].name + ";");
    } catch (...) {
        end();
        throw;
    }
    end();
    return state;
}

void K::fragment(V value) {
    if (stage != Fullscreen || !color.empty() || scopes.size() != 1)
        throw Error("expected a single top-level full-screen fragment output");
    check(value, "vec4");
    color = value.name;
}

std::string K::glsl() const {
    if (stage == Scene || scopes.size() != 1) throw Error("expected a complete standalone shader");
    std::string prefix = scene ? "#version 460\n" + scene->glsl(0, buffers.size()) : "#version 450\n";
    if (constants)
        prefix += "layout(push_constant) uniform Constants { float data[" + to_string(constants) + "]; } pc;\n";
    std::string body = helpers + "void main() {\n";
    if (stage == Compute) {
        prefix += "layout(local_size_x=" + to_string(local[0]) + ", local_size_y=" + to_string(local[1]) +
                  ", local_size_z=" + to_string(local[2]) + ") in;\n";
        body += "    if (any(greaterThanEqual(gl_GlobalInvocationID, uvec3" + triple(domain) + "))) return;\n";
    } else {
        if (color.empty()) throw Error("missing full-screen fragment output");
        prefix += "layout(location=0) out vec4 color;\n";
    }
    for (auto& line : lines) body += line;
    if (!color.empty()) body += "    color = " + color + ";\n";
    for (size_t i = 0; i < buffers.size(); i++) {
        auto& b = buffers[i];
        auto id = to_string(i);
        auto qualifier = b.access == ComputeAccess::read    ? "readonly"
                         : b.access == ComputeAccess::write ? "writeonly"
                                                            : "";
        prefix += "layout(std430, binding=" + id + ") " + qualifier + " buffer Input" + id + " { " + b.type + " data" +
                  id + "[]; };\n";
        replace(body, storageName(i), "data" + id);
    }
    replace(body, "@block@", "hf_");
    return prefix + body + "}\n";
}

V K::argument(std::string t) {
    if (stage != Scene) throw Error("expected a material shader");
    auto id = "arg" + to_string(args.size());
    args.push_back(t);
    return ref(t, id);
}

ShaderBlock* K::block(ShaderGraph& g, const std::vector<AbstractOutput*>& inputs, const Values& outputs) const {
    if (stage != Scene || scopes.size() != 1 || inputs.size() != args.size() || outputs.empty())
        throw Error("invalid fragment block");
    std::string body;
    for (auto& line : lines) body += line;
    for (size_t i = 0; i < outputs.size(); i++) {
        auto& v = outputs[i];
        check(v);
        body += "    " + v.type + " out" + to_string(i) + " = " + v.name + ";\n";
    }
    auto node = g.add<ShaderBlock>(body, helpers);
    node->scene = scene;
    for (auto& b : buffers) node->bind(*b.view.region().buffer, b.type);
    auto declare = [&](const std::string& t, bool argument) {
        auto add = [&]<class T>() {
            if (argument)
                node->argument<T>();
            else
                node->result<T>();
        };
        if (t == "float")
            add.template operator()<float>();
        else if (t == "vec2")
            add.template operator()<linalg::Vec2f>();
        else if (t == "vec3")
            add.template operator()<linalg::Vec3f>();
        else if (t == "vec4")
            add.template operator()<linalg::Vec4f>();
        else
            throw Error("expected float or vector fragment values");
    };
    for (size_t i = 0; i < args.size(); i++) {
        if (!inputs[i]) throw Error("invalid fragment input");
        declare(args[i], true);
        g.link(inputs[i], node->inputs().back());
    }
    for (auto& v : outputs) declare(v.type, false);
    return node;
}

KernelProgram K::compile(ResourceGroup& device, Target target) const {
    KernelProgram p;
    p.constantBytes = 4 * constants;
    auto source = glsl();
    auto add = [&](Buffer& b, ComputeAccess access) { p.bindings.push_back({{&b, 0, b.size()}, access}); };
    for (auto& b : buffers) add(*b.view.region().buffer, b.access);
    if (scene) add(scene->buffer(), ComputeAccess::read);
    if (stage == Compute) {
        if (target.index()) throw Error("compute shaders do not take a render target");
        p.compute =
            device.addComputePipeline(Shader::compile(source, ShaderType::compute), p.bindings.size(), p.constantBytes);
        for (int i = 0; i < 3; i++) p.groups[i] = 1 + (domain[i] - 1) / local[i];
    } else {
        auto builder = device.addPipeline();
        builder->vertexShader(
            "#version 450\nvoid main(){vec2 "
            "uv=vec2((gl_VertexIndex<<1)&2,gl_VertexIndex&2);gl_Position=vec4(2.*uv-1.,0.,1.);}\n");
        builder->fragmentShader(source);
        if (!p.bindings.empty()) {
            auto layout = device.addDescriptorSet();
            for (auto& b : p.bindings) layout->addData(b.region.buffer, b.region.byteSize, 0);
            p.descriptors = layout->create();
            builder->addDescriptorSet(p.descriptors);
        }
        if (constants) builder->addPushConstants(p.constantBytes);
        builder->depthTest(false);
        builder->backfaceCull(false);
        std::visit(
            [&](auto t) {
                if constexpr (std::is_same_v<decltype(t), std::monostate>) {
                    auto window = dynamic_cast<Window*>(&device);
                    if (!window) throw Error("full-screen shader requires a render target");
                    p.graphics = builder->attach(window);
                } else {
                    if (!t) throw Error("expected a render target");
                    p.graphics = builder->attach(t);
                }
            },
            target);
    }
    return p;
}

void KernelProgram::run(Device& d, std::span<const std::byte> bytes) const {
    if (!compute || bytes.size() != constantBytes) throw Error("expected compute shader and matching push constants");
    d.dispatch({compute, bindings, bytes, groups});
}

void KernelProgram::append(tensor::Sequence& seq, std::span<const std::byte> bytes) const {
    if (!compute || bytes.size() != constantBytes) throw Error("expected compute shader and matching push constants");
    seq.appendDispatch(*compute, bindings, groups, bytes);
}

void KernelProgram::draw(DrawContext& frame, std::span<const std::byte> bytes) const {
    if (!graphics || bytes.size() != constantBytes)
        throw Error("expected full-screen shader and matching push constants");
    frame.pipeline(graphics);
    if (descriptors) frame.descriptorSet(0, descriptors);
    if (constantBytes) frame.pushConstants(reinterpret_cast<const char*>(bytes.data()), bytes.size(), 0);
    frame.drawVertices(3);
}
}  // namespace hotfish::shader
