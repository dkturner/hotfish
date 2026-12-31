// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iomanip>
#include <list>
#include <sstream>
#include <source_location>
#include <queue>
#include <ranges>

#define HOTFISH_SAUCE
#include "common.hpp"
#include "debug.hpp"
#include <hotfish/shadergraph.hpp>
#include "fragment.hpp"
#include <hotfish/ray.hpp>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>

using namespace glslang;

#define EMBEDDED_STRING(filename, variable) \
    extern "C" uint8_t filename##_data[]; extern "C" unsigned filename##_size; \
    const std::string_view variable = std::string_view(reinterpret_cast<const char*>(filename##_data), filename##_size);

EMBEDDED_STRING(shaders_preamble_vert, VertexPreamble)
EMBEDDED_STRING(shaders_preamble_frag, FragmentPreamble)
EMBEDDED_STRING(shaders_procedural_glsl, ProceduralFunctions)
EMBEDDED_STRING(hsv_glsl, HsvFunctions)

class ShaderCompiler;

class ProgramLinker {
private:    
    TProgram program;
    EShLanguage language;

    friend class ShaderCompiler;
    friend class ShaderCompilerProvider;
    ProgramLinker(EShLanguage language) : language(language) { }

    void addOutput(ShaderCompiler* compiler);

public:
    std::vector<uint32_t> link() {
        EShMessages messages = (EShMessages)(EShMsgDefault | EShMsgVulkanRules | EShMsgSpvRules);
        if (!program.link(messages))
            throw hotfish::ShaderCompileError(program.getInfoLog());
        std::vector<uint32_t> spirv;
        GlslangToSpv(*program.getIntermediate(language), spirv);
        return spirv;
    }
};

class ShaderCompiler {
private:
    TShader shader;
    EShLanguage language;
    TBuiltInResource resources;

    friend class ProgramLinker;
    friend class ShaderCompilerProvider;
    ShaderCompiler(EShLanguage language) : shader(language), language(language), resources() {
        shader.setEnvInput(EShSourceGlsl, language, EShClientVulkan, EShTargetVulkan_1_3);
        shader.setEnvClient(EShClientVulkan, EShTargetVulkan_1_3);
        // Newer glslang emits a shader-demote capability for fragment discard at SPIR-V 1.6.
        // SPIR-V 1.5 keeps discard available on devices without that optional feature.
        shader.setEnvTarget(EShTargetSpv, language == EShLangFragment ? EShTargetSpv_1_5 : EShTargetSpv_1_6);
        resources.maxLights = 32;
        resources.maxClipPlanes = 6;
        resources.maxTextureUnits = 32;
        resources.maxTextureCoords = 32;
        resources.maxVertexAttribs = 64;
        resources.maxVertexUniformComponents = 4096;
        resources.maxVaryingFloats = 64;
        resources.maxVertexTextureImageUnits = 32;
        resources.maxCombinedTextureImageUnits = 80;
        resources.maxTextureImageUnits = 32;
        resources.maxFragmentUniformComponents = 4096;
        resources.maxDrawBuffers = 32;
        resources.maxVertexUniformVectors = 128;
        resources.maxVaryingVectors = 8;
        resources.maxFragmentUniformVectors = 16;
        resources.maxVertexOutputVectors = 16;
        resources.maxFragmentInputVectors = 15;
        resources.minProgramTexelOffset = -8;
        resources.maxProgramTexelOffset = 7;
        resources.maxClipDistances = 8;
        resources.maxComputeWorkGroupCountX = 65535;
        resources.maxComputeWorkGroupCountY = 65535;
        resources.maxComputeWorkGroupCountZ = 65535;
        resources.maxComputeWorkGroupSizeX = 1024;
        resources.maxComputeWorkGroupSizeY = 1024;
        resources.maxComputeWorkGroupSizeZ = 64;
        resources.maxComputeUniformComponents = 1024;
        resources.maxComputeTextureImageUnits = 16;
        resources.maxComputeImageUniforms = 8;
        resources.maxComputeAtomicCounters = 8;
        resources.maxComputeAtomicCounterBuffers = 1;
        resources.maxVaryingComponents = 60;
        resources.maxVertexOutputComponents = 64;
        resources.maxGeometryInputComponents = 64;
        resources.maxGeometryOutputComponents = 128;
        resources.maxFragmentInputComponents = 128;
        resources.maxImageUnits = 8;
        resources.maxCombinedImageUnitsAndFragmentOutputs = 8;
        resources.maxCombinedShaderOutputResources = 8;
        resources.maxImageSamples = 0;
        resources.maxVertexImageUniforms = 0;
        resources.maxTessControlImageUniforms = 0;
        resources.maxTessEvaluationImageUniforms = 0;
        resources.maxGeometryImageUniforms = 0;
        resources.maxFragmentImageUniforms = 8;
        resources.maxCombinedImageUniforms = 8;
        resources.maxGeometryTextureImageUnits = 16;
        resources.maxGeometryOutputVertices = 256;
        resources.maxGeometryTotalOutputComponents = 1024;
        resources.maxGeometryUniformComponents = 1024;
        resources.maxGeometryVaryingComponents = 64;
        resources.maxTessControlInputComponents = 128;
        resources.maxTessControlOutputComponents = 128;
        resources.maxTessControlTextureImageUnits = 16;
        resources.maxTessControlUniformComponents = 1024;
        resources.maxTessControlTotalOutputComponents = 4096;
        resources.maxTessEvaluationInputComponents = 128;
        resources.maxTessEvaluationOutputComponents = 128;
        resources.maxTessEvaluationTextureImageUnits = 16;
        resources.maxTessEvaluationUniformComponents = 1024;
        resources.maxTessPatchComponents = 120;
        resources.maxPatchVertices = 32;
        resources.maxTessGenLevel = 64;
        resources.maxViewports = 16;
        resources.maxVertexAtomicCounters = 0;
        resources.maxTessControlAtomicCounters = 0;
        resources.maxTessEvaluationAtomicCounters = 0;
        resources.maxGeometryAtomicCounters = 0;
        resources.maxFragmentAtomicCounters = 8;
        resources.maxCombinedAtomicCounters = 8;
        resources.maxAtomicCounterBindings = 1;
        resources.maxVertexAtomicCounterBuffers = 0;
        resources.maxTessControlAtomicCounterBuffers = 0;
        resources.maxTessEvaluationAtomicCounterBuffers = 0;
        resources.maxGeometryAtomicCounterBuffers = 0;
        resources.maxFragmentAtomicCounterBuffers = 1;
        resources.maxCombinedAtomicCounterBuffers = 1;
        resources.maxAtomicCounterBufferSize = 16384;
        resources.maxTransformFeedbackBuffers = 4;
        resources.maxTransformFeedbackInterleavedComponents = 64;
        resources.maxCullDistances = 8;
        resources.maxCombinedClipAndCullDistances = 8;
        resources.maxSamples = 4;
        resources.maxMeshOutputVerticesNV = 256;
        resources.maxMeshOutputPrimitivesNV = 512;
        resources.maxMeshWorkGroupSizeX_NV = 32;
        resources.maxMeshWorkGroupSizeY_NV = 1;
        resources.maxMeshWorkGroupSizeZ_NV = 1;
        resources.maxTaskWorkGroupSizeX_NV = 32;
        resources.maxTaskWorkGroupSizeY_NV = 1;
        resources.maxTaskWorkGroupSizeZ_NV = 1;
        resources.maxMeshViewCountNV = 4;

        resources.limits.nonInductiveForLoops = 1;
        resources.limits.whileLoops = 1;
        resources.limits.doWhileLoops = 1;
        resources.limits.generalUniformIndexing = 1;
        resources.limits.generalAttributeMatrixVectorIndexing = 1;
        resources.limits.generalVaryingIndexing = 1;
        resources.limits.generalSamplerIndexing = 1;
        resources.limits.generalVariableIndexing = 1;
        resources.limits.generalConstantMatrixVectorIndexing = 1;
    }

public:
    void compile(const std::vector<std::string>& texts) {
        std::vector<const char*> str;
        std::vector<int> len;
        str.reserve(texts.size());
        len.reserve(texts.size());
        for (int i = 0; i < texts.size(); ++ i) {
            str.push_back(texts[i].c_str());
            len.push_back(texts[i].size());
        }
        shader.setStringsWithLengths(str.data(), len.data(), texts.size());
        EShMessages messages = (EShMessages)(EShMsgDefault | EShMsgVulkanRules | EShMsgSpvRules);
        if (!shader.parse(&resources, 100, false, messages)) {
            auto log = shader.getInfoLog();
            int size = 0;
            for (auto& t: texts) size += t.size();
            std::string code;
            code.reserve(size);
            for (auto& t: texts) code += t;
            throw hotfish::ShaderCompileError(log, code);
        }
    }

    template <typename... Args>
    void compile(Args... source) {
        std::array<std::string_view, sizeof...(source)> sv = { source... };
        std::array<const char*, sizeof...(source)> ss;
        std::array<int, sizeof...(source)> ll;
        for (int i = 0; i < sizeof...(source); ++ i) {
            ss[i] = sv[i].data();
            ll[i] = sv[i].size();
        }
        shader.setStringsWithLengths(ss.data(), ll.data(), sizeof...(source));
        EShMessages messages = (EShMessages)(EShMsgDefault | EShMsgVulkanRules | EShMsgSpvRules);
        if (!shader.parse(&resources, 100, false, messages)) {
            auto log = shader.getInfoLog();
            throw hotfish::ShaderCompileError(log);
        }
    }

    std::vector<uint32_t> link() {
        ProgramLinker linker(language);
        linker.addOutput(this);
        return linker.link();
    }
};

void ProgramLinker::addOutput(ShaderCompiler* compiler) {
    program.addShader(&compiler->shader);
}

class ShaderCompilerProvider {
private:
    ShaderCompilerProvider() {
        glslang::InitializeProcess();
    }
    ~ShaderCompilerProvider() {
        glslang::FinalizeProcess();
    }
    ShaderCompilerProvider(const ShaderCompilerProvider&) = delete;
    ShaderCompilerProvider(ShaderCompilerProvider&&) = delete;
    ShaderCompilerProvider& operator=(const ShaderCompilerProvider&) = delete;
    ShaderCompilerProvider& operator=(ShaderCompilerProvider&&) = delete;

    ShaderCompiler build(hotfish::ShaderType type) {
        switch (type) {
            case hotfish::ShaderType::compute:
                return ShaderCompiler(EShLangCompute);
            case hotfish::ShaderType::fragment:
                return ShaderCompiler(EShLangFragment);
            case hotfish::ShaderType::vertex:
                return ShaderCompiler(EShLangVertex);
            case hotfish::ShaderType::geometry:
                return ShaderCompiler(EShLangGeometry);
            case hotfish::ShaderType::tesselationControl:
                return ShaderCompiler(EShLangTessControl);
            case hotfish::ShaderType::tesselationEvaluation:
                return ShaderCompiler(EShLangTessEvaluation);
            default:
                throw hotfish::ShaderCompileError("invalid shader type");
        }
    }

public:
    static ShaderCompiler glsl(hotfish::ShaderType type) {
        static ShaderCompilerProvider instance;
        return instance.build(type);
    }
};

namespace hotfish {

HOTFISH_PUBLIC Shader::Shader(const std::istream& stream) {
    std::ostringstream ss;
    ss << stream.rdbuf();
    const std::string& str = ss.str();
    if ((str.length() & 3) != 0)
        throw std::runtime_error(
            "shader binary length must be a multiple of four");
    fromBytes(str.data(), str.length());
}

HOTFISH_PUBLIC Shader Shader::fromFile(std::string_view filename) {
    std::ifstream file(filename.data(), std::ios::in | std::ios::binary);
    if (file.rdstate() & std::ios_base::failbit)
        throw std::runtime_error("file not found");
    return Shader(file);
}

HOTFISH_PUBLIC Shader Shader::compile(std::string_view source, ShaderType type) {
    auto shader = ShaderCompilerProvider::glsl(type);
    shader.compile(source);
    return shader.link();
}

inline std::ostream& operator <<(std::ostream& s, const GLSLType& t) {
    s << t.baseType;
    for (auto d : t.arrayDims)
        s << "[" << d << "]";
    return s;
}

static std::size_t baseAlign(std::string_view gltype) {
    static std::unordered_map<std::string_view, std::size_t> m = {
        { "float", 4 }, { "int", 4 }, { "uint", 4 }, { "bool", 4 },
        { "vec2", 8 }, { "vec3", 16 }, { "vec4", 16 },
        { "ivec2", 8 }, { "ivec3", 16 }, { "mat3", 16 }, { "mat4", 16 }
    };
    auto it = m.find(gltype);
    if (it == m.end()) throw std::logic_error("invalid gltype " + std::string(gltype));
    return it->second;
}

static inline std::size_t roundUp(std::size_t size, std::size_t alignment) {
    return (size + alignment - 1) & ~(alignment - 1);
}

std::size_t StructureLayout::sizeOf(int index) const {
    const auto& type = m_defs[index].type;
    const auto element = GLSLType{type.baseType, {}};
    auto size = element.baseType == "mat3" ? 48 : element.size();
    if (!type.arrayDims.empty())
        size = roundUp(size, baseAlign(element.baseType));
    for (auto dim : type.arrayDims)
        size *= dim;
    return size;
}

void StructureLayout::add(const GLSLType& type, std::string_view name) {
    const auto offset = roundUp(m_offsets.back(), baseAlign(type.baseType));
    m_defs.emplace_back(type, name);
    m_offsets.back() = offset;
    m_offsets.push_back(offset + sizeOf(size() - 1));
    m_bytesize = roundUp(m_offsets.back(), 16);
}

void StructureLayout::optimize() {
    // TODO: reorder parameters for optimal GLSL layout
}

void DynamicGLSLStructArray::copyFrom(const DynamicGLSLStructArray& other) {
    n = other.size();
    m_data.resize(layout.byteSize() * n);
    for (int i = 0; i < layout.size(); ++i) {
        for (int j = 0; j < other.layout.size(); ++j) {
            if (layout[i] == other.layout[j]) {
                size_t dofs = layout.offsetOf(i);
                size_t sofs = other.layout.offsetOf(j);
                const size_t dstride = layout.byteSize();
                const size_t sstride = other.layout.byteSize();
                const size_t m = layout.sizeOf(i);
                for (int k = 0; k < n; ++k) {
                    std::memcpy(m_data.data() + dofs, other.m_data.data() + sofs, m);
                    dofs += dstride;
                    sofs += sstride;
                }
                break;
            }
        }
    }
}


namespace shader {

using Node = AbstractShaderNode;
using SymbolMap = std::unordered_map<AbstractOutput*, std::string>;

static thread_local Node* contextNode;

template <typename T>
inline bool contains(const std::vector<T>& items, const T& item) {
    return std::find(items.begin(), items.end(), item) != items.end();
}

template <typename T>
inline int index(const std::vector<T>& items, const T& item) {
    return std::distance(items.begin(), std::find(items.begin(), items.end(), item));
}

HOTFISH_PUBLIC AbstractShaderNode::AbstractShaderNode(AbstractNodeContainer* graph, std::string_view name) {
    this->graph = graph;
    this->nodeName = name;
    contextNode = this;
}

HOTFISH_PUBLIC Node* AbstractShaderNode::context() {
    return contextNode;
}

static inline std::string repr(std::string_view prefix, std::string_view fname) {
    std::stringstream s;
    if (prefix.size() > 0)
        s << prefix << '_';
    for (auto ch : fname) {
        if ('a' <= ch && ch <= 'z' || 'A' <= ch && ch <= 'Z' || '0' <= ch && ch <= '9')
            s << ch;
        else if (ch == ' ')
            s << "__";
        else
            s << "_" << std::hex << std::setw(2) << std::setfill('0') << int(ch);
    }
    return s.str();
}

std::string floatRepr(float x) {
    // Handle special cases first
    if (std::isinf(x)) {
        return x > 0 ? "1.0/0.0" : "-1.0/0.0";  // GLSL-valid infinities
    }
    if (std::isnan(x)) {
        // Decimal NaN literal isn’t a thing in GLSL; see section 2 below for bitcasting.
        // For now, choose a canonical quiet NaN via bitcast helper in GLSL:
        return "uintBitsToFloat(0x7fc00000u)";
    }

    constexpr int digits = std::numeric_limits<float>::max_digits10;  // usually 9

    // Use general format with enough digits to guarantee round-trip
    std::string s = std::format("{:.{}g}", x, digits);

    // GLSL requires a decimal point or exponent for a *float* literal.
    // "1" is an int literal, "1.0" or "1e0" is float.
    if (s.find_first_of(".eE") == std::string::npos) {
        s += ".0";
    }

    return s;
}

class CodeGen : public AbstractShaderNodeVisitor {
public:
    std::ostream& str;
    const std::vector<Node*>& nodes;
    const std::vector<StageTransitionNode*>& transitions;
    std::unordered_map<AbstractOutput*, std::string>& symtab;
    std::string_view cameraUniform;
    std::set<std::string> requirements;
    bool samplesTextures = false;
    bool usesProcedural = false;
    bool usesHsv = false;

    static inline bool emit_lit(std::ostream& s, Input<Vec2f>* in) noexcept {
        if (in == nullptr) return false;
        const auto& v = in->defaultValue();
        s << "vec2(" << floatRepr(v.x) << "," << floatRepr(v.y) << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<Vec3f>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << "vec3(" << floatRepr(v.x) << "," << floatRepr(v.y) << "," << floatRepr(v.z) << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<Vec4f>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << "vec4(" << floatRepr(v.x) << "," << floatRepr(v.y) << ","
          << floatRepr(v.z) << "," << floatRepr(v.w) << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<RGB>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << "vec3(" << floatRepr(v.r) << "," << floatRepr(v.g) << "," << floatRepr(v.b) << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<RGBA>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << "vec4(" << floatRepr(v.r) << "," << floatRepr(v.g) << ","
          << floatRepr(v.b) << "," << floatRepr(v.a) << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<float>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << floatRepr(v);
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<int>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << v;
        return true;
    }

    static std::ostream& literal(std::ostream& s, AbstractInput& in) {
        if (emit_lit(s, dynamic_cast<Input<Vec2f>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<Vec3f>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<Vec4f>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<RGB>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<RGBA>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<float>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<int>*>(&in))) return s;
        throw std::logic_error("not implemented");
    }

    struct InputStreamer {
        CodeGen* cg;
        AbstractInput& in;
        InputStreamer(CodeGen* cg, AbstractInput& in) : cg(cg), in(in) {}
        friend inline std::ostream& operator << (std::ostream& s, const InputStreamer& me) {
            auto src = me.in.source();
            if (src != nullptr) return s << me.cg->symtab[src];
            //if (me.in.binding() != nullptr) return s << repr("b", me.in.binding()->name());
            return literal(s, me.in);
        }
    };

    InputStreamer input(AbstractInput& in) { return InputStreamer(this, in); }

    struct DeclStreamer {
        CodeGen* cg;
        AbstractOutput* out;
        friend inline std::ostream& operator << (std::ostream& s, const DeclStreamer& me) {
            return s << "const " << me.out->glType() << " " << me.cg->symtab[me.out];
        }
    };

    DeclStreamer declare(AbstractOutput* output) { return DeclStreamer(this, output); }

    CodeGen(std::ostream& str, const std::vector<Node*>& nodes,
            const std::vector<StageTransitionNode*>& transitions,
            std::unordered_map<AbstractOutput*, std::string>& symtab, std::string_view cameraUniform)
        : str(str), nodes(nodes), transitions(transitions), symtab(symtab), cameraUniform(cameraUniform) {}

    void visit(TextureSample* node) override {
        if (!node->rgba.isConnected()) return;
        samplesTextures = true;
        str << declare(&node->rgba) << " = (" << input(node->image) << " < 0 ? "
            << input(node->defaultColor) << " : sampleSceneTexture("
            << input(node->image) << ", " << input(node->uv) << "));"
            << std::endl;
    }
    void visit(NormalMap* node) override {
        using Convention = NormalMap::Convention;
        if (node->uv.source() || node->signedTangent.source()) {
            str << declare(&node->mappedNormal) << " = tangentSpaceNormal(xVertexPosition, ";
            if (node->normal.source()) str << input(node->normal);
            else str << "geometricNormal(xVertexPosition, mat3(pc.model))";
            str << ", " << input(node->signedTangent) << ", mat3(pc.model), "
                << input(node->uv) << ", " << input(node->rgb) << ", " << input(node->strength)
                << (node->convention == Convention::Standard ? ", false" : ", true")
                << (node->convention == Convention::BlenderDirectX ? ", true" : ", false") << ");\n";
            return;
        }
        str << declare(&node->mappedNormal) << " = normalMap("
            << input(node->rgb) << ", " << input(node->normal) << ", "
            << input(node->tangent) << ", " << input(node->strength) << ");"
            << std::endl;
    }
    void visit(BumpMap* node) override {
        str << declare(&node->bumpedNormal) << " = bumpMap("
            << input(node->height) << ", xVertexPosition, " << input(node->normal) << ", "
            << input(node->tangent) << ", " << input(node->strength) << ", " 
            << input(node->distance) << ");" << std::endl;
    }
    void visit(FragmentOp* node) override {
        auto* result = node->outputs().front();
        if (node->kind == FragmentOp::Variable) {
            str << declare(result) << " = " << node->function << ";\n";
            return;
        }
        if (node->kind != FragmentOp::Function) throw ShaderCompileError("unscoped light operation");
        str << declare(result) << " = " << node->function << "(";
        bool first = true;
        for (auto* arg : node->inputs()) {
            if (!first) str << ", ";
            str << input(*arg);
            first = false;
        }
        str << ");\n";
    }

    // A G-buffer or shadow pass only needs the inputs of the material, not
    // its expanded lighting branch. Preserve any nodes shared with coverage.
    std::set<Node*> surfaceNodes() const {
        std::set<Node*> live;
        for (auto* n : std::views::reverse(nodes)) {
            if (!dynamic_cast<FragmentOutput*>(n) && !live.contains(n)) continue;
            live.insert(n);
            auto* m = dynamic_cast<PhysicallyBasedMaterial*>(n);
            for (auto* pin : n->inputs()) {
                if (m && pin == &m->lighting) continue;
                if (auto* src = pin->source()) live.insert(src->node());
            }
        }
        return live;
    }

    // Propagate light dependencies in topological order. Emit a reduction's
    // local DAG only once all captured fragment expressions are available.
    void fragmentBody() {
        std::unordered_map<Node*, FragmentOp*> scopes;
        std::unordered_map<FragmentOp*, std::vector<Node*>> bodies;
        const auto surfaces = surfaceNodes();
        bool lightingOnly = false;
        for (auto* node : nodes) {
            const bool needsLighting = !surfaces.contains(node);
            if (lightingOnly != needsLighting) {
                lightingOnly = needsLighting;
                str << (lightingOnly ? "#if !defined(HOTFISH_CASTER) && !defined(HOTFISH_GBUFFER)\n" : "#endif\n");
            }
            auto* op = dynamic_cast<FragmentOp*>(node);
            FragmentOp* scope = nullptr;
            for (auto* arg : node->inputs()) {
                if (!arg->source()) continue;
                auto it = scopes.find(arg->source()->node());
                if (it == scopes.end()) continue;
                if (scope && scope != it->second)
                    throw ShaderCompileError("cannot combine samples from different light scopes");
                scope = it->second;
            }
            if (op && op->kind == FragmentOp::Light) {
                if (scope) throw ShaderCompileError("a light sample cannot depend on another light");
                scopes[node] = op;
            } else if (op && op->kind == FragmentOp::Sum) {
                if (!scope) throw ShaderCompileError("light sum without a sample");
                auto sum = symtab.at(op->outputs().front());
                str << "vec3 " << sum << " = vec3(0.0);\n"
                    << "for (int hfIndex = 0; hfIndex < hfLightCount(); ++hfIndex) {\n";
                for (auto* out : scope->outputs()) str << out->glType() << " " << symtab.at(out) << ";\n";
                str << "if (!hfSampleLight(hfIndex, xVertexPosition, " << input(*scope->inputs()[0]);
                for (auto* out : scope->outputs()) str << ", " << symtab.at(out);
                str << ")) continue;\n";
                for (auto* local : bodies[scope]) local->receive(this);
                str << sum << " += " << input(*op->inputs()[1]) << ";\n}\n";
            } else if (scope) {
                if (dynamic_cast<FragmentOutput*>(node) || dynamic_cast<PhysicallyBasedMaterial*>(node))
                    throw ShaderCompileError("a light sample escaped its light sum");
                if ((op && op->function == "hfUvTangent") || dynamic_cast<TextureSample*>(node) ||
                    (dynamic_cast<IntrinsicNode*>(node) && static_cast<IntrinsicNode*>(node)->operation() == Intrinsic::fwidth))
                    throw ShaderCompileError("implicit derivatives require light-independent inputs");
                scopes[node] = scope;
                bodies[scope].push_back(node);
            } else {
                node->receive(this);
            }
        }
        if (lightingOnly) str << "#endif\n";
    }

    void visit(PhysicallyBasedMaterial* node) override {
        if (!node->color.isConnected()) return;
        using Facing = PhysicallyBasedMaterial::Facing;
        const std::string back = "(gl_FrontFacing == (determinant(mat3(pc.model)) < 0.0))";
        if (node->facing == Facing::FrontOnly)
            str << "if " << back << " discard;\n";
        str << "#ifdef HOTFISH_CASTER\n" << declare(&node->color)
            << " = vec4(0, 0, 0, " << input(node->alpha) << ");\n"
            << "#elif defined(HOTFISH_GBUFFER)\n" << declare(&node->color)
            << " = hfGBuffer("
            << (node->facing == Facing::TwoSided ? "(" + back + " ? -1.0 : 1.0) * " : "");
        if (node->facing != Facing::AsSupplied && !node->normal.source())
            str << "geometricNormal(xVertexPosition, mat3(pc.model))";
        else
            str << input(node->normal);
        str << ", xVertexPosition, " << input(node->baseColor) << ", " << input(node->metallic)
            << ", " << input(node->roughness) << ", " << input(node->IOR) << ", " << input(node->alpha)
            << ", " << input(node->emission) << ", " << input(node->occlusion) << ");\n"
            << "#else\n" << declare(&node->color) << " = vec4(max(" << input(node->lighting)
            << ", 0.0), " << input(node->alpha) << ");\n#endif\n";
    }
    void visit(StageTransitionNode* node, const GLSLType& glType) override {
        bool isIncoming = false;
        for (auto in : node->inputs()) {
            if (!contains(nodes, in->source()->node())) {
                isIncoming = true;
                break;
            }
        }
        // int id = index(transitions, node);
        // std::string name = "x" + std::to_string(id);
        const std::string& name = node->id;
        if (isIncoming)
            str << declare(node->output()) << " = " << name << ";" << std::endl;
        else
            str << name << " = " << input(*node->input()) << ";" << std::endl;
    }
    void visit(BinaryOperation* node) override {
        const auto& in = node->inputs();
        str << declare(node->outputs()[0]) << " = ";
        if (node->op == BinaryOperator::pow)
            str << "pow(" << input(*in[0]) << ", " << input(*in[1]) << ");" << std::endl;
        else if (node->op == BinaryOperator::min)
            str << "min(" << input(*in[0]) << ", " << input(*in[1]) << ");" << std::endl;
        else if (node->op == BinaryOperator::max)
            str << "max(" << input(*in[0]) << ", " << input(*in[1]) << ");" << std::endl;
        else
            // Spaces keep a negative literal operand from forming "--" or "+-" tokens.
            str << input(*in[0]) << ' ' << char(node->op) << ' ' << input(*in[1]) << ";" << std::endl;
    }
    void visit(IntrinsicNode* node) override {
        const auto& args = node->inputs();
        str << declare(node->outputs()[0]) << " = " << IntrinsicNode::signature(node->operation()).name
            << "(" << input(*args[0]);
        for (std::size_t i = 1; i < args.size(); ++i)
            str << ", " << input(*args[i]);
        str << ");\n";
    }
    void visit(DotProduct3* node) override {
        str << declare(&node->dot) << " = dot(" << input(node->v1) << ", " << input(node->v2) << ");" << std::endl;
    }
    void visit(DotProduct4* node) override {
        str << declare(&node->dot) << " = dot(" << input(node->v1) << ", " << input(node->v2) << ");" << std::endl;
    }
    void visit(ConstantValue* node) override {
        str << declare(node->outputs()[0]) << " = ";
        if (dynamic_cast<TypedConstantValue<float>*>(node))
            str << floatRepr(dynamic_cast<TypedConstantValue<float>*>(node)->constant);
        else
            throw std::logic_error("not implemented");
        str << ";" << std::endl;
    }
    void visit(ArrayLookup* node) override {
        str << declare(&node->result()) << " = " << input(node->array()) << "["
            << input(node->index()) << "];" << std::endl;
    }
    void visit(MakeVec4* node) override {
        if (node->xyzw.isConnected())
            str << declare(&node->xyzw) << " = vec4(" << input(node->x) << ","
                << input(node->y) << "," << input(node->z) << ","
                << input(node->w) << ");" << std::endl;
    }
    void visit(Vec4Split* node) override {
        int i = 0;
        for (auto out : node->outputs()) {
            if (out->isConnected())
                str << declare(out) << " = " << input(node->xyzw) << "[" << i << "];" << std::endl;
            ++i;
        }
    }
    void visit(MakeRGBA* node) override {
        if (node->rgba.isConnected())
            str << declare(&node->rgba) << " = vec4(" << input(node->r) << ","
                << input(node->g) << "," << input(node->b) << ","
                << input(node->a) << ");" << std::endl;
    }
    void visit(RGBASplit* node) override {
        int i = 0;
        for (auto out : node->outputs()) {
            if (out->isConnected())
                str << declare(out) << " = " << input(node->rgba) << "[" << i
                    << "];" << std::endl;
            ++i;
        }
    }
    void visit(MakeVec3* node) override {
        if (node->xyz.isConnected())
            str << declare(&node->xyz) << " = vec3(" << input(node->x) << ","
                << input(node->y) << "," << input(node->z) << ");" << std::endl;
    }
    void visit(Vec3Split* node) override {
        int i = 0;
        for (auto out : node->outputs()) {
            if (out->isConnected())
                str << declare(out) << " = " << input(node->xyz) << "[" << i
                    << "];" << std::endl;
            ++i;
        }
    }
    void visit(MakeVec2* node) override {
        if (node->xy.isConnected())
            str << declare(&node->xy) << " = vec2(" << input(node->x) << ","
                << input(node->y) << ");" << std::endl;
    }
    void visit(Vec2Split* node) override {
        int i = 0;
        for (auto out : node->outputs()) {
            if (out->isConnected())
                str << declare(out) << " = " << input(node->xy) << "[" << i
                    << "];" << std::endl;
            ++i;
        }
    }
    void visit(MakeRGB* node) override {
        if (node->rgb.isConnected())
            str << declare(&node->rgb) << " = vec3(" << input(node->r) << ","
                << input(node->g) << "," << input(node->b) << ");" << std::endl;
    }
    void visit(MixRGB* node) override {
        if (node->rgb.isConnected())
            str << declare(&node->rgb) << " = mix(" << input(node->rgb1) << ", "
                << input(node->rgb2) << ", " << input(node->factor) << ");"
                << std::endl;
    }
    void visit(HueSaturationValue* node) override {
        if (!node->result.isConnected()) return;
        usesHsv = true;
        str << declare(&node->result) << " = adjustHueSaturationValue(" << input(node->color) << ", "
            << input(node->hue) << ", " << input(node->saturation) << ", " << input(node->value) << ", "
            << input(node->factor) << ");\n";
    }
    void visit(NoiseTexture* node) override {
        if (!node->fac.isConnected() && !node->color.isConnected()) return;
        usesProcedural = true;
        const auto noise = symtab[&node->fac] + "_noise";
        str << "const vec3 " << noise << " = noiseTexture(" << input(node->vector) << ", " << input(node->scale)
            << ", " << input(node->detail) << ", " << input(node->roughness) << ", " << input(node->lacunarity)
            << ", " << input(node->distortion) << ", " << (node->normalized ? "true" : "false") << ", "
            << (node->color.isConnected() ? "true" : "false") << ");\n";
        if (node->fac.isConnected()) str << declare(&node->fac) << " = " << noise << ".x;\n";
        if (node->color.isConnected()) str << declare(&node->color) << " = " << noise << ";\n";
    }
    void visit(WaveTexture* node) override {
        if (!node->fac.isConnected()) return;
        usesProcedural = true;
        str << declare(&node->fac) << " = waveTexture(" << input(node->vector) << ", " << input(node->scale) << ", "
            << input(node->distortion) << ", " << input(node->detail) << ", " << input(node->detailScale) << ", "
            << input(node->detailRoughness) << ", " << input(node->phase) << ", " << int(node->type) << ", "
            << int(node->direction) << ", " << int(node->profile) << ");\n";
    }
    void visit(ColorRamp* node) override {
        if (!node->color.isConnected() && !node->alpha.isConnected()) return;
        // Blend through the stops in order: each step is complete once the factor passes its stop.
        const auto prefix = symtab[&node->color] + "_ramp";
        const auto& stops = node->stops;
        auto color = [](const RGBA& c) {
            return "vec4(" + floatRepr(c.r) + "," + floatRepr(c.g) + "," + floatRepr(c.b) + "," + floatRepr(c.a) + ")";
        };
        std::string result = "vec4(0.0)";
        if (!stops.empty()) {
            const auto factor = prefix + "_f";
            str << "const float " << factor << " = " << input(node->factor) << ";\n";
            str << "const vec4 " << prefix << "0 = " << color(stops[0].color) << ";\n";
            for (std::size_t i = 1; i < stops.size(); ++i) {
                const auto from = floatRepr(stops[i - 1].position), to = floatRepr(stops[i].position);
                std::string weight;
                if (node->interpolation == ColorRamp::Interpolation::Constant || !(stops[i].position > stops[i - 1].position))
                    weight = "step(" + to + ", " + factor + ")";
                else if (node->interpolation == ColorRamp::Interpolation::Ease)
                    weight = "smoothstep(" + from + ", " + to + ", " + factor + ")";
                else
                    weight = "clamp((" + factor + " - " + from + ") / (" + to + " - " + from + "), 0.0, 1.0)";
                str << "const vec4 " << prefix << i << " = mix(" << prefix << (i - 1) << ", " << color(stops[i].color)
                    << ", " << weight << ");\n";
            }
            result = prefix + std::to_string(stops.size() - 1);
        }
        if (node->color.isConnected()) str << declare(&node->color) << " = " << result << ".rgb;\n";
        if (node->alpha.isConnected()) str << declare(&node->alpha) << " = " << result << ".a;\n";
    }
    void visit(MapRange* node) override {
        if (!node->result.isConnected()) return;
        usesProcedural = true;
        str << declare(&node->result) << " = mapRange(" << input(node->value) << ", " << input(node->fromMin) << ", "
            << input(node->fromMax) << ", " << input(node->toMin) << ", " << input(node->toMax) << ", "
            << input(node->steps) << ", " << int(node->interpolation) << ", "
            << (node->clampResult ? "true" : "false") << ");\n";
    }
    void visit(MixShader* node) override {
        if (!node->rgba.isConnected()) return;
        str << declare(&node->rgba) << " = mixShader(" << input(node->shader1) << ", " << input(node->shader2)
            << ", " << input(node->factor) << ");\n";
    }
    void visit(RGBSplit* node) override {
        int i = 0;
        for (auto out : node->outputs()) {
            if (out->isConnected())
                str << declare(out) << " = " << input(node->rgb) << "[" << i
                    << "];" << std::endl;
            ++i;
        }
    }
    void transformCoordinate(AbstractInput& value, AbstractOutput* result, VectorSpace from, VectorSpace to,
                             VectorTransform kind) {
        str << declare(result) << " = ";
        if (from == to) {
            str << input(value) << ";\n";
            return;
        }
        // Compose the source-to-world and world-to-target matrices in that order.
        const auto toWorld = from == VectorSpace::Object ? "pc.model" : std::string(cameraUniform) + ".viewInv";
        const auto fromWorld = to == VectorSpace::Object ? "inverse(pc.model)" : std::string(cameraUniform) + ".view";
        const auto matrix = from == VectorSpace::World ? fromWorld
            : to == VectorSpace::World ? toWorld : fromWorld + " * " + toWorld;
        switch (kind) {
            case VectorTransform::Point:
                str << "vec3((" << matrix << ") * vec4(" << input(value) << ", 1.0))";
                break;
            case VectorTransform::Vector:
                str << "mat3(" << matrix << ") * " << input(value);
                break;
            case VectorTransform::Covector:
                str << "transpose(inverse(mat3(" << matrix << "))) * " << input(value);
                break;
            default:
                throw ShaderCompileError("unsupported coordinate transform");
        }
        str << ";\n";
    }
    void visit(LocalToWorld* node) override {
        transformCoordinate(node->local, &node->world, VectorSpace::Object, VectorSpace::World, VectorTransform::Covector);
    }
    void visit(CoordinateTransform* node) override {
        transformCoordinate(node->value, &node->result, node->from, node->to, node->transform);
    }
    void visit(SurfacePosition* node) override {
        str << declare(&node->position) << " = ";
        if (node->space == VectorSpace::World)
            str << "xVertexPosition;\n";
        else
            str << "vec3(" << cameraUniform << ".view * vec4(xVertexPosition, 1.0));\n";
    }
    void visit(VertexPosition* node) override {
        str << "const vec4 posWS = pc.model * " << input(node->position) << ";" << std::endl;
        str << "xVertexPosition = posWS.xyz;" << std::endl;
        str << "#ifdef HOTFISH_CASTER\n"
               "gl_Position = clipFromWorld[pc.light] * posWS;\n"
               "#else\ngl_Position = _cam.proj * _cam.view * posWS;\n#endif\n";
        str << "xCameraPosition = _cam.viewInv[3].xyz;" << std::endl;
    }
    void visit(HorizonPlane* node) override {
        str << "const vec2 xy = vec2(gl_VertexIndex == 2 ? 3.0 : -1.0," << std::endl;
        str << "                     gl_VertexIndex == 1 ? 3.0 : -1.0);" << std::endl;
        str << "gl_Position = vec4(xy.x, xy.y, 0.999, 1.0);" << std::endl;
        str << "const vec4 cph = inverse(_cam.view) * vec4(0,0,0,1);" << std::endl;
        str << "xCameraPosition = _cam.viewInv[3].xyz;" << std::endl;
        str << "const vec4 vph = _cam.viewInv * _cam.projInv * vec4(xy.x, xy.y, 0.999, 1);" << std::endl;
        str << "xVertexPosition = vec3(vph.x, vph.y, vph.z) / vph.w;" << std::endl;
    }
    void visit(Skybox* node) override {
        str << declare(&node->color) << " = skybox(" << input(node->origin)
            << ", " << input(node->ray) << ", " << input(node->groundZ) << ");"
            << std::endl;
    }
    void visit(CameraPosition* node) override {
        str << declare(&node->position) << " = xCameraPosition;" << std::endl;
    }
    std::shared_ptr<RayScene> rayScene;

    std::vector<ShaderBlock::Storage> storage;
    std::string helpers;

    void useScene(const std::shared_ptr<RayScene>& scene) {
        if (rayScene && rayScene != scene)
            throw std::invalid_argument("all inline queries in a shader must use the same ray scene");
        rayScene = scene;
    }

    void visit(ShaderBlock* node) override {
        if (node->scene) useScene(node->scene);
        auto body = node->body, functions = node->helpers;
        auto substitute = [&](const std::string& token, const std::string& name) {
            for (auto* code : {&body, &functions}) {
                size_t at = 0;
                while ((at = code->find(token, at)) != std::string::npos) {
                    code->replace(at, token.size(), name);
                    at += name.size();
                }
            }
        };
        substitute("@block@", "hf_" + symtab.at(node->outputs().at(0)) + "_");
        for (size_t i = 0; i < node->buffers.size(); ++i) {
            const auto& binding = node->buffers[i];
            auto it = std::ranges::find_if(storage, [&](const auto& s) {
                return !s.buffer.owner_before(binding.buffer) && !binding.buffer.owner_before(s.buffer)
                    && s.type == binding.type;
            });
            auto slot = it - storage.begin();
            if (it == storage.end()) storage.push_back(binding);
            substitute("@storage" + std::to_string(i) + "@", "hfStorage" + std::to_string(slot));
        }
        helpers += functions;
        for (auto* out : node->outputs())
            str << out->glType() << " " << symtab.at(out) << ";\n";
        str << "{\n";
        for (auto* in : node->inputs())
            str << in->glType() << " " << in->name() << " = " << input(*in) << ";\n";
        str << body;
        for (auto* out : node->outputs())
            str << symtab.at(out) << " = " << out->name() << ";\n";
        str << "}\n";
    }

    void visit(RayQuery* node) override {
        useScene(node->scene);
        if (node->segment) {
            str << declare(&node->hit) << " = hfVisible(" << input(node->origin) << ", "
                << input(node->direction) << ", " << input(node->tMin) << ", " << unsigned(node->mask) << "u);\n";
            return;
        }
        const auto result = "ray_" + symtab.at(&node->hit);
        str << "HfHit " << result << " = hfTrace(" << input(node->origin) << ", " << input(node->direction)
            << ", " << input(node->tMin) << ", " << input(node->tMax) << ", " << unsigned(node->mask) << "u);\n";
        for (auto* output : node->outputs())
            if (output->isConnected())
                str << declare(output) << " = " << result << "." << output->name() << ";\n";
    }

    void visit(CameraRay* node) override {
        str << declare(&node->ray) << " = normalize(xVertexPosition - xCameraPosition);" << std::endl;
    }
    void visit(BarycentricCoordinate* node) override {
        requirements.emplace("GL_EXT_fragment_shader_barycentric");
        str << declare(&node->xyz) << " = gl_BaryCoord" << (node->noPerspective ? "NoPersp" : "") << "EXT;"
            << std::endl;
    }
    void visit(FragmentColor* node) override {
        str << "outColor = " << input(node->color) << ";" << std::endl;
        if (node->coverage == FragmentColor::Coverage::Clip) {
            if (node->maskCutoff.source())
                str << "if (outColor.a < " << input(node->maskCutoff) << ") discard;\n";
            else
                str << "if (outColor.a <= " << floatRepr(node->alphaCutoff) << ") discard;\n";
            str << "outColor.a = 1.0;\n";
        } else if (node->coverage == FragmentColor::Coverage::Dithered) {
            str << "if (outColor.a <= alphaDitherThreshold(gl_FragCoord.xy)) discard;\n"
                << "outColor.a = 1.0;\n";
        }
    }
    inline std::string bindingExpr(BindingNode* node) const {
        switch (node->scope()) {
            case BindingScope::VERTEX:
                return repr("v", node->bindingName());
            case BindingScope::MATERIAL: 
                return "materials[pc.materialIndex]." +repr("m", node->bindingName()); 
            default: throw std::logic_error("not implemented");
        }
    }
    void visit(BindingNode* node) override {
        auto out = node->outputs()[0];
        if (node->glType().baseType[0] == '_')
            symtab[out] = bindingExpr(node);
        else
            str << declare(out) << " = " << bindingExpr(node) << ";" << std::endl;
    }
};

static int attributeLocations(const GLSLType& type) {
    int count = 1;
    for (auto n : type.arrayDims) count *= n;
    return count;
}

std::string stageIO(const std::vector<NameDef>& ins, const std::vector<NameDef>& outs) {
    std::stringstream s;
    auto emit = [&](const auto& fields, const char* qualifier) {
        int location = 0;
        for (const auto& field : fields) {
            s << "layout(location = " << location << ") " << qualifier << " " << field.type
              << " " << field.name << ";\n";
            location += attributeLocations(field.type);
        }
    };
    emit(ins, "in");
    emit(outs, "out");
    return s.str();
}

std::string structDef(std::string_view structName, std::string_view prefix, const StructureLayout& layout) {
    std::stringstream s;
    s << "struct " << structName << "{" << std::endl;
    for (auto p : layout)
        s << " " << p.type << " " << repr(prefix, p.name) << ";" << std::endl;
    int pad = layout.pad();
    if (pad != 0) {
        const int n = pad / 4;
        for (int i = 0; i < n; ++ i)
            s << " int pad___" << i << ";" << std::endl;
    }
    s << "};" << std::endl;
    return s.str();
}

std::string structLayout(std::string_view layout, std::string_view prefix, const std::vector<NameDef>& defs, std::string_view name) {
    std::stringstream s;
    s << layout << " {" << std::endl;
    for (const auto& d : defs)
        s << " " << d.type << " " << repr(prefix, d.name) << ";" << std::endl;
    s << "} " << name << ";" << std::endl;
    return s.str();
}

void ShaderBlock::bind(Buffer& buffer, std::string type) {
    auto& resource = dynamic_cast<IBuffer&>(buffer);
    resource.activeGroup();
    buffers.push_back({std::dynamic_pointer_cast<Buffer>(resource.shared_from_this()), std::move(type)});
}

struct ShaderStageDefImpl {
    std::string helpers;
    std::string main;
    std::vector<AbstractShaderNode*> nodes;
    std::vector<VertexInput> vertexInputs;
    std::vector<std::string> extensions;
    bool samplesTextures = false;
    bool usesProcedural = false;
    bool usesHsv = false;
};

HOTFISH_PUBLIC ShaderStageDef::ShaderStageDef(ShaderDef* def, ShaderStageDef::ShaderType type)
    : impl(std::make_unique<ShaderStageDefImpl>()), shaderDef(def), type(type) {}
HOTFISH_PUBLIC ShaderStageDef::ShaderStageDef(ShaderStageDef&&) noexcept = default;
HOTFISH_PUBLIC ShaderStageDef& ShaderStageDef::operator =(ShaderStageDef&&) noexcept = default;
HOTFISH_PUBLIC ShaderStageDef::~ShaderStageDef() {}

static inline std::string nodeId(AbstractShaderNode *node) {
    auto st = dynamic_cast<StageTransitionNode*>(node);
    if (st != nullptr)
        return "st_" + st->id;
    else
        return "node_" + std::to_string(reinterpret_cast<std::size_t>(node));
}

HOTFISH_PUBLIC std::string ShaderStageDef::dotGraph() const {
    std::stringstream str;
    str << "digraph ";
    switch(type) {
        case ShaderType::fragmentShader: str << "fragment"; break;
        case ShaderType::vertexShader: str << "vertex"; break;
        case ShaderType::computeShader: str << "compute"; break;
        case ShaderType::tesselationControlShader: str << "tess_ctrl"; break;
        case ShaderType::tesselationEvaluationShader: str << "tess_eval"; break;
        default: str << "unknown"; break;
    }
    str << "_shader {" << std::endl;
    str << "rankdir=LR; splines=true; node [shape=plaintext]; label=\"";
    switch(type) {
        case ShaderType::fragmentShader: str << "Fragment Shader"; break;
        case ShaderType::vertexShader: str << "Vertex Shader"; break;
        case ShaderType::computeShader: str << "Compute Shader"; break;
        case ShaderType::tesselationControlShader: str << "Tesselation Control Shader"; break;
        case ShaderType::tesselationEvaluationShader: str << "Tesselation Evaluation Shader"; break;
        default: str << "Unknown Shader"; break;
    }
    str << "\";" << std::endl;
    for (auto& i : inputs)
        str << repr("st", i.name) << " [shape=\"box\", label=<Input<BR/><I>" << i.type << "</I> <B>" << i.name << "</B>>];" << std::endl;
    for (auto& o : outputs)
        str << repr("st", o.name) << " [shape=\"box\", label=<Output<BR/><I>" << o.type << "</I> <B>" << o.name << "</B>>];" << std::endl;
    for (auto n : impl->nodes) {
        auto& ins = n->inputs();
        auto& outs = n->outputs();
        const int m = std::max(ins.size(), outs.size());
        auto st = dynamic_cast<StageTransitionNode*>(n);
        std::string nid = nodeId(n);
        if (st != nullptr) {
            str << nid << " [shape=\"box\", label=<<I>"
                << st->input()->glType() << "</I> <B>" << st->id << "</B>>];"
                << std::endl;
        } else {
            str << nid << " [label=<<TABLE BORDER=\"1\" CELLBORDER=\"0\" CELLSPACING=\"0\">";
            str << "<TR><TD COLSPAN=\"3\" BGCOLOR=\"lightgray\"><B>";
            str << n->name() << "</B></TD></TR>" << std::endl;
            for (int i = 0; i < m; ++ i) {
                str << "<TR>";
                if (i < ins.size()) 
                    str << "<TD PORT=\"in" << ins[i] << "\" ALIGN=\"LEFT\"><I>" << ins[i]->glType() << "</I> <B>" << ins[i]->name() << "</B></TD>";
                else
                    str << "<TD></TD>";
                str << "<TD>|</TD>";
                if (i < outs.size())
                    str << "<TD PORT=\"out" << outs[i] << "\" ALIGN=\"RIGHT\"><I>" << outs[i]->glType() << "</I> <B>" << outs[i]->name() << "</B></TD>";
                else
                    str << "<TD></TD>";
                str << "</TR>" << std::endl;
            }
            str << "</TABLE>>];" << std::endl;
        }
        for (int i = 0; i < ins.size(); ++ i) {
            auto src = ins[i]->source();
            if (src != nullptr) {
                auto it = std::find(impl->nodes.begin(), impl->nodes.end(), src->node());
                if (it != impl->nodes.end())
                    str << nodeId(src->node()) << ":out" << src << " -> " << nid
                        << ":in" << ins[i] << ";" << std::endl;
            }
        }
    }
    str << "}" << std::endl;
    return str.str();
}

struct ShaderDefImpl {
    ShaderGraph graph = {};
};

HOTFISH_PUBLIC ShaderDef::ShaderDef()
    : impl(std::make_unique<ShaderDefImpl>()), stages(), parameters(), pushConstants(), textures() {}
HOTFISH_PUBLIC ShaderDef::ShaderDef(ShaderDef&& x) noexcept
    : impl(std::move(x.impl)),
      stages(std::move(x.stages)),
      vertexInputs(std::move(x.vertexInputs)),
      parameters(std::move(x.parameters)),
      defaultValues(std::move(x.defaultValues)),
      pushConstants(std::move(x.pushConstants)),
      textures(std::move(x.textures)), rayScene(std::move(x.rayScene)), storage(std::move(x.storage)),
      blended(x.blended), alphaTested(x.alphaTested), deferredPbr(x.deferredPbr) {
    for (auto& s : stages) s.shaderDef = this;
}
HOTFISH_PUBLIC ShaderDef& ShaderDef::operator=(ShaderDef&& x) noexcept {
    if (this != &x) {
        impl = std::move(x.impl);
        stages = std::move(x.stages);
        vertexInputs = std::move(x.vertexInputs);
        parameters = std::move(x.parameters);
        pushConstants = std::move(x.pushConstants);
        defaultValues = std::move(x.defaultValues);
        textures = std::move(x.textures);
        rayScene = std::move(x.rayScene);
        storage = std::move(x.storage);
        blended = x.blended;
        alphaTested = x.alphaTested;
        deferredPbr = x.deferredPbr;
        for (auto& s : stages) s.shaderDef = this;
    }
    return *this;
}
HOTFISH_PUBLIC ShaderDef::~ShaderDef() = default;

HOTFISH_PUBLIC std::string ShaderDef::dotGraph() const {
    std::stringstream str;
    str << "digraph shader_graph { rankdir=LR; newrank=true; splines=true; " << std::endl;
    for (auto& stg : stages)
        str << "subgraph cluster_" << stg.dotGraph().substr(8);
    str << "}" << std::endl;
    return str.str();
}

static std::size_t dagHash(Node* node, std::unordered_map<Node*, std::size_t>& hashes) {
    if (auto it = hashes.find(node); it != hashes.end()) return it->second;
    std::hash<std::string> hf;
    std::size_t h = hf(typeid(*node).name());
    if (auto* op = dynamic_cast<FragmentOp*>(node)) h = hashmix(h, hf(op->function));
    std::size_t c = 0;
    for (auto i : node->inputs()) {
        auto src = i->source();
        if (src == nullptr) continue;
        std::size_t u = hf(std::string(i->name()));
        std::size_t v = hf(std::string(src->name()));
        std::size_t m = dagHash(src->node(), hashes);
        c += hashmix(u, v, m);
    }
    return hashes[node] = hashmix(h, c);
}

HOTFISH_PUBLIC std::uint64_t ShaderDef::hash() const {
    std::set<Node*> nodes(impl->graph.nodes().begin(), impl->graph.nodes().end());
    for (auto& l : impl->graph.links())
        nodes.erase(l.source->node());
    std::size_t h = 0;
    std::unordered_map<Node*, std::size_t> hashes;
    // order doesn't matter for the terminal nodes
    for (auto n : nodes)
        h += dagHash(n, hashes);
    return h;
}

struct DefBuilder {
    using StagePtr = ShaderDef::StagePtr;
    ShaderGraph* graph;
    ShaderDef def;
    std::unordered_map<std::string, VertexParameter> vertexAttributes;
    std::unordered_multimap<std::string, AbstractInput*> parameters;
    std::unordered_multimap<std::string, AbstractInput*> vertexInputs;
    std::vector<StageTransitionNode*> transitions;
    std::vector<Node*> vertexOutputs;
    std::vector<Node*> fragmentOutputs;
    std::vector<NameDef> pushConstants;
    StagePtr vertex;
    StagePtr fragment;

    DefBuilder(const ShaderGraph& graph,
               const VertexParameters& vertexParameters)
        : def() {
        def.impl->graph = graph; // Make a copy
        this->graph = &def.impl->graph;
        for (auto& a : vertexParameters)
            this->vertexAttributes.insert_or_assign(a.name, a);
    }

    void build(bool deferred = false) {
        vertex = def.add(ShaderStageDef::vertexShader);
        fragment = def.add(ShaderStageDef::fragmentShader);
        vertex->outputs.emplace_back(glType<Vec3f>(), "xVertexPosition");
        fragment->inputs.emplace_back(glType<Vec3f>(), "xVertexPosition");
        vertex->outputs.emplace_back(glType<Vec3f>(), "xCameraPosition");
        fragment->inputs.emplace_back(glType<Vec3f>(), "xCameraPosition");
        add_default_attributes();
        int loc = 0;
        for (auto [n, t] : this->vertexAttributes) {
            vertex->impl->vertexInputs.emplace_back(t.type, repr("v", n), loc);
            def.vertexInputs.emplace_back(t.type, n, loc);
            loc += attributeLocations(t.type);
        }
        add_missing_outputs();
        for (auto* n : graph->nodes())
            if (auto* m = dynamic_cast<PhysicallyBasedMaterial*>(n); m && m->color.isConnected())
                expandPbr(*graph, *m);
        upcast_inputs();
        split_shaders();
        // Name the interpolated values by their order, rather than by a process-wide counter, so that
        // equal graphs generate equal code.
        for (size_t i = 0; i < transitions.size(); ++i)
            transitions[i]->id = "xt" + std::to_string(i);
        vertex->impl->nodes = topo_sort(vertex->impl->nodes);
        fragment->impl->nodes = topo_sort(fragment->impl->nodes);
        for (int i = 0; i < transitions.size(); ++i) {
            vertex->outputs.emplace_back(transitions[i]->output()->glType(), transitions[i]->id);
            fragment->inputs.emplace_back(transitions[i]->input()->glType(), transitions[i]->id);
        }
        std::stringstream vertexMain;
        std::stringstream fragmentMain;
        vertexMain << "void main() {" << std::endl;
        if (deferred)
            fragmentMain << "void hfShade(vec3 xVertexPosition, vec3 V, vec4 color, vec4 normal, "
                            "vec4 emission, vec2 surface) {\n";
        else fragmentMain
            << "void main() {" << std::endl
            << "const vec3 V = normalize(xCameraPosition - xVertexPosition);"
            << std::endl;
        // Compute derivatives before a material can discard individual fragments.
        if (!deferred) fragmentMain << R"(
#ifdef HOTFISH_SENSOR_DEPTH
    sensorDepth = -(ubo.view * vec4(xVertexPosition, 1.0)).z;
#endif
#ifdef HOTFISH_SENSOR_NORMALS
    // Framebuffer Y increases downward. Both windings give a normal toward the camera.
    vec3 hfNormal = cross(dFdy(xVertexPosition), dFdx(xVertexPosition));
    float hfLength = length(hfNormal);
    sensorNormal = hfLength > 0.0 ? vec4(hfNormal / hfLength, 1.0) : vec4(0.0);
#endif
#ifdef HOTFISH_SENSOR_ID
    sensorId = pc.objectId;
#endif
)";
        auto vertexSymbols = generate_symbols(vertex->impl->nodes, vertexMain);
        auto fragmentSymbols = generate_symbols(fragment->impl->nodes, fragmentMain);
        CodeGen vcg(vertexMain, vertex->impl->nodes, transitions, vertexSymbols, "_cam");
        for (auto n : vertex->impl->nodes) n->receive(&vcg);
        vertex->impl->extensions = std::vector<std::string>(vcg.requirements.begin(), vcg.requirements.end());
        vertex->impl->samplesTextures = vcg.samplesTextures;
        vertex->impl->usesProcedural = vcg.usesProcedural;
        vertex->impl->usesHsv = vcg.usesHsv;
        CodeGen fcg(fragmentMain, fragment->impl->nodes, transitions, fragmentSymbols, "ubo");
        fcg.fragmentBody();
        fragment->impl->extensions = std::vector<std::string>(fcg.requirements.begin(), fcg.requirements.end());
        fragment->impl->usesProcedural = fcg.usesProcedural;
        fragment->impl->usesHsv = fcg.usesHsv;
        def.rayScene = fcg.rayScene;
        def.storage = std::move(fcg.storage);
        fragment->impl->helpers = std::move(fcg.helpers);
        vertexMain << "}" << std::endl;
        fragmentMain << "}" << std::endl;
        vertex->impl->main = vertexMain.str();
        fragment->impl->main = fragmentMain.str();
        def.pushConstants = pushConstants;
        std::vector<NameDef> params;
        params.reserve(parameters.size());
        for (auto [k, v] : parameters)
            params.emplace_back(v->glType(), k);
        def.parameters = params;
        hf_dbg("shader", "Shader definition: {0} vertex nodes, {1} fragment nodes, {2} parameters",
            vertex->impl->nodes.size(), fragment->impl->nodes.size(), params.size());
    }

    SymbolMap generate_symbols(std::vector<Node*>& nodes, std::stringstream& main) {
        int count = 0;
        SymbolMap map;
        for (auto n : nodes) {
            for (auto o : n->outputs()) {
                auto name = std::string("t") + std::to_string(count);
                map[o] = name;
                // main << o->glType() << " " << name << ";" << std::endl;
                ++count;
            }
        }
        return map;
    }

    void add_default_attributes() {
        // for (auto vp : { VertexParameter::position() })
        //     vertexAttributes.try_emplace(vp.name, vp);
        pushConstants.emplace_back(glType<Mat4f>(), "model");
        pushConstants.emplace_back(glType<Mat4f>(), "modelInv");
        pushConstants.emplace_back(glType<int>(), "materialIndex");
    }

    void add_missing_outputs() {
        for (auto n : graph->nodes()) {
            if (const auto* color = dynamic_cast<FragmentColor*>(n)) {
                def.blended = def.blended || color->coverage == FragmentColor::Coverage::Blended;
                def.alphaTested = def.alphaTested || color->coverage == FragmentColor::Coverage::Clip ||
                                  color->coverage == FragmentColor::Coverage::Dithered;
            }
            if (dynamic_cast<FragmentOutput*>(n) != nullptr)
                fragmentOutputs.push_back(n);
            else if (dynamic_cast<VertexOutput*>(n) != nullptr)
                vertexOutputs.push_back(n);
        }
        if (vertexOutputs.empty()) {
            auto glPos = graph->add<VertexPosition>();
            glPos->position = binding("position");
            vertexOutputs.push_back(glPos);
        }
        if (fragmentOutputs.empty()) {
            // this will be a boring shader...
            auto clr = graph->add<FragmentColor>();
            auto pbr = graph->add<PhysicallyBasedMaterial>();
            clr->color = &pbr->color;
            fragmentOutputs.push_back(clr);
        }
        if (fragmentOutputs.size() == 1) {
            auto* color = dynamic_cast<FragmentColor*>(fragmentOutputs.front());
            auto* m = color && color->color.source()
                ? dynamic_cast<PhysicallyBasedMaterial*>(color->color.source()->node()) : nullptr;
            def.deferredPbr = m && !def.blended && !m->lighting.source() &&
                std::ranges::count_if(graph->nodes(), [](const auto* node) {
                    return dynamic_cast<const PhysicallyBasedMaterial*>(node) != nullptr;
                }) == 1;
        }
    }

    void split_shaders() {
        std::deque<Node*> fq, vq;
        std::copy(vertexOutputs.begin(), vertexOutputs.end(), std::back_inserter(vq));
        std::copy(fragmentOutputs.begin(), fragmentOutputs.end(), std::back_inserter(fq));
        std::set<Node*> vn;
        std::set<Node*> fn;
        for (auto n : graph->nodes()) {
            if (!n->stageValidity().anySet(NodeStageValidity::FRAGMENT)) {
                vq.push_back(n);
                for (auto o : n->outputs())
                    for (auto t : o->targets())
                        if (t->glType().baseType[0] == '_')
                            vq.push_back(t->node());
            }
        }
        vertex_closure(vn, vq);
        while (!fq.empty()) {
            auto n = fq.front(); fq.pop_front();
            if (!fn.emplace(n).second) continue;
            for (auto i : n->inputs()) {
                auto src = i->source();
                if (src == nullptr || fn.contains(src->node())) continue;
                if (dynamic_cast<StageTransitionNode*>(src->node()) != nullptr) {
                    fn.emplace(src->node());
                    vq.push_back(src->node());
                } else if (vn.contains(src->node())) {
                    auto xn = i->makeTransition();
                    transitions.push_back(xn);
                    fn.emplace(xn);
                    vq.push_back(xn);
                    if (const auto* attribute = dynamic_cast<VertexAttributeBinding<Vec3f>*>(src->node())) {
                        const auto kind = interpolatedTransform(*attribute);
                        if (kind != VectorTransform::Nontransforming) {
                            auto* transform = graph->add<CoordinateTransform>(VectorSpace::Object, VectorSpace::World, kind);
                            graph->sandwich(&transform->value, &transform->result, xn->input());
                            vq.push_back(transform);
                        }
                    }
                } else {
                    fq.push_back(src->node());
                }
            }
        }
        vertex_closure(vn, vq);  // in case we added vertex nodes
        // List each stage's nodes in the order they joined the graph, not in the address order of the
        // sets, so that equal graphs generate equal code and can share a pipeline.
        auto& vertexNodes = vertex->impl->nodes;
        auto& fragmentNodes = fragment->impl->nodes;
        const auto vertexStart = vertexNodes.size();
        vertexNodes.reserve(vertexStart + vn.size());
        fragmentNodes.reserve(fn.size());
        for (Node* n : graph->nodes()) {
            if (vn.contains(n)) vertexNodes.push_back(n);
            if (fn.contains(n)) fragmentNodes.push_back(n);
        }
        if (vertexNodes.size() - vertexStart != vn.size() || fragmentNodes.size() != fn.size())
            throw std::logic_error("a shader stage uses a node from outside its graph");
    }

    VectorTransform interpolatedTransform(const VertexAttributeBinding<Vec3f>& attribute) const {
        if (attribute.raw)
            return VectorTransform::Nontransforming;
        const auto it = vertexAttributes.find(std::string(attribute.bindingName()));
        if (it == vertexAttributes.end())
            throw ShaderCompileError("undeclared vertex attribute: " + std::string(attribute.bindingName()));
        const auto& parameter = it->second;
        if (parameter.space == VectorSpace::Object) {
            switch (parameter.transform) {
                case VectorTransform::Point:
                case VectorTransform::Vector:
                case VectorTransform::Covector:
                    return parameter.transform;
                default:
                    return VectorTransform::Nontransforming;
            }
        }
        // Older techniques declare these mesh streams by name and type only.
        if (parameter.space == VectorSpace::Nonvector) {
            if (parameter.name == "position") return VectorTransform::Point;
            if (parameter.name == "normal") return VectorTransform::Covector;
            if (parameter.name == "tangent" || parameter.name == "bitangent") return VectorTransform::Vector;
        }
        return VectorTransform::Nontransforming;
    }

    void vertex_closure(std::set<Node*>& vn, std::deque<Node*>& vq) {
        while (!vq.empty()) {
            auto n = vq.front(); vq.pop_front();
            if (vn.contains(n)) continue; // already seen
            if (!n->stageValidity().anySet(NodeStageValidity::VERTEX))
                throw ShaderCompileError(n->name() + ": non-vertex node used in vertex logic");
            vn.emplace(n);
            for (auto i : n->inputs()) {
                auto src = i->source();
                if (src == nullptr || vn.contains(src->node())) continue;
                vq.push_back(src->node());
            }
        }
    }

    template <typename T>
    BindingNode* cons_binding(BindingScope scope, std::string_view name) {
        switch (scope) {
            case BindingScope::VERTEX: return graph->add<VertexAttributeBinding<T>>(name);
            case BindingScope::MATERIAL: return graph->add<ParameterBinding<T>>(name);
            default: throw std::logic_error("not implemented");
        }
    }

    BindingNode* create_binding_node(AbstractInput* in, BindingScope scope) {
        if (in->glType().arrayDims.size() > 0) throw std::logic_error("array bindings not supported");
        const auto& glType = (scope == BindingScope::VERTEX) ? vertexAttributes[in->binding()->name()].type : in->glType();
        if (glType.arrayDims.size() > 0) 
            return cons_binding<ArrayRef>(scope, in->binding()->name());
        const auto& type = glType.baseType;
        if (type == "vec3") return cons_binding<Vec3f>(scope, in->binding()->name());
        else if (type == "vec4") return cons_binding<Vec4f>(scope, in->binding()->name());
        else if (type == "float") return cons_binding<float>(scope, in->binding()->name());
        else if (type == "int") return cons_binding<int>(scope, in->binding()->name());
        else if (type == "vec2") return cons_binding<Vec2f>(scope, in->binding()->name());
        throw std::logic_error("not implemented");
    }

    void upcast_inputs() {
        for (auto n : graph->nodes()) {
            auto t = dynamic_cast<StageTransitionNode*>(n);
            if (t != nullptr) transitions.push_back(t);
            for (auto i : n->inputs()) {
                if (i->source() != nullptr)
                    continue;
                if (i->binding() != nullptr) {
                    auto it = vertexAttributes.find(i->binding()->name());
                    if (it == vertexAttributes.end()) {
                        if (i->glType().baseType.starts_with("_"))
                            continue; // TODO: this isn't quite right
                        auto b = create_binding_node(i, BindingScope::MATERIAL);
                        graph->link(b->valueOutput(), i);
                        auto si = def.defaultValues.addMember(i->glType(), i->binding()->name());
                        auto texInput = dynamic_cast<Input<ImageUri>*>(i);
                        if (texInput != nullptr) {
                            def.textures.push_back(i->binding()->name());
                            def.defaultValues.member<int32_t>(si) = -1;
                        } else {
                            i->copyDefaultValue(def.defaultValues, si);
                        }
                        parameters.insert({i->binding()->name(), i});
                    } else {
                        auto b = create_binding_node(i, BindingScope::VERTEX);
                        graph->link(b->valueOutput(), i);
                        vertexInputs.insert({i->binding()->name(), generate_upcast(i, it->second.type)});
                    }
                }
            }
        }
    }

    AbstractInput* generate_upcast(AbstractInput* in, GLSLType glType) {
        if (in->glType() == glType)
            return in;
        if (in->glType().baseType[0] == '_') // internal types with special handling
            return in;
        if (in->glType().arrayDims.size() > 0)
            throw std::logic_error("array upcasts not implemented");
        if (in->glType().baseType == "vec4") {
            if (glType.baseType == "vec3") {
                auto split = graph->add<Vec3Split>();
                auto cons = graph->add<MakeVec4>();
                cons->x = &split->x;
                cons->y = &split->y;
                cons->z = &split->z;
                graph->sandwich(&split->xyz, &cons->xyzw, in);
                return &split->xyz;
            }
        }
        throw ShaderCompileError(std::string("Cannot convert ") +
                                 std::string(glType.baseType) + std::string(" to ") +
                                 std::string(in->glType().baseType));
    }

    std::vector<Node*> topo_sort(const std::vector<Node*>& na) {
        const int n = na.size();
        std::vector<int> indeg (n, 0);
        for (int i = 0; i < n; ++ i) {
            for (auto in : na[i]->inputs())
                if (in->source() != nullptr && contains(na, in->source()->node()))
                    ++indeg[i];
        }
        std::queue<int> q;
        for (int u = 0; u < n; ++ u)
            if (indeg[u] == 0) q.push(u);
        std::vector<Node*> sorted;
        sorted.reserve(n);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            sorted.push_back(na[u]);
            for (auto out : na[u]->outputs()) {
                for (auto dest : out->targets()) {
                    auto it = std::find(na.begin(), na.end(), dest->node());
                    if (it == na.end())
                        continue; // not in the subgraph
                    int v = it - na.begin();
                    if (--indeg[v] == 0) q.push(v);
                }
            }
        }
        if (sorted.size() != n)
            throw hotfish::ShaderCompileError("shader graph contains a cycle");
        return sorted;
    }
};

// Bind the same metallic-roughness graph to decoded attachments. The
// subpass supplies xVertexPosition and V instead of vertex interpolants.
const std::string& deferredLightingBody() {
    static const std::string code = [] {
        ShaderGraph g;
        auto* m = g.add<PhysicallyBasedMaterial>();
        auto bind = [&]<class T>(Input<T>& pin, const char* expr) {
            pin = g.add<FragmentOp>(expr, FragmentOp::Variable)->result<T>();
        };
        bind(m->baseColor, "color.rgb");
        bind(m->normal, "normal.xyz");
        bind(m->metallic, "surface.y - 1.0");
        bind(m->roughness, "normal.w");
        bind(m->IOR, "emission.w");
        bind(m->alpha, "color.a");
        bind(m->emission, "emission.rgb");
        bind(m->occlusion, "surface.x");
        g.frag(&m->color);
        DefBuilder builder(g, {VertexParameter::position()});
        builder.build(true);
        return builder.fragment->impl->main;
    }();
    return code;
}

HOTFISH_PUBLIC ShaderDef ShaderGraph::compile(const VertexParameters& vertexParameters) const {
    auto builder = DefBuilder(*this, vertexParameters);
    builder.build();
    return std::move(builder.def);
}

static void validatePipelineBinding(const ShaderDef* shaderDef, const ExecutableShaderStage* stage) {
    auto buildIndex = [](const StructureLayout& layout) {
        std::unordered_map<std::string_view, const GLSLType*> index;
        index.reserve(layout.size());
        for (const auto& entry : layout) index.emplace(entry.name, &entry.type);
        return index;
    };
    const auto parameterIndex = buildIndex(stage->pipeline.parameters);
    const auto pushConstantIndex = buildIndex(stage->pipeline.pushConstants);

    auto validateLayout = [](const auto& index,
                             const std::vector<NameDef>& required,
                             std::string_view label) {
        for (const auto& req : required) {
            auto it = index.find(std::string_view(req.name));
            if (it == index.end()) {
                throw hotfish::ShaderCompileError(
                    std::string("pipeline missing ") + std::string(label) +
                    " '" + req.name + "'");
            }
            if (!(*(it->second) == req.type)) {
                std::ostringstream oss;
                oss << "pipeline " << label << " '" << req.name
                    << "' type mismatch (expected " << req.type << ", got "
                    << *(it->second) << ")";
                throw hotfish::ShaderCompileError(oss.str());
            }
        }
    };

    validateLayout(parameterIndex, shaderDef->parameters, "parameter");
    validateLayout(pushConstantIndex, shaderDef->pushConstants,
                   "push constant");

    if (!shaderDef->textures.empty()) {
        std::unordered_map<std::string_view, bool> textureSlots;
        textureSlots.reserve(stage->pipeline.textureSlots.size());
        for (const auto& slot : stage->pipeline.textureSlots)
            textureSlots.emplace(slot, true);
        for (const auto& texture : shaderDef->textures) {
            if (!textureSlots.contains(texture)) {
                throw hotfish::ShaderCompileError(
                    std::string("pipeline missing texture slot '") + texture +
                    "'");
            }
        }
    }
}

inline std::vector<std::string> generateGLSL(const ExecutableShaderStage* stage) {
    const auto* shaderDef = stage->def.shaderDef;
    if (shaderDef != nullptr)
        validatePipelineBinding(shaderDef, stage);
    std::string pre;
    std::string defs;
    if (stage->def.type == ShaderStageDef::ShaderType::vertexShader) {
        pre = VertexPreamble;
        if (stage->def.impl->samplesTextures)
            pre.insert(pre.find('\n') + 1, "#define HOTFISH_VERTEX_TEXTURES\n");
        auto& vi = stage->def.impl->vertexInputs;
        std::sort(vi.begin(), vi.end(), [](const auto& a, const auto& b) { 
            return std::cmp_less(a.location, b.location); });
        std::vector<NameDef> vinputs;
        vinputs.reserve(vi.size());
        std::transform(vi.begin(), vi.end(), std::back_inserter(vinputs),
                       [](const auto& p) { return NameDef{p.type, p.name}; });
        defs = stageIO(vinputs, stage->def.outputs);
    } else {
        pre = FragmentPreamble;
        if (shaderDef && shaderDef->rayScene) {
            if (shaderDef->rayScene->native())
                pre.replace(0, pre.find('\n'), "#version 460 core");
            pre.insert(pre.find('\n') + 1, shaderDef->rayScene->glsl(1, 1));
        }
        if (shaderDef) {
            for (size_t i = 0; i < shaderDef->storage.size(); ++i) {
                auto slot = i + (shaderDef->rayScene ? 2 : 1);
                defs += "layout(std430, set=1, binding=" + std::to_string(slot)
                    + ") readonly buffer HfInput" + std::to_string(i) + " { "
                    + shaderDef->storage[i].type + " hfStorage" + std::to_string(i) + "[]; };\n";
            }
            defs += stage->def.impl->helpers;
        }
        defs += stageIO(stage->def.inputs, {});
    }
    if (stage->def.impl->usesHsv) {
        pre += '\n';
        pre += HsvFunctions;
    }
    if (stage->def.impl->usesProcedural) {
        pre += '\n';
        pre += ProceduralFunctions;
    }
    if (stage->pipeline.parameters.size() > 0) {
        defs += structDef("Material", "m", stage->pipeline.parameters);
        defs += "layout(std430, set = 1, binding = 0) readonly buffer MaterialSSBO { Material materials[]; };\n";
    }
    std::string pcs = structLayout("layout(push_constant) uniform PER_OBJECT",
                                   "", stage->pipeline.pushConstants, "pc");
    pcs = "#ifdef HOTFISH_CASTER\n"
          "layout(push_constant) uniform Caster { mat4 model; uint light; int materialIndex; } pc;\n"
          "layout(std430, set=2, binding=0) readonly buffer ShadowMatrices { mat4 clipFromWorld[]; };\n"
          "#elif defined(HOTFISH_SENSOR_ID)\n"
          "layout(push_constant) uniform Sensor { mat4 model; mat4 modelInv; int materialIndex; int objectId; } pc;\n"
          "#else\n" + pcs + "\n#endif\n";
    if (stage->def.impl->extensions.size() > 0) {
        int verEnd = pre.find('\n');
        std::stringstream exts;
        exts << pre.substr(0, verEnd + 1);
        for (auto& s : stage->def.impl->extensions)
            exts << "#extension " << s << " : require" << std::endl;
        exts << pre.substr(verEnd + 1);
        pre = exts.str();
    }
    return {pre, defs, pcs, stage->def.impl->main};
}

HOTFISH_PUBLIC std::vector<uint32_t> ExecutableShaderStage::spirv() const {
    auto texts = generateGLSL(this);
    auto type = ShaderType(this->def.type);
    auto shader = ShaderCompilerProvider::glsl(type);
    shader.compile(texts);
    return shader.link();
}

HOTFISH_PUBLIC std::string ExecutableShaderStage::glsl() const {
    auto texts = generateGLSL(this);
    std::stringstream str;
    for (auto& s : texts) str << s << std::endl;
    return str.str();
}

} // namespace shader
} // namespace hotfish
