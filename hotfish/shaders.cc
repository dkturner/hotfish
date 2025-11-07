#include <cassert>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <list>
#include <sstream>
#include <queue>

#define HOTFISH_SAUCE
#include "common.hpp"
#include "debug.hpp"
#include <hotfish/shadergraph.hpp>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>

using namespace glslang;

#define EMBEDDED_STRING(filename, variable) \
    extern "C" uint8_t filename##_data[]; extern "C" unsigned filename##_size; \
    const std::string_view variable = std::string_view(reinterpret_cast<const char*>(filename##_data), filename##_size);

EMBEDDED_STRING(shaders_preamble_vert, VertexPreamble)
EMBEDDED_STRING(shaders_preamble_frag, FragmentPreamble)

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
        shader.setEnvTarget(EShTargetSpv, EShTargetSpv_1_6);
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
    std::ifstream file(filename.data(), std::ios::in);
    if (file.rdstate() & std::ios_base::failbit)
        throw std::runtime_error("file not found");
    return Shader(file);
}

HOTFISH_PUBLIC Shader Shader::compile(std::string_view source, ShaderType type) {
    auto shader = ShaderCompilerProvider::glsl(type);
    shader.compile(source);
    return shader.link();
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

HOTFISH_PUBLIC AbstractShaderNode::AbstractShaderNode(ShaderGraph* graph) {
    this->graph = graph;
    contextNode = this;
}

HOTFISH_PUBLIC Node* AbstractShaderNode::context() {
    return contextNode;
}

static inline std::string repr(const char prefix, std::string_view fname) {
    std::stringstream s;
    if (prefix)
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

class CodeGen : public AbstractShaderNodeVisitor {
public:
    std::ostream& str;
    const std::vector<Node*>& nodes;
    const std::vector<StageTransitionNode*>& transitions;
    std::unordered_map<AbstractOutput*, std::string>& symtab;

    static inline bool emit_lit(std::ostream& s, Input<Vec3f>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << "vec3(" << v.x << "," << v.y << "," << v.z << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<Vec4f>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << "vec4(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
        return true;
    }

    static inline bool emit_lit(std::ostream& s, Input<float>* in) noexcept {
        if (in == nullptr) return false;
        auto& v = in->defaultValue();
        s << v;
        return true;
    }

    static std::ostream& literal(std::ostream& s, AbstractInput& in) {
        if (emit_lit(s, dynamic_cast<Input<Vec3f>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<Vec4f>*>(&in))) return s;
        if (emit_lit(s, dynamic_cast<Input<float>*>(&in))) return s;
        throw std::logic_error("not implemented");
    }

    struct InputStreamer {
        CodeGen* cg;
        AbstractInput& in;
        InputStreamer(CodeGen* cg, AbstractInput& in) : cg(cg), in(in) {}
        friend inline std::ostream& operator << (std::ostream& s, const InputStreamer& me) {
            auto src = me.in.source();
            if (src != nullptr) return s << me.cg->symtab[src];
            if (me.in.binding() != nullptr) return s << repr('b', me.in.binding()->name());
            return literal(s, me.in);
        }
    };

    InputStreamer input(AbstractInput& in) { return InputStreamer(this, in); }

    CodeGen(std::ostream& str, const std::vector<Node*>& nodes,
            const std::vector<StageTransitionNode*>& transitions,
            std::unordered_map<AbstractOutput*, std::string>& symtab)
        : str(str), nodes(nodes), transitions(transitions), symtab(symtab) {}

    void visit(TextureSample* node) override {
        if (!node->rgba.isConnected()) return;
        str << symtab[&node->rgba] << " = (" << input(node->image) << " < 0 ? "
            << input(node->defaultColor) << " : texture(samplers["
            << input(node->image) << "], " << input(node->uv) << "));"
            << std::endl;
    }
    void visit(PhysicallyBasedMaterial* node) override {
        if (!node->color.isConnected()) return;
        str << symtab[&node->color] 
            << " = pbr(" 
            << "xVertexPosition"
            << "," << input(node->normal) 
            << "," << "V"
            << "," << input(node->baseColor)
            << "," << input(node->metallic) 
            << "," << input(node->roughness)
            << "," << input(node->IOR) 
            << "," << input(node->alpha) 
            << ");" << std::endl;
    }
    void visit(StageTransitionNode* node, const GLSLType& glType) override {
        bool isIncoming = false;
        for (auto in : node->inputs()) {
            if (!contains(nodes, in->source()->node())) {
                isIncoming = true;
                break;
            }
        }
        int id = index(transitions, node);
        std::string name = "x" + std::to_string(id);
        if (isIncoming)
            str << symtab[node->output()] << " = " << name << ";" << std::endl;
        else
            str << name << " = " << input(*node->input()) << ";" << std::endl;
    }
    void visit(Vec4FromVec3* node) override {
        if (node->xyzw.isConnected())
            str << symtab[&node->xyzw] << " = vec4(" << input(node->xyz) << ","
                << input(node->w) << ");" << std::endl;
    }
    void visit(Vec3FromVec4* node) override {
        if (node->xyz.isConnected())
            str << symtab[&node->xyz] << " = " << input(node->xyzw) << ".xyz;" << std::endl;
        if (node->w.isConnected())
            str << symtab[&node->w] << " = " << input(node->xyzw) << ".w;" << std::endl;
    }
    void visit(LocalToWorld* node) override {
        if (!node->world.isConnected()) return;
        str << symtab[&node->world] << " = (pc.model * vec4(" << input(node->local) << ", 1)).xyz;" << std::endl;
    }
    void visit(VertexPosition* node) override {
        // TODO: must figure out a design for the transition between local space and world space
        str << "vec4 posWS = pc.model * " << input(node->position) << ";" << std::endl;
        str << "xVertexPosition = posWS.xyz;" << std::endl;
        str << "gl_Position = _cam.proj * _cam.view * posWS;" << std::endl;
        str << "xCameraPosition = _cam.viewInv[3].xyz;" << std::endl;
    }
    void visit(FragmentColor* node) override {
        str << "outColor = " << input(node->color) << ";" << std::endl;
    }
    void visit(BindingNode* node) override {
        str << symtab[node->outputs()[0]] << " = ";
        switch (node->scope()) {
            case BindingScope::VERTEX: str << repr('v', node->name()); break;
            case BindingScope::MATERIAL: 
                str << "materials[pc.materialIndex].";
                if (node->glType() == glType<ImageUri>())
                    str << repr('m', node->name());
//                    throw std::logic_error("not implemented");
                else
                    str << repr('m', node->name()); 
                break;
            default: throw std::logic_error("not implemented");
        }
        str << ";" << std::endl;
    }
};

inline std::ostream& operator <<(std::ostream& s, const GLSLType& t) {
    s << t.baseType;
    for (auto d : t.arrayDims)
        s << "[" << d << "]";
    return s;
}

static std::size_t baseAlign(std::string_view gltype) {
    static std::unordered_map<std::string_view, std::size_t> m = {
        { "float", 8 }, { "int", 8 }, { "bool", 8 },
        { "vec2", 8 }, { "vec3", 16 }, { "vec4", 16 },
        { "mat3", 16*3 }, { "mat4", 16*4 }
    };
    auto it = m.find(gltype);
    if (it == m.end()) throw std::logic_error("invalid gltype " + std::string(gltype));
    return it->second;
}

static inline std::size_t glSize(const GLSLType& type, bool std430 = true) {
    auto b = baseAlign(type.baseType);
    if (type.arrayDims.size() > 0) {
        if (!std430 && b < 16) b = 16; // std140
        for (auto d: type.arrayDims)
            b *= d;
    }
    return b;
}

void StructureLayout::add(const GLSLType& type, std::string_view name) {
    std::size_t ofs = size() == 0 ? 0 : offsetOf(size() - 1) + glSize(m_defs[size() - 1].type);
    m_defs.emplace_back(type, name);
    m_offsets.push_back(ofs);
    m_bytesize = ofs + glSize(type);
    m_bytesize = (m_bytesize + 15) & (~15);
}

void StructureLayout::optimize() {
    // TODO: reorder parameters for optimal GLSL layout
}

std::string stageIO(const std::vector<NameDef>& ins, const std::vector<NameDef>& outs) {
    std::stringstream s;
    for (int i = 0; i < ins.size(); ++i)
        s << "layout(location = " << i << ") in " << ins[i].type
          << " " << ins[i].name << ";" << std::endl;
    for (int i = 0; i < outs.size(); ++ i)
        s << "layout(location = " << i << ") out " << outs[i].type
          << " " << outs[i].name << ";" << std::endl;
    return s.str();
}

std::string structDef(std::string_view structName, char prefix, const StructureLayout& layout) {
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

std::string structLayout(std::string_view layout, char prefix, const std::vector<NameDef>& defs, std::string_view name) {
    std::stringstream s;
    s << layout << " {" << std::endl;
    for (const auto& d : defs)
        s << " " << d.type << " " << repr(prefix, d.name) << ";" << std::endl;
    s << "} " << name << ";" << std::endl;
    return s.str();
}

struct ShaderStageDefImpl {
    std::string main;
    std::vector<NameDef> vertexAttributes;
};

HOTFISH_PUBLIC ShaderStageDef::ShaderStageDef(ShaderDef* def, ShaderStageDef::ShaderType type)
    : impl(std::make_unique<ShaderStageDefImpl>()), shaderDef(def), type(type) {}
HOTFISH_PUBLIC ShaderStageDef::ShaderStageDef(const ShaderStageDef& other)
    : impl(std::make_unique<ShaderStageDefImpl>(*other.impl.get())),
      type(other.type), inputs(other.inputs), outputs(other.outputs),
      shaderDef(other.shaderDef) {}
HOTFISH_PUBLIC ShaderStageDef::~ShaderStageDef() {}

struct DefBuilder {
    using StagePtr = ShaderDef::StagePtr;
    ShaderGraph graph;
    ShaderDef def;
    std::unordered_map<std::string, GLSLType> vertexAttributes;
    std::unordered_multimap<std::string, AbstractInput*> parameters;
    std::unordered_multimap<std::string, AbstractInput*> vertexInputs;
    std::vector<StageTransitionNode*> transitions;
    std::vector<Node*> vertexOutputs;
    std::vector<Node*> fragmentOutputs;
    std::vector<Node*> vertexNodes;
    std::vector<Node*> fragmentNodes;
    std::vector<NameDef> pushConstants;
    StagePtr vertex;
    StagePtr fragment;

    DefBuilder(const ShaderGraph& graph,
               const std::list<NameDef>& vertexAttributes)
        : graph(graph) {
        vertex = def.add(ShaderStageDef::vertexShader);
        fragment = def.add(ShaderStageDef::fragmentShader);
        vertex->outputs.emplace_back(glType<Vec3f>(), "xVertexPosition");
        fragment->inputs.emplace_back(glType<Vec3f>(), "xVertexPosition");
        vertex->outputs.emplace_back(glType<Vec3f>(), "xCameraPosition");
        fragment->inputs.emplace_back(glType<Vec3f>(), "xCameraPosition");
        for (auto& a : vertexAttributes)
            this->vertexAttributes.insert_or_assign(a.name, a.type);
        add_default_attributes();
        for (auto [n, t] : this->vertexAttributes)
            vertex->impl->vertexAttributes.emplace_back(t, "v_" + n);
        add_missing_outputs();
        upcast_inputs();
        split_shaders();
        vertexNodes = topo_sort(vertexNodes);
        fragmentNodes = topo_sort(fragmentNodes);
        for (int i = 0; i < transitions.size(); ++i) {
            vertex->outputs.emplace_back(transitions[i]->output()->glType(), "x" + std::to_string(i));
            fragment->inputs.emplace_back(transitions[i]->input()->glType(), "x" + std::to_string(i));
        }
        std::stringstream vertexMain;
        std::stringstream fragmentMain;
        vertexMain << "void main() {" << std::endl;
        fragmentMain
            << "void main() {" << std::endl
            << " vec3 V = normalize(xCameraPosition - xVertexPosition);"
            << std::endl;
        auto vertexSymbols = generate_symbols(vertexNodes, vertexMain);
        auto fragmentSymbols = generate_symbols(fragmentNodes, fragmentMain);
        CodeGen vcg(vertexMain, vertexNodes, transitions, vertexSymbols);
        for (auto n : vertexNodes) n->receive(&vcg);
        CodeGen fcg(fragmentMain, fragmentNodes, transitions, fragmentSymbols);
        for (auto n : fragmentNodes) n->receive(&fcg);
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
    }

    SymbolMap generate_symbols(std::vector<Node*>& nodes, std::stringstream& main) {
        int count = 0;
        SymbolMap map;
        for (auto n : nodes) {
            for (auto o : n->outputs()) {
                auto name = std::string("t") + std::to_string(count);
                map[o] = name;
                main << o->glType() << " " << name << ";" << std::endl;
                ++count;
            }
        }
        return map;
    }

    void add_default_attributes() {
        vertexAttributes.try_emplace("position", "vec3");
        pushConstants.emplace_back(glType<Mat4f>(), "model");
        pushConstants.emplace_back(glType<Mat4f>(), "modelInv");
        pushConstants.emplace_back(glType<int>(), "materialIndex");
    }

    void add_missing_outputs() {
        for (auto n : graph.nodes()) {
            if (dynamic_cast<FragmentOutput*>(n) != nullptr)
                fragmentOutputs.push_back(n);
            else if (dynamic_cast<VertexOutput*>(n) != nullptr)
                vertexOutputs.push_back(n);
        }
        if (vertexOutputs.empty()) {
            auto glPos = graph.add<VertexPosition>();
            glPos->position = binding("position");
            vertexOutputs.push_back(glPos);
        }
        if (fragmentOutputs.empty()) {
            // this will be a boring shader...
            auto clr = graph.add<FragmentColor>();
            auto pbr = graph.add<PhysicallyBasedMaterial>();
            clr->color = &pbr->color;
            fragmentOutputs.push_back(clr);
        }
    }

    void split_shaders() {
        std::deque<Node*> fq, vq;
        std::copy(vertexOutputs.begin(), vertexOutputs.end(), std::back_inserter(vq));
        std::copy(fragmentOutputs.begin(), fragmentOutputs.end(), std::back_inserter(fq));
        std::set<Node*> vn;
        std::set<Node*> fn;
        vertex_closure(vn, vq);
        while (!fq.empty()) {
            auto n = fq.front(); fq.pop_front();
            fn.emplace(n);
            for (auto i : n->inputs()) {
                auto src = i->source();
                if (src == nullptr || fn.contains(src->node())) continue;
                if (dynamic_cast<StageTransitionNode*>(src->node()) != nullptr) {
                    fn.emplace(src->node());
                    vq.push_back(src->node());
                } else if (!src->node()->stageValidity().anySet(NodeStageValidity::FRAGMENT) ||
                    std::find(vertexNodes.begin(), vertexNodes.end(),
                              src->node()) != vertexNodes.end()) {
                    auto xn = i->makeTransition();
                    transitions.push_back(xn);
                    fn.emplace(xn);
                    vq.push_back(xn);
                    if (dynamic_cast<VertexAttributeBinding<Vec3f>*>(src->node())) {
                        // fragment shader operates in world space by default,
                        // and vertex attributes are in local space by default,
                        // so we need to convert to world coordinates in the
                        // vertex shader
                        auto ltw = graph.add<LocalToWorld>();
                        graph.sandwich(&ltw->local, &ltw->world, xn->input());
                        vq.push_back(ltw);
                    }
                } else {
                    fq.push_back(src->node());
                }
            }
        }
        vertex_closure(vn, vq);  // in case we added vertex nodes
        vertexNodes.reserve(vertexNodes.size() + vn.size());
        std::copy(vn.begin(), vn.end(), std::back_inserter(vertexNodes));
        fragmentNodes.reserve(fn.size());
        std::copy(fn.begin(), fn.end(), std::back_inserter(fragmentNodes));
    }

    void vertex_closure(std::set<Node*>& vn, std::deque<Node*>& vq) {
        while (!vq.empty()) {
            auto n = vq.front(); vq.pop_front();
            if (!n->stageValidity().anySet(NodeStageValidity::VERTEX))
                throw ShaderCompileError(
                    typeid(n).name() +
                    std::string(": non-vertex node used in vertex logic"));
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
            case BindingScope::VERTEX: return graph.add<VertexAttributeBinding<T>>(name);
            case BindingScope::MATERIAL: return graph.add<ParameterBinding<T>>(name);
        }
        throw std::logic_error("not implemented");
    }

    BindingNode* create_binding_node(AbstractInput* in, BindingScope scope) {
        if (in->glType().arrayDims.size() > 0) throw std::logic_error("array bindings not supported");
        const auto& glType = (scope == BindingScope::VERTEX) ? vertexAttributes[in->binding()->name()] : in->glType();
        const auto& type = glType.baseType;
        if (type == "vec3") return cons_binding<Vec3f>(scope, in->binding()->name());
        else if (type == "vec4") return cons_binding<Vec4f>(scope, in->binding()->name());
        else if (type == "float") return cons_binding<float>(scope, in->binding()->name());
        else if (type == "int") return cons_binding<int>(scope, in->binding()->name());
        else if (type == "vec2") return cons_binding<Vec2f>(scope, in->binding()->name());
        throw std::logic_error("not implemented");
    }

    void upcast_inputs() {
        for (auto n : graph.nodes()) {
            auto t = dynamic_cast<StageTransitionNode*>(n);
            if (t != nullptr) transitions.push_back(t);
            for (auto i : n->inputs()) {
                if (i->source() != nullptr)
                    continue;
                if (i->binding() != nullptr) {
                    auto it = vertexAttributes.find(i->binding()->name());
                    if (it == vertexAttributes.end()) {
                        auto b = create_binding_node(i, BindingScope::MATERIAL);
                        graph.link(b->valueOutput(), i);
                        parameters.insert({i->binding()->name(), i});
                    } else {
                        auto b = create_binding_node(i, BindingScope::VERTEX);
                        graph.link(b->valueOutput(), i);
                        vertexInputs.insert({i->binding()->name(), generate_upcast(i, it->second)});
                    }
                }
            }
        }
    }

    AbstractInput* generate_upcast(AbstractInput* in, GLSLType glType) {
        if (in->glType() == glType)
            return in;
        if (in->glType().arrayDims.size() > 0)
            throw std::logic_error("array upcasts not implemented");
        if (in->glType().baseType == "vec4") {
            if (glType.baseType == "vec3") {
                auto cast = graph.add<Vec4FromVec3>();
                graph.sandwich(&cast->xyz, &cast->xyzw, in);
                return &cast->xyz;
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
#ifndef NDEBUG
        for (auto n : sorted) {
            hf_dbg("{0} ({1}):", typeid(*n), n);
            for (auto i : n->inputs())
                if (i->source() != nullptr)
                    hf_dbg("  {0} <-- {1}", i->glType().baseType, i->source()->node());
            for (auto o : n->outputs()) {
                const auto t = o->targets();
                if (t.size() > 0)
                    hf_dbg("  {0} --> {1}", o->glType().baseType, o);
            }
        }
#endif
        return sorted;
    }
};

HOTFISH_PUBLIC ShaderDef ShaderGraph::compile(const std::list<NameDef>& vertexAttributes) const {
    auto builder = DefBuilder(*this, vertexAttributes);
    return builder.def;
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

HOTFISH_PUBLIC std::vector<uint32_t> ExecutableShaderStage::spirv() const {
    const auto* shaderDef = this->def.shaderDef;
    if (shaderDef != nullptr)
        validatePipelineBinding(shaderDef, this);
    auto type = ShaderType(this->def.type);
    auto shader = ShaderCompilerProvider::glsl(type);
    std::string pre;
    std::string defs;
    if (type == ShaderType::vertex) {
        pre = VertexPreamble;
        defs = stageIO(this->def.impl->vertexAttributes, this->def.outputs);
    } else {
        pre = FragmentPreamble;
        defs += stageIO(this->def.inputs, {});
    }
    if (this->pipeline.parameters.size() > 0) {
        defs += structDef("Material", 'm', this->pipeline.parameters);
        defs += "layout(std430, binding = 3) buffer MaterialSSBO { Material materials[]; };\n";
    }
    std::string pcs = structLayout("layout(push_constant) uniform PER_OBJECT",
                                   0, this->pipeline.pushConstants, "pc");
    hf_dbg("{0}\n{1}\n{2}\n{3}", pre, defs, pcs, this->def.impl->main);
    shader.compile(pre, defs, pcs, this->def.impl->main);
    return shader.link();
}

}

}
