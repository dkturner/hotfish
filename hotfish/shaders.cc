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
#include <hotfish/shadergraph.hpp>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>

using namespace glslang;

const char* VertexPreamble = R"SHADER(
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} _cam;

)SHADER";

const char* FragmentPreamble = R"SHADER(
#version 450 core
#extension GL_EXT_nonuniform_qualifier : enable

#define M_PI 3.1415926535897932384626433832795

layout(location = 0) out vec4 outColor;

float phongShading(vec4 material, vec3 eyeDir, vec3 lightDir, vec3 normal) {
    vec3 refl = 2 * dot(normal, lightDir) * normal - lightDir;
    return material.x + material.y * dot(lightDir, normal) + material.z * pow(dot(refl, eyeDir), material.w);
}

float avoidDivideByZero (float value) {
  float signValue = sign(value);
  return (1. * abs(sign(value))) / (value + (abs(sign(value)) - 1.));
}

// Based on glTF reference implementation
/*
vec4 pbr(vec3 V, vec3 N, vec3 L, vec3 diffuseColor, vec3 specularColor, vec2 uv, int materialIndex) {
    vec3 H = normalize(L + V);
    float NoV = dot(N, V);
    float NoL = dot(N, L);
    float NoH = dot(N, H);
    float HoV = dot(V, H);
    float HoL = dot(H, L);
    float chi = step(0, NoH) * step(0, HoV) * step(0, HoL);

    float roughness = ma.mat[materialIndex].roughness;
    float metalness = ma.mat[materialIndex].metallic;
    if (ma.mat[materialIndex].metallicRoughnessTexture >= 0) {
        vec4 mrn = texture(samplers[ma.mat[materialIndex].metallicRoughnessTexture], uv);
        roughness *= mrn.g;
        metalness *= mrn.b;
    }
    vec4 baseColor = ma.mat[materialIndex].baseColor;
    if (ma.mat[materialIndex].baseColorTexture >= 0) { 
        baseColor = texture(samplers[ma.mat[materialIndex].baseColorTexture], uv);
        //baseColor = vec4(1,uv.x,uv.y,1);
        //baseColor = vec4(N, 1);
    }
    else if(pc.textureIndex >= 0)
        baseColor *= texture(samplers[pc.textureIndex], uv);

    float r2 = roughness * roughness;
    float Gv = NoV + sqrt((NoV - NoV*r2) * NoV + r2);
    float Gl = NoL + sqrt((NoL - NoL*r2) * NoL + r2);
    float dd = NoH*NoH * (r2 - 1) + 1;
    float D = r2 * NoH * avoidDivideByZero(M_PI * dd * dd);
    float GGX = chi * D * avoidDivideByZero(Gv * Gl);

    // float schlick = pow(1 - VoH, 5);
    // vec4 metal_brdf = GGX * vec4(baseColor.rgb + (1 - baseColor.rgb) * schlick, baseColor.a);
    // vec4 diffuse_brdf = vec4(baseColor.rgb / M_PI, baseColor.a);
    // vec3 f0 = materials[materialIndex].specular;
    // vec4 specular_brdf = vec4(f0 + (1 - f0) * schlick, baseColor.a); // .a ??
    // vec4 dialectric_brdf = mix(diffuse_brdf, specular_brdf, 0.04 + (1 - 0.04)*schlick);
    // return mix(dialectric_brdf, metal_brdf, metalness);
    const vec3 black = vec3(0);
    const vec3 dial = vec3(0.04);
    vec3 c_diff = mix(baseColor.rgb, black, metalness);
    vec3 f0 = mix(dial, baseColor.rgb, metalness);
    vec3 F = f0 + (1 - f0) * pow(1 - abs(HoV), 5);
    vec3 f_diffuse = diffuseColor * (1 - F) / M_PI * c_diff;
    vec3 f_specular = specularColor * F * GGX;
    return vec4(f_diffuse + f_specular, baseColor.a);
}
*/

)SHADER";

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
            case hotfish::ShaderType::computeShader:
                return ShaderCompiler(EShLangCompute);
            case hotfish::ShaderType::fragmentShader:
                return ShaderCompiler(EShLangFragment);
            case hotfish::ShaderType::vertexShader:
                return ShaderCompiler(EShLangVertex);
            case hotfish::ShaderType::geometryShader:
                return ShaderCompiler(EShLangGeometry);
            case hotfish::ShaderType::tesselationControlShader:
                return ShaderCompiler(EShLangTessControl);
            case hotfish::ShaderType::tesselationEvaluationShader:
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
            if (me.in.binding() != nullptr) return s << "binding(" << me.in.binding()->name() << ")"; //throw std::logic_error("not implemented");
            return literal(s, me.in);
        }
    };

    InputStreamer input(AbstractInput& in) { return InputStreamer(this, in); }

    CodeGen(std::ostream& str, const std::vector<Node*>& nodes,
            const std::vector<StageTransitionNode*>& transitions,
            std::unordered_map<AbstractOutput*, std::string>& symtab)
        : str(str), nodes(nodes), transitions(transitions), symtab(symtab) {}

    void visit(PhysicallyBasedMaterial* node) override {
        str << symtab[&node->color] << " = pbr(" << input(node->baseColor)
            << "," << input(node->metallic) << "," << input(node->roughness)
            << "," << input(node->IOR) << "," << input(node->alpha) << ","
            << input(node->normal) << ");" << std::endl;
    }
    void visit(StageTransitionNode* node, std::string_view glType) override {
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
        str << symtab[&node->xyzw] << " = vec4(" << input(node->xyz) << ","
            << input(node->w) << ")" << std::endl;
    }
    void visit(VertexPosition* node) override {
        str << "gl_Position = " << input(node->position) << ";" << std::endl;
    }
    void visit(FragmentColor* node) override {
        str << "outColor = " << input(node->color) << ";" << std::endl;
    }
    void visit(BindingNode* node) override {
        str << symtab[node->outputs()[0]] << " = ";
        switch (node->scope()) {
            case BindingScope::VERTEX: str << "v_" << node->name(); break;
            default: throw std::logic_error("not implemented");
        }
        str << ";" << std::endl;
    }
};

struct DefBuilder {
    ShaderGraph graph;
    ShaderDef def;
    std::unordered_map<std::string, std::string> vertexAttributes;
    std::unordered_multimap<std::string, AbstractInput*> parameters;
    std::unordered_multimap<std::string, AbstractInput*> vertexInputs;
    std::vector<StageTransitionNode*> transitions;
    std::vector<Node*> vertexNodes;
    std::vector<Node*> fragmentNodes;
    SymbolMap vertexSyms;
    SymbolMap fragmentSyms;
    std::stringstream vertexMain;
    std::stringstream fragmentMain;

    DefBuilder(const ShaderGraph& graph,
               const std::list<VertexAttributeDecl>& vertexAttributes)
        : graph(graph) {
        for (auto& a : vertexAttributes)
            this->vertexAttributes.insert_or_assign(a.name, a.glType);
        add_default_attributes();
        upcast_inputs();
        split_shaders();
        vertexNodes = topo_sort(vertexNodes);
        fragmentNodes = topo_sort(fragmentNodes);
        vertexMain << "void main() {" << std::endl;
        fragmentMain << "void main() {" << std::endl;
        vertexSyms = generate_symbols(vertexNodes, vertexMain);
        fragmentSyms = generate_symbols(fragmentNodes, fragmentMain);
        CodeGen vcg(vertexMain, vertexNodes, transitions, vertexSyms);
        for (auto n : vertexNodes) n->receive(&vcg);
        CodeGen fcg(fragmentMain, fragmentNodes, transitions, fragmentSyms);
        for (auto n : fragmentNodes) n->receive(&fcg);
        vertexMain << "}" << std::endl;
        fragmentMain << "}" << std::endl;
        std::cout << fragmentMain.str();
        std::cout << vertexMain.str();
        //
        // we need ParameterBinding and StageInputBinding
        //
        // add_missing_shaders();
        // topo_sort();
        // generate_code();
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
    }

    void split_shaders() {
        std::deque<Node*> fq, vq;
        for (auto n : graph.nodes()) {
            if (dynamic_cast<FragmentOutput*>(n) != nullptr)
                fq.push_back(n);
            else if (dynamic_cast<VertexOutput*>(n) != nullptr)
                vq.push_back(n);
        }
        if (vq.empty()) {
            auto glPos = graph.add<VertexPosition>();
            glPos->position = binding("position");
            vq.push_back(glPos);
        }
        if (fq.empty()) {
            // this will be a boring shader...
            auto clr = graph.add<FragmentColor>();
            auto pbr = graph.add<PhysicallyBasedMaterial>();
            clr->color = pbr->color;
            fq.push_back(clr);
        }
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
        if (in->glType() == "vec3") return cons_binding<Vec3f>(scope, in->binding()->name());
        else if (in->glType() == "vec4") return cons_binding<Vec4f>(scope, in->binding()->name());
        else if (in->glType() == "float") return cons_binding<float>(scope, in->binding()->name());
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

    AbstractInput* generate_upcast(AbstractInput* in, std::string_view glType) {
        if (in->glType() == glType)
            return in;
        if (in->glType() == "vec4") {
            if (glType == "vec3") {
                auto cast = graph.add<Vec4FromVec3>();
                graph.sandwich(&cast->xyz, &cast->xyzw, in);
                return &cast->xyz;
            }
        }
        throw ShaderCompileError(std::string("Cannot convert ") +
                                 std::string(glType) + std::string(" to ") +
                                 std::string(in->glType()));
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

HOTFISH_PUBLIC ShaderDef ShaderGraph::compile(const std::list<VertexAttributeDecl>& vertexAttributes) const {
    auto builder = DefBuilder(*this, vertexAttributes);
    // work out input layout
    // generate input layout code
    // generate main code
    // compile code
    return builder.def;
}

HOTFISH_PUBLIC std::vector<uint32_t> ShaderDef::spirv() const noexcept {
    auto shader = ShaderCompilerProvider::glsl(ShaderType::fragmentShader);
    shader.compile(FragmentPreamble, "void main() {}");
    return shader.link();
}

}

}
