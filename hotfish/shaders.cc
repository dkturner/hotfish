#include <hotfish/shaders.hpp>

#include <cassert>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <list>
#include <sstream>

#define HOTFISH_SAUCE
#include "common.hpp"
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>
#include <ShaderWriter/FragmentWriter.hpp>

using namespace glslang;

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
    hotfish::Shader link() {
        EShMessages messages = (EShMessages)(EShMsgDefault | EShMsgVulkanRules | EShMsgSpvRules);
        if (!program.link(messages))
            throw hotfish::ShaderCompileError(program.getInfoLog());
        std::vector<uint32_t> spirv;
        GlslangToSpv(*program.getIntermediate(language), spirv);
        return hotfish::Shader(spirv.begin(), spirv.end());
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
    void compile(std::string_view source) {
        const char* ss[1];
        int ll[1];
        ss[0] = source.data();
        ll[0] = source.size();
        shader.setStringsWithLengths(ss, ll, 1);
        EShMessages messages = (EShMessages)(EShMsgDefault | EShMsgVulkanRules | EShMsgSpvRules);
        if (!shader.parse(&resources, 100, false, messages))
            throw hotfish::ShaderCompileError(shader.getInfoLog());
    }

    hotfish::Shader link() {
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

thread_local HOTFISH_PUBLIC ShaderBase* ShaderBase::cur;

Shader HOTFISH_PUBLIC FragmentShader::compile() {
    sdw::FragmentWriter w;
    int idx = 0;
    for (auto in : inputs) {
        switch (in.glTypeId) {
            case Float::glTypeId(): w.declInput<sdw::Float>(in.name, idx++); break;
        }
    }
}

} // namespace shader
} // namespace hotfish
