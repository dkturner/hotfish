#include <list>
#include <fstream>
#include <sstream>
#include <cassert>
#define HOTFISH_SAUCE
#define VMA_IMPLEMENTATION
#include "common.hpp"
#include <shaderc/shaderc.hpp>

IResourceOwner::~IResourceOwner() {
    assert(this->isDisposed && "object destructed without being disposed");
}

void IResourceOwner::dispose()  {
    if (this->isDisposed)
        return;
    this->isDisposed = true;
    auto childrenToDispose = std::move(children);
    auto parentsToDetach = std::move(parents);
    children.clear();
    parents.clear();
    for (auto child : childrenToDispose)
        child->dispose();
    this->dispose(true);
    for (auto parent : parentsToDetach)
        parent->detach(this);
    parents.clear();
    children.clear();
}

void IResourceOwner::attach(IResourceOwner* child) {
    if (this->isDisposed)
        throw std::runtime_error("cannot attached to disposed resource pool");
    this->children.insert(child);
    child->parents.insert(this);
}

void IResourceOwner::detach(IResourceOwner* child) {
    child->parents.erase(this);
    this->children.erase(child);
}


namespace hotfish {
    Shader::Shader(const std::istream& stream)
    {
        std::ostringstream ss;
        ss << stream.rdbuf();
        const std::string& str = ss.str();
        if ((str.length() & 3) != 0)
            throw std::runtime_error("shader binary length must be a multiple of four");
        const uint32_t* begin = reinterpret_cast<const uint32_t*>(str.data());
        const uint32_t* end = begin + (str.length() >> 2);
        this->array = std::vector<uint32_t>(begin, end);
    }

    Shader Shader::fromFile(std::string_view filename)
    {
        std::ifstream file(filename.data());
        if (file.rdstate() & std::ios_base::failbit)
            throw std::runtime_error("file not found");
        return Shader(file);
    }

    Shader Shader::compile(std::string_view source, ShaderType type)
    {
        auto compiler = shaderc::Compiler();
        auto options = shaderc::CompileOptions();
        auto kind = shaderc_shader_kind::shaderc_glsl_infer_from_source;
        switch (type) {
            case ShaderType::vertex: kind = shaderc_shader_kind::shaderc_vertex_shader; break;
            case ShaderType::fragment: kind = shaderc_shader_kind::shaderc_fragment_shader; break;
            case ShaderType::geometry: kind = shaderc_shader_kind::shaderc_geometry_shader; break;
            case ShaderType::compute: kind = shaderc_shader_kind::shaderc_compute_shader; break;
            default: throw std::runtime_error("unexpected ShaderType argument");
        }
        options.SetTargetSpirv(shaderc_spirv_version::shaderc_spirv_version_1_6);
        options.SetTargetEnvironment(shaderc_target_env::shaderc_target_env_vulkan, shaderc_env_version::shaderc_env_version_vulkan_1_3);
        options.SetOptimizationLevel(shaderc_optimization_level::shaderc_optimization_level_performance);
        //options.SetAutoBindUniforms(true);
        //options.SetAutoMapLocations(true);
        //options.SetAutoSampledTextures(true);
        auto result = compiler.CompileGlslToSpv(source.data(), kind, "source", options);
        if (result.GetCompilationStatus() != shaderc_compilation_status::shaderc_compilation_status_success)
            throw ShaderCompileError(result.GetErrorMessage());
        return Shader(result.cbegin(), result.cend());
    }
}