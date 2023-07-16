#include <list>
#include <fstream>
#include <sstream>
#include <cassert>
#include <hotfish/hotfish.hpp>
#define HOTFISH_SAUCE
#include "common.hpp"
#include <shaderc/shaderc.hpp>

IResourcePool::~IResourcePool() {
    assert("object destructed without being disposed" && !this->isDisposed);
}

void IResourcePool::dispose()  {
    std::list<IResourcePool*> childrenToDispose(this->children.begin(), this->children.end());
    for (auto child : childrenToDispose)
        child->dispose();
    if (!this->isDisposed)
        this->dispose(true);
    this->isDisposed = true;
    if (this->parent != nullptr) {
        this->parent->detach(this);
        this->parent = nullptr;
    }
}

void IResourcePool::attach(IResourcePool* child) {
    if (this->isDisposed)
        throw std::runtime_error("cannot attached to disposed resource pool");
    this->children.insert(child);
    child->parent = this;
}

void IResourcePool::detach(IResourcePool* child) {
    child->parent = nullptr;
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

    Shader Shader::fromFile(const std::string& filename)
    {
        std::ifstream file(filename);
        if (file.rdstate() & std::ios_base::failbit)
            throw std::runtime_error("file not found");
        return Shader(file);
    }

    Shader Shader::compile(const std::string& source, ShaderType type)
    {
        auto compiler = shaderc::Compiler();
        auto options = shaderc::CompileOptions();
        auto kind = shaderc_shader_kind::shaderc_glsl_infer_from_source;
        switch (type) {
            case ShaderType::vertex: kind = shaderc_shader_kind::shaderc_vertex_shader; break;
            case ShaderType::fragment: kind = shaderc_shader_kind::shaderc_fragment_shader; break;
            case ShaderType::geometry: kind = shaderc_shader_kind::shaderc_geometry_shader; break;
            case ShaderType::compute: kind = shaderc_shader_kind::shaderc_compute_shader; break;
        }
        options.SetTargetSpirv(shaderc_spirv_version::shaderc_spirv_version_1_6);
        options.SetTargetEnvironment(shaderc_target_env::shaderc_target_env_vulkan, shaderc_env_version::shaderc_env_version_vulkan_1_3);
        options.SetOptimizationLevel(shaderc_optimization_level::shaderc_optimization_level_performance);
        options.SetAutoBindUniforms(true);
        options.SetAutoMapLocations(true);
        options.SetAutoSampledTextures(true);
        auto result = compiler.CompileGlslToSpv(source, kind, "source", options);
        if (result.GetCompilationStatus() != shaderc_compilation_status::shaderc_compilation_status_success)
            throw ShaderCompileError(result.GetErrorMessage());
        return Shader(result.begin(), result.end());
    }
}