#include <cassert>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <list>
#include <sstream>

#define HOTFISH_SAUCE
#define VMA_IMPLEMENTATION
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <shaderc/shaderc.hpp>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#if !defined(NDEBUG) && defined(HOTFISH_TRACE)
static int hf__trace_indent = 0;

FunctionTracer::FunctionTracer(const char* name, const char* id) {
    m_name = name;
    m_id = id;
    std::cout << std::setfill(' ') << std::setw(2*hf__trace_indent + 1) << ' '
              << "->" << name << "[#" << id << ']' << std::endl;
    ++hf__trace_indent;
}

FunctionTracer::~FunctionTracer() {
    --hf__trace_indent;
    std::cout << std::setfill(' ') << std::setw(2*hf__trace_indent + 1) << ' '
              << "<-" << m_name << "[#" << m_id << ']' << std::endl;
}

void ldebug(const char* message) {
    std::cout << message << std::endl;
}

static std::map<void*, std::string> hf__trace_ids;

const char* hf__trace_getid(void* obj) {
    auto it = hf__trace_ids.find(obj);
    if (it != hf__trace_ids.end())
        return it->second.data();
    int id = std::size(hf__trace_ids);
    auto str = std::to_string(id);
    hf__trace_ids[obj] = str;
    return hf__trace_ids[obj].data();
}

#endif

IResourceOwner::~IResourceOwner() {
#if !defined(NDEBUG) && defined(HOTFISH_TRACE)
    assert(this->isDisposed && "object destructed without being disposed");
#endif
}

void IResourceOwner::dispose()  {
    if (this->isDisposed) return;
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
}

void IResourceOwner::attach(IResourceOwner* child) {
    if (this->isDisposed)
        throw std::runtime_error("cannot attached to disposed resource pool");
    this->children.insert(child);
    child->parents.insert(this);
}

void IResourceOwner::detach(IResourceOwner* child) {
    if (!child->isDisposed) child->parents.erase(this);
    if (!this->isDisposed)
        this->children.erase(child);
}

static int stb_read(void* user, char* data, int size) {
    std::istream* stream = reinterpret_cast<std::istream*>(user);
    stream->read(data, size);
    return stream->gcount();
}

static void stb_skip(void* user, int n) {
    std::istream* stream = reinterpret_cast<std::istream*>(user);
    stream->seekg(n, std::_S_cur);
}

static int stb_eof(void* user) {
    std::istream* stream = reinterpret_cast<std::istream*>(user);
    return stream->eof();
}

inline stbi_io_callbacks stb_stream(std::istream& stream) {
    void* user = reinterpret_cast<void*>(&stream);
    return stbi_io_callbacks {
        .read = &stb_read,
        .skip = &stb_skip,
        .eof = &stb_eof
    };
}

ImageReader::ImageReader(std::istream& stream) {
    auto stbs = stb_stream(stream);
    pixels = stbi_load_from_callbacks(&stbs, &stream, &width, &height,
                                      &channels, STBI_rgb_alpha);
}

ImageReader::ImageReader(const char* data, size_t size) {
    pixels = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(data), size,
                                   &width, &height, &channels, STBI_rgb_alpha);
}

ImageReader::~ImageReader() {
    stbi_image_free(pixels);
}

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
    auto compiler = shaderc::Compiler();
    auto options = shaderc::CompileOptions();
    auto kind = shaderc_shader_kind::shaderc_glsl_infer_from_source;
    switch (type) {
        case vertexShader:
            kind = shaderc_shader_kind::shaderc_vertex_shader;
            break;
        case fragmentShader:
            kind = shaderc_shader_kind::shaderc_fragment_shader;
            break;
        case geometryShader:
            kind = shaderc_shader_kind::shaderc_geometry_shader;
            break;
        case computeShader:
            kind = shaderc_shader_kind::shaderc_compute_shader;
            break;
        default:
            throw std::runtime_error("unexpected ShaderType argument");
    }
    options.SetTargetSpirv(shaderc_spirv_version::shaderc_spirv_version_1_6);
    options.SetTargetEnvironment(
        shaderc_target_env::shaderc_target_env_vulkan,
        shaderc_env_version::shaderc_env_version_vulkan_1_3);
    options.SetOptimizationLevel(
        shaderc_optimization_level::shaderc_optimization_level_performance);
    // options.SetAutoBindUniforms(true);
    // options.SetAutoMapLocations(true);
    // options.SetAutoSampledTextures(true);
    auto result =
        compiler.CompileGlslToSpv(source.data(), kind, "source", options);
    if (result.GetCompilationStatus() !=
        shaderc_compilation_status::shaderc_compilation_status_success)
        throw ShaderCompileError(result.GetErrorMessage());
    return Shader(result.cbegin(), result.cend());
}

HOTFISH_PUBLIC Image* ResourceGroup::loadImageFromFile(std::string_view filename) {
    std::ifstream stream(filename.data(), std::ios::in | std::ios::binary);
    return loadImage(stream);
}

std::unique_ptr<std::istream> openFile(std::string_view path, std::string_view filename) {
    std::filesystem::path dir(path);
    std::filesystem::path file(filename);
    auto fullpath = dir / file;
    return std::make_unique<std::ifstream>(fullpath);
}

HOTFISH_PUBLIC resource_resolver_t Scene::fileResolver(std::string_view path) {
    return std::bind(openFile, path, std::placeholders::_1);
}

} // namespace hotfish