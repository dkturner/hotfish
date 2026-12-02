#define HOTFISH_SAUCE
#include "bindings.hpp"
#include "pyobjectreader.hpp"

#include <hotfish/scenegraph.hpp>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <fstream>

namespace hotfish::python {
namespace {

using namespace scene;
using Matrix = std::array<std::array<float, 4>, 4>;
using Vec3 = std::array<float, 3>;

std::ifstream openSceneFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("cannot open scene file: " + path.string());
    return stream;
}

template <typename Loader>
SceneNode* loadScene(Scene& scene, const std::filesystem::path& path, Loader loader) {
    auto stream = openSceneFile(path);
    const auto directory = path.parent_path().string();
    return (scene.*loader)(stream, ResourceCollection::fileResolver(directory));
}

Texture* textureFromFile(Scene& scene, const std::filesystem::path& path) {
    auto stream = openSceneFile(path);
    auto resource = scene.resources.add(std::istreambuf_iterator<char>(stream), {});
    return scene.add<Texture>(resource);
}

void requireSameScene(const Scene& scene, const SceneNode& node) {
    if (&scene != node.scene)
        throw py::value_error("node belongs to another scene");
}

template <typename Nodes>
py::tuple nodeTuple(Nodes nodes, const py::object& owner) {
    py::tuple result(nodes.size());
    std::size_t index = 0;
    for (auto* node : nodes)
        result[index++] = py::cast(node, py::return_value_policy::reference_internal, owner);
    return result;
}

template <typename T>
T* named(T* node, std::string name) {
    node->name = std::move(name);
    return node;
}

Matrix copyMatrix(const auto& matrix) {
    Matrix result;
    for (std::size_t column = 0; column < result.size(); ++column)
        for (std::size_t row = 0; row < result[column].size(); ++row)
            result[column][row] = matrix[column][row];
    return result;
}

class SceneResource {
public:
    explicit SceneResource(std::string data) : data(std::move(data)) {}
    std::string data;
};

// Copy into Python-owned storage while the mesh resources are valid. A Python
// reader can then outlive the scene or an explicit releaseResources() call.
class MeshStream : public DataStream {
public:
    explicit MeshStream(std::unique_ptr<DataStream> source) : data(source->bytesRemaining(), '\0') {
        if (!data.empty() && source->fetchChunk(data.data(), data.size()) != data.size())
            throw std::runtime_error("incomplete mesh data");
    }

    std::size_t bytesRemaining() override { return data.size() - offset; }
    std::size_t fetchChunk(char* output, std::size_t size) override {
        size = std::min(size, bytesRemaining());
        if (size) {
            std::memcpy(output, data.data() + offset, size);
            offset += size;
        }
        return size;
    }

private:
    std::string data;
    std::size_t offset = 0;
};

template <typename Operation>
py::object withParameter(Material& material, std::string_view name, const Operation& apply) {
    auto* technique = material.technique();
    if (!technique)
        throw py::value_error("material has no technique");
    const auto& fields = technique->configuration.parameters;
    const auto [found, index] = fields.find(name);
    if (!found)
        throw py::key_error(std::string(name));
    const auto& type = fields[index].type;
    if (!type.arrayDims.empty())
        throw py::type_error("array-valued material parameters are not exposed in Python");
    auto& values = material.params();
    const auto base = type.baseType;
    if (base == "float") return apply(values.member<float>(name));
    if (base == "int") return apply(values.member<std::int32_t>(name));
    if (base == "uint") return apply(values.member<std::uint32_t>(name));
    if (base == "bool") return apply(values.member<bool>(name));
    if (base == "vec2") return apply(values.member<std::array<float, 2>>(name));
    if (base == "vec3") return apply(values.member<std::array<float, 3>>(name));
    if (base == "vec4") return apply(values.member<std::array<float, 4>>(name));
    if (base == "ivec2") return apply(values.member<std::array<std::int32_t, 2>>(name));
    if (base == "ivec3") return apply(values.member<std::array<std::int32_t, 3>>(name));
    if (base == "mat3") return apply(values.member<std::array<std::array<float, 3>, 3>>(name));
    if (base == "mat4") return apply(values.member<Matrix>(name));
    throw py::type_error("unsupported material parameter type");
}

} // namespace

void bindScene(py::module_& root) {
    using namespace scene;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("pyscene", "Scene graphs, mesh assets and render graphs.");

    py::class_<Scene> scene(module, "Scene");
    borrowed_class<SceneNode> node(module, "SceneNode");
    borrowed_class<ContainerBase, SceneNode> containerBase(module, "ContainerBase");
    borrowed_class<Container, ContainerBase> container(module, "Container");
    borrowed_class<Parallel, ContainerBase> parallel(module, "Parallel");
    borrowed_class<Apply, ContainerBase> apply(module, "Apply");
    borrowed_class<Transform, SceneNode> transform(module, "Transform");
    borrowed_class<Texture, SceneNode> texture(module, "Texture");
    borrowed_class<Mesh, SceneNode> mesh(module, "Mesh");
    borrowed_class<Technique, ContainerBase> technique(module, "Technique");
    borrowed_class<Material, ContainerBase> material(module, "Material");
    borrowed_class<Horizon, SceneNode> horizon(module, "Horizon");
    borrowed_class<Light, SceneNode>(module, "Light");
    py::class_<RenderGraphBuilder> builder(module, "RenderGraphBuilder");
    py::class_<RenderGraph> graph(module, "RenderGraph");
    borrowed_class<Drawable> drawable(module, "Drawable");
    borrowed_class<Animation> animation(module, "Animation");

    py::class_<SceneResource>(module, "SceneResource", py::buffer_protocol())
        .def_property_readonly("size", [](const SceneResource& resource) { return resource.data.size(); })
        .def("__bytes__", [](const SceneResource& resource) { return py::bytes(resource.data); })
        .def_buffer([](const SceneResource& resource) {
            return py::buffer_info(resource.data.data(), static_cast<py::ssize_t>(resource.data.size()));
        });
    py::class_<VertexAttribute>(module, "VertexAttribute")
        .def_readonly("name", &VertexAttribute::name).def_readonly("type", &VertexAttribute::type);

    scene
        .def(py::init<>())
        .def("loadWavefrontObj", [](Scene& scene, const std::filesystem::path& path) {
            auto stream = openSceneFile(path);
            return scene.loadWavefrontObj(stream);
        }, py::arg("filename"), Policy::reference_internal)
        .def("loadglTF", [](Scene& scene, const std::filesystem::path& path) {
            return loadScene(scene, path, py::overload_cast<std::istream&, resource_resolver_t>(&Scene::loadglTF));
        }, py::arg("filename"), Policy::reference_internal)
        .def("loadBlender", [](Scene& scene, const std::filesystem::path& path) {
            return loadScene(scene, path, py::overload_cast<std::istream&, resource_resolver_t>(&Scene::loadBlender));
        }, py::arg("filename"), Policy::reference_internal)
        .def("addResource", [](Scene& scene, py::object input) {
            auto data = objectBytes(input);
            return scene.resources.add(data.cbegin(), data.cend());
        }, py::arg("data"))
        .def("resource", [](Scene& scene, resource_t index) {
            auto stream = scene.resources.getStream(index);
            std::string data(stream->bytesRemaining(), '\0');
            if (!data.empty())
                stream->fetchChunk(data.data(), data.size());
            return SceneResource(std::move(data));
        }, py::arg("index"))
        .def("releaseResources", [](Scene& scene) { scene.resources.releaseAll(); })
        .def("__getitem__", [](const Scene& scene, const std::string& name) {
            try {
                return scene.nodes[name];
            } catch (const std::out_of_range&) {
                throw py::key_error(name);
            }
        }, Policy::reference_internal)
        .def("__setitem__", [](Scene& scene, const std::string& name, SceneNode& node) {
            requireSameScene(scene, node);
            scene.nodes[name] = &node;
        })
        .def_property_readonly("nodes", [](py::object self) {
            py::dict result;
            for (const auto& [name, node] : self.cast<Scene&>().nodes)
                result[py::str(name)] = py::cast(node, Policy::reference_internal, self);
            return result;
        })
        .def_property_readonly("all", [](py::object self) { return nodeTuple(self.cast<Scene&>().all, self); })
        .def("addContainer", [](Scene& scene, std::string name) {
            return named(scene.add<Container>(), std::move(name));
        }, py::arg("name") = "", Policy::reference_internal)
        .def("addParallel", [](Scene& scene, std::string name) {
            return named(scene.add<Parallel>(), std::move(name));
        }, py::arg("name") = "", Policy::reference_internal)
        .def("addApply", [](Scene& scene, std::string_view name) {
            return scene.add<Apply>(name);
        }, py::arg("name") = "", Policy::reference_internal)
        .def("addTransform", [](Scene& scene, const std::optional<Matrix>& matrix, std::string name) {
            auto* transform = named(scene.add<Transform>(), std::move(name));
            if (matrix)
                transform->set(*matrix);
            return transform;
        }, py::arg("matrix") = py::none(), py::arg("name") = "", Policy::reference_internal)
        .def("addTexture", textureFromFile, py::arg("filename"), Policy::reference_internal)
        .def("addTexture", [](Scene& scene, resource_t resource) {
            scene.resources.getStream(resource);
            return scene.add<Texture>(resource);
        }, py::arg("resource"), Policy::reference_internal)
        .def("builtinTechnique", &Scene::builtinTechnique, py::arg("name"), Policy::reference_internal)
        .def("addMaterial", [](Scene& scene, std::string_view technique, std::string name) {
            return named(scene.add<Material>(technique), std::move(name));
        }, py::arg("technique") = "pbr", py::arg("name") = "", Policy::reference_internal)
        .def("addMaterial", [](Scene& scene, Technique& technique, std::string name) {
            requireSameScene(scene, technique);
            return named(scene.add<Material>(&technique), std::move(name));
        }, py::arg("technique"), py::arg("name") = "", Policy::reference_internal)
        .def("addHorizon", [](Scene& scene, Material& material) {
            requireSameScene(scene, material);
            return scene.add<Horizon>(&material);
        }, py::arg("material"), Policy::reference_internal)
        .def("addLight", [](Scene& scene, std::string name) {
            return named(scene.add<Light>(), std::move(name));
        }, py::arg("name") = "", Policy::reference_internal)
        .def("addRenderer", &Scene::addRenderer, py::keep_alive<0, 1>())
        .def("createDrawables", [](py::object self, py::object resources,
                                   const std::vector<SceneNode*>& nodes, py::object pass) {
            auto& scene = self.cast<Scene&>();
            auto builder = scene.addRenderer();
            std::vector<drawable_id> ids;
            for (auto* node : nodes) {
                if (!node)
                    throw py::type_error("expected a scene node");
                requireSameScene(scene, *node);
                ids.push_back(builder->addDrawable(node));
            }
            auto native = builder->create(&resources.cast<ResourceGroup&>(), pass.cast<RenderPass*>());
            auto* renderGraph = native.get();
            auto owner = py::cast(std::move(native));
            py::detail::keep_alive_impl(owner, self);
            py::detail::keep_alive_impl(owner, resources);
            if (!pass.is_none())
                py::detail::keep_alive_impl(owner, pass);
            py::tuple result(ids.size() + 1);
            result[0] = owner;
            for (std::size_t i = 0; i < ids.size(); ++i)
                result[i + 1] = py::cast(renderGraph->drawable(ids[i]), Policy::reference_internal, owner);
            return result;
        }, py::arg("resourceGroup").none(false), py::arg("nodes"), py::arg("renderPass") = py::none());

    node
        .def_readwrite("name", &SceneNode::name)
        .def_readwrite("properties", &SceneNode::properties)
        .def_property_readonly("scene", [](SceneNode& node) { return node.scene; }, Policy::reference)
        .def("find", [](SceneNode& node, std::string_view name) { return node.find(name); },
             py::arg("name"), Policy::reference_internal)
        .def("__getitem__", [](SceneNode& node, std::string_view name) { return node.find(name); },
             Policy::reference_internal);
    containerBase
        .def("__len__", &ContainerBase::size)
        .def_property_readonly("children", [](py::object self) {
            return nodeTuple(self.cast<ContainerBase&>().children, self);
        });
    container
        .def("add", [](Container& owner, SceneNode& child) { requireSameScene(*owner.scene, child); owner.add(&child); })
        .def("remove", [](Container& owner, SceneNode& child) { owner.remove(&child); });
    parallel
        .def("add", [](Parallel& owner, SceneNode& child) { requireSameScene(*owner.scene, child); owner.add(&child); })
        .def("remove", [](Parallel& owner, SceneNode& child) { owner.remove(&child); });
    apply
        .def("set", [](Apply& node, SceneNode& state) {
            requireSameScene(*node.scene, state);
            return node.set(&state);
        }, Policy::reference_internal)
        .def("then", [](Apply& node, SceneNode& action) {
            requireSameScene(*node.scene, action);
            return node.then(&action);
        }, Policy::reference_internal)
        .def_property_readonly("state", [](py::object self) { return nodeTuple(self.cast<Apply&>().state(), self); })
        .def_property_readonly("actions", [](py::object self) { return nodeTuple(self.cast<Apply&>().actions(), self); });
    transform
        .def_property("matrix", [](const Transform& value) { return copyMatrix(value.matrix); },
                     [](Transform& transform, const Matrix& matrix) { transform.set(matrix); },
                     "Matrix as four columns of four floats.")
        .def("rotate", &Transform::rotate, Policy::reference_internal)
        .def("translate", &Transform::translate, Policy::reference_internal)
        .def("scale", py::overload_cast<float>(&Transform::scale), Policy::reference_internal)
        .def("scale", py::overload_cast<float, float, float>(&Transform::scale), Policy::reference_internal);
    texture.def("imageResource", &Texture::imageResource);
    mesh
        .def("vertexAttributes", &Mesh::vertexAttributes)
        .def("topology", &Mesh::topology)
        .def("indexType", &Mesh::indexType)
        .def_property_readonly("indexCount", &Mesh::indexCount)
        .def("getVertexStream", [](const Mesh& mesh, std::string_view name) -> std::unique_ptr<DataStream> {
            return std::make_unique<MeshStream>(mesh.getVertexStream(name));
        }, py::arg("name"))
        .def("getIndexStream", [](const Mesh& mesh) -> std::unique_ptr<DataStream> {
            return std::make_unique<MeshStream>(mesh.getIndexStream());
        });
    technique
        .def("hasShader", &Technique::hasShader)
        .def("setShader", &Technique::setShader)
        .def("shader", [](const Technique& technique, ShaderType type) { return Shader(technique.shader(type)); })
        .def("createMaterial", &Technique::createMaterial, Policy::reference_internal);
    material
        .def("technique", &Material::technique, Policy::reference_internal)
        .def("setTechnique", &Material::setTechnique, Policy::reference_internal)
        .def("param", [](Material& material, std::string_view name) {
            return withParameter(material, name, [](const auto& value) { return py::cast(value); });
        }, py::arg("name"))
        .def("setParam", [](Material& material, std::string_view name, py::object value) -> Material& {
            withParameter(material, name, [&](auto& parameter) -> py::object {
                parameter = value.cast<std::remove_cvref_t<decltype(parameter)>>();
                return py::none();
            });
            return material;
        }, py::arg("name"), py::arg("value"), Policy::reference_internal)
        .def("texture", &Material::texture, Policy::reference_internal)
        .def("bindTexture", [](Material& material, std::string_view slot, Texture* texture) {
            if (texture)
                requireSameScene(*material.scene, *texture);
            return material.bindTexture(slot, texture);
        }, py::arg("slot"), py::arg("texture"), Policy::reference_internal)
        .def("bindTexture", [](Material& material, std::string_view slot, const std::filesystem::path& path) {
            material.texture(slot);
            return material.bindTexture(slot, textureFromFile(*material.scene, path));
        }, py::arg("slot"), py::arg("filename"), Policy::reference_internal);
    horizon.def_property("material", &Horizon::material, [](Horizon& horizon, Material& material) {
        requireSameScene(*horizon.scene, material);
        horizon.setMaterial(&material);
    }, Policy::reference_internal);

    builder
        .def("addDrawable", &RenderGraphBuilder::addDrawable, py::arg("node").none(false), py::keep_alive<1, 2>())
        .def("animateVertexAttribute", &RenderGraphBuilder::animateVertexAttribute,
             py::arg("mesh").none(false), py::arg("attribute"), py::arg("asynchronous") = false,
             py::keep_alive<1, 2>())
        .def("create", &RenderGraphBuilder::create, py::arg("resourceGroup").none(false),
             py::arg("renderPass") = nullptr, py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 3>());
    graph
        .def("window", &RenderGraph::window, Policy::reference)
        .def("drawable", &RenderGraph::drawable, py::arg("id"), Policy::reference_internal)
        .def("animation", &RenderGraph::animation, py::arg("id"), Policy::reference_internal)
        .def("camera", [](RenderGraph& graph, const Matrix& matrix) { graph.camera(matrix); },
             py::arg("view"), "Set a view matrix as four columns of four floats.")
        .def("camera", [](RenderGraph& graph, const Vec3& position, const Vec3& target,
                           const Vec3& up, float transition) { graph.camera(position, target, up, transition); },
             py::arg("position"), py::arg("target"), py::arg("up") = Vec3{0, 0, 1},
             py::arg("transitionSeconds") = 0)
        .def("view", [](const RenderGraph& graph) { return copyMatrix(graph.view<linalg::Mat4f>()); })
        .def("projection", [](const RenderGraph& graph) { return copyMatrix(graph.projection<linalg::Mat4f>()); })
        .def("worldRay", &RenderGraph::worldRay<Vec3>, py::arg("coordinate"))
        .def("screenCoordinate", &RenderGraph::screenCoordinate, py::arg("x"), py::arg("y"), py::arg("z"))
        .def("elapsedSeconds", [](RenderGraph& graph, PythonDrawContext& frame) {
            return graph.elapsedSeconds(&frame.get(graph.window()));
        }, py::arg("frame"));
    drawable.def("draw", [](Drawable& drawable, PythonDrawContext& frame, const std::optional<Matrix>& transform) {
        if (!transform) {
            drawable.draw(&frame.get());
            return;
        }
        std::array<float, 16> columns;
        for (std::size_t i = 0; i < transform->size(); ++i)
            std::copy((*transform)[i].begin(), (*transform)[i].end(), columns.begin() + i * 4);
        const float* matrix = columns.data();
        drawable.draw(&frame.get(), matrix);
    }, py::arg("frame"), py::arg("transform") = py::none(),
       "Draw using an optional transform given as four columns of four floats.");
    animation.def("write", [](Animation& animation, PythonDrawContext& frame, py::object input) {
        auto bytes = objectBytes(input);
        auto buffer = animation.beginWrite(&frame.get());
        if (bytes.size() > buffer.region.byteSize)
            throw py::value_error("data exceeds the animation buffer");
        if (!bytes.empty())
            buffer.region.buffer->setData(buffer.region.byteOffset, bytes.data(), bytes.size());
    }, py::arg("frame"), py::arg("data"));
}

} // namespace hotfish::python
