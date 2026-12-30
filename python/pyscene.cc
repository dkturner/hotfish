// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"
#include "pyobjectreader.hpp"

#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>
#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <fstream>
#include <limits>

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
SceneNode* loadScene(Scene& scene, const std::filesystem::path& path, MorphMode mode, Loader loader) {
    auto stream = openSceneFile(path);
    const auto directory = path.parent_path().string();
    return (scene.*loader)(stream, ResourceCollection::fileResolver(directory), mode);
}

/// Keep a GPU image alive for as long as the scene whose texture samples it.
void retainImage(const Scene& scene, Image& image) {
    py::detail::keep_alive_impl(py::cast(&scene, py::return_value_policy::reference),
                                py::cast(&image, py::return_value_policy::reference));
}

Texture* imageTexture(Scene& scene, Image& image) {
    auto* texture = scene.add<Texture>(&image);
    retainImage(scene, image);
    return texture;
}

Texture* textureFromFile(Scene& scene, const std::filesystem::path& path) {
    py::gil_scoped_release release;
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
    constexpr LightParameters lightDefaults;

    py::class_<Scene> scene(module, "Scene", HF_DOC(hotfish::scene::Scene));
    borrowed_class<SceneNode> node(module, "SceneNode", HF_DOC(hotfish::scene::SceneNode));
    borrowed_class<ContainerBase, SceneNode> containerBase(module, "ContainerBase",
         HF_DOC(hotfish::scene::ContainerBase));
    borrowed_class<Container, ContainerBase> container(module, "Container", HF_DOC(hotfish::scene::Container));
    borrowed_class<Parallel, ContainerBase> parallel(module, "Parallel", HF_DOC(hotfish::scene::Parallel));
    borrowed_class<Apply, ContainerBase> apply(module, "Apply", HF_DOC(hotfish::scene::Apply));
    borrowed_class<Transform, SceneNode> transform(module, "Transform", HF_DOC(hotfish::scene::Transform));
    borrowed_class<Texture, SceneNode> texture(module, "Texture", HF_DOC(hotfish::scene::Texture));
    borrowed_class<Mesh, SceneNode> mesh(module, "Mesh", HF_DOC(hotfish::scene::Mesh));
    borrowed_class<Technique, ContainerBase> technique(module, "Technique", HF_DOC(hotfish::scene::Technique));
    borrowed_class<Material, ContainerBase> material(module, "Material", HF_DOC(hotfish::scene::Material));
    borrowed_class<Horizon, SceneNode> horizon(module, "Horizon", HF_DOC(hotfish::scene::Horizon));
    py::enum_<LightType>(module, "LightType")
        .value("DIRECTIONAL", LightType::directional)
        .value("POINT", LightType::point)
        .value("SPOT", LightType::spot)
        .value("AREA", LightType::area);
    py::enum_<MorphMode>(module, "MorphMode", "Import mesh morph targets at their saved weights or retain editable targets.")
        .value("BAKE", MorphMode::bake)
        .value("RETAIN", MorphMode::retain);
    borrowed_class<Morph> morph(module, "Morph", "Morph targets of a mesh instance in a compiled drawable.");
    py::class_<ShadowSettings>(module, "ShadowSettings", HF_DOC(hotfish::scene::ShadowSettings))
        .def(py::init<uint32_t, float, float, uint32_t, uint32_t, float, float, float, float>(), py::kw_only(),
             py::arg("resolution") = 512, py::arg("depth_bias") = .00025f,
             py::arg("slope_bias") = 1.5f, py::arg("filter_radius") = 1,
             py::arg("cascade_count") = 1, py::arg("cascade_distance") = 50.f, py::arg("cascade_lambda") = .65f,
             py::arg("ssao_strength") = 0.f, py::arg("ssao_radius") = .5f)
        .def_readonly("resolution", &ShadowSettings::resolution, HF_DOC(hotfish::scene::ShadowSettings::resolution))
        .def_readonly("depth_bias", &ShadowSettings::depthBias, HF_DOC(hotfish::scene::ShadowSettings::depthBias))
        .def_readonly("slope_bias", &ShadowSettings::slopeBias, HF_DOC(hotfish::scene::ShadowSettings::slopeBias))
        .def_readonly("filter_radius", &ShadowSettings::filterRadius, HF_DOC(hotfish::scene::ShadowSettings::filterRadius))
        .def_readonly("cascade_count", &ShadowSettings::cascadeCount, HF_DOC(hotfish::scene::ShadowSettings::cascadeCount))
        .def_readonly("cascade_distance", &ShadowSettings::cascadeDistance, HF_DOC(hotfish::scene::ShadowSettings::cascadeDistance))
        .def_readonly("cascade_lambda", &ShadowSettings::cascadeLambda, HF_DOC(hotfish::scene::ShadowSettings::cascadeLambda))
        .def_readonly("ssao_strength", &ShadowSettings::ssaoStrength, HF_DOC(hotfish::scene::ShadowSettings::ssaoStrength))
        .def_readonly("ssao_radius", &ShadowSettings::ssaoRadius, HF_DOC(hotfish::scene::ShadowSettings::ssaoRadius));
    py::enum_<ShadowMode>(module, "ShadowMode")
        .value("AUTO", ShadowMode::automatic)
        .value("PER_LIGHT", ShadowMode::perLight)
        .value("DEFERRED", ShadowMode::deferred)
        .value("NONE", ShadowMode::none);
    borrowed_class<Light, SceneNode> light(module, "Light", HF_DOC(hotfish::scene::Light));
    py::class_<Environment, std::shared_ptr<Environment>>(module, "Environment", HF_DOC(hotfish::scene::Environment))
        .def(py::init<const std::filesystem::path&, unsigned>(), py::arg("path"), py::arg("resolution") = 128,
             py::call_guard<py::gil_scoped_release>(), "Bake an equirectangular Radiance HDR file.")
        .def_static("from_rgb", [](unsigned w, unsigned h, const std::vector<float>& pixels, unsigned size) {
            py::gil_scoped_release release;
            return std::make_shared<Environment>(w, h, pixels, size);
        }, py::arg("width"), py::arg("height"), py::arg("rgb"), py::arg("resolution") = 128,
           "Bake a flat sequence of linear RGB values, top row at +Z and centre facing +X.");
    py::class_<EnvironmentSettings>(module, "EnvironmentSettings", HF_DOC(hotfish::scene::EnvironmentSettings))
        .def(py::init<float, float, bool>(), py::arg("intensity") = 1.f, py::arg("rotation") = 0.f,
             py::arg("background") = true)
        .def_readonly("intensity", &EnvironmentSettings::intensity, HF_DOC(hotfish::scene::EnvironmentSettings::intensity))
        .def_readonly("rotation", &EnvironmentSettings::rotation, HF_DOC(hotfish::scene::EnvironmentSettings::rotation))
        .def_readonly("background", &EnvironmentSettings::background, HF_DOC(hotfish::scene::EnvironmentSettings::background));
    py::class_<PostProcessing>(module, "PostProcessing", HF_DOC(hotfish::scene::PostProcessing))
        .def(py::init<int, bool, float, float, float, bool>(), py::kw_only(), py::arg("samples") = 0,
             py::arg("temporal_aa") = false, py::arg("bloom") = 0.f, py::arg("lens_flare") = 0.f,
             py::arg("threshold") = 1.f, py::arg("dynamic_optics") = false)
        .def_readonly("dynamic_optics", &PostProcessing::dynamicOptics, HF_DOC(hotfish::scene::PostProcessing::dynamicOptics))
        .def_readonly("samples", &PostProcessing::samples, HF_DOC(hotfish::scene::PostProcessing::samples))
        .def_readonly("temporal_aa", &PostProcessing::temporalAA, HF_DOC(hotfish::scene::PostProcessing::temporalAA))
        .def_readonly("bloom", &PostProcessing::bloom, HF_DOC(hotfish::scene::PostProcessing::bloom))
        .def_readonly("lens_flare", &PostProcessing::lensFlare, HF_DOC(hotfish::scene::PostProcessing::lensFlare))
        .def_readonly("threshold", &PostProcessing::threshold, HF_DOC(hotfish::scene::PostProcessing::threshold));
    py::enum_<ViewSettings::Transform>(module, "ViewTransform", HF_DOC(hotfish::scene::ViewSettings::Transform))
        .value("NONE", ViewSettings::Transform::none, HF_DOC(hotfish::scene::ViewSettings::Transform::none))
        .value("STANDARD", ViewSettings::Transform::standard,
               HF_DOC(hotfish::scene::ViewSettings::Transform::standard))
        .value("AGX", ViewSettings::Transform::agx, HF_DOC(hotfish::scene::ViewSettings::Transform::agx))
        .value("KHRONOS_PBR_NEUTRAL", ViewSettings::Transform::khronosPbrNeutral,
               HF_DOC(hotfish::scene::ViewSettings::Transform::khronosPbrNeutral));
    // Immutable in Python, so that changing a copy cannot silently do nothing: assign a new value instead.
    py::class_<ViewSettings>(module, "ViewSettings", HF_DOC(hotfish::scene::ViewSettings))
        .def(py::init([](ViewSettings::Transform transform, float exposure, float gamma) {
            return ViewSettings{transform, exposure, gamma};
        }), py::arg("transform") = ViewSettings::Transform::none, py::arg("exposure") = 0.0f, py::arg("gamma") = 1.0f)
        .def_readonly("transform", &ViewSettings::transform, HF_DOC(hotfish::scene::ViewSettings::transform))
        .def_readonly("exposure", &ViewSettings::exposure, HF_DOC(hotfish::scene::ViewSettings::exposure))
        .def_readonly("gamma", &ViewSettings::gamma, HF_DOC(hotfish::scene::ViewSettings::gamma))
        .def("replace", [](const ViewSettings& settings, std::optional<ViewSettings::Transform> transform,
                           std::optional<float> exposure, std::optional<float> gamma) {
            return ViewSettings{transform.value_or(settings.transform), exposure.value_or(settings.exposure),
                                gamma.value_or(settings.gamma)};
        }, py::kw_only(), py::arg("transform") = py::none(), py::arg("exposure") = py::none(),
           py::arg("gamma") = py::none(), "Return a copy with the given fields changed.")
        .def(py::self == py::self)
        .def("__repr__", [](const ViewSettings& settings) {
            return "ViewSettings(transform=" + py::repr(py::cast(settings.transform)).cast<std::string>() +
                   ", exposure=" + py::repr(py::cast(settings.exposure)).cast<std::string>() +
                   ", gamma=" + py::repr(py::cast(settings.gamma)).cast<std::string>() + ")";
        });
    py::enum_<SensorChannel>(module, "SensorChannel", HF_DOC(hotfish::scene::SensorChannel))
        .value("COLOR", SensorChannel::color)
        .value("DEPTH", SensorChannel::depth)
        .value("NORMALS", SensorChannel::normals)
        .value("OBJECT_ID", SensorChannel::objectId);
    py::class_<SensorTarget>(module, "SensorTarget", HF_DOC(hotfish::scene::SensorTarget))
        .def(py::init([](ResourceGroup& group, uint32_t width, uint32_t height, uint32_t batch,
                         std::optional<std::vector<SensorChannel>> channels, bool hostVisible, MultisampleLevel level, bool storage) {
            if (!channels)
                channels = std::vector{SensorChannel::color, SensorChannel::depth,
                                       SensorChannel::normals, SensorChannel::objectId};
            return std::make_unique<SensorTarget>(group, width, height, batch, std::move(*channels),
                hostVisible ? BufferUsageFlag::Shared : BufferUsageFlag::Writable, level, storage);
        }), py::arg("group"), py::arg("width"), py::arg("height"), py::kw_only(), py::arg("batch") = 1,
             py::arg("channels") = py::none(), py::arg("host_visible") = false,
             py::arg("multisample_level") = MSAA_NONE, py::arg("storage") = false, py::keep_alive<1, 2>())
        .def_property_readonly("sample_count", &SensorTarget::sampleCount, HF_DOC(hotfish::scene::SensorTarget::sampleCount))
        .def_property_readonly("subpass", &SensorTarget::subpass, Policy::reference_internal,
                               HF_DOC(hotfish::scene::SensorTarget::subpass))
        .def_property_readonly("channels", &SensorTarget::channels, HF_DOC(hotfish::scene::SensorTarget::channels))
        .def("image", &SensorTarget::image, py::arg("channel"), Policy::reference_internal,
             HF_DOC(hotfish::scene::SensorTarget::image))
        .def("tensor", &SensorTarget::tensor, py::arg("channel"), Policy::reference_internal,
             HF_DOC(hotfish::scene::SensorTarget::tensor))
        .def("begin", [](SensorTarget& target, PythonDrawContext& frame) { target.begin(frame.get()); },
             py::arg("frame"), HF_DOC(hotfish::scene::SensorTarget::begin))
        .def("record", [](SensorTarget& target, PythonDrawContext& frame, uint32_t index) {
            target.record(frame.get(), index);
        }, py::arg("frame"), py::arg("index") = 0, HF_DOC(hotfish::scene::SensorTarget::record));
    py::class_<PostProcessor>(module, "PostProcessor", HF_DOC(hotfish::scene::PostProcessor))
        .def(py::init([](ResourceGroup& group, Subpass& output, Image& color, Image* depth,
                         Image* motion, std::optional<ViewSettings> view) {
            return std::make_unique<PostProcessor>(group, output, color, depth, motion, view.value_or(ViewSettings{}));
        }),
             py::arg("group"), py::arg("output"), py::arg("color"), py::arg("depth") = nullptr,
             py::arg("motion") = nullptr, py::arg("view_settings") = py::none(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             py::keep_alive<1, 5>(), py::keep_alive<1, 6>(),
             HF_DOC(hotfish::scene::PostProcessor::PostProcessor, "(ResourceGroup&,Subpass&,Image&,Image*,Image*,ViewSettings)"))
        .def("draw", [](PostProcessor& post, PythonDrawContext& frame, std::optional<linalg::Mat4f> current,
                        std::optional<linalg::Mat4f> previous, std::array<float, 2> jitter) {
            post.draw(frame.get(), current.value_or(linalg::Mat4f::I()), previous, jitter);
        }, py::arg("frame"), py::arg("current") = py::none(), py::arg("previous") = py::none(),
           py::arg("jitter") = std::array<float, 2>{}, HF_DOC(hotfish::scene::PostProcessor::draw))
        .def("jitter", &PostProcessor::jitter, HF_DOC(hotfish::scene::PostProcessor::jitter))
        .def("reset_history", &PostProcessor::resetHistory, HF_DOC(hotfish::scene::PostProcessor::resetHistory))
        .def_property_readonly("post_processing", &PostProcessor::postProcessing)
        .def("set_optics", &PostProcessor::setOptics, py::kw_only(), py::arg("bloom") = py::none(),
             py::arg("lens_flare") = py::none(), py::arg("threshold") = py::none(),
             HF_DOC(hotfish::scene::PostProcessor::setOptics));
    py::class_<RenderGraphBuilder> builder(module, "RenderGraphBuilder", HF_DOC(hotfish::scene::RenderGraphBuilder));
    py::class_<RenderGraph> graph(module, "RenderGraph", HF_DOC(hotfish::scene::RenderGraph));
    py::class_<OrbitControl>(module, "OrbitControl", "Orbit a render graph camera with the middle mouse button. Scroll to zoom.")
        .def(py::init<RenderGraph*, float>(), py::arg("graph").none(false), py::arg("view_distance"),
             py::keep_alive<1, 2>())
        .def("update", &OrbitControl::update, py::arg("allow_input") = true,
             HF_DOC(hotfish::scene::OrbitControl::update))
        .def_property_readonly("target", [](const OrbitControl& control) {
            const auto target = control.target();
            return Vec3{target.x, target.y, target.z};
        }, HF_DOC(hotfish::scene::OrbitControl::target))
        .def("frame", [](OrbitControl& control, const Vec3& target, float distance) {
            control.frame({target[0], target[1], target[2]}, distance);
        }, py::arg("target"), py::arg("distance"), HF_DOC(hotfish::scene::OrbitControl::frame));
    py::enum_<AxisDrag::Mode>(module, "AxisDragMode")
        .value("LINEAR", AxisDrag::Mode::linear)
        .value("ANGULAR", AxisDrag::Mode::angular);
    py::class_<AxisDrag>(module, "AxisDrag", HF_DOC(hotfish::scene::AxisDrag))
        .def(py::init([](RenderGraph& graph, AxisDrag::Mode mode, const Vec3& pivot, const Vec3& axis,
                         WindowCoordinate start, WindowCoordinate tangent, float unitsPerPixel) {
            return std::make_unique<AxisDrag>(graph, mode, linalg::Vec3f{pivot[0], pivot[1], pivot[2]},
                                              linalg::Vec3f{axis[0], axis[1], axis[2]}, start, tangent,
                                              unitsPerPixel);
        }), py::arg("graph"), py::arg("mode"), py::arg("pivot"), py::arg("axis"), py::arg("start"),
             py::arg("tangent"), py::arg("units_per_pixel"), py::keep_alive<1, 2>(),
             HF_DOC(hotfish::scene::AxisDrag::AxisDrag))
        .def("update", &AxisDrag::update, py::arg("pointer"), HF_DOC(hotfish::scene::AxisDrag::update));
    borrowed_class<Drawable> drawable(module, "Drawable", HF_DOC(hotfish::scene::Drawable));
    borrowed_class<Animation> animation(module, "Animation", HF_DOC(hotfish::scene::Animation));
    py::class_<AnimationClip, std::shared_ptr<AnimationClip>>(module, "AnimationClip", HF_DOC(hotfish::scene::AnimationClip))
        .def_property_readonly("name", &AnimationClip::name, HF_DOC(hotfish::scene::AnimationClip::name))
        .def_property_readonly("duration", &AnimationClip::duration, HF_DOC(hotfish::scene::AnimationClip::duration));
    py::class_<AnimationLibrary>(module, "AnimationLibrary", HF_DOC(hotfish::scene::AnimationLibrary))
        .def("find", &AnimationLibrary::find, py::arg("name"), py::arg("root") = nullptr,
             HF_DOC(hotfish::scene::AnimationLibrary::find))
        .def("__len__", [](const AnimationLibrary& library) { return library.clips().size(); })
        .def("__iter__", [](const AnimationLibrary& library) {
            const auto clips = library.clips();
            return py::iter(py::cast(std::vector(clips.begin(), clips.end())));
        });
    py::class_<AnimationPlayer>(module, "AnimationPlayer", HF_DOC(hotfish::scene::AnimationPlayer))
        .def("seek", &AnimationPlayer::seek, py::arg("time_seconds"), HF_DOC(hotfish::scene::AnimationPlayer::seek))
        .def_property_readonly("time", &AnimationPlayer::time, HF_DOC(hotfish::scene::AnimationPlayer::time))
        .def("apply", [](AnimationPlayer& player, PythonDrawContext& frame, std::optional<double> timeSeconds) {
            player.apply(frame.get(), timeSeconds);
        }, py::arg("frame"), py::arg("time_seconds") = py::none(), HF_DOC(hotfish::scene::AnimationPlayer::apply));
    borrowed_class<Rig> rig(module, "Rig", HF_DOC(hotfish::scene::Rig));
    bindShaderGraph(module, scene);
    py::class_<JointPose>(module, "JointPose", HF_DOC(hotfish::scene::JointPose))
        .def(py::init<std::array<float, 3>, std::array<float, 4>, std::array<float, 3>>(),
             py::arg("translation") = std::array<float, 3>{},
             py::arg("rotation") = std::array<float, 4>{0, 0, 0, 1},
             py::arg("scale") = std::array<float, 3>{1, 1, 1})
        .def_readwrite("translation", &JointPose::translation)
        .def_readwrite("rotation", &JointPose::rotation)
        .def_readwrite("scale", &JointPose::scale);
    py::class_<Skin::Pose>(module, "SkinPose", HF_DOC(hotfish::scene::Skin::Pose))
        .def(py::init([](std::string name, float time, std::vector<JointPose> joints,
                         std::optional<std::vector<bool>> animated) {
            if (animated && animated->size() != joints.size())
                throw py::value_error("animated needs one flag per joint");
            const auto count = joints.size();
            return Skin::Pose{std::move(name), time, std::move(joints),
                              animated ? std::move(*animated) : std::vector<bool>(count, true)};
        }), py::arg("name") = std::string(), py::arg("time") = 0.0f, py::arg("joints") = std::vector<JointPose>{},
             py::arg("animated") = py::none(),
             "Create a pose. Without animated flags, the pose animates every joint it lists.")
        .def_readwrite("name", &Skin::Pose::name, HF_DOC(hotfish::scene::Skin::Pose::name))
        .def_readwrite("time", &Skin::Pose::time, HF_DOC(hotfish::scene::Skin::Pose::time))
        .def_readwrite("joints", &Skin::Pose::joints, HF_DOC(hotfish::scene::Skin::Pose::joints))
        .def_readwrite("animated", &Skin::Pose::animated, HF_DOC(hotfish::scene::Skin::Pose::animated))
        .def("__repr__", [](const Skin::Pose& pose) {
            return "SkinPose(" + py::repr(py::str(pose.name)).cast<std::string>() + ", time=" +
                   py::repr(py::float_(pose.time)).cast<std::string>() + ")";
        });

    py::class_<SceneResource>(module, "SceneResource", "A copy of a scene resource with a read-only buffer.",
                              py::buffer_protocol())
        .def_property_readonly("size", [](const SceneResource& resource) { return resource.data.size(); },
             HF_DOC(hotfish::scene::Resource::size))
        .def("__bytes__", [](const SceneResource& resource) { return py::bytes(resource.data); })
        .def_buffer([](const SceneResource& resource) {
            return py::buffer_info(resource.data.data(), static_cast<py::ssize_t>(resource.data.size()));
        });
    py::class_<VertexAttribute>(module, "VertexAttribute", HF_DOC(hotfish::scene::VertexAttribute))
        .def_readonly("name", &VertexAttribute::name, HF_DOC(hotfish::scene::VertexAttribute::name))
        .def_readonly("type", &VertexAttribute::type, HF_DOC(hotfish::scene::VertexAttribute::type));

    scene
        .def(py::init<>())
        .def_readwrite("shadow_settings", &Scene::shadowSettings, HF_DOC(hotfish::scene::Scene::shadowSettings))
        .def_readwrite("shadow_mode", &Scene::shadowMode, HF_DOC(hotfish::scene::Scene::shadowMode))
        .def_property("environment", [](const Scene& scene) -> std::optional<std::shared_ptr<Environment>> {
            if (scene.environment) return scene.environment;
            return std::nullopt;
        }, [](Scene& scene, std::optional<std::shared_ptr<Environment>> env) {
            scene.environment = env.value_or(nullptr);
        }, HF_DOC(hotfish::scene::Scene::environment))
        .def_readwrite("environment_settings", &Scene::environmentSettings, HF_DOC(hotfish::scene::Scene::environmentSettings))
        .def_readwrite("post_processing", &Scene::postProcessing, HF_DOC(hotfish::scene::Scene::postProcessing))
        .def_property("view_settings", [](const Scene& scene) { return scene.viewSettings; },
                      [](Scene& scene, const ViewSettings& settings) { scene.viewSettings = settings; },
                      HF_DOC(hotfish::scene::Scene::viewSettings))
        .def("load_wavefront_obj", [](Scene& scene, const std::filesystem::path& path) {
            py::gil_scoped_release release;
            auto stream = openSceneFile(path);
            return scene.loadWavefrontObj(stream);
        },
             HF_DOC(hotfish::scene::Scene::loadWavefrontObj, "(std::string_view)"), py::arg("filename"), Policy::reference_internal)
        .def("load_gltf", [](Scene& scene, const std::filesystem::path& path, MorphMode mode) {
            py::gil_scoped_release release;
            return loadScene(scene, path, mode, py::overload_cast<std::istream&, resource_resolver_t, MorphMode>(&Scene::loadglTF));
        }, py::arg("filename"), py::kw_only(), py::arg("morph_mode") = MorphMode::bake, Policy::reference_internal,
           "Bake the saved morph weights into geometry, or retain targets and their weight animations.")
        .def_property_readonly("animations", [](Scene& scene) -> const AnimationLibrary& { return scene.animations; },
                               HF_DOC(hotfish::scene::Scene::animations), Policy::reference_internal)
        .def("load_blender", [](Scene& scene, const std::filesystem::path& path, MorphMode mode) {
            py::gil_scoped_release release;
            return loadScene(scene, path, mode, py::overload_cast<std::istream&, resource_resolver_t, MorphMode>(&Scene::loadBlender));
        }, py::arg("filename"), py::kw_only(), py::arg("morph_mode") = MorphMode::bake, Policy::reference_internal,
           "Bake the saved morph weights into geometry, or retain targets and their weight animations.")
        .def("add_triangle_mesh", [](Scene& scene, const std::vector<Vec3>& positions,
                                   const std::vector<std::array<uint32_t, 3>>& triangles,
                                   const std::optional<std::vector<Vec3>>& normals,
                                   const std::optional<std::vector<std::array<float, 2>>>& texcoords,
                                   std::string name) {
            if (positions.empty() || triangles.empty())
                throw py::value_error("a mesh needs positions and triangles");
            if (positions.size() > std::numeric_limits<int>::max() ||
                triangles.size() > std::numeric_limits<int>::max() / 3)
                throw py::value_error("too many mesh vertices or indices");
            if ((normals && normals->size() != positions.size()) ||
                (texcoords && texcoords->size() != positions.size()))
                throw py::value_error("each vertex attribute needs one value per position");

            auto data = std::make_unique<geom::TriangleMesh>();
            data->vertices.resize(positions.size());
            data->triangles.resize(triangles.size());
            auto* vertices = data->positions();
            for (const auto& [x, y, z] : positions)
                *vertices++ = {x, y, z};
            auto* indices = data->indices();
            for (const auto& [a, b, c] : triangles) {
                if (a >= positions.size() || b >= positions.size() || c >= positions.size())
                    throw py::value_error("triangle index exceeds the vertex count");
                *indices++ = {static_cast<int>(a), static_cast<int>(b), static_cast<int>(c)};
            }
            if (normals) {
                auto* values = data->vertices.addProperty<linalg::Vec3f>("normal").data();
                for (const auto& [x, y, z] : *normals)
                    *values++ = {x, y, z};
            }
            if (texcoords) {
                auto* values = data->vertices.addProperty<linalg::Vec2f>("texcoord").data();
                for (const auto& [u, v] : *texcoords)
                    *values++ = {u, v};
            }
            return named(scene.add<Mesh>(std::move(data)), std::move(name));
        }, "Copy positions and zero-based triangle indices into a scene mesh. Optional normals and texture coordinates are per vertex.",
           py::arg("positions"), py::arg("triangles"), py::kw_only(), py::arg("normals") = py::none(),
           py::arg("texcoords") = py::none(), py::arg("name") = "", Policy::reference_internal)
        .def("add_mesh", [](Scene& scene, const geom::PolygonMesh& mesh, std::string name) {
            auto copy = std::make_unique<geom::TriangleMesh>(mesh.toTriangleMesh());
            return named(scene.add<Mesh>(std::move(copy)), std::move(name));
        }, "Copy polygon geometry into a renderable scene mesh.", py::arg("mesh"), py::kw_only(),
           py::arg("name") = "", Policy::reference_internal)
        .def("add_mesh", [](Scene& scene, const geom::TriangleMesh& mesh, std::string name) {
            return named(scene.add<Mesh>(std::make_unique<geom::TriangleMesh>(mesh)), std::move(name));
        }, "Copy triangle geometry into a renderable scene mesh.", py::arg("mesh"), py::kw_only(),
           py::arg("name") = "", Policy::reference_internal)
        .def("add_resource", [](Scene& scene, py::object input) {
            auto data = objectBytes(input);
            return scene.resources.add(data.cbegin(), data.cend());
        }, "Copy a bytes-like object into the scene and return its resource ID.", py::arg("data"))
        .def("resource", [](Scene& scene, resource_t index) {
            auto stream = scene.resources.getStream(index);
            std::string data(stream->bytesRemaining(), '\0');
            if (!data.empty())
                stream->fetchChunk(data.data(), data.size());
            return SceneResource(std::move(data));
        }, "Copy a resource into an object that supports bytes() and the buffer protocol.", py::arg("index"))
        .def("release_resources", [](Scene& scene) { scene.resources.releaseAll(); },
             HF_DOC(hotfish::scene::ResourceCollection::releaseAll))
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
        }, HF_DOC(hotfish::scene::Scene::nodes))
        .def_property_readonly("all", [](py::object self) { return nodeTuple(self.cast<Scene&>().all, self); },
             HF_DOC(hotfish::scene::Scene::all))
        .def("add_container", [](Scene& scene, std::string name) {
            return named(scene.add<Container>(), std::move(name));
        }, "Add a container node to the scene.", py::arg("name") = "", Policy::reference_internal)
        .def("add_parallel", [](Scene& scene, std::string name) {
            return named(scene.add<Parallel>(), std::move(name));
        }, "Add a node whose children are independent of each other.", py::arg("name") = "", Policy::reference_internal)
        .def("add_apply", [](Scene& scene, std::string_view name) {
            return scene.add<Apply>(name);
        }, "Add a node that applies state to a set of child nodes.", py::arg("name") = "", Policy::reference_internal)
        .def("add_transform", [](Scene& scene, const linalg::Mat4f& matrix, std::string name) {
            return named(scene.add<Transform>(), std::move(name))->set(matrix);
        }, "Add a transform node by copying a column-major Mat4f.", py::arg("matrix"), py::arg("name") = "",
           Policy::reference_internal)
        .def("add_transform", [](Scene& scene, const std::optional<Matrix>& matrix, std::string name) {
            auto* transform = named(scene.add<Transform>(), std::move(name));
            if (matrix)
                transform->set(*matrix);
            return transform;
        }, "Add a transform node with an optional matrix given as four columns of four floats.", py::arg("matrix") = py::none(), py::arg("name") = "", Policy::reference_internal)
        .def("add_texture", textureFromFile, "Load an image file into the scene as a texture.", py::arg("filename"), Policy::reference_internal)
        .def("add_texture", [](Scene& scene, resource_t resource) {
            scene.resources.getStream(resource);
            return scene.add<Texture>(resource);
        }, "Add a texture for an existing scene resource.", py::arg("resource"), Policy::reference_internal)
        .def("add_texture", &imageTexture,
             "Add a texture that samples a GPU image, such as another render pass's target. The scene keeps the "
             "image alive.", py::arg("image").none(false), Policy::reference_internal)
        .def("builtin_technique", &Scene::builtinTechnique,
             HF_DOC(hotfish::scene::Scene::builtinTechnique), py::arg("name"), Policy::reference_internal)
        .def("add_material", [](Scene& scene, std::string_view technique, std::string name) {
            return named(scene.add<Material>(technique), std::move(name));
        }, "Add a material using the named built-in technique.", py::arg("technique") = "pbr", py::arg("name") = "", Policy::reference_internal)
        .def("add_material", [](Scene& scene, Technique& technique, std::string name) {
            requireSameScene(scene, technique);
            return named(scene.add<Material>(&technique), std::move(name));
        }, "Add a material using the given technique from this scene.", py::arg("technique"), py::arg("name") = "", Policy::reference_internal)
        .def("add_horizon", [](Scene& scene, Material& material) {
            requireSameScene(scene, material);
            return scene.add<Horizon>(&material);
        }, "Add a horizon node with the given material.", py::arg("material"), Policy::reference_internal)
        .def("add_light", [](Scene& scene, std::string name, LightType type, Vec3 color, float intensity,
                             Vec3 position, Vec3 direction, float range, float innerAngle, float outerAngle,
                             float radius, bool castsShadows) {
            return named(scene.add<Light>(LightParameters{.type = type, .color = color, .intensity = intensity,
                                                          .position = position, .direction = direction, .range = range,
                                                          .innerAngle = innerAngle, .outerAngle = outerAngle,
                                                          .radius = radius, .castsShadows = castsShadows}),
                         std::move(name));
        }, "Add a directional, point, spot, or area light node.", py::arg("name") = "", py::kw_only(),
             py::arg("type") = lightDefaults.type, py::arg("color") = lightDefaults.color,
             py::arg("intensity") = lightDefaults.intensity, py::arg("position") = lightDefaults.position,
             py::arg("direction") = lightDefaults.direction, py::arg("range") = lightDefaults.range,
             py::arg("inner_angle") = lightDefaults.innerAngle, py::arg("outer_angle") = lightDefaults.outerAngle,
             py::arg("radius") = lightDefaults.radius, py::arg("casts_shadows") = lightDefaults.castsShadows, Policy::reference_internal)
        .def("add_renderer", &Scene::addRenderer, HF_DOC(hotfish::scene::Scene::addRenderer), py::keep_alive<0, 1>())
        .def("create_drawables", [](py::object self, py::object resources,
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
            auto* group = &resources.cast<ResourceGroup&>();
            auto native = py::isinstance<Subpass>(pass)
                ? builder->create(group, pass.cast<Subpass&>())
                : builder->create(group, pass.cast<RenderPass*>());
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
        }, "Create a render graph followed by one drawable per node. An optional RenderPass receives new scene "
           "subpasses. Pass a Subpass to draw the entire scene into it.",
           py::arg("resource_group").none(false), py::arg("nodes"), py::arg("render_pass") = py::none());

    py::class_<ImportedCamera>(module, "ImportedCamera")
        .def_readonly("name", &ImportedCamera::name)
        .def_readonly("orthographic", &ImportedCamera::orthographic)
        .def_readonly("znear", &ImportedCamera::znear)
        .def_readonly("zfar", &ImportedCamera::zfar)
        .def_readonly("yfov", &ImportedCamera::yfov)
        .def_readonly("aspect_ratio", &ImportedCamera::aspectRatio)
        .def_readonly("xmag", &ImportedCamera::xmag)
        .def_readonly("ymag", &ImportedCamera::ymag)
        .def("view", [](const ImportedCamera& camera, const AnimationClip* clip, double time) {
            return copyMatrix(camera.view(clip, time));
        }, py::arg("clip") = nullptr, py::arg("time") = 0.);
    node
        .def_property_readonly("camera", [](SceneNode& n) { return n.camera.get(); }, Policy::reference_internal)
        .def_readwrite("name", &SceneNode::name, HF_DOC(hotfish::scene::SceneNode::name))
        .def_readwrite("properties", &SceneNode::properties, HF_DOC(hotfish::scene::SceneNode::properties))
        .def_property_readonly("scene", [](SceneNode& node) { return node.scene; },
             HF_DOC(hotfish::scene::SceneNode::scene), Policy::reference)
        .def("find", [](SceneNode& node, std::string_view name) { return node.find(name); }, "Find a node by name.",
             py::arg("name"), Policy::reference_internal)
        .def("__getitem__", [](SceneNode& node, std::string_view name) { return node.find(name); },
             Policy::reference_internal);
    containerBase
        .def("__len__", &ContainerBase::size)
        .def_property_readonly("children", [](py::object self) {
            return nodeTuple(self.cast<ContainerBase&>().children, self);
        }, HF_DOC(hotfish::scene::ContainerBase::children));
    container
        .def("add", [](Container& owner, SceneNode& child) { requireSameScene(*owner.scene, child); owner.add(&child); },
             HF_DOC(hotfish::scene::Container::add))
        .def("remove", [](Container& owner, SceneNode& child) { owner.remove(&child); },
             HF_DOC(hotfish::scene::Container::remove));
    parallel
        .def("add", [](Parallel& owner, SceneNode& child) { requireSameScene(*owner.scene, child); owner.add(&child); },
             HF_DOC(hotfish::scene::Parallel::add))
        .def("remove", [](Parallel& owner, SceneNode& child) { owner.remove(&child); },
             HF_DOC(hotfish::scene::Parallel::remove));
    apply
        .def("set", [](Apply& node, SceneNode& state) {
            requireSameScene(*node.scene, state);
            return node.set(&state);
        }, HF_DOC(hotfish::scene::Apply::set), Policy::reference_internal)
        .def("then", [](Apply& node, SceneNode& action) {
            requireSameScene(*node.scene, action);
            return node.then(&action);
        }, HF_DOC(hotfish::scene::Apply::then, "(SceneNode*)"), Policy::reference_internal)
        .def_property_readonly("state", [](py::object self) { return nodeTuple(self.cast<Apply&>().state(), self); },
             HF_DOC(hotfish::scene::Apply::state))
        .def_property_readonly("actions", [](py::object self) { return nodeTuple(self.cast<Apply&>().actions(), self); },
             HF_DOC(hotfish::scene::Apply::actions))
        .def_property_readonly("morph_names", [](const Apply& scope) {
            return scope.morph() ? scope.morph()->names : std::vector<std::string>{};
        })
        .def_property_readonly("morph_weights", [](const Apply& scope) {
            return scope.morph() ? scope.morph()->weights : std::vector<float>{};
        })
        .def_property_readonly("skin_joint_names", [](const Apply& node) {
            std::vector<std::string> result;
            if (const auto& skin = node.skin())
                for (const auto& joint : skin->joints)
                    result.push_back(joint.name);
            return result;
        }, "Joint names in vertex influence order, or an empty list for an unskinned scope.");
    transform
        .def_property("matrix", [](const Transform& value) { return copyMatrix(value.matrix); },
                     [](Transform& transform, const Matrix& matrix) { transform.set(matrix); },
                     "Matrix as four columns of four floats.")
        .def("rotate", &Transform::rotate, HF_DOC(hotfish::scene::Transform::rotate),
             py::arg("x"), py::arg("y"), py::arg("z"), py::arg("angle"), Policy::reference_internal)
        .def("rotate", [](Transform& transform, const Vec3& axis, float angle) {
            return transform.rotate(axis[0], axis[1], axis[2], angle);
        }, HF_DOC(hotfish::scene::Transform::rotate), py::arg("axis"), py::arg("angle"), Policy::reference_internal)
        .def("rotate_quaternion", &Transform::rotateQuaternion, HF_DOC(hotfish::scene::Transform::rotateQuaternion),
             py::arg("x"), py::arg("y"), py::arg("z"), py::arg("w"), Policy::reference_internal)
        .def("translate", &Transform::translate, HF_DOC(hotfish::scene::Transform::translate),
             py::arg("x"), py::arg("y"), py::arg("z"), Policy::reference_internal)
        .def("scale", py::overload_cast<float>(&Transform::scale),
             HF_DOC(hotfish::scene::Transform::scale, "(float)"), py::arg("s"), Policy::reference_internal)
        .def("scale", py::overload_cast<float, float, float>(&Transform::scale),
             HF_DOC(hotfish::scene::Transform::scale, "(float, float, float)"),
             py::arg("x"), py::arg("y"), py::arg("z"), Policy::reference_internal);
    texture
        .def_property_readonly("uses_srgb", &Texture::usesSRGB, HF_DOC(hotfish::scene::Texture::usesSRGB))
        .def("image_resource", &Texture::imageResource, HF_DOC(hotfish::scene::Texture::imageResource))
        .def_property("image", &Texture::image, [](Texture& texture, Image* image) {
            texture.setImage(image);
            if (image)
                retainImage(*texture.scene, *image);
        }, Policy::reference, HF_DOC(hotfish::scene::Texture::setImage));
    py::class_<MorphTarget>(module, "MorphTarget", "Mesh-space XYZ deltas in rendered vertex order.")
        .def_readonly("positions", &MorphTarget::positions)
        .def_readonly("normals", &MorphTarget::normals)
        .def_readonly("tangents", &MorphTarget::tangents);
    mesh
        .def_property_readonly("fallback_material", [](const Mesh& mesh) -> std::optional<Material*> {
            if (auto* material = mesh.fallbackMaterial()) return material;
            return std::nullopt;
        }, Policy::reference_internal, HF_DOC(hotfish::scene::Mesh::fallbackMaterial))
        .def_property_readonly("morph_targets", &Mesh::morphTargets, Policy::reference_internal)
        .def("geometry", [](const Mesh& node) -> py::object {
            if (const auto* source = node.polygonGeometry())
                return py::cast(geom::PolygonMesh(*source));
            if (const auto* source = node.triangleGeometry())
                return py::cast(geom::TriangleMesh(*source));
            return py::none();
        }, "Copy the source geometry of a geometry-backed scene mesh.")
        .def("vertex_attributes", &Mesh::vertexAttributes, HF_DOC(hotfish::scene::Mesh::vertexAttributes))
        .def("topology", &Mesh::topology, HF_DOC(hotfish::scene::Mesh::topology))
        .def("index_type", &Mesh::indexType, HF_DOC(hotfish::scene::Mesh::indexType))
        .def_property_readonly("index_count", &Mesh::indexCount, HF_DOC(hotfish::scene::Mesh::indexCount))
        .def("get_vertex_stream", [](const Mesh& mesh, std::string_view name) -> std::unique_ptr<DataStream> {
            return std::make_unique<MeshStream>(mesh.getVertexStream(name));
        }, HF_DOC(hotfish::scene::Mesh::getVertexStream), py::arg("name"))
        .def("get_index_stream", [](const Mesh& mesh) -> std::unique_ptr<DataStream> {
            return std::make_unique<MeshStream>(mesh.getIndexStream());
        }, HF_DOC(hotfish::scene::Mesh::getIndexStream));
    technique
        .def("has_shader", &Technique::hasShader, HF_DOC(hotfish::scene::Technique::hasShader))
        .def("set_shader", &Technique::setShader, HF_DOC(hotfish::scene::Technique::setShader))
        .def("shader", [](const Technique& technique, ShaderType type) { return Shader(technique.shader(type)); },
             HF_DOC(hotfish::scene::Technique::shader))
        .def("create_material", &Technique::createMaterial,
             HF_DOC(hotfish::scene::Technique::createMaterial), Policy::reference_internal)
        .def_property("blended", &Technique::blended, &Technique::setBlended, HF_DOC(hotfish::scene::Technique::blended))
        .def_property_readonly("texture_slots", [](const Technique& technique) {
            return technique.configuration.textureSlots;
        }, "Names of the technique's texture slots, which its materials bind textures to.");
    const std::string pbrFactors = R"doc(
The built-in ``"pbr"`` technique uses three factors, all initially zero
on a new material. Use values from 0 to 1.

* ``baseColorFactor`` is a linear RGBA color. Use ``(1, 1, 1, 1)`` for
  white or to preserve the colors of a base texture. This technique
  ignores alpha and renders opaque surfaces.
* ``metallicFactor`` is a float. Use 0 for nonmetals such as plastic
  or wood and 1 for bare metal.
* ``roughnessFactor`` is a float. It ranges from 0 for sharp reflections
  to 1 for broad, soft highlights.

The factors multiply the RGB of ``baseColorTexture`` and the blue (metallic)
and green (roughness) channels of ``metallicRoughnessTexture``.
)doc";
    const auto paramDoc = "Get a named shader parameter before texture sampling. An unknown name raises KeyError.\n"
        + pbrFactors + R"doc(
``baseColorFactor`` returns a list of four floats in RGBA order.
Use ``texture()`` to inspect a bound texture.

.. code-block:: python

    r, g, b, a = material.param("baseColorFactor")
    metallic = material.param("metallicFactor")
    roughness = material.param("roughnessFactor")
)doc";
    const auto setParamDoc = "Set a named shader parameter and return this material for chaining.\n"
        + pbrFactors + R"doc(
Pass RGBA as a four-float tuple. Use ``bind_texture()`` for texture slots.
This example creates a blue plastic material.

.. code-block:: python

    material = scene.add_material("pbr")
    material.set_param("baseColorFactor", (0.05, 0.2, 0.8, 1.0))
    material.set_param("metallicFactor", 0.0).set_param("roughnessFactor", 0.35)
)doc";
    material
        .def("technique", &Material::technique,
             HF_DOC(hotfish::scene::Material::technique), Policy::reference_internal)
        .def("set_technique", &Material::setTechnique,
             HF_DOC(hotfish::scene::Material::setTechnique), Policy::reference_internal)
        .def("param", [](Material& material, std::string_view name) {
            return withParameter(material, name, [](const auto& value) { return py::cast(value); });
        }, paramDoc.c_str(), py::arg("name"))
        .def("set_param", [](Material& material, std::string_view name, py::object value) -> Material& {
            withParameter(material, name, [&](auto& parameter) -> py::object {
                parameter = value.cast<std::remove_cvref_t<decltype(parameter)>>();
                return py::none();
            });
            return material;
        }, setParamDoc.c_str(), py::arg("name"), py::arg("value"), Policy::reference_internal)
        .def("texture", &Material::texture, HF_DOC(hotfish::scene::Material::texture), Policy::reference_internal)
        .def("bind_texture", [](Material& material, std::string_view slot, Texture* texture) {
            if (texture)
                requireSameScene(*material.scene, *texture);
            return material.bindTexture(slot, texture);
        },
             HF_DOC(hotfish::scene::Material::bindTexture, "(std::string_view,Texture*)"), py::arg("slot"), py::arg("texture"), Policy::reference_internal)
        .def("bind_texture", [](Material& material, std::string_view slot, const std::filesystem::path& path) {
            material.texture(slot);
            return material.bindTexture(slot, textureFromFile(*material.scene, path));
        },
             HF_DOC(hotfish::scene::Material::bindTexture, "(std::string_view,std::string_view)"), py::arg("slot"), py::arg("filename"), Policy::reference_internal)
        .def("bind_texture", [](Material& material, std::string_view slot, Image& image) {
            material.texture(slot);
            return material.bindTexture(slot, imageTexture(*material.scene, image));
        }, "Bind a new texture that samples a GPU image, such as another render pass's target, to a named slot.",
           py::arg("slot"), py::arg("image").none(false), Policy::reference_internal);
    horizon.def_property("material", &Horizon::material, [](Horizon& horizon, Material& material) {
        requireSameScene(*horizon.scene, material);
        horizon.setMaterial(&material);
    }, Policy::reference_internal, HF_DOC(hotfish::scene::Horizon::material));
    const auto lightProperty = [&light]<typename T>(const char* name, T LightParameters::* field, const char* doc) {
        light.def_property(name, [field](const Light& node) { return node.parameters().*field; },
                           [field](Light& node, const T& value) {
            auto parameters = node.parameters();
            parameters.*field = value;
            node.setParameters(parameters);
        }, doc);
    };
    lightProperty("type", &LightParameters::type, HF_DOC(hotfish::scene::LightParameters::type));
    lightProperty("color", &LightParameters::color, HF_DOC(hotfish::scene::LightParameters::color));
    lightProperty("intensity", &LightParameters::intensity, HF_DOC(hotfish::scene::LightParameters::intensity));
    lightProperty("position", &LightParameters::position, HF_DOC(hotfish::scene::LightParameters::position));
    lightProperty("direction", &LightParameters::direction, HF_DOC(hotfish::scene::LightParameters::direction));
    lightProperty("range", &LightParameters::range, HF_DOC(hotfish::scene::LightParameters::range));
    lightProperty("radius", &LightParameters::radius, HF_DOC(hotfish::scene::LightParameters::radius));
    lightProperty("casts_shadows", &LightParameters::castsShadows, HF_DOC(hotfish::scene::LightParameters::castsShadows));
    lightProperty("inner_angle", &LightParameters::innerAngle, HF_DOC(hotfish::scene::LightParameters::innerAngle));
    lightProperty("outer_angle", &LightParameters::outerAngle, HF_DOC(hotfish::scene::LightParameters::outerAngle));
    light.def("set_cone", [](Light& node, float innerAngle, float outerAngle) {
        auto parameters = node.parameters();
        parameters.innerAngle = innerAngle;
        parameters.outerAngle = outerAngle;
        node.setParameters(parameters);
    }, py::arg("inner_angle"), py::arg("outer_angle"), "Set both spot cone half-angles in radians.");

    builder
        .def_readwrite("shadow_mode", &RenderGraphBuilder::shadowMode, HF_DOC(hotfish::scene::RenderGraphBuilder::shadowMode))
        .def("prepare", &RenderGraphBuilder::prepare, HF_DOC(hotfish::scene::RenderGraphBuilder::prepare),
             py::arg("resources").none(false), py::keep_alive<1, 2>(), py::call_guard<py::gil_scoped_release>())
        .def("add_drawable", &RenderGraphBuilder::addDrawable,
             HF_DOC(hotfish::scene::RenderGraphBuilder::addDrawable), py::arg("node").none(false), py::keep_alive<1, 2>())
        .def("set_mesh_bounds", &RenderGraphBuilder::setMeshBounds, HF_DOC(hotfish::scene::RenderGraphBuilder::setMeshBounds),
             py::arg("mesh").none(false), py::arg("minimum"), py::arg("maximum"))
        .def("bind_vertex_buffer", [](RenderGraphBuilder& builder, Mesh& mesh, std::string_view attribute,
                                    Buffer& buffer, std::size_t offset, std::optional<std::size_t> size) {
            if (offset > buffer.size())
                throw py::value_error("vertex buffer offset exceeds its size");
            builder.bindVertexBuffer(&mesh, attribute, {&buffer, offset, size.value_or(buffer.size() - offset)});
        }, HF_DOC(hotfish::scene::RenderGraphBuilder::bindVertexBuffer),
           py::arg("mesh"), py::arg("attribute"), py::arg("buffer"),
           py::arg("offset") = 0, py::arg("size") = py::none(), py::keep_alive<1, 4>())
        .def("bind_vertex_buffer", &RenderGraphBuilder::bindVertexTensor,
             HF_DOC(hotfish::scene::RenderGraphBuilder::bindVertexTensor),
             py::arg("mesh").none(false), py::arg("attribute"), py::arg("view"), py::keep_alive<1, 4>())
        .def("animate_vertex_attribute", &RenderGraphBuilder::animateVertexAttribute,
             HF_DOC(hotfish::scene::RenderGraphBuilder::animateVertexAttribute),
             py::arg("mesh").none(false), py::arg("attribute"), py::arg("asynchronous") = false,
             py::keep_alive<1, 2>())
        .def("create", py::overload_cast<ResourceGroup*, RenderPass*>(&RenderGraphBuilder::create),
             HF_DOC(hotfish::scene::RenderGraphBuilder::create, "(ResourceGroup*,RenderPass*)"),
             py::arg("resource_group").none(false), py::arg("render_pass") = nullptr,
             py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 3>())
        .def("create", py::overload_cast<ResourceGroup*, Subpass&>(&RenderGraphBuilder::create),
             HF_DOC(hotfish::scene::RenderGraphBuilder::create, "(ResourceGroup*,Subpass&)"),
             py::arg("resource_group").none(false), py::arg("subpass").none(false),
             py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 3>())
        .def("create", py::overload_cast<ResourceGroup*, Subpass&, Subpass&>(&RenderGraphBuilder::create),
             HF_DOC(hotfish::scene::RenderGraphBuilder::create, "(ResourceGroup*,Subpass&,Subpass&)"),
             py::arg("resource_group").none(false), py::arg("subpass").none(false),
             py::arg("translucent").none(false),
             py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 3>(), py::keep_alive<0, 4>());
    graph
        .def("window", &RenderGraph::window, HF_DOC(hotfish::scene::RenderGraph::window), Policy::reference)
        .def("drawable", &RenderGraph::drawable,
             HF_DOC(hotfish::scene::RenderGraph::drawable), py::arg("id"), Policy::reference_internal)
        .def("animation", &RenderGraph::animation,
             HF_DOC(hotfish::scene::RenderGraph::animation), py::arg("id"), Policy::reference_internal)
        .def("bind_animation", [](RenderGraph& graph, const AnimationClip& clip, const std::vector<Drawable*>& drawables) {
            return graph.bindAnimation(clip, drawables);
        }, py::arg("clip"), py::arg("drawables") = std::vector<Drawable*>{}, py::keep_alive<0, 1>(),
           HF_DOC(hotfish::scene::RenderGraph::bindAnimation))
        .def("morph", &RenderGraph::morph, py::arg("drawable"), py::arg("index") = 0, Policy::reference_internal)
        .def("morph_count", &RenderGraph::morphCount, py::arg("drawable"))
        .def("rig", &RenderGraph::rig, HF_DOC(hotfish::scene::RenderGraph::rig),
             py::arg("drawable"), py::arg("index") = 0, Policy::reference_internal)
        .def("rig_count", &RenderGraph::rigCount, HF_DOC(hotfish::scene::RenderGraph::rigCount),
             py::arg("drawable"))
        .def("set_projection", [](RenderGraph& graph, const ImportedCamera* camera) {
            graph.setProjection(camera);
        }, py::arg("camera") = nullptr)
        .def("camera", [](RenderGraph& graph, const Matrix& matrix) { graph.camera(matrix); },
             py::arg("view"), "Set a view matrix as four columns of four floats.")
        .def("camera", [](RenderGraph& graph, const Vec3& position, const Vec3& target,
                           const Vec3& up, float transition) { graph.camera(position, target, up, transition); },
                                HF_DOC(hotfish::scene::RenderGraph::camera, "(const Vec3&,const Vec3&,const Vec3&,float)"),
             py::arg("position"), py::arg("target"), py::arg("up") = Vec3{0, 0, 1},
             py::arg("transition_seconds") = 0)
        .def("view", [](const RenderGraph& graph) { return copyMatrix(graph.view<linalg::Mat4f>()); },
             HF_DOC(hotfish::scene::RenderGraph::view))
        .def("projection", [](const RenderGraph& graph) { return copyMatrix(graph.projection<linalg::Mat4f>()); },
             HF_DOC(hotfish::scene::RenderGraph::projection))
        .def("prepare_projection", [](RenderGraph& graph, PythonDrawContext& frame, std::array<float, 2> offset) {
            graph.prepareProjection(frame.get(graph.ownerDevice()), offset);
        }, py::arg("frame"), py::arg("offset") = std::array<float, 2>{},
             HF_DOC(hotfish::scene::RenderGraph::prepareProjection))
        .def("world_ray", &RenderGraph::worldRay<Vec3>,
             HF_DOC(hotfish::scene::RenderGraph::worldRay), py::arg("coordinate"))
        .def("screen_coordinate", &RenderGraph::screenCoordinate,
             HF_DOC(hotfish::scene::RenderGraph::screenCoordinate), py::arg("x"), py::arg("y"), py::arg("z"))
        .def("elapsed_seconds", [](RenderGraph& graph, PythonDrawContext& frame) {
            return graph.elapsedSeconds(&frame.get());
        }, HF_DOC(hotfish::scene::RenderGraph::elapsedSeconds), py::arg("frame"))
        .def_property("shadow_settings", &RenderGraph::shadowSettings, &RenderGraph::setShadowSettings,
                      HF_DOC(hotfish::scene::RenderGraph::setShadowSettings))
        .def_property_readonly("shadow_mode", &RenderGraph::shadowMode, HF_DOC(hotfish::scene::RenderGraph::shadowMode))
        .def_property("environment_settings", &RenderGraph::environmentSettings, &RenderGraph::setEnvironmentSettings,
                      HF_DOC(hotfish::scene::RenderGraph::setEnvironmentSettings))
        .def_property_readonly("sample_count", &RenderGraph::sampleCount, HF_DOC(hotfish::scene::RenderGraph::sampleCount))
        .def_property_readonly("post_processing", &RenderGraph::postProcessing)
        .def("set_optics", &RenderGraph::setOptics, py::kw_only(), py::arg("bloom") = py::none(),
             py::arg("lens_flare") = py::none(), py::arg("threshold") = py::none(),
             HF_DOC(hotfish::scene::RenderGraph::setOptics))
        .def("reset_history", &RenderGraph::resetHistory, HF_DOC(hotfish::scene::RenderGraph::resetHistory))
        .def_property("view_settings", [](const RenderGraph& graph) { return graph.viewSettings(); },
                      &RenderGraph::setViewSettings, HF_DOC(hotfish::scene::RenderGraph::viewSettings));
    drawable.def_readwrite("object_id", &Drawable::objectId, HF_DOC(hotfish::scene::Drawable::objectId));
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
    auto bufferRegion = [](py::handle owner, BufferRegion region) {
        return py::make_tuple(py::cast(region.buffer, Policy::reference_internal, owner),
                              region.byteOffset, region.byteSize);
    };
    morph.def_property_readonly("names", [](const Morph& instance) { return instance.morphWeights().names; })
         .def_property("weights", [](const Morph& instance) { return instance.morphWeights().weights; },
                       [](Morph& instance, const std::vector<float>& values) { instance.setWeights(values); })
         .def("record", [](Morph& instance, PythonDrawContext& frame) { instance.record(frame.get()); })
         .def("deformed_vertices", [bufferRegion](py::object self, PythonDrawContext& frame, uint32_t primitive,
                                                  std::string_view attribute) {
             return bufferRegion(self, self.cast<Morph&>().deformedVertices(frame.get(), primitive, attribute));
         }, py::arg("frame"), py::arg("primitive"), py::arg("attribute"));
    rig.def_property_readonly("joint_names", [](const Rig& instance) {
           std::vector<std::string> names;
           for (const auto& joint : instance.joints())
               names.push_back(joint.name);
           return names;
       })
       .def_property_readonly("joint_parents", [](const Rig& instance) {
           std::vector<int32_t> parents;
           for (const auto& joint : instance.joints())
               parents.push_back(joint.parent);
           return parents;
       }, "Parent indices in joint order, with -1 for a root joint.")
       .def_property_readonly("joint_parent_transforms", [](const Rig& instance) {
           std::vector<Matrix> transforms;
           for (const auto& joint : instance.joints()) {
               Matrix& matrix = transforms.emplace_back();
               for (std::size_t column = 0; column < matrix.size(); ++column)
                   std::copy_n(joint.parentTransform.begin() + 4 * column, 4, matrix[column].begin());
           }
           return transforms;
       }, "Fixed transforms between joints, each given as four columns of four floats in joint order.")
       .def("joint_index", &Rig::jointIndex, HF_DOC(hotfish::scene::Rig::jointIndex), py::arg("name"))
       .def("joint_pose", &Rig::jointPose, HF_DOC(hotfish::scene::Rig::jointPose), py::arg("joint"))
       .def("joint_pose", [](const Rig& instance, std::string_view name) {
           return instance.jointPose(instance.jointIndex(name));
       }, py::arg("name"))
       .def("set_joint_pose", &Rig::setJointPose, py::arg("joint"), py::arg("pose"))
       .def("set_joint_pose", [](Rig& instance, std::string_view name, const JointPose& pose) {
           instance.setJointPose(instance.jointIndex(name), pose);
       }, py::arg("name"), py::arg("pose"))
       .def_property_readonly("poses", [](const Rig& instance) {
           const auto poses = instance.poses();
           return std::vector<Skin::Pose>(poses.begin(), poses.end());
       }, "Copies of the poses loaded with the skin, ordered by source and then by time.")
       .def("apply_pose", &Rig::applyPose, HF_DOC(hotfish::scene::Rig::applyPose), py::arg("pose"),
            py::arg("weight") = 1.0f)
       .def("blend_poses", &Rig::blendPoses, HF_DOC(hotfish::scene::Rig::blendPoses), py::arg("start"),
            py::arg("end"), py::arg("t"))
       .def("reset_pose", &Rig::resetPose, HF_DOC(hotfish::scene::Rig::resetPose))
       .def("apply_constraints", &Rig::applyConstraints, HF_DOC(hotfish::scene::Rig::applyConstraints))
       .def_property_readonly("pose_animation", &Rig::poseAnimation, HF_DOC(hotfish::scene::Rig::poseAnimation),
                              Policy::reference_internal)
       .def("pose_view", [](Rig& instance, PythonDrawContext& frame) { return instance.poseView(frame.get()); },
            HF_DOC(hotfish::scene::Rig::poseView), py::arg("frame"), py::keep_alive<0, 1>())
       .def("record", [](Rig& instance, PythonDrawContext& frame, bool uploadPose) {
           instance.record(frame.get(), uploadPose);
       }, HF_DOC(hotfish::scene::Rig::record, "(DrawContext&,bool)"),
           py::arg("frame"), py::kw_only(), py::arg("upload_pose") = true)
       .def("record", [](Rig& instance, PythonDrawContext& frame, const tensor::TensorView& pose) {
           instance.record(frame.get(), pose);
       }, HF_DOC(hotfish::scene::Rig::record, "(DrawContext&,const tensor::TensorView&)"), py::arg("frame"), py::arg("pose"))
       .def("joint_transforms", [bufferRegion](py::object self, PythonDrawContext& frame) {
           return bufferRegion(self, self.cast<Rig&>().jointTransforms(frame.get()));
       }, HF_DOC(hotfish::scene::Rig::jointTransforms), py::arg("frame"))
       .def("deformed_vertices", [bufferRegion](py::object self, PythonDrawContext& frame, uint32_t primitive,
                                               std::string_view attribute) {
           return bufferRegion(self, self.cast<Rig&>().deformedVertices(frame.get(), primitive, attribute));
       }, HF_DOC(hotfish::scene::Rig::deformedVertices), py::arg("frame"), py::arg("primitive"), py::arg("attribute"));
    animation.def("region", [bufferRegion](py::object self, PythonDrawContext& frame) {
        const auto write = self.cast<Animation&>().beginWrite(&frame.get());
        return bufferRegion(self, write.region);
    }, "Return (buffer, byte offset, byte size) for this frame's animation data.", py::arg("frame"));
    animation.def("write", [](Animation& animation, PythonDrawContext& frame, py::object input) {
        auto bytes = objectBytes(input);
        auto buffer = animation.beginWrite(&frame.get());
        if (bytes.size() > buffer.region.byteSize)
            throw py::value_error("data exceeds the animation buffer");
        if (!bytes.empty())
            buffer.region.buffer->setData(buffer.region.byteOffset, bytes.data(), bytes.size());
    }, "Write bytes-like data into the animation buffer for this frame.", py::arg("frame"), py::arg("data"));
}

} // namespace hotfish::python
