// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/robot.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>

namespace hotfish::physics {
using namespace tensor;
using namespace scene;
using linalg::Vec3f;
struct PoseCamera::Impl {
    struct View {
        std::unique_ptr<RenderGraph> graph;
        std::vector<Drawable*> draw;
        RenderPass* pass;
        Image* image;
        TensorView destination;
    };
    std::unique_ptr<ResourceGroup> resources;
    Scene scene;
    std::map<std::string, uint32_t> labels;
    std::unique_ptr<Tensor> pixels;
    Sequence transform;
    std::vector<View> views;
};

PoseCamera::~PoseCamera() = default;
PoseCamera::PoseCamera(ResourceGroup& parent, TensorView poses, std::span<const BodyMesh> meshes, uint32_t width,
                       uint32_t height, BufferUsage usage)
    : impl(std::make_unique<Impl>()) {
    auto& self = *impl;
    if (!width || !height || meshes.empty())
        throw std::invalid_argument("camera requires positive dimensions and at least one mesh");
    if (poses.dtype() != DType::float32 || poses.shape().size() != 3 || poses.shape()[2] != 7)
        throw std::invalid_argument("poses must be a float32 tensor view with shape (batch, bodies, 7)");
    uint32_t batch = poses.shape()[0];
    self.resources = parent.addResourceGroup();
    auto& r = *self.resources;
    self.pixels = std::make_unique<Tensor>(r, Shape{batch, height, width, 4}, usage);
    shader::ShaderGraph shaderGraph;
    auto config = shader::PipelineConfiguration::builtIn();
    config.parameters.add<float>("link_id");
    auto depth = shaderGraph.pin(shaderGraph.split(shaderGraph.viewPosition())->z) * shaderGraph.k(-1.f);
    shaderGraph.frag(shaderGraph.makeRGBA(shaderGraph.param<float>("link_id"), depth, 0.f, 1.f));
    auto* technique = self.scene.addTechnique(shaderGraph.compile({shader::VertexParameter::position()}), config);
    struct Item {
        Mesh* mesh;
        SceneNode* node;
        Buffer* buffer;
        size_t stride;
    };
    std::vector<Item> items;
    auto inputPoses = input("poses", poses.shape());
    std::vector<Expr> outputs;
    Views views;
    for (auto& binding : meshes) {
        auto body = uint32_t(binding.body);
        auto& geometry = binding.mesh;
        if (body >= poses.shape()[1]) throw std::invalid_argument("camera mesh body is outside the pose tensor");
        if (binding.label.empty() || !geometry.numTriangles())
            throw std::invalid_argument("camera mesh needs a label and triangles");
        auto label = self.labels.emplace(binding.label, self.labels.size() + 1).first->second;
        auto mesh = self.scene.add<Mesh>(std::make_unique<geom::TriangleMesh>(geometry));
        auto node =
            self.scene.add<Apply>()->set(technique->createMaterial()->setParam("link_id", float(label)))->then(mesh);
        auto pose = select(inputPoses, 1, body);
        auto field = [&](int i) { return unsqueeze(select(pose, 1, i), 1); };
        auto x = field(3), y = field(4), z = field(5), w = field(6);
        uint32_t n = geometry.numVertices();
        std::vector<float> coords;
        for (uint32_t i = 0; i < n; i++)
            for (int j = 0; j < 3; j++) coords.push_back(geometry.positions()[i][j]);
        auto local = constant({n, 3}, coords);
        auto a = select(local, 1, 0), b = select(local, 1, 1), c = select(local, 1, 2);
        auto tx = 2.f * (y * c - z * b), ty = 2.f * (z * a - x * c), tz = 2.f * (x * b - y * a);
        auto vertices =
            stack(std::array{field(0) + a + w * tx + y * tz - z * ty, field(1) + b + w * ty + z * tx - x * tz,
                             field(2) + c + w * tz + x * ty - y * tx});
        outputs.push_back(vertices);
        size_t stride = size_t(n) * 12;
        auto buffer = r.allocateBuffer(
            batch * stride, BufferUsageFlag::Storage | BufferUsageFlag::Vertices | BufferUsageFlag::Writable);
        views.emplace_back(BufferRegion{buffer, 0, batch * stride}, vertices.shape());
        items.push_back({mesh, node, buffer, stride});
    }
    auto program = tensor::compile(r, std::array{inputPoses}, outputs);
    self.transform.append(program, std::array{Argument(poses)}, views);
    for (uint32_t i = 0; i < batch; i++) {
        auto image = r.allocateImage(width, height, ImageFormat::RGBA_Float32);
        auto pass = r.addRenderPass(image);
        auto sub = pass->addSubpass();
        sub->clearColor({0, 0, 0, 0});
        auto builder = self.scene.addRenderer();
        std::vector<drawable_id> ids;
        for (auto& item : items) {
            ids.push_back(builder->addDrawable(item.node));
            builder->bindVertexBuffer(item.mesh, "position", {item.buffer, i * item.stride, item.stride});
        }
        auto graph = builder->create(&r, *sub);
        std::vector<Drawable*> draw;
        for (auto id : ids) draw.push_back(graph->drawable(id));
        size_t stride = size_t(width) * height * 16;
        TensorView dest({self.pixels->view().region().buffer, i * stride, stride}, {height, width, 4});
        self.views.push_back({std::move(graph), draw, pass, image, dest});
        setView(i, {2, -3, 2}, {0, 0, 0});
    }
}

void PoseCamera::setView(uint32_t i, Vec3 position, Vec3 target, Vec3 up) {
    auto point = [](Vec3 p) {
        for (float f : p)
            if (!std::isfinite(f)) throw std::invalid_argument("camera requires finite coordinates");
        return Vec3f(p[0], p[1], p[2]);
    };
    auto p = point(position), t = point(target), u = point(up);
    auto c = cross(p - t, u);
    if (!(dot(c, c) > 0)) throw std::invalid_argument("camera direction and up must be nonzero and nonparallel");
    impl->views.at(i).graph->camera(p, t, u);
}

Tensor& PoseCamera::observations() { return *impl->pixels; }

const std::map<std::string, uint32_t>& PoseCamera::labels() const { return impl->labels; }

Tensor& PoseCamera::record(DrawContext& frame) {
    impl->transform.record(frame);
    for (auto& view : impl->views) {
        frame.renderPass(view.pass);
        for (auto d : view.draw) d->draw(&frame);
        frame.copyToTensor(*view.image, view.destination);
    }
    return observations();
}
}  // namespace hotfish::physics
