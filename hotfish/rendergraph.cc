// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <functional>
#include <mutex>
#include <utility>

#include "rendergraph.hpp"

static const glm::mat4 OpenGLToVulkan(1.0f,  0.0f, 0.0f, 0.0f,
                                      0.0f, -1.0f, 0.0f, 0.0f,
                                      0.0f,  0.0f, 1.0f, 0.0f,
                                      0.0f,  0.0f, 0.0f, 1.0f);

extern "C" uint8_t  interpass_frag_spv_data[];
extern "C" unsigned interpass_frag_spv_size;
extern "C" uint8_t  interpass_vert_spv_data[];
extern "C" unsigned interpass_vert_spv_size;

void Light::setParameters(LightParameters parameters) {
    if (parameters.type != LightType::directional && parameters.type != LightType::point &&
        parameters.type != LightType::spot)
        throw std::invalid_argument("invalid scene light type");
    if (!std::ranges::all_of(parameters.color, [](float value) { return std::isfinite(value) && value >= 0; }))
        throw std::invalid_argument("light color must be finite and nonnegative");
    if (!std::isfinite(parameters.intensity) || parameters.intensity < 0)
        throw std::invalid_argument("light intensity must be finite and nonnegative");
    if (!std::ranges::all_of(parameters.position, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("light position must be finite");
    auto& direction = parameters.direction;
    const auto length = std::hypot(double(direction[0]), double(direction[1]), double(direction[2]));
    if (!(length > 0) || !std::isfinite(length))
        throw std::invalid_argument("light direction must be finite and nonzero");
    for (float& component : direction)
        component = float(component / length);
    if (!std::isfinite(parameters.range) || parameters.range < 0)
        throw std::invalid_argument("light range must be finite and nonnegative");
    if (!(parameters.innerAngle >= 0 && parameters.outerAngle >= parameters.innerAngle &&
          parameters.outerAngle > 0 && parameters.outerAngle <= std::numbers::pi_v<float> / 2))
        throw std::invalid_argument("spot light angles must satisfy 0 <= inner <= outer <= pi/2 and outer > 0");
    *data = parameters;
}

LightData LightInstance::pack() const {
    const auto& light = *data;
    const auto inverseRange = light.range > 0 ? 1.0f / light.range : 0.0f;
    LightData packed{
        .color = glm::make_vec3(light.color.data()),
        .intensity = light.intensity,
        .pv = glm::vec3(0),
        .range = light.range,
        .dv = glm::vec3(0),
        .cosOuter = std::cos(light.outerAngle),
        .cosInner = std::cos(light.innerAngle),
        .invRange2 = inverseRange * inverseRange,
        .type_flags = uint32_t(light.type),
        .shadowIndex = ~0u,
        .cookieIndex = ~0u,
    };
    if (packed.cosInner > packed.cosOuter)
        packed.invAngleScale = 1.0f / (packed.cosInner - packed.cosOuter);
    if (light.type != LightType::directional) {
        packed.pv = glm::vec3(model * glm::vec4(glm::make_vec3(light.position.data()), 1));
        if (!std::isfinite(packed.pv.x) || !std::isfinite(packed.pv.y) || !std::isfinite(packed.pv.z))
            packed.intensity = 0;
    }
    if (light.type != LightType::point) {
        const auto direction = glm::mat3(model) * glm::make_vec3(light.direction.data());
        const auto length = std::hypot(double(direction.x), double(direction.y), double(direction.z));
        if (length > 0 && std::isfinite(length)) {
            auto& out = light.type == LightType::directional ? packed.pv : packed.dv;
            out = {float(direction.x / length), float(direction.y / length), float(direction.z / length)};
        } else {
            packed.intensity = 0;
        }
    }
    return packed;
}


RenderResources::RenderResources(ResourceGroup* prg) {
    rg = prg->addResourceGroup();
    outputPass = {};
    lastTargetSize = {};
    uniforms.view =
        glm::lookAt(glm::vec3(0.0f, -40.0f, 25.0f), glm::vec3(0.0f, 0.0f, 5.0f),
                    glm::vec3(0.0f, 0.0f, 1.0f));
    uniforms.viewInv = glm::inverse(uniforms.view);
    uniforms.proj = OpenGLToVulkan *
                    glm::perspective(glm::radians(45.0f), 1.7777778f, 0.1f, 1000.0f);
    uniforms.projInv = glm::inverse(uniforms.proj);
}

RenderResources::~RenderResources() {
}

std::vector<BufferRegion> createBufferStorage(ResourceGroup* rg, std::size_t size, BufferUpdateModel model, hotfish::BufferUsage usage) {
    std::vector<BufferRegion> result;
    Buffer* buf;
    int n;
    switch (model) {
        case BufferUpdateModel::Static:
            result.emplace_back(rg->allocateBuffer(size, usage), 0, size);
            return result;
        case BufferUpdateModel::FrameSync:
            n = rg->ownerDevice()->frameSlotCount();
            if (usage.has(BufferUsageFlag::Storage)) {
                for (int i = 0; i < n; ++i)
                    result.emplace_back(rg->allocateBuffer(size, usage | BufferUsageFlag::Writable), 0, size);
                return result;
            }
            buf = rg->allocateBuffer(n * size, usage | BufferUsageFlag::Writable);
            for (int i = 0; i < n; ++ i)
                result.emplace_back(buf, size * i, size);
            return result;
        case BufferUpdateModel::Async:
        default:
            throw std::logic_error("not implemented");
    }
}

void RenderResources::createBufferGroup(int grp, int n, const std::vector<std::size_t>& offsets) {
    auto& bg = bufgroups[grp];
    auto bufs = createBufferStorage(rg.get(), bg.size, bg.model, bg.usage);
    for (auto& buf : bufs) {
        auto br = bg.rstore.emplace_back(std::make_unique<BufferRegion[]>(n)).get();
        for (int idx = 0; idx < n; ++idx) {
            br[idx].buffer = buf.buffer;
            br[idx].byteOffset = buf.byteOffset + offsets[idx];
            br[idx].byteSize = offsets[idx + 1] - offsets[idx];
        }
    }
    int slots = rg->ownerDevice()->frameSlotCount();
    if (bg.model == BufferUpdateModel::Static)
        for (int i = 0; i < slots; ++ i)
            bg.sets.emplace_back(bg.rstore[0].get());
    else if (bg.model == BufferUpdateModel::FrameSync)
        for (int i = 0; i < slots; ++i)
            bg.sets.emplace_back(bg.rstore[i].get());
}

void RenderResources::initBufferGroup(int grp, const std::vector<StreamPtr>& streams) {
    auto& bg = bufgroups[grp];
    auto* buffer = bg.sets[0]->buffer;
    if (bg.model == BufferUpdateModel::Static) {
        buffer->setData(streams.begin(), streams.end());
        return;
    }
    std::vector<char> contents(bg.size);
    size_t offset = 0;
    for (const auto& stream : streams) {
        size_t remaining = stream->bytesRemaining();
        while (remaining != 0) {
            auto read = stream->fetchChunk(contents.data() + offset, remaining);
            if (read == 0)
                throw std::runtime_error("vertex stream ended before its declared size");
            remaining -= read;
            offset += read;
        }
    }
    for (const auto* slot : bg.sets)
        slot[0].buffer->setData(slot[0].byteOffset, contents.data(), contents.size());
}

BufferRegion FrameAnimation::region(DrawContext& frame) const {
    const auto* context = dynamic_cast<const IDrawContext*>(&frame);
    if (!context || context->ownerDevice() != device)
        throw std::invalid_argument("animation frame belongs to another device");
    if (!context->isRecording())
        throw std::logic_error("animation requires an active frame");
    return slots.at(frame.frameSlot());
}

BufferRegion FrameAnimation::acquireWriteBuffer(DrawContext* frame) {
    if (!frame)
        throw std::invalid_argument("a draw context is required for a frame animation");
    return region(*frame);
}

void RenderResources::updateProjection(DrawContext& frame, std::array<float, 2> offset) {
    const auto size = frame.renderTargetSize(*outputPass.renderPass);
    if (size.width > 0 && size.height > 0 && (size != lastTargetSize || offset != projectionOffset)) {
        uniforms.proj =
            OpenGLToVulkan *
            glm::perspective(glm::radians(45.0f),
                             size.width / (float)size.height, 0.1f,
                             1000.0f);
        uniforms.proj[2][0] -= offset[0];
        uniforms.proj[2][1] -= offset[1];
        uniforms.projInv = glm::inverse(uniforms.proj);
        lastTargetSize = size;
        projectionOffset = offset;
    }
}

void RenderResources::updateLights(DrawContext& frame) {
    if (lights.empty())
        return;
    auto& recorded = lightFrameTimes.at(frame.frameSlot());
    const auto timestamp = frame.timestamp();
    if (recorded == timestamp)
        return;
    std::ranges::transform(lights, packedLights.begin(), &LightInstance::pack);
    frame.setPerFrameData(baseDescriptorSet, lightsBinding, reinterpret_cast<const char*>(packedLights.data()),
                          packedLights.size() * sizeof(LightData));
    recorded = timestamp;
}

void RenderResources::startDraw(DrawContext* dc, RgDrawState& state) {
    updateProjection(*dc, projectionOffset);
    dc->setUniform(baseDescriptorSet, uniformBinding, uniforms);
    updateLights(*dc);
}

void RenderResources::executeDraw(DrawContext* dc, class DrawCommand* command, RgDrawState& state) {
    state.curPass = &outputPass;
    for (auto& subpass : outputPass.subpasses) {
        auto subpassState = state;
        subpassState.curSubpass = &subpass;
        subpassState.geometryPass = subpass.subpassId == 0;
        dc->pipeline(subpass.pipeline);
        dc->descriptorSet(0, baseDescriptorSet);
        dc->descriptorSet(1, subpass.descriptorSet);
        command->draw(subpassState, dc);
    }
}

void DrawableImpl::draw(DrawContext* dc, const float transform[16]) {
    if (commands) {
        RgDrawState state(initialState);
        state.bufset = dc->frameSlot();
        state.pcs.model = glm::make_mat4(transform);
        rr->startDraw(dc, state);
        rr->executeDraw(dc, commands.get(), state);
    }
}

HOTFISH_PUBLIC RenderGraph::RenderGraph(std::unique_ptr<impl>&& pImpl)
    : pImpl(std::move(pImpl)) {}

HOTFISH_PUBLIC RenderGraph::~RenderGraph() {}

HOTFISH_PUBLIC Drawable* RenderGraph::drawable(drawable_id id) {
    return pImpl->resources.drawables[id];
}

HOTFISH_PUBLIC Animation* RenderGraph::animation(animation_id id) {
    return pImpl->resources.animations[id];
}

Rig* RenderGraph::rig(drawable_id id, size_t index) {
    auto& resources = pImpl->resources;
    const auto [start, count] = resources.rigRanges.at(id);
    if (index >= count)
        throw std::out_of_range("drawable has no rig at this index");
    return resources.rigStore.at(start + index).get();
}

size_t RenderGraph::rigCount(drawable_id id) const {
    return pImpl->resources.rigRanges.at(id).second;
}

HOTFISH_PUBLIC Window* RenderGraph::window() const {
    return resourceGroup().window();
}

Device* RenderGraph::ownerDevice() const {
    return resourceGroup().ownerDevice();
}

ResourceGroup& RenderGraph::resourceGroup() const {
    return *pImpl->resources.rg;
}

Subpass& RenderGraph::lastSceneSubpass() const {
    const auto& subpasses = pImpl->resources.outputPass.subpasses;
    if (subpasses.empty())
        throw std::invalid_argument("the render graph has no scene subpass");
    return *subpasses.back().subpass;
}

void RenderGraph::prepareProjection(DrawContext& frame, std::array<float, 2> offset) {
    if (frame.ownerDevice() != ownerDevice())
        throw std::invalid_argument("draw context belongs to another device");
    if (!frame.isActive())
        throw std::logic_error("preparing a projection requires an active frame");
    if (!std::isfinite(offset[0]) || !std::isfinite(offset[1]))
        throw std::invalid_argument("projection offset must be finite");
    pImpl->resources.updateProjection(frame, offset);
}

HOTFISH_PUBLIC void RenderGraph::worldRay(WindowCoordinate coord,
                                          float result[2][3]) {
    const auto& resources = pImpl->resources;
    auto* window = resources.rg->window();
    const auto ws = window ? window->windowSize() : resources.lastTargetSize;
    if (ws.width <= 0 || ws.height <= 0)
        throw std::logic_error("world ray requires a drawable viewport");
    glm::vec4 ndc =
        glm::vec4(glm::clamp<float>(coord.x / ws.width * 2 - 1, -1, 1),
                  glm::clamp<float>(2 * coord.y / ws.height - 1, -1, 1), 0, 1);
    glm::vec4 pixel_w = pImpl->resources.uniforms.viewInv *
                        (pImpl->resources.uniforms.projInv * ndc);
    pixel_w /= pixel_w.w;
    glm::vec4 ndc_far = glm::vec4(ndc.x, ndc.y, 1, 1);
    glm::vec4 far_w = pImpl->resources.uniforms.viewInv *
                      (pImpl->resources.uniforms.projInv * ndc_far);
    far_w /= far_w.w;
    glm::vec4 ray = glm::normalize(far_w - pixel_w);
    result[0][0] = pixel_w.x;
    result[0][1] = pixel_w.y;
    result[0][2] = pixel_w.z;
    result[1][0] = ray.x;
    result[1][1] = ray.y;
    result[1][2] = ray.z;
}

HOTFISH_PUBLIC WindowCoordinate RenderGraph::screenCoordinate(float x, float y,
                                                              float z) {
    auto xyz = glm::vec4(x, y, z, 1);
    xyz =
        pImpl->resources.uniforms.proj * (pImpl->resources.uniforms.view * xyz);
    xyz /= xyz.w;
    const auto& resources = pImpl->resources;
    auto* window = resources.rg->window();
    const auto ws = window ? window->windowSize() : resources.lastTargetSize;
    if (ws.width <= 0 || ws.height <= 0)
        throw std::logic_error("screen coordinate requires a drawable viewport");
    return WindowCoordinate{.x = (xyz.x + 1) / 2 * ws.width,
                            .y = (xyz.y + 1) / 2 * ws.height};
}

linalg::Vec3f OrbitControl::target() const {
    const auto camera = linalg::affineInverse(rg->view<linalg::Mat4f>());
    const auto point = camera[3] - viewDistance * camera[2];
    return {point.x, point.y, point.z};
}

void OrbitControl::frame(const linalg::Vec3f& target, float distance) {
    if (!(distance > 0) || !std::isfinite(distance))
        throw std::invalid_argument("orbit distance must be positive and finite");
    if (!std::isfinite(target.x) || !std::isfinite(target.y) || !std::isfinite(target.z))
        throw std::invalid_argument("orbit target must be finite");
    const auto camera = linalg::affineInverse(rg->view<linalg::Mat4f>());
    const linalg::Vec3f back{camera[2].x, camera[2].y, camera[2].z};
    const linalg::Vec3f up{camera[1].x, camera[1].y, camera[1].z};
    if (dragmode != NONE) {
        rg->window()->cursorMode(prevCursorMode);
        dragmode = NONE;
    }
    slerp = false;
    viewDistance = distance;
    rg->camera(target + distance * back, target, up);
}

HOTFISH_PUBLIC float RenderGraph::elapsedSeconds(DrawContext* dc) {
    if (!dc || dc->ownerDevice() != pImpl->resources.rg->ownerDevice())
        throw std::invalid_argument("draw context belongs to another device");
    using float_seconds = std::chrono::duration<float>;
    float_seconds dt = dc->timestamp() - pImpl->t0;
    return dt.count();
}

HOTFISH_PUBLIC void RenderGraph::slerpCamera(float cpos[3], float fp[3],
                                             float up[3],
                                             float transitionTime) {
    // TODO: slerp
    pImpl->resources.uniforms.view = glm::lookAt(
        glm::vec3(cpos[0], cpos[1], cpos[2]), glm::vec3(fp[0], fp[1], fp[2]),
        glm::vec3(up[0], up[1], up[2]));
    pImpl->resources.uniforms.viewInv =
        glm::inverse(pImpl->resources.uniforms.view);
}

HOTFISH_PUBLIC void RenderGraph::setCamera(float m[4][4]) {
    pImpl->resources.uniforms.view = glm::mat4(
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3],
        m[2][0], m[2][1], m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3]);
    pImpl->resources.uniforms.viewInv =
        glm::inverse(pImpl->resources.uniforms.view);
}

HOTFISH_PUBLIC void RenderGraph::PVptrs(float*& view, float*& viewInv,
                                        float*& proj, float*& projInv) const {
    view = glm::value_ptr(pImpl->resources.uniforms.view);
    viewInv = glm::value_ptr(pImpl->resources.uniforms.viewInv);
    proj = glm::value_ptr(pImpl->resources.uniforms.proj);
    projInv = glm::value_ptr(pImpl->resources.uniforms.projInv);
}
