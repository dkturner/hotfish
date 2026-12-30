// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_set>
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
        parameters.type != LightType::spot && parameters.type != LightType::area)
        throw std::invalid_argument("invalid scene light type");
    if (parameters.castsShadows && parameters.type != LightType::directional && parameters.type != LightType::spot)
        throw std::invalid_argument("shadow maps require a directional or spot light");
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
    if (!std::isfinite(parameters.radius) || parameters.radius < 0)
        throw std::invalid_argument("light radius must be finite and nonnegative");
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
        .radius2 = light.type == LightType::directional ? 0.0f : light.radius * light.radius,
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

void RenderResources::setView(const glm::mat4& view) {
    uniforms.view = view;
    uniforms.viewInv = glm::inverse(view);
    cameraTransition.reset();
}

void RenderResources::updateCamera(Time timestamp) {
    auto& transition = *cameraTransition;
    const float t = std::chrono::duration<float>(timestamp - transition.start).count() / transition.seconds;
    // Multiple drawables can share a frame, which may also predate the request.
    if (t <= transition.progress)
        return;
    if (t >= 1) {
        setView(transition.targetView);
        return;
    }

    transition.progress = t;
    const auto eye = glm::mix(transition.fromPosition, transition.toPosition, t);
    const auto rotation = glm::normalize(glm::slerp(transition.fromRotation, transition.toRotation, t));
    uniforms.view = glm::translate(glm::mat4_cast(rotation), -eye);
    uniforms.viewInv = glm::mat4_cast(glm::conjugate(rotation));
    uniforms.viewInv[3] = glm::vec4(eye, 1.f);
}

void RenderResources::updateProjection(DrawContext& frame, std::array<float, 2> offset) {
    if (cameraTransition)
        updateCamera(frame.timestamp());
    const auto size = frame.renderTargetSize(destination ? *destination : *outputPass.renderPass);
    if (size.width > 0 && size.height > 0 && (size != lastTargetSize || offset != projectionOffset)) {
        const float aspect = float(size.width) / size.height;
        glm::mat4 projection;
        if (!lens)
            projection = glm::perspective(glm::radians(45.f), aspect, .1f, 1000.f);
        else if (lens->orthographic)
            projection = glm::orthoRH_ZO(-lens->xmag, lens->xmag, -lens->ymag, lens->ymag, lens->znear, *lens->zfar);
        else if (lens->zfar)
            projection = glm::perspectiveRH_ZO(lens->yfov, lens->aspectRatio.value_or(aspect), lens->znear, *lens->zfar);
        else {
            projection = glm::infinitePerspective(lens->yfov, lens->aspectRatio.value_or(aspect), lens->znear);
            projection[3][2] = -lens->znear; // Vulkan depth [0,1].
        }
        uniforms.proj = OpenGLToVulkan * projection;
        for (int i = 0; i < 4; ++i) {
            uniforms.proj[i][0] += offset[0] * uniforms.proj[i][3];
            uniforms.proj[i][1] += offset[1] * uniforms.proj[i][3];
        }
        uniforms.projInv = glm::inverse(uniforms.proj);
        lastTargetSize = size;
        projectionOffset = offset;
    }
}

DescriptorSet* RenderResources::createBaseDescriptorSet() {
    auto builder = rg->addDescriptorSet();
    uniformBinding = builder->addUniform<Uniforms>();
    lightsBinding = builder->addPerFrameData(lights.size() * sizeof(LightData),
                                              BufferUsageFlag::Storage | BufferUsageFlag::Shared);
    builder->addTextureArray(images);
    if (environment[0])
        for (auto* map : environment) builder->addTexture(map);
    return builder->create();
}

void RenderResources::selectSensorView(DrawContext& frame) {
    // Uniform writes are per frame slot. Preserve earlier camera values until the
    // GPU has consumed every view of this batch, reusing the sets on later frames.
    if (sensorTime != frame.timestamp()) {
        sensorTime = frame.timestamp();
        usedViews = 0;
    }
    if (usedViews && sensorViews[usedViews - 1].camera == uniforms)
        return;
    if (usedViews == sensorViews.size())
        sensorViews.push_back({usedViews ? createBaseDescriptorSet() : baseDescriptorSet, {}});
    auto& view = sensorViews[usedViews++];
    view.camera = uniforms;
    baseDescriptorSet = view.descriptors;
    if (!lights.empty())
        lightFrameTimes.at(frame.frameSlot()).reset();
}

void RenderResources::updateLights(DrawContext& frame) {
    if (lights.empty())
        return;
    auto& recorded = lightFrameTimes.at(frame.frameSlot());
    const auto timestamp = frame.timestamp();
    if (recorded == timestamp)
        return;
    std::ranges::transform(lights, packedLights.begin(), &LightInstance::pack);
    for (size_t i = 0; i < shadowMaps.size(); ++i) {
        const auto& map = shadowMaps[i];
        if (!map.light) continue;
        auto& light = packedLights[*map.light];
        if (!lights[*map.light].data->castsShadows || light.intensity <= 0) continue;
        if (map.cascade == 0) light.shadowIndex = uint32_t(*shadowBase + i);
        if ((light.type_flags & 3u) == uint32_t(LightType::directional))
            light.cascadeCount = map.cascade + 1;
    }
    frame.setPerFrameData(baseDescriptorSet, lightsBinding, reinterpret_cast<const char*>(packedLights.data()),
                          packedLights.size() * sizeof(LightData));
    recorded = timestamp;
}

void RenderResources::setShadowSettings(ShadowSettings settings) {
    if (!settings.resolution || !std::isfinite(settings.depthBias) || settings.depthBias < 0 ||
        !std::isfinite(settings.slopeBias) || settings.slopeBias < 0 || settings.filterRadius > 4)
        throw std::invalid_argument("expected positive shadow resolution, finite nonnegative bias and PCF radius 0 to 4");
    if (!settings.cascadeCount || settings.cascadeCount > 4 ||
        !std::isfinite(settings.cascadeDistance) || settings.cascadeDistance <= 0 ||
        !(settings.cascadeLambda >= 0 && settings.cascadeLambda <= 1))
        throw std::invalid_argument("expected 1 to 4 cascades, positive finite distance and split lambda in [0,1]");
    if (!std::isfinite(settings.ssaoStrength) || settings.ssaoStrength < 0 ||
        !std::isfinite(settings.ssaoRadius) || settings.ssaoRadius <= 0)
        throw std::invalid_argument("expected finite nonnegative SSAO strength and positive finite radius");
    if (shadowBase && (settings.resolution != shadowSettings.resolution ||
                       settings.cascadeCount != shadowSettings.cascadeCount))
        throw std::logic_error("changing shadow resolution or cascade count requires a new render graph");
    if (baseDescriptorSet && settings.ssaoStrength > 0 && !cameraDepth)
        throw std::logic_error("enabling SSAO requires a render graph built with a camera depth pass");
    shadowSettings = settings;
    uniforms.depthBias = settings.depthBias;
    uniforms.slopeBias = settings.slopeBias;
    uniforms.filterRadius = int(settings.filterRadius);
    uniforms.shadowSize = float(settings.resolution);
    uniforms.ssaoStrength = settings.ssaoStrength;
    uniforms.ssaoRadius = settings.ssaoRadius;
}

void RenderResources::updateCascades(ShadowBatch& batch) {
    const auto count = shadowSettings.cascadeCount;
    if (count == 1) return;
    const float nearPlane = lens ? lens->znear : .1f;
    const float farPlane = std::min(shadowSettings.cascadeDistance,
                               lens ? lens->zfar.value_or(shadowSettings.cascadeDistance) : 1000.f);
    uniforms.cascadeEnds = uniforms.cascadeBlendStarts = glm::vec4(0);
    if (farPlane <= nearPlane) return;

    // Work in unjittered camera space. A bounding sphere gives each slice
    // a constant texel size under both camera rotation and translation.
    auto corner = [&](float x, float y, float depth) {
        const auto& p = uniforms.proj;
        const auto clip = p * glm::vec4(0, 0, -depth, 1);
        return glm::vec3((x*clip.w - clip.x)/p[0][0], (y*clip.w - clip.y)/p[1][1], -depth);
    };
    float start = nearPlane;
    for (uint32_t i = 0; i < count; ++i) {
        const float t = float(i+1)/count;
        const float linear = std::lerp(nearPlane, farPlane, t);
        const float logarithmic = nearPlane > 0 ? nearPlane * std::pow(farPlane/nearPlane, t) : linear;
        const float end = i+1 == count ? farPlane : std::lerp(linear, logarithmic, shadowSettings.cascadeLambda);
        const float previous = i ? uniforms.cascadeEnds[i-1] : nearPlane;
        uniforms.cascadeEnds[i] = end;
        uniforms.cascadeBlendStarts[i] = std::lerp(previous, end, .9f);
        const auto center = corner(0, 0, (start+end)*.5f);
        float radius = 0;
        for (float depth : {start, end})
            for (float x : {-1.f, 1.f})
                for (float y : {-1.f, 1.f})
                    radius = std::max(radius, glm::distance(center, corner(x, y, depth)));
        // Reserve a border for texel snapping and the widest supported PCF kernel.
        radius /= std::max(.5f, 1.f - 10.f/uniforms.shadowSize);
        batch.cascadeSpheres[i] = glm::vec4(glm::vec3(uniforms.viewInv * glm::vec4(center, 1)), radius);
        start = uniforms.cascadeBlendStarts[i];
    }
}

void RenderResources::beginShadows(IDrawContext& frame) {
    if (frame.currentPass != outputPass.renderPass)
        frame.renderPass(outputPass.renderPass);
    if (!shadowBatch.expired()) return;
    auto batch = std::make_shared<ShadowBatch>();
    updateCascades(*batch);
    if (shadowSettings.ssaoStrength > 0) {
        const auto camera = effects.temporalAA ? jitteredCamera() : uniforms;
        batch->cameraProjection = camera.proj * camera.view;
    }
    frame.retain(static_cast<IDescriptorSet&>(*shadowMatrices));
    if (casterInputs) {
        frame.retain(static_cast<IDescriptorSet&>(*casterInputs));
        frame.setUniform(casterInputs, 0, uniforms);
    }
    for (const auto& map : shadowMaps)
        frame.retain(static_cast<IVulkanPipeline&>(*map.pipeline));
    for (const auto& technique : techniques)
        for (auto* pipeline : technique.maskedCasters)
            frame.retain(static_cast<IVulkanPipeline&>(*pipeline));
    shadowBatch = batch;
    frame.beforePass([resources = shared_from_this(), batch = std::move(batch)](DrawContext& frame) {
        resources->recordShadows(frame, *batch);
    });
}

namespace {

using Bounds = std::array<glm::vec3, 2>;

// Conservative under nonuniform scale, reflection and shear. The same box
// drives both the map fit and rejection of casters outside a spotlight.
Bounds transformBounds(const Bounds& local, const glm::mat4& model) {
    const auto center = glm::vec3(model * glm::vec4(.5f*(local[0]+local[1]), 1));
    const auto extent = .5f*(local[1]-local[0]);
    const glm::vec3 radius = glm::abs(glm::vec3(model[0]))*extent.x +
                             glm::abs(glm::vec3(model[1]))*extent.y +
                             glm::abs(glm::vec3(model[2]))*extent.z;
    return {center-radius, center+radius};
}

bool outsideSpot(const Bounds& world, const RenderResources::FitPush& fit) {
    const auto box = transformBounds(world, fit.view);
    const float farthest = -box[0].z;
    const float halfWidth = farthest*fit.cone;
    return farthest < .01f || (fit.range > 0 && -box[1].z > fit.range) ||
           box[0].x > halfWidth || box[1].x < -halfWidth || box[0].y > halfWidth || box[1].y < -halfWidth;
}

BufferRegion whole(Buffer* buffer) { return {buffer, 0, buffer->size()}; }

} // namespace

void RenderResources::recordShadows(DrawContext& frame, const ShadowBatch& batch) {
    const bool shadows = std::ranges::any_of(shadowMaps, [&](const ShadowMap& map) {
        return map.light && packedLights[*map.light].shadowIndex != ~0u;
    });
    if (!shadows && !batch.cameraProjection) return;
    const auto slot = frame.frameSlot();
    const auto infinity = std::numeric_limits<float>::infinity();
    Bounds world{glm::vec3(infinity), glm::vec3(-infinity)};
    std::vector<std::optional<Bounds>> boxes(batch.draws.size());
    bool dynamic = false;
    auto reduce = [&](BufferRegion vertices, const BoundsPush& push) {
        const std::array bindings{
            ComputeBinding{vertices, ComputeAccess::read},
            ComputeBinding{whole(shadowBounds), push.count ? ComputeAccess::readWrite : ComputeAccess::write}};
        frame.dispatch({reduceBounds, bindings, std::as_bytes(std::span(&push, 1)),
                        {std::clamp((push.count+127)/128, 1u, 1024u), 1, 1}});
    };
    for (size_t index = 0; shadows && index < batch.draws.size(); ++index) {
        const auto& item = batch.draws[index];
        const auto& mesh = meshes[item.mesh];
        if (mesh.dynamicBounds) {
            if (!dynamic) {
                // Zero vertices initializes the ordered min/max accumulator.
                reduce(whole(shadowTransforms), {});
                dynamic = true;
            }
            auto vertices = region(mesh.vertexBuffers[mesh.positionBinding], slot);
            const auto& limits = dynamic_cast<IVulkanDevice&>(*frame.ownerDevice()).vkDeviceProperties()->limits;
            const auto offset = vertices.byteOffset % limits.minStorageBufferOffsetAlignment;
            BoundsPush push{item.model, uint32_t(offset/sizeof(float)), uint32_t(vertices.byteSize/(3*sizeof(float)))};
            vertices.byteOffset -= offset;
            vertices.byteSize += offset;
            reduce(vertices, push);
        } else if (mesh.bounds) {
            const auto& box = boxes[index].emplace(transformBounds(*mesh.bounds, item.model));
            world[0] = glm::min(world[0], box[0]);
            world[1] = glm::max(world[1], box[1]);
        }
    }

    // Buffer dependencies order skinning/tensor writes, the reduction and
    // projection, and finally both the depth and material draws.
    const std::array bindings{ComputeBinding{whole(shadowBounds), ComputeAccess::read},
                              ComputeBinding{whole(shadowTransforms), ComputeAccess::write}};
    for (uint32_t i = 0; i < shadowMaps.size(); ++i) {
        const auto& map = shadowMaps[i];
        FitPush fit{glm::mat4(1), glm::vec4(world[0],0), glm::vec4(world[1],0),
                    0, 0, i, uint32_t(dynamic), {}};
        if (!map.light) {
            if (!batch.cameraProjection) continue;
            fit.view = *batch.cameraProjection;
            fit.cone = -1;
        } else {
            const auto& light = packedLights[*map.light];
            if (light.shadowIndex == ~0u) continue;
            const bool spot = (light.type_flags & 3u) == uint32_t(LightType::spot);
            if (spot && map.cascade) continue;
            const auto direction = spot ? light.dv : light.pv;
            const auto up = std::abs(direction.z) < .9f ? glm::vec3(0,0,1) : glm::vec3(0,1,0);
            fit.view = glm::lookAtRH(glm::vec3(0), direction, up);
            if (spot) {
                fit.view = glm::translate(fit.view, -light.pv);
                fit.cone = std::tan(std::clamp(std::acos(light.cosOuter), .0001f, 1.565f));
                fit.range = light.range;
            } else if (light.cascadeCount > 1) {
                const auto sphere = batch.cascadeSpheres[map.cascade];
                if (sphere.w <= 0) continue;
                const auto center = glm::vec2(fit.view * glm::vec4(glm::vec3(sphere), 1));
                const float texel = 2*sphere.w / uniforms.shadowSize;
                fit.cascade = glm::vec4(glm::round(center/texel)*texel, sphere.w, 0);
            }
        }
        frame.dispatch({fitShadow, bindings, std::as_bytes(std::span(&fit, 1))});
        frame.pipeline(map.pipeline);
        frame.descriptorSet(0, shadowMatrices);
        auto* active = map.pipeline;
        for (size_t index = 0; index < batch.draws.size(); ++index) {
            const auto& item = batch.draws[index];
            const auto& mesh = meshes[item.mesh];
            const auto& technique = techniques[item.technique];
            if (!technique.castsShadows || mesh.positionBinding < 0 ||
                (mesh.topology != PrimitiveTopology::TRIANGLE_LIST &&
                 mesh.topology != PrimitiveTopology::TRIANGLE_STRIP && mesh.topology != PrimitiveTopology::TRIANGLE_FAN))
                continue;
            if (boxes[index]) {
                if (fit.cone > 0 && outsideSpot(*boxes[index], fit)) continue;
                if (fit.cascade.z > 0) {
                    const auto box = transformBounds(*boxes[index], fit.view);
                    const auto center = glm::vec2(fit.cascade);
                    const auto radius = fit.cascade.z;
                    if (glm::any(glm::greaterThan(glm::vec2(box[0]), center + radius)) ||
                        glm::any(glm::lessThan(glm::vec2(box[1]), center - radius))) continue;
                }
            }
            const bool masked = !technique.maskedCasters.empty();
            auto* pipeline = masked ? technique.maskedCasters[i] : map.pipeline;
            if (pipeline != active) {
                frame.pipeline(pipeline);
                frame.descriptorSet(0, masked ? casterInputs : shadowMatrices);
                if (masked) {
                    frame.descriptorSet(1, technique.descriptorSet);
                    frame.descriptorSet(2, shadowMatrices);
                }
                active = pipeline;
            }
            frame.primitiveTopology(mesh.topology);
            if (masked) {
                vertexRegions.clear();
                for (const auto& ref : mesh.vertexBuffers) vertexRegions.push_back(region(ref, slot));
                frame.vertexBuffers(0, vertexRegions.data(), vertexRegions.size());
            } else {
                frame.vertexBuffer(region(mesh.vertexBuffers[mesh.positionBinding], slot));
            }
            frame.indexBuffer(region(mesh.indexBuffer, slot), mesh.indexDType);
            frame.pushConstants(CasterPush{item.model, i, item.materialIndex});
            frame.drawIndices(mesh.indexCount);
        }
    }
}

void RenderResources::drawView(DrawContext& frame) {
    if (!view.pipeline)
        return;
    // Each instance of the pass, such as each face of a cubemap, needs its own view draw.
    auto* context = dynamic_cast<IDrawContext*>(&frame);
    if (context && context->subpassRecorded(*outputPass.view))
        return;
    frame.pipeline(view.pipeline);
    frame.descriptorSet(0, view.inputs);
    frame.pushConstants(ViewPushConstants{
        .transform = static_cast<int32_t>(view.settings.transform),
        .exposure = std::exp2(view.settings.exposure),
        .inverseGamma = 1.0f / view.settings.gamma,
        .samples = view.samples,
    });
    frame.drawVertices(3);
}

void RenderResources::startDraw(DrawContext* dc) {
    if (post) beginPost(dynamic_cast<IDrawContext&>(*dc));
    else updateProjection(*dc, projectionOffset);
    uniforms.inverseExtent = {1.f/lastTargetSize.width, 1.f/lastTargetSize.height};
    uniforms.rotation = environmentSettings.rotation;
    uniforms.intensity = environmentSettings.intensity;
    if (shadowBase)
        beginShadows(dynamic_cast<IDrawContext&>(*dc));
    if (!sensorChannels.empty())
        selectSensorView(*dc);
    dc->setUniform(baseDescriptorSet, uniformBinding, effects.temporalAA ? jitteredCamera() : uniforms);
    updateLights(*dc);
    if (sky || deferredLighting) {
        auto& context = dynamic_cast<IDrawContext&>(*dc);
        if (!context.subpassRecorded(*outputPass.subpass)) {
            if (sky && environmentSettings.background) {
                dc->pipeline(sky);
                dc->descriptorSet(0, baseDescriptorSet);
                dc->drawVertices(3);
            }
            if (deferredLighting) {
                dc->pipeline(deferredLighting);
                dc->descriptorSet(0, baseDescriptorSet);
                dc->descriptorSet(1, gbufferInputs);
                if (shadowMatrices) dc->descriptorSet(2, shadowMatrices);
                dc->drawVertices(3);
            }
        }
    }
    drawView(*dc);
}

void _checkViewSettings(const ViewSettings& settings) {
    const auto transform = static_cast<int>(settings.transform);
    if (transform < static_cast<int>(ViewSettings::Transform::none) ||
        transform > static_cast<int>(ViewSettings::Transform::khronosPbrNeutral))
        throw std::invalid_argument("unknown view transform");
    if (!std::isfinite(settings.exposure))
        throw std::invalid_argument("view exposure must be finite");
    if (!std::isfinite(settings.gamma) || settings.gamma <= 0)
        throw std::invalid_argument("view gamma must be positive and finite");
}

namespace {

struct FlattenState {
    glm::mat4 model{1.0f};
    std::optional<MaterialSlot> material;
    Technique* technique = nullptr;
    int rig = -1;
};

/// Walks a scene graph once and records what it draws. A `Container`'s children share state, so
/// a transform or material applies to the siblings after it; each child of a `Parallel`, and
/// each action of an `Apply`, starts from its parent's state.
class SceneFlattener {
public:
    SceneFlattener(DrawResolver& resolver, const AnimationSamples* animation)
        : resolver(resolver), animation(animation) {}

    FlatDrawList run(SceneNode* root) {
        FlattenState state;
        enter(root, state);
        // Draws of a technique keep their scene order. One subpass holds them all, so Vulkan's
        // primitive order already orders depth tests and blending between them, without barriers.
        std::ranges::stable_sort(list.items, {}, &DrawItem::technique);
        return std::move(list);
    }

    void visit(SceneNode*, FlattenState&) {}

    void visit(Container* container, FlattenState& state) {
        FlattenState scope(state);
        for (auto* child : container->children)
            enter(child, scope);
    }

    void visit(Parallel* container, FlattenState& state) {
        for (auto* child : container->children) {
            FlattenState scope(state);
            enter(child, scope);
        }
    }

    void visit(Apply* container, FlattenState& state) {
        if (container->size() == 0)
            return;
        FlattenState applied(state);
        if (container->skin() || container->morph())
            applied.rig = resolver.rig(container);
        for (auto* child : container->state())
            enter(child, applied);
        for (auto* child : container->actions()) {
            FlattenState scope(applied);
            enter(child, scope);
        }
    }

    void visit(Transform* transform, FlattenState& state) {
        if (animation) {
            if (const auto found = animation->find(transform); found != animation->end()) {
                state.model *= found->second.matrix;
                return;
            }
        }
        state.model *= transform->get<glm::mat4>();
    }

    void visit(Material* material, FlattenState& state) {
        state.material = resolver.material(material);
        state.technique = material->technique();
    }

    void visit(Mesh* mesh, FlattenState& state) {
        FlattenState local(state);
        if (!local.material && mesh->fallbackMaterial())
            enter(mesh->fallbackMaterial(), local);
        const auto slot = local.material ? *local.material : resolver.defaultMaterial();
        const auto index = resolver.mesh(mesh, local.technique, local.rig);
        list.items.push_back({state.model, slot.technique, slot.index, index});
    }

    void visit(Horizon* horizon, FlattenState& state) {
        if (auto* material = horizon->material()) {
            const auto slot = resolver.material(material);
            list.items.push_back({state.model, slot.technique, slot.index, DrawItem::horizon});
        }
    }

    void visit(Light* light, FlattenState& state) {
        resolver.light(light, state.model);
    }

private:
    void enter(SceneNode* node, FlattenState& state) {
        if (seen.insert(node).second)
            list.dependencies.push_back(node);
        node->accept(*this, state);
    }

    DrawResolver& resolver;
    const AnimationSamples* animation;
    FlatDrawList list;
    std::unordered_set<const SceneNode*> seen;
};

[[noreturn]] void rebuildRequired(std::string_view reason) {
    throw std::logic_error("the scene changed in a way that needs a new render graph: " + std::string(reason));
}

/// Finds the resources made when the graph was created. Anything new needs a new graph.
class RefreshResolver final : public DrawResolver {
public:
    RefreshResolver(const RenderResources& resources, const DrawableImpl& drawable)
        : resources(resources), drawable(drawable) {}

    MaterialSlot material(Material* material) override {
        const auto found = resources.materials.find(material);
        if (found == resources.materials.end())
            rebuildRequired("it draws a material it did not draw before");
        if (found->second.second != material->technique())
            rebuildRequired("a material's technique changed");
        return found->second.first;
    }

    MaterialSlot defaultMaterial() override {
        const auto found = resources.techniqueSlots.find(nullptr);
        if (found == resources.techniqueSlots.end())
            rebuildRequired("it draws a mesh without a material, which needs the default technique");
        return {found->second, 0};
    }

    int rig(Apply* scope) override {
        auto& visits = rigVisits[scope];
        for (size_t i = 0, n = 0; i < drawable.rigs.size(); ++i) {
            const auto& use = drawable.rigs[i];
            if (use.scope != scope || n++ < visits)
                continue;
            if (use.skin != scope->skin().get() || use.morph != scope->morph().get())
                rebuildRequired("a scope's skin or morph targets changed");
            ++visits;
            return int(use.rig);
        }
        rebuildRequired("it draws a skinned scope more often than before");
    }

    int32_t mesh(Mesh* mesh, Technique* technique, int rig) override {
        const auto found = resources.meshSlots.find({mesh, technique, rig});
        if (found == resources.meshSlots.end())
            rebuildRequired("it draws a mesh, or a mesh with a technique or skin, that it did not draw before");
        return found->second;
    }

    void light(Light* light, const glm::mat4& model) override {
        lights.emplace_back(light, model);
    }

    /// New models for the drawable's lights, which must be the lights it had.
    const std::vector<std::pair<const Light*, glm::mat4>>& lightModels() const {
        if (lights.size() != drawable.lightCount)
            rebuildRequired("lights were added or removed");
        for (size_t i = 0; i < lights.size(); ++i)
            if (resources.lights[drawable.firstLight + i].node != lights[i].first)
                rebuildRequired("lights were added or removed");
        return lights;
    }

private:
    const RenderResources& resources;
    const DrawableImpl& drawable;
    std::unordered_map<const Apply*, size_t> rigVisits;
    std::vector<std::pair<const Light*, glm::mat4>> lights;
};

} // namespace

FlatDrawList flattenScene(SceneNode* root, DrawResolver& resolver, const AnimationSamples* animation) {
    return SceneFlattener(resolver, animation).run(root);
}

void RenderResources::sync(DrawableImpl& drawable) {
    if (!sceneRevision || !sceneRevision->alive || sceneRevision->value == drawable.revision)
        return;
    const auto current = sceneRevision->value;
    const auto seen = drawable.revision;
    if (std::ranges::any_of(drawable.dependencies, [seen](const SceneNode* node) { return node->revision() > seen; }))
        refresh(drawable);
    drawable.revision = current;
}

void RenderResources::refresh(DrawableImpl& drawable) {
    RefreshResolver resolver(*this, drawable);
    auto list = flattenScene(drawable.root, resolver, drawable.animation.get());
    const auto& models = resolver.lightModels();
    drawable.items = std::move(list.items);
    drawable.dependencies = std::move(list.dependencies);
    for (size_t i = 0; i < models.size(); ++i)
        lights[drawable.firstLight + i].model = models[i].second;
    if (!models.empty())
        std::ranges::fill(lightFrameTimes, std::nullopt);
}

/// What the draw context has bound, so consecutive draws skip rebinding it.
struct RenderResources::DrawState {
    BuiltinPushConstants constants{.model = glm::mat4(1.0f), .modelInv = glm::mat4(1.0f), .materialIndex = 0};
    std::optional<uint32_t> technique;
    std::optional<PrimitiveTopology> topology;
    std::optional<int32_t> boundMesh;
};

void RenderResources::drawMotion(DrawContext& frame, const DrawItem& item, const glm::mat4& previousFromWorld) {
    DrawState state;
    drawItem(&frame, state, item, item.model, &previousFromWorld);
}

void RenderResources::drawItem(DrawContext* dc, DrawState& state, const DrawItem& item, const glm::mat4& model,
                               const glm::mat4* previousFromWorld) {
    const auto bufset = dc->frameSlot();
    if (state.technique != item.technique) {
        const auto& config = techniques[item.technique];
        dc->pipeline(previousFromWorld ? config.motion : config.pipeline);
        dc->descriptorSet(0, baseDescriptorSet);
        dc->descriptorSet(1, config.descriptorSet);
        if (!previousFromWorld && shadowMatrices) dc->descriptorSet(2, shadowMatrices);
        state.technique = item.technique;
        state.topology.reset();  // binding a pipeline restores its own topology
        state.boundMesh.reset();
    }
    state.constants.model = model;
    if (previousFromWorld) state.constants.modelInv = *previousFromWorld;
    state.constants.materialIndex = item.materialIndex;
    dc->pushConstants(state.constants);
    if (item.mesh == DrawItem::horizon) {
        dc->drawVertices(3);
        return;
    }
    const auto& mesh = meshes[item.mesh];
    if (state.topology != mesh.topology) {
        dc->primitiveTopology(mesh.topology);
        state.topology = mesh.topology;
    }
    if (state.boundMesh != item.mesh) {
        vertexRegions.resize(mesh.vertexBuffers.size());
        for (size_t i = 0; i < vertexRegions.size(); ++i)
            vertexRegions[i] = region(mesh.vertexBuffers[i], bufset);
        if (!vertexRegions.empty())
            dc->vertexBuffers(0, vertexRegions.data(), vertexRegions.size());
        dc->indexBuffer(region(mesh.indexBuffer, bufset), mesh.indexDType);
        state.boundMesh = item.mesh;
    }
    dc->drawIndices(mesh.indexCount);
}

void RenderResources::deferDraw(IDrawContext& context, float depth, DrawItem item) {
    const auto& config = techniques[item.technique];
    context.retain(static_cast<IVulkanPipeline&>(*config.pipeline));
    context.retain(static_cast<IDescriptorSet&>(*baseDescriptorSet));
    context.retain(static_cast<IDescriptorSet&>(*config.descriptorSet));
    if (item.mesh != DrawItem::horizon) {
        const auto& mesh = meshes[item.mesh];
        const auto slot = context.frameSlot();
        for (const auto& ref : mesh.vertexBuffers) {
            if (auto* buffer = static_cast<IBuffer*>(region(ref, slot).buffer)) {
                if (!buffer->usage().has(BufferUsageFlag::Vertices))
                    throw std::invalid_argument("buffer was not allocated for vertex input");
                context.retain(*buffer);
            }
        }
        context.retain(static_cast<IBuffer&>(*region(mesh.indexBuffer, slot).buffer));
    }
    context.deferDraw(*outputPass.translucent, depth, [resources = shared_from_this(), item](DrawContext& frame) {
        DrawState state;
        resources->drawItem(&frame, state, item, item.model);
    });
}

void RenderResources::draw(DrawContext* dc, const DrawableImpl& drawable, const glm::mat4& root) {
    DrawState state;
    if (!sensorChannels.empty()) {
        if (drawable.objectId <= 0)
            throw std::invalid_argument("sensor object IDs must be positive");
        state.constants.objectId = drawable.objectId;
    }
    if (motionPass) trackMotion(drawable, root);
    auto* context = dynamic_cast<IDrawContext*>(dc);
    const auto batch = shadowBatch.lock();
    std::vector<std::pair<float, DrawItem>> immediate;
    for (const auto& item : drawable.items) {
        if (!sensorChannels.empty() && (item.mesh == DrawItem::horizon || techniques[item.technique].blended))
            continue;
        const auto model = root * item.model;
        const DrawItem placed{model, item.technique, item.materialIndex, item.mesh};
        if (batch && item.mesh != DrawItem::horizon)
            batch->draws.push_back(placed);
        if (!techniques[item.technique].blended) {
            drawItem(dc, state, item, model);
            continue;
        }
        // A horizon is behind every mesh. Meshes sort by the camera depth of their bounds' centers.
        float depth = std::numeric_limits<float>::infinity();
        if (item.mesh != DrawItem::horizon) {
            const auto center = glm::vec4(meshes[item.mesh].center, 1.0f);
            depth = -(uniforms.view * (model * center)).z;
            if (std::isnan(depth))
                depth = -std::numeric_limits<float>::infinity();
        }
        if (context)
            deferDraw(*context, depth, placed);
        else
            immediate.emplace_back(depth, placed);
    }
    // Custom draw contexts can still draw blended items immediately within each drawable.
    std::ranges::stable_sort(immediate, std::ranges::greater{}, &std::pair<float, DrawItem>::first);
    for (const auto& [depth, item] : immediate)
        drawItem(dc, state, item, item.model);
}

void DrawableImpl::draw(DrawContext* dc, const float transform[16]) {
    rr->sync(*this);
    if (items.empty() && !rr->sky)
        return;
    lastDraw = dc->timestamp();
    rr->startDraw(dc);
    rr->draw(dc, *this, glm::make_mat4(transform));
}

HOTFISH_PUBLIC RenderGraph::RenderGraph(std::unique_ptr<impl>&& pImpl)
    : pImpl(std::move(pImpl)) {}

HOTFISH_PUBLIC RenderGraph::~RenderGraph() {}

HOTFISH_PUBLIC Drawable* RenderGraph::drawable(drawable_id id) {
    return pImpl->resources->drawables[id];
}

HOTFISH_PUBLIC Animation* RenderGraph::animation(animation_id id) {
    return pImpl->resources->animations[id];
}

Rig* RenderGraph::rig(drawable_id id, size_t index) {
    auto& resources = *pImpl->resources;
    for (const auto& use : resources.drawableStore.at(id)->rigs)
        if (use.skin && index-- == 0) return resources.rigStore.at(use.rig).get();
    throw std::out_of_range("drawable has no rig at this index");
}

size_t RenderGraph::rigCount(drawable_id id) const {
    return std::ranges::count_if(pImpl->resources->drawableStore.at(id)->rigs, &RigUse::skin);
}

Morph* RenderGraph::morph(drawable_id id, size_t index) {
    auto& resources = *pImpl->resources;
    for (const auto& use : resources.drawableStore.at(id)->rigs)
        if (use.morph && index-- == 0) return dynamic_cast<Morph*>(resources.rigStore.at(use.rig).get());
    throw std::out_of_range("drawable has no morph at this index");
}

size_t RenderGraph::morphCount(drawable_id id) const {
    return std::ranges::count_if(pImpl->resources->drawableStore.at(id)->rigs, &RigUse::morph);
}

HOTFISH_PUBLIC Window* RenderGraph::window() const {
    return resourceGroup().window();
}

Device* RenderGraph::ownerDevice() const {
    return resourceGroup().ownerDevice();
}

ResourceGroup& RenderGraph::resourceGroup() const {
    return *pImpl->resources->rg;
}

Subpass& RenderGraph::lastSceneSubpass() const {
    const auto& output = pImpl->resources->outputPass;
    auto* subpass = output.view ? output.view : output.translucent ? output.translucent : output.subpass;
    if (!subpass)
        throw std::invalid_argument("the render graph has no scene subpass");
    return *subpass;
}

const ViewSettings& RenderGraph::viewSettings() const {
    return pImpl->resources->view.settings;
}

ShadowMode RenderGraph::shadowMode() const {
    return pImpl->resources->shadowMode;
}

ShadowSettings RenderGraph::shadowSettings() const { return pImpl->resources->shadowSettings; }

void RenderGraph::setShadowSettings(ShadowSettings settings) {
    pImpl->resources->setShadowSettings(settings);
    resetHistory();
}

void checkEnvironment(EnvironmentSettings settings) {
    if (!std::isfinite(settings.rotation) || !std::isfinite(settings.intensity) || settings.intensity < 0)
        throw std::invalid_argument("expected finite rotation and nonnegative finite environment intensity");
}

EnvironmentSettings RenderGraph::environmentSettings() const { return pImpl->resources->environmentSettings; }

void RenderGraph::setEnvironmentSettings(EnvironmentSettings settings) {
    checkEnvironment(settings);
    pImpl->resources->environmentSettings = settings;
    resetHistory();
}

void RenderGraph::resetHistory() { pImpl->resources->resetHistory(); }

int RenderGraph::sampleCount() const { return pImpl->resources->outputPass.renderPass->sampleCount(); }

void RenderGraph::setViewSettings(const ViewSettings& settings) {
    _checkViewSettings(settings);
    auto& current = pImpl->resources->view.settings;
    using enum ViewSettings::Transform;
    if ((settings.transform == none) != (current.transform == none))
        throw std::logic_error(current.transform == none
            ? "the render graph was created without a view transform: set the scene's view transform first"
            : "the render graph was created with a view transform, which can change but not to none");
    current = settings;
}

void RenderGraph::setProjection(const CameraProjection* lens) {
    if (lens) {
        auto positive = [](float x) { return std::isfinite(x) && x > 0; };
        if ((lens->zfar && !positive(*lens->zfar - lens->znear)) ||
            (lens->orthographic ? (!lens->zfar || lens->znear < 0 || !positive(lens->xmag) || !positive(lens->ymag))
                                : (!positive(lens->znear) || !positive(lens->yfov) || lens->yfov >= 3.14159265f ||
                                   !positive(lens->aspectRatio.value_or(1.f)))))
            throw std::invalid_argument("invalid camera projection");
    }
    pImpl->resources->lens = lens ? std::optional(*lens) : std::nullopt;
    pImpl->resources->lastTargetSize = {};
}

void RenderGraph::prepareProjection(DrawContext& frame, std::array<float, 2> offset) {
    if (frame.ownerDevice() != ownerDevice())
        throw std::invalid_argument("draw context belongs to another device");
    if (!frame.isActive())
        throw std::logic_error("preparing a projection requires an active frame");
    if (!std::isfinite(offset[0]) || !std::isfinite(offset[1]))
        throw std::invalid_argument("projection offset must be finite");
    pImpl->resources->updateProjection(frame, offset);
}

HOTFISH_PUBLIC void RenderGraph::worldRay(WindowCoordinate coord,
                                          float result[2][3]) {
    const auto& resources = *pImpl->resources;
    auto* window = resources.rg->window();
    const auto ws = window ? window->windowSize() : resources.lastTargetSize;
    if (ws.width <= 0 || ws.height <= 0)
        throw std::logic_error("world ray requires a drawable viewport");
    glm::vec4 ndc =
        glm::vec4(glm::clamp<float>(coord.x / ws.width * 2 - 1, -1, 1),
                  glm::clamp<float>(2 * coord.y / ws.height - 1, -1, 1), 0, 1);
    glm::vec4 pixel_w = pImpl->resources->uniforms.viewInv *
                        (pImpl->resources->uniforms.projInv * ndc);
    pixel_w /= pixel_w.w;
    glm::vec4 ndc_far = glm::vec4(ndc.x, ndc.y, .5f, 1);
    glm::vec4 far_w = pImpl->resources->uniforms.viewInv *
                      (pImpl->resources->uniforms.projInv * ndc_far);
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
        pImpl->resources->uniforms.proj * (pImpl->resources->uniforms.view * xyz);
    xyz /= xyz.w;
    const auto& resources = *pImpl->resources;
    auto* window = resources.rg->window();
    const auto ws = window ? window->windowSize() : resources.lastTargetSize;
    if (ws.width <= 0 || ws.height <= 0)
        throw std::logic_error("screen coordinate requires a drawable viewport");
    return WindowCoordinate{.x = (xyz.x + 1) / 2 * ws.width,
                            .y = (xyz.y + 1) / 2 * ws.height};
}

HOTFISH_PUBLIC float RenderGraph::elapsedSeconds(DrawContext* dc) {
    if (!dc || dc->ownerDevice() != pImpl->resources->rg->ownerDevice())
        throw std::invalid_argument("draw context belongs to another device");
    using float_seconds = std::chrono::duration<float>;
    float_seconds dt = dc->timestamp() - pImpl->t0;
    return dt.count();
}

HOTFISH_PUBLIC void RenderGraph::slerpCamera(float cpos[3], float fp[3],
                                             float up[3],
                                             float transitionTime) {
    if (!std::isfinite(transitionTime))
        throw std::invalid_argument("camera transition duration must be finite");
    auto& resources = *pImpl->resources;
    const auto eye = glm::make_vec3(cpos);
    const auto view = glm::lookAt(eye, glm::make_vec3(fp), glm::make_vec3(up));
    if (transitionTime <= 0) {
        resources.setView(view);
        return;
    }

    // Retarget from the last frame's pose, including a transition already in progress.
    resources.cameraTransition = CameraTransition{
        .start = Clock::now(),
        .seconds = transitionTime,
        .fromPosition = glm::vec3(resources.uniforms.viewInv[3]),
        .toPosition = eye,
        .fromRotation = glm::normalize(glm::quat_cast(resources.uniforms.view)),
        .toRotation = glm::normalize(glm::quat_cast(view)),
        .targetView = view,
    };
}

HOTFISH_PUBLIC void RenderGraph::setCamera(float m[4][4]) {
    pImpl->resources->setView(glm::make_mat4(&m[0][0]));
}

HOTFISH_PUBLIC void RenderGraph::PVptrs(float*& view, float*& viewInv,
                                        float*& proj, float*& projInv) const {
    view = glm::value_ptr(pImpl->resources->uniforms.view);
    viewInv = glm::value_ptr(pImpl->resources->uniforms.viewInv);
    proj = glm::value_ptr(pImpl->resources->uniforms.proj);
    projInv = glm::value_ptr(pImpl->resources->uniforms.projInv);
}
