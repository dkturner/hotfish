// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/hotfish.hpp>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/ext/matrix_clip_space.hpp>

#include <charconv>

using namespace hotfish;

namespace {

constexpr auto vertexShader = R"glsl(
#version 450
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 0) out vec3 world;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec3 local;
layout(push_constant) uniform Draw {
    mat4 clipFromWorld;
    vec4 reflectedEye;
    vec4 object;
} draw;

void main() {
    world = position;
    worldNormal = normal;
    local = position;
    if (draw.object.x == 1.0) {
        float angle = draw.object.y;
        float c = cos(angle), s = sin(angle);
        float t = cos(0.38), u = sin(0.38);
        mat3 spin = mat3(c, s, 0, -s, c, 0, 0, 0, 1);
        mat3 tilt = mat3(1, 0, 0, 0, t, u, 0, -u, t);
        world = spin * tilt * position + vec3(0.5, 1.95, 1.36);
        worldNormal = spin * tilt * normal;
    }
    gl_Position = draw.clipFromWorld * vec4(world, 1);
}
)glsl";

constexpr auto sceneShader = R"glsl(
#version 450
layout(location = 0) in vec3 world;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 local;
layout(location = 0) out vec4 color;
layout(push_constant) uniform Draw {
    mat4 clipFromWorld;
    vec4 reflectedEye;
    vec4 object;
} draw;

void main() {
    vec3 paint;
    if (draw.object.x == 0.0) {
        vec2 tile = world.xy * 1.25;
        float alternate = mod(floor(tile.x) + floor(tile.y), 2.0);
        vec2 footprint = fwidth(tile);
        alternate = mix(alternate, 0.5, smoothstep(0.22, 0.68, max(footprint.x, footprint.y)));
        paint = mix(vec3(0.043, 0.064, 0.090), vec3(0.47, 0.54, 0.60), alternate);
        float shadow = exp(-2.7 * dot(world.xy - vec2(0.5, 1.95), world.xy - vec2(0.5, 1.95)));
        paint *= 1.0 - 0.48 * shadow;
    } else if (draw.object.x == 1.0) {
        paint = vec3(0.94, 0.31, 0.071);
        vec3 surface = abs(local) / 0.61;
        float edge = min(max(surface.x, surface.y), min(max(surface.y, surface.z), max(surface.z, surface.x)));
        paint = mix(paint, vec3(1.0, 0.64, 0.19), smoothstep(0.92, 0.99, edge) * 0.55);
    } else {
        paint = vec3(0.21, 0.25, 0.28);
    }
    float light = 0.28 + 0.72 * max(0.0, dot(normalize(worldNormal), normalize(vec3(-2, 4, 7))));
    color = vec4(paint * light, 1);
}
)glsl";

constexpr auto mirrorShader = R"glsl(
#version 450
layout(set = 0, binding = 0) uniform samplerCube reflection;
layout(location = 0) in vec3 world;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 local;
layout(location = 0) out vec4 color;
layout(push_constant) uniform Draw {
    mat4 clipFromWorld;
    vec4 reflectedEye;
    vec4 object;
} draw;

void main() {
    vec3 ray = world - draw.reflectedEye.xyz;
    vec3 reflected = texture(reflection, ray).rgb;
    color = vec4(reflected * vec3(0.82, 0.90, 0.94) + vec3(0.008, 0.013, 0.018), 1);
}
)glsl";

struct Vertex {
    glm::vec3 position, normal;
};

struct Draw {
    glm::mat4 clipFromWorld;
    glm::vec4 reflectedEye;
    glm::vec4 object;
};

struct Range {
    uint32_t first, count;
};

Range quad(std::vector<Vertex>& vertices, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d,
           glm::vec3 normal) {
    const auto first = static_cast<uint32_t>(vertices.size());
    for (auto p : {a, b, c, a, c, d})
        vertices.push_back({p, normal});
    return {first, 6};
}

Range cube(std::vector<Vertex>& vertices) {
    const auto first = static_cast<uint32_t>(vertices.size());
    constexpr float size = 0.61f;
    for (int axis = 0; axis < 3; ++axis) {
        glm::vec3 u(0), v(0);
        u[(axis + 1) % 3] = size;
        v[(axis + 2) % 3] = size;
        for (float sign : {-1.0f, 1.0f}) {
            glm::vec3 normal(0);
            normal[axis] = sign;
            const auto p = normal * size;
            quad(vertices, p - u - v, p + u - v, p + u + v, p - u + v, normal);
        }
    }
    return {first, 36};
}

Pipeline* makePipeline(ResourceGroup& owner, Subpass& subpass, std::string_view fragment,
                       DescriptorSet* texture = nullptr) {
    auto builder = owner.addPipeline();
    builder->vertexShader(vertexShader);
    builder->fragmentShader(fragment);
    builder->addVertexBinding(sizeof(Vertex), {{0, offsetof(Vertex, position), 3, DType::float32},
                                               {1, offsetof(Vertex, normal), 3, DType::float32}});
    builder->addPushConstants<Draw>();
    builder->backfaceCull(false);
    if (texture)
        builder->addDescriptorSet(texture);
    return builder->attach(&subpass);
}

struct FaceCamera {
    CubeFace face;
    glm::vec3 direction, up;
};

const std::array cameras{
    FaceCamera{CubeFace::positiveX, {1, 0, 0}, {0, -1, 0}},
    FaceCamera{CubeFace::negativeX, {-1, 0, 0}, {0, -1, 0}},
    FaceCamera{CubeFace::positiveY, {0, 1, 0}, {0, 0, 1}},
    FaceCamera{CubeFace::negativeY, {0, -1, 0}, {0, 0, -1}},
    FaceCamera{CubeFace::positiveZ, {0, 0, 1}, {0, -1, 0}},
    FaceCamera{CubeFace::negativeZ, {0, 0, -1}, {0, -1, 0}},
};

} // namespace

int main(int argc, char** argv) {
    int frames = 0;
    if (argc == 3 && std::string_view(argv[1]) == "--frames") {
        const std::string_view count(argv[2]);
        const auto result = std::from_chars(count.data(), count.data() + count.size(), frames);
        if (result.ec != std::errc{} || result.ptr != count.data() + count.size() || frames <= 0)
            throw std::invalid_argument("expected a positive frame count");
    } else if (argc != 1) {
        throw std::invalid_argument("usage: cubemap_mirror [--frames count]");
    }

    auto window = Window::create(validationEnabled, "Hotfish | Cubemap mirror", 960, 600);
    auto* reflection = window->allocateImage(2048, 2048, ImageFormat::RGBA32, true);
    auto* capture = window->addRenderPass(reflection);
    auto* captureSubpass = capture->addSubpass();
    auto* display = window->addRenderPass();
    auto* displaySubpass = display->addSubpass();
    const std::array clear{0.030f, 0.048f, 0.072f, 1.0f};
    captureSubpass->clearColor(clear);
    displaySubpass->clearColor(clear);

    auto descriptors = window->addDescriptorSet();
    descriptors->addTexture(reflection);
    auto* mirrorTexture = descriptors->create();
    auto* capturePipeline = makePipeline(*window, *captureSubpass, sceneShader);
    auto* scenePipeline = makePipeline(*window, *displaySubpass, sceneShader);
    auto* mirrorPipeline = makePipeline(*window, *displaySubpass, mirrorShader, mirrorTexture);

    std::vector<Vertex> vertices;
    const auto floor = quad(vertices, {-10, 0, 0}, {10, 0, 0}, {10, 15, 0}, {-10, 15, 0}, {0, 0, 1});
    const auto box = cube(vertices);
    const auto trim = quad(vertices, {-2.6f, -0.03f, 0.06f}, {2.05f, -0.03f, 0.06f},
                           {2.05f, -0.03f, 3.06f}, {-2.6f, -0.03f, 3.06f}, {0, 1, 0});
    const auto glass = quad(vertices, {-2.51f, 0, 0.15f}, {1.96f, 0, 0.15f},
                            {1.96f, 0, 2.97f}, {-2.51f, 0, 2.97f}, {0, 1, 0});
    auto* geometry = window->allocateBuffer(vertices.size() * sizeof(Vertex),
                                            BufferUsageFlag::Vertices | BufferUsageFlag::Writable);
    geometry->setData(vertices.begin(), vertices.end());

    const glm::vec3 eye(3.7f, 7.7f, 3.15f);
    const glm::vec3 reflectedEye(eye.x, -eye.y, eye.z);
    // Positive viewport height maps the capture's camera up to increasing cubemap t.
    const auto cubeProjection = glm::perspectiveRH_ZO(glm::radians(90.0f), 1.0f, 0.05f, 40.0f);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; !window->shouldClose() && (frames == 0 || i < frames); ++i) {
        window->pollEvents();
        DrawScope frame(window.get());
        const float seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
        Draw draw{glm::mat4(1), glm::vec4(reflectedEye, 1), {0, 0.6f + seconds * 1.15f, 0, 0}};
        auto render = [&](Range range, float object) {
            draw.object.x = object;
            frame->pushConstants(draw);
            frame->drawVertices(range.count, 1, range.first);
        };
        for (const auto& camera : cameras) {
            frame->renderPass(capture, camera.face);
            frame->pipeline(capturePipeline);
            frame->vertexBuffer(geometry);
            draw.clipFromWorld = cubeProjection * glm::lookAtRH(reflectedEye, reflectedEye + camera.direction, camera.up);
            render(floor, 0);
            render(box, 1);
        }

        const auto [width, height] = frame->framebufferSize();
        auto projection = glm::perspectiveRH_ZO(glm::radians(46.0f), float(width) / height, 0.05f, 40.0f);
        projection[1][1] *= -1;
        draw.clipFromWorld = projection * glm::lookAtRH(eye, glm::vec3(-0.25f, 0.7f, 1.3f), glm::vec3(0, 0, 1));
        frame->pipeline(scenePipeline);
        frame->vertexBuffer(geometry);
        render(floor, 0);
        render(trim, 2);
        render(box, 1);
        frame->pipeline(mirrorPipeline);
        frame->descriptorSet(0, mirrorTexture);
        render(glass, 2);
    }
    window->waitIdle();
}
