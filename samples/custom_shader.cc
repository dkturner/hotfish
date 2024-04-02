#include <ctime>
#include <hotfish/hotfish.hpp>
#include <iostream>
#include <random>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) out vec3 eyeRay;
layout(location = 1) out vec3 eyeLoc;

vec2 positions[4] = vec2[](
    vec2(-1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0),
    vec2( 1.0, -1.0)
);

void main() {
    vec2 screenPos = positions[gl_VertexIndex];
    gl_Position = vec4(screenPos, 0.0, 1.0);
    screenPos = screenPos / 2;
    float z = -sqrt(1 - dot(screenPos, screenPos));
    eyeRay = vec3(screenPos, z);
    eyeLoc = vec3(0, 0, 100);
}
)SHADER";

const char* fragmentShader = R"SHADER(
#version 450

struct WaveData {
    vec3 pos;
    int n;
    float E;
    float hue;
    float T0;
    float T1;
    vec4 dir;
};

layout(binding = 0) uniform Uniforms {
    WaveData waves[100];
    float time;
} ubo;

layout(location = 0) in vec3 eyeRay;
layout(location = 1) in vec3 eyePos;
layout(location = 0) out vec4 outColor;

vec3 oklab_to_linear_rgb(float L, float a, float b) {
    float l_ = L + 0.3963377774 * a + 0.2158037573 * b;
    float m_ = L - 0.1055613458 * a - 0.0638541728 * b;
    float s_ = L - 0.0894841775 * a - 1.2914855480 * b;

    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;

    return vec3(
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );
}

void main() {
    const float R = 40;
    float a = dot(eyeRay, eyeRay);
    float b = 2*dot(eyePos, eyeRay);
    float c = dot(eyePos, eyePos) - R*R;
    float D = b*b - 4*a*c;
    float mask = step(0, D);
    float s = (-b-sqrt(abs(D))) / (2*a);
    vec3 X = s*eyeRay + eyePos;
    vec3 rgb = vec3(0);
    for (int i = 0; i < 50; ++ i) {
        float cos_t = clamp(dot(X, ubo.waves[i].pos) / R, 0, 1);
        float theta = acos(cos_t);
        float L = sqrt(ubo.waves[i].E) * (cos(ubo.waves[i].n * theta) + 1) / 10;
        float T0 = ubo.waves[i].T0;
        float T1 = ubo.waves[i].T1;
        float t = clamp((ubo.time - T0) / (T1 - T0), 0, 1);
        L = L * pow(t, 0.2) * pow(1 - t, 0.2) / 0.75786;
        float hue = ubo.waves[i].hue;
        vec3 waveContrib = oklab_to_linear_rgb(L, 0.8*L*cos(hue), 0.8*L*sin(hue));
        rgb = rgb + waveContrib;
    }
    outColor = vec4(mask * rgb + (1-mask)*vec3(pow(eyeRay.y+0.5, 3)), 1.0);
}
)SHADER";

struct WaveData {
    glm::vec3 pos;
    int32_t n;
    float E;
    float hue;
    float T0;
    float T1;
    glm::vec4 dir;
};

struct Uniforms {
    WaveData waves[100];
    float t;
} ubo;

std::mt19937 rng;

using normal_dist = typename std::normal_distribution<float>;
using uniform_dist = typename std::uniform_real_distribution<float>;
using uint_dist = typename std::uniform_int_distribution<int>;
constexpr float R = 40;

glm::vec3 randomDirection() {
    while (true) {
        auto U = uniform_dist(-1, 1);
        auto result = glm::vec3(U(rng), U(rng), U(rng));
        float nmsq = glm::dot(result, result);
        if (nmsq > 1) continue;
        result /= sqrt(nmsq);
        return result;
    }
}

void randomWave(float t0, WaveData& data) {
    data.pos = randomDirection();
    data.n = uint_dist(1, 5)(rng) * uint_dist(1, 5)(rng) * uint_dist(1, 5)(rng);
    while (true) {
        data.E = normal_dist(10, 1)(rng);
        if (data.E > 2)
            break;
    }
    data.E = data.E / data.n;
    data.T0 = t0;
    data.T1 = t0 + normal_dist(30, 5)(rng);
    data.hue = uniform_dist(-M_PI, M_PI)(rng);
    data.dir = glm::vec4(randomDirection(), normal_dist(0.5, 0.02)(rng));
}

void initWaves() {
    for (int i = 0; i < 100; ++ i)
        randomWave(normal_dist(-15, 8)(rng), ubo.waves[i]);
}

void updateWave(float t0, float t1, WaveData& wave) {
    float s = (t1 - t0) * wave.dir.w;
    auto rot = glm::rotate(glm::mat4(1), s, glm::vec3(wave.dir)) * glm::vec4(wave.pos, 1);
    wave.pos = glm::vec3(rot);
}

float updateWaves(float t0, float t1) {
    for (int i = 0; i < 100; ++ i) {
        if (ubo.waves[i].T1 < t1)
            randomWave(t1, ubo.waves[i]);
        else
            updateWave(t0, t1, ubo.waves[i]);
    }
    return ubo.t = t1;
}

int main() {
    initWaves();
    auto app = hotfish::Window::create(hotfish::defaultWindowStyle, "Spherical Waves", 1024, 1024);
    auto dsb = app->addDescriptorSet();
    dsb->addUniform<Uniforms>();
    auto ds = dsb->create();
    auto pb = app->addPipeline();
    pb->depthTest(false);
    pb->addDescriptorSet(ds);
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    hotfish::Pipeline* pipeline = pb->attach(app.get());

    hotfish::Timer timer;
    float lastT = timer.toSeconds();
    while (!app->shouldClose()) {
        app->pollEvents();
        hotfish::DrawScope d(app.get());
        d->pipeline(pipeline);
        d->descriptorSet(0, ds);
        lastT = updateWaves(lastT, timer.toSeconds());
        ds->setUniform(d, 0, ubo);
        d->primitiveTopology(hotfish::TRIANGLE_FAN);
        d->drawVertices(4);
    }
    std::cout << "\rExiting" << std::endl;
    return EXIT_SUCCESS;
}
