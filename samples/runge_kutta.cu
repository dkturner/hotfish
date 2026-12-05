// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <ctime>
#include <hotfish/hotfish.hpp>
#include <hotfish/buffers.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>
#include <hotfish/physics.hpp>
#include <iostream>
#include <random>
#include <chrono>
#include <thread>

#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

using hotfish::physics::variance;
using hotfish::physics::safeDivide;
using namespace hotfish::shader;

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) in vec4 inPosition;
layout(location = 0) out vec3 fragColor;
layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
} ubo;


void main() {
    gl_Position = ubo.proj * ubo.view * ubo.model * vec4(inPosition.xyz, 1);
    gl_PointSize = 10.0 * abs(inPosition.w);
    float d = (inPosition.y + 20) / 60;
    float r = length(inPosition.xyz) / 30;
    if (r > 1)
        fragColor = vec3(1, 1, 1);
    else if (inPosition.w > 0)
        fragColor = vec3(1, d / 2, d / 2) * sqrt(1 - d);
    else
        fragColor = vec3(d / 2, d / 2, 1) * sqrt(1 - d);
}
)SHADER";

const char* fragmentShader = R"SHADER(
#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 0) out vec4 outColor;

void main() {
    const float radius = 0.5;
    float d = length(gl_PointCoord - vec2(0.5));
    if (d > radius)
        discard;
    else
        outColor = vec4((0.5 - d) * fragColor, 1.0);
}
)SHADER";

const char* spinner = "-\\|/-\\|/";
int framecount = 0;
time_t lasttime = 0;

void printFramecount() {
    ++framecount;
    time_t nowtime = std::time(nullptr);
    if (nowtime != lasttime) {
        lasttime = nowtime;
        std::cout << "\r" << (spinner[nowtime & 7]) << " " << framecount
                  << std::flush;
        framecount = 0;
    }
}

constexpr int numberOfParticles = 1000; //5000;
static std::mt19937 rng;

struct Vertex {
    float x, y, z, w;
} *cudaVertex;

#define CPUGPU __device__ __host__

struct ParticleDerivative {
    float dx, dy, dz;
    float dpx, dpy, dpz;
    CPUGPU ParticleDerivative operator *(float dt) const {
        return ParticleDerivative {
            .dx = dt*dx, .dy=dt*dy, .dz=dt*dz,
            .dpx = dt*dpx, .dpy=dt*dpy, .dpz=dt*dpz
        };
    }
    CPUGPU ParticleDerivative operator +(const ParticleDerivative& rhs) const {
        return ParticleDerivative {
            .dx = dx + rhs.dx, .dy = dy + rhs.dy, .dz = dz + rhs.dz,
            .dpx = dpx + rhs.dpx, .dpy = dpy + rhs.dpy, .dpz = dpz + rhs.dpz
        };
    }
};

struct ParticleState {
    float x, y, z;
    float px, py, pz;
    float mass, charge;

    CPUGPU ParticleDerivative derivative() const {
        return ParticleDerivative { .dx = px/mass, .dy = py/mass, .dz = pz/mass};
    }

    CPUGPU ParticleState operator +(const ParticleDerivative& d) const {
        return ParticleState {
            .x = x + d.dx, .y = y + d.dy, .z = z + d.dz,
            .px = px + d.dpx, .py = py + d.dpy, .pz = pz + d.dpz,
            .mass = mass, .charge = charge
        };
    }

    static ParticleState random() {
        std::normal_distribution N(0.0f, 1.0f);
        std::uniform_real_distribution U(-1.0f, 1.0f);
        ParticleState p;
        do {
            p.x = 30*U(rng); 
            p.y = 30*U(rng);
            p.z = 30*U(rng);
        } while (p.x*p.x + p.y*p.y + p.z*p.z >= 400);
        p.px = 8 * N(rng);
        p.py = 8 * N(rng);
        p.pz = 8 * N(rng);
        do { p.mass = exp(N(rng)/5); } while (p.mass < 0.3f);
        p.charge = (U(rng) < 0) ? -1 : 1;
        return std::move(p);
    }
};

CPUGPU auto objectVariance(const ParticleState& a, const ParticleState& b) {
    return variance(
        a.x - b.x, a.y - b.y, a.z - b.z,
        a.px - b.px, a.py - b.py, a.pz - b.pz
    );
}

struct SharedState {
    Vertex* targetBuffer;
    float absForceFactor;
    float signedForceFactor;
};

struct ParticleInteraction {
    SharedState* state;

    ParticleInteraction(SharedState* state): state(state) { }

    CPUGPU ParticleDerivative operator ()(const ParticleState& a, const ParticleState& b) {
        float dx = a.x - b.x,  dy = a.y - b.y,  dz = a.z - b.z;
        float rsq = dx*dx + dy*dy + dz*dz;
        float F = safeDivide(a.charge * b.charge, rsq);
        F = state->absForceFactor * abs(F) + state->signedForceFactor * F;
        return ParticleDerivative {
            .dx = 0, .dy = 0, .dz = 0,
            .dpx = F * dx, .dpy = F * dy, .dpz = F * dz
        };
    }
};

struct ReflectOffSphere {
    const float R = 30.00f;
    const float Rsq = R*R;

    CPUGPU void operator ()(ParticleState& p) {
        float dsq = p.x*p.x + p.y*p.y + p.z*p.z;
        if (dsq > Rsq) {
            float a = p.px*p.px + p.py*p.py + p.pz*p.pz;
            float b = -2*(p.x*p.px + p.y*p.py + p.z*p.pz);
            float c = dsq - Rsq;
            float d = sqrt(fmaxf(0, b*b - 4*a*c));
            float s = (b < 0) ? (-b - d)/(2*a) : (-b + d)/(2*a);
            float x = (p.x - s*p.px)/R;
            float y = (p.y - s*p.py)/R;
            float z = (p.z - s*p.pz)/R;
            float dot2 = 2 * (x*p.px + y*p.py + z*p.pz);
            p.px = 0.99 * (p.px - dot2 * x);
            p.py = 0.99 * (p.py - dot2 * y);
            p.pz = 0.99 * (p.pz - dot2 * z);
            p.x = R*x + s*p.px;
            p.y = R*y + s*p.py;
            p.z = R*z + s*p.pz;
        }
    }
};

struct CopyTo {
    SharedState* sharedState;
    int objectIndex;

    CopyTo(SharedState* sharedState): sharedState(sharedState) {}

    CPUGPU void operator ()(const ParticleState& state) {
        sharedState->targetBuffer[objectIndex] = Vertex {
            .x = state.x, .y = state.y, .z = state.z,
            .w = state.mass * state.charge
        };
    }
};

std::atomic<bool> timeToQuit = false;
SharedState *physicsState;

void updateState(hotfish::CudaDevice* cuda, hotfish::TimedBuffer<>& vertexBuf) {
    SharedState *cs;
    cudaHostAlloc(&physicsState, sizeof(SharedState), cudaHostAllocMapped);
    physicsState->signedForceFactor = 50.0f;
    physicsState->absForceFactor = 0.0f;
    cudaHostGetDevicePointer(&cs, physicsState, 0);
    auto engine = hotfish::physics::CudaPhysicsEngine();
    engine.addInteraction(ParticleInteraction(cs));
    engine.addPostprocess(ReflectOffSphere());
    engine.addPostprocess(CopyTo(cs));
    for (int i = 0; i < numberOfParticles; ++ i)
        engine.addObject(ParticleState::random());
    char* mappedVertexBuf = (char*)cuda->mapBuffer(vertexBuf);

    float dt = 1.0f / 60;
    const float maxAhead = 3*dt;
    float lastFrameTime = 0;
    while (!timeToQuit) {
        auto region = vertexBuf.beginWrite();
        float now = vertexBuf.timer().toSeconds();
        float sleepSeconds = (lastFrameTime - now + dt) - maxAhead;
        if (sleepSeconds > 0) {
            std::this_thread::sleep_for(
                std::chrono::milliseconds((int)(sleepSeconds*1000))
            );
            now = vertexBuf.timer().toSeconds();
        }
        physicsState->targetBuffer = (Vertex*)(mappedVertexBuf + region.offset);
        cuda->queueWait(region.semaphore, region.value);
        engine.step(dt);
        cuda->queueSignal(region.semaphore, ++region.value);
        cudaDeviceSynchronize();
        lastFrameTime = lastFrameTime + dt;
        region.timestamp = vertexBuf.timer().fromSeconds(lastFrameTime);
        vertexBuf.endWrite(region);
    }
}

struct Uniforms {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

int main() {
    hotfish::Diagnostics::enable(std::cerr);
    auto app = hotfish::Window::create(hotfish::validationEnabled);
    auto cuda = app->cudaDevice();
    if (!cuda->valid()) {
        std::cout << "No supported CUDA device" << std::endl;
        return 0;
    }
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    auto vertexBuf = hotfish::TimedBuffer(app.get(), hotfish::Timer(), sizeof(Vertex) * numberOfParticles);
    cudaVertex = (Vertex*)cuda->mapBuffer(vertexBuf);

    auto renderPass = app->addRenderPass();
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    auto ds = db->create();
    auto pb = app->addPipeline();
    pb->addDescriptorSet(ds);
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    pb->topology(hotfish::PrimitiveTopology::POINT_LIST);
    pb->addVertexBinding(0, hotfish::DType::float32, {4});
    hotfish::Pipeline* pipeline = pb->attach(renderPass);

    Uniforms view {
        .model = glm::mat4(1.0f),
        .view = glm::lookAt(
            glm::vec3(0.0f, -100.0f, 30.0f),
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 1.0f)),
    };

    glm::mat4 simRotation = glm::mat4(1.0f);

    auto scene = std::make_unique<hotfish::scene::Scene>();
    auto horz = scene->add<hotfish::scene::Horizon>(
                    scene->add<hotfish::scene::Material>(scene->builtinTechnique("skybox"))
                        ->setParam("groundZ", -30.0f));
        // def<float>("floorAltitude") = -30,
        // def<float>("scale") = 10
    auto handGraph = scene->loadglTF("hand.gltf");
    auto ballGraph = scene->loadglTF("ball.gltf");
    auto modeGraph = scene->loadglTF("rkmodes.gltf");
    ballGraph = scene->add<hotfish::scene::Apply>()
        ->set<hotfish::scene::Transform>(glm::scale(glm::mat4(1), glm::vec3(31.8)))
        ->then(ballGraph);
    auto [renderer, bg, hand, ball, mode] = scene->createDrawables(app.get(), renderPass, horz, handGraph, ballGraph, modeGraph);
    renderer->camera(glm::vec3(0,-100,30), glm::vec3(0,0,0), glm::vec3(0,0,1));

    auto worker = std::thread(updateState, cuda, std::ref(vertexBuf));

    auto modePos = glm::vec3(7.5,-80,30);
    auto modeXf = glm::rotate(glm::translate(glm::mat4(1), modePos), -0.17f, glm::vec3(0, 0, 1));
    int modeSetting = 0;
    hotfish::scene::Arcball<hotfish::scene::Sphere> arcball(renderer.get(), 0, 0, 0, 40);
    hotfish::scene::Arcball<hotfish::scene::Sphere> modeball(renderer.get(), modePos.x, modePos.y, modePos.z, sqrt(3.0f));
    app->cursorMode(hotfish::hiddenCursor);

    while (!app->shouldClose()) {
        app->pollEvents();

        glm::mat4 dragRotation = glm::mat4(1);
        glm::mat4 modeDragRotation = glm::mat4(1);
        if (arcball.dragInProgress())
            dragRotation = arcball.dragMatrix<glm::mat4>();
        if (arcball.dragCompleted()) {
            simRotation = dragRotation * simRotation;
            dragRotation = glm::mat4(1);
        }
        auto cursorTransform = arcball.cursorOrientation<glm::mat4>();
        if (modeball.cursorIsHovering())
            cursorTransform = modeball.cursorOrientation<glm::mat4>();
        if (modeball.dragInProgress()) {
            cursorTransform = modeball.cursorOrientation<glm::mat4>();
            auto rot = modeball.dragMatrix<glm::mat4>();
            auto x = rot * glm::vec4(0,-1,0,1);
            auto a = std::atan2(x.x, -x.y);
            modeDragRotation = glm::rotate(glm::mat4(1), a, glm::vec3(0, 0, 1));
        }
        if (modeball.dragCompleted()) {
            auto x = modeDragRotation * glm::vec4(0,-1,0,1);
            auto a = (int)std::round(std::atan2(x.x, -x.y) / (M_PI/2));
            modeSetting = (modeSetting + a) & 3;
            modeXf = glm::rotate(
                glm::translate(glm::mat4(1), modePos),
                float(-0.17 + modeSetting * M_PI/2), glm::vec3(0, 0, 1));
            switch (modeSetting) {
                case 0: physicsState->signedForceFactor = 50; physicsState->absForceFactor = 0; break;
                case 1: physicsState->signedForceFactor = 0; physicsState->absForceFactor = 0; break;
                case 2: physicsState->signedForceFactor = 0; physicsState->absForceFactor = 1; break;
                case 3: physicsState->signedForceFactor = 0; physicsState->absForceFactor = -1; break;
            }
            modeDragRotation = glm::mat4(1);
        }
        view.view = renderer->view<glm::mat4>();
        view.proj = renderer->projection<glm::mat4>();
        view.model = dragRotation * simRotation;

        hotfish::DrawScope d(app.get());
        bg->draw(d);
        hand->draw(d, cursorTransform);
        //ball->draw(d);
        mode->draw(d, modeXf * modeDragRotation);
        d->pipeline(pipeline);
        d->descriptorSet(0, ds);
        d->setUniform(ds, ubo, view);
        auto now = vertexBuf.now();
        auto region = vertexBuf.beginRead(now, std::min(0ul, now - 60));
        d->wait(region.semaphore, region.value);
        d->vertexBuffer(region);
        d->signal(region.semaphore, ++region.value);
        vertexBuf.endRead(region);
        d->primitiveTopology(hotfish::PrimitiveTopology::POINT_LIST);
        d->drawVertices(numberOfParticles);
        printFramecount();
    }
    std::cout << "\rExiting" << std::endl;
    timeToQuit = true;
    worker.join();
    app->waitIdle();
    return EXIT_SUCCESS;
}