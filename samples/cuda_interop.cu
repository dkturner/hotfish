// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <ctime>
#include <hotfish/hotfish.hpp>
#include <hotfish/buffers.hpp>
#include <iostream>
#include <random>

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) out vec2 texCoord;

vec2 positions[4] = vec2[](
    vec2(-1.0, -1.0),
    vec2(-1.0, 1.0),
    vec2(1.0, 1.0),
    vec2(1.0, -1.0)
);

void main() {
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
    float u = (gl_Position.x + 1)/2;
    float v = (1 - gl_Position.y)/2;
    texCoord = vec2(u, v);
}
)SHADER";

const char* fragmentShader = R"SHADER(
#version 450

layout(std430, binding = 0) readonly buffer cudaBuffer {
    float psi[];
};

layout(location = 0) in vec2 texCoord;
layout(location = 0) out vec4 outColor;

float phongShading(vec4 material, vec3 eyeDir, vec3 lightDir, vec3 normal) {
    vec3 refl = 2 * dot(normal, lightDir) * normal - lightDir;
    return material.x + material.y * dot(lightDir, normal) + material.z * pow(dot(refl, eyeDir), material.w);
}

void main() {
    int u = int(texCoord.y * 1024);
    int v = int(texCoord.x * 1024);
    float tu = texCoord.x * 1024 - u;
    float tv = texCoord.y * 1024 - v;
    int o = u*1024+v;
    float x = psi[o];
    float dx;
    if (v == 0)
        dx = 3.0 * (psi[o+1] - psi[o]);
    else if (v == 1023)
        dx = 3.0 * (psi[o] - psi[o-1]);
    else if (v < 2 || v > 1021)
        dx = 3.0 * (psi[o+1] - psi[o-1]);
    else
        dx = 6.0 * (psi[o-2] / 12.0 - psi[o-1] * (2.0/3.0) + psi[o+1] * (2.0/3.0) - psi[o+2] / 12.0);
    float b = (x + 1) / 2;
    vec3 normal = vec3(-dx, sqrt(max(0, 1-dx*dx)), 0);
    float s = phongShading(vec4(0.0, 0.4, 0.0, 32.7), vec3(0, 1, 0), vec3(0.28, 0.96, 0), normal);
    float t = phongShading(vec4(0.0, 0.0, 0.4, 32.7), vec3(0, 1, 0), vec3(0.28, 0.96, 0), normal);
    outColor = pow(vec4(t, t, 0.3*t+0.7*s, 1.0), vec4(2.2));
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

const int bufferWidth = 1024;
const int bufferHeight = 1024;
const int noiseSize = 64;

float *noiseRe;
float *noiseIm;

__global__ void cudaDraw(float* noiseRe, float* noiseIm, float* heightMap, int width, int height, float time) {
    const size_t stride = gridDim.x * blockDim.x;

    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < width * height; tid += stride) {
        const size_t y = tid / width;
        const size_t x = tid - y * width;
        const float u = ((1.0f * x) / width);
        const float v = ((1.0f * y) / height);
        // Naive discrete inverse Fourier transform, might as well give the
        // GPU some exercise.
        float re = 0.0f;
        float im = 0.0f;
        const float w = 13.0f;
        const float s = 5.0f;
        int k = 0;
        for (int j = 0; j < noiseSize; ++ j) {
            float w1 = j * w / noiseSize;
            for (int i = 0; i < noiseSize; ++ i) {
                float w2 = i * w / noiseSize;
                float t = sqrt(w1*w1+w2*w2);
                float theta = w1*u*s + w2*v*s;
                float a = cos(theta - (w1+w2-t)*time);
                float b = sin(theta - (w1+w2-t)*time);
                float c = noiseRe[k];
                float d = noiseIm[k];
                ++k;
                re += a*c-b*d;
                im += a*d+b*c;
            }
        }
        heightMap[tid] = sqrt(re*re+im*im) / (noiseSize * sqrt(M_PI));
    }
}

void blackbodyNoise(float* re, float* im, int width, int height) {
    std::mt19937 g(std::random_device{}());
    std::normal_distribution N(0.0f, 1.0f);
    std::uniform_real_distribution U(-M_PI, M_PI);
    int i = 0;
    for (int y = 0; y < height; ++ y) {
        float v = y * 1.0f / height;
        for (int x = 0; x < width; ++x) {
            if (y == 0 && x == 0) {
                re[i] = im[i] = 0;
                ++i;
                continue;
            }
            float u = x * 1.0f / width;
            float t = std::sqrt(u*u + v*v);
            float b = 150*(t*t*t)/(std::exp(5*t)-1);
            float mod = b * (N(g)/5+1) + N(g)/10;
            float arg = U(g);
            re[i] = mod * std::cos(arg);
            im[i] = mod * std::sin(arg);
            ++i;
        }
    }
}

void createCudaNoiseMap() {
    float* f_re = new float[noiseSize*noiseSize];
    float* f_im = new float[noiseSize*noiseSize];
    blackbodyNoise(f_re, f_im, noiseSize, noiseSize);
    size_t size = noiseSize*noiseSize*sizeof(float);
    cudaMalloc(&noiseRe, size);
    cudaMalloc(&noiseIm, size);
    cudaMemcpy(noiseRe, f_re, size, cudaMemcpyHostToDevice);
    cudaMemcpy(noiseIm, f_im, size, cudaMemcpyHostToDevice);
    delete[] f_re;
    delete[] f_im;
}

int main() {
    auto app = hotfish::Window::create();
    auto cuda = app->cudaDevice();
    if (!cuda->valid()) {
        std::cout << "No supported CUDA device" << std::endl;
        return 0;
    }
    cudaDeviceProp prop {};
    cudaGetDeviceProperties(&prop, cuda->deviceIndex());
    int threads = prop.warpSize;
    int blocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, cudaDraw, prop.warpSize, 0);
    blocks *= prop.multiProcessorCount;
    blocks = std::min(blocks, (bufferWidth*bufferHeight + threads - 1) / threads);
    std::cout << "warpSize=" << prop.warpSize << ", multiProcessorCount=" << prop.multiProcessorCount << ", threads=" << threads << ", blocks=" << blocks << std::endl;
    auto cc = cuda->computeCapability();
    std::cout << "CUDA compute capability: " << cc.first << "." << cc.second << std::endl;
    cudaStream_t cudaStream;
    if (cudaStreamCreateWithFlags(&cudaStream, cudaStreamNonBlocking) != cudaSuccess) {
        std::cout << "Failed to create CUDA stream" << std::endl;
        return 0;
    }
    createCudaNoiseMap();
    auto pageSize = bufferWidth*bufferHeight;
    auto buf = hotfish::TripleBuffer(app.get(), pageSize * sizeof(float));
    float* cudaBuf = (float*)cuda->mapBuffer(buf);
    float time = std::clock() * 1.0 / CLOCKS_PER_SEC;
    for (int i = 0; i < 3; ++ i)
        cudaDraw<<<blocks, threads, 0, cudaStream>>>(noiseRe, noiseIm, cudaBuf + i*pageSize, bufferWidth, bufferHeight, time+i/60.0f);
    cudaStreamSynchronize(cudaStream);
    float* check = new float[pageSize];
    cudaMemcpy(check, cudaBuf, pageSize*sizeof(float), cudaMemcpyDeviceToHost);
    auto db = app->addDescriptorSet();
    auto ubo = db->addData(buf);
    auto ds = db->create();
    auto pb = app->addPipeline();
    pb->addDescriptorSet(ds);
    pb->depthTest(false);
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    hotfish::Pipeline* pipeline = pb->attach(app.get());

    while (!app->shouldClose()) {
        app->pollEvents();
        auto region = buf.next();
        {
            hotfish::DrawScope d(app.get());
            d->wait(region->semaphore, region->value);
            d->pipeline(pipeline);
            ds->setOffset(d, ubo, region->offset);
            d->descriptorSet(0, ds);
            d->primitiveTopology(hotfish::PrimitiveTopology::TRIANGLE_FAN);
            d->drawVertices(4);
            d->signal(region->semaphore, ++region->value);
        }
        time = std::clock() * 1.0 / CLOCKS_PER_SEC;
        cuda->queueWait(region->semaphore, region->value, cudaStream);
        cudaDraw<<<blocks, threads, 0, cudaStream>>>(noiseRe, noiseIm, cudaBuf + region->offset/sizeof(float), bufferWidth, bufferHeight, time);
        if (cudaGetLastError() != cudaSuccess)
            throw std::runtime_error("failed to launch kernel");
        cuda->queueSignal(region->semaphore, ++region->value, cudaStream);
        printFramecount();
    }
    std::cout << "\rExiting" << std::endl;
    cudaStreamDestroy(cudaStream);
    return EXIT_SUCCESS;
}