#include <ctime>
#include <hotfish/hotfish.hpp>
#include <hotfish/buffers.hpp>
#include <hotfish/scenegraph.hpp>
#include <iostream>
#include <random>
#include <chrono>
#include <thread>

#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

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
constexpr int rkSteps = 7;
const float dormandPrince[rkSteps][rkSteps] = {
    {     1/5.0f    ,     1/5.0f   ,       0        ,      0       ,       0         ,      0        ,   0      },
    {     3/10.0f   ,     3/40.0f  ,      9/40.0f   ,      0       ,       0         ,      0        ,   0      },
    {     4/5.0f    ,    44/45.0f  ,    -56/15.0f   ,    32/9.0f   ,       0         ,      0        ,   0      },
    {     8/9.0f    , 19372/6561.0f, -25360/2187.0f , 64448/6561.0f,   -212/729.0f   ,      0        ,   0      },
    {     1.0f      ,  9017/3168.0f,   -355/33.0f   , 46732/5247.0f,     49/176.0f   , -5103/18656.0f,   0      },
    {     1.0f      ,    35/384.0f ,      0.0f      ,   500/1113.0f,    125/192.0f   , -2187/6784.0f , 11/84.0f },

    {  5179/57600.0f,     0.0f     ,   7571/16695.0f,   393/640.0f , -92097/339200.0f,   187/2100.0f ,  1/40.0f },
};

struct Vertex {
    float x, y, z, w;
} *cudaVertex;

struct ParticleState {
    float x, y, z;
    float px, py, pz;
    float mass, charge;
};

struct SharedState {
    float time;
    float dt;
    float variance;
    float psiNorm;
} *cudaShared, *hostShared;

struct SystemState {
    ParticleState psi[numberOfParticles];
    ParticleState rk[rkSteps][numberOfParticles];
    ParticleState psiNext[numberOfParticles];
    float reduceScratch[2][numberOfParticles];
    float tableau[rkSteps][rkSteps];
    float t_rk[rkSteps];
} *cudaState;

int cudaDeviceIndex;
cudaDeviceProp cudaProp;
cudaStream_t cudaStream;
cudaGraph_t updateStateGraph;
cudaGraphExec_t updateStateInstance;

// Taylor series of 1/x^2 fitted at a=1, rebased to a=0 by applying zeta regularization to
// the resulting (divergent series) coefficients. This behaves a lot better than the
// `smoothInvsq` k-continuous polynomial version and is first-order smooth except at the
// origin.
__device__ float zetaregInvsq(float x) {
    const float coefficients[] {
        1.0f/100000000, -5.0f/85022341, 92.0f/57986809, 1178.0f/32626301, 1128.0f/11232131, 
        -616107.0f/90065135, -166879.0f/1510684, 3755626.0f/78236915, -1688987.0f/34629245, 
        3680725.0f/74212616, -3843837.0f/76144819, 5062319.0f/98427528, -2272089.0f/43310680, 
        4583790.0f/85555831, -2717116.0f/49587495, 1507645.0f/26859888, -3108689.0f/53966898, 
        4671.0f/78848, -3250433.0f/53222400, 8183.0f/129600, -33953.0f/518400, 275.0f/4032, 
        -863.0f/12096, 3.0f/40, -19.0f/240, 1.0f/12, -1.0f/12 + 7943728.0f/7004819
    };
    const int taylorTerms = 28;

    if (abs(x) >= 1)
        return 1/(x*x);

    float sum = 0;
    for (int i = 0; i < taylorTerms; ++ i)
        sum = sum * x + coefficients[i];
    return sum;
}

// Fitted polynomial that matches 1/x^2 and its derivatives to 3rd order at x=1,
// and meets the origin at f(x) = 1/2 with vanishing gradient.
__device__ float smoothInvsq(float x) {
    const float coefficients[] { -18, 125.0f/2, -74, 30, 0, 1.0f/2 };
    const int terms = 6;

    x = abs(x);
    if (x >= 1)
        return 1/(x*x);

    float sum = 0;
    for (int i = 0; i < terms; ++ i)
        sum = sum * x + coefficients[i];
    return sum;
}

__global__ void computeDerivative(SystemState* state, SharedState* shared, int rkIndex) {
    // Our Hamiltonian is H = M + P
    // where M = sum(p^2/2m) is the kinetic energy term
    //       P = sum_ij(a / d_ij - k exp{-(d_ij - r)^2/s^2}) is the inter-particle potential
    //    d_ij = sqrt(|x_i - x_j|^2)
    // The particles repel each other with an inverse square law, but have a little well
    // of low energy at distance r from each other, allowing them to bind together.
    // They're constrained to live within a sphere of radius R by a steep potential wall.

    const size_t stride = gridDim.x * blockDim.x;

    float t0 = shared->time;
    float dt = shared->dt;
    float t = rkIndex == 0 ? t0 : t0 + dt * state->tableau[rkIndex - 1][0];
    ParticleState* x = rkIndex == 0 ? state->psi : state->psiNext;
    ParticleState* dxdt = state->rk[rkIndex];

    float u[3];
    u[0] = t; // compiler warning, has no effect, we don't need t but want to illustrate it

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        dxdt[i].x = x[i].px / x[i].mass;
        dxdt[i].y = x[i].py / x[i].mass;
        dxdt[i].z = x[i].pz / x[i].mass;
        //float dsq = x[i].x*x[i].x + x[i].y*x[i].y + x[i].z*x[i].z - Rsq;
        //float B = dsq < -10 ? 0 : (dsq > 4 ? expf(40) : expf(10*dsq));
        //float B = dsq < 0 ? 0 : 2 * dsq;
        float dpx = 0;//B * 20 * x[i].x;
        float dpy = 0;//B * 20 * x[i].y;
        float dpz = 0;//B * 20 * x[i].z;

        for (int j = 0; j < numberOfParticles; ++ j) {
            if (j == i)
                continue;
            u[0] = x[i].x - x[j].x;
            u[1] = x[i].y - x[j].y;
            u[2] = x[i].z - x[j].z;
            // work in distance units 1/1000th of the display units so that
            // the regularization cutoff occurs at a (visual) distance of 0.001
            float d = normf(3, u) * 1;
            float invsq = smoothInvsq(d);
            float F = x[i].charge * x[j].charge * invsq;
            if (!isnan(F) && abs(F) < 1e10) {
                dpx += F * u[0];
                dpy += F * u[1];
                dpz += F * u[2];
            }
        }
        u[0] = dpx; u[1] = dpy; u[2] = dpz;
        const float maxdp = 100;
        float dp = normf(3, u);
        if (dp > maxdp) {
            dpx /= (dp/maxdp);
            dpy /= (dp/maxdp);
            dpz /= (dp/maxdp);
        }
        dxdt[i].px = dpx;
        dxdt[i].py = dpy;
        dxdt[i].pz = dpz;
    }
}

__global__ void rkSum(SystemState* state, SharedState* shared, int rkIndex) {
    const size_t stride = gridDim.x * blockDim.x;
    float dt = shared->dt;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        ParticleState y_i = state->psi[i];
        for (int j = 0; j < rkIndex; ++ j) {
            float w = dt * state->tableau[rkIndex][j + 1];
            y_i.x += w * state->rk[j][i].x;
            y_i.y += w * state->rk[j][i].y;
            y_i.z += w * state->rk[j][i].z;
            y_i.px += w * state->rk[j][i].px;
            y_i.py += w * state->rk[j][i].py;
            y_i.pz += w * state->rk[j][i].pz;
        }
        state->psiNext[i] = y_i;
    }
}

__global__ void reflectOffBarriers(SystemState* state) {
    const float R = 30.00f;
    const float Rsq = R*R;
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        ParticleState y_i = state->psi[i];
        float dsq = y_i.x*y_i.x + y_i.y*y_i.y + y_i.z*y_i.z;
        if (dsq > Rsq) {
            float a = y_i.px*y_i.px + y_i.py*y_i.py + y_i.pz*y_i.pz;
            float b = -2*(y_i.x*y_i.px + y_i.y*y_i.py + y_i.z*y_i.pz);
            float c = dsq - Rsq;
            float d = sqrt(fmaxf(0, b*b - 4*a*c));
            float s = (b < 0) ? (-b - d)/(2*a) : (-b + d)/(2*a);
            float x = (y_i.x - s*y_i.px)/R;
            float y = (y_i.y - s*y_i.py)/R;
            float z = (y_i.z - s*y_i.pz)/R;
            float dot2 = 2 * (x*y_i.px + y*y_i.py + z*y_i.pz);
            y_i.px = 0.99 * (y_i.px - dot2 * x);
            y_i.py = 0.99 * (y_i.py - dot2 * y);
            y_i.pz = 0.99 * (y_i.pz - dot2 * z);
            y_i.x = R*x + s*y_i.px;
            y_i.y = R*y + s*y_i.py;
            y_i.z = R*z + s*y_i.pz;
            state->psi[i] = y_i;
        }
    }
}

void testy() {
        const float R = 30.00f;
    const float Rsq = R*R;
    ParticleState y_i {
        .x=30.2,.y=0, .z=0,
        .px=5,.py=-1, .pz=1
    };
        float dsq = y_i.x*y_i.x + y_i.y*y_i.y + y_i.z*y_i.z;

    float a = y_i.px*y_i.px + y_i.py*y_i.py + y_i.pz*y_i.pz;
    float b = -2*(y_i.x*y_i.px + y_i.y*y_i.py + y_i.z*y_i.pz);
    float c = dsq - Rsq;
    float d = sqrt(b*b - 4*a*c);
    float s = (b < 0) ? (-b - d)/(2*a) : (-b + d)/(2*a);
    float x = (y_i.x - s*y_i.px)/R;
    float y = (y_i.y - s*y_i.py)/R;
    float z = (y_i.z - s*y_i.pz)/R;
    float dot2 = 2 * (x*y_i.px + y*y_i.py + z*y_i.pz);
    y_i.px = y_i.px - dot2 * x;
    y_i.py = y_i.py - dot2 * y;
    y_i.pz = y_i.pz - dot2 * z;
    y_i.x = R*x + s*y_i.px;
    y_i.y = R*y + s*y_i.py;
    y_i.z = R*z + s*y_i.pz;
}

__global__ void rkComputeError(SystemState* state, SharedState* shared, int rkSize) {
    const size_t stride = gridDim.x * blockDim.x;
    float dt = shared->dt;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        // switch psi and psiNext (psiNext becomes psiPrev in case we need to subdivide)
        ParticleState y_e = state->psi[i];
        ParticleState psi = state->psiNext[i];
        state->psiNext[i] = y_e;
        state->psi[i] = psi;
        for (int j = 0; j < rkSize; ++ j) {
            float w = dt * state->tableau[rkSize - 1][j];
            y_e.x += w * state->rk[j][i].x;
            y_e.y += w * state->rk[j][i].y;
            y_e.z += w * state->rk[j][i].z;
            y_e.px += w * state->rk[j][i].px;
            y_e.py += w * state->rk[j][i].py;
            y_e.pz += w * state->rk[j][i].pz;
        }
        state->reduceScratch[0][i] =
              (y_e.x - psi.x)*(y_e.x - psi.x)
            + (y_e.y - psi.y)*(y_e.y - psi.y)
            + (y_e.z - psi.z)*(y_e.z - psi.z)
            + (y_e.px - psi.px)*(y_e.px - psi.px)
            + (y_e.py - psi.py)*(y_e.py - psi.py)
            + (y_e.pz - psi.pz)*(y_e.pz - psi.pz);
    }
}

__global__ void computePsiNorm(SystemState* state, SharedState* shared) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        state->reduceScratch[0][i] =
              state->psi[i].x*state->psi[i].x
            + state->psi[i].y*state->psi[i].y
            + state->psi[i].z*state->psi[i].z
            + state->psi[i].px*state->psi[i].px
            + state->psi[i].py*state->psi[i].py
            + state->psi[i].pz*state->psi[i].pz;
    }
}

__global__ void copyFloat(float* dst, float* src) {
     *dst = *src;
}

__global__ void copyVertices(Vertex* dst, SystemState* state) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        dst[i] = Vertex {
            .x = state->psi[i].x,
            .y = state->psi[i].y,
            .z = state->psi[i].z,
            .w = state->psi[i].mass * state->psi[i].charge,
        };
    }
}

__global__ void revertStep(SystemState* state) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        state->psi[i] = state->psiNext[i];
    }
}

// Credit to Mark Harris for this parallel reduction code. Slightly modded.
// https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
template <unsigned int blockSize>
__device__ void warpReduce(volatile float *sdata, unsigned int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

template <unsigned int blockSize>
__global__ void reduce6(float *g_idata, float *g_odata, unsigned int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*(blockSize*2) + tid;
    unsigned int gridSize = blockSize*2*gridDim.x;
    sdata[tid] = 0;
    while (i + blockSize < n) { sdata[tid] += g_idata[i] + g_idata[i+blockSize]; i += gridSize; }
    if (i < n) { sdata[tid] += g_idata[i]; }
    __syncthreads();
    if (blockSize >= 512) { if (tid < 256) { sdata[tid] += sdata[tid + 256]; } __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) { sdata[tid] += sdata[tid + 128]; } __syncthreads(); }
    if (blockSize >= 128) { if (tid < 64) { sdata[tid] += sdata[tid + 64]; } __syncthreads(); }
    if (tid < 32) warpReduce<blockSize>(sdata, tid);
    if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}

template <typename FunctionType>
int calcNumBlocks(FunctionType function, int threads, int workAmount = numberOfParticles) {
    int numBlocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, computeDerivative, threads, 0);
    numBlocks *= cudaProp.multiProcessorCount;
    numBlocks = std::min(numBlocks, (workAmount + threads - 1) / threads);
    return numBlocks;
}

int reduce() {
    int blkReduce = calcNumBlocks(reduce6<512>, 512);
    int reduceIndex = 0;
    int countToReduce = numberOfParticles;
    while (true) {
        reduce6<512><<<blkReduce, 512, 512*sizeof(float), cudaStream>>>(
            cudaState->reduceScratch[reduceIndex],
            cudaState->reduceScratch[reduceIndex ^ 1],
            countToReduce
        );
        reduceIndex ^= 1;
        if (blkReduce == 1)
            break;
        int nextReduce = (blkReduce + 511) / 512;
        countToReduce = blkReduce;
        blkReduce = nextReduce;
    }
    return reduceIndex;
}

void initParticles() {
    std::array<ParticleState, numberOfParticles> x;
    std::mt19937 g;
    std::normal_distribution N(0.0f, 1.0f);
    std::uniform_real_distribution U(-1.0f, 1.0f);
    for (int i = 0; i < numberOfParticles; ++ i) {
        do {
            x[i].x = 30*U(g); 
            x[i].y = 30*U(g);
            x[i].z = 30*U(g);
        } while (x[i].x*x[i].x + x[i].y*x[i].y + x[i].z*x[i].z >= 400);
        x[i].px = 8 * N(g);
        x[i].py = 8 * N(g);
        x[i].pz = 8 * N(g);
        do { x[i].mass = exp(N(g)/5); } while (x[i].mass < 0.3f);
        x[i].charge = (U(g) < 0) ? -1 : 1;
    }
    cudaMalloc(&cudaState, sizeof(SystemState));
    cudaMemcpy(&cudaState->psi, x.data(), numberOfParticles*sizeof(ParticleState), cudaMemcpyHostToDevice);
    cudaMemcpy(&cudaState->tableau, dormandPrince, sizeof(dormandPrince), cudaMemcpyHostToDevice);
    cudaHostAlloc(&hostShared, sizeof(SharedState), cudaHostAllocMapped);
    cudaHostGetDevicePointer(&cudaShared, hostShared, 0);
    hostShared->time = std::clock() * 1.0 / CLOCKS_PER_SEC;
    hostShared->dt = 0;

    int threads = 128;
    int blkDeriv = calcNumBlocks(computeDerivative, threads);
    int blkSum = calcNumBlocks(rkSum, threads);

    cudaStreamCreateWithFlags(&cudaStream, cudaStreamNonBlocking);
    cudaStreamBeginCapture(cudaStream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < rkSteps - 1; ++ i) {
        computeDerivative<<<blkDeriv, threads, 0, cudaStream>>>(cudaState, cudaShared, i);
        rkSum<<<blkSum, threads, 0, cudaStream>>>(cudaState, cudaShared, i);
    }
    rkComputeError<<<blkSum, threads, 0, cudaStream>>>(cudaState, cudaShared, rkSteps);
    int reduceIndex = reduce();
    copyFloat<<<1, 1, 0, cudaStream>>>(&cudaShared->variance, &cudaState->reduceScratch[reduceIndex][0]);
    computePsiNorm<<<blkSum, threads, 0, cudaStream>>>(cudaState, cudaShared);
    reduceIndex = reduce();
    copyFloat<<<1, 1, 0, cudaStream>>>(&cudaShared->psiNorm, &cudaState->reduceScratch[reduceIndex][0]);
    cudaStreamEndCapture(cudaStream, &updateStateGraph);
    cudaGraphInstantiate(&updateStateInstance, updateStateGraph, nullptr, nullptr, 0);
}

std::atomic<bool> timeToQuit = false;

void updateState(hotfish::CudaDevice* cuda, hotfish::TimedBuffer<>& vertexBuf) {
    const float defaultStep = 1.0f / 60;
    const float maxAhead = 3*defaultStep;
    const float subdivideThreshold = 0.00001;
    float dt = defaultStep;
    float lastFrameTime = 0;
    char* mappedVertexBuf = (char*)cuda->mapBuffer(vertexBuf);
    int numBlocks = calcNumBlocks(copyVertices, 128);
    while (!timeToQuit) {
        auto region = vertexBuf.beginWrite();
        float now = vertexBuf.timer().toSeconds();
        float sleepSeconds = (lastFrameTime - now + defaultStep) - maxAhead;
        if (sleepSeconds > 0) {
            std::this_thread::sleep_for(
                std::chrono::milliseconds((int)(sleepSeconds*1000))
            );
            now = vertexBuf.timer().toSeconds();
        }
        if (2*dt <= defaultStep)
            dt = 2*dt;
        float frameTime = lastFrameTime + dt;
        hostShared->dt = dt;
        cuda->queueWait(region.semaphore, region.value);
        for (int subdiv = 0; subdiv < 10; ++ subdiv) {
            cudaGraphLaunch(updateStateInstance, cudaStream);
            cudaStreamSynchronize(cudaStream);
            float relVariance = hostShared->variance / hostShared->psiNorm;
            std::cout << "\rpsinorm = " << hostShared->psiNorm << "                ";
            if (relVariance < subdivideThreshold)
                break;
            revertStep<<<numBlocks, 128, 0, cudaStream>>>(cudaState);
            dt /= 2;
            hostShared->dt = dt;
        }
        lastFrameTime = hostShared->time + dt;
        region.timestamp = vertexBuf.timer().fromSeconds(lastFrameTime);
        hostShared->time = lastFrameTime;
        reflectOffBarriers<<<numBlocks, 128, 0, cudaStream>>>(cudaState);
        copyVertices<<<numBlocks, 128, 0, cudaStream>>>((Vertex*)(mappedVertexBuf + region.offset), cudaState);
        cuda->queueSignal(region.semaphore, ++region.value);
        vertexBuf.endWrite(region);
    }
}

struct Uniforms {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

int main() {
    auto app = hotfish::Window::create(hotfish::validationEnabled);
    auto cuda = app->cudaDevice();
    if (!cuda->valid()) {
        std::cout << "No supported CUDA device" << std::endl;
        return 0;
    }
    cudaDeviceIndex = cuda->deviceIndex();
    cudaGetDeviceProperties(&cudaProp, cudaDeviceIndex);
    auto vertexBuf = hotfish::TimedBuffer(app.get(), hotfish::Timer(), sizeof(Vertex) * numberOfParticles);
    cudaVertex = (Vertex*)cuda->mapBuffer(vertexBuf);
    initParticles();

    auto renderPass = app->addRenderPass();
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    auto ds = db->create();
    auto pb = app->addPipeline();
    pb->addDescriptorSet(ds);
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    pb->topology(hotfish::POINT_LIST);
    pb->addVertexBinding(0, hotfish::DType::float32, {4});
    hotfish::Pipeline* pipeline = pb->attach(renderPass);

    Uniforms view {
        .model = glm::mat4(1.0f),
        .view = glm::lookAt(
            glm::vec3(0.0f, -100.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 1.0f)),
    };

    glm::mat4 simRotation = glm::mat4(1.0f);

    auto scene = std::make_unique<hotfish::Scene>();
    scene->add<hotfish::Horizon>();
    auto handGraph = scene->loadglTF("hand.gltf");
    auto ballGraph = scene->loadglTF("ball.gltf");
    ballGraph = scene->add<hotfish::Apply>()
        ->set<hotfish::Transform>(glm::scale(glm::mat4(1), glm::vec3(31.8)))
        ->then(ballGraph);
    auto renderer = scene->createRenderer(app.get(), renderPass);
    auto hand = renderer->drawable(handGraph);
    auto ball = renderer->drawable(ballGraph);
    renderer->camera(glm::vec3(0,-100,30), glm::vec3(0,0,0), glm::vec3(0,0,1));

    auto worker = std::thread(updateState, cuda, std::ref(vertexBuf));

    hotfish::Arcball<hotfish::Sphere> arcball(renderer.get(), 0, 0, 0, 40);
    app->cursorMode(hotfish::hiddenCursor);

    while (!app->shouldClose()) {
        app->pollEvents();

        glm::mat4 dragRotation = glm::mat4(1);
        if (arcball.dragInProgress())
            dragRotation = arcball.dragMatrix<glm::mat4>();
        if (arcball.dragCompleted()) {
            simRotation = dragRotation * simRotation;
            dragRotation = glm::mat4(1);
        }
        view.view = renderer->view<glm::mat4>();
        view.proj = renderer->projection<glm::mat4>();
        view.model = dragRotation * simRotation;
        auto cursorTransform = arcball.cursorOrientation<glm::mat4>();

        hotfish::DrawScope d(app.get());
        renderer->drawBackground(d);
        hand->draw(d, cursorTransform);
        ball->draw(d);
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
    cudaStreamDestroy(cudaStream);
    app->waitIdle();
    return EXIT_SUCCESS;
}