#include <ctime>
#include <hotfish/hotfish.hpp>
#include <iostream>
#include <random>
#include <chrono>

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) in vec4 inPosition;
layout(location = 0) out vec3 fragColor;

void main() {
    gl_PointSize = 14.0;
    float z = (inPosition.z + 4) / 16 + 0.2;
    gl_Position = vec4(inPosition.xy / 16 / z, 1.0, 1.0);
    float k = (inPosition.z + 4) / 8;
    fragColor = vec3(k, 1-k, 1);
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

constexpr int numberOfParticles = 10;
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
    float mass, _pad;
};

struct SharedState {
    float time;
    float dt;
} *cudaShared, *hostShared;

struct SystemState {
    ParticleState psi[numberOfParticles];
    ParticleState rk[rkSteps][numberOfParticles];
    ParticleState psiNext[numberOfParticles];
    ParticleState error[numberOfParticles];
    float tableau[rkSteps][rkSteps];
    float t_rk[rkSteps];
} *cudaState;

int cudaDeviceIndex;
cudaStream_t cudaStream;
cudaGraph_t updateStateGraph;
cudaGraphExec_t updateStateInstance;

__global__ void computeDerivative(SystemState* state, SharedState* shared, int rkIndex) {
    // Our Hamiltonian is H = M + P + B
    // where M = sum(p^2/2m) is the kinetic energy term
    //       P = sum_ij(a / d_ij - k exp{-(d_ij - r)^2/s^2}) is the inter-particle potential
    //       B = sum_i(exp{4(|x|^2 - R^2)}) is the boundary potential
    //    d_ij = sqrt(|x_i - x_j|^2)
    // The particles repel each other with an inverse square law, but have a little well
    // of low energy at distance r from each other, allowing them to bind together.
    // They're constrained to live within a sphere of radius R by a steep potential wall.

    const float a = 0.01f;
    const float k = 1.00f;
    const float r = 0.15f;
    const float s = 0.07f;
    const float R = 4.00f;
    const float Rsq = R*R;
    const size_t stride = gridDim.x * blockDim.x;

    float t0 = shared->time;
    float dt = shared->dt;
    float t = rkIndex == 0 ? t0 : t0 + dt * state->tableau[rkIndex - 1][0];
    ParticleState* x = rkIndex == 0 ? state->psi : state->psiNext;
    ParticleState* dxdt = state->rk[rkIndex];

    float u[3];

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        dxdt[i].x = x[i].px / x[i].mass;
        dxdt[i].y = x[i].py / x[i].mass;
        dxdt[i].z = x[i].pz / x[i].mass;
        float dsq = (x[i].x*x[i].x + x[i].y*x[i].y + x[i].z*x[i].z - Rsq);
        float B = dsq < -1 ? 0 : (dsq > 1 ? expf(4) : expf(4*dsq));
        float dpx = B * 8 * x[i].x;
        float dpy = B * 8 * x[i].y;
        float dpz = B * 8 * x[i].z;

        for (int j = 0; j < 0/*numberOfParticles*/; ++ j) {
            if (j == i)
                continue;
            u[0] = x[i].x - x[j].x;
            u[1] = x[i].y - x[j].y;
            u[2] = x[i].z - x[j].z;
            float d = normf(3, u);
            float F = (k*exp(-((d-r)*(d-r)/(s*s))) * (2*(d-r)/s) - 2*a/(d*d*d)) / d;
            if (!isnan(F)) {
                dpx += F * u[0];
                dpy += F * u[1];
                dpz += F * u[2];
            }
        }
        u[0] = dpx; u[1] = dpy; u[2] = dpz;
        float dp = normf(3, u);
        if (dp > 10) {
            dpx /= (dp/10);
            dpy /= (dp/10);
            dpz /= (dp/10);
        }
        dxdt[i].px = -dpx;
        dxdt[i].py = -dpy;
        dxdt[i].pz = -dpz;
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

__global__ void rkComputeError(SystemState* state, SharedState* shared, int rkSize) {
    const size_t stride = gridDim.x * blockDim.x;
    float dt = shared->dt;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        ParticleState tmp = state->psi[i];
        state->psi[i] = state->psiNext[i];
        state->psiNext[i] = tmp;
        ParticleState y_i {};
        for (int j = 0; j < rkSize; ++ j) {
            float w = dt * state->tableau[rkSize - 1][j];
            y_i.x += w * state->rk[j][i].x;
            y_i.y += w * state->rk[j][i].y;
            y_i.z += w * state->rk[j][i].z;
            y_i.px += w * state->rk[j][i].px;
            y_i.py += w * state->rk[j][i].py;
            y_i.pz += w * state->rk[j][i].pz;
        }
        state->error[i] = y_i;
    }
}

__global__ void copyVertices(Vertex* vertexBuf, SystemState* state, SharedState* shared) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numberOfParticles; i += stride) {
        vertexBuf[i] = Vertex {
            .x = state->psi[i].x,
            .y = state->psi[i].y,
            .z = state->psi[i].z,
        };
    }
}

void initParticles() {
    std::array<ParticleState, numberOfParticles> x;
    std::mt19937 g;
    std::normal_distribution N(0.0f, 1.0f);
    std::uniform_real_distribution U(-4.0f, 4.0f);
    for (int i = 0; i < numberOfParticles; ++ i) {
        do {
            x[i].x = U(g); 
            x[i].y = U(g);
            x[i].z = U(g);
        } while (x[i].x*x[i].x + x[i].y*x[i].y + x[i].z*x[i].z >= 16);
        x[i].px = 8 * N(g);
        x[i].py = 8 * N(g);
        x[i].pz = 8 * N(g);
        do { x[i].mass = exp(N(g)/5); } while (x[i].mass < 0.3f);
    }
    cudaMalloc(&cudaState, sizeof(SystemState));
    cudaMemcpy(&cudaState->psi, x.data(), numberOfParticles*sizeof(ParticleState), cudaMemcpyHostToDevice);
    cudaMemcpy(&cudaState->tableau, dormandPrince, sizeof(dormandPrince), cudaMemcpyHostToDevice);
    cudaHostAlloc(&hostShared, sizeof(SharedState), cudaHostAllocMapped);
    cudaHostGetDevicePointer(&cudaShared, hostShared, 0);
    hostShared->time = std::clock() * 1.0 / CLOCKS_PER_SEC;
    hostShared->dt = 0;

    cudaDeviceProp prop {};
    cudaGetDeviceProperties(&prop, cudaDeviceIndex);
    int threads = prop.warpSize;
    int blkDeriv, blkSum;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blkDeriv, computeDerivative, prop.warpSize, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blkSum, rkSum, prop.warpSize, 0);
    blkDeriv *= prop.multiProcessorCount;
    blkDeriv = std::min(blkDeriv, (numberOfParticles + threads - 1) / threads);
    blkSum *= prop.multiProcessorCount;
    blkSum = std::min(blkSum, (numberOfParticles + threads - 1) / threads);

    cudaStreamCreateWithFlags(&cudaStream, cudaStreamNonBlocking);
    cudaStreamBeginCapture(cudaStream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < rkSteps - 1; ++ i) {
        computeDerivative<<<blkDeriv, threads, 0, cudaStream>>>(cudaState, cudaShared, i);
        rkSum<<<blkSum, threads, 0, cudaStream>>>(cudaState, cudaShared, i);
    }
    rkComputeError<<<blkSum, threads, 0, cudaStream>>>(cudaState, cudaShared, rkSteps);
    copyVertices<<<blkSum, threads, 0, cudaStream>>>(cudaVertex, cudaState, cudaShared);
    cudaStreamEndCapture(cudaStream, &updateStateGraph);
    cudaGraphInstantiate(&updateStateInstance, updateStateGraph, nullptr, nullptr, 0);
}

void updateState() {
    cudaStreamSynchronize(cudaStream);
    hostShared->time += hostShared->dt;
    float now = std::clock() * 1.0 / CLOCKS_PER_SEC;
    float dt = now - hostShared->time;
    if (dt > 1)
        dt = 1;
    hostShared->dt = dt;
    cudaGraphLaunch(updateStateInstance, cudaStream);
}

namespace hotfish {

template <int FramesPerSecond = 240>
class Timer {
   public:
    typedef uint64_t tick_t;
    typedef std::chrono::high_resolution_clock clock_t;
    typedef std::chrono::time_point<clock_t> time_point_t;
    typedef std::chrono::duration<uint64_t, std::ratio<1, FramesPerSecond>> interval_t;
    static constexpr int framesPerSecond = FramesPerSecond;

    Timer() {
        start = clock_t::now();
    }

    tick_t operator() () const {
        interval_t elapsed = std::chrono::duration_cast<interval_t>(clock_t::now() - start);
        return elapsed.count();
    }

    template<typename FloatType = float>
    FloatType seconds() const {
        return (*this)() * 1.0f / FramesPerSecond;
    }
   private:
    time_point_t start;
};

/**
 * A `TimedBuffer` is a producer-consumer buffer that's useful where the content tagged with
 * a specific timestamp. For example, this should be used when a physics engine is generating
 * state information ahead of time to avoid jitter. The consumer (typically the drawing loop)
 * will be provided the nearest frame to its requested timestamp. In other respects this
 * buffer acts like a typical producer-consumer queue. It will block the producer if there
 * is inadequate buffer space for further frames, and block the consumer if there are no
 * frames available that match the requested criteria.
 */
template<typename Timer>
class TimedBuffer {
public:
    typedef typename Timer::tick_t tick_t;

    /**
     * Allocates a buffer of `count` * `size` divided into `count` regions. For best performance,
     * `count` should be at least 5: two being used for drawing, one being written to, one in
     * the past, and one in the future. The `timer` can be any resolution, but because the
     * drawing loop will use the "nearest frame", it's recommended to use a timer resolution of
     * at least twice the targeted frames-per-second to avoid perceptual jerkiness.
     */
    TimedBuffer(ResourceGroup* rg, const Timer& timer, size_t size, int count=5) : timer(timer) {

    }
private:
    Timer timer;
};

} // namespace hotfish

int main() {
    auto timer = hotfish::Timer();
    while (true) {
        auto t = timer();
        std::cout << "\r" << t;
        if (t > 240*5)
            break;
    }
    return;
    auto app = hotfish::Window::create();
    auto cuda = app->cudaDevice();
    if (!cuda->valid()) {
        std::cout << "No supported CUDA device" << std::endl;
        return 0;
    }
    cudaDeviceIndex = cuda->deviceIndex();
    auto vertexBuf = app->allocateBuffer(sizeof(Vertex) * numberOfParticles);
    cudaVertex = (Vertex*)cuda->mapBuffer(vertexBuf);
    initParticles();
#if false
    for (int i = 0; i < 100000; ++ i) {
        updateState();
        ParticleState psi[numberOfParticles];
        ParticleState dx[numberOfParticles];
        cudaMemcpy(psi, cudaState->psiNext, sizeof(psi), cudaMemcpyDeviceToHost);
        cudaMemcpy(dx, cudaState->psi, sizeof(dx), cudaMemcpyDeviceToHost);
        for (int i = 0; i < 1 /*numberOfParticles*/; ++ i) {
            std::cout << "("
                << psi[i].x << ", " << psi[i].y << ", " << psi[i].z << "), ("
                << psi[i].px << ", " << psi[i].py << ", " << psi[i].pz << ")  ==> ("
                << dx[i].x << ", " << dx[i].y << ", " << dx[i].z << "), ("
                << dx[i].px << ", " << dx[i].py << ", " << dx[i].pz << ")" << "\r";// std::endl;
        }
    }
    std::cout << std::endl;
    return;
#endif
    auto db = app->addDescriptorSet();
    auto ds = db->create();
    auto pb = app->addPipeline();
    pb->addDescriptorSet(ds);
    pb->depthTest(false);
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    pb->addVertexBinding(hotfish::DType::float32, {4});
    hotfish::Pipeline* pipeline = pb->attach(app.get());

    auto sema = app->createSemaphore();
    uint64_t count = 0;
    while (!app->shouldClose()) {
        app->pollEvents();
        sema->wait(count);
        updateState();
        cuda->queueSignal(sema, ++count, cudaStream);
        hotfish::DrawScope d(app.get());
        d->wait(sema, count);
        d->pipeline(pipeline);
        d->descriptorSet(0, ds);
        d->vertexBuffer(vertexBuf);
        d->primitiveTopology(hotfish::PrimitiveTopology::POINT_LIST);
        d->drawVertices(numberOfParticles);
        d->signal(sema, ++count);
        printFramecount();
    }
    std::cout << "\rExiting" << std::endl;
    cudaStreamDestroy(cudaStream);
    return EXIT_SUCCESS;
}