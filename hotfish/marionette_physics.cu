// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "marionette_physics.hpp"

HOTFISH_LOCAL bool cudaSupported() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    return deviceCount > 0;
}

class CudaMarionetteEngine : public MarionetteEngine {
    physics::CudaPhysicsEngine<float> engine;

};

HOTFISH_LOCAL std::unique_ptr<MarionetteEngine> makeCudaEngine() {
    return std::make_unique<CudaMarionetteEngine>();
}
