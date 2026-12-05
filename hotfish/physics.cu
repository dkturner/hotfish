// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/physics.hpp>

// This file contains CUDA-specific instantiations of generic physics objects, type-
// erased so that the end-user need not have a CUDA compiler (unless they want to customize).

namespace hotfish::physics {

std::unique_ptr<PhysicsEngine> createCudaEngine() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount <= 0) return nullptr;
    return std::make_unique<CudaPhysicsEngine<>>();
}


} // namespace hotfish::physics
