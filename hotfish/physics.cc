// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/physics.hpp>
#include <hotfish/physics/cpu.hpp>

namespace hotfish::physics {

#ifdef BUILDING_HOTFISH_CUDA_SUPPORT
std::unique_ptr<PhysicsEngine> createCudaEngine();
#else
inline std::unique_ptr<PhysicsEngine> createCudaEngine() {
    return nullptr;
}
#endif

HOTFISH_PUBLIC std::unique_ptr<PhysicsEngine> PhysicsEngine::create(bool forceCpu) {
    //if (forceCpu) return std::make_unique<CpuPhysicsEngine<>>();
    auto cuda = createCudaEngine();
    if (cuda) return cuda;
    throw std::logic_error("cpu engine not yet implemented");
}


} // namespace hotfish::physics
