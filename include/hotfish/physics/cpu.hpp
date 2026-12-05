// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief CPU storage and interaction adapters for the physics engine.

#ifndef INC_HOTFISH_PHYSICS_CPU_HPP
#define INC_HOTFISH_PHYSICS_CPU_HPP

#include <hotfish/physics/engine.hpp>

namespace hotfish {
namespace physics {

namespace helpers {

/// Stores object state and applies derivative and interaction functions on the CPU.
template <typename Float, typename Tableau, typename Object, typename Derivative>
class CpuPhysicsSubsystem : public PhysicsSubsystemBase<Float> {
    std::vector<Object> objectState;

public:
    /// @brief Add an object to the subsystem
    void addObject(const Object& object) {
        objectState.push_back(object);
    }

    /// @brief Set the derivative function to be used
    template <typename DerivativeFunctor>
    void setDerivative(const DerivativeFunctor& derivativeFn) {

    }

    /// @brief Add an interaction between two subsystems applying to every object
    ///
    /// Let \f$A\f$ be the set of objects in this subsystem, and \f$B\f$ be the set
    /// of objects in the other subsystem. For each pair \f$(a, b) \in A \times B\f$,
    /// the interactor functor should be called and its contribution added to \f$a\f$'s
    /// derivative.
    /// @tparam Interactor Type of objects in the second subsystem that will be interacted with
    /// @tparam Subsystem Type of the second subsystem
    /// @tparam InteractionFunctor Interaction function type
    /// @param subsystem The substem containing objects to interact with
    /// @param interaction The interaction function
    template <typename Interactor, typename Subsystem, typename InteractionFunctor>
    void addInteraction(Subsystem& subsystem, const InteractionFunctor& interaction) {

    }

    /// @brief Add a post-process step to be called on every object after an integration pass
    /// @tparam PostprocessFunctor The functor type
    /// @param postprocess Postprocessing function
    template <typename PostprocessFunctor>
    void addPostprocess(const PostprocessFunctor& postprocess) {

    }

    /// @brief Compute one Runge Kutta step - see base class
    void computeRungeKuttaStep(Float dt, int rkStep) {
    }

    /// @brief Finalize a Runge Kutta pass
    void completeRungeKuttaPass() override {
    }

    /// @brief Return the error estimate from a Runge Kutta pass
    SampleVariance<Float> errorEstimate() override {
    }
};

} // namespace helpers

/// @brief CPU-based physics engine
/// @tparam Float Floating point type
/// @tparam Tableau Butcher tableau to use
template <typename Float = float,
          typename Tableau = typename Tableaux<Float>::DormandPrince>
class CpuPhysicsEngine
    : public PhysicsEngineBase<CpuPhysicsEngine<Float, Tableau>, Float,
                               Tableau> {
    friend class PhysicsEngineBase<CpuPhysicsEngine<Float, Tableau>, Float, Tableau>;
    using Base = PhysicsEngineBase<CpuPhysicsEngine<Float, Tableau>, Float, Tableau>;

    template <typename Object, typename Derivative>
    auto getSubsystem() {
        using SubsystemType =
            helpers::CpuPhysicsSubsystem<Float, Tableau, Object, Derivative>;
        auto ti = std::type_index(typeid(SubsystemType));
        auto it = Base::subsystems.find(ti);
        SubsystemType* subsys;
        if (it == Base::subsystems.end())
            Base::subsystems[ti] = subsys = new SubsystemType();
        else
            subsys = dynamic_cast<SubsystemType*>(it->second);
        return subsys;
    }
};

} // namespace physics
} // namespace hotfish

#endif // INC_HOTFISH_PHYSICS_CPU_HPP
