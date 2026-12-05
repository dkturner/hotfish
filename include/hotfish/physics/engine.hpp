// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Time integration, subsystem configuration, and simulation state management.

#ifndef INC_PHYSICS_ENGINE_HPP
#define INC_PHYSICS_ENGINE_HPP

#include <hotfish/physics/defs.hpp>
#include <hotfish/physics/objects.hpp>

namespace hotfish {
namespace physics {

/// @brief Abstract base class for a physics engine
///
/// This class provides a degree of platform-independence, but cannot be
/// customized beyond the built-in physics types. To fully customize the engine,
/// one should instead use `CudaPhysicsEngine` or `CPUPhysicsEngine` and provide
/// codepaths for both cases. The templates have been designed to maximise reuse
/// between platforms.
class PhysicsEngine {
protected:
    /// Construct the interface for a physics engine.
    PhysicsEngine() {}

public:
    virtual ~PhysicsEngine() {}
    /// @brief Step the engine by `deltaT`
    /// @param deltaT Time interval to advance
    virtual void step(double deltaT) = 0;

    /// @brief Add a rigid body to the simulation
    virtual void addObject(const RigidBody& rigid) = 0;

    /// @brief Create a new physics engine based on hardware support
    /// @param forceCpu If `true`, a CPU-only engine will be created
    /// @return A new physics engine which may be GPU or CPU based
    HOTFISH_PUBLIC static std::unique_ptr<PhysicsEngine> create(bool forceCpu = false);
};

/// @brief Base class for physics subsystems at a given precision
///
/// A physics subsystem deals with a class of objects, and typically makes
/// use of knowledge about their internal state. For example, a rigid body
/// subsystem would queue the appropriate methods to compute their derivatives
/// and update their state. Hotfish makes heavy use of type inference to
/// allow generic subsystems to be written, templated on the state POD.
///
/// Concrete implementations must implement four methods in addition to
/// overriding the pure virtual functions:
/// 1. `template <typename Object> void addObject(const Object& object)`
/// 2. `template <typename DerivativeFunctor>
/// void setDerivative(const DerivativeFunctor& derivativeFn)`
/// 3. `template <typename Interactor, typename Subsystem,
/// typename InteractionFunctor> void addInteraction(Subsystem& subsystem,
/// const InteractionFunctor& interaction)`
/// 4. `template <typename PostprocessFunctor> void addPostprocess(const
/// PostprocessFunctor& postprocess)`
///
/// @see physics
/// @tparam Float Floating point type
template <typename Float>
class PhysicsSubsystemBase {
   public:
    virtual ~PhysicsSubsystemBase() = default;
    /// @brief Compute one Runge-Kutta step
    ///
    /// The implementation should perform a single step of the RK procedure,
    /// keeping the intermediate result for computation at the next step.
    /// No changes should be made to object state until `completeRungeKuttaPass`
    /// is called.
    ///
    /// The outer loop will typically call this method once for each row of the
    /// tableau with a fixed `dt` and then call `errorEstimate`. Note that this
    /// may be done repeatedly with different `dt` as the engine dynamically adapts
    /// the step size.
    ///
    /// @param dt The time interval to advance
    /// @param rkStep Which step of the Runge Kutta tableau to compute
    virtual void computeRungeKuttaStep(Float dt, int rkStep) = 0;
    /// @brief Complete a Runge Kutta pass, finalizing changes to the models
    ///
    /// Implementations should write the current estimate back to the object states.
    virtual void completeRungeKuttaPass() = 0;
    /// @brief Estimate the error in the current step
    ///
    /// 
    virtual SampleVariance<Float> errorEstimate() = 0;
};

/// @brief Base class for all physics engines
///
/// This uses the Curiously Recurring Template pattern to factor out a lot of the
/// boilerplate for a physics engine. Concrete implementations must:
/// 1. Declare the base class a friend
/// 2. Implement `template<typename Object, typename Derivative> auto getSubsystem()`
/// Where subsystems must derive from `PhysicsSubsystemBase<Float>` and correctly
/// implement its API.
///
/// @see PhysicsSubsystemBase
/// @tparam Float Floating point type
/// @tparam Tableau Runge-Kutta Butcher tableau to use
/// @tparam Implementation The concrete type of the implementation (CRT pattern)
template <typename Implementation, typename Float = float,
          typename Tableau = typename Tableaux<Float>::DormandPrince>
class PhysicsEngineBase : public PhysicsEngine {
protected:
    /// @brief Base type of all subsystems
    using SubsystemBase = PhysicsSubsystemBase<Float>;
    /// @brief The current collection of subsystems
    std::unordered_map<std::type_index, SubsystemBase*> subsystems;
    /// @brief Threshold at which step size may be increased
    Float lowErrorThreshold;
    /// @brief Threshold at which the step size must be subdivided
    Float subdivideThreshold;
    /// @brief Minimum delta-t
    Float minDeltaT;
    /// @brief delta-t of the previous step
    Float lastDeltaT;

    /// @brief Calculate one Runge-Kutta step, returning the measured variance
    ///
    /// This may be called multiple times and does not commit the changes;
    /// call `rkCommit()` to complete the step.
    SampleVariance<Float> rkStep(Float dt) {
        for (int i = 0; i < Tableau::steps; ++i) {
            for (auto it : subsystems) it.second->computeRungeKuttaStep(dt, i);
        }
        SampleVariance<Float> var{};
        for (auto it : subsystems) var += it.second->errorEstimate();
        return var;
    }

    /// @brief Commit to the current step
    void rkCommit() {
        for (auto it : subsystems) it.second->completeRungeKuttaPass();
    }



public:
    /// Initialize the engine's step size and simulation state.
    PhysicsEngineBase() : PhysicsEngine() {
        static_assert(Tableau::adaptive,
                      "non-adaptive tableaux not yet implemented");

        subdivideThreshold = Float(1) / (1 << (sizeof(Float) + 6));
        lowErrorThreshold = subdivideThreshold / 8;
        minDeltaT =
            sizeof(Float) < 8 ? Float(1) / (1ul << 20) : Float(1) / (1ul << 48);
        lastDeltaT = 0;
    }

    /// Release the subsystems registered with the engine.
    ~PhysicsEngineBase() override {
        for (auto it : subsystems) delete it.second;
    }

    /// @brief Steps the engine by `deltaT`
    /// @param deltaT Time interval to advance
    void step(double deltaT) override {
        Float progress = 0;
        Float dt = (lastDeltaT == 0 ? Float(deltaT) : lastDeltaT);
        int count = 0;
        while (progress < deltaT) {
            lastDeltaT = dt;
            if (deltaT - progress - dt < lowErrorThreshold)
                dt = deltaT - progress;

            while (true) {
                auto var = rkStep(dt);
                ++count;
                auto err = var.populationError();
                if (err < subdivideThreshold || dt < minDeltaT) {
                    if (err < lowErrorThreshold && lastDeltaT == dt) {
                        dt *= 2;
                        lastDeltaT *= 2;
                    }
                    break;
                }
                dt /= 2;
                lastDeltaT /= 2;
            }
            rkCommit();
            progress += dt;
        }
    }

    /// @brief Add a subsystem for a generic physics object
    /// @tparam Object Object type
    /// @tparam DerivativeFunctor Function to compute derivatives
    /// @param dH 
    template <typename Object, typename DerivativeFunctor>
    void addSubsystem(const DerivativeFunctor& dH) {
        using Derivative = decltype(std::declval<DerivativeFunctor>()(std::declval<Object>()));
        auto subsys = static_cast<Implementation*>(this)->template getSubsystem<Object, Derivative>();
        subsys->setDerivative(dH);
    }

    /// @brief Add an object to the simulation
    /// @tparam Object Object type
    /// @tparam Derivative Derivative type
    /// @param object 
    template <typename Object,
              typename Derivative = typename helpers::DerivativeType<Object>::Derivative>
    void addObject(const Object& object) {
        auto subsys = static_cast<Implementation*>(this)->template getSubsystem<Object, Derivative>();
        subsys->addObject(object);
    }

    /// @brief Add an interaction to the simulation
    /// @tparam InteractionFunctor Function that computes the interaction
    /// @tparam Object Object type
    /// @tparam Derivative Derivative type
    /// @tparam Interactor Type of the interactor
    /// @tparam InteractorDerivative Derivative arising from the interaction
    /// @param interaction 
    template <
        typename InteractionFunctor,
        typename Object = typename helpers::FunctorArg<0, InteractionFunctor>::ArgTypeBare,
        typename Derivative = typename helpers::DerivativeType<Object>::Derivative,
        typename Interactor = typename helpers::FunctorArg<1, InteractionFunctor>::ArgTypeBare,
        typename InteractorDerivative = typename helpers::DerivativeType<Interactor>::Derivative>
    void addInteraction(const InteractionFunctor& interaction) {
        auto subsys = static_cast<Implementation*>(this)->template getSubsystem<Object, Derivative>();
        auto othersys = static_cast<Implementation*>(this)->template getSubsystem<Interactor, InteractorDerivative>();
        subsys->template addInteraction<Object>(*othersys, interaction);
    }

    /// @brief Add a post-process stype
    /// @tparam PostprocessFunctor Function to call for postprocessing
    /// @tparam Object Object types to process
    /// @tparam Derivative Derivative type
    /// @param postprocess 
    template <typename PostprocessFunctor,
              typename Object = typename helpers::FunctorArg<0, PostprocessFunctor>::ArgTypeBare,
              typename Derivative = typename helpers::DerivativeType<Object>::Derivative>
    void addPostprocess(const PostprocessFunctor& postprocess) {
        auto subsys = static_cast<Implementation*>(this)->template getSubsystem<Object, Derivative>();
        subsys->addPostprocess(postprocess);
    }

    void addObject(const RigidBody& rigid) override {
        auto subsys = static_cast<Implementation*>(this)->template getSubsystem<RigidBody, RigidBodyDerivative>();
        subsys->addObject(rigid);
    }
};

} // namespace physics
} // namespace hotfish

#endif // INC_PHYSICS_ENGINE_HPP
