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
    PhysicsEngine() {}

   public:
    virtual ~PhysicsEngine() {}
    /// @brief Step the engine by `deltaT`
    /// @param deltaT Time interval to advance
    virtual void step(double deltaT) = 0;
};

/// @brief Base class for physics subsystems at a given precision
/// @tparam Float Floating point type
template <typename Float>
class PhysicsSubsystemBase {
   public:
    virtual ~PhysicsSubsystemBase() = default;
    /// @brief Compute one Runge-Kutta step
    ///
    /// Note that this may be called repeatedly with different `dt`; a step
    /// is not considered to have been taken until `completeRungeKuttaStep` has
    /// been called
    virtual void computeRungeKuttaStep(Float dt, int rkStep) = 0;
    /// @brief Complete a step, finalizing changes to the models
    virtual void completeRungeKuttaStep() = 0;
    /// @brief Estimate the error in the current step
    virtual SampleVariance<Float> errorEstimate() = 0;
};

/// @brief Base class for all physics engines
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
        for (auto it : subsystems) it.second->completeRungeKuttaStep();
    }

   public:
    PhysicsEngineBase() : PhysicsEngine() {
        static_assert(Tableau::adaptive,
                      "non-adaptive tableaux not yet implemented");

        subdivideThreshold = Float(1) / (1 << (sizeof(Float) + 6));
        lowErrorThreshold = subdivideThreshold / 8;
        minDeltaT =
            sizeof(Float) < 8 ? Float(1) / (1ul << 20) : Float(1) / (1ul << 48);
        lastDeltaT = 0;
    }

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
};

} // namespace physics
} // namespace hotfish

#endif // INC_PHYSICS_ENGINE_HPP
