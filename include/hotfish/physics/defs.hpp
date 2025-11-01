#ifndef INC_HOTFISH_PHYSICS_DEFS_HPP
#define INC_HOTFISH_PHYSICS_DEFS_HPP

#include <tuple>
#include <typeindex>
#include <type_traits>
#include <unordered_map>

#include <hotfish/platform.hpp>

namespace hotfish {

/// @brief Lerp between two values
/// @tparam Float floating point type
/// @param t value in range [0, 1]
/// @param v0 value when `t == 0`
/// @param v1 value when `t == 1`
/// @return An intermediate value based on `t`
template <typename Float>
inline HOTFISH_CUDASHAREDFN Float lerp(Float t, Float v0, Float v1) {
#ifdef __CUDACC__
    return fma(t, v1, fma(-t, v0, v0));
#else
    return t * v1 + (1 - t) * v0;
#endif
}

/// @brief Conditional that avoids an if statement
/// @tparam Float Floating point type
/// @param condition Boolean indicating which value to select
/// @param ifTrue value if `condition` is `true`
/// @param ifFalse value if `condition` is `false`
/// @return either `ifTrue` or `ifFalse`
template <typename Float>
inline HOTFISH_CUDASHAREDFN Float cond(bool condition, Float ifTrue,
                                       Float ifFalse) {
    Float s = (Float)condition;
    return lerp(s, ifFalse, ifTrue);
}

/// @brief Divide but treat x / 0 as equal to 0
/// @tparam Float Floating point type
/// @param numerator numerator
/// @param denominator denominator
/// @return zero if `denominator` is zero, otherwise `numerator / denominator`
template <typename Float>
inline HOTFISH_CUDASHAREDFN Float safeDivide(Float numerator,
                                             Float denominator) {
    Float s = (Float)(denominator == 0);
    return (numerator * (1 - s)) / (denominator + s);
}

/// @brief Return the square of a number
/// @tparam Float Floating point type
/// @param x number to square
/// @return `x * x`
template <typename Float>
inline HOTFISH_CUDASHAREDFN Float square(Float x) {
    return x * x;
}

/// @brief Collection of tableaux for Runge-Kutta methods
/// @tparam Float Floating point type
template <typename Float = float>
struct Tableaux {
    /// @brief Dormand-Prince Butcher tableau
    struct DormandPrince {
        /// @brief Number of steps in this method
        static constexpr int steps = 7;
        /// @brief Whether this method is adaptive
        static constexpr bool adaptive = true;
        /// @brief The Butcher tableau for the method
        Float tableau[7][7] = {
            {1 / 5.0, 1 / 5.0, 0, 0, 0, 0, 0},
            {3 / 10.0, 3 / 40.0, 9 / 40.0, 0, 0, 0, 0},
            {4 / 5.0, 44 / 45.0, -56 / 15.0, 32 / 9.0, 0, 0, 0},
            {8 / 9.0, 19372 / 6561.0, -25360 / 2187.0, 64448 / 6561.0,
             -212 / 729.0, 0, 0},
            {1.0, 9017 / 3168.0, -355 / 33.0, 46732 / 5247.0, 49 / 176.0,
             -5103 / 18656.0, 0},
            {1.0, 35 / 384.0, 0.0, 500 / 1113.0, 125 / 192.0, -2187 / 6784.0,
             11 / 84.0},

            {5179 / 57600.0, 0.0, 7571 / 16695.0, 393 / 640.0,
             -92097 / 339200.0, 187 / 2100.0, 1 / 40.0},
        };
    };
};

namespace helpers {

/// @brief Infer the return and argument types of a function
/// @tparam T 
template <typename T>
struct MemberInspector {
    template <typename R, typename... A>
    struct FunctionType;

    /// @brief Inferred return type and argument types
    template <typename R, typename... A>
    struct FunctionType<auto (T::*)(A...)->R> {
        /// @brief Return type
        using ReturnType = R;
        /// @brief Argument types
        using Args = std::tuple<A...>;
    };
};

/// @brief Predicate to test whether a structure has an integral-type `objectIndex` member
template <typename T, typename Enabled = void>
struct HasObjectIndex {
    /// @brief `true` if the object has an `objectIndex`
    static constexpr bool value = false;
    /// @brief Sets the `objectIndex` member
    HOTFISH_CUDASHAREDFN inline static void setIndex(T& functor, int index) {}
};

/// @brief Predicate to test whether a structure has an integral-type `objectIndex` member
template <typename T>
struct HasObjectIndex<
    T, std::enable_if_t<std::is_integral_v<decltype(T::objectIndex)>>> {
    /// @brief `true` if the object has an `objectIndex`
    static constexpr bool value = true;
    HOTFISH_CUDASHAREDFN inline static void setIndex(T& functor, int index) {
        functor.objectIndex = index;
    }
};

/// @brief Extracts the `n`th argument type of a functor
/// @tparam Functor Functor type
/// @tparam n Index of the argument to extract
template <int n, typename Functor>
struct FunctorArg {
    /// @brief Invoke method
    using Function = decltype(&Functor::operator());
    /// @brief Function type
    using FunctionType =
        typename MemberInspector<Functor>::template FunctionType<Function>;
    /// @brief Full argument type
    using ArgType = std::tuple_element_t<n, typename FunctionType::Args>;
    /// @brief Bare argument type (without cv qualifiers or reference)
    using ArgTypeBare = typename std::remove_cv<
        typename std::remove_reference<ArgType>::type>::type;
};

/// @brief Functor wrapper for a member `derivative()` method
/// @tparam Object Object type
template <typename Object>
struct MemberDerivativeFunctor {
    /// @brief Type of the derivative
    using Derivative = decltype(std::declval<Object>().derivative());

    /// @brief Return the derivative of the object
    HOTFISH_CUDASHAREDFN Derivative operator()(const Object& obj) {
        return obj.derivative();
    }
};

/// @brief Functor wrapper for a member `interaction` method
/// @tparam Object Object type
/// @tparam Interactor Interactor type
template <typename Object, typename Interactor>
struct MemberInteractionFunctor {
    /// @brief Interaction type
    using Interaction = decltype(std::declval<Object>().interaction(
        std::declval<Interactor>()));

    /// @brief Returns the interaction between an object and an interactor
    /// @param obj The object
    /// @param interactor The interactor
    /// @return The interaction
    HOTFISH_CUDASHAREDFN Interaction operator()(const Object& obj,
                                               const Interactor& interactor) {
        return obj.interaction(interactor);
    }
};

template <typename Object, typename Enabled = void>
struct DerivativeType {};

/// @brief Type trait for an object's derivative type
/// @tparam Object Type of object
template <typename Object>
struct DerivativeType<Object,
                      std::enable_if_t<std::is_class_v<
                          decltype(std::declval<Object>().derivative())>>> {
    /// @brief The derivative type
    using Derivative = decltype(std::declval<Object>().derivative());
};

/// @brief Generic setObjectIndex using a functor
template <typename Functor>
HOTFISH_CUDASHAREDFN inline void setObjectIndex(Functor& fn, size_t i) {
    HasObjectIndex<Functor>::setIndex(fn, i);
}

}  // namespace helpers

/// @brief Aligned cross-device structure that captures the variance of a sample
template <typename Float>
struct SampleVariance {
    /// @brief Sample variance
    Float variance;
    /// @brief Number of samples
    int N;
    /// @brief Padding
    char pad[((sizeof(Float) + sizeof(int) + 15) & ~15ul) -
             (sizeof(Float) + sizeof(int))];

    /// @brief Add two sample variances together
    HOTFISH_CUDASHAREDFN volatile SampleVariance& operator+=(
        const volatile SampleVariance& other) volatile {
        variance += other.variance;
        N = N + other.N;
        return *this;
    }

    /// @brief Add two sample variances together
    HOTFISH_CUDASHAREDFN SampleVariance& operator+=(
        const SampleVariance& other) {
        variance += other.variance;
        N += other.N;
        return *this;
    }

    /// @brief Calculate the population error
    HOTFISH_CUDASHAREDFN Float populationError() const {
        return sqrt(safeDivide(variance, Float(N)));
    }
};

/// @brief Construct a cross-device `SampleVariance` from a variance and a count
/// @tparam Float Floating point type
/// @param variance Sample variance
/// @param N Number of samples
/// @return A `SampleVariance` structure
template <typename Float>
HOTFISH_CUDASHAREDFN SampleVariance<Float> sampleVariance(Float variance,
                                                          int N) {
    return SampleVariance<Float>{.variance = variance, .N = N};
}

/// @brief Calculate the sample variance of a fixed set of samples
/// @return A `SampleVariance` structure
template <typename... Float>
HOTFISH_CUDASHAREDFN auto variance(Float... differences) {
    auto sumSq = (square(differences) + ...);
    return sampleVariance(sumSq, sizeof...(differences));
}

/// @brief Returns the derivative function for a physics object (may be overloaded by user)
///
/// When defining custom physics types, this function should be overloaded, or a member
/// `derivative()` function may be declared.
/// @tparam PhysicsObject Physics object type
/// @return A functor that calculates the object's derivative
template <typename PhysicsObject>
auto derivative() {
    return helpers::MemberDerivativeFunctor<PhysicsObject>();
}

/// @brief Calculates the variance between two object states (may be overloaded by user)
///
/// When defining custom physics types, this function should usually be overloaded
/// @tparam PhysicsObject Physics object type
/// @return A `SampleVariance` structure containing the variance between the two states
template <typename PhysicsObject>
HOTFISH_CUDASHAREDFN auto objectVariance(const PhysicsObject& a,
                                         const PhysicsObject& b) {
    return sampleVariance((a - b) * (a - b), std::size(a));
}

/// @brief Abstract base class for a physics engine
///
/// This class provides a degree of platform-independence, but cannot be customized beyond
/// the built-in physics types. To fully customize the engine, one should instead use
/// `CudaPhysicsEngine` or `CPUPhysicsEngine` and provide codepaths for both cases.
/// The templates have been designed to maximise reuse between platforms.
class PhysicsEngine {
protected:
    PhysicsEngine() {}
public:
    virtual ~PhysicsEngine() {}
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
    /// is not considered to have been taken until `completeRungeKuttaStep` has been called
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
template <typename Implementation,
          typename Float = float,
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
            for (auto it : subsystems)
                it.second->computeRungeKuttaStep(dt, i);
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

} // namespace hotfish

#endif // INC_HOTFISH_PHYSICS_DEFS_HPP
