#ifndef INC_HOTFISH_PHYSICS_CPU_HPP
#define INC_HOTFISH_PHYSICS_CPU_HPP

namespace hotfish {
namespace physics {

namespace helpers {

template <typename Float, typename Tableau, typename Object,
          typename Derivative>
class CpuPhysicsSubsystem : public PhysicsSubsystemBase<Float> {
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
