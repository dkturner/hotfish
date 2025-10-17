#include "marionette_physics.hpp"

namespace hotfish {
namespace scene {


struct Marionette::impl {

};

HOTFISH_PUBLIC Marionette::Marionette() : pImpl(std::make_unique<impl>()) {}
HOTFISH_PUBLIC Marionette::~Marionette() {}

}  // namespace scene
}  // namespace hotfish
