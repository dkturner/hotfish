#include "marionette_physics.hpp"

struct Marionette::impl {

};

HOTFISH_PUBLIC Marionette::Marionette() : pImpl(std::make_unique<impl>()) {}
HOTFISH_PUBLIC Marionette::~Marionette() {}
