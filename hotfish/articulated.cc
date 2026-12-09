// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "physics_joints.hpp"

#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace hotfish::physics::detail {
namespace {

using namespace tensor;

uint32_t count(size_t size) {
    if (size >= noBody)
        throw std::length_error("articulated model exceeds 32-bit indexing");
    return uint32_t(size);
}

template<class Item, class Read>
Expr indices(std::span<const Item> items, Read read) {
    std::vector<uint32_t> data;
    data.reserve(items.size());
    for (const auto& item : items)
        data.push_back(read(item));
    return constant({count(items.size())}, data);
}

template<class Item, class Read>
Expr scalars(std::span<const Item> items, Read read) {
    std::vector<float> data;
    data.reserve(items.size());
    for (const auto& item : items)
        data.push_back(float(read(item)));
    return constant({count(items.size()), 1}, data);
}

template<class Item, class Read>
Expr vectors(std::span<const Item> items, Read read) {
    std::vector<float> data;
    data.reserve(3 * items.size());
    for (const auto& item : items) {
        const auto v = read(item);
        data.insert(data.end(), v.begin(), v.end());
    }
    return constant({count(items.size()), 1, 3}, data);
}

Expr component(const Expr& v, uint32_t i) { return select(v, 2, i); }
Expr expand(const Expr& x) { return unsqueeze(x, 2); }
Expr xyz(const Expr& x, const Expr& y, const Expr& z) { return stack(std::array{x, y, z}); }
Expr dot(const Expr& a, const Expr& b) { return sum(a * b, 2); }

Expr cross(const Expr& a, const Expr& b) {
    const auto ax = component(a, 0), ay = component(a, 1), az = component(a, 2);
    const auto bx = component(b, 0), by = component(b, 1), bz = component(b, 2);
    return xyz(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
}

struct Basis {
    Expr x, y, z;

    Expr transform(const Expr& local) const {
        return x * expand(component(local, 0)) + y * expand(component(local, 1)) + z * expand(component(local, 2));
    }

    Expr inverseTransform(const Expr& world) const { return xyz(dot(x, world), dot(y, world), dot(z, world)); }
};

Basis basis(const Expr& q) {
    const auto x = component(q, 0), y = component(q, 1), z = component(q, 2), w = component(q, 3);
    const auto xx = x * x, yy = y * y, zz = z * z;
    const auto xy = x * y, xz = x * z, yz = y * z;
    const auto wx = w * x, wy = w * y, wz = w * z;
    return {materialize(xyz(1.f - 2.f * (yy + zz), 2.f * (xy + wz), 2.f * (xz - wy))),
            materialize(xyz(2.f * (xy - wz), 1.f - 2.f * (xx + zz), 2.f * (yz + wx))),
            materialize(xyz(2.f * (xz + wy), 2.f * (yz - wx), 1.f - 2.f * (xx + yy)))};
}

Expr clip(const Expr& value, const Expr& lo, const Expr& hi) {
    return 0.f - maximum(0.f - hi, 0.f - maximum(lo, value));
}

struct JointGeometry {
    Expr a, b, pivot, delta, axis, angularError, coordinate, hinge, slider;
};

JointGeometry jointGeometry(std::span<const JointDefinition> joints, const Expr& positions, const Expr& rotations) {
    const auto endsA = indices(joints, [](const auto& j) { return j.parent; });
    const auto endsB = indices(joints, [](const auto& j) { return j.child; });
    // An out-of-range parent gathers zeros, which gives the origin and identity basis of the world frame.
    const auto frameA = basis(gather(rotations, endsA)), frameB = basis(gather(rotations, endsB));
    const auto pointA = gather(positions, endsA) + frameA.transform(vectors(joints, [](const auto& j) { return j.a.anchor; }));
    const auto pointB = materialize(gather(positions, endsB) + frameB.transform(vectors(joints, [](const auto& j) { return j.b.anchor; })));
    const auto delta = materialize(pointB - pointA);
    const auto axisA = materialize(frameA.transform(vectors(joints, [](const auto& j) { return j.a.axis; })));
    const auto axisB = materialize(frameB.transform(vectors(joints, [](const auto& j) { return j.b.axis; })));
    const auto refA = materialize(frameA.transform(vectors(joints, [](const auto& j) { return j.a.reference; })));
    const auto refB = materialize(frameB.transform(vectors(joints, [](const auto& j) { return j.b.reference; })));
    const auto hinge = scalars(joints, [](const auto& j) { return j.type == JointType::hinge; });
    const auto slider = scalars(joints, [](const auto& j) { return j.type == JointType::slider; });
    const auto axisError = cross(axisA, axisB);
    const auto rotationError = .5f * (axisError + cross(refA, refB) + cross(cross(axisA, refA), cross(axisB, refB)));
    const auto sine = dot(axisA, cross(refA, refB)), cosine = dot(refA, refB);
    const auto zeroAngle = less(sine * sine + cosine * cosine, 1e-12f);
    const auto angle = atan2(sine, cosine + zeroAngle);
    return {endsA, endsB, pointB, delta, axisA,
            materialize(expand(hinge) * axisError + expand(1.f - hinge) * rotationError),
            materialize(hinge * angle + slider * dot(axisA, delta)), hinge, slider};
}

struct Velocities {
    Expr centers, linear, angular;

    Expr at(const Expr& body, const Expr& point) const {
        return gather(linear, body) + cross(gather(angular, body), point - gather(centers, body));
    }
};

struct Wrenches {
    Expr force{0.f}, torque{0.f};

    void addPair(const Expr& a, const Expr& b, const Expr& point, const Expr& centers,
                 const Expr& applied, const Expr& couple, uint32_t bodies) {
        const auto f = materialize(applied);
        const auto torqueA = cross(point - gather(centers, a), f) + couple;
        const auto torqueB = cross(point - gather(centers, b), f) + couple;
        force = force + scatter_sum(a, f, bodies) - scatter_sum(b, f, bodies);
        torque = torque + scatter_sum(a, torqueA, bodies) - scatter_sum(b, torqueB, bodies);
    }
};

void addJointWrenches(Wrenches& result, std::span<const JointDefinition> joints, const Expr& positions,
                      const Expr& rotations, const Velocities& velocity, const std::optional<Expr>& actions,
                      const Expr& inverseMass, const Expr& angularMobility, float dt) {
    if (joints.empty()) return;
    const auto j = jointGeometry(joints, positions, rotations);
    const auto relative = materialize(velocity.at(j.b, j.pivot) - velocity.at(j.a, j.pivot));
    const auto spin = materialize(gather(velocity.angular, j.b) - gather(velocity.angular, j.a));
    const auto rate = materialize(j.hinge * dot(j.axis, spin) + j.slider * dot(j.axis, relative));
    constexpr float unlimited = std::numeric_limits<float>::max();
    const auto lower = scalars(joints, [](const auto& def) { return def.limits ? (*def.limits)[0] : -unlimited; });
    const auto upper = scalars(joints, [](const auto& def) { return def.limits ? (*def.limits)[1] : unlimited; });
    const auto limitError = j.coordinate - clip(j.coordinate, lower, upper);
    const auto limitSpeed = less(0.f, limitError * rate) * rate;
    const auto stiffness = scalars(joints, [](const auto& def) { return def.settings.stiffness; });
    const auto damping = scalars(joints, [](const auto& def) { return def.settings.damping; });
    const auto angularStiffness = scalars(joints, [](const auto& def) { return def.settings.angularStiffness; });
    const auto angularDamping = scalars(joints, [](const auto& def) { return def.settings.angularDamping; });
    Expr motor(0.f);
    if (actions) {
        const auto control = gather(*actions, indices(joints, [](const auto& def) { return def.motor; }));
        motor = scalars(joints, [](const auto& def) { return def.maxEffort; }) * clip(control, -1.f, 1.f);
    }
    const auto angular = gather(angularMobility, j.a) + gather(angularMobility, j.b);
    const auto linearMobility = [&](const Expr& body) {
        const auto arm = j.pivot - gather(velocity.centers, body);
        return gather(inverseMass, body) + dot(arm, arm) * gather(angularMobility, body);
    };
    const auto linear = linearMobility(j.a) + linearMobility(j.b);
    const auto linearScale = expand(1.f + dt * (damping + dt * stiffness) * linear);
    const auto angularScale = expand(1.f + dt * (angularDamping + dt * angularStiffness) * angular);
    const auto linearSpring = expand(stiffness) * j.delta + expand(damping) * relative + j.axis * expand(j.slider *
        (stiffness * (limitError - j.coordinate) + damping * (limitSpeed - rate)));
    const auto angularSpring = expand(angularStiffness) * j.angularError + expand(angularDamping) * spin +
        j.axis * expand(j.hinge * (angularStiffness * limitError + angularDamping * (limitSpeed - rate)));
    const auto force = linearSpring / linearScale - j.axis * expand(j.slider * motor);
    const auto torque = angularSpring / angularScale - j.axis * expand(j.hinge * motor);
    result.addPair(j.a, j.b, j.pivot, velocity.centers, force, materialize(torque), positions.shape()[0]);
}

enum class Surface : unsigned { plane, sphere, box, sdf };

struct ContactProbe {
    uint32_t source, target;
    Vec3 point, halfSize;
    float radius, targetRadius, friction, weight, margin;
    bool localPoint = true;
};

struct GridProbes {
    const geom::SignedDistanceField* field;
    std::vector<ContactProbe> points;
};

struct Probes {
    std::array<std::vector<ContactProbe>, 3> primitive;
    std::vector<GridProbes> grids;
};

Probes contactProbes(std::span<const RigidDefinition> bodies, std::span<const JointDefinition> joints) {
    Probes result;
    std::unordered_map<const geom::SignedDistanceField*, std::vector<Vec3>> samples;
    const auto n = count(bodies.size());
    const auto add = [&](uint32_t a, uint32_t b, Surface surface) {
        const auto& src = bodies[a];
        const auto& dst = bodies[b];
        const auto* targetBox = std::get_if<Box>(&dst.collider);
        const auto* targetSphere = std::get_if<Sphere>(&dst.collider);
        const auto* targetField = std::get_if<SDFCollider>(&dst.collider);
        const auto* sourceField = std::get_if<SDFCollider>(&src.collider);
        const auto half = targetBox ? Vec3{.5f * targetBox->size[0], .5f * targetBox->size[1], .5f * targetBox->size[2]}
                                    : Vec3{};
        ContactProbe probe{a, b, {}, half, 0, targetSphere ? targetSphere->radius : 0.f,
                           std::sqrt(src.contact.friction) * std::sqrt(dst.contact.friction), 1.f,
                           std::max(sourceField ? sourceField->margin() : 0.f, targetField ? targetField->margin() : 0.f)};
        auto& probes = [&]() -> std::vector<ContactProbe>& {
            if (!targetField) return result.primitive[unsigned(surface)];
            const auto* grid = &targetField->field();
            const auto it = std::ranges::find(result.grids, grid, &GridProbes::field);
            if (it != result.grids.end()) return it->points;
            return result.grids.emplace_back(GridProbes{grid, {}}).points;
        }();
        if (const auto* sphere = std::get_if<Sphere>(&src.collider)) {
            probe.localPoint = false;
            if (!targetField) {
                probe.radius = sphere->radius;
                probes.push_back(probe);
            } else {
                probe.weight = .25f;
                for (int x : {-1, 0, 1})
                    for (int y : {-1, 0, 1})
                        for (int z : {-1, 0, 1}) {
                            if (!x && !y && !z) continue;
                            const float scale = sphere->radius / std::sqrt(float(x*x + y*y + z*z));
                            probe.point = {x * scale, y * scale, z * scale};
                            probes.push_back(probe);
                        }
            }
        } else if (const auto* box = std::get_if<Box>(&src.collider)) {
            const auto size = box->size;
            const bool plane = surface == Surface::plane;
            probe.weight = plane ? .25f : .125f;
            for (int x : {-1, 0, 1})
                for (int y : {-1, 0, 1})
                    for (int z : {-1, 0, 1}) {
                        if (plane ? (!x || !y || !z) : (!x && !y && !z)) continue;
                        probe.point = {.5f * x * size[0], .5f * y * size[1], .5f * z * size[2]};
                        probes.push_back(probe);
                    }
        } else if (sourceField) {
            const auto* grid = &sourceField->field();
            auto [it, fresh] = samples.try_emplace(grid);
            if (fresh) it->second = surfaceSamples(*grid);
            probe.weight = .25f;
            for (const auto& point : it->second) {
                probe.point = point;
                probes.push_back(probe);
            }
        }
    };
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            if (bodies[i].motion != Motion::dynamic && bodies[j].motion != Motion::dynamic)
                continue;
            if (std::ranges::any_of(joints, [&](const auto& def) {
                return !def.settings.collideConnected && ((def.parent == i && def.child == j) || (def.parent == j && def.child == i));
            })) continue;
            const auto& a = bodies[i].collider;
            const auto& b = bodies[j].collider;
            if (std::holds_alternative<Plane>(a)) add(j, i, Surface::plane);
            else if (std::holds_alternative<Plane>(b)) add(i, j, Surface::plane);
            else if (std::holds_alternative<SDFCollider>(a) || std::holds_alternative<SDFCollider>(b)) {
                if (std::holds_alternative<SDFCollider>(a)) add(j, i, Surface::sdf);
                if (std::holds_alternative<SDFCollider>(b)) add(i, j, Surface::sdf);
            }
            else if (std::holds_alternative<Sphere>(a) && std::holds_alternative<Sphere>(b)) add(i, j, Surface::sphere);
            else {
                if (std::holds_alternative<Box>(b)) add(i, j, Surface::box);
                if (std::holds_alternative<Box>(a)) add(j, i, Surface::box);
            }
        }
    }
    return result;
}

struct Distance { Expr value, normal; Expr inside{1.f}; };

Distance boxDistance(const Expr& point, const Expr& half, const Basis& frame) {
    const auto local = materialize(frame.inverseTransform(point));
    const auto signs = 1.f - 2.f * less(local, 0.f);
    const auto d = materialize(maximum(local, 0.f - local) - half);
    const auto outside = materialize(maximum(0.f, d));
    const auto extent = norm(outside, 2);
    const auto x = component(d, 0), y = component(d, 1), z = component(d, 2);
    const auto pickX = (1.f - less(x, y)) * (1.f - less(x, z));
    const auto pickY = (1.f - pickX) * (1.f - less(y, z));
    const auto axes = xyz(pickX, pickY, (1.f - pickX) - pickY);
    const auto exterior = expand(less(0.f, extent));
    const auto direction = signs * (exterior * outside / expand(maximum(1e-8f, extent)) + (1.f - exterior) * axes);
    return {extent - maximum(0.f, 0.f - maximum(x, maximum(y, z))), frame.transform(direction)};
}

Distance fieldDistance(const Expr& point, const Basis& frame, const geom::SignedDistanceField& field) {
    const auto [nx, ny, nz] = field.size();
    const auto origin = field.origin();
    const auto local = frame.inverseTransform(point);
    const auto spacing = field.voxelSize();
    const auto location = materialize((local - constant({3}, Vec3{origin.x, origin.y, origin.z})) / spacing);
    const auto end = constant({3}, Vec3{float(nx - 1), float(ny - 1), float(nz - 1)});
    const auto clipped = materialize(clip(location, 0.f, end));
    const auto cell = materialize(clip(floor(clipped), 0.f, end - 1.f));
    const auto fraction = materialize(clipped - cell);
    const auto u = component(fraction, 0), v = component(fraction, 1), w = component(fraction, 2);
    const auto grid = constant({count(field.values().size())}, field.values());
    const auto at = [&](float x, float y, float z) {
        return materialize(gather(grid, grid_index(cell + constant({3}, Vec3{x, y, z}), nx, ny)));
    };
    const auto a = at(0, 0, 0), b = at(1, 0, 0), c = at(0, 1, 0), d = at(1, 1, 0);
    const auto e = at(0, 0, 1), f = at(1, 0, 1), g = at(0, 1, 1), h = at(1, 1, 1);
    const auto blend = [](const Expr& a, const Expr& b, const Expr& t) { return a + (b - a) * t; };
    const auto bottom = blend(blend(a, b, u), blend(c, d, u), v);
    const auto top = blend(blend(e, f, u), blend(g, h, u), v);
    const auto gradient = materialize(xyz(blend(blend(b - a, d - c, v), blend(f - e, h - g, v), w),
        blend(blend(c - a, d - b, u), blend(g - e, h - f, u), w), top - bottom) / spacing);
    const auto length = norm(gradient, 2);
    const auto bounded = 1.f - (less(location, 0.f) + less(end, location));
    const auto valid = component(bounded, 0) * component(bounded, 1) * component(bounded, 2) * less(1e-8f, length);
    return {blend(bottom, top, w), frame.transform(gradient / expand(maximum(1e-8f, length))), valid};
}

Distance probeDistance(Surface surface, const Expr& point, const Expr& rotations, const Expr& b,
                       std::span<const ContactProbe> probes, const geom::SignedDistanceField* field) {
    if (surface == Surface::sphere) {
        const auto length = norm(point, 2);
        const auto active = expand(less(1e-8f, length));
        const auto up = constant({3}, Vec3{0, 0, 1});
        return {length - scalars(probes, [](const auto& p) { return p.targetRadius; }),
                active * point / expand(maximum(1e-8f, length)) + (1.f - active) * up};
    }
    const auto rotation = basis(gather(rotations, b));
    if (surface == Surface::plane)
        return {dot(point, rotation.z), rotation.z};
    if (field)
        return fieldDistance(point, rotation, *field);
    return boxDistance(point, vectors(probes, [](const auto& p) { return p.halfSize; }), rotation);
}

void addContacts(Wrenches& result, std::span<const RigidDefinition> bodies, std::span<const JointDefinition> joints,
                 const Expr& positions, const Expr& rotations, const Velocities& velocity,
                 RigidContactSettings contact, const Expr& frictionScale) {
    const auto groups = contactProbes(bodies, joints);
    const auto solve = [&](Surface surface, std::span<const ContactProbe> probes, const geom::SignedDistanceField* field = nullptr) {
        if (probes.empty()) return;
        const auto a = indices(probes, [](const auto& p) { return p.source; });
        const auto b = indices(probes, [](const auto& p) { return p.target; });
        const auto local = vectors(probes, [](const auto& p) { return p.localPoint ? p.point : Vec3{}; });
        const auto offset = vectors(probes, [](const auto& p) { return p.localPoint ? Vec3{} : p.point; });
        // Sphere surface probes stay aligned to world axes when the collider spins.
        const auto sample = materialize(gather(positions, a) + basis(gather(rotations, a)).transform(local) + offset);
        const auto query = probeDistance(surface, sample - gather(positions, b), rotations, b, probes, field);
        const auto radius = scalars(probes, [](const auto& p) { return p.radius; });
        const auto gap = materialize(query.value - radius);
        const auto normal = materialize(query.normal);
        const auto point = materialize(sample - normal * expand(radius + .5f * gap));
        const auto relative = materialize(velocity.at(a, point) - velocity.at(b, point));
        const auto speed = dot(relative, normal);
        const auto tangent = materialize(relative - normal * expand(speed));
        const auto margin = scalars(probes, [](const auto& p) { return p.margin; });
        const auto depth = maximum(0.f, margin - gap);
        const float smoothing = contact.normalSmoothing;
        const auto depthSquared = depth * depth;
        const auto pressure = materialize(query.inside * scalars(probes, [](const auto& p) { return p.weight; }) *
            (contact.stiffness * depthSquared / (depth + smoothing) +
             contact.damping * maximum(0.f, 0.f - speed) * depthSquared / (depthSquared + smoothing * smoothing)));
        const auto friction = scalars(probes, [](const auto& p) { return p.friction; }) * maximum(0.f, frictionScale);
        const auto frictionDenominator = sqrt(dot(tangent, tangent) + contact.slipSpeed * contact.slipSpeed);
        const auto force = expand(pressure) * (normal - tangent * expand(friction / frictionDenominator));
        result.addPair(a, b, point, velocity.centers, force, Expr(0.f), count(bodies.size()));
    };
    for (unsigned i = 0; i < groups.primitive.size(); ++i)
        solve(Surface(i), groups.primitive[i]);
    for (const auto& grid : groups.grids)
        solve(Surface::sdf, grid.points, grid.field);
}

void checkState(size_t bodies, const Expr& p, const Expr& q) {
    const auto& shape = p.shape();
    if (!bodies || shape.size() != 3 || shape[0] != bodies || shape[2] != 3 || p.dtype() != DType::float32 ||
        q.shape() != Shape{count(bodies), shape[1], 4} || q.dtype() != DType::float32)
        throw std::invalid_argument("rigid origins and XYZW rotations require float32 shapes (bodies, batch, 3) and (bodies, batch, 4)");
}

glm::dmat3 inertia(const RigidDefinition& body) {
    if (body.motion != Motion::dynamic) return glm::dmat3(1);
    const auto [x, y, z] = body.mass.inertia;
    const auto [xy, xz, yz] = body.mass.inertiaProducts;
    return {x, xy, xz, xy, y, yz, xz, yz, z};
}

Basis inertiaBasis(std::span<const RigidDefinition> bodies, bool inverse) {
    const auto column = [&](int axis) {
        return vectors(bodies, [&](const auto& body) {
            const auto i = inertia(body);
            const auto v = (inverse ? glm::inverse(i) : i)[axis];
            return Vec3{float(v.x), float(v.y), float(v.z)};
        });
    };
    return {column(0), column(1), column(2)};
}

} // namespace

std::vector<Vec3> surfaceSamples(const geom::SignedDistanceField& field) {
    const auto mesh = field.toMesh(0);
    if (mesh.numVertices() == 0) return {};
    const auto* begin = mesh.positions();
    const auto* end = begin + mesh.numVertices();
    std::vector<Vec3> samples;
    for (int x : {-1, 0, 1})
        for (int y : {-1, 0, 1})
            for (int z : {-1, 0, 1}) {
                if (!x && !y && !z) continue;
                const auto project = [=](auto p) { return p.x * x + p.y * y + p.z * z; };
                const auto* p = std::max_element(begin, end, [&](auto a, auto b) { return project(a) < project(b); });
                const Vec3 point{p->x, p->y, p->z};
                if (std::ranges::find(samples, point) == samples.end())
                    samples.push_back(point);
            }
    return samples;
}

std::array<Expr, 4> rigidStep(std::span<const RigidDefinition> bodies, std::span<const JointDefinition> joints,
    uint32_t motors, Vec3 gravity, const Expr& positions, const Expr& orientations, const Expr& linearVelocity,
    const Expr& angularVelocity, const std::optional<Expr>& actions, float dt, RigidContactSettings contact,
    const std::optional<Expr>& frictionScale) {
    checkState(bodies.size(), positions, orientations);
    for (const auto* v : {&linearVelocity, &angularVelocity})
        if (v->shape() != positions.shape() || v->dtype() != DType::float32)
            throw std::invalid_argument("rigid velocities must match the float32 origin tensor shape");
    const auto batch = positions.shape()[1];
    if (bool(actions) != (motors != 0) ||
        (actions && (actions->shape() != Shape{motors, batch} || actions->dtype() != DType::float32)))
        throw std::invalid_argument("rigid actions must have float32 shape (motors, batch) and are omitted for passive models");
    for (float value : {dt, contact.stiffness, contact.normalSmoothing, contact.slipSpeed})
        if (!(value > 0.f) || !std::isfinite(value))
            throw std::invalid_argument("rigid timestep, contact stiffness, smoothing and slip speed must be positive and finite");
    if (!(contact.damping >= 0.f) || !std::isfinite(contact.damping))
        throw std::invalid_argument("rigid contact damping must be nonnegative and finite");
    if (frictionScale && ((!frictionScale->shape().empty() && frictionScale->shape() != Shape{batch}) ||
                          frictionScale->dtype() != DType::float32))
        throw std::invalid_argument("rigid friction scale must be a float32 scalar or one value per environment");

    const auto rotation = basis(orientations);
    const auto localCenters = vectors(bodies, [](const auto& body) { return body.mass.center; });
    const auto centers = materialize(positions + rotation.transform(localCenters));
    const auto moving = expand(scalars(bodies, [](const auto& body) { return body.motion != Motion::stationary; }));
    const auto dynamic = expand(scalars(bodies, [](const auto& body) { return body.motion == Motion::dynamic; }));
    const Velocities velocity{centers, materialize(moving * linearVelocity), materialize(moving * angularVelocity)};
    const auto inverseMass = scalars(bodies, [](const auto& body) {
        return body.motion == Motion::dynamic ? 1.f / body.mass.mass : 0.f;
    });
    Wrenches wrenches;
    if (!joints.empty())
        addJointWrenches(wrenches, joints, positions, orientations, velocity, actions,
                          inverseMass, scalars(bodies, inverseInertiaBound), dt);
    addContacts(wrenches, bodies, joints, positions, orientations, velocity, contact, frictionScale.value_or(Expr(1.f)));

    const auto force = materialize(wrenches.force);
    // Make the torque a vector even for a contact-free model with no joints.
    const auto torque = materialize(wrenches.torque + constant({3}, Vec3{}));
    const auto nextLinear = materialize(linearVelocity + dt * (dynamic * constant({3}, gravity) + expand(inverseMass) * force));
    const auto localSpin = materialize(rotation.inverseTransform(angularVelocity));
    const auto momentum = materialize(inertiaBasis(bodies, false).transform(localSpin));
    const auto localTorque = rotation.inverseTransform(torque) - cross(localSpin, momentum);
    const auto nextAngular = materialize(angularVelocity + dt * dynamic * rotation.transform(inertiaBasis(bodies, true).transform(localTorque)));

    const auto imaginary = materialize(xyz(component(orientations, 0), component(orientations, 1), component(orientations, 2)));
    const auto real = component(orientations, 3);
    const auto spin = materialize(dynamic * nextAngular);
    const auto derivative = materialize(expand(real) * spin + cross(spin, imaginary));
    const auto dq = stack(std::array{component(derivative, 0), component(derivative, 1), component(derivative, 2), 0.f - dot(spin, imaginary)});
    const auto updated = materialize(orientations + (.5f * dt) * dq);
    const auto nextRotation = materialize(updated / expand(maximum(1e-8f, norm(updated, 2))));
    const auto nextOrigin = positions + dynamic * (dt * nextLinear + rotation.transform(localCenters) -
                                                   basis(nextRotation).transform(localCenters));
    return {nextOrigin, orientations + dynamic * (nextRotation - orientations), nextLinear, nextAngular};
}

Expr jointCoordinates(size_t bodyCount, std::span<const JointDefinition> joints,
                      const Expr& positions, const Expr& orientations) {
    checkState(bodyCount, positions, orientations);
    if (joints.empty())
        throw std::invalid_argument("joint coordinates require at least one joint");
    return jointGeometry(joints, positions, orientations).coordinate;
}

} // namespace hotfish::physics::detail
