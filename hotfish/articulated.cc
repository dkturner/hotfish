// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "physics_joints.hpp"

#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>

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

Expr component(const Expr& v, uint32_t i) { return select(v, uint32_t(v.shape().size() - 1), i); }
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

Expr advanceOrientation(const Expr& orientations, const Expr& spin, float dt) {
    const auto imaginary = materialize(xyz(component(orientations, 0), component(orientations, 1), component(orientations, 2)));
    const auto real = component(orientations, 3);
    const auto derivative = materialize(expand(real) * spin + cross(spin, imaginary));
    const auto dq = stack(std::array{component(derivative, 0), component(derivative, 1), component(derivative, 2), 0.f - dot(spin, imaginary)});
    const auto updated = materialize(orientations + (.5f * dt) * dq);
    return materialize(updated / expand(maximum(1e-8f, norm(updated, 2))));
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
    uint32_t patch = noBody;
};

struct GridProbes {
    const geom::SignedDistanceField* field;
    std::vector<ContactProbe> points;
};

struct Probes {
    std::array<std::vector<ContactProbe>, 3> primitive;
    std::array<std::vector<ContactProbe>, 3> sampled;
    std::vector<GridProbes> grids;
    uint32_t patches = 0;
};

Probes contactProbes(std::span<const RigidDefinition> bodies, std::span<const BodyPair> exclusions) {
    Probes result;
    const auto n = count(bodies.size());
    const auto add = [&](uint32_t a, uint32_t b, Surface surface, uint32_t patch = noBody) {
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
        probe.patch = patch;
        auto& probes = [&]() -> std::vector<ContactProbe>& {
            if (!targetField) return (sourceField ? result.sampled : result.primitive)[unsigned(surface)];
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
                probe.weight = 4 * std::numbers::pi_v<float> * sphere->radius * sphere->radius / 26;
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
            if (targetField) {
                const auto [x, y, z] = size;
                probe.weight = 2 * (x*y + y*z + z*x) / 26;
            }
            for (int x : {-1, 0, 1})
                for (int y : {-1, 0, 1})
                    for (int z : {-1, 0, 1}) {
                        if (plane ? (!x || !y || !z) : (!x && !y && !z)) continue;
                        probe.point = {.5f * x * size[0], .5f * y * size[1], .5f * z * size[2]};
                        probes.push_back(probe);
                    }
        } else if (sourceField) {
            for (const auto& sample : sourceField->surfaceSamples()) {
                probe.point = sample.point;
                probe.weight = sample.weight;
                probes.push_back(probe);
            }
        }
    };
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            if (bodies[i].motion != Motion::dynamic && bodies[j].motion != Motion::dynamic)
                continue;
            if (std::ranges::binary_search(exclusions, BodyPair{i, j}))
                continue;
            const auto& a = bodies[i].collider;
            const auto& b = bodies[j].collider;
            if (std::holds_alternative<SDFCollider>(a) || std::holds_alternative<SDFCollider>(b)) {
                // Sample both directions. An SDF feature can touch the middle
                // of an analytic face without touching any of its probes.
                const auto patch = result.patches++;
                const auto against = [&](uint32_t source, uint32_t target) {
                    if (std::holds_alternative<Plane>(bodies[source].collider)) return;
                    const auto& shape = bodies[target].collider;
                    const auto surface = std::holds_alternative<SDFCollider>(shape) ? Surface::sdf :
                        std::holds_alternative<Plane>(shape) ? Surface::plane :
                        std::holds_alternative<Box>(shape) ? Surface::box : Surface::sphere;
                    add(source, target, surface, patch);
                };
                against(i, j);
                against(j, i);
            }
            else if (std::holds_alternative<Plane>(a)) add(j, i, Surface::plane);
            else if (std::holds_alternative<Plane>(b)) add(i, j, Surface::plane);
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

Distance sphereDistance(const Expr& point, const Expr& radius) {
    const auto length = norm(point, 2);
    const auto active = expand(less(1e-8f, length));
    const auto up = constant({3}, Vec3{0, 0, 1});
    return {length - radius, active * point / expand(maximum(1e-8f, length)) + (1.f - active) * up};
}

Distance probeDistance(Surface surface, const Expr& point, const Expr& rotations, const Expr& b,
                       std::span<const ContactProbe> probes, const geom::SignedDistanceField* field) {
    if (surface == Surface::sphere)
        return sphereDistance(point, scalars(probes, [](const auto& p) { return p.targetRadius; }));
    const auto rotation = basis(gather(rotations, b));
    if (surface == Surface::plane)
        return {dot(point, rotation.z), rotation.z};
    if (field)
        return fieldDistance(point, rotation, *field);
    return boxDistance(point, vectors(probes, [](const auto& p) { return p.halfSize; }), rotation);
}

Expr contactForce(const Expr& gap, const Expr& normal, const Expr& relative, const Expr& margin,
                  const Expr& weight, const Expr& friction, RigidContactSettings contact) {
    const auto speed = dot(relative, normal);
    const auto tangent = materialize(relative - normal * expand(speed));
    const auto depth = maximum(0.f, margin - gap);
    const float smoothing = contact.normalSmoothing;
    const auto depthSquared = depth * depth;
    const auto pressure = materialize(weight * (contact.stiffness * depthSquared / (depth + smoothing) +
        contact.damping * maximum(0.f, 0.f - speed) * depthSquared / (depthSquared + smoothing * smoothing)));
    const auto frictionDenominator = sqrt(dot(tangent, tangent) + contact.slipSpeed * contact.slipSpeed);
    return expand(pressure) * (normal - tangent * expand(friction / frictionDenominator));
}

void addContacts(Wrenches& result, std::span<const RigidDefinition> bodies, std::span<const BodyPair> exclusions,
                 const Expr& positions, const Expr& rotations, const Velocities& velocity,
                 RigidContactSettings contact, const Expr& frictionScale) {
    const auto groups = contactProbes(bodies, exclusions);
    struct Response { Expr a, b, point, force, patch, area; };
    std::vector<Response> responses;
    Expr totals(0.f);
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
        const auto margin = scalars(probes, [](const auto& p) { return p.margin; });
        const auto weight = query.inside * scalars(probes, [](const auto& p) { return p.weight; });
        const auto friction = scalars(probes, [](const auto& p) { return p.friction; }) * maximum(0.f, frictionScale);
        if (probes.front().patch == noBody) {
            const auto force = contactForce(gap, normal, relative, margin, weight, friction, contact);
            result.addPair(a, b, point, velocity.centers, force, Expr(0.f), count(bodies.size()));
            return;
        }
        // Normalize the active contact area per SDF pair and environment.
        // Ramp in new samples smoothly to avoid jumps when a patch grows.
        const auto patch = indices(probes, [](const auto& p) { return p.patch; });
        const auto depth = maximum(0.f, margin - gap) / contact.normalSmoothing;
        const auto area = materialize(weight * depth * depth);
        totals = totals + scatter_sum(patch, area, groups.patches);
        const auto force = contactForce(gap, normal, relative, margin, Expr(1.f), friction, contact);
        responses.push_back({a, b, point, force, patch, area});
    };
    for (unsigned i = 0; i < groups.primitive.size(); ++i)
        solve(Surface(i), groups.primitive[i]);
    for (unsigned i = 0; i < groups.sampled.size(); ++i)
        solve(Surface(i), groups.sampled[i]);
    for (const auto& grid : groups.grids)
        solve(Surface::sdf, grid.points, grid.field);
    for (const auto& r : responses) {
        const auto area = gather(totals, r.patch);
        const auto weight = r.area / where(less(0.f, area), area, 1.f);
        result.addPair(r.a, r.b, r.point, velocity.centers, expand(weight) * r.force, Expr(0.f), count(bodies.size()));
    }
}

void softReaction(Wrenches& rigid, const Expr& ids, const Expr& point, const Expr& force,
                  const Expr& centers, uint32_t bodyCount) {
    rigid.force = rigid.force - scatter_sum(ids, force, bodyCount);
    rigid.torque = rigid.torque - scatter_sum(ids, cross(point - gather(centers, ids), force), bodyCount);
}

Expr softContact(Wrenches& rigid, std::span<const RigidDefinition> bodies, const SoftTopology& soft,
                 const Expr& positions, const Expr& rotations, const Velocities& velocity,
                 const Expr& softPosition, const Expr& softVelocity, RigidContactSettings contact, const Expr& frictionScale) {
    const auto vertices = count(soft.vertices.size());
    const auto bodyCount = count(bodies.size());
    Expr result(0.f);
    if (!soft.faces.empty()) {
        // Fixed barycentric samples avoid a detached closest-feature search in the rollout.
        constexpr std::array<Vec3, 4> quadrature{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1.f/3, 1.f/3, 1.f/3}}};
        const auto samples = count(soft.faces.size() * quadrature.size());
        std::vector<uint32_t> corners;
        std::vector<float> weights;
        for (const auto& face : soft.faces)
            for (const auto& weight : quadrature) {
                corners.insert(corners.end(), face.vertices.begin(), face.vertices.end());
                weights.insert(weights.end(), weight.begin(), weight.end());
            }
        const auto vertexIDs = constant({samples, 3}, corners);
        const auto barycentric = constant({samples, 3, 1, 1}, weights);
        const auto point = materialize(sum(gather(softPosition, vertexIDs) * barycentric, 1));
        const auto speed = materialize(sum(gather(softVelocity, vertexIDs) * barycentric, 1));
        for (uint32_t body = 0; body < bodyCount; ++body) {
            const auto& collider = bodies[body].collider;
            const auto* box = std::get_if<Box>(&collider);
            const auto* sphere = std::get_if<Sphere>(&collider);
            const auto* sdf = std::get_if<SDFCollider>(&collider);
            const auto surface = sdf ? Surface::sdf : box ? Surface::box : sphere ? Surface::sphere : Surface::plane;
            const Vec3 half = box ? Vec3{.5f * box->size[0], .5f * box->size[1], .5f * box->size[2]} : Vec3{};
            const float radius = sphere ? sphere->radius : 0, margin = sdf ? sdf->margin() : 0;
            const float friction = std::sqrt(bodies[body].contact.friction);
            std::vector<ContactProbe> probes;
            probes.reserve(samples);
            for (const auto& face : soft.faces)
                for (size_t i = 0; i < quadrature.size(); ++i)
                    probes.push_back({0, body, {}, half, 0, radius, friction * std::sqrt(face.friction),
                                      1.f / quadrature.size(), face.margin + margin});
            const std::span<const ContactProbe> rows(probes);
            const auto targets = indices(rows, [](const auto& p) { return p.target; });
            const auto query = probeDistance(surface, point - gather(positions, targets), rotations, targets, rows,
                                             sdf ? &sdf->field() : nullptr);
            const auto relative = materialize(speed - velocity.at(targets, point));
            const auto scale = scalars(rows, [](const auto& p) { return p.friction; }) * maximum(0.f, frictionScale);
            const auto force = materialize(contactForce(materialize(query.value), materialize(query.normal), relative,
                scalars(rows, [](const auto& p) { return p.margin; }), query.inside * (1.f / quadrature.size()), scale, contact));
            result = result + scatter_sum(vertexIDs, unsqueeze(force, 1) * barycentric, vertices);
            softReaction(rigid, targets, point, force, velocity.centers, bodyCount);
        }
    }
    if (!soft.attachments.empty()) {
        const std::span<const SoftAttachment> links(soft.attachments);
        const auto vertex = indices(links, [](const auto& a) { return a.vertex; });
        const auto body = indices(links, [](const auto& a) { return a.rigid; });
        const auto local = vectors(links, [](const auto& a) { return a.localPoint; });
        const auto anchor = materialize(gather(positions, body) + basis(gather(rotations, body)).transform(local));
        const auto stiffness = expand(scalars(links, [](const auto& link) { return link.response.stiffness; }));
        const auto damping = expand(scalars(links, [](const auto& link) { return link.response.damping; }));
        const auto force = materialize(stiffness * (anchor - gather(softPosition, vertex)) +
                                       damping * (velocity.at(body, anchor) - gather(softVelocity, vertex)));
        result = result + scatter_sum(vertex, force, vertices);
        softReaction(rigid, body, anchor, force, velocity.centers, bodyCount);
    }
    return result;
}

Expr strainForces(std::span<const SoftElement> elements, std::span<const ElasticCoefficients> materials,
                  uint32_t dimensions, const Expr& positions, const Expr& velocities) {
    if (elements.empty()) return Expr(0.f);
    const auto corners = dimensions + 1;
    const auto vertex = [&](uint32_t i) { return indices(elements, [i](const auto& e) { return e.vertices[i]; }); };
    const auto gradient = [&](uint32_t i, uint32_t j) {
        return expand(scalars(elements, [=](const auto& e) { return e.gradients[i][j]; }));
    };
    const auto base = gather(positions, vertex(0));
    std::array<Expr, 3> edges{0.f, 0.f, 0.f}, columns{0.f, 0.f, 0.f};
    for (uint32_t i = 0; i < dimensions; ++i)
        edges[i] = materialize(gather(positions, vertex(i + 1)) - base);
    for (uint32_t j = 0; j < dimensions; ++j)
        for (uint32_t i = 0; i < dimensions; ++i)
            columns[j] = materialize(columns[j] + edges[i] * gradient(i + 1, j));

    // The first Piola stress is F times the St. Venant–Kirchhoff stress in the rest frame.
    std::array<std::array<Expr, 3>, 3> strain{{{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}}};
    Expr trace(0.f);
    for (uint32_t i = 0; i < dimensions; ++i) {
        for (uint32_t j = 0; j <= i; ++j)
            strain[j][i] = strain[i][j] = materialize(.5f * (dot(columns[i], columns[j]) - float(i == j)));
        trace = trace + strain[i][i];
    }
    const auto lambdaTrace = materialize(expand(trace * scalars(elements, [&](const auto& e) { return materials[e.material].lambda; })));
    const auto twoMu = 2.f * scalars(elements, [&](const auto& e) { return materials[e.material].mu; });
    const auto weight = expand(scalars(elements, [](const auto& e) { return -e.measure; }));
    std::array<Expr, 3> stress{0.f, 0.f, 0.f};
    for (uint32_t j = 0; j < dimensions; ++j) {
        stress[j] = columns[j] * lambdaTrace;
        for (uint32_t i = 0; i < dimensions; ++i)
            stress[j] = stress[j] + columns[i] * expand(twoMu * strain[i][j]);
        stress[j] = materialize(stress[j]);
    }
    const auto any = [&](auto test) {
        return std::ranges::any_of(elements, [&](const auto& e) { return test(materials[e.material]); });
    };
    const auto neo = [](const auto& m) { return m.law == ElasticLaw::StableNeoHookean; };
    if (dimensions == 3 && any(neo)) {
        const auto mask = expand(scalars(elements, [&](const auto& e) { return neo(materials[e.material]); }));
        const auto bulk = scalars(elements, [&](const auto& e) {
            const auto& m = materials[e.material];
            return m.lambda + m.mu;
        });
        const auto cofactor = [&](uint32_t j) { return cross(columns[(j+1)%3], columns[(j+2)%3]); };
        const auto J = dot(columns[0], cofactor(0));
        const auto pressure = materialize(expand(bulk * (J - 1.f) - .5f * twoMu));
        for (uint32_t j = 0; j < 3; ++j) {
            const auto P = columns[j] * expand(.5f * twoMu) + pressure * cofactor(j);
            stress[j] = materialize(where(mask, P, stress[j]));
        }
    }
    if (dimensions == 3 && any([](const auto& m) { return m.damping > 0; })) {
        const auto viscosity = expand(twoMu * scalars(elements, [&](const auto& e) { return materials[e.material].damping; }));
        std::array<Expr, 3> rate{0.f, 0.f, 0.f};
        for (uint32_t j = 0; j < 3; ++j)
            for (uint32_t i = 1; i < corners; ++i)
                rate[j] = materialize(rate[j] + (gather(velocities, vertex(i))-gather(velocities, vertex(0))) * gradient(i,j));
        for (uint32_t j = 0; j < 3; ++j)
            for (uint32_t i = 0; i < 3; ++i)
                stress[j] = stress[j] + viscosity * columns[i] *
                            expand(.5f * (dot(columns[i], rate[j]) + dot(columns[j], rate[i])));
    }
    Expr result(0.f);
    for (uint32_t i = 0; i < corners; ++i) {
        Expr force(0.f);
        for (uint32_t j = 0; j < dimensions; ++j)
            force = force + stress[j] * gradient(i, j);
        result = result + scatter_sum(vertex(i), weight * force, positions.shape()[0]);
    }
    return result;
}

Expr bendingForces(std::span<const SoftElement> hinges, std::span<const ElasticCoefficients> materials, const Expr& positions) {
    if (hinges.empty()) return Expr(0.f);
    const auto vertex = [&](uint32_t i) { return indices(hinges, [i](const auto& e) { return e.vertices[i]; }); };
    const auto a = gather(positions, vertex(0)), b = gather(positions, vertex(1));
    const auto edge = materialize(b - a), u = materialize(gather(positions, vertex(2)) - a);
    const auto v = materialize(gather(positions, vertex(3)) - b);
    const auto r = materialize(cross(edge, u)), s = materialize(cross(v, edge));
    const auto le = norm(edge, 2), lr = norm(r, 2), ls = norm(s, 2);
    constexpr float eps = 1e-10f;
    const auto e = materialize(edge / expand(maximum(eps, le)));
    const auto n = materialize(r / expand(maximum(eps, lr))), m = materialize(s / expand(maximum(eps, ls)));
    const auto nxm = materialize(cross(n, m));
    const auto sine = materialize(dot(e, nxm)), cosine = materialize(dot(n, m));
    const auto valid = less(eps, le) * less(eps, lr) * less(eps, ls);
    const auto restSine = scalars(hinges, [](const auto& hinge) { return std::sin(hinge.restAngle); });
    const auto restCosine = scalars(hinges, [](const auto& hinge) { return std::cos(hinge.restAngle); });
    const auto angle = atan2(valid * (sine * restCosine - cosine * restSine),
                             valid * (cosine * restCosine + sine * restSine) + (1.f - valid));
    const auto factor = materialize(expand(scalars(hinges, [&](const auto& h) { return -h.measure * materials[h.material].bending; }) *
                                  angle * valid / maximum(eps, sine * sine + cosine * cosine)));
    const auto project = [](const Expr& direction, const Expr& length, const Expr& gradient) {
        return (gradient - direction * expand(dot(direction, gradient))) / expand(maximum(eps, length));
    };
    const auto gr = materialize(project(n, lr, expand(cosine) * cross(m, e) - expand(sine) * m));
    const auto gs = materialize(project(m, ls, expand(cosine) * cross(e, n) - expand(sine) * n));
    const auto ge = materialize(project(e, le, expand(cosine) * nxm) + cross(u, gr) - cross(v, gs));
    const auto gu = materialize(cross(gr, edge)), gv = materialize(cross(edge, gs));
    const std::array gradients{0.f - ge - gu, ge - gv, gu, gv};
    Expr result(0.f);
    for (uint32_t i = 0; i < gradients.size(); ++i)
        result = result + scatter_sum(vertex(i), factor * gradients[i], positions.shape()[0]);
    return result;
}

void checkState(size_t bodies, const Expr& p, const Expr& q) {
    const auto& shape = p.shape();
    if (!bodies || shape.size() != 3 || shape[0] != bodies || shape[2] != 3 || p.dtype() != DType::float32 ||
        q.shape() != Shape{count(bodies), shape[1], 4} || q.dtype() != DType::float32)
        throw std::invalid_argument("rigid origins and XYZW rotations require float32 shapes (bodies, batch, 3) and (bodies, batch, 4)");
}

void checkRigidState(size_t bodies, const Expr& positions, const Expr& orientations,
                     const Expr& linearVelocity, const Expr& angularVelocity) {
    checkState(bodies, positions, orientations);
    for (const auto* v : {&linearVelocity, &angularVelocity})
        if (v->shape() != positions.shape() || v->dtype() != DType::float32)
            throw std::invalid_argument("rigid velocities must match the float32 origin tensor shape");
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

ParticleContacts particleContacts(std::span<const RigidDefinition> bodies, const StateExpressions::Rigid& state,
    const Expr& positions, float threshold, float radius, const Expr* indices) {
    const auto& [origin, orientation, linear, angular] = state;
    checkRigidState(bodies.size(), origin, orientation, linear, angular);
    if (!(threshold >= 0 && radius >= 0 && std::isfinite(threshold) && std::isfinite(radius)))
        throw std::invalid_argument("particle threshold and radius must be finite and nonnegative");
    const auto& shape = positions.shape();
    const auto batch = origin.shape()[1];
    const bool packed = shape.size() == 2;
    const bool validShape = packed ? batch == 1 && shape[1] == 3
                                   : shape.size() == 3 && shape[1] == batch && shape[2] == 3;
    if (positions.dtype() != DType::float32 || !validShape)
        throw std::invalid_argument("expected float32 particle positions (particles, batch, 3) or (particles, 3) for batch one");
    // A homogeneous sphere batch shares one expression per field, including
    // the dense overflow branch. Avoid a dispatch per body and per field.
    if (packed && bodies.size() > 1 && std::ranges::all_of(bodies, [](const auto& body) {
            return std::holds_alternative<Sphere>(body.collider);
        })) {
        const auto radii = scalars(bodies, [](const auto& b) { return std::get<Sphere>(b.collider).radius; });
        const auto x = indices ? gather(positions, *indices) : unsqueeze(positions, 0);
        const auto delta = materialize(x - origin);
        const auto query = sphereDistance(delta, radii);
        const auto distance = materialize(query.value), normal = materialize(query.normal);
        const auto point = materialize(x - expand(distance) * normal);
        auto center = origin;
        if (std::ranges::any_of(bodies, [](const auto& b) { return b.mass.center != Vec3{}; }))
            center = origin + basis(orientation).transform(vectors(bodies, [](const auto& b) { return b.mass.center; }));
        const auto arm = materialize(point - center);
        const auto moving = scalars(bodies, [](const auto& b) { return b.motion != Motion::stationary; });
        const auto velocity = expand(moving) * (linear + cross(angular, arm));
        const auto reach = radii + radius + threshold;
        auto mask = 1.f - less(reach*reach, dot(delta,delta));
        if (indices) mask = mask * less(*indices, full(indices->shape(), shape.front(), DType::uint32));
        return {distance, distance - radius, mask, normal, point, velocity, arm};
    }
    const auto particles = packed ? unsqueeze(positions, 1) : positions;

    // Keep the body transforms small. Only the surface queries expand over the particle axis.
    std::vector<Expr> distances, gaps, masks, normals, points, velocities, arms;
    const auto append = [packed](std::vector<Expr>& rows, const Expr& value) {
        rows.push_back(unsqueeze(packed ? select(value, 1, 0) : value, 0));
    };
    for (uint32_t i = 0; i < bodies.size(); ++i) {
        const auto& body = bodies[i];
        const auto row = [i](const Expr& e) { return unsqueeze(select(e, 0, i), 0); };
        const auto frame = basis(row(orientation));
        const auto x = indices ? gather(particles, select(*indices, 0, i)) : particles;
        const auto delta = materialize(x - row(origin));
        const auto* field = std::get_if<SDFCollider>(&body.collider);
        const auto query = [&]() -> Distance {
            if (field) return fieldDistance(delta, frame, field->field());
            if (const auto* sphere = std::get_if<Sphere>(&body.collider))
                return sphereDistance(delta, sphere->radius);
            if (const auto* box = std::get_if<Box>(&body.collider))
                return boxDistance(delta, .5f * constant({3}, box->size), frame);
            return {dot(delta, frame.z), frame.z + full(x.shape(), 0)};
        }();
        const auto distance = materialize(query.value);
        const auto normal = materialize(query.normal);
        const auto gap = distance - (radius + (field ? field->margin() : 0.f));
        const auto point = materialize(x - expand(distance) * normal);
        const auto center = row(origin) + frame.transform(constant({1, 1, 3}, body.mass.center));
        const auto arm = materialize(point - center);
        const auto velocity = body.motion == Motion::stationary ? full(x.shape(), 0)
            : row(linear) + cross(row(angular), arm);
        append(distances, distance);
        append(gaps, gap);
        // Keep the sphere cutoff inclusive even when the GPU approximates
        // sqrt. Rounding a length up by one ulp can drop the entire reaction.
        if (const auto* sphere = std::get_if<Sphere>(&body.collider)) {
            const float reach = sphere->radius + radius + threshold;
            append(masks, 1.f - less(reach * reach, dot(delta, delta)));
        } else {
            append(masks, query.inside * (1.f - less(threshold, gap)));
        }
        append(normals, normal);
        append(points, point);
        append(velocities, velocity);
        append(arms, arm);
    }
    auto mask = concat(masks);
    if (indices) mask = mask * less(*indices, full(indices->shape(), shape.front(), DType::uint32));
    return {concat(distances), concat(gaps), mask, concat(normals), concat(points), concat(velocities), concat(arms)};
}

// Sweep in particle time order. Each split uses the same rigid velocities,
// advancing the boundary transform and accumulating the equal opposite impulse.
ParticleResponse resolveParticles(std::span<const RigidDefinition> bodies, const StateExpressions::Rigid& state,
    const Expr& positions, const Expr& velocities, float dt, float mass, float radius,
    float friction, float restitution, uint32_t sweepSteps) {
    const auto& [origin, orientation, linear, angular] = state;
    checkRigidState(bodies.size(), origin, orientation, linear, angular);
    if (!(mass > 0 && dt > 0 && friction >= 0 && restitution >= 0 && restitution <= 1) ||
        !std::isfinite(mass / dt) || !std::isfinite(dt) || !std::isfinite(friction) || !sweepSteps)
        throw std::invalid_argument("expected positive finite mass, dt and sweep steps, nonnegative friction and restitution in [0,1]");
    const auto& shape = positions.shape();
    const auto batch = origin.shape()[1];
    const bool packed = shape.size() == 2;
    if (!(packed ? batch == 1 && shape[1] == 3 : shape.size() == 3 && shape[1] == batch && shape[2] == 3) ||
        positions.dtype() != DType::float32 || velocities.dtype() != DType::float32 || velocities.shape() != shape)
        throw std::invalid_argument("particle positions and velocities must match (particles, [batch,] 3)");
    auto x = packed ? unsqueeze(positions, 1) : positions;
    auto v = packed ? unsqueeze(velocities, 1) : velocities;
    if (sweepSteps > 1) x = materialize(x - dt * v);
    std::vector<Expr> forces(bodies.size(), Expr(0.f)), torques(forces);
    for (uint32_t step = 0; step < sweepSteps; ++step) {
        const float t = dt * (float(step + 1) / sweepSteps);
        if (sweepSteps > 1) x = materialize(x + (dt / sweepSteps) * v);
        for (uint32_t i = 0; i < bodies.size(); ++i) {
            const auto& body = bodies[i];
            const auto one = bodies.subspan(i, 1);
            const auto row = [i](const Expr& e) { return unsqueeze(select(e, 0, i), 0); };
            auto p = row(origin), q = row(orientation);
            const auto speed = row(linear), spin = row(angular);
            if (body.motion != Motion::stationary) {
                const auto offset = constant({1, 1, 3}, body.mass.center);
                const auto center = p + basis(q).transform(offset) + t * speed;
                q = advanceOrientation(q, spin, t);
                p = center - basis(q).transform(offset);
            }
            const auto hit = particleContacts(one, {p, q, speed, spin}, x, 0, radius);
            const auto active = select(hit.active, 0, 0);
            const auto n = select(hit.normal, 0, 0), arm = select(hit.arm, 0, 0);
            const auto relative = materialize(v - select(hit.velocity, 0, 0));
            const auto speedN = dot(relative, n);
            auto impulse = active * (1.f + restitution) * maximum(0.f, 0.f - speedN);
            if (body.motion == Motion::dynamic) {
                // Share the response between simultaneous impacts. The sum
                // bounds the largest eigenvalue of the rigid inverse mass
                // projected onto the active contact normals.
                const auto axis = basis(q).inverseTransform(cross(arm, n));
                const auto inverse = 1.f / body.mass.mass + dot(axis, inertiaBasis(one, true).transform(axis));
                impulse = impulse / (1.f + mass * sum(active * less(speedN, 0.f) * inverse, 0));
            }
            auto dv = expand(impulse) * n;
            if (friction > 0) {
                const auto slip = materialize(relative - expand(speedN) * n);
                dv = dv - expand(minimum(1.f, friction * impulse / maximum(1e-8f, norm(slip, 2)))) * slip;
            }
            dv = materialize(dv);
            x = materialize(x - expand(active * select(hit.gap, 0, 0)) * n);
            v = materialize(v + dv);
            forces[i] = forces[i] - (mass / dt) * unsqueeze(sum(dv, 0), 0);
            torques[i] = torques[i] - (mass / dt) * unsqueeze(sum(cross(arm, dv), 0), 0);
        }
    }
    return {packed ? select(x, 1, 0) : x, packed ? select(v, 1, 0) : v, concat(forces), concat(torques)};
}

StepResult step(std::span<const RigidDefinition> bodies, std::span<const JointDefinition> joints,
    std::span<const BodyPair> exclusions, uint32_t motors, Vec3 gravity, const Expr& positions, const Expr& orientations, const Expr& linearVelocity,
    const Expr& angularVelocity, const std::optional<Expr>& actions, float dt, RigidContactSettings contact,
    const std::optional<Expr>& frictionScale, const std::optional<Expr>& forces,
    const std::optional<Expr>& torques, const SoftStep* soft) {
    checkRigidState(bodies.size(), positions, orientations, linearVelocity, angularVelocity);
    for (const auto* load : {&forces, &torques})
        if (*load && ((*load)->shape() != positions.shape() || (*load)->dtype() != DType::float32))
            throw std::invalid_argument("rigid forces and torques must match the float32 origin tensor shape");
    const auto batch = positions.shape()[1];
    if (bool(actions) != (motors != 0) ||
        (actions && (actions->shape() != Shape{motors, batch} || actions->dtype() != DType::float32)))
        throw std::invalid_argument("rigid actions must have float32 shape (motors, batch) and are omitted for passive models");
    for (float value : {dt, contact.stiffness, contact.normalSmoothing, contact.slipSpeed})
        if (!(value > 0.f) || !std::isfinite(value))
            throw std::invalid_argument("rigid timestep, contact stiffness, smoothing and slip speed must be positive and finite");
    if (!(contact.damping >= 0.f) || !std::isfinite(contact.damping))
        throw std::invalid_argument("rigid contact damping must be nonnegative and finite");
    const auto validScale = [batch](const Expr& scale) {
        return (scale.shape().empty() || scale.shape() == Shape{batch}) && scale.dtype() == DType::float32;
    };
    if (frictionScale && !validScale(*frictionScale))
        throw std::invalid_argument("rigid friction scale must be a float32 scalar or one value per environment");
    if (soft) {
        const Shape shape{count(soft->topology.vertices.size()), batch, 3};
        if (soft->positions.shape() != shape || soft->velocities.shape() != shape ||
            soft->positions.dtype() != DType::float32 || soft->velocities.dtype() != DType::float32)
            throw std::invalid_argument("deformable positions and velocities require float32 shape (vertices, batch, 3)");
        if (!validScale(soft->elasticityScale))
            throw std::invalid_argument("elasticity scale must be a float32 scalar or one value per environment");
    }

    const auto rotation = basis(orientations);
    const auto localCenters = vectors(bodies, [](const auto& body) { return body.mass.center; });
    const auto centers = materialize(positions + rotation.transform(localCenters));
    const auto moving = expand(scalars(bodies, [](const auto& body) { return body.motion != Motion::stationary; }));
    const auto dynamic = expand(scalars(bodies, [](const auto& body) { return body.motion == Motion::dynamic; }));
    const Velocities velocity{centers, materialize(moving * linearVelocity), materialize(moving * angularVelocity)};
    const auto inverseMass = scalars(bodies, [](const auto& body) {
        return body.motion == Motion::dynamic ? 1.f / body.mass.mass : 0.f;
    });
    Wrenches wrenches{forces.value_or(Expr(0.f)), torques.value_or(Expr(0.f))};
    if (!joints.empty())
        addJointWrenches(wrenches, joints, positions, orientations, velocity, actions,
                          inverseMass, scalars(bodies, inverseInertiaBound), dt);
    const auto friction = frictionScale.value_or(Expr(1.f));
    addContacts(wrenches, bodies, exclusions, positions, orientations, velocity, contact, friction);
    std::array<Expr, 2> nextSoft{0.f, 0.f};
    if (soft) {
        const auto& topology = soft->topology;
        const std::span<const SoftVertex> vertices(topology.vertices);
        const auto inverse = scalars(vertices, [](const auto& v) { return v.inverseMass; });
        const auto free = expand(less(0.f, inverse));
        const auto rest = vectors(vertices, [](const auto& v) { return v.rest; });
        const auto xyz = materialize(free * soft->positions + (1.f - free) * rest);
        const auto speed = materialize(free * soft->velocities);
        const auto elastic = strainForces(topology.elements[0], topology.materials, 2, xyz, speed) +
                             strainForces(topology.elements[1], topology.materials, 3, xyz, speed) +
                             bendingForces(topology.elements[2], topology.materials, xyz);
        const auto loads = softContact(wrenches, bodies, topology, positions, orientations, velocity, xyz, speed, contact, friction);
        const auto stiffness = unsqueeze(maximum(0.f, soft->elasticityScale), uint32_t(soft->elasticityScale.shape().size()));
        const auto nextSpeed = materialize(speed + dt * (free * constant({3}, gravity) + expand(inverse) * (loads + stiffness * elastic)));
        nextSoft = {xyz + dt * nextSpeed, nextSpeed};
    }

    const auto force = materialize(wrenches.force);
    // Make the torque a vector even for a contact-free model with no joints.
    const auto torque = materialize(wrenches.torque + constant({3}, Vec3{}));
    const auto nextLinear = materialize(linearVelocity + dt * (dynamic * constant({3}, gravity) + expand(inverseMass) * force));
    const auto localSpin = materialize(rotation.inverseTransform(angularVelocity));
    const auto momentum = materialize(inertiaBasis(bodies, false).transform(localSpin));
    const auto localTorque = rotation.inverseTransform(torque) - cross(localSpin, momentum);
    const auto nextAngular = materialize(angularVelocity + dt * dynamic * rotation.transform(inertiaBasis(bodies, true).transform(localTorque)));

    const auto nextRotation = advanceOrientation(orientations, materialize(dynamic * nextAngular), dt);
    const auto nextOrigin = positions + dynamic * (dt * nextLinear + rotation.transform(localCenters) -
                                                   basis(nextRotation).transform(localCenters));
    return {{nextOrigin, orientations + dynamic * (nextRotation - orientations), nextLinear, nextAngular}, nextSoft};
}

Expr jointCoordinates(size_t bodyCount, std::span<const JointDefinition> joints,
                      const Expr& positions, const Expr& orientations) {
    checkState(bodyCount, positions, orientations);
    if (joints.empty())
        throw std::invalid_argument("joint coordinates require at least one joint");
    return jointGeometry(joints, positions, orientations).coordinate;
}

} // namespace hotfish::physics::detail

namespace hotfish::physics {

ParticleLoads ParticleContacts::couple(const tensor::Expr& force) const {
    using namespace tensor;
    if (force.shape() != normal.shape() || force.dtype() != DType::float32)
        throw std::invalid_argument("expected a float32 particle force per contact matching the normal shape");
    const auto applied = materialize(where(unsqueeze(active, uint32_t(active.shape().size())), force, 0.f));
    const auto reaction = [&](const Expr& value) {
        auto reduced = 0.f - sum(value, 1);
        return active.shape().size() == 2 ? unsqueeze(reduced, 1) : reduced;
    };
    auto particles = particleIndices ? scatter_sum(*particleIndices, applied, particleCount) : sum(applied, 0);
    return {particles, reaction(applied), reaction(detail::cross(arm, applied))};
}

} // namespace hotfish::physics
