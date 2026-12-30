// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/robot.hpp>
#include HOTFISH_EXPAT_HEADER
#include <algorithm>
#include <climits>
#include <fstream>
#include <numbers>
#include <set>
#include <sstream>

namespace hotfish::physics {
namespace {
using namespace linalg;
using Error = std::invalid_argument;
struct Node {
    std::string tag;
    std::map<std::string, std::string> attrs;
    std::vector<Node> children;
    const Node* find(std::string_view name) const {
        for (auto& n : children)
            if (n.tag == name) return &n;
        return nullptr;
    }
    const Node& child(std::string_view name) const {
        if (auto n = find(name)) return *n;
        throw Error("<" + tag + "> requires <" + std::string(name) + ">");
    }
    std::string get(std::string key) const {
        auto it = attrs.find(key);
        if (it == attrs.end() || it->second.empty()) throw Error("<" + tag + "> requires " + key);
        return it->second;
    }
    template <size_t N>
    std::array<float, N> values(std::string key) const {
        std::istringstream in(get(key));
        in.imbue(std::locale::classic());
        std::array<float, N> result;
        for (auto& f : result)
            if (!(in >> f) || !std::isfinite(f)) throw Error("expected finite values for " + key);
        if (!(in >> std::ws).eof()) throw Error("unexpected values in " + key);
        return result;
    }
    float number(std::string key) const { return values<1>(key)[0]; }
    Mat4f origin() const {
        auto o = find("origin");
        if (!o) return Mat4f::I();
        auto [x, y, z] = o->attrs.contains("rpy") ? o->values<3>("rpy") : Vec3{};
        Mat4f m =
            rotationFromAxisAngle(0, 0, 1, z) * rotationFromAxisAngle(0, 1, 0, y) * rotationFromAxisAngle(1, 0, 0, x);
        if (o->attrs.contains("xyz")) {
            auto p = o->values<3>("xyz");
            m[3] = Vec4f(p[0], p[1], p[2], 1);
        }
        return m;
    }
};

struct Reader {
    Node doc;
    std::vector<Node*> stack{&doc};
    XML_Parser parser = XML_ParserCreate(nullptr);
    ~Reader() {
        if (parser) XML_ParserFree(parser);
    }
    const Node& parse(std::string_view xml) {
        if (!parser) throw std::bad_alloc();
        XML_SetUserData(parser, this);
        XML_SetStartDoctypeDeclHandler(parser, [](void* data, const char*, const char*, const char*, int) {
            XML_StopParser(static_cast<Reader*>(data)->parser, XML_FALSE);
        });
        XML_SetElementHandler(
            parser,
            [](void* data, const char* tag, const char** attrs) {
                auto& self = *static_cast<Reader*>(data);
                try {
                    if (self.stack.size() > 128) throw Error("URDF nesting too deep");
                    auto& node = self.stack.back()->children.emplace_back();
                    node.tag = tag;
                    for (; *attrs; attrs += 2) node.attrs.emplace(attrs[0], attrs[1]);
                    self.stack.push_back(&node);
                } catch (...) {
                    XML_StopParser(self.parser, XML_FALSE);
                }
            },
            [](void* data, const char*) { static_cast<Reader*>(data)->stack.pop_back(); });
        if (xml.size() > INT_MAX || XML_Parse(parser, xml.data(), int(xml.size()), XML_TRUE) != XML_STATUS_OK)
            throw Error("invalid URDF XML");
        return doc.child("robot");
    }
};

Vec3 xyz(Vec4f v) { return {v[0], v[1], v[2]}; }

Pose pose(Mat4f m) {
    auto q = quaternionFromRotation(m);
    return {xyz(m[3]), {q[0], q[1], q[2], q[3]}};
}

MassProperties mass(const Node& link, Mat4f local) {
    auto& n = link.child("inertial");
    auto& i = n.child("inertia");
    auto frame = inverse(local) * n.origin();
    float xy = i.number("ixy"), xz = i.number("ixz"), yz = i.number("iyz");
    float matrix[3][3] = {{i.number("ixx"), xy, xz}, {xy, i.number("iyy"), yz}, {xz, yz, i.number("izz")}};
    auto rotate = [&](int a, int b) {
        float r = 0;
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) r += frame[j][a] * matrix[j][k] * frame[k][b];
        return r;
    };
    return {n.child("mass").number("value"),
            {rotate(0, 0), rotate(1, 1), rotate(2, 2)},
            xyz(frame[3]),
            {rotate(0, 1), rotate(0, 2), rotate(1, 2)}};
}

std::pair<Collider, geom::TriangleMesh> geometry(const Node& node) {
    if (node.children.size() != 1) throw Error("expected one collision shape");
    auto& s = node.children[0];
    if (s.tag == "box") {
        auto d = s.values<3>("size");
        if (std::min({d[0], d[1], d[2]}) <= 0) throw Error("collision dimensions must be positive");
        return {Box{d}, geom::PolygonMesh::cuboid(d[0], d[1], d[2]).toTriangleMesh()};
    }
    bool sphere = s.tag == "sphere";
    if (!sphere && s.tag != "cylinder") throw Error("unsupported collision geometry <" + s.tag + ">");
    float r = s.number("radius"), h = sphere ? 2 * r : s.number("length");
    if (r <= 0 || h <= 0) throw Error("collision dimensions must be positive");
    constexpr int sides = 24;
    constexpr float pi = std::numbers::pi_v<float>;
    int rings = sphere ? 11 : 2;
    std::vector<Vec3f> vertices;
    std::vector<Vec3i> triangles;
    for (int row = 0; row < rings; row++) {
        float a = pi * ((row + 1) / 12.f - .5f), radius = sphere ? r * std::cos(a) : r,
              z = sphere ? r * std::sin(a) : h * (row - .5f);
        for (int j = 0; j < sides; j++) {
            float angle = 2 * pi * j / sides;
            vertices.emplace_back(radius * std::cos(angle), radius * std::sin(angle), z);
            int i = row * sides + j, k = row * sides + (j + 1) % sides;
            if (row) {
                triangles.push_back({i - sides, k - sides, k});
                triangles.push_back({i - sides, k, i});
            }
        }
    }
    int end = vertices.size(), top = end - sides;
    vertices.emplace_back(0, 0, -h / 2);
    vertices.emplace_back(0, 0, h / 2);
    for (int j = 0; j < sides; j++) {
        int k = (j + 1) % sides;
        triangles.push_back({k, j, end});
        triangles.push_back({top + j, top + k, end + 1});
    }
    auto mesh = geom::TriangleMesh::fromTriangles(vertices, triangles);
    if (sphere) return {Sphere{r}, std::move(mesh)};
    float voxel = std::max(h, r) / 32;
    return {SDFCollider(geom::SignedDistanceField::fromMesh(mesh, voxel, 2 * voxel)), std::move(mesh)};
}

struct Connection {
    std::string name, parent, child;
    JointType type;
    Mat4f local;
    Vec3 axis{1, 0, 0};
    std::optional<std::array<float, 2>> limits;
    float effort = 0;
};
}  // namespace

URDFRobot parseURDF(std::string_view xml, URDFOptions options) {
    Reader reader;
    auto& root = reader.parse(xml);
    URDFRobot robot;
    robot.name = root.get("name");
    std::map<std::string, const Node*> links;
    std::vector<Connection> joints;
    std::set<std::string> parents, names;
    std::map<std::string, std::vector<size_t>> children;
    for (auto& n : root.children)
        if (n.tag == "link" && !links.emplace(n.get("name"), &n).second) throw Error("duplicate link name");
    for (auto& n : root.children)
        if (n.tag == "joint") {
            Connection c;
            c.name = n.get("name");
            c.parent = n.child("parent").get("link");
            c.child = n.child("child").get("link");
            if (!names.insert(c.name).second) throw Error("duplicate joint name");
            if (c.parent == c.child || !links.contains(c.parent) || !links.contains(c.child))
                throw Error("a joint requires distinct, declared parent and child links");
            if (!parents.insert(c.child).second) throw Error("link " + c.child + " has more than one parent");
            if (n.find("mimic")) throw Error("mimic joints are unsupported");
            c.local = n.origin();
            auto kind = n.get("type");
            if (kind == "fixed")
                c.type = JointType::fixed;
            else {
                if (kind == "prismatic")
                    c.type = JointType::slider;
                else if (kind == "revolute" || kind == "continuous")
                    c.type = JointType::hinge;
                else
                    throw Error("unsupported joint type " + kind);
                if (auto axis = n.find("axis"); axis && axis->attrs.contains("xyz")) c.axis = axis->values<3>("xyz");
                float length = std::hypot(c.axis[0], c.axis[1], c.axis[2]);
                if (!std::isfinite(length) || length <= 0) throw Error("invalid joint axis");
                for (auto& f : c.axis) f /= length;
                if (kind != "continuous") {
                    auto& l = n.child("limit");
                    c.limits = std::array{l.number("lower"), l.number("upper")};
                    if ((*c.limits)[0] > (*c.limits)[1]) throw Error("joint lower limit exceeds upper limit");
                }
                if (auto l = n.find("limit"); l && l->attrs.contains("effort")) {
                    c.effort = l->number("effort");
                    if (c.effort < 0) throw Error("joint effort must be nonnegative");
                }
            }
            children[c.parent].push_back(joints.size());
            joints.push_back(c);
        }
    std::vector<std::string> order;
    for (auto& [name, node] : links)
        if (!parents.contains(name)) order.push_back(name);
    if (order.size() != 1) throw Error("URDF links and joints must form a tree with one root");
    auto rootName = order.front();
    robot.rootLink = rootName;
    auto [p, q] = options.basePose;
    float len = std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
    if (!(std::isfinite(len) && len > 0 && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])))
        throw Error("invalid base pose");
    std::map<std::string, Mat4f> frames;
    auto m = rotationFromQuaternion(q[0] / len, q[1] / len, q[2] / len, q[3] / len);
    m[3] = Vec4f(p[0], p[1], p[2], 1);
    frames[rootName] = m;
    for (size_t i = 0; i < order.size(); i++)
        for (auto index : children[order[i]]) {
            auto& c = joints[index];
            frames[c.child] = frames.at(c.parent) * c.local;
            order.push_back(c.child);
        }
    if (order.size() != links.size()) throw Error("URDF contains a disconnected joint cycle");
    if (options.fixedBase && !links.at(rootName)->find("collision") && children[rootName].size() == 1) {
        auto& branch = joints[children[rootName][0]];
        if (branch.type == JointType::fixed) robot.rootLink = branch.child;
    }
    robot.owned = std::make_unique<Model>(options.gravity);
    robot.model = robot.owned.get();
    auto& model = *robot.model;
    for (auto& link : root.children)
        if (link.tag == "link") {
            auto name = link.get("name");
            if (name == rootName && name != robot.rootLink) continue;
            try {
                if (std::count_if(link.children.begin(), link.children.end(),
                                  [](auto& n) { return n.tag == "collision"; }) != 1)
                    throw Error("each physical link needs exactly one <collision>");
                auto& collision = link.child("collision");
                auto local = collision.origin();
                auto [shape, mesh] = geometry(collision.child("geometry"));
                auto world = pose(frames.at(name) * local);
                auto id = options.fixedBase && name == robot.rootLink
                              ? model.addStatic(shape, world, options.contact)
                              : model.addRigid(shape, mass(link, local), world, options.contact);
                robot.links[name] = id;
                robot.meshes.push_back({id, std::move(mesh), name});
            } catch (const Error& e) {
                throw Error("link " + name + ": " + e.what());
            }
        }
    for (auto& c : joints)
        if (robot.links.contains(c.parent)) {
            auto frame = frames.at(c.child);
            auto axis = frame * Vec4f(c.axis[0], c.axis[1], c.axis[2], 0);
            auto joint = model.addJoint(c.type, robot.links.at(c.parent), robot.links.at(c.child), xyz(frame[3]),
                                        xyz(axis), c.limits);
            robot.joints[c.name] = joint;
            if (c.effort) robot.motors[c.name] = model.addMotor(joint, c.effort);
        }
    return robot;
}

URDFRobot loadURDF(const std::filesystem::path& path, URDFOptions options) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw Error("cannot open URDF file");
    return parseURDF(std::string(std::istreambuf_iterator<char>(in), {}), options);
}

URDFRobot importURDF(Model& model, URDFRobot robot) {
    if (!robot.owned || robot.model == &model) throw Error("expected a standalone URDF assembly");
    auto [b, j, m] = model.appendRigidAssembly(*robot.model);
    for (auto& [name, id] : robot.links) id = RigidBody(b + uint32_t(id));
    for (auto& [name, id] : robot.joints) id = Joint(j + uint32_t(id));
    for (auto& [name, id] : robot.motors) id += m;
    for (auto& mesh : robot.meshes) mesh.body = RigidBody(b + uint32_t(mesh.body));
    robot.owned.reset();
    robot.model = &model;
    return robot;
}

URDFRobot importURDF(Model& model, const std::filesystem::path& path, URDFOptions options) {
    return importURDF(model, loadURDF(path, options));
}
}  // namespace hotfish::physics
