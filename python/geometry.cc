// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/geometry.hpp>
#include <pybind11/stl.h>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace hotfish::python {
namespace {

using namespace geom;
using Position = std::array<float, 3>;

Vec3f point(const Position& p) { return {p[0], p[1], p[2]}; }

template <typename T>
auto exportValue(const T& v) {
    if constexpr (std::is_same_v<T, Vec2f>)
        return std::array{v.x, v.y};
    else if constexpr (std::is_same_v<T, Vec3f>)
        return std::array{v.x, v.y, v.z};
    else if constexpr (std::is_same_v<T, Vec4f>)
        return std::array{v.x, v.y, v.z, v.w};
    else if constexpr (std::is_same_v<T, Vec3i>)
        return std::array{v[0], v[1], v[2]};
    else if constexpr (std::is_same_v<T, Boolean>)
        return static_cast<bool>(v);
    else
        return v;
}

template <typename T>
using PythonValue = decltype(exportValue(T{}));

template <typename T>
T importValue(const PythonValue<T>& value) {
    if constexpr (std::is_same_v<T, Vec2f>)
        return {value[0], value[1]};
    else if constexpr (std::is_same_v<T, Vec3f> || std::is_same_v<T, Vec3i>)
        return {value[0], value[1], value[2]};
    else if constexpr (std::is_same_v<T, Vec4f>)
        return {value[0], value[1], value[2], value[3]};
    else
        return T(value);
}

template <typename T>
std::vector<PythonValue<T>> values(const T* data, int count) {
    std::vector<PythonValue<T>> result;
    result.reserve(count);
    for (int i = 0; i < count; ++i)
        result.push_back(exportValue(data[i]));
    return result;
}

template <typename T>
std::vector<T> nativeValues(const std::vector<PythonValue<T>>& input) {
    std::vector<T> result;
    result.reserve(input.size());
    for (const auto& value : input)
        result.push_back(importValue<T>(value));
    return result;
}

int checkedIndex(int index, int count) {
    if (index < 0 || index >= count)
        throw py::index_error("mesh element index is out of range");
    return index;
}

void checkTopologyPositions(std::span<const Vec3f> points, const int* labels) {
    std::unordered_map<int, Position> positions;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto current = exportValue(points[i]);
        const auto [it, inserted] = positions.try_emplace(labels[i], current);
        if (!inserted && it->second != current)
            throw py::value_error("vertices sharing a topology label must have identical positions");
    }
}

template <typename Mesh>
void assignPositions(Mesh& mesh, std::span<const Vec3f> points) {
    if (points.size() != static_cast<std::size_t>(mesh.numVertices()))
        throw py::value_error("position count must match the mesh");
    if (std::ranges::any_of(points, [](const Vec3f& p) {
            return !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z);
        }))
        throw py::value_error("positions must be finite");
    if constexpr (std::is_same_v<Mesh, TriangleMesh>) {
        if (const auto* labels = mesh.vertices.template data<int>("topology_vertex"))
            checkTopologyPositions(points, labels);
    }
    std::ranges::copy(points, mesh.positions());
}

template <typename Mesh>
void setPositions(Mesh& mesh, const std::vector<Position>& positions) {
    assignPositions(mesh, nativeValues<Vec3f>(positions));
}

enum class AttributeType { scalar, integer, unsignedInteger, boolean, vec2, vec3, vec4, ivec3, uvec4 };
using UVec4 = std::array<uint32_t, 4>;

template <typename Function>
decltype(auto) withAttributeType(AttributeType type, Function operation) {
    switch (type) {
    case AttributeType::scalar: return operation.template operator()<float>();
    case AttributeType::integer: return operation.template operator()<int>();
    case AttributeType::unsignedInteger: return operation.template operator()<uint32_t>();
    case AttributeType::boolean: return operation.template operator()<Boolean>();
    case AttributeType::vec2: return operation.template operator()<Vec2f>();
    case AttributeType::vec3: return operation.template operator()<Vec3f>();
    case AttributeType::vec4: return operation.template operator()<Vec4f>();
    case AttributeType::ivec3: return operation.template operator()<Vec3i>();
    case AttributeType::uvec4: return operation.template operator()<UVec4>();
    }
    throw py::value_error("unknown mesh attribute type");
}

AttributeType attributeType(const DynamicAttributeSet& data, std::string_view name) {
    if (!data.hasProperty(name))
        throw py::key_error(std::string(name));
    if (data.attributeIsType<float>(name)) return AttributeType::scalar;
    if (data.attributeIsType<int>(name)) return AttributeType::integer;
    if (data.attributeIsType<uint32_t>(name)) return AttributeType::unsignedInteger;
    if (data.attributeIsType<Boolean>(name)) return AttributeType::boolean;
    if (data.attributeIsType<Vec2f>(name)) return AttributeType::vec2;
    if (data.attributeIsType<Vec3f>(name)) return AttributeType::vec3;
    if (data.attributeIsType<Vec4f>(name)) return AttributeType::vec4;
    if (data.attributeIsType<Vec3i>(name)) return AttributeType::ivec3;
    if (data.attributeIsType<UVec4>(name)) return AttributeType::uvec4;
    throw py::type_error("mesh attribute type has no Python representation");
}

void setAttribute(DynamicAttributeSet& data, std::string_view name, AttributeType type, const py::object& values) {
    if (name.empty() || name == "position" || name == "vertex" || name == "indices" || name == "topology_vertex")
        throw py::value_error("reserved or empty mesh attribute name");
    withAttributeType(type, [&]<typename T> {
        const auto input = values.cast<std::vector<PythonValue<T>>>();
        if (input.size() != static_cast<std::size_t>(data.size()))
            throw py::value_error("attribute count must match its mesh domain");
        if (data.hasProperty(name) && !data.attributeIsType<T>(name))
            throw py::value_error("attribute already exists with a different type");
        auto property = data.hasProperty(name) ? data.property<T>(name) : data.addProperty<T>(name);
        for (int i = 0; i < data.size(); ++i)
            property[i] = importValue<T>(input[i]);
    });
}

py::list topologyRange(const py::object& owner, const auto& range) {
    py::list result;
    for (const auto& element : range) {
        auto item = py::cast(element, py::return_value_policy::copy);
        py::detail::keep_alive_impl(item, owner);
        result.append(item);
    }
    return result;
}

std::vector<int> topologyVertices(const TriangleMesh& mesh) {
    if (const auto* map = mesh.vertices.data<int>("topology_vertex"))
        return values(map, mesh.numVertices());
    std::vector<int> result(mesh.numVertices());
    std::iota(result.begin(), result.end(), 0);
    return result;
}

void setTopologyVertices(TriangleMesh& mesh, const std::vector<int>& labels) {
    if (labels.size() != static_cast<std::size_t>(mesh.numVertices()))
        throw py::value_error("topology label count must match the vertex count");
    if (std::ranges::any_of(labels, [](int value) { return value < 0; }))
        throw py::value_error("topology labels must be nonnegative");
    checkTopologyPositions({mesh.positions(), labels.size()}, labels.data());
    auto attribute = mesh.vertices.hasProperty("topology_vertex") ? mesh.vertices.property<int>("topology_vertex")
                                                                  : mesh.vertices.addProperty<int>("topology_vertex");
    std::ranges::copy(labels, attribute.begin());
}

template <typename Mesh, typename Primitive>
struct MeshBVH {
    std::unique_ptr<Mesh> mesh;
    BoundingVolumeHierarchy<Primitive> hierarchy;

    explicit MeshBVH(const Mesh& source)
        : mesh(std::make_unique<Mesh>(source)), hierarchy(mesh->boundingVolumeHierarchy()) {}
};

template <typename Mesh, typename Primitive>
void bindBVH(py::module_& module, const char* name) {
    using BVH = MeshBVH<Mesh, Primitive>;
    py::class_<BVH>(module, name, "A spatial index over an owned mesh snapshot with refittable vertex positions.")
        .def(py::init<const Mesh&>(), py::arg("mesh"))
        .def("refit", [](BVH& tree, const py::buffer& positions) {
            const auto info = positions.request();
            const auto count = tree.mesh->numVertices();
            if (!info.item_type_is_equivalent_to<float>())
                throw py::value_error("position buffer must contain native float32 coordinates");
            if (!(info.ndim == 2 && info.shape[0] == count && info.shape[1] == 3) &&
                !(info.ndim == 1 && info.shape[0] == 3LL * count))
                throw py::value_error("position buffer shape must be (vertex_count, 3) or (3 * vertex_count,)");
            static_assert(std::is_trivially_copyable_v<Vec3f> && sizeof(Vec3f) == 3 * sizeof(float));
            std::vector<Vec3f> points(count);
            if (count && PyBuffer_ToContiguous(points.data(), info.view(), std::span(points).size_bytes(), 'C') < 0)
                throw py::error_already_set();
            assignPositions(*tree.mesh, points);
            tree.hierarchy.refit();
        }, py::arg("positions"), "Update the BVH from a native float32 XYZ buffer in vertex order.")
        .def("refit", [](BVH& tree, const std::vector<Position>& positions) {
            setPositions(*tree.mesh, positions);
            tree.hierarchy.refit();
        }, py::arg("positions"), "Update the BVH from one XYZ row per vertex, preserving its face indices.")
        .def("intersect", [](const BVH& tree, const Position& origin, const Position& direction,
                             float tmax) -> std::optional<std::pair<int, float>> {
            if (auto hit = tree.hierarchy.intersect(point(origin), point(direction), tmax))
                return std::pair{hit->first.index(), hit->second};
            return std::nullopt;
        }, py::arg("origin"), py::arg("direction"), py::arg("tmax") = 1e12f)
        .def("overlaps", [](const BVH& tree, const BoundingBox& box) {
            std::vector<int> result;
            tree.hierarchy.visitOverlaps(box, [&](const Primitive& element) { result.push_back(element.index()); });
            return result;
        }, py::arg("box"));
}

template <typename Mesh>
void bindEdit(py::module_& module, const char* name) {
    using Edit = MeshEdit<Mesh>;
    auto edit = py::class_<Edit>(module, name);
    edit.def(py::init<const Mesh&>(), py::arg("mesh"))
        .def("finish", &Edit::finish, "Consume this edit and return its mesh.")
        .def("transform", &Edit::transform, py::arg("matrix"))
        .def("translate", [](const Edit& edit, const Position& offset) { return edit.translate(point(offset)); },
             py::arg("offset"))
        .def("scale", [](const Edit& edit, const Position& factors) { return edit.scale(point(factors)); },
             py::arg("factors"))
        .def("scale", py::overload_cast<float>(&Edit::scale, py::const_), py::arg("factor"))
        .def("rotate", [](const Edit& edit, const Position& axis, float radians) {
            return edit.rotate(point(axis), radians);
        }, py::arg("axis"), py::arg("radians"))
        .def("flip_orientation", &Edit::flipOrientation)
        .def("orient_solid", &Edit::orientSolid)
        .def("weld", &Edit::weld, py::arg("tolerance") = 0)
        .def("recompute_normals", &Edit::recomputeNormals)
        .def("clip_by_plane", &Edit::clipByPlane, py::arg("plane"))
        .def("clip_by_plane", [](const Edit& edit, const Position& normal, double offset) {
            return edit.clipByPlane({point(normal), offset});
        }, py::arg("normal"), py::arg("offset") = 0)
        .def("split_by_plane", &Edit::splitByPlane, py::arg("plane"))
        .def("split_by_plane", [](const Edit& edit, const Position& normal, double offset) {
            return edit.splitByPlane({point(normal), offset});
        }, py::arg("normal"), py::arg("offset") = 0)
        .def("__or__", &Edit::template operator|<PolygonMesh>, py::is_operator())
        .def("__or__", &Edit::template operator|<TriangleMesh>, py::is_operator())
        .def("__and__", &Edit::template operator&<PolygonMesh>, py::is_operator())
        .def("__and__", &Edit::template operator&<TriangleMesh>, py::is_operator())
        .def("__sub__", &Edit::template operator-<PolygonMesh>, py::is_operator())
        .def("__sub__", &Edit::template operator-<TriangleMesh>, py::is_operator());
    if constexpr (std::is_same_v<Mesh, PolygonMesh>) {
        edit.def("subdivide", [](const Edit& edit, int levels, SubdivisionScheme scheme, bool keepCorners,
                                 bool limitSurface, int cornerPatchLevel, bool smoothCornerAttributes) {
            return edit.subdivide({levels, scheme, keepCorners, limitSurface, cornerPatchLevel, smoothCornerAttributes});
        }, py::arg("levels") = 1, py::arg("scheme") = SubdivisionScheme::catmullClark,
           py::arg("keep_corners") = false, py::arg("limit_surface") = true, py::arg("corner_patch_level") = 0,
           py::arg("smooth_corner_attributes") = true,
           "Subdivide every polygon, interpolating the mesh's attributes. See subdivideMesh.");
    }
    module.def("MeshEdit", [](const Mesh& mesh) { return mesh.edit(); }, py::arg("mesh"));
}

template <typename Mesh>
void bindResult(py::module_& module, const char* name) {
    using Result = BooleanResult<Mesh>;
    py::class_<Result>(module, name)
        .def_readonly("mesh", &Result::mesh)
        .def_readonly("face_origins", &Result::faceOrigins);
}

} // namespace

void bindSplines(py::module_&);

void bindGeometry(py::module_& root) {
    using namespace geom;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("geom", "Mesh topology, spatial queries, and solid Boolean operations.");
    py::class_<BoundingBox>(module, "BoundingBox")
        .def(py::init<>())
        .def(py::init([](const Position& min, const Position& max) {
            BoundingBox box;
            box.min = point(min);
            box.max = point(max);
            if (!box.valid() || !box.contains(box.min))
                throw py::value_error("invalid bounding box limits");
            return box;
        }), py::arg("min"), py::arg("max"))
        .def_property_readonly("min", [](const BoundingBox& box) { return exportValue(box.min); })
        .def_property_readonly("max", [](const BoundingBox& box) { return exportValue(box.max); })
        .def_property_readonly("valid", &BoundingBox::valid)
        .def("extend", [](BoundingBox& box, const Position& vertex) { box.extend(point(vertex)); }, py::arg("point"))
        .def("contains", [](const BoundingBox& box, const Position& p) { return box.contains(point(p)); })
        .def("overlaps", &BoundingBox::overlaps)
        .def("intersect", [](const BoundingBox& box, const Position& origin, const Position& direction, float tmax) {
            return box.intersect(point(origin), point(direction), tmax);
        }, py::arg("origin"), py::arg("direction"), py::arg("tmax") = 1e12f);
    py::class_<Plane>(module, "Plane", "A plane given by dot(normal, point) = offset.")
        .def(py::init([](const Position& normal, double offset) { return Plane{point(normal), offset}; }),
             py::arg("normal"), py::arg("offset") = 0)
        .def_property_readonly("normal", [](const Plane& plane) { return exportValue(plane.normal); })
        .def_readonly("offset", &Plane::offset);
    py::enum_<SolidIssueCode>(module, "SolidIssueCode")
        .value("INVALID_GEOMETRY", SolidIssueCode::invalid_geometry)
        .value("DEGENERATE_FACE", SolidIssueCode::degenerate_face)
        .value("BOUNDARY_EDGE", SolidIssueCode::boundary_edge)
        .value("NON_MANIFOLD_EDGE", SolidIssueCode::non_manifold_edge)
        .value("NON_MANIFOLD_VERTEX", SolidIssueCode::non_manifold_vertex)
        .value("INCONSISTENT_WINDING", SolidIssueCode::inconsistent_winding)
        .value("NON_ORIENTABLE", SolidIssueCode::non_orientable)
        .value("INVERTED_SHELL", SolidIssueCode::inverted_shell)
        .value("SELF_INTERSECTION", SolidIssueCode::self_intersection);
    py::class_<SolidIssue>(module, "SolidIssue")
        .def_readonly("code", &SolidIssue::code)
        .def_readonly("face", &SolidIssue::face)
        .def_readonly("other_face", &SolidIssue::otherFace)
        .def_readonly("message", &SolidIssue::message);
    py::class_<SolidValidation>(module, "SolidValidation")
        .def_property_readonly("valid", &SolidValidation::valid)
        .def_readonly("issues", &SolidValidation::issues)
        .def("__bool__", &SolidValidation::valid);
    py::enum_<AttributeType>(module, "AttributeType")
        .value("FLOAT", AttributeType::scalar)
        .value("INT", AttributeType::integer)
        .value("UINT", AttributeType::unsignedInteger)
        .value("BOOL", AttributeType::boolean)
        .value("VEC2", AttributeType::vec2)
        .value("VEC3", AttributeType::vec3)
        .value("VEC4", AttributeType::vec4)
        .value("IVEC3", AttributeType::ivec3)
        .value("UVEC4", AttributeType::uvec4);
    py::class_<DynamicAttributeSet>(module, "Attributes")
        .def("__len__", &DynamicAttributeSet::size)
        .def_property_readonly("names", [](const DynamicAttributeSet& data) {
            std::vector<std::string> result;
            for (const auto& name : data.attributes())
                result.emplace_back(name);
            std::ranges::sort(result);
            return result;
        })
        .def("type", &attributeType, py::arg("name"))
        .def("__getitem__", [](const DynamicAttributeSet& data, std::string_view name) {
            return withAttributeType(attributeType(data, name), [&]<typename T> {
                return py::cast(values(data.data<T>(name), data.size()));
            });
        })
        .def("set", &setAttribute, py::arg("name"), py::arg("type"), py::arg("values"));

    py::class_<Vertex>(module, "Vertex")
        .def_property_readonly("index", &Vertex::index)
        .def_property_readonly("position", [](const Vertex& v) { return exportValue(v.position()); })
        .def_property_readonly("corners", [](const py::object& self) {
            return topologyRange(self, self.cast<const Vertex&>().corners());
        });
    py::class_<Edge> edgeClass(module, "Edge");
    py::class_<Loop> loopClass(module, "Loop");
    py::class_<Polygon> polygonClass(module, "Polygon");
    py::class_<Corner>(module, "Corner")
        .def_property_readonly("index", &Corner::index)
        .def("vertex", &Corner::vertex, py::keep_alive<0, 1>())
        .def("loop", &Corner::loop, py::keep_alive<0, 1>())
        .def("polygon", &Corner::polygon, py::keep_alive<0, 1>())
        .def("edge", &Corner::edge, py::keep_alive<0, 1>())
        .def("next", &Corner::next, py::keep_alive<0, 1>())
        .def("previous", &Corner::prev, py::keep_alive<0, 1>())
        .def("opposite", [](const Corner& corner) -> std::optional<Corner> {
            auto other = corner.opp();
            return other.isValid() ? std::optional(other) : std::nullopt;
        }, py::keep_alive<0, 1>());
    edgeClass
        .def_property_readonly("index", &Edge::index)
        .def("first_corner", &Edge::firstCorner, py::keep_alive<0, 1>())
        .def("second_corner", [](const Edge& edge) -> std::optional<Corner> {
            auto corner = edge.secondCorner();
            return corner.isValid() ? std::optional(corner) : std::nullopt;
        }, py::keep_alive<0, 1>())
        .def_property_readonly("is_outer_boundary", &Edge::isOuterBoundary)
        .def_property_readonly("is_inner_boundary", &Edge::isInnerBoundary);
    loopClass
        .def_property_readonly("index", &Loop::index)
        .def_property_readonly("is_interior", &Loop::isInterior)
        .def_property_readonly("corners", [](const py::object& self) {
            return topologyRange(self, self.cast<const Loop&>().corners());
        })
        .def("polygon", &Loop::polygon, py::keep_alive<0, 1>());
    polygonClass
        .def_property_readonly("index", &Polygon::index)
        .def_property_readonly("loops", [](const py::object& self) {
            return topologyRange(self, self.cast<const Polygon&>().loops());
        })
        .def_property_readonly("corners", [](const py::object& self) {
            return topologyRange(self, self.cast<const Polygon&>().corners());
        })
        .def_property_readonly("bounds", &Polygon::bbox)
        .def_property_readonly("centroid", [](const Polygon& face) { return exportValue(face.centroid()); })
        .def("intersect", [](const Polygon& face, const Position& origin, const Position& direction, float tmax) {
            return face.intersect(point(origin), point(direction), tmax);
        }, py::arg("origin"), py::arg("direction"), py::arg("tmax") = 1e12f);
    py::class_<Triangle>(module, "Triangle")
        .def_property_readonly("index", &Triangle::index)
        .def("vertex", [](const Triangle& triangle, int index) {
            return exportValue(triangle.vertex(checkedIndex(index, 3)));
        }, py::arg("index"))
        .def_property_readonly("bounds", &Triangle::bbox)
        .def_property_readonly("centroid", [](const Triangle& face) { return exportValue(face.centroid()); })
        .def("intersect", [](const Triangle& face, const Position& origin, const Position& direction, float tmax) {
            return face.intersect(point(origin), point(direction), tmax);
        }, py::arg("origin"), py::arg("direction"), py::arg("tmax") = 1e12f);
    py::class_<TriangulationMap>(module, "TriangulationMap")
        .def_property_readonly("triangles", [](const TriangulationMap& map) {
            return values(map.triangles.data(), static_cast<int>(map.triangles.size()));
        })
        .def_readonly("polygon_indices", &TriangulationMap::polyIndices);
    py::class_<VertexSplitMap>(module, "VertexSplitMap")
        .def_readonly("corner_to_render", &VertexSplitMap::c2r)
        .def_readonly("render_to_vertex", &VertexSplitMap::r2t)
        .def_readonly("corner_counts", &VertexSplitMap::n_c);
    auto polygons = py::class_<PolygonMesh>(module, "PolygonMesh");
    auto triangles = py::class_<TriangleMesh>(module, "TriangleMesh");
    bindBVH<PolygonMesh, Polygon>(module, "PolygonBVH");
    bindBVH<TriangleMesh, Triangle>(module, "TriangleBVH");
    py::enum_<SubdivisionScheme>(module, "SubdivisionScheme")
        .value("CATMULL_CLARK", SubdivisionScheme::catmullClark)
        .value("BILINEAR", SubdivisionScheme::bilinear);
    bindEdit<PolygonMesh>(module, "PolygonMeshEdit");
    bindEdit<TriangleMesh>(module, "TriangleMeshEdit");
    polygons.def(py::init<>())
        .def(py::init([](const std::vector<Position>& positions, const std::vector<std::vector<int>>& faces) {
            std::vector<std::vector<std::vector<int>>> withLoops;
            withLoops.reserve(faces.size());
            for (const auto& face : faces)
                withLoops.push_back({face});
            return PolygonMesh::fromLoops(nativeValues<Vec3f>(positions), withLoops);
        }), py::arg("positions"), py::arg("faces"))
        .def_static("from_loops", [](const std::vector<Position>& positions,
                                    const std::vector<std::vector<std::vector<int>>>& faces) {
            return PolygonMesh::fromLoops(nativeValues<Vec3f>(positions), faces);
        }, py::arg("positions"), py::arg("faces"))
        .def_static("cuboid", &PolygonMesh::cuboid, py::arg("x") = 1, py::arg("y") = 1, py::arg("z") = 1)
        .def_property("positions", [](const PolygonMesh& mesh) {
            return values(mesh.positions(), mesh.numVertices());
        }, &setPositions<PolygonMesh>)
        .def_property_readonly("faces", [](const PolygonMesh& mesh) {
            std::vector<std::vector<std::vector<int>>> faces;
            for (int face = 0; face < mesh.numPolygons(); ++face) {
                auto& loops = faces.emplace_back();
                for (const auto& loop : mesh.poly(face).loops()) {
                    auto& vertices = loops.emplace_back();
                    for (const auto& corner : loop.corners())
                        vertices.push_back(corner.vertex().index());
                }
            }
            return faces;
        })
        .def_property_readonly("num_vertices", &PolygonMesh::numVertices)
        .def_property_readonly("num_corners", &PolygonMesh::numCorners)
        .def_property_readonly("num_edges", &PolygonMesh::numEdges)
        .def_property_readonly("num_loops", &PolygonMesh::numLoops)
        .def_property_readonly("num_polygons", &PolygonMesh::numPolygons)
        .def_property_readonly("vertex_attributes", [](PolygonMesh& mesh) -> DynamicAttributeSet& { return mesh.vertices; },
                               Policy::reference_internal)
        .def_property_readonly("edge_attributes", [](PolygonMesh& mesh) -> DynamicAttributeSet& { return mesh.edges; },
                               Policy::reference_internal)
        .def_property_readonly("corner_attributes", [](PolygonMesh& mesh) -> DynamicAttributeSet& { return mesh.corners; },
                               Policy::reference_internal)
        .def_property_readonly("loop_attributes", [](PolygonMesh& mesh) -> DynamicAttributeSet& { return mesh.loops; },
                               Policy::reference_internal)
        .def_property_readonly("polygon_attributes", [](PolygonMesh& mesh) -> DynamicAttributeSet& { return mesh.polygons; },
                               Policy::reference_internal)
        .def("vertex", [](const PolygonMesh& mesh, int i) { return mesh.vertex(checkedIndex(i, mesh.numVertices())); },
             py::keep_alive<0, 1>())
        .def("corner", [](const PolygonMesh& mesh, int i) { return mesh.corner(checkedIndex(i, mesh.numCorners())); },
             py::keep_alive<0, 1>())
        .def("edge", [](const PolygonMesh& mesh, int i) { return mesh.edge(checkedIndex(i, mesh.numEdges())); },
             py::keep_alive<0, 1>())
        .def("loop", [](const PolygonMesh& mesh, int i) { return mesh.loop(checkedIndex(i, mesh.numLoops())); },
             py::keep_alive<0, 1>())
        .def("polygon", [](const PolygonMesh& mesh, int i) { return mesh.poly(checkedIndex(i, mesh.numPolygons())); },
             py::keep_alive<0, 1>())
        .def("triangulate", &PolygonMesh::triangulate, py::arg("force_ccw") = true)
        .def("vertex_split", [](const PolygonMesh& mesh, const std::vector<std::string>& attributes) {
            std::vector<std::function<bool(int, int)>> checks;
            for (const auto& name : attributes) {
                withAttributeType(attributeType(mesh.corners, name), [&]<typename T> {
                    const auto* data = mesh.corners.data<T>(name);
                    checks.emplace_back([data](int a, int b) { return exportValue(data[a]) == exportValue(data[b]); });
                });
            }
            return mesh.vertexSplit([&](int a, int b) {
                return std::ranges::all_of(checks, [&](const auto& same) { return same(a, b); });
            });
        }, py::arg("corner_attributes") = std::vector<std::string>{})
        .def("calculate_polygon_normals", &PolygonMesh::calculatePolygonNormals)
        .def("calculate_vertex_normals", &PolygonMesh::calculateVertexNormals)
        .def("calculate_corner_normals", &PolygonMesh::calculateCornerNormals)
        .def("to_triangle_mesh", &PolygonMesh::toTriangleMesh)
        .def_property_readonly("bounds", &PolygonMesh::bounds)
        .def("signed_volume", &PolygonMesh::signedVolume)
        .def("connected_components", &PolygonMesh::connectedComponents)
        .def("validate_solid", &PolygonMesh::validateSolid)
        .def("bounding_volume_hierarchy", [](const PolygonMesh& mesh) { return MeshBVH<PolygonMesh, Polygon>(mesh); })
        .def("edit", &PolygonMesh::edit);
    triangles.def(py::init<>())
        .def(py::init([](const std::vector<Position>& positions, const std::vector<std::array<int, 3>>& indices) {
            return TriangleMesh::fromTriangles(nativeValues<Vec3f>(positions), nativeValues<Vec3i>(indices));
        }), py::arg("positions"), py::arg("triangles"))
        .def(py::init([](const PolygonMesh& mesh) { return mesh.toTriangleMesh(); }), py::arg("mesh"))
        .def_static("convex_hull", [](const std::vector<Position>& positions) {
            auto points = nativeValues<Vec3f>(positions);
            py::gil_scoped_release release;
            return TriangleMesh::convexHull(points);
        }, py::arg("positions"))
        .def_property("positions", [](const TriangleMesh& mesh) {
            return values(mesh.positions(), mesh.numVertices());
        }, &setPositions<TriangleMesh>)
        .def_property("topology_vertices", &topologyVertices, &setTopologyVertices)
        .def_property_readonly("triangles", [](const TriangleMesh& mesh) {
            return values(mesh.indices(), mesh.numTriangles());
        })
        .def_property_readonly("num_vertices", &TriangleMesh::numVertices)
        .def_property_readonly("num_triangles", &TriangleMesh::numTriangles)
        .def_property_readonly("vertex_attributes", [](TriangleMesh& mesh) -> DynamicAttributeSet& { return mesh.vertices; },
                               Policy::reference_internal)
        .def_property_readonly("triangle_attributes", [](TriangleMesh& mesh) -> DynamicAttributeSet& { return mesh.triangles; },
                               Policy::reference_internal)
        .def("triangle", [](const TriangleMesh& mesh, int i) {
            return mesh.triangle(checkedIndex(i, mesh.numTriangles()));
        }, py::keep_alive<0, 1>())
        .def("bounding_volume_hierarchy", [](const TriangleMesh& mesh) { return MeshBVH<TriangleMesh, Triangle>(mesh); })
        .def_property_readonly("bounds", &TriangleMesh::bounds)
        .def("signed_volume", &TriangleMesh::signedVolume)
        .def("connected_components", &TriangleMesh::connectedComponents)
        .def("validate_solid", &TriangleMesh::validateSolid)
        .def("edit", &TriangleMesh::edit);

    using SDF = SignedDistanceField;
    py::class_<SDF>(module, "SignedDistanceField", "A regular float32 signed distance grid.", py::buffer_protocol())
        .def(py::init([](const Position& origin, SDF::Size size, float spacing, const py::buffer& values) {
            const auto buffer = values.request();
            if (!buffer.item_type_is_equivalent_to<float>() || buffer.size < 0 || buffer.size > 32 * 1024 * 1024)
                throw py::value_error("SDF values must be native float32 and contain at most 32 million samples");
            py::ssize_t stride = sizeof(float);
            for (int axis = buffer.ndim; axis-- > 0;) {
                if (buffer.shape[axis] > 1 && buffer.strides[axis] != stride)
                    throw py::value_error("SDF values must be contiguous in x-fastest order");
                stride *= buffer.shape[axis];
            }
            std::vector<float> samples(buffer.size);
            if (!samples.empty())
                std::memcpy(samples.data(), buffer.ptr, samples.size() * sizeof(float));
            return SDF(point(origin), size, spacing, std::move(samples));
        }), py::arg("origin"), py::arg("size"), py::arg("voxel_size"), py::arg("values"))
        .def_static("from_mesh", [](const TriangleMesh& mesh, float voxelSize, float padding) {
            TriangleMesh snapshot(mesh);
            py::gil_scoped_release release;
            return SDF::fromMesh(snapshot, voxelSize, padding);
        }, py::arg("mesh"), py::arg("voxel_size"), py::arg("padding") = 0)
        .def_static("from_mesh", [](const PolygonMesh& mesh, float voxelSize, float padding) {
            PolygonMesh snapshot(mesh);
            py::gil_scoped_release release;
            return SDF::fromMesh(snapshot, voxelSize, padding);
        }, py::arg("mesh"), py::arg("voxel_size"), py::arg("padding") = 0)
        .def_property_readonly("origin", [](const SDF& field) { return exportValue(field.origin()); })
        .def_property_readonly("size", &SDF::size)
        .def_property_readonly("voxel_size", &SDF::voxelSize)
        .def("sample", [](const SDF& field, const Position& at) {
            const auto sample = field.sample(point(at));
            return std::pair{sample.distance, exportValue(sample.gradient)};
        }, py::arg("point"))
        .def("to_mesh", &SDF::toMesh, py::arg("offset") = 0, py::kw_only(), py::arg("allow_open") = false,
             py::call_guard<py::gil_scoped_release>())
        .def_buffer([](const SDF& field) {
            const auto [x, y, z] = field.size();
            const auto element = py::ssize_t(sizeof(float));
            return py::buffer_info(const_cast<float*>(field.values().data()), element, py::format_descriptor<float>::format(),
                                   3, {z, y, x}, {element * x * y, element * x, element}, true);
        });

    py::enum_<BooleanOp>(module, "BooleanOp")
        .value("UNION", BooleanOp::unite)
        .value("INTERSECTION", BooleanOp::intersection)
        .value("DIFFERENCE", BooleanOp::difference);
    py::enum_<MeshOperand>(module, "MeshOperand")
        .value("LEFT", MeshOperand::left)
        .value("RIGHT", MeshOperand::right);
    py::class_<FaceOrigin>(module, "FaceOrigin")
        .def_readonly("operand", &FaceOrigin::operand)
        .def_readonly("face", &FaceOrigin::face)
        .def_readonly("reversed", &FaceOrigin::reversed);
    bindResult<PolygonMesh>(module, "PolygonBooleanResult");
    bindResult<TriangleMesh>(module, "TriangleBooleanResult");
    bindSplines(module);
    module.def("boolean", py::overload_cast<const PolygonMesh&, const PolygonMesh&, BooleanOp>(&meshBoolean),
               py::arg("left"), py::arg("right"), py::arg("op"));
    module.def("boolean", py::overload_cast<const PolygonMesh&, const TriangleMesh&, BooleanOp>(&meshBoolean),
               py::arg("left"), py::arg("right"), py::arg("op"));
    module.def("boolean", py::overload_cast<const TriangleMesh&, const PolygonMesh&, BooleanOp>(&meshBoolean),
               py::arg("left"), py::arg("right"), py::arg("op"));
    module.def("boolean", py::overload_cast<const TriangleMesh&, const TriangleMesh&, BooleanOp>(&meshBoolean),
               py::arg("left"), py::arg("right"), py::arg("op"));
}

} // namespace hotfish::python
