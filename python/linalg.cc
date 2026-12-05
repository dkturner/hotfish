// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "bindings.hpp"

#include <hotfish/linalg.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <pybind11/operators.h>

namespace hotfish::python {
namespace {

using namespace hotfish::linalg;

int checkedIndex(py::ssize_t index, int size) {
    if (index < 0)
        index += size;
    if (index < 0 || index >= size)
        throw py::index_error();
    return static_cast<int>(index);
}

template <typename Vec, int Size>
auto bindVector(py::module_& module, const char* name) {
    static_assert(sizeof(Vec) == Size * sizeof(float));
    return py::class_<Vec>(module, name, py::buffer_protocol())
        .def(py::init<>())
        .def(py::init<float>(), py::arg("value"))
        .def("__len__", [](const Vec&) { return Size; })
        .def("__getitem__", [](const Vec& v, py::ssize_t i) { return v[checkedIndex(i, Size)]; })
        .def("__setitem__", [](Vec& v, py::ssize_t i, float value) { v[checkedIndex(i, Size)] = value; })
        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * float())
        .def(float() * py::self)
        .def(py::self / float())
        .def_buffer([](Vec& v) {
            return py::buffer_info(&v.x, sizeof(float), py::format_descriptor<float>::format(),
                                   1, {Size}, {sizeof(float)});
        });
}

glm::vec3 toGlm(const Vec3f& v) { return {v.x, v.y, v.z}; }
glm::vec4 toGlm(const Vec4f& v) { return {v.x, v.y, v.z, v.w}; }
glm::quat toGlmQuaternion(const Vec4f& q) { return {q.w, q.x, q.y, q.z}; }
Vec4f toHotfish(const glm::vec4& v) { return {v.x, v.y, v.z, v.w}; }
Vec4f toHotfish(const glm::quat& q) { return {q.x, q.y, q.z, q.w}; }
glm::mat4 toGlm(const Mat4f& m) { return {toGlm(m[0]), toGlm(m[1]), toGlm(m[2]), toGlm(m[3])}; }
Mat4f toHotfish(const glm::mat4& m) {
    return {toHotfish(m[0]), toHotfish(m[1]), toHotfish(m[2]), toHotfish(m[3])};
}

} // namespace

void bindLinalg(py::module_& root) {
    auto module = root.def_submodule("linalg", "Single-precision vectors and column-major transforms.");
    bindVector<Vec2f, 2>(module, "Vec2f")
        .def(py::init<float, float>(), py::arg("x"), py::arg("y"))
        .def_readwrite("x", &Vec2f::x)
        .def_readwrite("y", &Vec2f::y);
    bindVector<Vec3f, 3>(module, "Vec3f")
        .def(py::init<float, float, float>(), py::arg("x"), py::arg("y"), py::arg("z"))
        .def_readwrite("x", &Vec3f::x)
        .def_readwrite("y", &Vec3f::y)
        .def_readwrite("z", &Vec3f::z);
    bindVector<Vec4f, 4>(module, "Vec4f")
        .def(py::init<float, float, float, float>(), py::arg("x"), py::arg("y"), py::arg("z"), py::arg("w"))
        .def_readwrite("x", &Vec4f::x)
        .def_readwrite("y", &Vec4f::y)
        .def_readwrite("z", &Vec4f::z)
        .def_readwrite("w", &Vec4f::w);

    static_assert(sizeof(Mat4f) == 16 * sizeof(float));
    py::class_<Mat4f>(module, "Mat4f", py::buffer_protocol(),
                      "A 4x4 float matrix indexed by column, then row.")
        .def(py::init<>())
        .def(py::init<const Vec4f&, const Vec4f&, const Vec4f&, const Vec4f&>(),
             py::arg("column0"), py::arg("column1"), py::arg("column2"), py::arg("column3"))
        .def_static("identity", &Mat4f::I)
        .def("__len__", [](const Mat4f&) { return 4; })
        .def("__getitem__", [](Mat4f& m, py::ssize_t col) -> Vec4f& { return m[checkedIndex(col, 4)]; },
             py::return_value_policy::reference_internal)
        .def("__setitem__", [](Mat4f& m, py::ssize_t col, const Vec4f& v) { m[checkedIndex(col, 4)] = v; })
        .def(py::self * py::self)
        .def(py::self * Vec4f())
        .def_buffer([](Mat4f& m) {
            return py::buffer_info(&m[0].x, sizeof(float), py::format_descriptor<float>::format(),
                                   2, {4, 4}, {sizeof(Vec4f), sizeof(float)});
        });

    module.def("look_at", [](const Vec3f& eye, const Vec3f& target, const Vec3f& up) {
        return toHotfish(glm::lookAtRH(toGlm(eye), toGlm(target), toGlm(up)));
    }, py::arg("eye"), py::arg("target"), py::arg("up"));
    module.def("perspective", [](float fov, float aspect, float nearPlane, float farPlane) {
        return toHotfish(glm::perspectiveRH_NO(fov, aspect, nearPlane, farPlane));
    }, "Build a right-handed projection with clip depth in [-1, 1].",
       py::arg("fov_radians"), py::arg("aspect"), py::arg("near"), py::arg("far"));
    module.def("inverse", [](const Mat4f& m) { return toHotfish(glm::inverse(toGlm(m))); }, py::arg("matrix"));
    module.def("translation", [](const Vec3f& v) { return linalg::translate(Mat4f::I(), v.x, v.y, v.z); },
               py::arg("offset"));
    module.def("rotation_from_axis_angle", [](const Vec3f& axis, float angle) {
        return linalg::rotationFromAxisAngle(axis.x, axis.y, axis.z, angle);
    }, py::arg("axis"), py::arg("angle_radians"));
    module.def("quaternion_from_rotation", [](const Mat4f& m) { return toHotfish(glm::quat_cast(toGlm(m))); },
               "Convert a rotation matrix to an (x, y, z, w) quaternion.", py::arg("matrix"));
    module.def("rotation_from_quaternion", [](const Vec4f& q) { return linalg::rotationFromQuaternion(q); },
               py::arg("quaternion"));
    module.def("slerp", [](const Vec4f& a, const Vec4f& b, float t) {
        return toHotfish(glm::slerp(toGlmQuaternion(a), toGlmQuaternion(b), t));
    }, "Interpolate two unit quaternions stored as (x, y, z, w).", py::arg("a"), py::arg("b"), py::arg("t"));
}

} // namespace hotfish::python
