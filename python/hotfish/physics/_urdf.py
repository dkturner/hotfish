# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Import a tree of URDF rigid links into a Hotfish model."""

from dataclasses import dataclass, field
from functools import cached_property
from math import cos, hypot, isfinite, pi, sin, tau
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree

from .. import geom, linalg
from ._mesh import BodyMesh
from .._hotfish.physics import (
    Box, ContactMaterial, Joint, JointType, MassProperties, Model, Pose, RigidBody,
    SDFCollider, Sphere,
)


@dataclass(frozen=True)
class URDFRobot:
    """Imported model and name-to-handle mappings. Motor values are action indices."""

    name: str
    root_link: str
    model: Model
    links: Mapping[str, RigidBody]
    joints: Mapping[str, Joint]
    motors: Mapping[str, int]
    _shapes: tuple = field(repr=False)

    @cached_property
    def meshes(self):
        """Body-local collision meshes labelled by link name, built on first access."""
        return tuple(BodyMesh(self.links[name], shape.mesh().to_triangle_mesh(), name)
                     for name, shape in self._shapes)


@dataclass(frozen=True)
class _Shape:
    kind: str
    dimensions: tuple

    def mesh(self):
        if self.kind == "box":
            return geom.PolygonMesh.cuboid(*self.dimensions)
        sides = 24
        circle = [(cos(tau * i / sides), sin(tau * i / sides)) for i in range(sides)]
        radius = self.dimensions[0]
        sphere = self.kind == "sphere"
        if sphere:
            latitudes = [pi * (i / 12 - .5) for i in range(1, 12)]
            rings = [(radius * cos(a), radius * sin(a)) for a in latitudes]
        else:
            length = self.dimensions[1]
            rings = [(radius, -length / 2), (radius, length / 2)]
        points = [(r * x, r * y, z) for r, z in rings for x, y in circle]
        faces = []
        for row in range(len(rings) - 1):
            lower = row * sides
            upper = lower + sides
            for i in range(sides):
                j = (i + 1) % sides
                faces.append((lower + i, lower + j, upper + j, upper + i))
        top = len(points) - sides
        if sphere:
            bottom_pole, top_pole = len(points), len(points) + 1
            points.extend([(0, 0, -radius), (0, 0, radius)])
            for i in range(sides):
                j = (i + 1) % sides
                faces.extend([(j, i, bottom_pole), (top + i, top + j, top_pole)])
        else:
            faces.extend([tuple(reversed(range(sides))), tuple(range(top, top + sides))])
        return geom.PolygonMesh(points, faces)

    def collider(self):
        if self.kind == "box":
            return Box(self.dimensions)
        if self.kind == "sphere":
            return Sphere(self.dimensions[0])
        voxel = max(self.dimensions) / 32
        grid = geom.SignedDistanceField.from_mesh(self.mesh(), voxel_size=voxel, padding=2 * voxel)
        return SDFCollider(grid)


def _number(element, attribute):
    try:
        value = float(element.attrib[attribute])
    except (KeyError, ValueError) as error:
        raise ValueError(f"<{element.tag}> needs a numeric {attribute!r} attribute") from error
    if not isfinite(value):
        raise ValueError(f"<{element.tag}> {attribute!r} must be finite")
    return value


def _vector(element, attribute, default=None):
    if attribute not in element.attrib and default is not None:
        return default
    try:
        values = tuple(float(x) for x in element.attrib[attribute].split())
    except (KeyError, ValueError) as error:
        raise ValueError(f"<{element.tag}> needs three numbers in {attribute!r}") from error
    if len(values) != 3 or not all(map(isfinite, values)):
        raise ValueError(f"<{element.tag}> {attribute!r} must contain three finite numbers")
    return values


def _child(element, tag):
    child = element.find(tag)
    if child is None:
        raise ValueError(f"<{element.tag}> requires <{tag}>")
    return child


def _named_children(root, tag):
    result = {}
    for item in root.findall(tag):
        name = item.get("name")
        if not name or name in result:
            raise ValueError(f"<{tag}> names must be nonempty and unique ({name!r})")
        result[name] = item
    return result


def _origin(element):
    origin = element.find("origin")
    if origin is None:
        return linalg.Mat4f.identity()
    roll, pitch, yaw = _vector(origin, "rpy", (0, 0, 0))
    x = linalg.rotation_from_axis_angle(linalg.Vec3f(1, 0, 0), roll)
    y = linalg.rotation_from_axis_angle(linalg.Vec3f(0, 1, 0), pitch)
    z = linalg.rotation_from_axis_angle(linalg.Vec3f(0, 0, 1), yaw)
    result = z * y * x
    result[3] = linalg.Vec4f(*_vector(origin, "xyz", (0, 0, 0)), 1)
    return result


def _geometry(collision):
    geometry = _child(collision, "geometry")
    if len(geometry) != 1:
        raise ValueError("<geometry> needs exactly one shape")
    shape = geometry[0]
    if shape.tag == "box":
        dimensions = _vector(shape, "size")
    elif shape.tag == "sphere":
        dimensions = (_number(shape, "radius"),)
    elif shape.tag == "cylinder":
        dimensions = (_number(shape, "radius"), _number(shape, "length"))
    else:
        raise ValueError(f"unsupported collision geometry <{shape.tag}>")
    if min(dimensions) <= 0:
        raise ValueError("collision dimensions must be positive")
    return _Shape(shape.tag, dimensions)


def _mass_properties(link, collision_frame):
    inertial = _child(link, "inertial")
    center_frame = linalg.inverse(collision_frame) * _origin(inertial)
    inertia = _child(inertial, "inertia")
    xx, yy, zz, xy, xz, yz = (_number(inertia, name) for name in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    matrix = ((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))

    def rotated(i, j):
        return sum(center_frame[a][i] * matrix[a][b] * center_frame[b][j]
                   for a in range(3) for b in range(3))

    return MassProperties(_number(_child(inertial, "mass"), "value"),
                          tuple(rotated(i, i) for i in range(3)),
                          tuple(center_frame[3])[:3],
                          (rotated(0, 1), rotated(0, 2), rotated(1, 2)))


@dataclass(frozen=True)
class _Joint:
    parent: str
    child: str
    frame: linalg.Mat4f
    kind: JointType
    axis: tuple
    limits: tuple | None
    effort: float


def _joint(element, links):
    parent = _child(element, "parent").get("link")
    child = _child(element, "child").get("link")
    if parent not in links or child not in links or parent == child:
        raise ValueError("a joint requires distinct, declared parent and child links")
    kind = element.get("type")
    types = {"fixed": JointType.FIXED, "revolute": JointType.HINGE, "continuous": JointType.HINGE,
             "prismatic": JointType.SLIDER}
    if kind not in types:
        raise ValueError(f"unsupported joint type {kind!r}")
    if element.find("mimic") is not None:
        raise ValueError("mimic joints are unsupported")
    axis_node = element.find("axis")
    axis = (1, 0, 0) if axis_node is None or kind == "fixed" else _vector(axis_node, "xyz", (1, 0, 0))
    length = hypot(*axis)
    if not (length > 0 and isfinite(length)):
        raise ValueError("joint axis must have a finite, nonzero length")
    limits = None
    effort = 0.0
    if kind != "fixed":
        limit = element.find("limit")
        if kind in ("revolute", "prismatic"):
            limit = _child(element, "limit")
            limits = (_number(limit, "lower"), _number(limit, "upper"))
            if limits[0] > limits[1]:
                raise ValueError("joint lower limit exceeds its upper limit")
        if limit is not None and "effort" in limit.attrib:
            effort = _number(limit, "effort")
            if effort < 0:
                raise ValueError("joint effort must be nonnegative")
    return _Joint(parent, child, _origin(element), types[kind], tuple(v / length for v in axis), limits, effort)


def load_urdf(path, *, fixed_base=True, base_pose=None, gravity=(0, 0, -9.81), contact=None):
    """Load a URDF file into a new model with one primitive collider per physical link.

    Use a fixed base by default. Positive joint effort limits declare normalized motors.
    Link collision offsets and inertial frames are transformed into each collider's body frame.
    """
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as error:
        raise ValueError(f"invalid URDF XML: {error}") from error
    name = root.get("name")
    if root.tag != "robot" or not name:
        raise ValueError("URDF requires a named <robot> root")
    links = _named_children(root, "link")
    joints = {}
    children = {link: [] for link in links}
    parents = {}
    for joint_name, element in _named_children(root, "joint").items():
        try:
            joint = _joint(element, links)
            if joint.child in parents:
                raise ValueError(f"link {joint.child!r} has more than one parent")
        except ValueError as error:
            raise ValueError(f"joint {joint_name!r}: {error}") from error
        joints[joint_name] = joint
        parents[joint.child] = joint.parent
        children[joint.parent].append(joint)
    roots = links.keys() - parents.keys()
    if len(roots) != 1:
        raise ValueError("URDF links and joints must form a tree with one root")
    tree_root = physical_root = roots.pop()
    base_pose = base_pose if base_pose is not None else Pose()
    orientation = base_pose.orientation
    length = hypot(*orientation)
    if not (0 < length < float("inf")) or not all(map(isfinite, base_pose.position)):
        raise ValueError("base pose must be finite with a nonzero quaternion")
    initial = linalg.rotation_from_quaternion(linalg.Vec4f(*(x / length for x in orientation)))
    initial[3] = linalg.Vec4f(*base_pose.position, 1)
    frames = {tree_root: initial}
    ordered = [tree_root]
    for parent in ordered:
        for joint in children[parent]:
            frames[joint.child] = frames[parent] * joint.frame
            ordered.append(joint.child)
    if len(ordered) != len(links):
        raise ValueError("URDF contains a disconnected joint cycle")
    if fixed_base and links[tree_root].find("collision") is None:
        branches = children[tree_root]
        if len(branches) == 1 and branches[0].kind == JointType.FIXED:
            physical_root = branches[0].child

    model = Model(gravity)
    contact = contact if contact is not None else ContactMaterial()
    bodies, handles, motors = {}, {}, {}
    shapes = []
    colliders = {}
    for link_name, link in links.items():
        if link_name == tree_root and physical_root != tree_root:
            continue
        try:
            collisions = link.findall("collision")
            if len(collisions) != 1:
                raise ValueError("each physical link needs exactly one <collision>")
            collision = collisions[0]
            shape = _geometry(collision)
            if shape not in colliders:
                colliders[shape] = shape.collider()
            collider = colliders[shape]
            local = _origin(collision)
            world = frames[link_name] * local
            pose = Pose(tuple(world[3])[:3], tuple(linalg.quaternion_from_rotation(world)))
            if fixed_base and link_name == physical_root:
                body = model.add_static(collider, pose=pose, contact=contact)
            else:
                body = model.add_rigid(collider, pose=pose, contact=contact,
                                       mass_properties=_mass_properties(link, local))
        except ValueError as error:
            raise ValueError(f"link {link_name!r}: {error}") from error
        bodies[link_name] = body
        shapes.append((link_name, shape))
    for joint_name, joint in joints.items():
        if joint.parent not in bodies:
            continue  # The fixed joint from a collisionless world link.
        frame = frames[joint.child]
        axis = frame * linalg.Vec4f(*joint.axis, 0)
        try:
            handle = model.add_joint(joint.kind, bodies[joint.parent], bodies[joint.child],
                                     tuple(frame[3])[:3], tuple(axis)[:3], joint.limits)
            if joint.effort:
                motors[joint_name] = model.add_motor(handle, joint.effort)
        except ValueError as error:
            raise ValueError(f"joint {joint_name!r}: {error}") from error
        handles[joint_name] = handle
    return URDFRobot(name, physical_root, model, MappingProxyType(bodies), MappingProxyType(handles),
                     MappingProxyType(motors), tuple(shapes))


def import_urdf(model, path, *, fixed_base=True, base_pose=None, contact=None):
    """Add an articulated robot to an existing model and return its model-local handles.

    The robot is fully parsed and validated before any bodies are appended.
    The destination supplies gravity. Repeated imports have independent link,
    joint and motor mappings even when their URDF names match.
    """
    robot = load_urdf(path, fixed_base=fixed_base, base_pose=base_pose, contact=contact)
    bodies, joints, motors = model.append_rigid_assembly(robot.model)
    return URDFRobot(robot.name, robot.root_link, model,
                     MappingProxyType({name: RigidBody(bodies + int(body)) for name, body in robot.links.items()}),
                     MappingProxyType({name: Joint(joints + int(joint)) for name, joint in robot.joints.items()}),
                     MappingProxyType({name: motors + motor for name, motor in robot.motors.items()}),
                     robot._shapes)
