# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Structured subgraphs shared by scene materials, full-screen passes and compute."""

from contextlib import contextmanager
from math import isfinite, prod
from operator import index
from types import SimpleNamespace

from .. import direct, float32, int32, uint32
from .._hotfish import tensor
from .._hotfish.pyscene import ShaderGraph as _MaterialGraph, ShaderValue


_FLOATS = ("float", "vec2", "vec3", "vec4")
_TYPES = {float32: "float", int32: "int", uint32: "uint"}


class _Value:
    """A typed reference into one lexical scope of a shader."""
    _shader_local = True

    def __init__(self, graph, kind, name):
        self.graph, self.type, self.name = graph, kind, name
        self.scope = graph._scopes[-1]

    def __bool__(self):
        raise TypeError("use branch(), select() or when() for a shader condition")

    def __getitem__(self, i):
        if self.type not in _FLOATS[1:]:
            raise TypeError("expected a vector")
        n = int(self.type[-1])
        if not -n <= i < n:
            raise IndexError(i)
        return getattr(self, "xyzw"[i % n])

    def __getattr__(self, name):
        if self.type not in _FLOATS[1:] or not 1 <= len(name) <= 4 or not set(name) <= set("xyzw"[:int(self.type[-1])]):
            raise AttributeError(name)
        return self.graph._ref(_FLOATS[len(name)-1], self.graph._read(self).name + "." + name)

    def _op(self, op, other, reverse=False):
        a, b = (other, self) if reverse else (self, other)
        return self.graph._binary(op, a, b)

    def __add__(self, x): return self._op("+", x)
    def __radd__(self, x): return self._op("+", x, True)
    def __sub__(self, x): return self._op("-", x)
    def __rsub__(self, x): return self._op("-", x, True)
    def __mul__(self, x): return self._op("*", x)
    def __rmul__(self, x): return self._op("*", x, True)
    def __truediv__(self, x): return self._op("/", x)
    def __rtruediv__(self, x): return self._op("/", x, True)
    def __mod__(self, x): return self._op("%", x)
    def __pow__(self, x): return self.graph.pow(self, x)
    def __rpow__(self, x): return self.graph.pow(x, self)
    def __neg__(self): return self.graph._let(self.type, f"-({self.graph._read(self).name})")
    def __abs__(self): return self.graph.abs(self)
    def __lt__(self, x): return self._op("<", x)
    def __gt__(self, x): return self._op(">", x)
    def __le__(self, x): return self._op("<=", x)
    def __ge__(self, x): return self._op(">=", x)
    def __eq__(self, x): return self._op("==", x)
    def __ne__(self, x): return self._op("!=", x)
    def __and__(self, x): return self._op("&&", x)
    def __or__(self, x): return self._op("||", x)
    def __invert__(self): return self.graph._let("bool", "!" + self.graph._read(self, "bool").name)


def _view(source):
    if isinstance(source, tensor.Tensor):
        return source.view
    if isinstance(source, tensor.TensorView):
        return source
    raise TypeError("expected a Tensor or TensorView")


class _Storage:
    def __init__(self, graph, view, kind, access):
        self.graph, self.view, self.kind, self.access = graph, view, kind, access
        width = 16 if kind == "vec4" else 4
        if view.offset % width:
            raise ValueError("unaligned shader storage")
        self.offset = view.offset // width
        self.name = f"@storage{len(graph._storage)}@"
        graph._storage.append(self)

    def _at(self, i):
        return f"{self.name}[{self.offset} + {self.graph._read(i, 'int').name}]"

    def __getitem__(self, i):
        if self.access == "write":
            raise ValueError("cannot read write-only shader storage")
        return self.graph._let(self.kind, self._at(i))

    def __setitem__(self, i, value):
        if self.access == "read":
            raise ValueError("cannot write read-only shader storage")
        self.graph._emit(f"{self._at(i)} = {self.graph._read(value, self.kind).name};")

    def atomic_add(self, i, value):
        """Accumulate one integer without requiring floating point atomics."""
        if self.kind not in ("int", "uint") or self.access != "update":
            raise TypeError("atomic_add needs int32 or uint32 storage with update access")
        self.graph._emit(f"atomicAdd({self._at(i)}, {self.graph._read(value, self.kind).name});")


class _Field:
    def __init__(self, graph, source, bounds):
        self.graph = graph
        view = _view(source)
        if view.dtype != float32 or len(view.shape) not in (3, 4):
            raise ValueError("a field needs a float32 tensor shaped (z, y, x[, channels])")
        channels = 1 if len(view.shape) == 3 else view.shape[3]
        if channels not in range(1, 5) or min(view.shape) < 1:
            raise ValueError("expected a nonempty field with 1 to 4 channels")
        self.kind = _FLOATS[channels-1]
        lo, hi = (tuple(map(float, corner)) for corner in bounds)
        if len(lo) != 3 or len(hi) != 3 or not all(isfinite(a) and isfinite(b) and a < b for a, b in zip(lo, hi)):
            raise ValueError("expected finite, ordered 3D field bounds")
        sx, sy, sz = view.strides[2::-1]
        packed = (channels == 4 and view.strides[3] == 1 and view.offset % 16 == 0
                  and all(s % 4 == 0 for s in (sx, sy, sz)))
        buf = graph._bind(view, "vec4" if packed else "float", "read")
        unit = 4 if packed else 1

        # Interpolate eight corners. Addressing uses the tensor's actual element
        # strides, including channel stride and subview origin.
        def corner(x, y, z):
            at = f"{buf.offset}+{x}.x*{sx//unit}+{y}.y*{sy//unit}+{z}.z*{sz//unit}"
            if packed or channels == 1:
                return f"{buf.name}[{at}]"
            parts = [f"{buf.name}[{at}+{c*view.strides[3]}]" for c in range(channels)]
            return f"{self.kind}({', '.join(parts)})"

        rows = [f"mix({corner('a', y, z)}, {corner('b', y, z)}, t.x)" for z in 'ab' for y in 'ab']
        self.name = f"@block@sample{len(graph._helpers)}"
        dims = tuple(v-1 for v in view.shape[2::-1])
        graph._helpers.append(f"""
{self.kind} {self.name}(vec3 p) {{
    const ivec3 last = ivec3{dims};
    vec3 uv = clamp((p - vec3{lo}) / (vec3{hi} - vec3{lo}), 0., 1.);
    vec3 v = uv * vec3(last);
    ivec3 a = ivec3(v), b = min(a + 1, last);
    vec3 t = fract(v);
    return mix(mix({rows[0]}, {rows[1]}, t.y), mix({rows[2]}, {rows[3]}, t.y), t.z);
}}
""")

    def sample(self, position):
        """Read a trilinearly interpolated sample, clamped to the field bounds."""
        return self.graph._call(self.name, self.kind, self.graph._read(position, "vec3"))


class ShaderKernel:
    """Build typed statements in a compute, full-screen or scene subgraph.

    Python executes once to construct the program. Control flow executes on
    the GPU, with lexically scoped values and simultaneous loop state updates.
    """
    def __init__(self, stage, domain=None, local_size=None):
        self.stage = stage
        self._lines, self._storage, self._helpers, self._args = [], [], [], []
        self._scopes = [object()]
        self._serial = self._constants = 0
        self._color = self._scene = None
        if stage not in ("compute", "fullscreen", "scene"):
            raise ValueError("unknown shader stage")
        if stage == "compute":
            self.domain = _dimensions(domain)
            self.local_size = _dimensions(local_size)
            self.x, self.y, self.z = [self._ref("int", f"int(gl_GlobalInvocationID.{axis})") for axis in "xyz"]
        elif stage == "fullscreen":
            self.pixel = self._ref("vec2", "gl_FragCoord.xy")

    def _ref(self, kind, name):
        return _Value(self, kind, name)

    def _name(self):
        self._serial += 1
        return f"v{self._serial}"

    def _emit(self, line):
        self._lines.append("    " * len(self._scopes) + line + "\n")

    def _let(self, kind, expr):
        name = self._name()
        self._emit(f"{kind} {name} = {expr};")
        return self._ref(kind, name)

    def _read(self, x, kind=None):
        if isinstance(x, ShaderValue) and self.stage == "scene":
            self._args.append(x)
            x = self._ref(x.type, f"arg{len(self._args)-1}")
        if isinstance(x, _Value):
            if x.graph is not self or x.scope not in self._scopes:
                raise ValueError("shader value belongs to another graph or a closed scope")
            if kind and x.type != kind:
                raise TypeError(f"expected {kind}, got {x.type}")
            return x
        if isinstance(x, (tuple, list)):
            if not 2 <= len(x) <= 4:
                raise TypeError("expected two to four vector components")
            return self._read(self._vector(len(x), x), kind)
        if kind is None:
            kind = "bool" if isinstance(x, bool) else "float"
        if kind == "bool" and isinstance(x, bool):
            return self._ref(kind, str(x).lower())
        if kind in ("uint", "int"):
            value = index(x)
            low = 0 if kind == "uint" else -(1 << 31)
            if not low <= value < low + (1 << 32):
                raise ValueError(f"literal outside {kind} range")
            return self._ref(kind, str(value) + ("u" if kind == "uint" else ""))
        if kind == "float" and isfinite(x):
            return self._ref(kind, repr(float(x)))
        raise TypeError(f"expected a finite {kind} value")

    def _call(self, fn, kind, *args):
        return self._let(kind, f"{fn}({', '.join(self._read(a).name for a in args)})")

    def _vector(self, n, args):
        values = [self._read(a) for a in args]
        if any(v.type not in _FLOATS for v in values) or sum(_FLOATS.index(v.type)+1 for v in values) != n:
            raise TypeError(f"expected {n} floating point components")
        return self._call(f"vec{n}", f"vec{n}", *values)

    def vec2(self, *args): return self._vector(2, args)
    def vec3(self, *args): return self._vector(3, args)
    def vec4(self, *args): return self._vector(4, args)
    def rgba(self, r, g, b, a=1.): return self.vec4(r, g, b, a)
    def constant(self, x): return self._read(x)

    def _cast(self, kind, x):
        if kind in ("int", "uint") and isinstance(x, int):
            return self._read(x, kind)
        value = self._read(x)
        if value.type not in ("float", "int", "uint", "bool"):
            raise TypeError("expected a scalar to convert")
        return self._call(kind, kind, value)

    def float(self, x): return self._cast("float", x)
    def int(self, x): return self._cast("int", x)
    def uint(self, x): return self._cast("uint", x)

    def _common(self, *args):
        integer = next((a.type for a in args if isinstance(a, _Value) and a.type in ("int", "uint")), None)
        values = [self._read(a, integer) for a in args]
        types = {a.type for a in values} - {"float"}
        if len(types) > 1 or "bool" in types:
            raise TypeError("incompatible numeric shader operands")
        kind = next(iter(types), "float")
        return kind, [self._ref(kind, f"{kind}({a.name})") if a.type != kind else a for a in values]

    def _binary(self, op, a, b):
        if op in ("&&", "||") or (op in ("==", "!=") and getattr(a, "type", None) == "bool"):
            kind = "bool"
            a, b = self._read(a, kind), self._read(b, kind)
        else:
            kind, (a, b) = self._common(a, b)
            if op in ("==", "!=", "<", ">", "<=", ">="):
                if kind in _FLOATS[1:]:
                    raise TypeError("expected scalar comparison")
                kind = "bool"
            elif op == "%" and kind not in ("int", "uint"):
                raise TypeError("use mod() with floating point operands")
        return self._let(kind, f"{a.name} {op} {b.name}")

    def _math(self, fn, *args):
        kind, values = self._common(*args)
        if kind not in _FLOATS and fn not in ("min", "max", "clamp", "abs"):
            raise TypeError(f"{fn} expects floating point operands")
        if kind == "uint" and fn == "abs":
            return values[0]
        return self._call(fn, kind, *values)

    def min(self, a, b): return self._math("min", a, b)
    def max(self, a, b): return self._math("max", a, b)
    def clamp(self, a, lo, hi): return self._math("clamp", a, lo, hi)
    def mix(self, a, b, t): return self._math("mix", a, b, t)
    def smoothstep(self, lo, hi, x): return self._math("smoothstep", lo, hi, x)
    def step(self, a, b): return self._math("step", a, b)
    def pow(self, a, b): return self._math("pow", a, b)
    def mod(self, a, b): return self._math("mod", a, b)
    def exp(self, x): return self._math("exp", x)
    def sin(self, x): return self._math("sin", x)
    def cos(self, x): return self._math("cos", x)
    def sqrt(self, x): return self._math("sqrt", x)
    def abs(self, x): return self._math("abs", x)
    def floor(self, x): return self._math("floor", x)
    def ceil(self, x): return self._math("ceil", x)
    def round(self, x): return self._math("round", x)
    def fract(self, x): return self._math("fract", x)

    def _geometry(self, fn, *args):
        values = [self._read(v) for v in args]
        kind = values[0].type
        if kind not in _FLOATS[1:] or any(v.type != kind for v in values):
            raise TypeError(f"{fn} expects matching vectors")
        return self._call(fn, "float" if fn in ("dot", "length") else kind, *values)

    def normalize(self, x): return self._geometry("normalize", x)
    def length(self, x): return self._geometry("length", x)
    def dot(self, a, b): return self._geometry("dot", a, b)
    def cross(self, a, b): return self._call("cross", "vec3", self._read(a, "vec3"), self._read(b, "vec3"))
    def reflect(self, d, n): return self._geometry("reflect", d, n)

    def refract(self, direction, normal, eta):
        """Snell transmission, returning zero on total internal reflection."""
        return self._call("refract", "vec3", self._read(direction, "vec3"), self._read(normal, "vec3"),
                          self._read(eta, "float"))

    def fresnel(self, cos_theta, ior_from, ior_to):
        """Schlick reflectance for a dielectric interface."""
        a, b = self._read(ior_from, "float"), self._read(ior_to, "float")
        f = (a-b)/(a+b)
        return self.mix(f*f, 1., self.pow(1. - self.clamp(cos_theta, 0., 1.), 5.))

    def ray(self, origin, direction):
        return SimpleNamespace(origin=self._read(origin, "vec3"), direction=self._read(direction, "vec3"))

    def _use_scene(self, scene, mask):
        if not isinstance(scene, direct.RayScene):
            raise TypeError("expected a ray scene")
        if self._scene is not None and scene is not self._scene:
            raise ValueError("all queries in a shader must use the same ray scene")
        if not 0 <= index(mask) <= 255:
            raise ValueError("expected an 8-bit visibility mask")
        self._scene = scene
        return self._read(mask, "uint")

    def trace(self, scene, ray, t_min=.0001, t_max=1e30, mask=255):
        """Trace an inline ray, including inside loops and conditional branches."""
        result = self._call("hfTrace", "HfHit", self._read(ray.origin, "vec3"),
                            self._read(ray.direction, "vec3"), self._read(t_min, "float"),
                            self._read(t_max, "float"), self._use_scene(scene, mask))
        fields = {name: self._ref("vec3", f"{result.name}.{name}") for name in ("position", "normal", "barycentric")}
        fields["shading_normal"] = self._ref("vec3", f"{result.name}.shadingNormal")
        for name in ("distance", "instance", "material", "primitive", "hit"):
            fields[name] = self._ref("float", f"{result.name}.{name}")
        return SimpleNamespace(**fields, front_facing=self._ref("float", f"{result.name}.frontFacing"))

    def visible(self, scene, origin, target, epsilon=.0001, mask=255):
        return self._call("hfVisible", "float", self._read(origin, "vec3"), self._read(target, "vec3"),
                          self._read(epsilon, "float"), self._use_scene(scene, mask))

    def _condition(self, condition):
        # ShaderGraph exposes ray hit and visibility flags as floats.
        value = self._read(condition)
        if value.type == "float":
            return value != 0
        return self._read(value, "bool")

    def select(self, condition, yes, no):
        """Choose between two already computed values."""
        test = self._condition(condition)
        kind, (a, b) = self._common(yes, no)
        return self._let(kind, f"{test.name} ? {a.name} : {b.name}")

    @contextmanager
    def _scope(self, header):
        self._emit(header + " {")
        self._scopes.append(object())
        try:
            yield
        finally:
            self._scopes.pop()
            self._emit("}")

    def when(self, condition):
        """Guard side effects such as writes and atomic additions."""
        return self._scope(f"if ({self._condition(condition).name})")

    def for_range(self, first, stop, body):
        """Emit a GPU loop over a half-open integer interval."""
        start, end = self._read(first, "int"), self._read(stop, "int")
        name = self._name()
        with self._scope(f"for (int {name}={start.name}; {name}<{end.name}; ++{name})"):
            body(self._ref("int", name))

    def branch(self, condition, yes, no):
        """Execute just one of two subgraphs returning matching values or tuples."""
        at = len(self._lines)
        with self.when(condition):
            left = yes()
            values = [self._read(x) for x in _items(left)]
            names = [self._name() for _ in values]
            for name, v in zip(names, values):
                self._emit(f"{name} = {v.name};")
        with self._scope("else"):
            right = no()
            if isinstance(left, tuple) != isinstance(right, tuple) or len(_items(right)) != len(values):
                raise TypeError("branch results have different structures")
            for name, v, other in zip(names, values, _items(right)):
                self._emit(f"{name} = {self._read(other, v.type).name};")
        result = []
        for name, v in zip(names, values):
            self._lines.insert(at, "    " * len(self._scopes) + f"{v.type} {name};\n")
            result.append(self._ref(v.type, name))
        return _restore(left, result)

    def iterate(self, initial, body, condition=None, *, max_iterations):
        """Carry a value or tuple through a bounded loop. Test before each step."""
        count = index(max_iterations)
        if not 0 <= count <= 0x7fffffff:
            raise ValueError("expected a nonnegative 32-bit iteration limit")
        state = [self._let(v.type, v.name) for v in map(self._read, _items(initial))]
        i = self._name()
        with self._scope(f"for (int {i}=0; {i}<{count}; ++{i})"):
            current = _restore(initial, [self._ref(v.type, v.name) for v in state])
            if condition is not None:
                test = self._condition(condition(current))
                self._emit(f"if (!{test.name}) break;")
            new = body(current)
            if isinstance(initial, tuple) != isinstance(new, tuple) or len(_items(new)) != len(state):
                raise TypeError("loop state changed structure")
            # Snapshot all right-hand sides before updating any carried value.
            next_state = [self._let(v.type, self._read(x, v.type).name) for v, x in zip(state, _items(new))]
            for v, x in zip(state, next_state):
                self._emit(f"{v.name} = {x.name};")
        return _restore(initial, state)

    def _bind(self, view, kind, access):
        if access not in ("read", "write", "update") or (access != "read" and self.stage != "compute"):
            raise ValueError("only compute storage supports write and update access")
        for buf in self._storage:
            if buf.view.buffer is view.buffer and buf.view.offset == view.offset and buf.kind == kind:
                if buf.access != access:
                    raise ValueError("bind storage once with update access for reads and writes")
                return buf
        return _Storage(self, view, kind, access)

    def storage(self, source, access="read"):
        """Bind a contiguous 32-bit tensor for flat indexed reads and writes."""
        view = _view(source)
        if view.dtype not in _TYPES or any(s != prod(view.shape[i+1:]) for i, s in enumerate(view.strides)):
            raise ValueError("storage needs a contiguous float32, int32 or uint32 tensor")
        return self._bind(view, _TYPES[view.dtype], access)

    def field(self, source, bounds):
        """Bind a scalar or vector field with world-space lower and upper bounds."""
        return _Field(self, source, bounds)

    def uniform(self, width=1):
        """Reserve one to four consecutive floats in the push constants."""
        if self.stage == "scene" or width not in range(1, 5):
            raise ValueError("expected 1 to 4 push constants in a standalone graph")
        start = self._constants
        self._constants += width
        parts = [self._ref("float", f"pc.data[{start+i}]") for i in range(width)]
        return parts[0] if width == 1 else self._vector(width, parts)

    def pack_unorm4x8(self, rgba):
        return self._call("packUnorm4x8", "uint", self._read(rgba, "vec4"))

    def fragment(self, color):
        if self.stage != "fullscreen" or self._color is not None or len(self._scopes) != 1:
            raise ValueError("expected a single top-level full-screen fragment output")
        self._color = self._read(color, "vec4")

    def glsl(self):
        """Generate the standalone shader, including dispatch bounds checks."""
        if self.stage == "scene" or len(self._scopes) != 1:
            raise ValueError("expected a complete standalone shader")
        pre = "#version 450\n"
        if self._scene is not None:
            pre = "#version 460\n" + self._scene.glsl(binding=len(self._storage))
        if self._constants:
            pre += f"layout(push_constant) uniform Constants {{ float data[{self._constants}]; }} pc;\n"
        body = "".join(self._helpers) + "void main() {\n"
        if self.stage == "compute":
            x, y, z = self.local_size
            pre += f"layout(local_size_x={x}, local_size_y={y}, local_size_z={z}) in;\n"
            body += f"    if (any(greaterThanEqual(gl_GlobalInvocationID, uvec3{self.domain}))) return;\n"
        elif self._color is None:
            raise ValueError("missing full-screen fragment output")
        else:
            pre += "layout(location=0) out vec4 color;\n"
        body += "".join(self._lines)
        if self._color is not None:
            body += f"    color = {self._color.name};\n"
        for i, buf in enumerate(self._storage):
            qualifier = {"read": "readonly", "write": "writeonly", "update": ""}[buf.access]
            pre += f"layout(std430, binding={i}) {qualifier} buffer Input{i} {{ {buf.kind} data{i}[]; }};\n"
            body = body.replace(buf.name, f"data{i}")
        return pre + body.replace("@block@", "hf_") + "}\n"

    def compile(self, device, target=None):
        """Compile a compute dispatch or a full-screen draw for the given device."""
        source = self.glsl()
        if self.stage == "compute":
            if target is not None:
                raise ValueError("compute shaders do not take a render target")
            return _Dispatch(self, device, source)
        return _Fullscreen(self, device, source, target)


def _items(x):
    return x if isinstance(x, tuple) else (x,)


def _restore(shape, values):
    return tuple(values) if isinstance(shape, tuple) else values[0]


def _dimensions(values):
    if isinstance(values, int):
        values = (values,)
    dims = tuple(map(index, values))
    if not 1 <= len(dims) <= 3 or min(dims) <= 0 or max(dims) > 0x7fffffff:
        raise ValueError("expected one to three positive 32-bit dimensions")
    return dims + (1,) * (3 - len(dims))


class _Dispatch:
    def __init__(self, graph, device, source):
        shader = direct.Shader.compile(source, direct.ShaderType.COMPUTE)
        modes = direct.ComputeAccess
        access = {"read": modes.READ, "write": modes.WRITE, "update": modes.READ_WRITE}
        self.bindings = [direct.ComputeBinding(buf.view.buffer, access[buf.access]) for buf in graph._storage]
        if graph._scene is not None:
            self.bindings.append(direct.ComputeBinding(graph._scene.buffer, modes.READ))
        self.pipeline = device.add_compute_pipeline(shader, len(self.bindings), 4 * graph._constants)
        self.groups = tuple((n+k-1)//k for n, k in zip(graph.domain, graph.local_size))

    def run(self, device, constants=b""):
        device.dispatch(self.pipeline, self.bindings, self.groups, constants)

    def append(self, sequence, constants=b""):
        sequence.append_dispatch(self.pipeline, self.bindings, self.groups, constants)


class _Fullscreen:
    _vertex = """#version 450
void main() {
    vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(2.*uv-1.,0.,1.);
}
"""

    def __init__(self, graph, device, source, target):
        builder = device.add_pipeline()
        builder.vertex_shader(direct.Shader.compile(self._vertex, direct.ShaderType.VERTEX))
        builder.fragment_shader(direct.Shader.compile(source, direct.ShaderType.FRAGMENT))
        self.constant_bytes = 4 * graph._constants
        self.descriptors = None
        if graph._storage or graph._scene is not None:
            bindings = device.add_descriptor_set()
            for buf in graph._storage:
                bindings.add_data(buf.view.buffer, buf.view.buffer.size, 0)
            if graph._scene is not None:
                storage = graph._scene.buffer
                bindings.add_data(storage, storage.size, 0)
            self.descriptors = bindings.create()
            builder.add_descriptor_set(self.descriptors)
        if graph._constants:
            builder.add_push_constants(self.constant_bytes)
        builder.depth_test(False)
        builder.backface_cull(False)
        self.pipeline = builder.attach(device if target is None else target)

    def draw(self, frame, constants=b""):
        if memoryview(constants).nbytes != self.constant_bytes:
            raise ValueError(f"expected {self.constant_bytes} bytes of push constants")
        frame.pipeline(self.pipeline)
        if self.descriptors is not None:
            frame.descriptor_set(0, self.descriptors)
        if self.constant_bytes:
            frame.push_constants(constants)
        frame.draw_vertices(3)


class _SceneField:
    def __init__(self, graph, source, bounds):
        self.graph, self.source, self.bounds = graph, source, bounds

    def sample(self, position):
        return self.graph._structured(lambda g: g.field(self.source, self.bounds).sample(position))


class ShaderGraph(_MaterialGraph):
    """Scene shader graph with structured fragment subgraphs and standalone entry points."""

    _active = None

    @staticmethod
    def compute(domain, local_size=64):
        """Build a compute shader over an (x, y, z) invocation domain."""
        return ShaderKernel("compute", domain, local_size)

    @staticmethod
    def fullscreen():
        """Build a fragment shader for a full-screen triangle."""
        return ShaderKernel("fullscreen")

    def _structured(self, callback):
        if self._active is not None:
            return callback(self._active)
        g = self._active = ShaderKernel("scene")
        try:
            result = callback(g)
            values = [g._read(x) for x in _items(result)]
            if not values or any(v.type not in _FLOATS for v in values):
                raise TypeError("scene subgraphs must return floats or vectors")
            for i, v in enumerate(values):
                g._emit(f"{v.type} out{i} = {v.name};")
            outputs = self._block(g._args, [v.type for v in values], "".join(g._lines), "".join(g._helpers),
                                  [(b.view.buffer, b.kind) for b in g._storage], g._scene)
            return _restore(result, outputs)
        finally:
            self._active = None

    def field(self, source, bounds):
        """Create a trilinear tensor sampler for the material's fragment stage."""
        return _SceneField(self, source, bounds)

    def iterate(self, initial, body, condition=None, *, max_iterations):
        """Run a bounded fragment subgraph with loop-carried state."""
        return self._structured(lambda g: g.iterate(initial, body, condition, max_iterations=max_iterations))

    def subgraph(self, body):
        """Call body(kernel) and connect its typed results to the material graph."""
        return self._structured(body)

    def refract(self, direction, normal, eta):
        return self._structured(lambda g: g.refract(direction, normal, eta))

    def fresnel(self, cos_theta, ior_from, ior_to):
        return self._structured(lambda g: g.fresnel(cos_theta, ior_from, ior_to))


# Nested callbacks can use the enclosing graph's arithmetic methods.
def _forward(name):
    native = getattr(_MaterialGraph, name, None)

    def operation(self, *args, **kwargs):
        if self._active is None and native is not None:
            return native(self, *args, **kwargs)
        return self._structured(lambda g: getattr(g, name)(*args, **kwargs))

    operation.__name__ = name
    operation.__doc__ = native.__doc__ if native is not None else getattr(ShaderKernel, name).__doc__
    return operation


for _name in ("abs", "sin", "cos", "sqrt", "exp", "ceil", "round", "length", "dot", "cross", "reflect",
              "floor", "fract", "normalize", "min", "max", "mod", "step", "smoothstep", "mix", "pow",
              "clamp", "vec2", "vec3", "vec4", "rgba", "constant", "branch", "select",
              "ray", "trace", "visible"):
    setattr(ShaderGraph, _name, _forward(_name))
