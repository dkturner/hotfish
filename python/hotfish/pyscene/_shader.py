# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Structured subgraphs shared by scene materials, full-screen passes and compute."""

from contextlib import contextmanager
from math import isfinite
from operator import index
from types import SimpleNamespace

from .. import direct, float32, int32, uint32
from .._hotfish import tensor
from .._hotfish.pyscene import ShaderGraph as _MaterialGraph, ShaderValue, _ShaderKernel


_FLOATS = ("float", "vec2", "vec3", "vec4")
_TYPES = {float32: "float", int32: "int", uint32: "uint"}


class _Value:
    """A typed reference into one lexical scope of a shader."""
    _shader_local = True

    def __init__(self, graph, value):
        self.graph, self._value = graph, value
        self.type, self.name = value.type, value.name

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
        self.graph._read(self)
        try:
            return self.graph._wrap(self.graph._kernel.member(self._value, name))
        except ValueError as exc:
            raise AttributeError(name) from exc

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
    def __neg__(self): return self.graph._wrap(self.graph._kernel.unary("-", self._value))
    def __abs__(self): return self.graph.abs(self)
    def __lt__(self, x): return self._op("<", x)
    def __gt__(self, x): return self._op(">", x)
    def __le__(self, x): return self._op("<=", x)
    def __ge__(self, x): return self._op(">=", x)
    def __eq__(self, x): return self._op("==", x)
    def __ne__(self, x): return self._op("!=", x)
    def __and__(self, x): return self._op("&&", x)
    def __or__(self, x): return self._op("||", x)
    def __invert__(self): return self.graph._wrap(self.graph._kernel.unary("!", self.graph._read(self, "bool")._value))


def _view(source):
    if isinstance(source, tensor.Tensor):
        return source.view
    if isinstance(source, tensor.TensorView):
        return source
    raise TypeError("expected a Tensor or TensorView")


class _Storage:
    def __init__(self, graph, view, access):
        modes = direct.ComputeAccess
        if access not in ("read", "write", "update"):
            raise ValueError("expected read, write or update access")
        self.graph, self.kind, self.access = graph, _TYPES.get(view.dtype), access
        mode = {"read": modes.READ, "write": modes.WRITE, "update": modes.READ_WRITE}[access]
        self.slot = graph._kernel.storage(view, mode)

    def __getitem__(self, i):
        return self.graph._wrap(self.graph._kernel.load(self.slot, self.graph._read(i, "int")._value))

    def __setitem__(self, i, value):
        self._write(i, value, False)

    def _write(self, i, value, atomic):
        self.graph._kernel.store(self.slot, self.graph._read(i, "int")._value,
                                 self.graph._read(value, self.kind)._value, atomic)

    def atomic_add(self, i, value):
        """Accumulate one integer without requiring floating point atomics."""
        if self.kind not in ("int", "uint") or self.access != "update":
            raise TypeError("atomic_add needs int32 or uint32 storage with update access")
        self._write(i, value, True)


class _Field:
    def __init__(self, graph, source, bounds):
        self.graph = graph
        self.field = graph._kernel.field(_view(source), bounds)

    def sample(self, position):
        """Read a trilinearly interpolated sample, clamped to the field bounds."""
        return self.graph._wrap(self.graph._kernel.sample(self.field, self.graph._read(position, "vec3")._value))


class ShaderKernel:
    """Build typed statements in a compute, full-screen or scene subgraph.

    Python executes once to construct the program. Control flow executes on
    the GPU, with lexically scoped values and simultaneous loop state updates.
    """
    def __init__(self, stage, domain=None, local_size=None):
        self.stage = stage
        self._args = []
        self.domain = _dimensions(domain) if stage == "compute" else (1, 1, 1)
        self.local_size = _dimensions(local_size) if stage == "compute" else (1, 1, 1)
        self._kernel = _ShaderKernel(stage, self.domain, self.local_size)
        if stage == "compute":
            self.x, self.y, self.z = (self._wrap(self._kernel.invocation(i)) for i in range(3))
        elif stage == "fullscreen":
            self.pixel = self._wrap(self._kernel.pixel())

    def _wrap(self, value):
        return _Value(self, value)

    def _read(self, x, kind=None):
        if isinstance(x, ShaderValue) and self.stage == "scene":
            self._args.append(x)
            x = self._wrap(self._kernel.argument(x.type))
        if isinstance(x, _Value):
            self._kernel.check(x._value)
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
            return self._wrap(self._kernel.boolean(x))
        if kind in ("uint", "int"):
            value = index(x)
            low = 0 if kind == "uint" else -(1 << 31)
            if not low <= value < low + (1 << 32):
                raise ValueError(f"literal outside {kind} range")
            return self._wrap(self._kernel.unsigned_integer(value) if kind == "uint" else self._kernel.integer(value))
        if kind == "float" and isfinite(x):
            return self._wrap(self._kernel.literal(float(x)))
        raise TypeError(f"expected a finite {kind} value")

    def _builtin(self, fn, *args):
        values = [self._read(a)._value for a in args]
        try:
            return self._wrap(self._kernel.builtin(fn, values))
        except ValueError as exc:
            raise TypeError(str(exc)) from exc

    def _vector(self, n, args):
        return self._builtin(f"vec{n}", *args)

    def vec2(self, *args): return self._vector(2, args)
    def vec3(self, *args): return self._vector(3, args)
    def vec4(self, *args): return self._vector(4, args)
    def rgba(self, r, g, b, a=1.): return self.vec4(r, g, b, a)
    def constant(self, x): return self._read(x)

    def _cast(self, kind, x):
        if kind in ("int", "uint") and isinstance(x, int):
            return self._read(x, kind)
        return self._builtin(kind, x)

    def float(self, x): return self._cast("float", x)
    def int(self, x): return self._cast("int", x)
    def uint(self, x): return self._cast("uint", x)

    def _common(self, *args):
        integer = next((a.type for a in args if isinstance(a, _Value) and a.type in ("int", "uint")), None)
        values = [self._read(a, integer) for a in args]
        return values

    def _binary(self, op, a, b):
        if op in ("&&", "||") or (op in ("==", "!=") and getattr(a, "type", None) == "bool"):
            a, b = self._read(a, "bool"), self._read(b, "bool")
        else:
            a, b = self._common(a, b)
            if "bool" in (a.type, b.type):
                raise TypeError("incompatible numeric shader operands")
        try:
            return self._wrap(self._kernel.binary(op, a._value, b._value))
        except ValueError as exc:
            raise TypeError(str(exc)) from exc

    def _math(self, fn, *args):
        return self._builtin(fn, *self._common(*args))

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

    def normalize(self, x): return self._builtin("normalize", x)
    def length(self, x): return self._builtin("length", x)
    def dot(self, a, b): return self._builtin("dot", a, b)
    def cross(self, a, b): return self._builtin("cross", a, b)
    def reflect(self, d, n): return self._builtin("reflect", d, n)

    def refract(self, direction, normal, eta):
        """Snell transmission, returning zero on total internal reflection."""
        return self._wrap(self._kernel.refract(self._read(direction, "vec3")._value,
                                               self._read(normal, "vec3")._value, self._read(eta, "float")._value))

    def fresnel(self, cos_theta, ior_from, ior_to):
        """Schlick reflectance for a dielectric interface."""
        return self._wrap(self._kernel.fresnel(*(self._read(v, "float")._value
                                                 for v in (cos_theta, ior_from, ior_to))))

    def ray(self, origin, direction):
        return SimpleNamespace(origin=self._read(origin, "vec3"), direction=self._read(direction, "vec3"))

    def trace(self, scene, ray, t_min=.0001, t_max=1e30, mask=255):
        """Trace an inline ray, including inside loops and conditional branches."""
        result = self._kernel.trace(scene, self._read(ray.origin, "vec3")._value,
                                    self._read(ray.direction, "vec3")._value, self._read(t_min, "float")._value,
                                    self._read(t_max, "float")._value, index(mask))
        names = ("position", "normal", "barycentric", "distance", "instance", "material", "primitive", "hit")
        fields = {name: self._wrap(self._kernel.member(result, name)) for name in names}
        return SimpleNamespace(**fields, shading_normal=self._wrap(self._kernel.member(result, "shadingNormal")),
                               front_facing=self._wrap(self._kernel.member(result, "frontFacing")))

    def visible(self, scene, origin, target, epsilon=.0001, mask=255):
        return self._wrap(self._kernel.visible(scene, self._read(origin, "vec3")._value,
                                               self._read(target, "vec3")._value,
                                               self._read(epsilon, "float")._value, index(mask)))

    def _condition(self, condition):
        # ShaderGraph exposes ray hit and visibility flags as floats.
        value = self._read(condition)
        if value.type == "float":
            return value != 0
        return self._read(value, "bool")

    def select(self, condition, yes, no):
        """Choose between two already computed values."""
        test = self._condition(condition)
        a, b = self._common(yes, no)
        return self._wrap(self._kernel.select(test._value, a._value, b._value))

    @contextmanager
    def when(self, condition):
        """Guard side effects such as writes and atomic additions."""
        self._kernel.begin_when(self._condition(condition)._value)
        try:
            yield
        finally:
            self._kernel.end()

    def for_range(self, first, stop, body):
        """Emit a GPU loop over a half-open integer interval."""
        self._kernel.for_range(self._read(first, "int")._value, self._read(stop, "int")._value,
                               lambda v: body(self._wrap(v)))

    def branch(self, condition, yes, no):
        """Execute just one of two subgraphs returning matching values or tuples."""
        left = None
        types = []

        def first():
            nonlocal left
            left = yes()
            values = [self._read(x) for x in _items(left)]
            types.extend(v.type for v in values)
            return [v._value for v in values]

        def second():
            right = no()
            if isinstance(left, tuple) != isinstance(right, tuple) or len(_items(right)) != len(types):
                raise TypeError("branch results have different structures")
            return [self._read(v, kind)._value for v, kind in zip(_items(right), types)]

        result = self._kernel.branch(self._condition(condition)._value, first, second)
        return _restore(left, list(map(self._wrap, result)))

    def iterate(self, initial, body, condition=None, *, max_iterations):
        """Carry a value or tuple through a bounded loop. Test before each step."""
        count = index(max_iterations)
        if not 0 <= count <= 0x7fffffff:
            raise ValueError("expected a nonnegative 32-bit iteration limit")
        state = [self._read(x)._value for x in _items(initial)]

        def restore(values):
            return _restore(initial, list(map(self._wrap, values)))

        def step(values):
            new = body(restore(values))
            if isinstance(initial, tuple) != isinstance(new, tuple) or len(_items(new)) != len(state):
                raise TypeError("loop state changed structure")
            return [self._read(x, v.type)._value for v, x in zip(state, _items(new))]

        def test(values):
            return self._condition(condition(restore(values)))._value

        return restore(self._kernel.iterate(state, count, step, test if condition is not None else None))

    def storage(self, source, access="read"):
        """Bind a contiguous 32-bit tensor for flat indexed reads and writes."""
        return _Storage(self, _view(source), access)

    def field(self, source, bounds):
        """Bind a scalar or vector field with world-space lower and upper bounds."""
        return _Field(self, source, bounds)

    def uniform(self, width=1):
        """Reserve one to four consecutive floats in the push constants."""
        if width not in range(1, 5):
            raise ValueError("expected 1 to 4 push constants in a standalone graph")
        return self._wrap(self._kernel.uniform(width))

    def pack_unorm4x8(self, rgba):
        return self._builtin("packUnorm4x8", rgba)

    def fragment(self, color):
        self._kernel.fragment(self._read(color, "vec4")._value)

    def glsl(self):
        """Generate the standalone shader, including dispatch bounds checks."""
        return self._kernel.glsl()

    def compile(self, device, target=None):
        """Compile a compute dispatch or a full-screen draw for the given device."""
        return self._kernel.compile(device, target)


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
            outputs = self._block(g._kernel, g._args, [v._value for v in values])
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
