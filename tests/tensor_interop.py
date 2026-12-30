# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Run with `python tests/tensor_interop.py {torch,tensorflow} [--cuda]`."""

import argparse
import gc
import struct
import weakref

from hotfish import DType, direct, geom, physics, tensor


def run(framework, cuda, adapter):
    device = direct.Device(validation=True, adapter=adapter)
    state = tensor.Tensor(device, (4,), host_visible=not cuda, cuda_shared=cuda)
    temporary = tensor.Tensor(device, (4,))
    x = tensor.input("state", (4,))
    update = tensor.compile(device, [x], [x * 2])
    publish = tensor.compile(device, [x], [x + 1])
    sequence = tensor.Sequence()
    sequence.append(update, [state.view], [temporary.view])
    sequence.append(publish, [temporary.view], [state.view])

    state.view.buffer.set_data(0, struct.pack("=4f", 1, 2, 3, 4))
    with state.external_access() as shared:
        assert shared.__dlpack_device__()[0] == (2 if cuda else 1)
        if framework == "torch":
            import torch

            tensor_alias = torch.from_dlpack(shared)
            assert tensor_alias.tolist() == [1, 2, 3, 4]
            if cuda:
                with torch.cuda.stream(torch.cuda.Stream(device=tensor_alias.device)):
                    tensor_alias.add_(1)
            else:
                tensor_alias.add_(1)
        else:
            import tensorflow as tf

            tensor_alias = tf.experimental.dlpack.from_dlpack(shared.__dlpack__())
            assert tensor_alias.numpy().tolist() == [1, 2, 3, 4]

    sequence.run(device, repetitions=2)
    with state.external_access() as shared:
        if framework == "torch":
            second_alias = torch.from_dlpack(shared)
            assert second_alias.data_ptr() == tensor_alias.data_ptr()
            assert tensor_alias.tolist() == [11, 15, 19, 23]
            del second_alias
        else:
            # A GPU operation on the original tensor still reads the shared allocation.
            with tf.device(tensor_alias.device):
                assert (tensor_alias + 1).numpy().tolist() == [8, 12, 16, 20]
            # TensorFlow can cache a host copy on an eager tensor after a readback.
            second_alias = tf.experimental.dlpack.from_dlpack(shared.__dlpack__())
            assert second_alias.numpy().tolist() == [7, 11, 15, 19]
            del second_alias

    # The framework holds the storage even after the Hotfish references are gone.
    owner = weakref.ref(state)
    del state, shared, sequence
    gc.collect()
    assert owner() is not None
    del tensor_alias
    gc.collect()
    assert owner() is None


def render_round_trip(adapter):
    import torch

    device = direct.Device(graphics=True, validation=True, adapter=adapter)
    sharing = device.cuda_sharing
    if sharing.device_index is None:
        raise RuntimeError(f"CUDA tensor sharing on {device.adapter.name}: {sharing.unavailable_reason}")
    gpu = torch.device("cuda", sharing.device_index)
    stream = torch.cuda.Stream(device=gpu)
    resources = device.add_resource_group()
    vertices = tensor.Tensor(resources, (3, 6), cuda_shared=True)
    pixels = tensor.Tensor(resources, (5, 7, 4), cuda_shared=True)
    image = resources.allocate_image(7, 5, format=direct.ImageFormat.RGBA_FLOAT32)
    render_pass = resources.add_render_pass(image)
    pipeline = resources.add_pipeline()
    pipeline.vertex_shader("""#version 450
layout(location = 0) in vec2 position;
layout(location = 1) in vec4 color;
layout(location = 0) flat out vec4 vertex_color;
void main() { gl_Position = vec4(position, 0, 1); vertex_color = color; }
""")
    pipeline.fragment_shader("""#version 450
layout(location = 0) flat in vec4 vertex_color;
layout(location = 0) out vec4 color;
void main() { color = vertex_color; }
""")
    pipeline.add_vertex_binding(0, DType.float32, [2, 4])
    pipeline.backface_cull(False)
    pipeline.depth_test(False)
    paint = pipeline.attach(render_pass.add_subpass())

    count = device.frame_slot_count() + 3
    with torch.cuda.stream(stream):
        positions = torch.tensor([[-1, -1], [3, -1], [-1, 3]], device=gpu, dtype=torch.float32)
        colors = torch.tensor([(i + 0.25, -0.5 * i, 0.75, 1.0) for i in range(2 * count)],
                              device=gpu, dtype=torch.float32)
    input_pointer = output_pointer = None
    matches = []
    for iteration, color in enumerate(colors):
        access_stream = None if iteration < count else stream.cuda_stream
        with torch.cuda.stream(stream), vertices.external_access(stream=access_stream) as shared:
            if iteration == count:
                try:
                    shared.__dlpack__(stream=0)
                except BufferError:
                    pass
                else:
                    raise AssertionError("DLPack export accepted a CUDA stream outside the scope")
            mesh = torch.from_dlpack(shared)
            assert mesh.device == gpu
            if input_pointer is None:
                input_pointer = mesh.data_ptr()
            assert mesh.data_ptr() == input_pointer
            mesh[:, :2] = positions
            mesh[:, 2:] = color

        with direct.DrawScope(device) as frame:
            frame.pipeline(paint)
            frame.vertex_buffer(vertices.view.buffer)
            frame.draw_vertices(3)
            tensor.copy_from_image(frame, image, pixels.view)

        with torch.cuda.stream(stream), pixels.external_access(stream=access_stream) as shared:
            rendered = torch.from_dlpack(shared)
            assert rendered.device == gpu
            if output_pointer is None:
                output_pointer = rendered.data_ptr()
            assert rendered.data_ptr() == output_pointer
            matches.append((rendered == color).all())

    with torch.cuda.stream(stream):
        results = torch.stack(matches).tolist()
    if not all(results):
        failed = [index for index, matched in enumerate(results) if not matched]
        raise AssertionError(f"Unexpected pixels in headless CUDA round-trip frames {failed}")

    device.wait_idle()
    print(f"PyTorch rendered and captured {count} headless frames per CUDA handoff mode on {device.adapter.name}")


def check_autodiff(framework, adapter):
    import numpy as np

    device = direct.Device(validation=True, adapter=adapter)
    for shell in (True, False):
        model = physics.Model()
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        if shell:
            points = points[:3]
            body = model.add_shell(geom.TriangleMesh(points, [(0, 1, 2)]), thickness=.02)
            measure = .01
        else:
            body = model.add_solid(points, [(0, 1, 2, 3)])
            measure = 1 / 6
        xyz = tensor.input("@hotfish/cotangent/0", (len(points), 3))
        young, nu = tensor.parameter("young"), tensor.input("nu", ())
        energy = model.elastic_energy(body, xyz, young, nu)
        tip = xyz[1, 0]
        p = np.asarray(points, np.float32)
        p[1, 0] = 1.1
        e, v = 40_000., .25
        mu = e / (2 * (1 + v))
        lam = e * v / (1 - v*v) if shell else 2 * mu * v / (1 - 2*v)
        strain = (1.1**2 - 1) / 2
        expected_energy = measure * (lam / 2 + mu) * strain**2
        expected_tip_gradient = 2 * measure * (lam + 2*mu) * strain * 1.1 + 3

        if framework == "torch":
            import torch

            operation = tensor.as_torch(device, [xyz, young, nu], [energy, tip])
            values = [torch.tensor(x, dtype=torch.float32, requires_grad=True) for x in (p, e, v)]
            result, endpoint = operation(*values)
            operation(values[0] * 1.1, values[1], values[2])  # Reuse buffers before the first backward.
            gradients = torch.autograd.grad(2*result + 3*endpoint, values)
            actual = (result.item(), *(g.detach().numpy() for g in gradients))
        else:
            import tensorflow as tf

            operation = tensor.as_tensorflow(device, [xyz, young, nu], [energy, tip])
            values = [tf.Variable(x, dtype=tf.float32) for x in (p, e, v)]

            def differentiate():
                with tf.GradientTape() as tape:
                    result, endpoint = operation(*values)
                    loss = 2*result + 3*endpoint
                return (result, *tape.gradient(loss, values))

            eager = differentiate()
            graph = tf.function(differentiate, autograph=False)()
            for a, b in zip(eager, graph):
                np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-6)
            actual = tuple(x.numpy() for x in graph)

        actual_energy, force_gradient, young_gradient, poisson_gradient = actual
        np.testing.assert_allclose(actual_energy, expected_energy, rtol=2e-5)
        np.testing.assert_allclose(force_gradient[1, 0], expected_tip_gradient, rtol=2e-5)
        np.testing.assert_allclose(young_gradient, 2 * expected_energy / e, rtol=2e-5)
        if shell:
            d_lambda = e * (1 + v*v) / (1 - v*v)**2
        else:
            d_lambda = e * (1 + 2*v*v) / ((1 + v) * (1 - 2*v))**2
        d_mu = -e / (2 * (1 + v)**2)
        np.testing.assert_allclose(poisson_gradient, 2 * measure * strain**2 * (d_lambda / 2 + d_mu), rtol=2e-5)


def check_fabric_rollout(adapter):
    """Differentiate three spline steps with an intermediate checkpoint."""
    import torch

    device = direct.Device(validation=True, adapter=adapter)
    panel = geom.BSplineSurface.rectangle(1., .7, (1, 1), degree=2)
    model = physics.Model()
    body = model.add_shell(panel)
    model.pin_edge(body, "u_min")
    state = model.state_inputs()
    action = tensor.input("acceleration", state.deformable_position.shape)
    coefficients = tensor.input("material", (6,))
    step = model.fabric_step(state, .01, material=coefficients, acceleration=action)
    rollout = tensor.compile_rollout(device, state, action, step, parameters=[coefficients],
                                     checkpoint_interval=2).as_torch()
    x = torch.tensor(panel.control_points)[:, None, :].contiguous()
    actions = torch.zeros((3, *x.shape), requires_grad=True)
    values = torch.tensor([1200., 800., 150., .002, .002, 0.], requires_grad=True)

    def loss(material):
        result, _ = rollout((x, x*2), actions, (material,))
        return result[0][:, :, 0].sum()

    gradient, da = torch.autograd.grad(loss(values), (values, actions))
    assert torch.isfinite(da).all() and da.abs().max() > 0
    with torch.no_grad():
        delta = torch.tensor([10., 0, 0, 0, 0, 0])
        fd = (loss(values+delta)-loss(values-delta))/20
    assert fd.abs() > 1e-6
    torch.testing.assert_close(gradient[0], fd, rtol=.02, atol=1e-7)


def check_rollout(framework, cuda, adapter):
    from contextlib import nullcontext
    import numpy as np

    device = direct.Device(validation=True, adapter=adapter)
    ordinal = device.cuda_sharing.device_index if cuda else None
    if cuda and ordinal is None:
        raise RuntimeError(device.cuda_sharing.unavailable_reason)
    position = tensor.input("position", (2, 3))
    velocity = tensor.input("velocity", (2, 3))
    command = tensor.input("command", (2, 1))
    gain = tensor.input("gain", ())
    v_next = .8 * velocity + gain * command
    x_next = position + v_next
    observations = (x_next, v_next[0, 0])

    inputs = (np.arange(6, dtype=np.float32).reshape(2, 3), np.full((2, 3), .25, np.float32),
              np.arange(14, dtype=np.float32).reshape(7, 2, 1) / 20, np.float32(.5))

    def reference(state, controls, coefficient, stack):
        x, v = state
        positions = []
        for action in controls:
            v = .8 * v + coefficient * action
            x = x + v
            positions.append(x)
        return x, v, stack(positions)

    if framework == "torch":
        import torch

        place = torch.device("cpu" if ordinal is None else f"cuda:{ordinal}")
        stream = nullcontext() if ordinal is None else torch.cuda.stream(torch.cuda.Stream(device=place))
        with stream:
            values = tuple(torch.tensor(array, device=place, requires_grad=True) for array in inputs)
            expected = reference(values[:2], values[2], values[3], torch.stack)
            reference_gradients = torch.autograd.grad(expected[1].sum() + expected[2].square().mean(), values)
            single = tensor.as_torch(device, [position, velocity, command, gain], [x_next, v_next], cuda_shared=cuda)
            one = single(*values[:2], values[2][0], values[3])
            assert all(result.device == place for result in one)
            one_grad = torch.autograd.grad(one[0].sum(), values)[2]
            assert one_grad.device == place
            torch.testing.assert_close(one_grad[0], torch.full_like(one_grad[0], 1.5))
            assert not one_grad[1:].any()
            for interval in (1, 3, None, 20):
                rollout = tensor.compile_rollout(device, [position, velocity], command, [x_next, v_next],
                                                 observations=observations, parameters=[gain],
                                                 checkpoint_interval=interval, cuda_shared=cuda).as_torch()
                final, trace = rollout(values[:2], values[2], values[3:])
                rollout(values[:2], values[2][:3] + .1, values[3:])
                assert all(result.device == place for result in (*final, *trace))
                for actual, target in zip((*final, trace[0]), expected):
                    torch.testing.assert_close(actual, target)
                assert trace[1].shape == (7,)
                loss = final[1].sum() + trace[0].square().mean()
                for retain in (True, False):
                    gradients = torch.autograd.grad(loss, values, retain_graph=retain)
                    for actual, target in zip(gradients, reference_gradients):
                        torch.testing.assert_close(actual, target)
    else:
        import tensorflow as tf

        with tf.device("/CPU:0" if ordinal is None else f"/GPU:{ordinal}"):
            values = tuple(tf.Variable(array) for array in inputs)
            with tf.GradientTape() as tape:
                expected = reference(values[:2], values[2], values[3], tf.stack)
                loss = tf.reduce_sum(expected[1]) + tf.reduce_mean(expected[2]**2)
            reference_gradients = tape.gradient(loss, values)
            single = tensor.as_tensorflow(device, [position, velocity, command, gain], [x_next, v_next], cuda_shared=cuda)
            with tf.GradientTape() as tape:
                one = single(*values[:2], values[2][0], values[3])
                loss = tf.reduce_sum(one[0])
            one_grad = tape.gradient(loss, values[2])
            if cuda:
                assert all(result.device.endswith(f"GPU:{ordinal}") for result in (*one, one_grad))
            np.testing.assert_allclose(one_grad[0].numpy(), 1.5)
            assert not one_grad[1:].numpy().any()
            rollout = tensor.compile_rollout(device, [position, velocity], command, [x_next, v_next],
                                             observations=observations, parameters=[gain], checkpoint_interval=3,
                                             cuda_shared=cuda).as_tensorflow()

            def evaluate(x, v, actions, coefficient):
                args = (x, v, actions, coefficient)
                with tf.GradientTape() as tape:
                    tape.watch(args)
                    final, trace = rollout((x, v), actions, (coefficient,))
                    loss = tf.reduce_sum(final[1]) + tf.reduce_mean(trace[0]**2)
                return (*final, trace[0], *tape.gradient(loss, args))

            graph = tf.function(evaluate, autograph=False, input_signature=[tf.TensorSpec(shape, tf.float32)
                                for shape in ((2, 3), (2, 3), (None, 2, 1), ())])
            for callback in (evaluate, graph):
                result = callback(*(value.read_value() for value in values))
                if cuda:
                    assert all(value.device.endswith(f"GPU:{ordinal}") for value in result)
                for actual, target in zip(result, (*expected, *reference_gradients)):
                    np.testing.assert_allclose(actual.numpy(), target.numpy(), rtol=2e-5, atol=2e-6)


def check_dynamic(framework, cuda, adapter):
    """Single-output programs with a run-time extent, and float16 values and gradients."""
    import numpy as np

    device = direct.Device(validation=True, adapter=adapter)
    ordinal = device.cuda_sharing.device_index if cuda else None
    if cuda and ordinal is None:
        raise RuntimeError(device.cuda_sharing.unavailable_reason)
    points = tensor.input("points", ("n", 3))
    weights = tensor.input("weights", (3,))
    half = tensor.input("half", (4,), dtype=DType.float16)
    rng = np.random.default_rng(5)
    arrays = [(rng.random((rows, 3), np.float32), rng.random(3, np.float32)) for rows in (2, 6, 2)]
    h = np.array([.5, -1.25, 3, 7], np.float16)
    if framework == "torch":
        import torch

        place = torch.device("cpu" if ordinal is None else f"cuda:{ordinal}")
        energy = tensor.as_torch(device, [points, weights], [tensor.sum(tensor.exp(points * weights), axis=1)],
                                 cuda_shared=cuda)
        square = tensor.as_torch(device, [half], [half * half], cuda_shared=cuda)
        for p, w in arrays:
            values = [torch.tensor(x, device=place, requires_grad=True) for x in (p, w)]
            actual = energy(*values)
            expected = torch.exp(values[0] * values[1]).sum(1)
            torch.testing.assert_close(actual, expected)
            seed = torch.arange(1, len(p) + 1, dtype=torch.float32, device=place)
            for got, want in zip(torch.autograd.grad(actual, values, seed), torch.autograd.grad(expected, values, seed)):
                torch.testing.assert_close(got, want)
        value = torch.tensor(h, device=place, requires_grad=True)
        result = square(value)
        (gradient,) = torch.autograd.grad(result.sum(), value)
        assert result.dtype == gradient.dtype == torch.float16
        torch.testing.assert_close(result, value.detach() ** 2)
        torch.testing.assert_close(gradient, 2 * value.detach())
    else:
        import tensorflow as tf

        energy = tensor.as_tensorflow(device, [points, weights], [tensor.sum(tensor.exp(points * weights), axis=1)],
                                      cuda_shared=cuda)
        square = tensor.as_tensorflow(device, [half], [half * half], cuda_shared=cuda)

        def evaluate(function, p, w):
            with tf.GradientTape() as tape:
                tape.watch((p, w))
                out = function(p, w)
                loss = tf.reduce_sum(out * tf.range(1, tf.shape(out)[0] + 1, dtype=tf.float32))
            return (out, *tape.gradient(loss, (p, w)))

        reference = lambda p, w: tf.reduce_sum(tf.exp(p * w), axis=1)
        graph = tf.function(lambda p, w: evaluate(energy, p, w), autograph=False,
                            input_signature=[tf.TensorSpec((None, 3), tf.float32), tf.TensorSpec((3,), tf.float32)])
        with tf.device("/CPU:0" if ordinal is None else f"/GPU:{ordinal}"):
            for p, w in arrays:
                p, w = tf.constant(p), tf.constant(w)
                expected = evaluate(reference, p, w)
                for actual in (evaluate(energy, p, w), graph(p, w)):
                    for got, want in zip(actual, expected):
                        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2e-5, atol=1e-6)
            value = tf.constant(h)
            with tf.GradientTape() as tape:
                tape.watch(value)
                result = square(value)
            gradient = tape.gradient(result, value)
            assert result.dtype == gradient.dtype == tf.float16
            np.testing.assert_allclose(result.numpy(), h * h)
            np.testing.assert_allclose(gradient.numpy(), 2 * h)


def check_narrow_types(framework, cuda, adapter):
    import numpy as np

    device = direct.Device(validation=True, adapter=adapter)
    ordinal = device.cuda_sharing.device_index if cuda else None
    if cuda and ordinal is None:
        raise RuntimeError(device.cuda_sharing.unavailable_reason)
    pixels = tensor.input("pixels", (5,), dtype=DType.uint8)
    gain = tensor.input("gain", (), dtype=DType.bfloat16)
    outputs = [tensor.cast(pixels, DType.bfloat16) * gain, pixels + 10]
    data = np.array([0, 1, 4, 16, 250], dtype=np.uint8)
    assert tensor.constant(data).dtype == DType.uint8
    expected = data.astype(np.float32) * .5
    observed = np.array([10, 11, 14, 26, 4], dtype=np.uint8)

    if framework == "torch":
        import torch

        place = torch.device("cpu" if ordinal is None else f"cuda:{ordinal}")
        run = tensor.as_torch(device, [pixels, gain], outputs, cuda_shared=cuda)
        value = torch.tensor(.5, dtype=torch.bfloat16, device=place, requires_grad=True)
        colors, wrapped = run(torch.tensor(data, device=place), value)
        (gradient,) = torch.autograd.grad(colors.sum(), value)
        assert not wrapped.requires_grad
        assert colors.dtype == gradient.dtype == torch.bfloat16 and wrapped.dtype == torch.uint8
        np.testing.assert_array_equal(colors.float().cpu().detach().numpy(), expected)
        np.testing.assert_array_equal(wrapped.cpu().numpy(), observed)
        assert gradient.item() == 272
        with np.testing.assert_raises(ValueError):
            run(torch.tensor(data, device=place), torch.tensor(0x3f00, device=place, dtype=torch.int16))
        if cuda and hasattr(torch.cuda, "MemPool"):
            pool = tensor.cuda_memory_pool()
            with torch.cuda.use_mem_pool(pool, device=place):
                pooled_bytes = torch.tensor(data, device=place)
                pooled_gain = torch.full((), .5, dtype=torch.bfloat16, device=place)
            aliases = [tensor.from_torch(device, value) for value in (pooled_bytes, pooled_gain)]
            assert [view.dtype for view in aliases] == [DType.uint8, DType.bfloat16]
            direct_op = tensor.compile(device, [pixels, gain], outputs)
            out = [tensor.Tensor(device, expr.shape, dtype=expr.dtype, host_visible=True) for expr in outputs]
            torch.cuda.synchronize(place)
            direct_op.run(device, aliases, [value.view for value in out])
            colors_bits = np.frombuffer(out[0].view.buffer.get_data(), dtype=np.uint16).astype(np.uint32)
            np.testing.assert_array_equal((colors_bits << 16).view(np.float32), expected)
            np.testing.assert_array_equal(np.frombuffer(out[1].view.buffer.get_data(), np.uint8), observed)
        if not cuda:
            for dtype, payload, framework_dtype in ((DType.uint8, data, torch.uint8),
                                                    (DType.bfloat16, np.array([0x3f00], np.uint16), torch.bfloat16)):
                storage = tensor.Tensor(device, payload.shape, dtype=dtype, host_visible=True)
                storage.view.buffer.set_data(0, payload)
                with storage.external_access() as access:
                    shared = torch.from_dlpack(access)
                    assert shared.dtype == framework_dtype
                    np.testing.assert_array_equal(shared.float().numpy(), data if dtype == DType.uint8 else [.5])
    else:
        import tensorflow as tf

        run = tensor.as_tensorflow(device, [pixels, gain], outputs, cuda_shared=cuda)

        def evaluate(rgb, value):
            with tf.GradientTape() as tape:
                tape.watch(value)
                colors, wrapped = run(rgb, value)
                loss = tf.reduce_sum(colors)
            return colors, wrapped, tape.gradient(loss, value)

        graph = tf.function(evaluate, autograph=False)
        with tf.device("/CPU:0" if ordinal is None else f"/GPU:{ordinal}"):
            for invoke in (evaluate, graph):
                colors, wrapped, gradient = invoke(tf.constant(data), tf.constant(.5, tf.bfloat16))
                assert colors.dtype == gradient.dtype == tf.bfloat16 and wrapped.dtype == tf.uint8
                np.testing.assert_array_equal(tf.cast(colors, tf.float32).numpy(), expected)
                np.testing.assert_array_equal(wrapped.numpy(), observed)
                assert float(gradient.numpy()) == 272
        if not cuda:
            storage = tensor.Tensor(device, (1,), dtype=DType.bfloat16, host_visible=True)
            storage.view.buffer.set_data(0, np.array([0x3f00], np.uint16))
            with storage.external_access() as access:
                shared = tf.experimental.dlpack.from_dlpack(access.__dlpack__())
                assert shared.dtype == tf.bfloat16
                assert float(shared.numpy()[0]) == .5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=["torch", "tensorflow"])
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    args = parser.parse_args()
    run(args.framework, args.cuda, args.adapter)
    print(f"{args.framework} shared tensor test passed ({'CUDA' if args.cuda else 'CPU'})")
    check_autodiff(args.framework, args.adapter)
    print(f"{args.framework} elastic energy and gradients passed")
    check_rollout(args.framework, args.cuda, args.adapter)
    print(f"{args.framework} checkpointed rollout and gradients passed ({'CUDA' if args.cuda else 'CPU'})")
    if args.framework == "torch" and not args.cuda:
        check_fabric_rollout(args.adapter)
        print("torch checkpointed spline material and acceleration gradients passed")
    check_dynamic(args.framework, args.cuda, args.adapter)
    print(f"{args.framework} run-time extents and float16 passed ({'CUDA' if args.cuda else 'CPU'})")
    check_narrow_types(args.framework, args.cuda, args.adapter)
    print(f"{args.framework} uint8 and bfloat16 passed ({'CUDA' if args.cuda else 'CPU'})")
    if args.cuda and args.framework == "torch":
        render_round_trip(args.adapter)
