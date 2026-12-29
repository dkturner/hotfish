# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Stream textured models while rendering. Drag to orbit the current model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from math import ceil, cos, sin, tau
from pathlib import Path
from time import perf_counter

from hotfish import direct, pyscene


def prepare(device, index):
    group = device.add_resource_group()
    scene = pyscene.Scene()
    positions, normals, uv, triangles = [], [], [], []
    rings, sides = 80, 32
    radius = .24 + .06 * (index % 5)
    for i in range(rings + 1):
        a = tau * i / rings
        for j in range(sides + 1):
            b = tau * j / sides
            r = 1 + radius * cos(b)
            positions.append((r * cos(a), r * sin(a), radius * sin(b)))
            normals.append((cos(a) * cos(b), sin(a) * cos(b), sin(b)))
            uv.append((4 * i / rings, j / sides))
            if i and j:
                k = len(positions) - 1
                p = k - sides - 1
                triangles.extend(((p - 1, k - 1, k), (p - 1, k, p)))
    mesh = scene.add_triangle_mesh(positions, triangles, normals=normals, texcoords=uv)
    color = (1, .55, .25) if index % 2 else (.3, .8, 1)
    paint = scene.add_material("pbr").set_param("baseColorFactor", (*color, 1))
    paint.set_param("roughnessFactor", .4).set_param("metallicFactor", .1)
    paint.bind_texture("baseColorTexture", Path(__file__).with_name("dragon.png"))
    turn = scene.add_transform()
    builder = scene.add_renderer()
    model = builder.add_drawable(scene.add_apply().set(turn).then(scene.add_apply().set(paint).then(mesh)))
    builder.prepare(group)
    return group, builder, model, turn


def attach(prepared, headless):
    group, builder, model, turn = prepared
    target = group.add_render_pass(group.allocate_image(320, 240)) if headless else None
    graph = builder.create(group, target)
    graph.camera((0, -4, 3), (0, 0, 0))
    orbit = None if headless else pyscene.OrbitControl(graph, 5)
    return graph, graph.drawable(model), turn, orbit


def run(device, args):
    if args.require_separate_queue and not device.upload_stats.separate_queue:
        raise RuntimeError("This adapter uses a shared upload queue")
    graph, drawable, turn, orbit = attach(prepare(device, 0), args.headless)
    with direct.DrawScope(device) as frame:
        drawable.draw(frame)
    device.wait_idle()
    initial = device.upload_stats
    print("Upload queue", "separate" if initial.separate_queue else "shared")
    samples = []
    completed = 0
    peak = initial.staging_bytes
    start = previous = last_turn = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = iter(range(1, args.loads + 1))
        pending = [pool.submit(prepare, device, next(jobs)) for _ in range(min(args.workers, args.loads))]
        while pending or not (args.headless or args.exit_on_complete):
            if not args.headless:
                device.poll_events()
                if device.should_close():
                    break
            ready = next((job for job in pending if job.done()), None)
            if ready:
                pending.remove(ready)
                graph, drawable, turn, orbit = attach(ready.result(), args.headless)
                completed += 1
                index = next(jobs, None)
                if index is not None:
                    pending.append(pool.submit(prepare, device, index))
            if orbit:
                orbit.update()
            now = perf_counter()
            turn.rotate(0, 0, 1, now - last_turn)
            last_turn = now
            with direct.DrawScope(device) as frame:
                drawable.draw(frame)
            end = perf_counter()
            if pending or ready:
                samples.append((end - previous) * 1000)
                stats = device.upload_stats
                peak = max(peak, stats.staging_bytes)
                if not pending:
                    elapsed = end - start
                    submissions = stats.submissions - initial.submissions
                    if args.headless and (completed != args.loads or submissions < completed or stats.bytes <= initial.bytes):
                        raise RuntimeError(f"Expected uploads for {args.loads} models, got {completed} models "
                                           f"and {submissions} submissions")
                    rate = (stats.bytes - initial.bytes) / (1024**2 * elapsed)
                    ordered = sorted(samples)
                    timings = ", ".join(f"p{p} {ordered[ceil(p * len(ordered) / 100) - 1]:.2f} ms"
                                        for p in (50, 95, 99))
                    print(f"{completed} models, {submissions} upload submissions, "
                          f"{rate:.1f} MiB/s submitted, {peak / 1024**2:.1f} MiB max sampled staging, "
                          f"{len(samples)} frames, {timings}")
            previous = end
    device.wait_idle()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    parser.add_argument("--require-separate-queue", action="store_true",
                        help="Fail if uploads share the rendering queue")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--loads", type=int, default=24)
    parser.add_argument("--headless", action="store_true", help="Render offscreen and exit after all loads")
    parser.add_argument("--exit-on-complete", action="store_true", help="Close the window after all loads")
    args = parser.parse_args()
    if min(args.workers, args.loads) < 1:
        parser.error("--workers and --loads must be positive")
    if args.headless:
        run(direct.Device(graphics=True, validation=True, adapter=args.adapter), args)
    else:
        window = direct.Window(title="Hotfish · Background loading", width=960, height=640, adapter=args.adapter)
        try:
            run(window, args)
        finally:
            window.close()
