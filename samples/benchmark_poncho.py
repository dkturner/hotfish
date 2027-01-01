# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Compare poncho meshes at the same physical time. Requires NumPy."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from cloth_belt import DT, WALK_START, Outfit, direct, scene_graph, tensor


# Knot refinement, collision intervals, shading intervals, comparison case.
CASES = {
    "default": (1, (25, 33), (45, 72), "contact"),
    # Check repeatability independently of changes to the display grid.
    "repeat": (1, (25, 33), (45, 72), "default"),
    "render": (1, (25, 33), (90, 144), "default"),
    "contact": (1, (40, 56), (45, 72), "fine"),
    "medium": (2, (40, 56), (45, 72), "fine"),
    "fine": (3, (40, 56), (45, 72), "fine"),
}


def distances(points, fields, poses):
    """Minimum signed distance to the moving character over valid bone grids."""
    result = np.full(len(points), np.inf)
    for field in fields:
        grid = field.grid
        # Mat4f exposes its columns first. Poses are rigid.
        pose = np.asarray(poses[field.joint])
        local = (points - pose[3, :3]) @ pose[:3, :3].T
        lower = np.array(grid.origin)
        upper = lower + (np.array(grid.size)-1)*grid.voxel_size
        ids = np.flatnonzero(np.all((local >= lower) & (local <= upper), axis=1))
        values = [grid.sample(point)[0] for point in local[ids]]
        result[ids] = np.minimum(result[ids], values)
    return result


def measure(outfit, controls, pose):
    """Use a common UV lattice independent of all three resolutions."""
    q = controls[outfit.mapping].reshape(2, -1, 3)
    panel = outfit.panels[0]
    uv = [(i/60, j/88) for j in range(89) for i in range(61)]
    basis = panel.basis(uv)
    points = np.concatenate([basis.apply(side) for side in q])
    if not np.isfinite(points).all():
        raise ArithmeticError("nonfinite surface")
    signed = distances(points, outfit.body.collection.fields, pose)
    # Both panels have the same parameter orientation at the shoulder.
    edges = [panel.basis([(i/100, v) for i in range(101) if i <= 20 or i >= 80]) for v in (1, 0)]
    a, b = [edge.apply(side) for edge, side in zip(edges, q)]
    ta, tb = [edge.dv.apply(side) for edge, side in zip(edges, q)]
    angle = np.arctan2(np.linalg.norm(np.cross(ta, tb), axis=1), np.sum(ta*tb, axis=1))
    return dict(points=points, penetration=max(0., -signed.min())*1000,
                deficit=max(0., outfit.body.clearance-signed.min())*1000,
                gap=1000*np.linalg.norm(a-b, axis=1).max(), angle=np.degrees(angle.max()))


def run(case, frames, output):
    refinement, collision, render, _ = CASES[case]
    device = direct.Device(graphics=True)
    outfit = Outfit(device, refinement, collision, render)
    renderer, walk, _, _ = scene_graph(device, outfit, device.allocate_image(64, 64))
    sample = walk.fixed_step_sampler(DT)
    steps = round(1/(60*DT))
    times = []
    for i in range(frames):
        start = perf_counter()
        frame = device.draw_context()
        outfit.advance(frame, sample, i*steps, steps)
        outfit.shade.record(frame)
        frame.submit().wait()
        if i:  # Exclude cold shaders, include submission and synchronization.
            times.append(1000*(perf_counter()-start))
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform == "darwin" else 1024)
    except ImportError:
        rss = float("nan")
    host = tensor.Tensor(device, outfit.control_x.view.shape, host_visible=True)
    graph = tensor.StreamGraph(device)
    graph.output(graph.input(outfit.control_x), host)
    graph.compile().run(device)
    q = np.frombuffer(host.view.buffer.get_data(), np.float32).reshape(-1, 3)
    metrics = measure(outfit, q, sample(max(0, frames*steps-round(WALK_START/DT))))
    np.savez(output, **metrics, adapter=device.adapter.name, controls=len(q), control_positions=q, mass=outfit.mass,
             samples=outfit.nc, vertices=len(outfit.uv), ms=np.median(times), rss=rss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=6, help="60 Hz frames per case, including one warm-up")
    parser.add_argument("--check-repeatability", action="store_true",
                        help="Fail if the repeat or higher display resolution changes any final control position")
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("at least two frames are needed")
    if args.case:
        run(args.case, args.frames, args.output)
        return

    # Separate processes keep peak resident memory independent of case order.
    results = {}
    with TemporaryDirectory() as folder:
        for name in CASES:
            path = Path(folder) / (name + ".npz")
            subprocess.run([sys.executable, __file__, "--frames", str(args.frames),
                            "--case", name, "--output", str(path)], check=True)
            with np.load(path) as data:
                results[name] = dict(data)
    print(f"{results['default']['adapter']}, frame {args.frames}, median of {args.frames-1} warm frames")
    print("case     controls samples render kg     ms/frame RSS_MiB depth_mm deficit_mm seam_mm seam_deg RMS_mm vs")
    for name, row in results.items():
        ref = CASES[name][-1]
        delta = row["points"] - results[ref]["points"]
        rms = 1000*np.sqrt(np.mean(np.sum(delta*delta, axis=1)))
        print(f"{name:8} {row['controls']:7} {row['samples']:7} {row['vertices']:6} {row['mass']:.4f} "
              f"{row['ms']:8.2f} {row['rss']:7.1f} {row['penetration']:8.3f} {row['deficit']:10.3f} "
              f"{row['gap']:7.4f} {row['angle']:8.4f} {rms:6.3f} {ref}")

    if args.check_repeatability:
        reference = results["default"]["control_positions"]
        for name in ("repeat", "render"):
            if not np.array_equal(reference, results[name]["control_positions"]):
                raise SystemExit(f"{name} changed the final control positions")


if __name__ == "__main__":
    main()
