# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Time the 16-ball demo with the window shader and an offscreen target."""

from pathlib import Path
import sys
from time import perf_counter

from hotfish import direct


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samples"))
    from sph_bowl import Bowl, Pool, camera_shader

    device = direct.Device(graphics=True)
    pool = Pool(device, balls=16)
    bowl = Bowl(device, pool)
    target = device.allocate_image(1080, 720, format=direct.ImageFormat.RGBA_FLOAT32)
    camera = camera_shader(bowl.field, bowl.flux, balls=bowl.balls).compile(device, device.add_render_pass(target))
    constants = bowl.camera(1080, 720)

    def run(count):
        previous = None
        for _ in range(count):
            frame = device.draw_context()
            pool.step.record(frame, pool.water.substeps)
            bowl.volume.record(frame)
            camera.draw(frame, constants)
            current = frame.submit()
            if previous is not None:
                previous.wait()
            previous = current
        previous.wait()

    run(45)  # Warm up and let the balls enter the water.
    frames = 135
    start = perf_counter()
    run(frames)
    elapsed = perf_counter() - start
    print(f"{device.adapter.name}, 16 balls, 1080x720, {1000*elapsed/frames:.2f} ms/frame")


if __name__ == "__main__":
    main()
