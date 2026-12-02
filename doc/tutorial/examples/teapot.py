from math import cos, sin
from pathlib import Path
from time import perf_counter

from hotfish import direct, pyscene

TEAPOT = Path(__file__).resolve().parents[3] / "samples" / "teapot.obj"


def rotation_z(angle):
    c, s = cos(angle), sin(angle)
    return ((c, s, 0, 0), (-s, c, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def main(frame_limit=None):
    window = direct.Window(title="Tutorial · Teapot", width=960, height=600)
    scene = pyscene.Scene()
    model = scene.loadWavefrontObj(TEAPOT)
    graph, teapot = scene.createDrawables(window, [model])
    graph.camera((0, -49, 24), (0, 0, 0))

    start = perf_counter()
    frames = 0
    while not window.shouldClose():
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            teapot.draw(frame, rotation_z(0.8 * (perf_counter() - start)))
        frames += 1
        if frame_limit is not None and frames >= frame_limit:
            break
    window.waitIdle()


if __name__ == "__main__":
    main()
