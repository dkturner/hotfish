# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from time import perf_counter

from hotfish import canvas, direct, pyscene
from teapot import TEAPOT, rotation_z


def main():
    window = direct.Window(title="Tutorial \u00b7 Canvas", width=960, height=600)
    scene = pyscene.Scene()
    model = scene.load_wavefront_obj(TEAPOT)

    graph, teapot = scene.create_drawables(window, [model])
    document = canvas.Canvas.load(Path(__file__).with_name("panel.xml"))
    ui = canvas.CanvasRenderer(document, graph)
    graph.camera((0, -49, 24), (0, 0, 0))

    playing = True
    bindings = canvas.PropertyBag(status="Rotating", action="Pause rotation")

    def toggle():
        nonlocal playing
        playing = not playing
        bindings.set("status", "Rotating" if playing else "Paused")
        bindings.set("action", "Pause rotation" if playing else "Resume rotation")

    bindings.set_event_handler("toggle", toggle)

    angle = 0.0
    previous = perf_counter()
    while not window.should_close():
        window.poll_events()
        with direct.DrawScope(window) as frame:
            ui.update(frame, bindings)
            now = perf_counter()
            if playing:
                angle += 0.8 * (now - previous)
            previous = now
            teapot.draw(frame, rotation_z(angle))
            ui.draw(frame)
    window.wait_idle()


if __name__ == "__main__":
    main()
