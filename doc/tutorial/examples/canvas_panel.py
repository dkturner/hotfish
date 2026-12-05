# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from time import perf_counter

from hotfish import canvas, direct, pyscene
from teapot import TEAPOT, rotation_z


def main():
    window = direct.Window(title="Tutorial · Canvas", width=960, height=600)
    scene = pyscene.Scene()
    model = scene.loadWavefrontObj(TEAPOT)

    render_pass = window.addRenderPass()
    graph, teapot = scene.createDrawables(window, [model], render_pass)
    scene_pass = render_pass.getSubpass(0)
    layer, composite = render_pass.addSubpass(), render_pass.addSubpass()
    document = canvas.Canvas.load(Path(__file__).with_name("panel.xml"))
    ui = canvas.CanvasRenderer(document, window, scene_pass, layer, composite)
    graph.camera((0, -49, 24), (0, 0, 0))

    playing = True
    bindings = canvas.PropertyBag(status="Rotating", action="Pause rotation")

    def toggle():
        nonlocal playing
        playing = not playing
        bindings.set("status", "Rotating" if playing else "Paused")
        bindings.set("action", "Pause rotation" if playing else "Resume rotation")

    bindings.setEventHandler("toggle", toggle)

    angle = 0.0
    previous = perf_counter()
    while not window.shouldClose():
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            ui.update(frame, bindings)
            now = perf_counter()
            if playing:
                angle += 0.8 * (now - previous)
            previous = now
            teapot.draw(frame, rotation_z(angle))
            ui.draw(frame)
    window.waitIdle()


if __name__ == "__main__":
    main()
