# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from time import perf_counter

from hotfish import direct, pyscene
from teapot import TEAPOT, rotation_z


def instance(scene, mesh, name, x, color):
    material = scene.addMaterial("pbr").setParam("baseColorFactor", color)
    placement = scene.addTransform().translate(x, 0, 0)
    return scene.addApply(name).set(placement).set(material).then(mesh)


def main():
    window = direct.Window(title="Tutorial · SceneGraph", width=960, height=600)
    scene = pyscene.Scene()
    mesh = scene.loadWavefrontObj(TEAPOT)["Teapot01"]
    left = instance(scene, mesh, "left teapot", -18, (0.18, 0.62, 0.92, 1))
    right = instance(scene, mesh, "right teapot", 18, (1, 0.45, 0.24, 1))
    gallery = scene.addParallel("gallery")
    gallery.add(left)
    gallery.add(right)

    graph, pair = scene.createDrawables(window, [gallery])
    graph.camera((0, -84, 37), (0, 0, 0))

    start = perf_counter()
    while not window.shouldClose():
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            angle = 0.35 * (perf_counter() - start)
            pair.draw(frame, rotation_z(angle))
    window.waitIdle()


if __name__ == "__main__":
    main()
