# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from hotfish.direct import *

VERTEX_SHADER = """
#version 450

layout(location = 0) out vec3 fragColor;

vec2 positions[3] = vec2[](
    vec2(0.0, -0.5),
    vec2(-0.5, 0.5),
    vec2(0.5, 0.5)
);

vec3 colors[3] = vec3[](
    vec3(1.0, 0.0, 0.0),
    vec3(0.0, 0.0, 1.0),
    vec3(0.0, 1.0, 0.0)
);

void main() {
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
    fragColor = colors[gl_VertexIndex];
}
"""

FRAGMENT_SHADER ="""
#version 450

layout(location = 0) in vec3 fragColor;

layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(fragColor, 1.0);
}
"""


if __name__ == "__main__":
    w = Window(title="Hello, triangle!")
    pb = w.add_pipeline()
    pb.depth_test(False)
    pb.vertex_shader(VERTEX_SHADER)
    pb.fragment_shader(FRAGMENT_SHADER)
    pipeline = pb.attach(w)
    while not w.should_close():
        w.poll_events()
        dc = w.draw_context()
        dc.pipeline(pipeline)
        dc.draw_vertices(3)
        dc.present()

    """
        auto pb = app->addPipeline();
    pb->depthTest(false);
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    hotfish::Pipeline* pipeline = pb->attach(app.get());

    while (!app->shouldClose()) {
        app->pollEvents();
        hotfish::DrawScope d(app.get());
        d->pipeline(pipeline);
        d->drawVertices(3);
        printFramecount();
    }
"""