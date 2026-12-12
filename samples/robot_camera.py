# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Capture robot camera observations, play them back, or steer an arm from a live webcam."""

import argparse
from colorsys import hsv_to_rgb
from html import escape
from math import ceil, degrees, exp
from pathlib import Path
from struct import pack, unpack
from time import perf_counter, sleep
from zipfile import BadZipFile

from hotfish import canvas, direct, physics, pyscene, tensor

try:
    import numpy as np
except ImportError:
    np = None


BACKGROUND = (15, 22, 33)
PANEL = (24, 34, 49)
EMPTY_PIXEL = (8, 13, 21)
DEPTH_STOPS = ((20, 61, 119), (27, 159, 162), (248, 218, 130))
LINK_COLORS = ((98, 176, 251), (255, 169, 88), (169, 228, 160), (226, 155, 225))
STYLE = """
canvas { font-size: 15px; }
text { color: #e8eef7; }
.title { font-size: 34px; }
.heading { font-size: 19px; }
.muted { font-size: 14px; color: #aabbd1; }
.button { background: #22374b; border: 1px solid #47627a; border-radius: 7px; }
.button:hover { background: #304e69; }
.button-label { text-align: center; }
"""

VERTEX = """#version 450
layout(push_constant) uniform Layout { vec2 fit; } layoutInfo;
layout(location = 0) out vec2 uv;
void main() {
    uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4((2.0 * uv - 1.0) * layoutInfo.fit, 0.0, 1.0);
}
"""
FRAGMENT = """#version 450
layout(set = 0, binding = 0) uniform sampler2D preview;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    if (any(greaterThan(uv, vec2(1.0)))) discard;
    color = texture(preview, uv);
}
"""

LIVE_SIZE = (960, 510)
CAMERA_SIZE = (320, 240)
TRACKING_BOX = (24, 32, 296, 216)
LIVE_DOCUMENT = """<canvas vsize="%d,%d">
  <text class="title" position="28,16" size="660,46">Webcam arm tracking</text>
  <text class="muted" position="28,64" size="720,28">${status}</text>
  <rectangle class="button" position="788,24" size="144,38" onclick="${recalibrate}">
    <text class="button-label">Recalibrate</text>
  </rectangle>
  <text class="heading" position="28,91" size="432,34">Webcam</text>
  <text class="heading" position="500,91" size="432,34">Simulated arm</text>
  <text position="500,460" size="432,32">${angles}</text>
</canvas>""" % LIVE_SIZE
LIVE_FRAGMENT = f"""#version 450
#define SENSOR_WIDTH {CAMERA_SIZE[0]}
#define SENSOR_HEIGHT {CAMERA_SIZE[1]}
#define VIEW_WIDTH {LIVE_SIZE[0]}
#define VIEW_HEIGHT {LIVE_SIZE[1]}
""" + """
layout(set = 0, binding = 0, std430) readonly buffer Webcam { uint pixels[]; } webcam;
layout(set = 0, binding = 1, std430) readonly buffer Robot { vec4 pixels[]; } robot;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

bool inside(vec2 pos) {
    return all(greaterThanEqual(pos, vec2(0.0))) && all(lessThan(pos, vec2(1.0)));
}
int pixel_index(vec2 pos) {
    ivec2 p = ivec2(pos * vec2(SENSOR_WIDTH, SENSOR_HEIGHT));
    return p.y * SENSOR_WIDTH + p.x;
}
vec3 linear_rgb(vec3 srgb) {
    return mix(srgb / 12.92, pow((srgb + 0.055) / 1.055, vec3(2.4)), greaterThan(srgb, vec3(0.04045)));
}
void main() {
    if (!inside(uv)) discard;
    vec2 point = uv * vec2(VIEW_WIDTH, VIEW_HEIGHT);
    vec2 video_pos = (point - vec2(28, 126)) / vec2(432, 324);
    vec2 robot_pos = (point - vec2(500, 126)) / vec2(432, 324);
    vec3 srgb = vec3(15, 22, 33) / 255.0;
    if (inside(video_pos)) {
        srgb = unpackUnorm4x8(webcam.pixels[pixel_index(video_pos)]).rgb;
    } else if (inside(robot_pos)) {
        vec4 sample_value = robot.pixels[pixel_index(robot_pos)];
        int label = int(sample_value.x);
        const vec3 links[4] = vec3[](vec3(8, 13, 21), vec3(98, 176, 251),
                                      vec3(255, 169, 88), vec3(169, 228, 160));
        srgb = links[clamp(label, 0, 3)] / 255.0;
        if (label != 0) srgb *= clamp(1.0 - (sample_value.y - 2.8) * 0.8, 0.58, 1.0);
    }
    color = vec4(linear_rgb(srgb), 1.0);
}
"""


def preview_data(observations):
    labels = observations["link_id"]
    depth = observations["depth_m"]
    valid = observations["valid"]
    names = observations["link_names"].tolist()
    webcam = observations.get("webcam_rgb")
    if labels.ndim != 3 or not all(labels.shape) or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("link_id must be a nonempty (batch, height, width) array of nonnegative integers")
    if depth.shape != labels.shape or depth.dtype.kind != "f" or valid.shape != labels.shape:
        raise ValueError("depth_m and valid must match the link_id shape")
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("link_names must be a list of strings")
    if webcam is not None and (webcam.ndim != 3 or webcam.shape[-1] != 3 or
                               not all(webcam.shape) or webcam.dtype.kind != "f" or not np.isfinite(webcam).all()):
        raise ValueError("webcam_rgb must contain finite (height, width, 3) RGB values")
    return labels, depth, valid.astype(bool) & np.isfinite(depth) & (depth > 0), names, webcam


def link_color(label):
    if label <= len(LINK_COLORS):
        return LINK_COLORS[label - 1]
    return tuple(round(channel * 255) for channel in hsv_to_rgb(label * 0.618034 % 1, 0.55, 0.95))


def depth_colors(fraction):
    return np.rint(np.stack([np.interp(fraction, (0, .5, 1), stops)
                             for stops in zip(*DEPTH_STOPS)], axis=-1)).astype(np.uint8)


def place_image(pixels, rgb, x, y, width, height):
    """Fit an image in its panel while preserving its aspect ratio."""
    src_height, src_width, _ = rgb.shape
    scale = min(width / src_width, height / src_height)
    out_width, out_height = max(1, round(src_width * scale)), max(1, round(src_height * scale))
    columns = np.arange(out_width) * src_width // out_width
    rows = np.arange(out_height) * src_height // out_height
    x += (width - out_width) // 2
    y += (height - out_height) // 2
    pixels[y:y + out_height, x:x + out_width] = rgb[rows[:, None], columns]


def make_preview(observations, title, selected=None):
    labels, depth, valid, names, webcam = preview_data(observations)
    if selected is not None and not 0 <= selected < len(labels):
        raise ValueError(f"instance must be in [0, {len(labels) - 1}]")
    instances = range(len(labels)) if selected is None else (selected,)
    ids = sorted((set(range(1, len(names))) | set(map(int, np.unique(labels)))) - {0})
    near, far = (float(depth[valid].min()), float(depth[valid].max())) if valid.any() else (0., 0.)
    image_width, image_height = 304, 228
    columns = (28, 350, 672)
    top, row_height = 144, 264
    legend_y = top + image_height + 33 if webcam is not None else top
    scale_y = top + (len(instances) - 1) * row_height + image_height + 30
    width = 1004
    height = max(scale_y + 54, legend_y + 62 + 25 * len(ids))
    pixels = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    elements = []

    def text(x, y, value, style="", width=304):
        elements.append(f'<text class="{style}" position="{x},{y}" size="{width},42">{escape(value)}</text>')

    def panel(rgb, x, y):
        pixels[y - 1:y + image_height + 1, x - 1:x + image_width + 1] = PANEL
        pixels[y:y + image_height, x:x + image_width] = EMPTY_PIXEL
        place_image(pixels, rgb, x, y, image_width, image_height)

    text(columns[0], 16, "Robot camera", "title", 620)
    text(columns[0], 60, title, "muted", 620)
    text(columns[0], 93, "Depth", "heading")
    text(columns[1], 93, "Link mask", "heading")
    for row, instance in enumerate(instances):
        y = top + row * row_height
        text(columns[0], y - 32, f"Environment {instance}", "muted")
        distances = np.where(valid[instance], depth[instance], near)
        fraction = (distances - near) / (far - near) if far > near else np.full_like(distances, .5)
        shaded_depth = depth_colors(fraction)
        shaded_depth[~valid[instance]] = EMPTY_PIXEL
        mask = np.full((*labels.shape[1:], 3), EMPTY_PIXEL, dtype=np.uint8)
        for label in np.unique(labels[instance]):
            if label:
                mask[labels[instance] == label] = link_color(int(label))
        panel(shaded_depth, columns[0], y)
        panel(mask, columns[1], y)

    if valid.any():
        ramp_x = columns[0] + 82
        pixels[scale_y:scale_y + 9, ramp_x:ramp_x + 137] = depth_colors(np.linspace(0, 1, 137))
        text(columns[0], scale_y - 17, f"{near:.2f} m", "muted", 82)
        text(ramp_x + 149, scale_y - 17, f"{far:.2f} m", "muted", 95)
    else:
        text(columns[0], scale_y - 5, "No valid depth pixels", "muted")
    if webcam is not None:
        text(columns[2], 93, "Webcam RGB", "heading")
        panel(np.rint(np.clip(webcam, 0, 1) * 255).astype(np.uint8), columns[2], top)
    text(columns[2], legend_y, "Links", "heading")
    for i, label in enumerate(ids):
        y = legend_y + 35 + 25 * i
        x = columns[2]
        pixels[y + 3:y + 15, x:x + 12] = link_color(label)
        name = names[label] if label < len(names) and names[label] else f"Link {label}"
        text(x + 21, y - 11, name, "muted", image_width - 21)

    document = f'<canvas vsize="{width},{height}">{"".join(elements)}</canvas>'
    return pixels, document


def camera_window(title, width, height, validation):
    flags = direct.WindowCreateFlags.DEFAULT
    if validation:
        flags |= direct.WindowCreateFlags.ENABLE_VALIDATION
    return direct.Window(flags=flags, title=title, width=width, height=height)


def screen_pipeline(window, ui, descriptors, fragment):
    builder = window.add_pipeline()
    builder.vertex_shader(VERTEX)
    builder.fragment_shader(fragment)
    builder.add_descriptor_set(descriptors)
    builder.add_push_constants(8)
    builder.backface_cull(False)
    builder.depth_test(False)
    return builder.attach(ui.scene_subpass)


def draw_screen(frame, pipeline, descriptors, size, width, height):
    fit = min(size.width / width, size.height / height)
    frame.pipeline(pipeline)
    frame.descriptor_set(0, descriptors)
    frame.push_constants(pack("=2f", width * fit / size.width, height * fit / size.height))
    frame.draw_vertices(3)


def show(pixels, document, title, *, frames=None, validation=False):
    height, width, _ = pixels.shape
    scale = min(1, 1004 / width, 780 / height)
    window = camera_window(f"Hotfish · Robot camera · {title}", round(width * scale), round(height * scale), validation)
    ui = canvas.CanvasRenderer(canvas.parse_xml(document, STYLE), window)
    texture = window.load_image(f"P6\n{width} {height}\n255\n".encode() + pixels.tobytes())
    bindings = window.add_descriptor_set()
    bindings.add_texture(texture)
    descriptors = bindings.create()
    pipeline = screen_pipeline(window, ui, descriptors, FRAGMENT)
    shown = 0
    try:
        while not window.should_close() and (frames is None or shown < frames):
            window.poll_events()
            with direct.DrawScope(window) as frame:
                size = frame.framebuffer_size()
                if size.width and size.height:
                    ui.update(frame)
                    draw_screen(frame, pipeline, descriptors, size, width, height)
                    ui.draw(frame)
            shown += 1
            sleep(1 / 30)
    finally:
        window.wait_idle()


def capture_observations(steps, webcam_index, validation, *, collect):
    device = direct.Device(graphics=True, validation=validation)
    robot = physics.load_urdf(Path(__file__).with_suffix(".urdf"), gravity=(0, 0, 0))
    world = robot.model.compile(device, batch_size=2)
    camera = physics.RobotCamera(device, robot, world, width=320, height=240, host_visible=True)
    for instance in range(world.batch_size):
        camera.set_view(instance, (0, -3, .65), (0, 0, .65))
    commands = tensor.Tensor(device, (2, robot.model.action_count), host_visible=True)
    # Apply opposing 1.2 N·m torques for the two snapshot environments.
    commands.view.buffer.set_data(0, pack("=2f", -0.15, 0.15))
    for _ in range(steps):
        world.step(1 / 180, substeps=2, commands=commands.view)

    with direct.DrawScope(device) as frame:
        observations = camera.record(frame)
        frame.submit().wait()
    values = observations.view.buffer.get_data()
    batch, height, width, _ = observations.view.shape
    data = memoryview(values).cast("f")
    for instance in range(batch):
        offset = instance * height * width * 4
        ids = sorted(set(int(v) for v in data[offset:offset + height * width * 4:4]) - {0})
        print(f"Environment {instance} sees {', '.join(name for name, j in camera.labels.items() if j in ids)}")

    webcam = None
    if webcam_index is not None:
        with pyscene.Webcam(device, webcam_index, width=width, height=height) as capture:
            webcam = capture.read()
        print(f"Captured webcam RGB tensor {tuple(webcam.view.shape)}")

    if not collect:
        return None
    pixels = np.frombuffer(values, dtype=np.float32).reshape(observations.view.shape)
    arrays = dict(link_id=pixels[..., 0].astype(np.int32), depth_m=pixels[..., 1],
                  valid=pixels[..., 3].astype(bool), link_names=np.array(["", *camera.labels]))
    if webcam is not None:
        rgb = webcam.view.buffer.get_data()
        arrays["webcam_rgb"] = np.frombuffer(rgb, dtype=np.float32).reshape(webcam.view.shape)
    return arrays


class MovingShapeTracker:
    def __init__(self, cv2):
        self.cv2 = cv2
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.recalibrate()

    def recalibrate(self):
        self.background = self.cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=20, detectShadows=True)
        self.warmup = 24

    def update(self, rgb):
        x0, y0, x1, y1 = TRACKING_BOX
        region = rgb[y0:y1, x0:x1]
        if self.warmup:
            self.background.apply(region)
            self.warmup -= 1
            return None
        foreground = self.background.apply(region, learningRate=0)
        # MOG2 reports shadows as 127. Keep foreground pixels and remove small specks.
        mask = (foreground == 255).astype(np.uint8)
        mask = self.cv2.morphologyEx(mask, self.cv2.MORPH_OPEN, self.kernel)
        _, _, components, centers = self.cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = components[1:, self.cv2.CC_STAT_AREA]
        if not areas.size:
            return None
        largest = int(areas.argmax()) + 1
        area = areas[largest - 1]
        if not 0.006 * mask.size <= area <= 0.45 * mask.size:
            return None
        x, y, width, height = map(int, components[largest, :4])
        center = centers[largest] + (x0, y0)
        return center, (x + x0, y + y0, x + x0 + width - 1, y + y0 + height - 1)


def follow_webcam(webcam_index, *, frames=None, validation=False):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("live tracking requires OpenCV. Install it with python -m pip install opencv-python") from error

    width, height = CAMERA_SIZE
    window = camera_window("Hotfish · Webcam arm tracking", *LIVE_SIZE, validation)
    robot = physics.load_urdf(Path(__file__).with_suffix(".urdf"), gravity=(0, 0, 0))
    world = robot.model.compile(window)
    camera = physics.RobotCamera(window, robot, world, width=width, height=height)
    camera.set_view(0, (0, -3, .62), (0, 0, .62))
    shoulder = robot.joints["shoulder"]
    angle_view = world.joint_state(shoulder)
    joints = tensor.input("joints", world.joint_tensor.view.shape)
    target_angle = tensor.parameter("target_angle")
    # Proportional error and velocity damping. The world clamps the motor command to [-1, 1].
    command = 2.6 * (target_angle - joints[:, int(shoulder), 0]) - .48 * joints[:, int(shoulder), 1]
    controller = tensor.compile(window, [joints, target_angle], [command[:, None]])
    commands = tensor.Tensor(window, (1, robot.model.action_count))

    ui = canvas.CanvasRenderer(canvas.parse_xml(LIVE_DOCUMENT, STYLE), window)
    bindings = window.add_descriptor_set()
    video_usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.SHARED
    video_binding = bindings.add_per_frame_data(width * height * 4, video_usage)
    robot_pixels = camera.observations.view
    bindings.add_data(robot_pixels.buffer, robot_pixels.byte_size, robot_pixels.offset)
    descriptors = bindings.create()
    pipeline = screen_pipeline(window, ui, descriptors, LIVE_FRAGMENT)
    tracker = MovingShapeTracker(cv2)
    overlay = canvas.PropertyBag(status="", angles="")
    overlay.set_event_handler("recalibrate", tracker.recalibrate)
    video = np.full((height, width, 4), 255, dtype=np.uint8)
    x0, y0, x1, y1 = TRACKING_BOX

    target = measured = 0.0
    shown = 0
    try:
        with pyscene.Webcam(window, webcam_index, width=width, height=height) as capture:
            last = perf_counter()
            while not window.should_close() and (frames is None or shown < frames):
                window.poll_events()
                if window.should_close():
                    break
                view = capture.read().view
                rgb = np.frombuffer(view.buffer.get_data(), dtype=np.float32).reshape(height, width, 3)
                mirrored = np.rint(rgb[:, ::-1] * 255).astype(np.uint8)
                video[..., :3] = mirrored
                now = perf_counter()
                dt = min(1 / 15, max(1 / 240, now - last))
                last = now
                calibrating = tracker.warmup > 0
                shape = tracker.update(mirrored)
                cv2.rectangle(video, (x0, y0), (x1 - 1, y1 - 1), (156, 194, 218, 255), 1)
                if shape is not None:
                    center, (left, top, right, bottom) = shape
                    desired = 1.1 * (2 * (center[0] - x0) / (x1 - x0 - 1) - 1)
                    target += (1 - exp(-12 * dt)) * (desired - target)
                    mark = (113, 245, 181, 255)
                    cv2.rectangle(video, (left, top), (right, bottom), mark, 2)
                    cv2.circle(video, tuple(round(c) for c in center), 5, mark, -1, cv2.LINE_AA)
                    overlay["status"] = "Tracking · move your hand left or right"
                elif calibrating:
                    target = 0.0
                    overlay["status"] = "Calibrating · keep your hand outside the box"
                else:
                    overlay["status"] = "Wave your hand inside the box"
                overlay["angles"] = (f"Target {degrees(target):+.0f}°     Arm {degrees(measured):+.0f}°"
                                     f"     Error {abs(degrees(target - measured)):.0f}°")

                with direct.DrawScope(window) as frame:
                    size = frame.framebuffer_size()
                    if size.width and size.height:
                        ui.update(frame, overlay)
                        controller.record(frame, [world.joint_tensor.view, target], [commands.view])
                        world.record(frame, dt, substeps=ceil(dt * 240), commands=commands.view)
                        camera.record(frame)
                        frame.set_per_frame_data(descriptors, video_binding, video.tobytes())
                        draw_screen(frame, pipeline, descriptors, size, *LIVE_SIZE)
                        ui.draw(frame)
                        frame.submit().wait()
                        measured, _ = unpack("=2f", angle_view.buffer.get_data(angle_view.offset, angle_view.byte_size))
                shown += 1
    finally:
        window.wait_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    playback = parser.add_mutually_exclusive_group()
    playback.add_argument("--view", metavar="ARCHIVE", type=Path, nargs="?", const=Path("observations.npz"),
                          help="open a saved capture (default archive: observations.npz)")
    playback.add_argument("--preview", action="store_true", help="open the new capture in a Hotfish window")
    playback.add_argument("--follow", action="store_true", help="steer the simulated arm by waving at the webcam")
    parser.add_argument("--webcam", type=int, nargs="?", const=0, metavar="INDEX",
                        help="select a local webcam for capture or live tracking (default index: 0)")
    parser.add_argument("--steps", type=int, help="simulation steps before capture (default: 60)")
    parser.add_argument("--output", type=Path, help="save the capture to an NPZ file")
    parser.add_argument("--instance", type=int, help="show only this zero-based environment")
    parser.add_argument("--frames", type=int, help="close the window after this many frames")
    parser.add_argument("--validation", action="store_true", help="enable Vulkan validation")
    args = parser.parse_args()

    display = args.preview or args.follow or args.view is not None
    if args.view is not None and any(value is not None for value in (args.steps, args.webcam, args.output)):
        parser.error("--view opens an archive. Use --preview to capture and display together.")
    if args.follow and any(value is not None for value in (args.steps, args.output, args.instance)):
        parser.error("--follow runs a live camera and one arm. Use --preview or --view for snapshots.")
    if not display and (args.instance is not None or args.frames is not None):
        parser.error("--instance and --frames require a display mode")
    if args.frames is not None and args.frames < 1:
        parser.error("frames must be positive")
    if args.webcam is not None and args.webcam < 0:
        parser.error("webcam index must be nonnegative")
    if (display or args.output is not None) and np is None:
        parser.error("saving or viewing a capture requires NumPy. Install it with python -m pip install numpy")

    if args.follow:
        try:
            follow_webcam(0 if args.webcam is None else args.webcam, frames=args.frames, validation=args.validation)
        except RuntimeError as error:
            parser.exit(1, f"{parser.prog}: {error}\n")
        return
    if args.view is not None:
        title = args.view.name
        try:
            with np.load(args.view, allow_pickle=False) as archive:
                pixels, document = make_preview(archive, title, args.instance)
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            parser.error(f"{args.view}: {error}")
    else:
        steps = 60 if args.steps is None else args.steps
        if steps < 0:
            parser.error("steps must be nonnegative")
        arrays = capture_observations(steps, args.webcam, args.validation,
                                      collect=args.preview or args.output is not None)
        title = "New capture" if args.output is None else args.output.name
        if args.preview:
            try:
                pixels, document = make_preview(arrays, title, args.instance)
            except ValueError as error:
                parser.error(str(error))
        if args.output is not None:
            with args.output.open("wb") as file:
                np.savez_compressed(file, **arrays)
            print(f"Saved observations to {args.output}")
        if not args.preview:
            return
    show(pixels, document, title, frames=args.frames, validation=args.validation)


if __name__ == "__main__":
    main()
