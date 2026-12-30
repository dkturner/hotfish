# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Check MP4 recording without an external decoder or a display."""

from pathlib import Path
from struct import pack, unpack_from
import sys
from tempfile import TemporaryDirectory
from time import sleep

from hotfish import direct


def pipeline(group, render_pass):
    builder = group.add_pipeline()
    builder.vertex_shader("""#version 450
        void main() {
            gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, .5, 1);
        }
    """)
    builder.fragment_shader("""#version 450
        layout(location=0) out vec4 result;
        layout(push_constant) uniform Color { float value; };
        void main() { result = vec4(1-value, value, gl_FragCoord.y < 90 ? 0.0 : 1.0, 1); }
    """)
    builder.backface_cull(False)
    builder.depth_test(False)
    builder.add_push_constants(4)
    return builder.attach(render_pass.add_subpass())


def draw(frame, pipe, value):
    frame.pipeline(pipe)
    frame.push_constants(pack("=f", value))
    frame.draw_vertices(3)


def check_file(path, size, count, fps, *, level=None, realtime=False):
    data = path.read_bytes()
    assert data[4:8] == b"ftyp"
    movie = data.index(b"moov")
    avcc = data.index(b"avcC", movie) + 4
    assert data[avcc] == 1 and data[avcc+1] in (66, 77)
    if level:
        assert data[avcc+3] == level
    assert data[avcc+5] & 31 == 1 and data[avcc+8] & 31 == 7
    assert unpack_from(">HH", data, data.index(b"avc1", movie) + 28) == size
    scale, duration = unpack_from(">II", data, data.index(b"mdhd", movie) + 16)
    assert scale == fps and (duration > count if realtime else duration == count)
    sizes = data.index(b"stsz", movie)
    assert unpack_from(">II", data, sizes + 8) == (0, count)
    offset = data.index(b"mdat") + 4
    for i, length in enumerate(unpack_from(f">{count}I", data, sizes + 16)):
        end = offset + length
        types = []
        while offset < end:
            n = unpack_from(">I", data, offset)[0]
            assert n > 0
            types.append(data[offset+4] & 31)
            offset += 4 + n
        assert offset == end and (5 if i % fps == 0 else 1) in types
    assert offset == movie - 4


def headless(device, folder):
    auto, sw, hw = direct.VideoEncoder.AUTO, direct.VideoEncoder.SOFTWARE, direct.VideoEncoder.VULKAN
    for options in (dict(fps=0), dict(fps=121), dict(bitrate=0)):
        try:
            direct.VideoRecorder(device, folder / "invalid.mp4", **options)
        except ValueError:
            continue
        raise AssertionError(options)
    with direct.VideoRecorder(device, folder / "unused.mp4") as video:
        assert video.frame_count == 0
    assert not (folder / "unused.mp4").exists()

    def record(name, encoder, size, frames, fps, *, level=None, realtime=False, floating=False):
        path = folder / name
        group = device.add_resource_group()
        fmt = direct.ImageFormat.RGBA_FLOAT32 if floating else direct.ImageFormat.RGBA32
        image = group.allocate_image(*size, format=fmt)
        pipe = pipeline(group, group.add_render_pass(image))
        timing = direct.VideoTiming.REALTIME if realtime else direct.VideoTiming.FIXED
        with direct.VideoRecorder(device, path, encoder=encoder, fps=fps, timing=timing) as video:
            for i in range(frames):
                if realtime and i:
                    sleep(3 / fps)
                with direct.DrawScope(device) as frame:
                    draw(frame, pipe, i / max(1, frames - 1))
                    video.capture(frame, image)
                    if i == 0 and not realtime:
                        try:
                            video.capture(frame, image)
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError("accepted two captures in one frame")
        video.close()
        assert video.frame_count == frames
        if encoder == auto:
            assert bool(video.fallback_reason) == (video.encoder == sw)
            if not device.adapter.video_encode_h264:
                assert video.encoder == sw
        else:
            assert video.encoder == encoder and not video.fallback_reason
        print(name, video.encoder, video.fallback_reason)
        check_file(path, tuple(d + d % 2 for d in size), frames, fps, level=level, realtime=realtime)
        return video.encoder

    # Never truncate a file for a target that was not rendered in this frame.
    untouched = folder / "untouched.mp4"
    untouched.write_bytes(b"original")
    image = device.allocate_image(64, 64)
    with direct.VideoRecorder(device, untouched, encoder=sw) as video:
        with direct.DrawScope(device) as frame:
            try:
                video.capture(frame, image)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted a target before rendering")
    assert untouched.read_bytes() == b"original"

    backend = record("auto.mp4", auto, (320, 180), 15, 12, floating=True)
    record("odd.mp4", sw, (321, 181), 10, 6)
    record("level.mp4", sw, (1920, 1080), 2, 60, level=42)
    record("elapsed.mp4", sw, (128, 96), 2, 60, realtime=True)
    if backend == hw:
        record("hardware.mp4", hw, (320, 180), 4, 30)
    elif not device.adapter.video_encode_h264:
        try:
            direct.VideoRecorder(device, folder / "strict.mp4", encoder=hw)
        except RuntimeError:
            return
        raise AssertionError("Vulkan-only recorder accepted a missing queue")


def windowed(folder):
    window = direct.Window(flags=direct.WindowCreateFlags.ENABLE_VALIDATION, width=320, height=180)
    group = window.add_resource_group()
    pipe = pipeline(group, group.add_render_pass())
    path = folder / "window.mp4"
    # A file error must leave the acquired swapchain image usable.
    try:
        with window.record_video(folder / "missing" / "file.mp4"):
            with direct.DrawScope(window) as frame:
                draw(frame, pipe, 0)
    except RuntimeError as error:
        assert "MP4 output" in str(error)
    else:
        raise AssertionError("recording to a missing directory succeeded")
    with window.record_video(path, fps=6) as video:
        try:
            window.record_video(folder / "second.mp4")
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted two simultaneous window recordings")
        for i in range(12):
            if i == 4:
                window.resize(384, 256)
            window.poll_events()
            with direct.DrawScope(window) as frame:
                draw(frame, pipe, i / 11)
        window.close()
    assert video.frame_count == 12
    check_file(path, (320, 180), 12, 6)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        if "--window" in sys.argv:
            windowed(Path(tmp))
        else:
            try:
                device = direct.Device(graphics=True, validation=True)
            except RuntimeError as exc:
                if str(exc) == "no Vulkan graphics and compute device found":
                    raise SystemExit(77)
                raise
            headless(device, Path(tmp))
