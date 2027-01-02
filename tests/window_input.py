# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Native window input regression. Follow the prompts on each desktop backend.

On Linux, --xvfb runs the sequence in an isolated virtual X11 display.
Requires xvfb-run, xwininfo and libXtst. Never inject events on the desktop.
"""

import argparse
from pathlib import Path
import sys
from time import monotonic, sleep

from hotfish import canvas, direct

TITLE = "Hotfish input regression"
DOCUMENT = """<canvas vsize="480,300">
  <rectangle>
    <text position="12,8" size="456,40">${prompt}</text>
    <input list-binding="${rows}" record-key="${id}" position="20,${y}" size="440,40" value="${text}"/>
    <rectangle position="20,220" size="440,60" class="drag"><text>Drag this file</text></rectangle>
  </rectangle>
</canvas>"""
STYLE = """
rectangle { background: #142338; }
text { color: white; font-size: 16px; }
input { background: white; color: black; }
input:focus { border: 2px solid blue; }
.drag { background: #307466; }
"""


def run(drive=None):
    window = direct.Window(title=TITLE, width=480, height=300, flags=direct.WindowCreateFlags.ENABLE_VALIDATION)
    document = canvas.parse_xml(DOCUMENT, STYLE)
    ui = canvas.CanvasRenderer(document, window)
    edited = dict(id="b", text="Select this row")
    rows = [dict(id="a", text="First"), edited]
    prompts = ["Click the second field and select all its text.",
               "Type x to replace the selection.", "Type y after the field disappears.",
               "Drag the green bar outside and cancel.", "Click the first field once.",
               "Drag the green bar onto the first field."]
    stage = clicks = releases = drops = 0
    dropped_at = None
    source = Path(__file__).resolve()
    deadline = monotonic() + (30 if drive else 180)
    last = -1
    try:
        while not window.should_close() and monotonic() < deadline:
            window.poll_events()
            keys = []
            for event in window.input_events():
                item = event.data
                if isinstance(item, direct.KeyEvent) and item.action == direct.KeyAction.RELEASE:
                    keys.append(item.key)
                if isinstance(item, direct.FileDropEvent):
                    assert stage == 5 and list(map(Path, item.paths)) == [source]
                    drops += 1
                    dropped_at = monotonic()
                if isinstance(item, direct.PointerEvent):
                    kind = direct.PointerEventType
                    if item.type == kind.PRESS and stage in (3, 5):
                        assert window.begin_file_drag([source]), "native drag failed to start"
                    elif stage == 4:
                        clicks += item.type == kind.PRESS
                        releases += item.type == kind.RELEASE
            for i, row in enumerate(rows):
                row["y"] = 50 + 50*i
            with direct.DrawScope(window) as frame:
                ui.update(frame, dict(rows=rows, prompt=prompts[stage]))
                frame.render_pass(ui.render_pass)
                ui.draw(frame)
            if stage != last:
                last = stage
                print(prompts[stage], flush=True)
                if drive:
                    drive(stage)
            if stage == 0 and direct.Key.A in keys:
                rows[:] = [edited, dict(id="new", text="Inserted"), rows[0]]
                stage = 1
            elif stage == 1 and direct.Key.X in keys:
                assert edited["text"] == "x" and rows[1]["text"] == "Inserted", rows
                rows.remove(edited)
                stage = 2
            elif stage == 2 and direct.Key.Y in keys:
                assert [row["text"] for row in rows] == ["Inserted", "First"], rows
                stage = 3
            elif stage == 3 and any(e.type == direct.PointerEventType.CANCEL for e in window.pointer_events()):
                stage = 4
            elif stage == 4 and releases:
                assert clicks == releases == 1
                stage = 5
            elif stage == 5 and dropped_at and monotonic() - dropped_at > .25:
                assert clicks == releases == drops == 1
                print("Selection, reorder, deletion, drag cancellation, click and second drop passed")
                return
        raise RuntimeError(f"input test interrupted at {prompts[stage]}")
    finally:
        window.close()


def grapheme_edits(type_keys):
    accent, emoji = "e\u0301", "👩🏾\u200d💻"
    text = "a" + accent + emoji + "b"
    values = dict(line=text, area=text, source=f"**{text}**", hidden=f"**{text}**", narrow=emoji + accent)
    document = canvas.parse_xml("""<canvas vsize="480,300">
        <input position="0,0" size="480,40" value="${line}"/>
        <textarea position="0,40" size="480,50" value="${area}"/>
        <textarea position="0,90" size="480,50" value="${source}" format="markdown"/>
        <textarea position="0,140" size="480,50" value="${hidden}" format="markdown" hide-marks="true"/>
        <textarea position="0,190" size="8,100" value="${narrow}"/>
    </canvas>""")
    window = direct.Window(title=TITLE, width=480, height=300, flags=direct.WindowCreateFlags.ENABLE_VALIDATION)
    ui = canvas.CanvasRenderer(document, window)

    def press(*keys):
        type_keys(*keys)
        window.poll_events()
        with direct.DrawScope(window) as frame:
            ui.update(frame, values)
            frame.render_pass(ui.render_pass)
            ui.draw(frame)

    try:
        press()  # The first draw opens the window.
        window.poll_events()  # Process the initial focus change before injecting keys.
        for name in ("line", "area", "source", "hidden"):
            original = values[name]
            prefix = ["Right"] * (3 if name == "source" else 1)
            press("Tab", "Home", *prefix, "Shift_L+Right", "Control_L+c")
            assert window.clipboard_text() == accent, name
            press("Right", "Shift_L+Right", "Control_L+x")
            assert window.clipboard_text() == emoji and values[name] == original.replace(emoji, ""), name
            press("Control_L+v")
            assert values[name] == original, name
            press("Left", "BackSpace", "Delete")
            assert values[name] == original.replace(accent + emoji, ""), (name, values)

        # Hidden syntax can fall inside a displayed cluster. The caret was
        # after 'a', and is now between 'e' and its newly bound accent.
        values["hidden"] = "**e\u0301x**"
        press("BackSpace")
        assert values["hidden"] == "**x**"
        values["hidden"] = "**e**\u0301x"
        press("Home", "Shift_L+Right", "Control_L+x")
        assert window.clipboard_text() == accent and values["hidden"] == "x"

        # Each cluster is wider than this field. Home and End must still
        # select the entire cluster on its own visual row.
        press("Tab", "Control_L+Home", "Shift_L+End", "Control_L+c")
        assert window.clipboard_text() == emoji
        press("Down", "Home", "Shift_L+End", "Control_L+c")
        assert window.clipboard_text() == accent
        print("Grapheme selection, clipboard, deletion and wrapping passed")
    finally:
        window.close()


def x11_driver():
    import ctypes as c
    import re
    import subprocess
    import threading

    xlib, test = c.CDLL("libX11.so.6"), c.CDLL("libXtst.so.6")
    xlib.XOpenDisplay.restype = c.c_void_p
    display = c.c_void_p(xlib.XOpenDisplay(None))
    assert display

    def send(fn, *args, wait=True, delay_ms=0):
        fn(display, *args, delay_ms)
        if wait:
            xlib.XFlush(display)
            sleep(.12)

    def key(name, pressed, wait=True):
        code = xlib.XKeysymToKeycode(display, xlib.XStringToKeysym(name.encode()))
        # GLFW's XIM filter drops repeated presses of the same key with
        # identical X11 timestamps. Space events on the server even when
        # the whole sequence is queued before a single poll.
        send(test.XTestFakeKeyEvent, code, int(pressed), wait=wait, delay_ms=2)

    def type_keys(*chords):
        for chord in chords:
            keys = chord.split("+")
            for k in keys:
                key(k, True, False)
            for k in reversed(keys):
                key(k, False, False)
        xlib.XSync(display, 0)

    def gesture(stage):
        sleep(.3)
        if stage in (1, 2):
            letter = "x" if stage == 1 else "y"
            key(letter, True)
            key(letter, False)
            return
        info = subprocess.check_output(["xwininfo", "-name", TITLE], text=True)
        x, y = map(int, re.findall(r"Absolute upper-left [XY]:\s+(-?\d+)", info))
        def move(px, py):
            send(test.XTestFakeMotionEvent, -1, x+px, y+py)
        move(100, {0: 120, 4: 70}.get(stage, 250))
        send(test.XTestFakeButtonEvent, 1, 1)
        if stage == 3:
            move(600, 370)
        elif stage == 5:
            move(100, 70)
        send(test.XTestFakeButtonEvent, 1, 0)
        if stage == 0:
            key("Control_L", True)
            key("a", True)
            key("a", False)
            key("Control_L", False)

    def drive(stage):
        threading.Thread(target=gesture, args=(stage,), daemon=True).start()
    return drive, type_keys


def run_x11():
    drive, type_keys = x11_driver()
    grapheme_edits(type_keys)
    run(drive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xvfb", action="store_true")
    if parser.parse_args().xvfb:
        import os
        import subprocess
        env = dict(os.environ, XDG_SESSION_TYPE="x11")
        env.pop("WAYLAND_DISPLAY", None)
        subprocess.run(["xvfb-run", "-a", sys.executable, "-c",
                        "from window_input import run_x11; run_x11()"],
                       cwd=Path(__file__).parent, env=env, check=True)
    else:
        run()
