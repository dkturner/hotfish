# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0
"""Edit Markdown in Canvas. Run with --frames 2 for a short rendering check."""

import argparse

from hotfish import canvas, direct


DOCUMENT = """<canvas vsize="720,440">
  <rectangle class="paper">
    <text class="title" position="24,16" size="672,38">Markdown notes</text>
    <button position="24,64" size="40,32" format="bold" target="${notes}">B</button>
    <button position="70,64" size="40,32" format="italic" target="${notes}">I</button>
    <checkbox position="126,64" size="220,32" checked="${hideMarks}">Hide formatting marks</checkbox>
    <textarea hide-marks="${hideMarks}" position="24,108" size="-24,-24" value="${notes}" format="markdown"
              placeholder="Write a note…"/>
  </rectangle>
</canvas>"""

STYLE = """
.paper { background: #f2f4f6; }
.title { font-size: 26px; color: #182834; }
button { font-size: 19px; background: #365667; color: white; }
button:hover { background: #437186; }
textarea { font-size: 18px; color: #192f3b; background: white; }
"""

INITIAL_TEXT = """# Field notes

Select a word and click B or I. Both **bold** and *italic* are editable.

Press Enter to start another line."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, help="Exit after this many frames.")
    args = parser.parse_args()
    window = direct.Window(title="Markdown notes", width=720, height=440)
    document = canvas.parse_xml(DOCUMENT, STYLE)
    ui = canvas.CanvasRenderer(document, window)
    model = canvas.PropertyBag(notes=INITIAL_TEXT, hideMarks=False)
    shown = 0
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            with direct.DrawScope(window) as frame:
                ui.update(frame, model)
                frame.render_pass(ui.render_pass)
                ui.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
