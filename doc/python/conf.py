# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

import re
from textwrap import indent

project = "Hotfish Python API"
extensions = ["sphinx.ext.autodoc"]
autodoc_default_options = {"members": True, "imported-members": True}
default_role = "literal"
html_theme = "alabaster"


def format_code_blocks(app, what, name, obj, options, lines):
    # Doxygen emits Markdown fences in the binding docstrings.
    text = re.sub(
        r"^```[ \t]*\n(.*?)\n```[ \t]*$",
        lambda match: ".. code-block:: text\n\n" + indent(match[1], "   "),
        "\n".join(lines),
        flags=re.MULTILINE | re.DOTALL,
    )
    lines[:] = text.split("\n")


def setup(app):
    app.connect("autodoc-process-docstring", format_code_blocks)
