# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Retained, declarative 2D user interfaces."""

from .._hotfish.canvas import *


class PropertyBag(dict):
    """A live Canvas binding dictionary with named event handlers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._handlers = {}

    def set(self, name, value):
        """Store a value under a binding name and return this bag."""
        self[name] = value
        return self

    def set_event_handler(self, name, handler):
        """Register a callable for a named Canvas event and return this bag."""
        if not callable(handler):
            raise TypeError("Canvas event handlers must be callable")
        self._handlers[name] = handler
        return self

    def event_handler(self, name):
        """Return the registered callable for name, or None when absent."""
        return self._handlers.get(name)
