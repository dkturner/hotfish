"""Retained, declarative 2D user interfaces."""

from .._hotfish.canvas import *


class PropertyBag(dict):
    """A live Canvas binding dictionary with named event handlers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._handlers = {}

    def set(self, name, value):
        self[name] = value
        return self

    def setEventHandler(self, name, handler):
        if not callable(handler):
            raise TypeError("Canvas event handlers must be callable")
        self._handlers[name] = handler
        return self

    def eventHandler(self, name):
        return self._handlers.get(name)
