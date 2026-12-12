# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Local webcam frames for tensor programs."""

from operator import index

from .. import tensor


class Webcam:
    """Capture a local camera as top-down float32 RGB tensors in [0, 1].

    The camera opens at construction. Use a context manager or call close().
    OpenCV is required only when opening a webcam.
    """

    def __init__(self, resources, device_index=0, *, width=320, height=240, cuda_shared=False):
        device_index, width, height = index(device_index), index(width), index(height)
        if device_index < 0 or width < 1 or height < 1:
            raise ValueError("webcam index must be nonnegative and dimensions must be positive")
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("webcam capture requires OpenCV. Install it with python -m pip install opencv-python") from error
        capture = cv2.VideoCapture(device_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"could not open webcam {device_index}")
        self._cv2 = cv2
        self._capture = capture
        self._resources = resources
        self._size = (width, height)
        self._cuda_shared = cuda_shared

    def read(self):
        """Return a new tensor for the next frame. The tensor owns its uploaded pixels."""
        if self._capture is None:
            raise RuntimeError("webcam is closed")
        ok, bgr = self._capture.read()
        if not ok or bgr is None or not bgr.size:
            raise RuntimeError("could not read a frame from the webcam")
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype.name != "uint8":
            raise RuntimeError("the webcam did not return an 8-bit BGR frame")
        width, height = self._size
        if bgr.shape[:2] != (height, width):
            bgr = self._cv2.resize(bgr, self._size, interpolation=self._cv2.INTER_LINEAR)
        rgb = bgr[..., ::-1].astype("float32") / 255
        image = tensor.Tensor(self._resources, (height, width, 3),
                              host_visible=not self._cuda_shared, cuda_shared=self._cuda_shared)
        image.view.buffer.set_data(0, rgb.tobytes())
        return image

    def close(self):
        """Release the camera. Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
