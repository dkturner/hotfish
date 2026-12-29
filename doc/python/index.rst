.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Hotfish Python API
==================

Start with the `Python tutorial`_ to see a window, a model, and a frame loop
working together. This reference describes the methods you can use to extend
those examples. Browse the `sample downloads`_ for screenshots and runnable ZIPs.

* Use `direct` to open a window or a compute device and work with GPU buffers,
  shaders, and render passes.
* Use `pyscene` to load and arrange models and `linalg` to place and rotate them.
* Use `canvas` to put text and controls over the resulting image.
* Use `tensor` to compile GPU calculations and share tensors with libraries
  that support DLPack.
* Use `physics` to simulate rigid bodies, deformable shells, and solids together
  and feed their GPU state into rendering or tensor programs.

.. toctree::
   :maxdepth: 2

   direct
   pyscene
   canvas
   linalg
   tensor
   physics

`Hotfish homepage`_ | `Advanced cloth`_ | `Testing showcase`_ | `C++ reference`_

.. _Hotfish homepage: ../
.. _sample downloads: ../#samples
.. _Python tutorial: ../tutorial/
.. _Advanced cloth: ../tutorial/#cloth
.. _Testing showcase: ../#showcase
.. _C++ reference: ../cpp/
