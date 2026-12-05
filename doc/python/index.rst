.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Hotfish Python API
==================

Start with the `Python tutorial`_ to see a window, a model, and a frame loop
working together. This reference describes the methods you can use to extend
those examples.

* Use `direct` to open a window or a compute device and work with GPU buffers,
  shaders, and render passes.
* Use `pyscene` to load and arrange models and `linalg` to place and rotate them.
* Use `canvas` to put text and controls over the resulting image.
* Use `tensor` to compile GPU calculations and `physics` to exchange tensor
  data with libraries that support DLPack.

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
.. _Python tutorial: ../tutorial/
.. _Advanced cloth: ../tutorial/#cloth
.. _Testing showcase: ../#showcase
.. _C++ reference: ../cpp/
