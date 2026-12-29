# Contact and scene checks for 1.4.1

## Particle queries

These Linux measurements use the local Release wheel, CPython 3.14 and Mesa
lavapipe (llvmpipe, LLVM 22.1.2, 256 bits). The [1.4 measurements](physics-1.4.md)
used different hardware. The dense path here also batches homogeneous sphere
queries into a shared tensor expression.

Run the following commands from the repository root with that wheel installed.
Adjust the ICD path for the host.

```sh
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
python tests/particle_benchmark.py
LP_NUM_THREADS=4 python tests/particle_benchmark.py
```

The benchmark submits a precompiled sequence and waits for completion. Timings
are medians of 15 calls after four warmups. Each of 4,096 particles has one
nearby dynamic sphere. Radius is 0.01 m, threshold is 0.01 m and the measurement
uses current poses (zero sweep duration). Each active pair contributes a normal
force proportional to the remaining distance inside the threshold. Capacity
is per body. Candidate counts include entries that overflowed. Export writes
all seven contact fields, plus the particle indices and overflow flag on the
sparse path.

| Bodies | Query | Pairs exported | Candidates | Default ms | 4 threads ms | Output bytes | Temporary bytes |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Dense | No | 4,096 | 0.683 | 0.515 | 49,176 | 591,396 |
| 4 | Dense | No | 16,384 | 0.775 | 0.637 | 49,248 | 2,365,440 |
| 4 | Sparse 1,024 | No | 4,096 | 0.963 | 0.621 | 49,248 | 2,973,412 |
| 16 | Dense | No | 65,536 | 1.373 | 1.966 | 49,536 | 9,461,760 |
| 16 | Sparse 256 | No | 4,096 | 1.020 | 0.678 | 49,536 | 10,068,868 |
| 16 | Sparse 128, overflow | No | 4,096 | 2.311 | 2.651 | 49,536 | 9,765,764 |
| 16 | Dense | Yes | 65,536 | 3.368 | 4.980 | 3,981,696 | 23,355,392 |
| 16 | Sparse 256 | Yes | 4,096 | 2.099 | 1.254 | 311,684 | 10,937,220 |

Temporary bytes are the peak reserved writable dispatch buffers from
`Sequence.writable_bytes`, minus the output views. These allocations coexist
for the sequence lifetime. They include packed state, candidate storage,
reduction scratch and the conditional dense program. Read-only inputs, driver
allocations, indirect control commands and the reverse tape are excluded.
Reserving the fallback makes the sparse loads-only case slightly larger.
It also adds dispatch overhead. For a few bodies or a bounding sphere that
encloses the entire fluid, start with the dense query.

The broad phase tests every particle against each body's bounding sphere.
Only the narrow phase and the user force law operate on compact rows.
`test_sparse_particle_loads` compares dense and compact particle forces, rigid
forces and torques, plus gradients with respect to particle positions,
velocities and body origins. It exercises both padding and forced overflow.
The reverse pass reuses the exact forward indices through checkpoint replay.

## Bowl

[Download the bowl sample](../doc/tutorial/hotfish-sph-bowl.zip).
Use `python sph_bowl.py --duck` for the dense case or
`python sph_bowl.py --balls 16` to vary the number of floating bodies.
The latter splits the dense glass query from compact ball queries. Sixteen spheres and 3,461
particles advance at eight substeps per 60 Hz frame. Reproduce the image
with `python sph_bowl.py --balls 16 --headless --frames 32 --output bowl.ppm`.

![Sixteen floating balls in the glass bowl](../doc/tutorial/assets/sph-balls.webp)

On a GeForce RTX 4090 with the Linux Release wheel, the 16-ball demo went
from 49.1 to 9.9 ms per frame. Run `python tests/bowl_benchmark.py` with
the NVIDIA Vulkan driver selected. The benchmark warms up for 45 frames and
times the next 135 with at most two frames in flight. It includes physics,
volume reconstruction, caustics and the interactive camera shader at
1080 × 720. The offscreen target excludes desktop presentation and VSync.

Particle projection against the glass still runs first. Each sphere then
uses one workgroup to count approaching particles, sum normal impulses
and apply the shared mass correction. Dispatch order preserves successive
impacts. The regression test compares positions, velocities and rigid loads
with `resolve_particles`. In the rigid model the glass comes last so each
ball's lane handles its own glass collision. The renderer shades only the
nearest sphere on each ray segment.

## Jelly cube and background loading

The release checks extract the [jelly cube](../doc/tutorial/hotfish-jelly-cube.zip)
and [background loading](../doc/tutorial/hotfish-background-loading.zip)
ZIPs into separate folders. Run them with the wheel installed. The second
command requires a second queue in the graphics queue family.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json python -I tests/release_checks.py samples
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json python -I tests/release_checks.py samples --require-separate-queue
```

The jelly test follows 48 tetrahedra through the first half second of the
toss. At each of 30 frame boundaries it checks finite positions and positive
volume ratios. The closest approach to each of the floor and the nearest
wall must be within 3 mm of contact, including any penetration. At least one
element must compress by 5%. Both drivers recorded a minimum volume ratio of
0.391, 0.261 mm of wall penetration and no measured floor penetration.

The loading test uses four workers to prepare 24 textured models and draws
at 320 × 240. Both drivers submitted 72 uploads. These are single Linux
CPython 3.14 wheel runs with Vulkan synchronization validation enabled.

| Device | Upload queue | Frames | p50 ms | p95 ms | p99 ms | Submitted MiB/s | Max sampled staging MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mesa lavapipe | Shared | 76 | 1.79 | 81.72 | 82.14 | 72.3 | 29.3 |
| GeForce RTX 4090 | Separate | 6,865 | 0.50 | 0.73 | 1.06 | 36.5 | 29.3 |

Frame intervals include Python scheduling, attaching models and submitting
draws. Staging capacity is sampled once per frame and can miss short peaks.
The two devices differ in more than their queue configuration. The test
checks completion and upload counters without imposing a timing threshold.

## Swept contacts

For a source probe with initial world arm r, write its target-local path
relative to the target mass centre as Rb(t)ᵀ (d(t) + Ra(t) r), with d the
linear separation of the two mass centres over a normalized substep. Let a
and b be the two angular displacements in radians. A vertex uses r = 0.
The product rule bounds the second derivative magnitude by

```text
M = b² max(|d(0)|, |d(1)|) + 2 b |d(1) - d(0)| + (a + b)² |r|
```

The maximum chord error is M / (8 n²) for n equal intervals. The solver
selects n for a 0.1 mm target, capped at 256. This bounds geometric
interpolation error. Grazing hits, an insufficiently padded distance grid,
unresolved features between rigid probes and the subdivision cap can still
require shorter substeps. The solver resolves the manifold at the predicted
pose. It does not split the time integration at impact. The tests compare
a full-turn rotating slab with two simultaneous contacts and fast shell
vertices against a thin wall with 128-step references.

## Desktop and rendering checks

The lifetime test submits frames across resize, minimize, restore and close
requests. It checks that drawing resumes with a changed framebuffer extent.
The compositor decides whether to honor window state requests, especially
on Wayland. Run `python tests/window_input.py` on each native desktop for
selection, reorder, deletion, drag cancellation, a click and a second drop.
Linux can automate the sequence on an isolated X11 server with `--xvfb`.

Linux X11 and Wayland passed the lifetime and Canvas render checks.
The full drag and editing sequence ran on X11. Wayland drag behavior,
Windows, macOS and hardware Vulkan still need native verification.
The offscreen tests sample a 5 × 3 sRGB image down to 1 × 1 and render an
animated glTF camera parent, both lens types and an overridden view.
