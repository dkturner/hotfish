# Physics measurements for 1.4.0rc1

Run `PYTHONPATH=build/python python tests/particle_benchmark.py` with
a matching Python interpreter. These Linux measurements used an RTX 4090
and CPython 3.14. Each value is the median of 15 blocking calls after four
warm-ups. Timings include submission and completion, exclude compilation
and state setup, and depend on the driver and host.

## Dense particle contacts

The test queries 4,096 particles against dynamic spheres, with
one nearby sphere per particle, applies a normal force and reduces forces
and moments. The second run also writes all seven contact fields to
separate GPU tensors. Bytes count the allocated output views only.
Inputs, temporary storage, allocator overhead and driver memory are excluded.

| Bodies | Loads only (ms) | Output bytes | Loads and pairs (ms) | Output bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.705 | 49,176 | 0.960 | 294,936 |
| 4 | 1.056 | 49,248 | 2.215 | 1,032,288 |
| 16 | 2.821 | 49,536 | 7.426 | 3,981,696 |

Exporting distance, gap, active mask, normal, point, velocity and arm
adds 60 bytes per particle–body pair per environment. Prefer consuming
the expressions directly and retaining only the loads. Even then, query
time grows with the number of bodies. Sparse candidate generation is a
useful next benchmark for scenes with many distant bodies.

## Swept impact

A sphere of radius 0.05 m travels 0.8 m through a 0.04 m slab in one
10 ms step. Discrete detection misses the slab and takes 508 µs.
Continuous detection catches it and takes 521 µs, about 3% more for
this scene. This comparison includes the extra work to solve the hit.
The binding tests check the impact fraction (0.4125), final height
(0.07 m), post-impact speed (zero) and the impulse against a stationary
wall. They compare the final pose and speed with 128 substeps for both
a box and a sampled distance field.
