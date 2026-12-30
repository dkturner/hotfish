# Evaluating minih264 for Hotfish recording

**Evaluation of the unmodified upstream header.** Hotfish now ships
[the pinned local copy](../../extern/minih264/minih264e.h) with the chroma
and timing fixes described below. See the
[recording API](../../doc/python/direct.rst) and [tests](../../tests/video.py).

Encoding a moving 1080p scene took 3.38 ms per frame with four threads on
an i9-12900. The evaluation found undefined pointer arithmetic in chroma
prediction and inaccurate H.264 level signalling for 60 fps.

The standalone benchmark builds independently of Hotfish and its wheels.
It writes an Annex B H.264 elementary stream in process. The production
recorder adds frame capture, colour conversion, timing and MP4 muxing.

## Vendored sources

Both headers live under `extern/`. The build uses the local files offline.
The hashes below cover the original upstream bytes before whitespace
normalization and Hotfish patches.

| Source | SHA-256 |
|---|---|
| [minih264e.h](https://github.com/lieff/minih264/blob/5d2b0058143ae225a7eb9664bba1f7324ab4a098/minih264e.h) | `2e1741fd7eebd067d44410d089f7616f7283766fe79304d202a6ee94a4f7d365` |
| [minimp4.h](https://github.com/lieff/minimp4/blob/8396b5b8128284fe1c6068a2028e3e42005aa03b/minimp4.h) | `9f20cf823a3b4f772e08ddc7ec8407315c44387e4924bd8f02e9bc6e6bea463f` |

Keep the null-neighbour guards in the scalar, NEON and SSE2 predictors.
The private creation parameters add frame rate, fixed timing and target
bitrate. The SPS writer checks macroblocks per second, dimensions and
bitrate through level 5.2 and writes timing and limited-range BT.709 VUI.
The MP4 muxer uses the encoder's own SPS and PPS for its AVC configuration.

## Measurements

Linux x86-64, Intel Core i9-12900, GCC 15.2 Release, SSE2. The source was
the [spline curtain](../../samples/spline_cloth.py) rendered offscreen on
Mesa llvmpipe with the camera either stationary or orbiting the cloth.
The floor pattern and shadow move across the image during the orbit.
All clips use 60 frames per second unless indicated. Speed 5 is the
balanced preset. QP 24 fixes quantization, so file size varies with motion.

| Scene | Threads | Setting | Mean ms | p95 ms | Mbit/s | Luma PSNR dB |
|---|---:|---|---:|---:|---:|---:|
| 720p fixed | 4 | QP 24 | 0.87 | 1.19 | 3.44 | 45.02 |
| 1080p fixed | 4 | QP 24 | 1.86 | 2.32 | 5.32 | 45.74 |
| 1080p orbit | 1 | QP 24 | 7.70 | 7.94 | 32.16 | 44.53 |
| 1080p orbit | 4 | QP 24 | 3.38 | 3.77 | 32.27 | 44.52 |
| 1080p orbit | 4 | 12 Mbit/s target | 2.78 | 3.57 | 12.15 | 38.33 |
| 2160p orbit | 1 | QP 24 | 29.53 | 30.15 | 80.78 | 46.25 |
| 2160p orbit | 4 | QP 24 | 11.10 | 11.56 | 80.60 | 46.23 |
| 2160p orbit | 4 | 24 Mbit/s target | 8.92 | 9.19 | 23.37 | 38.33 |

[All 28 cases](results.csv) report the median of three runs for each
timing statistic. Each run times every `H264E_encode` call, including keyframes,
worker synchronization and the first frame. It excludes rendering, readback,
conversion, allocation, input and output. These short clips give an estimate
of encoder cost alone. In particular, 4K60 leaves little of the 16.67 ms
frame budget for other work. A recorder should use a bounded queue and
measure sustained throughput while the simulation is running.

* At 1080p on the orbit, the fastest preset reduced four-thread time to
  2.33 ms at QP 24, increased bitrate to 35.27 Mbit/s and reduced luma
  PSNR to 43.47 dB. Start with the balanced preset.
* A separate 1080p30 encode of every other orbit frame at 12 Mbit/s
  produced 3,027,771 bytes over two seconds, 12.11 Mbit/s and 41.69 dB.
  All 60 frames decoded. This is a useful first target for MP4 playback tests.
* Persistent plus scratch memory at 1080p was 10.89 MiB with one thread
  and 29.42 MiB with four. At 4K the four-thread encoder required 116.14 MiB.
  These figures exclude the input planes, frame queue and thread stacks.
* The GCC codec object contained about 75 KiB of text and read-only data
  per GNU `size`. The executable linked only system and C++ runtime libraries.
  Actual wheel size changes have not been measured.

## Compatibility and correctness

1. **Decoded output.** Independent offline decoding of the 28 saved streams
   returned all 2,580 frames. The decoder reported Constrained Baseline,
   YUV420P and correct cropped dimensions, including 1366×768 and 1920×1080.
   The clips use aligned plane starts, padded row strides, replicated edge
   pixels and `const_input_flag=1`. Reject or pad odd dimensions explicitly.
   Clang 21.1 and GCC produced identical bytes on the four-thread 1080p
   orbit at QP 24. Upstream's SPS test also passed.
2. **Frame rate and level.** The upstream
   [sequence header writer](https://github.com/lieff/minih264/blob/5d2b0058143ae225a7eb9664bba1f7324ab4a098/minih264e.h#L8850-L8928)
   chooses a level using frame size, buffer size and reference storage.
   It receives no frame rate and writes no VUI timing or colour description.
   In the QP 24 samples it signalled levels 3.1, 4.0 and 5.1 for 720p,
   1080p and 2160p. At 60 fps those dimensions need at least 3.2, 4.2
   and 5.2 respectively for macroblock throughput. For example, 120 × 68 × 60
   gives 489,600 macroblocks/s against 245,760 at level 4.0. See
   [ITU-T H.264, Annex A, Table A-1](https://www.itu.int/rec/T-REC-H.264/en).
   Before release, select a conforming level including bitrate limits,
   keep the SPS and MP4 codec configuration consistent, and set timestamps
   and colour metadata in the muxer. Successful software decoding alone
   cannot establish hardware player compatibility.
3. **Chroma prediction.** On the first six frames of each of the four
   dimensions, Clang UBSan reported nonzero offsets applied to null
   neighbour pointers at [line 10600](https://github.com/lieff/minih264/blob/5d2b0058143ae225a7eb9664bba1f7324ab4a098/minih264e.h#L10600).
   Upstream treats low addresses as missing neighbours. The optional
   `GUARD_CHROMA_EDGES` experiment preserves null pointers through the
   offsets and uses null checks. AddressSanitizer and UBSan were clean on
   the same short cases with that change. The guarded GCC build matched
   every original output byte for byte across all 28 cases. Prefer a
   reviewed upstream fix before vendoring.
4. **Distribution.** The [pinned source](https://github.com/lieff/minih264/tree/5d2b0058143ae225a7eb9664bba1f7324ab4a098)
   is CC0-1.0 and upstream describes it as experimental.
   [CC0 section 4(a)](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en)
   excludes patent rights. Review H.264 distribution separately.
   Test Windows/MSVC and macOS/Apple Silicon, including NEON, before
   claiming cross-platform coverage. Neither was available here.

## Reproduce

Use a separate checkout of the exact header so the benchmark and Hotfish
builds remain independent. From the Hotfish root with a built Python
extension, NumPy and a Vulkan graphics device available, run the following.

```sh
work=$(mktemp -d)
git -c core.autocrlf=false clone https://github.com/lieff/minih264.git "$work/upstream"
git -C "$work/upstream" checkout --detach 5d2b0058143ae225a7eb9664bba1f7324ab4a098
cmake -S devnotes/minih264 -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DMINIH264_DIR="$work/upstream"
cmake --build "$work/build" --config Release
export PYTHONPATH="$PWD/build/python:${PYTHONPATH:-}"
python devnotes/minih264/frames.py "$work/orbit.yuv" 1920 1080 --orbit
"$work/build/encode" "$work/orbit.yuv" "$work/orbit.h264" 1920 1080 60 4 5 24
```

Arguments after the two paths are width, height, fps, total threads (1–4),
speed (0–10), then QP (10–51) or a bitrate in kbit/s such as `12000k`.
The encoder uses a one-second GOP. The rate-controlled cases use a
two-second VBV buffer and QP range 10–50. The fps argument sets the GOP,
byte budget and measurement timebase. Raw playback requires an explicit fps.

For the CSV, use 120 frames for `cloth`, `orbit` and `small`, 12 for `edge`
and 60 for `uhd`. Pass `--orbit` only for `orbit` and `uhd`. The frame
generator converts linear RGB to sRGB and writes limited-range BT.601 I420
with 2×2 chroma averaging. Use the same input files for each configuration.

To verify the results, decode each saved stream to raw 8-bit planar I420
with a decoder of your choice, preserving all frames without resampling.
I used the system FFmpeg 8.0.1 decoder and ffprobe solely for offline checks.
The benchmark never launches or links them.

```sh
python devnotes/minih264/compare.py "$work/orbit.yuv" "$work/decoded.yuv" 1920 1080
```

PSNR uses a peak of 255 and mean squared error across all samples per
channel group. `worst_y_db` uses the lowest per-frame luma PSNR.
These metrics exclude loss during RGB conversion and chroma subsampling.

For the guarded comparison, configure a second build with
`-DGUARD_CHROMA_EDGES=ON`. Only a generated copy in the build directory
changes. For the sanitizer pass, use Clang Debug with
`-O1 -fsanitize=address,undefined -fno-omit-frame-pointer` in both
`CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS` and encode six frames with four
threads, speed 5 and QP 24.
