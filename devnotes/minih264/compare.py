# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Measure coding loss between two raw I420 files, excluding RGB conversion."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("decoded", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    args = parser.parse_args()
    if min(args.width, args.height) < 2 or (args.width | args.height) & 1:
        parser.error("expected positive, even frame dimensions")
    pixels = args.width * args.height
    frame_bytes = pixels * 3 // 2
    size = args.reference.stat().st_size
    if not size or size % frame_bytes or size != args.decoded.stat().st_size:
        parser.error("expected matching numbers of complete frames")

    def psnr(mse):
        return 10*np.log10(255**2/mse) if mse else float("inf")

    errors = []
    with args.reference.open("rb") as ref, args.decoded.open("rb") as out:
        for _ in range(size // frame_bytes):
            delta = np.frombuffer(ref.read(frame_bytes), np.uint8).astype(np.float32)
            delta -= np.frombuffer(out.read(frame_bytes), np.uint8)
            delta *= delta
            errors.append((delta[:pixels].mean(dtype=np.float64), delta[pixels:].mean(dtype=np.float64)))
    luma, chroma = np.asarray(errors).T
    print(f"frames={len(errors)} Y={psnr(luma.mean()):.2f} worst_Y={psnr(luma.max()):.2f} "
          f"worst_frame={luma.argmax()} UV={psnr(chroma.mean()):.2f} dB")


if __name__ == "__main__":
    main()
