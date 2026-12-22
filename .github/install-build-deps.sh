#!/usr/bin/env bash
# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Use the Ubuntu runner's signed package sources.
apt_sources=(
  -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/ubuntu.sources
  -o Dir::Etc::sourceparts=-
)
sudo apt-get "${apt_sources[@]}" update --error-on=any
sudo apt-get "${apt_sources[@]}" install --no-install-recommends -y \
  cmake ninja-build g++ glslang-dev glslc spirv-tools libvulkan-dev libexpat1-dev \
  libwayland-dev libxkbcommon-dev libxcb1-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev nlohmann-json3-dev "$@"
