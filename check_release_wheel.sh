#!/usr/bin/env bash
# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: check_release_wheel.sh [--cuda] [--adapter UUID] [--version VERSION]

Run the installed-wheel and PyTorch/TensorFlow physics gates on Linux.
The default runs use lavapipe. --cuda also runs the gates on NVIDIA hardware.
Use --adapter with --cuda to select a Vulkan device.
The version defaults to the release version in CMakeLists.txt and uses the
Python packaging module to read it. --version supplies it directly.

Install the candidate wheel and the relevant frameworks before running.
WHEEL_PYTHON selects the interpreter (default: python on PATH).
TORCH_PYTHON and TENSORFLOW_PYTHON can select separate environments.
SOFTWARE_VULKAN_ICD overrides the default lavapipe manifest.
CUDA_VULKAN_ICD can select a specific NVIDIA manifest for --cuda.
Windowed checks use the current X11 display or xvfb-run when DISPLAY is unset.
EOF
}

with_cuda=false
adapter=
version=
while (( $# )); do
    case "$1" in
        --cuda) with_cuda=true; shift ;;
        --adapter|--version)
            if (( $# < 2 )) || [[ "$2" == -* || -z "$2" ]]; then
                printf '%s requires a value\n' "$1" >&2
                exit 2
            fi
            if [[ "$1" == --adapter ]]; then
                adapter=$2
            else
                version=$2
            fi
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -n "$adapter" && "$with_cuda" == false ]]; then
    printf '%s\n' '--adapter requires --cuda' >&2
    exit 2
fi

repo_root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checks="$repo_root/tests/release_checks.py"
wheel_python=${WHEEL_PYTHON:-python}
torch_python=${TORCH_PYTHON:-$wheel_python}
tensorflow_python=${TENSORFLOW_PYTHON:-$wheel_python}
software_icd=${SOFTWARE_VULKAN_ICD:-/usr/share/vulkan/icd.d/lvp_icd.json}
if [[ ! -r "$software_icd" ]]; then
    printf 'Cannot read Vulkan manifest %s. Set SOFTWARE_VULKAN_ICD to its path.\n' "$software_icd" >&2
    exit 1
fi
if [[ -z "$version" ]]; then
    version=$("$wheel_python" -I -B "$checks" version)
fi

window_runner=()
if [[ -z "${DISPLAY:-}" ]]; then
    window_runner=(xvfb-run -a)
fi

sync_validation=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
case ",${VK_LAYER_ENABLES:-}," in
    *",$sync_validation,"*) ;;
    *) export VK_LAYER_ENABLES="${VK_LAYER_ENABLES:+$VK_LAYER_ENABLES,}$sync_validation" ;;
esac

run_gates() {
    "${window_runner[@]}" "$wheel_python" -I -B "$checks" wheel --version "$version" "$@"
    "$torch_python" -I -B "$checks" physics torch --version "$version" "$@"
    "$tensorflow_python" -I -B "$checks" physics tensorflow --version "$version" "$@"
}

printf 'Running Hotfish %s release gates with %s\n' "$version" "$software_icd"
(
    unset VK_ICD_FILENAMES
    export VK_DRIVER_FILES="$software_icd"
    run_gates
)

if [[ "$with_cuda" == true ]]; then
    printf 'Running Hotfish %s release gates with NVIDIA CUDA\n' "$version"
    cuda_args=(--cuda)
    if [[ -n "$adapter" ]]; then
        cuda_args+=(--adapter "$adapter")
    fi
    (
        unset VK_DRIVER_FILES VK_ICD_FILENAMES
        if [[ -n "${CUDA_VULKAN_ICD:-}" ]]; then
            export VK_DRIVER_FILES="$CUDA_VULKAN_ICD"
        fi
        run_gates "${cuda_args[@]}"
    )
fi
