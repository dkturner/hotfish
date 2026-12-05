# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Run with `python tests/tensor_interop.py {torch,tensorflow} [--cuda]`."""

import argparse
import gc
import struct
import weakref

from hotfish import direct, tensor


def run(framework, cuda):
    device = direct.Device(validation=True)
    state = tensor.Tensor(device, (4,), host_visible=not cuda, cuda_shared=cuda)
    temporary = tensor.Tensor(device, (4,))
    x = tensor.input("state", (4,))
    update = tensor.compile(device, [x], [x * 2])
    publish = tensor.compile(device, [x], [x + 1])
    sequence = tensor.Sequence()
    sequence.append(update, [state.view], [temporary.view])
    sequence.append(publish, [temporary.view], [state.view])

    state.view.buffer.set_data(0, struct.pack("=4f", 1, 2, 3, 4))
    with state.external_access() as shared:
        assert shared.__dlpack_device__()[0] == (2 if cuda else 1)
        if framework == "torch":
            import torch

            tensor_alias = torch.from_dlpack(shared)
            assert tensor_alias.tolist() == [1, 2, 3, 4]
            if cuda:
                with torch.cuda.stream(torch.cuda.Stream(device=tensor_alias.device)):
                    tensor_alias.add_(1)
            else:
                tensor_alias.add_(1)
        else:
            import tensorflow as tf

            tensor_alias = tf.experimental.dlpack.from_dlpack(shared.__dlpack__())
            assert tensor_alias.numpy().tolist() == [1, 2, 3, 4]

    sequence.run(device, repetitions=2)
    with state.external_access() as shared:
        if framework == "torch":
            second_alias = torch.from_dlpack(shared)
            assert second_alias.data_ptr() == tensor_alias.data_ptr()
            assert tensor_alias.tolist() == [11, 15, 19, 23]
            del second_alias
        else:
            # A GPU operation on the original tensor still reads the shared allocation.
            with tf.device(tensor_alias.device):
                assert (tensor_alias + 1).numpy().tolist() == [8, 12, 16, 20]
            # TensorFlow can cache a host copy on an eager tensor after a readback.
            second_alias = tf.experimental.dlpack.from_dlpack(shared.__dlpack__())
            assert second_alias.numpy().tolist() == [7, 11, 15, 19]
            del second_alias

    # The framework holds the storage even after the Hotfish references are gone.
    owner = weakref.ref(state)
    del state, shared, sequence
    gc.collect()
    assert owner() is not None
    del tensor_alias
    gc.collect()
    assert owner() is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=["torch", "tensorflow"])
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    run(args.framework, args.cuda)
    print(f"{args.framework} shared tensor test passed ({'CUDA' if args.cuda else 'CPU'})")
