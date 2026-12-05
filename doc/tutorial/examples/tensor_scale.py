# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from array import array

from hotfish import direct, tensor


def main():
    device = direct.Device()
    values = array("f", [1, 2, 3, 4, 5, 6])
    shape = (2, 3)
    source = tensor.Tensor(device, shape)
    source.view.buffer.set_data(0, values)
    result = tensor.Tensor(device, shape, host_visible=True)

    x = tensor.input("values", shape)
    gain = tensor.parameter("gain")
    scale = tensor.compile(device, inputs=[x, gain], outputs=[x * gain])
    scale.run(device, inputs=[source.view, 1.5], outputs=[result.view])

    print(memoryview(result.view.buffer.get_data()).cast("f").tolist())


if __name__ == "__main__":
    main()
