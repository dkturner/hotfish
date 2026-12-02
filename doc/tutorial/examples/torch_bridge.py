import torch

from hotfish import direct, tensor


def upload(resources, value):
    packed = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    target = tensor.Tensor(resources, packed.shape)
    target.view.buffer.setData(0, packed.numpy())
    return target


def main():
    device = direct.Device()
    values = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32, device="cpu")
    source = upload(device, values)
    result = tensor.Tensor(device, values.shape, hostVisible=True)

    x = tensor.input("values", values.shape)
    gain = tensor.parameter("gain")
    scale = tensor.compile(device, inputs=[x, gain], outputs=[x * gain])
    scale.run(device, inputs=[source.view, 1.5], outputs=[result.view])

    raw = bytearray(result.view.buffer.getData())
    actual = torch.frombuffer(raw, dtype=torch.float32).reshape(values.shape)
    torch.testing.assert_close(actual, 1.5 * values)
    print(actual)


if __name__ == "__main__":
    main()
