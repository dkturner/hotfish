# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate PEP 561 stubs from the extension staged by CMake."""

import ast
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import pybind11_stubgen


def signature(line):
    # The STL caster accepts Python sequences and returns concrete lists.
    args, arrow, result = line.partition(" -> ")
    args = args.replace("list[", "typing.Sequence[")
    # The filesystem caster accepts plain strings and text path objects.
    args = re.sub(r"\bos\.PathLike\b(?!\[)", "str | os.PathLike[str]", args)
    args = re.sub(r"shape: typing.Sequence(?=[,)])", "shape: typing.Sequence[int | str]", args)
    args = re.sub(r": (?!typing.Any)([\w.]+) = None\b", r": \1 | None = None", args)
    args = re.sub(r"(def __(?:eq|ne)__\(self, arg0: )\w+\)", r"\1object)", args)
    # DLPack capsules are opaque handles without a public Python type.
    args = args.replace(": capsule", ": object")
    if result == "capsule:":
        result = "object:"
    if args.strip().startswith("def pbr("):
        args = args.replace("modifiers: typing.Iterable =", "modifiers: typing.Iterable[typing.Callable[[PbrBuilder], None]] =")
    if args.strip().startswith("def sum_lights("):
        args = args.replace("body: typing.Callable,", "body: typing.Callable[[LightSample], ShaderValue | typing.Sequence[float]],")
    # An arbitrary object can also be a DataStream, which returns a byte count.
    if args.strip() == "def set_data(self, offset: int, data: typing.Any)":
        result = "int | None:"
    # This step always returns the deformable namedtuple, even though the
    # shared state-packing helper can construct several different records.
    if args.strip().startswith("def fabric_step("):
        result = "DeformableState:"
    return args + arrow + result


def normalize(text, module):
    # Preserve size metadata without making the generator an editor dependency.
    text = text.replace("import pybind11_stubgen.typing_ext\n", "")
    text = re.sub(r"pybind11_stubgen\.typing_ext\.FixedSize\((\d+)\)", r'"size=\1"', text)
    lines, records = [], []
    for line in text.splitlines():
        if line.startswith("from hotfish.physics import "):
            # The extension creates namedtuples with the public module name.
            # Importing them back from their re-export would be circular.
            name = line.split()[-1]
            fields = getattr(module, name)._fields
            records.append(f"class {name}(typing.NamedTuple):")
            records.extend(f"    {field}: typing.Any" for field in fields)
            continue
        if line.lstrip().startswith("def "):
            line = signature(line)
        lines.append(line.rstrip())
    return "\n".join(lines + records) + "\n"


def main():
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    if len(sys.argv) > 2:
        # Windows CPython does not search PATH for MinGW's runtime DLLs.
        os.add_dll_directory(sys.argv[2])
    from hotfish import _hotfish

    if Path(_hotfish.__file__).resolve().parent != root / "hotfish":
        raise RuntimeError(f"Expected staged extension, got {_hotfish.__file__}")
    modules = {"__init__": _hotfish}
    modules.update((name, value) for name, value in vars(_hotfish).items() if isinstance(value, ModuleType))
    # Stubgen uses ... for defaults whose repr contains a process address.
    options = ["--exit-code", "--ignore-unresolved-names", "^capsule$",
               "--ignore-invalid-expressions", r"^\[?<hotfish\._hotfish\.[\w.]+ object at 0x[0-9a-fA-F]+>\]?$"]
    for module in modules.values():
        for name, cls in vars(module).items():
            if isinstance(cls, type) and hasattr(cls, "__members__") and cls.__module__ == module.__name__:
                options.extend(["--enum-class-locations", f"^{name}$:{module.__name__}"])

    with TemporaryDirectory() as tmp:
        pybind11_stubgen.main([*options, "-o", tmp, _hotfish.__name__])
        dest = root / "hotfish" / "_hotfish"
        dest.mkdir(exist_ok=True)
        for name, module in modules.items():
            source = Path(tmp) / "hotfish" / "_hotfish" / f"{name}.pyi"
            text = normalize(source.read_text(encoding="utf-8"), module)
            ast.parse(text, filename=source.name)
            (dest / source.name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
