# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate pybind11 docstrings for the C++ symbols selected by HF_DOC."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ANNOTATION = re.compile(r'\bHF_DOC\(\s*([\w:]+)\s*(?:,\s*"([^"]*)")?\s*\)')
PROSE = {"para", "ref", "bold", "emphasis", "computeroutput", "ulink",
         "linebreak", "itemizedlist", "orderedlist", "listitem", "simplesect",
         "programlisting", "table", "entry"}


def prose(element):
    """Extract prose and keep paragraph breaks, lists and inline code.

    pybind11 supplies the Python signature. Doxygen parameter and return
    sections can describe C++ arguments and return types hidden by wrappers.
    """
    tag = element.tag
    if tag == "simplesect" and element.get("kind") not in {"note", "warning"}:
        return ""
    if tag == "programlisting":
        listing = "\n".join(code(line) for line in element.findall("codeline"))
        return "\n\n```\n" + listing + "\n```\n\n"
    if tag == "table":
        rows = (" | ".join(prose(cell).strip() for cell in row.findall("entry"))
                for row in element.findall("row"))
        return "\n\n" + "\n".join(rows) + "\n\n"
    parts = [normalize_space(element.text)]
    for child in element:
        if child.tag in PROSE:
            parts.append(prose(child))
        parts.append(normalize_space(child.tail))
    result = "".join(parts)
    if tag == "para":
        return result.strip() + "\n\n" if result.strip() else ""
    if tag == "itemizedlist":
        return "\n\n" + "\n".join(f"- {item.strip()}" for item in parts if item.strip()) + "\n\n"
    if tag == "orderedlist":
        items = (item.strip() for item in parts if item.strip())
        return "\n\n" + "\n".join(f"{number}. {item}" for number, item in enumerate(items, 1)) + "\n\n"
    if tag == "linebreak":
        return "\n"
    if tag == "computeroutput":
        return "`" + result + "`"
    if tag == "simplesect":
        return "\n\n" + element.get("kind").capitalize() + ": " + result
    return result


def normalize_space(text):
    return re.sub(r"\s+", " ", text or "")


def code(element):
    if element.tag == "sp":
        return " "
    return (element.text or "") + "".join(code(child) + (child.tail or "") for child in element)


def description(element):
    paragraphs = (prose(item).strip() for item in
                  (element.find(name) for name in ("briefdescription", "detaileddescription"))
                  if item is not None)
    text = "\n\n".join(dict.fromkeys(part for part in paragraphs if part))
    return re.sub(r"[ \t]*\n(?:[ \t]*\n)+[ \t]?(?![ \t])", "\n\n", text)


def signature(types):
    return re.sub(r"\s*([(),<>&*])\s*", r"\1", " ".join(types.split()))


def read_symbols(xml_dir):
    symbols = defaultdict(set)
    for entry in ET.parse(xml_dir / "index.xml").findall("compound"):
        kind = entry.get("kind")
        if kind not in {"class", "struct", "file", "namespace"}:
            continue
        compound = ET.parse(xml_dir / (entry.get("refid") + ".xml")).find("compounddef")
        name = compound.findtext("compoundname")
        if kind in {"class", "struct"}:
            symbols[name].add(("", description(compound)))
        for member in compound.findall("sectiondef/memberdef"):
            if member.get("prot") != "public":
                continue
            member_name = member.findtext("name")
            qualified = member.findtext("qualifiedname")
            if qualified is None:
                qualified = member_name if kind == "file" else f"{name}::{member_name}"
            args = ""
            if member.get("kind") == "function":
                parameters = ("".join(param.itertext()) for param in member.findall("param/type"))
                args = signature("(" + ", ".join(parameters) + ")")
            symbols[qualified].add((args, description(member)))
            for value in member.findall("enumvalue"):
                symbols[f"{qualified}::{value.findtext('name')}"].add(("", description(value)))
    return symbols


def collect_docs(sources, symbols):
    docs = {}
    errors = []
    for source in sources:
        content = source.read_text(encoding="utf-8")
        for annotation in ANNOTATION.finditer(content):
            name = annotation[1]
            selector = annotation[2] or ""
            key = (name, selector)
            if key in docs:
                continue
            candidates = symbols.get(name, set())
            matches = {doc for args, doc in candidates if not selector or args == signature(selector)}
            if len(matches) == 1 and "" not in matches:
                docs[key] = matches.pop()
                continue
            available = ", ".join(sorted(f"{args or '(non-function)'}" +
                                         ("" if doc else " [undocumented]")
                                         for args, doc in candidates))
            number = content.count("\n", 0, annotation.start()) + 1
            errors.append(f"{source}:{number}: no unique documented match for {name}{selector}"
                          f" (found: {available or 'none'})")
    if errors:
        raise SystemExit("\n".join(errors))
    return docs


def generate_header(docs):
    lines = [
        "// Copyright (c) 2026 David Turner",
        "// SPDX-License-Identifier: Apache-2.0",
        "",
        "// Generated by generate_docstrings.py. Edit the Doxygen comments to change these texts.",
        "#pragma once",
        "",
        "#include <string_view>",
        "",
        "namespace hotfish::python::docstrings {",
        "",
        "struct Entry {",
        "    std::string_view name;",
        "    std::string_view signature;",
        "    const char* text;",
        "};",
        "",
        "inline constexpr Entry entries[] = {",
    ]
    for (name, args), doc in sorted(docs.items()):
        lines.append(f"    {{{json.dumps(name)}, {json.dumps(args)},")
        lines.append(f"     {json.dumps(doc, ensure_ascii=False)}}},")
    lines.extend([
        "};",
        "",
        "constexpr const char* find(std::string_view name, std::string_view signature = {}) {",
        "    for (const auto& entry : entries)",
        "        if (entry.name == name && entry.signature == signature)",
        "            return entry.text;",
        "    return nullptr;",
        "}",
        "",
        "} // namespace hotfish::python::docstrings",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    header = generate_header(collect_docs(args.sources, read_symbols(args.xml_dir)))
    args.output.write_text(header, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
