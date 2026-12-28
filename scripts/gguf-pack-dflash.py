#!/usr/bin/env python3
"""Bundle a single-file Glimmer target and a DFlash2 GGUF without requantizing."""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
import gguf

SIZE = "llama.cpp.dflash2.size"
TEMPLATE = "tokenizer.chat_template"
CHUNK = 8 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(target, draft):
    for model, arch in ((target, "muse-glimmer"), (draft, "dflash")):
        require(model.fields["general.architecture"].contents() == arch, f"Expected {arch}")
        require(model.fields["GGUF.version"].contents() == 3, "Expected GGUF v3")
        require(SIZE not in model.fields and "split.count" not in model.fields, "Use unsplit, unbundled inputs")
        require(model.tensors and model.alignment == 32, "Expected tensors with normal 32-byte alignment")
        last = model.tensors[-1]
        end = last.data_offset + last.n_bytes
        require(end <= len(model.data) <= (end + 31) // 32 * 32, "Unexpected bytes after the model")
    require(target.endianess == draft.endianess, "Mismatched endianness")
    require(
        target.fields["muse-glimmer.embedding_length"].contents()
        == draft.fields["dflash.embedding_length"].contents(),
        "Mismatched hidden sizes",
    )
    layers = draft.fields["dflash.target_layers"].contents()
    require(
        layers and min(layers) >= 0 and max(layers) < target.fields["muse-glimmer.block_count"].contents(),
        "Invalid target layers",
    )
    for name in ("tokens", "merges", "token_type", "bos_token_id", "eos_token_id", "eot_token_id"):
        key = "tokenizer.ggml." + name
        require(target.fields[key].contents() == draft.fields[key].contents(), f"Mismatched {key}")
    names = {t.name for t in draft.tensors}
    require(
        {"selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"} <= names
        and "markov_w1.weight" not in names,
        "Expected a DFlash2 selector",
    )


def write(path, target, draft_path, template):
    writer = gguf.GGUFWriter(path, arch="muse-glimmer", endianess=target.endianess)
    try:
        for key, field in target.fields.items():
            if key.startswith("GGUF.") or key == "general.architecture":
                continue
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            value = template if key == TEMPLATE and template is not None else field.contents()
            writer.add_key_value(key, value, field.types[0], sub_type=subtype)
        writer.add_uint64(SIZE, draft_path.stat().st_size)
        for t in target.tensors:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for t in target.tensors:
            writer.write_tensor_data(t.data, tensor_endianess=target.endianess)
    finally:
        writer.close()

    with path.open("ab") as out, draft_path.open("rb") as src:
        require(out.tell() % 32 == 0, "Unaligned draft header")
        shutil.copyfileobj(src, out, CHUNK)
        out.flush()
        os.fsync(out.fileno())


def verify(path, target, draft_path, template):
    bundle = gguf.GGUFReader(path)
    size = draft_path.stat().st_size
    require(bundle.fields[SIZE].contents() == size, "Wrong draft size")
    require(set(bundle.fields) == set(target.fields) | {SIZE}, "Changed target keys")
    for key, field in target.fields.items():
        if key == "GGUF.kv_count":
            continue
        expected = template if key == TEMPLATE and template is not None else field.contents()
        require(bundle.fields[key].contents() == expected, f"Changed metadata for {key}")
    require(len(target.tensors) == len(bundle.tensors), "Changed tensor count")
    for t, u in zip(target.tensors, bundle.tensors):
        require(
            t.name == u.name
            and t.tensor_type == u.tensor_type
            and t.shape.tolist() == u.shape.tolist()
            and t.data_offset - target.data_offset == u.data_offset - bundle.data_offset,
            f"Changed tensor {t.name}",
        )
    last = bundle.tensors[-1]
    offset = (last.data_offset + last.n_bytes + 31) // 32 * 32
    require(len(bundle.data) == offset + size, "Invalid draft offset or trailing bytes")
    # Compare every target byte, including inter-tensor padding, in bounded chunks.
    for start in range(0, len(target.data) - target.data_offset, CHUNK):
        a = target.data[target.data_offset + start : target.data_offset + start + CHUNK]
        b = bundle.data[bundle.data_offset + start : bundle.data_offset + start + len(a)]
        require(a.tobytes() == b.tobytes(), f"Target data differs at block {start}")
    with draft_path.open("rb") as src, path.open("rb") as out:
        out.seek(offset)
        while chunk := src.read(CHUNK):
            require(out.read(len(chunk)) == chunk, "Draft bytes differ")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    print(f"Verified {len(target.tensors)} target tensors and {size} draft bytes at {offset}")
    print(f"SHA256 {digest.hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chat-template", type=Path, help="Override the target's embedded template")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.verify_only:
        parser.error("Output already exists")
    target = gguf.GGUFReader(args.target)
    draft = gguf.GGUFReader(args.draft)
    validate(target, draft)
    template = args.chat_template.read_text(encoding="utf-8") if args.chat_template else None
    if args.verify_only:
        verify(args.output, target, args.draft, template)
        return
    # Publish only a fully verified file. A competing writer cannot be overwritten.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "bundle.gguf"
        write(path, target, args.draft, template)
        verify(path, target, args.draft, template)
        os.link(path, args.output)


if __name__ == "__main__":
    main()
