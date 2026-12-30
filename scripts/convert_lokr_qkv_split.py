#!/usr/bin/env python3
"""Re-export a fused-QKV LoKr adapter as split q/k/v LoKr modules.

USER-RUN (needs numpy). Not run in CI.

ai-toolkit (and any BFL-spelling exporter) packs a FLUX.2/Krea double block's
QKV into one `double_blocks.N.{img,txt}_attn.qkv` LoKr: `lokr_w1` [4,4] over
`lokr_w2` [3072,1024], whose delta is kron(w1, w2) = [12288, 4096]. mlx-serve
keeps FLUX.2's q/k/v split, and a LoKr whose canonical target is a fused
source is refused by name (`error.LokrFusedSource`: "export it on split
q/k/v"). The vLLM trick for a fused LoRA — replicate the shared down, split
the up — does NOT transfer: the fused delta's row blocks (3072) do not divide
the q/k/v chunk (4096), so no single Kronecker product equals a chunk. But a
chunk IS exactly a factor-1 LoKr: `lokr_w1` [[1.0]] over `lokr_w2` = the
chunk [4096,4096]. The loader's kronApply with q=p=1 reduces the delta to w2
verbatim, both factors whole keep the scale at 1.0, and the split target
names canonicalize to `.none`, so nothing is refused. Every other module
(proj, mlp, single-block linear1/2) is already 1:1 and copies verbatim.

Usage:
    python3 scripts/convert_lokr_qkv_split.py <in.safetensors> <out.safetensors>
    python3 scripts/convert_lokr_qkv_split.py --self-test   # no input file needed
"""
import json
import struct
import sys

import numpy as np

PFX = "diffusion_model."
ROLES = (".lokr_w1", ".lokr_w2", ".alpha")


def stem_of(name: str) -> str:
    for sfx in ROLES:
        if name.endswith(sfx):
            return name[: -len(sfx)]
    return name


def fused_stems(n_double: int) -> dict[str, tuple[str, list[str]]]:
    """BFL fused qkv module stem -> (canonical stem, the three target names)."""
    out = {}
    for i in range(n_double):
        out[f"{PFX}double_blocks.{i}.img_attn.qkv"] = (
            f"{PFX}transformer_blocks.{i}.attn", ["to_q", "to_k", "to_v"])
        out[f"{PFX}double_blocks.{i}.txt_attn.qkv"] = (
            f"{PFX}transformer_blocks.{i}.attn", ["add_q_proj", "add_k_proj", "add_v_proj"])
    return out


def read_file(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr.pop("__metadata__", None)
        base = 8 + n
        blobs = {}
        for k, v in hdr.items():
            f.seek(base + v["data_offsets"][0])
            blobs[k] = f.read(v["data_offsets"][1] - v["data_offsets"][0])
    return hdr, blobs, meta


def f32_to_bf16(a: np.ndarray) -> bytes:  # round-to-nearest-even
    b = a.astype(np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (u.astype(np.uint32) << 16).view(np.float32)


def convert(hdr: dict, blobs: dict, meta, n_double: int) -> dict:
    fused = fused_stems(n_double)
    out = {}
    for name in sorted(hdr):
        v = hdr[name]
        stem = stem_of(name)
        if stem not in fused:
            out[name] = (v["dtype"], v["shape"], blobs[name])  # unchanged, verbatim
            continue
        if name.endswith(".lokr_w1") or name.endswith(".alpha"):
            continue  # the fused module's own factors: the children carry their own
        canon, targets = fused[stem]
        w1 = bf16_to_f32(blobs[stem + ".lokr_w1"], hdr[stem + ".lokr_w1"]["shape"]).astype(np.float64)
        w2 = bf16_to_f32(blobs[stem + ".lokr_w2"], v["shape"]).astype(np.float64)
        delta = np.kron(w1, w2)  # [12288, 4096], rows = out, cols = in
        rows = delta.shape[0] // 3
        for j, tgt in enumerate(targets):
            out[f"{canon}.{tgt}.lokr_w1"] = ("BF16", [1, 1], f32_to_bf16(np.ones((1, 1), np.float32)))
            out[f"{canon}.{tgt}.lokr_w2"] = ("BF16", [rows, delta.shape[1]],
                                             f32_to_bf16(delta[j * rows:(j + 1) * rows, :]))
            out[f"{canon}.{tgt}.alpha"] = ("BF16", [], blobs[stem + ".alpha"])
    return out


def write_file(path: str, out: dict, meta) -> None:
    keys = sorted(out)
    off = 0
    hdr, data = {}, bytearray()
    for k in keys:
        dt, shape, blob = out[k]
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(blob)]}
        data += blob
        off += len(blob)
    if meta is not None:
        hdr["__metadata__"] = meta
    hjson = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(data)


def self_test() -> int:
    # A small fused module: kron(w1 [2,2], w2 [6,4]) = [12, 8]; the q/k/v chunks are its
    # row thirds, and a chunk is not one Kronecker product -- but it is a [1,1]-factor LoKr.
    w1 = np.array([[1, 2], [3, 4]], np.float64)
    w2 = np.arange(1, 25, dtype=np.float64).reshape(6, 4)
    delta = np.kron(w1, w2)
    assert delta.shape == (12, 8)
    for j in range(3):
        chunk = delta[j * 4:(j + 1) * 4, :]
        assert chunk.shape == (4, 8)
        # the chunk IS a factor-1 LoKr: kron([[1]], chunk) == chunk, so the [1,1]-factor
        # re-export reproduces the fused delta's row third verbatim.
        assert np.array_equal(np.kron(np.ones((1, 1)), chunk), chunk)
    # round-trip through bf16 storage
    blob = f32_to_bf16(delta.astype(np.float32))
    back = bf16_to_f32(blob, (12, 8))
    assert np.abs(back - delta).max() < 1e-2
    # the full converter on a synthetic file
    hdr = {
        "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w2": {"dtype": "BF16", "shape": [6, 4], "data_offsets": [8, 56]},
        "diffusion_model.double_blocks.0.img_attn.qkv.alpha": {"dtype": "BF16", "shape": [], "data_offsets": [56, 58]},
    }
    blobs = {
        "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1": f32_to_bf16(w1.astype(np.float32)),
        "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w2": f32_to_bf16(w2.astype(np.float32)),
        "diffusion_model.double_blocks.0.img_attn.qkv.alpha": f32_to_bf16(np.array([1.0], np.float32)),
    }
    out = convert(hdr, blobs, {"name": "t"}, 1)
    assert len(out) == 9, len(out)
    for tgt in ("to_q", "to_k", "to_v"):
        dt, shape, blob = out[f"diffusion_model.transformer_blocks.0.attn.{tgt}.lokr_w2"]
        assert (dt, shape) == ("BF16", [4, 8])
        j = ("to_q", "to_k", "to_v").index(tgt)
        assert np.abs(bf16_to_f32(blob, shape) - delta[j * 4:(j + 1) * 4, :]).max() < 1e-2
    print("self-test OK")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    if len(argv) != 2:
        print(__doc__.split("Usage:")[1], file=sys.stderr)
        return 2
    src, dst = argv[0], argv[1]
    hdr, blobs, meta = read_file(src)
    n_double = max((int(k.split(".")[2]) for k in hdr if ".double_blocks." in k), default=-1) + 1
    out = convert(hdr, blobs, meta, n_double)
    write_file(dst, out, meta)
    print(f"{src}: {len(hdr)} tensors -> {dst}: {len(out)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
