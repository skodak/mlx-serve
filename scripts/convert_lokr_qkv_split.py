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

Memory: the output is streamed, so the peak is the input plus one module's kron
(~2 GB on a 9B adapter), never the whole re-exported file.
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


def out_plan(hdr: dict, blobs: dict, n_double: int) -> list:
    """Sorted (key, dtype, shape, nbytes, fused-stem-or-None) output layout.

    Lengths come from shapes and the verbatim blobs, so the header -- and every
    offset in it -- is known before any tensor is materialized.
    """
    fused = fused_stems(n_double)
    plan = []
    for name in sorted(hdr):
        v = hdr[name]
        stem = stem_of(name)
        if stem not in fused:
            plan.append((name, v["dtype"], v["shape"], len(blobs[name]), None))
            continue
        if name.endswith(".lokr_w1") or name.endswith(".alpha"):
            continue  # the fused module's own factors: the children carry their own
        canon, targets = fused[stem]
        w1s, w2s = hdr[stem + ".lokr_w1"]["shape"], v["shape"]
        rows, cols = (w2s[0] * w1s[0]) // 3, w2s[1] * w1s[1]  # a row THIRD of the delta
        for tgt in targets:
            plan.append((f"{canon}.{tgt}.lokr_w1", "BF16", [1, 1], 2, stem))
            plan.append((f"{canon}.{tgt}.lokr_w2", "BF16", [rows, cols], rows * cols * 2, stem))
            plan.append((f"{canon}.{tgt}.alpha", "BF16", [], len(blobs[stem + ".alpha"]), stem))
    plan.sort(key=lambda t: t[0])
    return plan


def module_chunks(blobs: dict, hdr: dict, fused: dict, stem: str) -> dict:
    """One fused module's re-export: target -> (w1, w2, alpha) blobs."""
    canon, targets = fused[stem]
    w1 = bf16_to_f32(blobs[stem + ".lokr_w1"], hdr[stem + ".lokr_w1"]["shape"]).astype(np.float64)
    w2 = bf16_to_f32(blobs[stem + ".lokr_w2"], hdr[stem + ".lokr_w2"]["shape"]).astype(np.float64)
    delta = np.kron(w1, w2)  # [12288, 4096], rows = out, cols = in
    rows = delta.shape[0] // 3
    out = {}
    for j, tgt in enumerate(targets):
        out[tgt] = (
            f32_to_bf16(np.ones((1, 1), np.float32)),
            f32_to_bf16(delta[j * rows:(j + 1) * rows, :]),
            blobs[stem + ".alpha"],
        )
    return out


def convert(hdr: dict, blobs: dict, meta, n_double: int) -> dict:
    fused = fused_stems(n_double)
    out = {}
    for k, dt, shape, _, stem in out_plan(hdr, blobs, n_double):
        if stem is None:
            out[k] = (dt, shape, blobs[k])  # unchanged, verbatim
        else:
            role = k.rsplit(".", 1)[1]
            out[k] = (dt, shape, module_chunks(blobs, hdr, fused, stem)[k.split(".")[-2]][
                ("lokr_w1", "lokr_w2", "alpha").index(role)])
    return out


def write_file(path: str, plan: list, blobs: dict, fused: dict, hdr: dict, meta) -> None:
    off = 0
    ohdr = {}
    for k, dt, shape, n, _ in plan:
        ohdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    if meta is not None:
        ohdr["__metadata__"] = meta
    hjson = json.dumps(ohdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        cur, chunks = None, None
        for k, _, _, _, stem in plan:
            if stem is None:
                f.write(blobs[k])
                continue
            if stem != cur:  # one module's kron in flight at a time
                cur, chunks = stem, module_chunks(blobs, hdr, fused, stem)
            role = k.rsplit(".", 1)[1]
            f.write(chunks[k.split(".")[-2]][("lokr_w1", "lokr_w2", "alpha").index(role)])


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
    fused = fused_stems(n_double)
    plan = out_plan(hdr, blobs, n_double)
    write_file(dst, plan, blobs, fused, hdr, meta)
    print(f"{src}: {len(hdr)} tensors -> {dst}: {len(plan)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
