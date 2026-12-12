"""Convert a merged BF16 GptOssForCausalLM checkpoint into OpenAI's exact native MXFP4 format (~13.8 GB).

Matches `openai/gpt-oss-safeguard-20b` on-disk layout 1-to-1:
  - `model.layers.{i}.mlp.experts.gate_up_proj` BF16 [E, in, out] ->
      `...gate_up_proj_blocks` U8 [E, out, in // 32, 16]
      `...gate_up_proj_scales` U8 [E, out, in // 32]
  - `model.layers.{i}.mlp.experts.down_proj` BF16 [E, in, out] ->
      `...down_proj_blocks` U8 [E, out, in // 32, 16]
      `...down_proj_scales` U8 [E, out, in // 32]
  - All other tensors (self_attn, router, layernorms, biases, embed_tokens, lm_head) stay BF16 unchanged.
  - Adds `quantization_config` identical to `openai/gpt-oss-safeguard-20b` so vLLM loads native MXFP4 kernels.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

# Exact OCP MXFP4 E2M1 magnitude levels (indices 0..7; indices 8..15 are negated).
FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between consecutive E2M1 levels (round-to-nearest).
FP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FP4_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
BLOCK_SIZE = 32

GPT_OSS_MXFP4_QUANT_CONFIG = {
    "modules_to_not_convert": [
        "model.layers.*.self_attn",
        "model.layers.*.mlp.router",
        "model.embed_tokens",
        "lm_head",
    ],
    "quant_method": "mxfp4",
}


def quantize_to_mxfp4(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16/FP32 expert tensor [E, in_features, out_features] into native GPT-OSS MXFP4.

    Returns:
        blocks: uint8 [E, out_features, in_features // 32, 16] (low nibble = even element, high nibble = odd element)
        scales: uint8 [E, out_features, in_features // 32] (E8M0 exponent with bias 127)
    """
    if weight_bf16.ndim != 3:
        raise ValueError(f"Expected 3D expert weight [E, in, out], got {tuple(weight_bf16.shape)}")
    e, in_f, out_f = weight_bf16.shape
    if in_f % BLOCK_SIZE != 0:
        raise ValueError(f"in_features={in_f} must be divisible by {BLOCK_SIZE}")

    # Native MXFP4 stores [E, out_features, in_features] with blocks of 32 along in_features.
    w = weight_bf16.transpose(-1, -2).contiguous().to(torch.float32)  # [E, out_f, in_f]
    n_blocks = in_f // BLOCK_SIZE
    w_blocks = w.view(e, out_f, n_blocks, BLOCK_SIZE)

    # OCP MXFP4 E8M0 block scale:
    # Choose exponent exp such that max_abs / 2^exp <= 6.0 (actually floor(log2(max_abs)) - 2 so max_abs/scale in [4, 8)
    # and values > 5.0 round to 6.0). Matches standard OCP MX specification: scale_exp = floor(log2(amax)) - 2.
    amax = w_blocks.abs().amax(dim=-1)  # [E, out_f, n_blocks]
    nonzero = amax > 0
    # floor(log2(amax)) - 2 maps amax in [4, 8) -> exp=0 (scale=1.0), so max normalized value is in [4, 8).
    # Wait: if amax = 7.9, normalized max = 7.9 -> clips to 6.0 (24% clip).
    # Using ceil(log2(amax / 6.0)) ensures max normalized value is ALWAYS <= 6.0 (zero clipping, slightly lower MSE).
    raw_exp = torch.zeros_like(amax)
    raw_exp[nonzero] = torch.ceil(torch.log2(amax[nonzero] / 6.0))
    biased_exp = torch.clamp(raw_exp + 127.0, 0.0, 254.0).to(torch.uint8)
    # Zero blocks get exponent 0 (scale 2^-127); quantized nibbles will all be 0.
    biased_exp = torch.where(nonzero, biased_exp, torch.zeros_like(biased_exp))

    scale = torch.ldexp(torch.ones_like(amax), biased_exp.to(torch.int32) - 127)
    scaled = torch.where(nonzero.unsqueeze(-1), w_blocks / scale.unsqueeze(-1), torch.zeros_like(w_blocks))

    sign = (scaled < 0).to(torch.uint8) << 3  # bit 3 = sign
    abs_s = scaled.abs()
    # Bucketize into 0..7 using exact midpoints.
    code = torch.zeros_like(abs_s, dtype=torch.uint8)
    for idx, thr in enumerate(FP4_THRESHOLDS, start=1):
        code = torch.where(abs_s >= thr, torch.full_like(code, idx), code)
    # Avoid -0.0 when code == 0
    nibble = torch.where(code == 0, torch.zeros_like(code), sign | code)

    # Pack 2 nibbles per byte: low nibble = even index (2k), high nibble = odd index (2k+1).
    low = nibble[..., 0::2]
    high = nibble[..., 1::2]
    packed = (low & 0x0F) | ((high & 0x0F) << 4)
    return packed.contiguous(), biased_exp.contiguous()


def dequantize_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reference dequantizer matching HuggingFace Transformers `convert_moe_packed_tensors`.

    Returns BF16 tensor in [E, in_features, out_features] layout (transposed back to match BF16 checkpoint).
    """
    lut = torch.tensor(FP4_LUT, dtype=torch.float32, device=blocks.device)
    e, out_f, n_blocks, half = blocks.shape
    low = (blocks & 0x0F).to(torch.long)
    high = ((blocks >> 4) & 0x0F).to(torch.long)
    unpacked = torch.empty((e, out_f, n_blocks, half * 2), dtype=torch.float32, device=blocks.device)
    unpacked[..., 0::2] = lut[low]
    unpacked[..., 1::2] = lut[high]
    exp = scales.to(torch.int32) - 127
    val = torch.ldexp(unpacked, exp.unsqueeze(-1))
    return val.view(e, out_f, n_blocks * half * 2).transpose(-1, -2).contiguous().to(torch.bfloat16)


def convert_checkpoint(input_dir: Path, output_dir: Path, max_shard_gb: float = 5.0, verify: bool = True) -> dict:
    """Stream-convert a BF16 GPT-OSS checkpoint directory into native MXFP4 safetensors."""
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = input_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    # Group tensor names by source shard so we only hold one BF16 shard in RAM at a time.
    shards: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, []).append(name)

    max_shard_bytes = int(max_shard_gb * (1024**3))
    out_tensors: dict[str, torch.Tensor] = {}
    out_bytes = 0
    written_shards: list[tuple[str, list[str]]] = []
    min_cos = 1.0
    quantized_count = 0
    total_out_bytes = 0

    def flush_shard() -> None:
        nonlocal out_tensors, out_bytes
        if not out_tensors:
            return
        shard_idx = len(written_shards) + 1
        tmp_name = f"shard-{shard_idx:05d}.safetensors"
        save_file(out_tensors, str(output_dir / tmp_name))
        written_shards.append((tmp_name, list(out_tensors.keys())))
        out_tensors = {}
        out_bytes = 0

    for shard_name in sorted(shards):
        loaded = load_file(str(input_dir / shard_name), device="cpu")
        for name in sorted(shards[shard_name]):
            t = loaded[name]
            is_expert_proj = (
                ".mlp.experts.gate_up_proj" in name or ".mlp.experts.down_proj" in name
            ) and not name.endswith("_bias")
            if is_expert_proj:
                blocks, scales = quantize_to_mxfp4(t)
                quantized_count += 1
                if verify:
                    recon = dequantize_mxfp4(blocks, scales)
                    cos = torch.nn.functional.cosine_similarity(
                        t.float().flatten(), recon.float().flatten(), dim=0
                    ).item()
                    min_cos = min(min_cos, cos)
                    if cos < 0.985:
                        raise RuntimeError(f"MXFP4 round-trip cosine too low on {name}: {cos:.5f}")
                new_items = [(f"{name}_blocks", blocks), (f"{name}_scales", scales)]
            else:
                new_items = [(name, t)]

            add_bytes = sum(v.numel() * v.element_size() for _, v in new_items)
            if out_tensors and out_bytes + add_bytes > max_shard_bytes:
                flush_shard()
            for k, v in new_items:
                out_tensors[k] = v
                out_bytes += v.numel() * v.element_size()
                total_out_bytes += v.numel() * v.element_size()
        del loaded

    flush_shard()

    # Rename shards to standard model-00001-of-0000N.safetensors and write index.
    n_shards = len(written_shards)
    new_weight_map: dict[str, str] = {}
    for i, (tmp_name, keys) in enumerate(written_shards, start=1):
        final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        (output_dir / tmp_name).rename(output_dir / final_name)
        for k in keys:
            new_weight_map[k] = final_name

    new_index = {"metadata": {"total_size": total_out_bytes}, "weight_map": new_weight_map}
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Copy tokenizer, chat_template, generation_config, etc., and update config.json with quantization_config.
    for p in input_dir.iterdir():
        if p.is_dir() or p.name.endswith(".safetensors") or p.name == "model.safetensors.index.json":
            continue
        if p.name == "config.json":
            cfg = json.loads(p.read_text(encoding="utf-8"))
            cfg["quantization_config"] = GPT_OSS_MXFP4_QUANT_CONFIG
            (output_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        else:
            shutil.copy2(p, output_dir / p.name)

    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "quantized_expert_tensors": quantized_count,
        "total_tensors": len(new_weight_map),
        "num_shards": n_shards,
        "total_gib": round(total_out_bytes / (1024**3), 3),
        "min_roundtrip_cosine": round(min_cos, 6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-shard-gb", type=float, default=5.0)
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()
    stats = convert_checkpoint(args.input_dir, args.output_dir, args.max_shard_gb, verify=not args.no_verify)
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
