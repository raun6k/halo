"""Unit tests for native GPT-OSS MXFP4 quantization & round-trip dequantization."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")

from quantize_mxfp4 import convert_checkpoint, dequantize_mxfp4, quantize_to_mxfp4  # noqa: E402 - needs torch


def test_mxfp4_roundtrip_shapes_and_cosine():
    torch.manual_seed(0)
    w = torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.05
    blocks, scales = quantize_to_mxfp4(w)
    assert blocks.dtype == torch.uint8
    assert scales.dtype == torch.uint8
    assert tuple(blocks.shape) == (4, 64, 4, 16)
    assert tuple(scales.shape) == (4, 64, 4)

    recon = dequantize_mxfp4(blocks, scales)
    assert recon.dtype == torch.bfloat16
    assert tuple(recon.shape) == (4, 128, 64)
    cos = torch.nn.functional.cosine_similarity(w.float().flatten(), recon.float().flatten(), dim=0).item()
    assert cos > 0.992, f"Expected high MXFP4 cosine similarity, got {cos}"


def test_mxfp4_zero_blocks_and_exact_levels():
    w = torch.zeros(2, 64, 32, dtype=torch.bfloat16)
    w[0, :32, 0] = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 4, dtype=torch.bfloat16)
    w[0, 32:, 0] = -w[0, :32, 0]
    blocks, scales = quantize_to_mxfp4(w)
    recon = dequantize_mxfp4(blocks, scales)
    assert torch.allclose(w.float(), recon.float(), atol=1e-4)


def test_convert_checkpoint_writes_valid_mxfp4_layout(tmp_path: Path):
    src = tmp_path / "bf16"
    dst = tmp_path / "mxfp4"
    src.mkdir()
    torch.manual_seed(1)
    tensors = {
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 64, 128, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.gate_up_proj_bias": torch.randn(4, 128, dtype=torch.bfloat16) * 0.01,
        "model.layers.0.mlp.experts.down_proj": torch.randn(4, 64, 64, dtype=torch.bfloat16) * 0.04,
        "model.layers.0.mlp.experts.down_proj_bias": torch.randn(4, 64, dtype=torch.bfloat16) * 0.01,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
    }
    safetensors.save_file(tensors, str(src / "model-00001-of-00001.safetensors"))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, "model-00001-of-00001.safetensors")})
    )
    (src / "config.json").write_text(json.dumps({"model_type": "gpt_oss", "dtype": "bfloat16"}))
    (src / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 131072}))

    stats = convert_checkpoint(src, dst, verify=True)
    assert stats["quantized_expert_tensors"] == 2
    assert stats["total_tensors"] == 7
    assert stats["min_roundtrip_cosine"] > 0.99
    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["quantization_config"]["quant_method"] == "mxfp4"
    idx = json.loads((dst / "model.safetensors.index.json").read_text())
    assert "model.layers.0.mlp.experts.gate_up_proj_blocks" in idx["weight_map"]
    assert "model.layers.0.mlp.experts.gate_up_proj_scales" in idx["weight_map"]
    assert "model.layers.0.mlp.experts.gate_up_proj" not in idx["weight_map"]
    assert "model.layers.0.self_attn.q_proj.weight" in idx["weight_map"]
