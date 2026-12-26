"""Shared helpers for tinyinfer tests: tiny HF Qwen3.5 checkpoint builder."""
from __future__ import annotations

import torch


def make_tiny_hf_config(vocab_size: int = 64):
    from transformers.models.qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
        Qwen3_5VisionConfig,
    )

    text = Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attn_output_gate=True,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "rope_type": "default",
        },
    )
    vision = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        out_hidden_size=32,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        in_channels=3,
    )
    return Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)


def make_tiny_hf_model(seed: int = 0, vocab_size: int = 64):
    from transformers import Qwen3_5ForConditionalGeneration

    torch.manual_seed(seed)
    return Qwen3_5ForConditionalGeneration(make_tiny_hf_config(vocab_size=vocab_size)).eval()
