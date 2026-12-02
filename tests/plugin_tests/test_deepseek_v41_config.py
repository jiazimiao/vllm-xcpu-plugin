# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 config rules: the indexer K cache is the MXFP4 record."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.attention import AttentionConfig

from vllm_xcpu_plugin.models.deepseek_v41.config import update_deepseek_v41_config


def _config(model_type="deepseek_v41", **attention):
    return SimpleNamespace(
        engram_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        attention_config=AttentionConfig(**attention),
    )


def test_unset_indexer_dtype_resolves_to_mxfp4():
    config = _config()
    update_deepseek_v41_config(config)
    assert config.attention_config.indexer_kv_dtype == "mxfp4"


def test_other_indexer_dtype_is_rejected():
    with pytest.raises(ValueError, match="MXFP4 key record"):
        update_deepseek_v41_config(_config(indexer_kv_dtype="fp8"))


def test_sparse_logits_is_rejected():
    with pytest.raises(ValueError, match="indexer_sparse_logits"):
        update_deepseek_v41_config(
            _config(indexer_kv_dtype="mxfp4", indexer_sparse_logits=True)
        )


def test_other_models_are_untouched():
    config = _config(model_type="qwen3")
    update_deepseek_v41_config(config)
    assert config.attention_config.indexer_kv_dtype == "auto"


def test_swa_replay_rebuilds_metadata_for_inference_tensors(monkeypatch):
    from vllm.models.deepseek_v41.sparse_mla import DeepseekV41SparseSWAMetadataBuilder

    from vllm_xcpu_plugin.models.deepseek_v41.backends import (
        XcpuDeepseekV41SWAMetadataBuilder,
    )

    builder = XcpuDeepseekV41SWAMetadataBuilder.__new__(XcpuDeepseekV41SWAMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.max_image_tokens = 0
    builder.compressed_widths = {}
    builder._step_cache = {builder.device: ()}

    metadata = SimpleNamespace(num_decode_tokens=0, num_prefill_tokens=0)
    monkeypatch.setattr(
        DeepseekV41SparseSWAMetadataBuilder,
        "build",
        lambda *args: metadata,
    )
    with torch.inference_mode():
        attention = SimpleNamespace(
            query_start_loc=torch.zeros(2),
            seq_lens=torch.zeros(1),
            slot_mapping=torch.zeros(1),
        )
        assert builder.build(0, attention) is metadata
    assert builder.device not in builder._step_cache


def test_decoder_replay_with_precomputed_embeddings_uses_eager_call():
    from unittest.mock import Mock

    from vllm_xcpu_plugin.models.deepseek_v41.model import XcpuDeepseekV41Model

    replay = Mock()
    replay_controller = SimpleNamespace(replay_batch=None)
    model = SimpleNamespace(replay_layers=replay, decoder_replay_layers=replay_controller)
    state = torch.empty(1)
    run = XcpuDeepseekV41Model._run_replay_layers
    run(model, state, state, None, state, state, state, state)
    replay.forward.assert_called_once_with(state, state, None, state, state, state, state)
    replay.assert_not_called()

    run(model, state, state, state, state, state, state, state)
    replay.assert_called_once_with(state, state, state, state, state, state, state)

    replay_controller.replay_batch = object()
    run(model, state, state, state, state, state, state, state)
    replay.forward.assert_called_with(state, state, state, state, state, state, state)
    assert replay.call_count == 1
