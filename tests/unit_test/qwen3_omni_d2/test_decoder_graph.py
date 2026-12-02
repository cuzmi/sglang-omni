# SPDX-License-Identifier: Apache-2.0
"""Captured D2 decoder replays equal eager forwards at every cache cursor."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeTextConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerTextModel,
)

from sglang_omni.models.qwen3_omni_d2.components.decoder_graph import (
    DecoderGraph,
    causal_cache_mask,
    keep_recent_cache_tokens,
    reset_cache,
    restore_cache_prefix,
    snapshot_cache_prefix,
    static_cache,
)
from sglang_omni.models.qwen3_omni_d2.runtime import inference_scope

QUERY_TOKENS = 3
CHUNKS = 4


def tiny_decoder() -> Qwen3OmniMoeThinkerTextModel:
    config = Qwen3OmniMoeTextConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e6,
            "mrope_section": [2, 3, 3],
            "interleaved": True,
        },
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
    )
    return Qwen3OmniMoeThinkerTextModel(config).cuda().bfloat16().eval()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@torch.no_grad()
def test_replays_at_advancing_cursors_match_eager_chunks() -> None:
    """The cache advances its own cursor inside the graph, so a stale cursor would shift every later chunk."""
    torch.manual_seed(0)
    decoder = tiny_decoder()
    capacity_tokens = QUERY_TOKENS * CHUNKS + 2
    captured = DecoderGraph(
        decoder,
        static_cache(decoder, capacity_tokens),
        (4, 1, QUERY_TOKENS),
        capture_cursor=0,
        hooked_layer=decoder.layers[0],
    )
    reset_cache(captured.cache)
    eager_cache = static_cache(decoder, capacity_tokens)
    hooked: list[torch.Tensor] = []
    decoder.layers[0].register_forward_hook(
        lambda module, inputs, output: hooked.append(output.clone())
    )
    for chunk in range(CHUNKS):
        cursor = chunk * QUERY_TOKENS
        inputs = torch.randn(1, QUERY_TOKENS, 64, device="cuda", dtype=torch.bfloat16)
        token_order = torch.arange(cursor, cursor + QUERY_TOKENS, device="cuda")
        positions = torch.stack(
            (token_order, token_order // 3, token_order // 3, token_order // 3)
        )
        graph_output = captured.replay(inputs, positions[:, None], cursor).clone()
        graph_layer = captured.hooked_states.clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eager_output = decoder(
                inputs_embeds=inputs,
                attention_mask=causal_cache_mask(
                    cursor, QUERY_TOKENS, capacity_tokens, inputs.device
                ),
                position_ids=positions[:, None],
                past_key_values=eager_cache,
                use_cache=True,
            ).last_hidden_state
        torch.testing.assert_close(graph_output, eager_output, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(graph_layer, hooked[-1], rtol=1e-2, atol=1e-2)


def test_keeping_recent_tokens_moves_them_behind_the_prefix() -> None:
    layers = [
        SimpleNamespace(
            keys=torch.arange(10.0).view(1, 1, 10, 1) + offset,
            values=torch.arange(10.0).view(1, 1, 10, 1) - offset,
            cumulative_length=torch.tensor([9]),
        )
        for offset in (0.0, 100.0)
    ]
    keep_recent_cache_tokens(
        SimpleNamespace(layers=layers), prefix_tokens=2, used_tokens=9, kept_tokens=3
    )
    for layer, offset in zip(layers, (0.0, 100.0), strict=True):
        kept = torch.tensor([0.0, 1.0, 6.0, 7.0, 8.0])
        assert layer.keys[0, 0, :5, 0].tolist() == (kept + offset).tolist()
        assert layer.values[0, 0, :5, 0].tolist() == (kept - offset).tolist()
        assert layer.cumulative_length.item() == 5


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@torch.no_grad()
def test_a_replay_after_forgetting_old_chunks_attends_only_to_the_kept_history() -> (
    None
):
    """Positions keep counting while the cache cursor moves back, so a replay must match a full history with the forgotten tokens masked."""
    torch.manual_seed(0)
    decoder = tiny_decoder()
    prefix_tokens = 2
    kept_tokens = QUERY_TOKENS * 2
    used_tokens = prefix_tokens + QUERY_TOKENS * CHUNKS
    full_capacity = used_tokens + QUERY_TOKENS
    captured_cache = static_cache(decoder, used_tokens)
    full_cache = static_cache(decoder, full_capacity)
    prefix = torch.randn(1, prefix_tokens, 64, device="cuda", dtype=torch.bfloat16)
    for cache in (captured_cache, full_cache):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decoder(
                inputs_embeds=prefix,
                attention_mask=causal_cache_mask(
                    0, prefix_tokens, cache.layers[0].max_cache_len, prefix.device
                ),
                position_ids=torch.arange(prefix_tokens, device="cuda").expand(
                    4, 1, -1
                ),
                past_key_values=cache,
                use_cache=True,
            )
    captured = DecoderGraph(
        decoder, captured_cache, (4, 1, QUERY_TOKENS), capture_cursor=prefix_tokens
    )

    def full_history(
        inputs: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return decoder(
                inputs_embeds=inputs,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=full_cache,
                use_cache=True,
            ).last_hidden_state

    for chunk in range(CHUNKS + 1):
        token_order = prefix_tokens + chunk * QUERY_TOKENS
        inputs = torch.randn(1, QUERY_TOKENS, 64, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(
            token_order, token_order + QUERY_TOKENS, device="cuda"
        ).expand(4, 1, -1)
        mask = causal_cache_mask(token_order, QUERY_TOKENS, full_capacity, "cuda")
        if chunk < CHUNKS:
            captured.replay(inputs, positions, token_order)
            full_history(inputs, positions, mask)
        else:
            keep_recent_cache_tokens(
                captured_cache, prefix_tokens, used_tokens, kept_tokens
            )
            actual = captured.replay(inputs, positions, prefix_tokens + kept_tokens)
            forgotten = slice(prefix_tokens, used_tokens - kept_tokens)
            remembering = full_history(inputs, positions, mask).clone()
            for layer in full_cache.layers:
                layer.cumulative_length.fill_(used_tokens)
            mask[..., forgotten] = False
            expected = full_history(inputs, positions, mask)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
            assert not torch.allclose(actual, remembering, rtol=1e-2, atol=1e-2)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA prompt cache")
@torch.no_grad()
def test_restoring_the_fixed_prompt_restarts_a_captured_continuation() -> None:
    decoder = tiny_decoder()
    cache = static_cache(decoder, 16)
    prompt = torch.randn(1, 5, 64, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        decoder(
            inputs_embeds=prompt,
            attention_mask=causal_cache_mask(0, 5, 16, prompt.device),
            position_ids=torch.arange(5, device="cuda").expand(4, 1, -1),
            past_key_values=cache,
            use_cache=True,
        )
    prefix = snapshot_cache_prefix(cache, 5)
    captured = DecoderGraph(decoder, cache, (4, 1, 3), capture_cursor=5)
    expected = captured.replay(
        captured.inputs_embeds, captured.position_ids, cursor=5
    ).clone()
    reset_cache(cache)
    restore_cache_prefix(cache, prefix)
    actual = captured.replay(captured.inputs_embeds, captured.position_ids, cursor=5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph streams")
def test_shared_decoder_graphs_keep_concurrent_stream_outputs_isolated() -> None:
    device = torch.device("cuda")
    chunks = 16
    with inference_scope(device):
        decoder = tiny_decoder()
        streams = [torch.cuda.Stream() for _ in range(2)]
        graphs = [
            DecoderGraph(
                decoder,
                static_cache(decoder, QUERY_TOKENS * chunks),
                (4, 1, QUERY_TOKENS),
                0,
                capture_stream=stream,
            )
            for stream in streams
        ]
        inputs = torch.randn(
            2, chunks, 1, QUERY_TOKENS, 64, device=device, dtype=torch.bfloat16
        )
        torch.cuda.synchronize()

    def replay_chunks(slot: int) -> list[torch.Tensor]:
        with inference_scope(device), torch.cuda.stream(streams[slot]):
            outputs = []
            for chunk in range(chunks):
                cursor = chunk * QUERY_TOKENS
                positions = torch.arange(cursor, cursor + QUERY_TOKENS, device=device)
                outputs.append(
                    graphs[slot]
                    .replay(inputs[slot, chunk], positions.expand(4, 1, -1), cursor)
                    .clone()
                )
            streams[slot].synchronize()
            return outputs

    for graph in graphs:
        reset_cache(graph.cache)
    torch.cuda.synchronize()
    expected = [replay_chunks(slot) for slot in range(2)]
    for graph in graphs:
        reset_cache(graph.cache)
    torch.cuda.synchronize()
    ready = threading.Barrier(2)

    def replay_together(slot: int) -> list[torch.Tensor]:
        ready.wait(timeout=5)
        return replay_chunks(slot)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(replay_together, slot) for slot in range(2)]
        actual = [future.result(timeout=20) for future in futures]
    for expected_chunks, actual_chunks in zip(expected, actual, strict=True):
        for expected_hidden, actual_hidden in zip(
            expected_chunks, actual_chunks, strict=True
        ):
            torch.testing.assert_close(actual_hidden, expected_hidden, rtol=0, atol=0)
