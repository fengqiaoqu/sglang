"""Exercise actual DSV4 request-window layouts and backend with a torch attention oracle."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from run15 import backend, fwd, load, package, py

layout = load(
    "sglang.kernels.ops.attention.dsv4.kv_layout",
    py / "sglang/kernels/ops/attention/dsv4/kv_layout.py",
)
package("sglang.srt.model_executor.runner_utils.capture_mode").get_is_capture_mode = (
    lambda: False
)
window = load(
    "sglang.srt.mem_cache.dsv41_request_window",
    py / "sglang/srt/mem_cache/dsv41_request_window.py",
)
platform = SimpleNamespace(is_sm120=False, is_sm100=False, is_blackwell=False)
torch.manual_seed(13)


def attention(
    *,
    q,
    k_cache,
    indices,
    topk_length,
    head_dim_v,
    extra_k_cache,
    extra_indices_in_kvcache,
    extra_topk_length,
    attn_sink,
    softmax_scale,
    **kw,
):
    def gather(pages, idx, lengths):
        idx = idx.squeeze(1)
        valid = (torch.arange(idx.shape[-1], device=q.device) < lengths[:, None]) & (
            idx >= 0
        )
        rows = pages.reshape(-1, q.shape[-1])[idx.clamp_min(0)]
        return rows, valid

    kv, active = gather(k_cache, indices, topk_length)
    if extra_k_cache is not None:
        more, enabled = gather(
            extra_k_cache, extra_indices_in_kvcache, extra_topk_length
        )
        kv = torch.cat([kv, more], 1)
        active = torch.cat([active, enabled], 1)
    kv = kv.float()
    logits = (q.float().squeeze(1).unsqueeze(2) * kv[:, None, :, :]).sum(
        -1
    ) * softmax_scale
    logits.masked_fill_(~active[:, None, :], float("-inf"))
    prob = torch.cat(
        [logits, attn_sink[None, :, None].expand(q.shape[0], -1, 1)], -1
    ).softmax(-1)[..., :-1]
    return (prob[..., None] * kv[:, None, :, :head_dim_v]).sum(-2).to(
        q.dtype
    ).unsqueeze(1), None


def check(n, device, compressed, real_shape=False):
    d, h, dv = (512, 64, 512) if real_shape else (8, 2, 4)
    sizes = torch.tensor([n // 3, n // 5, n - n // 3 - n // 5], device=device)
    owners = torch.arange(3, device=device).repeat_interleave(sizes)
    offsets = sizes.cumsum(0) - sizes
    positions = torch.arange(n, device=device) - offsets[owners] + 73
    window_info = window.window_layout(
        owners,
        positions,
        num_groups=3,
        floor=torch.full_like(owners, 73) if compressed else None,
    )
    indices, lengths = window_info.indices, window_info.lengths
    q = torch.randn(n, h, d, device=device, dtype=torch.bfloat16)
    sink = torch.randn(h, device=device)
    page = 256
    pool = Mock(spec=backend.DeepSeekV4TokenToKVPool)
    pool.request_window = Mock()
    pool.dtype = torch.float8_e4m3fn if real_shape else torch.bfloat16
    cache = (
        torch.zeros((66, 256 * 584), device=device, dtype=torch.uint8)
        if real_shape
        else torch.randn(
            (window_info.size + 255) // 256,
            page * d,
            device=device,
            dtype=torch.bfloat16,
        )
    )
    pool.get_swa_key_buffer_radix.return_value = cache
    pool.get_swa_key_page_size.return_value = page
    pool.get_swa_key_bytes_per_token.return_value = 584 if real_shape else 2 * d
    extra = torch.randn(6, 128 * d, device=device, dtype=torch.bfloat16)
    pool.get_extra_key_buffer.return_value = extra
    pool.get_extra_key_page_size.return_value = 128
    pool.get_extra_key_bytes_per_token.return_value = 2 * d
    core = Mock(spec=backend.DSV4AttnMetadata)
    core.swa_page_indices = indices
    core.swa_topk_lengths = lengths
    extra_indices = torch.randint(
        -1, extra.numel() // d, (n, 64), device=device, dtype=torch.int32
    )
    extra_lengths = torch.arange(n, device=device, dtype=torch.int32) % 65
    core.sparse_page_indices.return_value = extra_indices
    core.sparse_topk_lengths.return_value = extra_lengths
    runner = object.__new__(backend.DeepseekV4AttnBackend)
    runner.token_to_kv_pool = pool
    runner.forward_metadata = SimpleNamespace(
        core_attn_metadata=core, late_layer_tail=None
    )
    runner.trtllm_attn = False
    runner.is_dsv41 = True
    runner.is_dspark_draft = False
    runner.store_cache = Mock()
    runner.head_dim_v = dv
    runner.softmax_scale = 0.5
    flash = Mock()
    flash.get_mla_metadata.side_effect = lambda: (object(), None)
    flash.flash_mla_with_kvcache.side_effect = (
        (lambda **kwargs: (kwargs["q"], None)) if real_shape else attention
    )
    if real_shape:
        expected = q
    else:
        expected = attention(
            q=q[:, None],
            k_cache=cache,
            indices=indices[:, None],
            topk_length=lengths,
            head_dim_v=dv,
            extra_k_cache=extra if compressed else None,
            extra_indices_in_kvcache=extra_indices[:, None],
            extra_topk_length=extra_lengths,
            attn_sink=sink,
            softmax_scale=runner.softmax_scale,
        )[0][:, 0]
    with (
        patch.dict(sys.modules, flash_mla=flash),
        patch.multiple(backend, _is_maca=True, _is_xpu=False),
        patch.object(backend, "get_platform", return_value=platform),
    ):
        result = runner.forward(
            q,
            None,
            None,
            SimpleNamespace(layer_id=0),
            SimpleNamespace(forward_mode=fwd.ForwardMode.EXTEND),
            compress_ratio=2 if compressed else 0,
            attn_sink=sink,
        )
    calls = flash.flash_mla_with_kvcache.call_args_list
    assert len(set(x.kwargs["tile_scheduler_metadata"] for x in calls)) == len(calls)
    assert max(x.kwargs["q"].shape[0] for x in calls) <= 1024
    if real_shape:
        assert all(tuple(x.kwargs["k_cache"].shape) == (66, 256, 1, 584) for x in calls)
    pool.request_window.commit.assert_called_once()
    runner.store_cache.assert_called_once()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    print(
        f"device={device} shape={tuple(q.shape)} extra={compressed} reference={'identity' if real_shape else 'torch_sparse_attention'} calls={len(calls)} exact_match=YES",
        flush=True,
    )


with torch.inference_mode():
    print(torch.__version__, flush=True)
    for device in ("cpu",):
        for n in (1024, 1025, 4096, 6553, 6554, 8192, 8193):
            for compressed in (False, True):
                check(n, device, compressed)
