"""Two real Gloo processes, mocked accelerator counters and native buffer."""

import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.distributed as dist

import load  # noqa: F401  Install CPU-only import stubs before loading the dispatcher.
from sglang.srt.layers.moe.token_dispatcher import deepep as ep


def check():
    rank = dist.get_rank()
    group = dist.group.WORLD
    assert group.size() == 2
    resources = SimpleNamespace(buffers={})
    ep.get_resources = lambda: resources
    ep.is_maca = lambda: True
    ep.check_deepep_package = lambda: "deep_ep"
    ep.Buffer = Mock()
    ep.Buffer.get_low_latency_rdma_size_hint.return_value = 4_076_912_768
    torch.cuda.get_device_properties = lambda **kw: SimpleNamespace(
        multi_processor_count=80
    )
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.mem_get_info = Mock(return_value=(14 << 30, 72 << 30))
    torch.cuda.memory_reserved = Mock(return_value=0)

    def get(rows, experts=384):
        return ep.DeepEPBuffer.get_deepep_buffer(
            group,
            5120,
            2,
            ep.DeepEPMode.LOW_LATENCY,
            256,
            experts,
            dispatch_rows=rows,
        )

    for case, message in [
        ("heap", "MXSHMEM_SYMMETRIC_SIZE"),
        ("rows", "257 dispatch rows"),
        ("qps", "queue pairs"),
    ]:
        os.environ["MXSHMEM_SYMMETRIC_SIZE"] = str(
            (2 if rank == 1 and case == "heap" else 4) << 30
        )
        rows = 257 if rank == 1 and case == "rows" else 192
        experts = 128 if rank == 1 and case == "qps" else 384
        try:
            get(rows, experts)
        except ValueError as exc:
            result = str(exc)
        else:
            raise AssertionError(f"rank {rank} accepted invalid {case}")
        results = [None, None]
        dist.all_gather_object(results, result)
        assert results[0] == results[1] and message in result, results
        ep.Buffer.assert_not_called()
        if not rank:
            print(f"{case} agreed on both ranks | {result}", flush=True)

    first = get(0)
    assert get(192 if rank else 0) is first
    ep.Buffer.assert_called_once()
    assert not ep.DeepEPBuffer._state().check_dispatch
    for _ in range(200):
        assert get(160) is first
    assert torch.cuda.mem_get_info.call_count == 2
    dist.barrier()
    if not rank:
        print("Two ranks passed empty warmup, asymmetric input and 400 cached lookups.")


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        check()
    finally:
        dist.destroy_process_group()
