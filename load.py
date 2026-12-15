"""External runner for local CPU checks. SGLang's optional GPU kernels stay unloaded."""

import importlib.machinery
import sys
import types
from pathlib import Path

import pytest

source = Path.cwd() / "python"


def module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    mod.__path__ = [str(source / name.replace(".", "/"))]
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent:
        if parent not in sys.modules:
            module(parent)
        setattr(sys.modules[parent], child, mod)
    return mod


def stub(*args, **kwargs):
    return None


for name in [
    "sglang.srt.layers.moe.token_dispatcher",
    "sglang.srt.arg_groups",
    "sglang.test.ci",
    "sglang.srt.model_executor.model_runner_components",
]:
    module(name)
# GPU dispatch kernels are never invoked in this CPU harness.
module("triton")
module(
    "sglang.srt.eplb.expert_distribution", get_global_expert_distribution_recorder=stub
)
module("sglang.srt.layers.deep_gemm_wrapper", ENABLE_JIT_DEEPGEMM=False)
module(
    "sglang.srt.layers.dp_attention",
    is_dp_attention_enabled=stub,
    get_is_extend_in_batch=stub,
)
module("sglang.srt.layers.moe.topk", TopKOutput=tuple)
module(
    "sglang.srt.utils",
    is_maca=lambda: False,
    is_cuda=lambda: False,
    is_npu=lambda: False,
    is_blackwell=stub,
    is_flashinfer_available=stub,
    is_hip=lambda: False,
    get_bool_env_var=lambda *a: False,
    load_json_config=stub,
    get_cuda_version=stub,
    get_available_gpu_memory=stub,
    log_info_on_rank0=stub,
)
module("sglang.srt.utils.common", log_info_on_rank0=stub)
module(
    "sglang.kernels.ops.moe.ep_moe_kernels",
    deepep_permute_triton_kernel_opt=stub,
    deepep_post_reorder_triton_kernel=stub,
    deepep_run_moe_deep_preprocess=stub,
)
module(
    "sglang.srt.configs.model_config",
    ModelImpl=types.SimpleNamespace(MINDSPORE="mindspore"),
)
module(
    "sglang.srt.distributed.device_communicators.pynccl_allocator",
    prealloc_symmetric_memory_pool=stub,
)
module("sglang.srt.distributed.utils", all_gather_single=stub)
module(
    "sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner", NPUGraphRunner=stub
)
module(
    "sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner", XPUGraphRunner=stub
)
module("sglang.srt.model_executor.cpu_graph_runner", CPUGraphRunner=stub)
module(
    "sglang.srt.model_executor.cuda_graph_config",
    Backend=types.SimpleNamespace(FULL="full", DISABLED="disabled"),
    Phase=types.SimpleNamespace(DECODE="decode"),
    check_cuda_graph_backend=stub,
)
module(
    "sglang.srt.model_executor.forward_batch_info",
    CaptureHiddenMode=types.SimpleNamespace(NULL=None),
    get_server_return_hidden_states_mode=stub,
)
module("sglang.srt.model_executor.graph_shared_output", GraphSharedOutput=stub)
module("sglang.srt.model_executor.hook_manager", register_forward_hooks=stub)
module(
    "sglang.srt.model_executor.runner",
    EagerRunner=stub,
    PrefillCudaGraphRunner=stub,
    get_batch_sizes_to_capture=stub,
    set_global_graph_memory_pool=stub,
)
module("sglang.srt.model_loader.utils", resolve_language_model=stub)
module(
    "sglang.srt.platforms",
    current_platform=types.SimpleNamespace(is_out_of_tree=lambda: False),
)
if __name__ == "__main__":
    raise SystemExit(
        pytest.main(
            ["-q", "--noconftest", "--disable-warnings", "--tb=short"] + sys.argv[1:]
        )
    )
