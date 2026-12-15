"""Isolate backend dispatch with torch, stubs for unavailable SGLang imports."""

import ast
import enum
import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType

import torch

torch.set_num_threads(2)

root = Path.cwd()
py = root / "python"
src = py / "sglang/srt/layers/attention/deepseek_v4_backend.py"


def package(name):
    parent, _, short = name.rpartition(".")
    if name not in sys.modules:
        module = ModuleType(name)
        module.__path__ = [str(py / name.replace(".", "/"))]
        sys.modules[name] = module
        if parent:
            setattr(package(parent), short, module)
    return sys.modules[name]


def load(name, file):
    parent, _, child = name.rpartition(".")
    spec = importlib.util.spec_from_file_location(name, str(file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    setattr(package(parent), child, module)
    spec.loader.exec_module(module)
    return module


for stmt in ast.parse(src.read_text(encoding="utf8")).body:
    if isinstance(stmt, ast.ImportFrom) and stmt.module.startswith("sglang."):
        target = package(stmt.module)
        for alias in stmt.names:
            setattr(target, alias.name, type(alias.name, (), {}))
    if isinstance(stmt, ast.Assign) and any(
        isinstance(x, ast.Name) and x.id == "_is_maca" for x in stmt.targets
    ):
        break

fwd = package("sglang.srt.model_executor.forward_batch_info")
fwd.IntEnum = enum.IntEnum
fwd.auto = enum.auto
fwd_src = (py / "sglang/srt/model_executor/forward_batch_info.py").read_text(
    encoding="utf8"
)
fwd_node = next(
    x
    for x in ast.parse(fwd_src).body
    if isinstance(x, ast.ClassDef) and x.name == "ForwardMode"
)
exec(
    compile(
        ast.Module(body=[fwd_node], type_ignores=[]), "forward_batch_info.py", "exec"
    ),
    fwd.__dict__,
)
load("sglang.test.ci.ci_register", py / "sglang/test/ci/ci_register.py")
backend = load("sglang.srt.layers.attention.deepseek_v4_backend", src)
pool_src = (py / "sglang/srt/mem_cache/deepseek_v4_memory_pool.py").read_text(
    encoding="utf8"
)
pool_node = next(
    x
    for x in ast.parse(pool_src).body
    if isinstance(x, ast.ClassDef) and x.name == "DeepSeekV4TokenToKVPool"
)
for method in pool_node.body:
    if isinstance(method, ast.FunctionDef):
        setattr(backend.DeepSeekV4TokenToKVPool, method.name, lambda: None)
if __name__ == "__main__":
    runpy.run_path(
        str(
            root
            / "test/registered/unit/layers/attention/test_deepseek_v4_window_prefill.py"
        ),
        run_name="__main__",
    )
