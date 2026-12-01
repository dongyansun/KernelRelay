"""Read-only preflight for the Torch/SGLang-based Astra development trial.

Run with the intended remote Python, before installing packages or starting runs.
This records package/tool compatibility; the evaluator must still qualify actual
SGLang calls and CUDA extensions before any optimization batch is launched.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def command(argv: list[str]) -> dict:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=25)
        return {"argv": argv, "returncode": result.returncode,
                "stdout": result.stdout[-8000:], "stderr": result.stderr[-4000:]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"argv": argv, "error": str(error)}


def probe() -> dict:
    result = {"python": sys.executable, "python_version": platform.python_version(),
              "platform": platform.platform(), "packages": {}, "disks": {},
              "read_only": True, "cuda_qualification_complete": False}
    for name in ["torch", "sgl-kernel", "numpy", "ninja", "setuptools"]:
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    for directory in [str(Path.home()), "/dev/shm", "/data"]:
        if Path(directory).is_dir():
            usage = shutil.disk_usage(directory)
            result["disks"][directory] = {"free_bytes": usage.free, "total_bytes": usage.total}
    result["nvidia_smi"] = command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"])
    result["path_nvcc"] = shutil.which("nvcc")
    cuda_home_probe = command([sys.executable, "-c", "import json; from torch.utils.cpp_extension import CUDA_HOME; print(json.dumps({'cuda_home':CUDA_HOME}))"])
    result["cpp_extension_cuda_home"] = cuda_home_probe
    try:
        cuda_home = json.loads(cuda_home_probe.get("stdout", ""))["cuda_home"]
    except (ValueError, KeyError, TypeError):
        cuda_home = None
    nvcc = str(Path(cuda_home) / "bin/nvcc") if cuda_home else None
    result["nvcc"] = command([nvcc, "--version"]) if nvcc else {"error": "Torch cpp_extension CUDA_HOME unavailable; compiler not qualified"}
    # Isolate imports so a missing CUDA shared library cannot interrupt metadata.
    result["torch_import"] = command([sys.executable, "-c", "import json,torch; print(json.dumps({'version':torch.__version__,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'cxx11_abi':torch._C._GLIBCXX_USE_CXX11_ABI}))"])
    result["sgl_import"] = command([sys.executable, "-c", "import json,sgl_kernel; print(json.dumps({'module':sgl_kernel.__file__,'exports':{x:hasattr(sgl_kernel,x) for x in ['fused_add_rmsnorm','silu_and_mul','merge_state']}}))"])
    model_root = Path("/path/to/local-model")
    result["local_model"] = {"weights_exist": (model_root / "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf").is_file(),
                             "server_binary_exists": (model_root / "llama-build/bin/llama-server").is_file()}
    result["cuda_home"] = os.environ.get("CUDA_HOME")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(probe(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")
