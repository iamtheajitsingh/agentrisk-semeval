import csv
import shutil
import subprocess

try:
    import torch
except ImportError:
    torch = None


def hardware():
    available = bool(torch and torch.cuda.is_available())
    info = {
        "torch": torch.__version__ if torch else None,
        "cuda": available,
        "cuda_runtime": torch.version.cuda if torch else None,
    }
    if available:
        p = torch.cuda.get_device_properties(0)
        info.update(name=p.name, vram=p.total_memory, capability=list(torch.cuda.get_device_capability()),
                    bf16_supported=torch.cuda.is_bf16_supported())
    elif shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,compute_cap",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            name, mib, capability = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
            info.update(name=name, vram=int(mib)*1024**2, capability=capability)
    return info
