
import shutil
import subprocess
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager

manager = KernelSpecManager()
kernels = manager.get_all_specs()

found = False

print(f"Checking {len(kernels)} registered kernels...\n")

for name, info in kernels.items():
    spec = info["spec"]
    python_exe = spec["argv"][0]
    kernel_path = info["resource_dir"]

    if not Path(python_exe).exists():
        python_exe = shutil.which(python_exe)

    print("=" * 65)
    print("KERNEL NAME:", name)
    print("DISPLAY NAME:", spec.get("display_name"))
    print("KERNEL LOCATION:", kernel_path)
    print("PYTHON LOCATION:", python_exe)

    if not python_exe:
        print("Python executable not found")
        continue

    code = """
import sys
print("PYTHON:", sys.executable)

try:
    import torch
    print("PYTORCH:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA VERSION:", torch.version.cuda)
except Exception as e:
    print("TORCH ERROR:", e)
"""

    try:
        result = subprocess.run(
            [python_exe, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            env=None
        )

        print(result.stdout)

        if "CUDA: True" in result.stdout:
            found = True
            print("\n>>> CUDA ENABLED KERNEL FOUND <<<")
            print("USE THIS KERNEL:", spec.get("display_name"))
            print("VENV PYTHON:", python_exe)

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 65)

if not found:
    print("No CUDA-enabled registered kernel found.")
