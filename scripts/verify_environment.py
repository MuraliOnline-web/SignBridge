import sys
import os
import importlib.util
from pathlib import Path

def print_status(component, status, msg=""):
    color = "\033[92m" if status else "\033[91m"
    status_str = "PASS" if status else "FAIL"
    reset = "\033[0m"
    print(f"[{color}{status_str}{reset}] {component}: {msg}")

def verify_environment():
    print("=== Environment Verification ===")
    all_passed = True
    
    # 1. Python version
    py_ver = sys.version_info
    py_pass = (py_ver.major == 3 and py_ver.minor == 11 and py_ver.micro == 9)
    print_status("Python Version", py_pass, f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} (Requires 3.11.9)")
    all_passed = all_passed and py_pass
    
    # 2. Packages
    packages = ["torch", "mediapipe", "cv2", "numpy", "pandas", "yaml", "pydantic", "tqdm", "tensorboard", "sklearn", "matplotlib"]
    for pkg in packages:
        spec = importlib.util.find_spec(pkg)
        print_status(f"Package '{pkg}'", spec is not None, "Installed" if spec else "Missing")
        all_passed = all_passed and (spec is not None)
        
    # 3. Torch & CUDA
    if importlib.util.find_spec("torch"):
        import torch
        cuda_avail = torch.cuda.is_available()
        print_status("CUDA Available", cuda_avail, torch.cuda.get_device_name(0) if cuda_avail else "No GPU detected")
        
    # 4. Directories
    dirs = ["data", "configs", "logs", "outputs", "saved_models", "src", "tests", "scripts"]
    for d in dirs:
        exists = Path(d).exists()
        print_status(f"Directory '{d}'", exists, "Found" if exists else "Missing")
        all_passed = all_passed and exists
        
    print("\nOverall Status:", "READY" if all_passed else "ATTENTION REQUIRED")
    sys.exit(0 if all_passed else 1)

if __name__ == "__main__":
    verify_environment()
