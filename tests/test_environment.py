"""
Environment Verification Script.
Validates:
1. Python version (>= 3.12)
2. Project directory structure and init files
3. Core scientific & machine learning package imports
4. PyTorch installation, CUDA acceleration, and tensor operations on GPU
"""

import sys
import os
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Set local Matplotlib cache directory
mpl_dir = PROJECT_ROOT / "logs" / ".matplotlib"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))


def check_python_version() -> bool:
    print("=" * 60)
    print("1. CHECKING PYTHON VERSION")
    print("=" * 60)
    v = sys.version_info
    print(f"Python executable: {sys.executable}")
    print(f"Python version:    {v.major}.{v.minor}.{v.micro} ({sys.platform})")
    if v.major == 3 and v.minor >= 12:
        print("[PASS] Python version >= 3.12 verified.\n")
        return True
    else:
        print(f"[FAIL] Unexpected Python version {v.major}.{v.minor}. Expected >= 3.12.\n")
        return False


def check_directory_structure() -> bool:
    print("=" * 60)
    print("2. CHECKING PROJECT DIRECTORY STRUCTURE")
    print("=" * 60)
    required_dirs = [
        "config",
        "data/raw",
        "data/processed",
        "data/benchmarks",
        "src/acquisition",
        "src/signal_processing",
        "src/models",
        "src/clinical_prediction",
        "src/xai",
        "src/clinical_nlp",
        "src/semantic_comm",
        "src/transport",
        "src/database",
        "dashboard",
        "tests",
        "notebooks",
        "logs",
    ]
    all_ok = True
    for rel_path in required_dirs:
        dir_path = PROJECT_ROOT / rel_path
        if dir_path.is_dir():
            print(f"  [OK] Directory exists: {rel_path}")
        else:
            print(f"  [MISSING] Directory:   {rel_path}")
            all_ok = False

    required_inits = [
        "config/__init__.py",
        "src/__init__.py",
        "src/acquisition/__init__.py",
        "src/signal_processing/__init__.py",
        "src/models/__init__.py",
        "src/clinical_prediction/__init__.py",
        "src/xai/__init__.py",
        "src/clinical_nlp/__init__.py",
        "src/semantic_comm/__init__.py",
        "src/transport/__init__.py",
        "src/database/__init__.py",
        "dashboard/__init__.py",
        "tests/__init__.py",
    ]
    for rel_path in required_inits:
        init_path = PROJECT_ROOT / rel_path
        if init_path.is_file():
            print(f"  [OK] Package init:     {rel_path}")
        else:
            print(f"  [MISSING] File:        {rel_path}")
            all_ok = False

    if all_ok:
        print("[PASS] All required directories and __init__.py files are present.\n")
    else:
        print("[FAIL] Missing directories or package files.\n")
    return all_ok


def check_package_imports() -> bool:
    print("=" * 60)
    print("3. CHECKING PACKAGE IMPORTS")
    print("=" * 60)
    packages = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("plotly", "plotly"),
        ("streamlit", "streamlit"),
        ("pydantic", "pydantic"),
        ("pydantic_settings", "pydantic-settings"),
        ("wfdb", "wfdb"),
        ("sklearn", "scikit-learn"),
    ]
    all_ok = True
    for mod_name, disp_name in packages:
        try:
            mod = __import__(mod_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  [OK] {disp_name:<20} version: {version}")
        except ImportError as e:
            print(f"  [FAIL] {disp_name:<18} not installed ({e})")
            all_ok = False

    if all_ok:
        print("[PASS] All required scientific & ML packages imported successfully.\n")
    else:
        print("[FAIL] One or more package imports failed.\n")
    return all_ok


def check_pytorch_cuda() -> bool:
    print("=" * 60)
    print("4. CHECKING PYTORCH & CUDA ACCELERATION")
    print("=" * 60)
    try:
        import torch
        print(f"  PyTorch Version:      {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"  CUDA Available:       {cuda_avail}")

        if not cuda_avail:
            print("  [ERROR] torch.cuda.is_available() returned False!")
            print("  PyTorch was built without CUDA or the CUDA driver is not recognized.")
            return False

        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        print(f"  CUDA Device Count:    {device_count}")
        print(f"  GPU Device Name:      {device_name}")
        print(f"  Compute Capability:   {capability[0]}.{capability[1]}")
        print(f"  CUDA Runtime Version: {torch.version.cuda}")

        # Execute small CUDA tensor operation
        print("\n  Executing small CUDA tensor matrix multiplication test...")
        a = torch.randn(100, 100, device="cuda")
        b = torch.randn(100, 100, device="cuda")
        c = torch.matmul(a, b)
        torch.cuda.synchronize()

        assert c.is_cuda, "Result tensor is not on CUDA device!"
        assert c.shape == (100, 100), f"Unexpected tensor shape {c.shape}"
        print(f"  [PASS] CUDA tensor operation succeeded on {device_name} (Shape: {c.shape}).\n")
        return True

    except ImportError as e:
        print(f"  [FAIL] PyTorch is not installed: {e}\n")
        return False
    except Exception as e:
        print(f"  [FAIL] CUDA error occurred: {e}\n")
        return False


def main():
    py_ok = check_python_version()
    dir_ok = check_directory_structure()
    pkg_ok = check_package_imports()
    cuda_ok = check_pytorch_cuda()

    print("=" * 60)
    print("ENVIRONMENT VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"  Python Version:     {'PASSED' if py_ok else 'FAILED'}")
    print(f"  Directory Layout:   {'PASSED' if dir_ok else 'FAILED'}")
    print(f"  Core Dependencies:  {'PASSED' if pkg_ok else 'FAILED'}")
    print(f"  PyTorch & CUDA:     {'PASSED' if cuda_ok else 'FAILED'}")
    print("=" * 60)

    if py_ok and dir_ok and pkg_ok and cuda_ok:
        print("ALL VERIFICATIONS PASSED SUCCESSFULLY.")
        sys.exit(0)
    else:
        print("SOME VERIFICATIONS FAILED. SEE DETAILS ABOVE.")
        sys.exit(1)


if __name__ == "__main__":
    main()
