"""Compile the kernels: python build.py <nvcc> [include folder ...]. Needed only after a change of the .cu or .cuh files; FunUI runs the
compiled .cubin files, so a backend needs no CUDA compiler. kernels.json records what they were made from."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ("core.cu", "prep.cu", "fragments.cuh", "mma.cuh", "packing.cuh")


def digests(names) -> dict:
    # Line endings are left out of it: a checkout may rewrite those of a text file.
    return {n: hashlib.sha256((HERE / n).read_bytes().replace(b"\r\n", b"\n") if n in SOURCES else (HERE / n).read_bytes()).hexdigest() for n in names}


def main(nvcc, *includes):
    for name in ("core", "prep"):
        subprocess.run([nvcc, "-std=c++17", "-arch=sm_120a", "-O3", "-cubin", *(f"-I{i}" for i in (HERE, *includes)), f"{name}.cu", "-o", f"{name}.cubin"],
                       check=True, cwd=HERE)
    version = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    record = HERE / "kernels.json"
    kept = json.loads(record.read_text()).get("test", {}) if record.exists() else {}         # what the steps of the self-test must make; to be made again when prep.cu or the sample changes
    record.write_text(json.dumps({"compiler": version, "sources": digests(SOURCES), "compiled": digests(("core.cubin", "prep.cubin")), "test": kept}, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
