#!/usr/bin/env python3
"""Compile the hand-written GPU kernel texts as CUDA, on a machine with no GPU (packet FX-CUDA, ONE_MIND 3.4.5.5).

What it checks: every text rt::gpu_kernel would hand mx::fast::cuda_kernel compiles under NVRTC with MLX's own
options, and the PTX of a fixed-point kernel (rt_fx_*) holds no floating-point instruction. What it cannot check:
the bits. Those are the suites on a CUDA device (scripts/kaggle/kaggle0.py, KAGGLE0_MODE=math).

Needs: OM_MLX_ROOT (MLX's CPU C++ library, as native/rt/tests/run_tests.sh takes it), OM_MLX_SRC (a checkout of
MLX at the same version, for mlx/backend/cuda/device/*.cuh), and NVRTC_SITE, a directory made by
    pip install --target $NVRTC_SITE nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12
Usage: scripts/fx/cuda_text_check.py [--per-kernel N | --all] [--work DIR]
By default the first, the last and N - 2 evenly spaced distinct texts of each kernel are compiled (N = 4): a
kernel's texts differ only in their template constants.

Provenance: written in this repository (2026-12-23, packet FX-CUDA). No source counterpart.
"""
import ctypes, glob, hashlib, os, re, subprocess, sys, tempfile

SUITES = ["test_mlx_pmath", "test_mlx_exact_qmv", "test_mlx_fx_qmv", "test_mlx_fx_ops", "test_mlx_fx_attn",
          "test_mlx_fx_gdn", "test_mlx_cuda_rows"]
FLOAT_INSN = re.compile(r"^\s*([a-z0-9_.]*\.f(?:16|32|64))\b", re.M)


def need(name):
    v = os.environ.get(name)
    if not v or not os.path.isdir(v):
        sys.exit(f"cuda_text_check: {name} is unset or not a directory (see this file's header)")
    return v


def main():
    args = sys.argv[1:]
    per = None if "--all" in args else int(args[args.index("--per-kernel") + 1]) if "--per-kernel" in args else 4
    work = args[args.index("--work") + 1] if "--work" in args else tempfile.mkdtemp(prefix="cuda-text-")
    root, src, site = need("OM_MLX_ROOT"), need("OM_MLX_SRC"), need("NVRTC_SITE")
    lab = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dump = os.path.join(work, "dump")
    os.makedirs(dump, exist_ok=True)
    for t in SUITES:
        exe = os.path.join(work, t)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O1", "-pthread", "-DRT_TESTING",
                        "-DRT_KERNEL_TEXT_CHECK", "-DRT_HAVE_MLX_EXECUTOR", "-DRT_MLX_DEVICE_CUDA", "-Inative/rt",
                        "-Inative/rt/tests", "-isystem", root + "/include", f"native/rt/tests/{t}.cpp",
                        "native/rt/tests/cuda_text_dump.cpp", "-L" + root + "/lib", "-lmlx",
                        "-Wl,-rpath," + root + "/lib", "-o", exe], cwd=lab, check=True)
        # The suite's own verdict is void here (the stand-in returns zeros); only a crash before any text matters.
        subprocess.run([exe], env=dict(os.environ, RT_CUDA_DUMP=dump), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    texts = {}
    for f in glob.glob(dump + "/*.cu"):
        kernel, n = os.path.basename(f).rsplit(".", 2)[:2]
        texts.setdefault(kernel, {}).setdefault(hashlib.sha256(open(f, "rb").read()).hexdigest(), (int(n), f))
    if not texts:
        sys.exit("cuda_text_check: the suites wrote no kernel text")
    libs = glob.glob(site + "/nvidia/cuda_nvrtc/lib/libnvrtc.so*")
    if not libs:
        sys.exit(f"cuda_text_check: no libnvrtc.so under {site}/nvidia/cuda_nvrtc/lib")
    nvrtc = ctypes.CDLL(sorted(libs)[0])
    opts = ["--device-as-default-execution-space", "--gpu-architecture=compute_75",
            f"--include-path={site}/nvidia/cuda_runtime/include", f"--include-path={site}/nvidia/cuda_cccl/include",
            f"--include-path={src}"]
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    failed = 0
    for kernel in sorted(texts):
        files = [f for _, f in sorted(texts[kernel].values())]
        if per is not None and len(files) > per:
            files = [files[round(i * (len(files) - 1) / (per - 1))] for i in range(per)] if per > 1 else files[:1]
        floats, bad = set(), []
        for f in files:
            prog, n = ctypes.c_void_p(), ctypes.c_size_t()
            nvrtc.nvrtcCreateProgram(ctypes.byref(prog), open(f, "rb").read(), os.path.basename(f).encode(), 0, None, None)
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
            if rc != 0:
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
                log = ctypes.create_string_buffer(n.value)
                nvrtc.nvrtcGetProgramLog(prog, log)
                bad.append((f, log.value.decode(errors="replace")))
            else:
                nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n))
                ptx = ctypes.create_string_buffer(n.value)
                nvrtc.nvrtcGetPTX(prog, ptx)
                floats |= set(FLOAT_INSN.findall(ptx.value.decode()))
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        integer_only = kernel.startswith("rt_fx_")
        ok = not bad and not (integer_only and floats)
        failed += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} {kernel}: {len(files)} of {len(texts[kernel])} distinct texts compiled"
              f"{', float instructions ' + (' '.join(sorted(floats)) or 'none') if integer_only else ''}")
        for f, log in bad:
            print(f"  {f}\n    " + "\n    ".join(log.splitlines()[:12]))
    print(f"cuda_text_check: {len(texts)} kernels, {failed} failed (texts in {dump})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
