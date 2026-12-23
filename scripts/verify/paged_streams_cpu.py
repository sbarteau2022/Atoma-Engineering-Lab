#!/usr/bin/env python3
"""The text of the paged attention kernels, run on a CPU: paged_sdpa_streams against paged_sdpa.

Provenance: written in this repository (2026-12-22, packet ATT). No source counterpart.

No cloud host compiles Metal. This builds native/rt/rt_paged_sdpa.cpp with mx::fast::metal_kernel replaced by a
function that compiles each kernel's body as C++ and runs its threadgroups one lane at a time in lockstep, with simd
operations and barriers as the points where lanes meet. Then it runs test_streams of
native/rt/tests/test_paged_sdpa.cpp, on the real layer 3 of the checkpoint. It shows that the index arithmetic, the
host code and the refusals are right and that both kernels do the same arithmetic in the same order. It does not show
that Metal compiles the text or that Metal's bits are equal: native/rt/tests/run_paged_sdpa_tests.sh does, on a Mac.

    paged_streams_cpu.py <mlx root> <model.safetensors> [work dir]
"""
import pathlib
import re
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
RT = REPO / "native/rt"

SHIM = r"""
#include <ucontext.h>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "mlx/mlx.h"
namespace shim {
struct uint3 { unsigned x, y, z; };
struct Lane { ucontext_t at; std::vector<char> stack = std::vector<char>(65536); bool done; };
inline ucontext_t home;
inline std::vector<std::unique_ptr<Lane>> lanes;
inline int now, group_size;
inline std::vector<int> parity;
inline std::vector<float> slot[2];
inline std::function<void(int)> body;
inline void meet() { swapcontext(&lanes[size_t(now)]->at, &home); }
inline void enter() { body(now); lanes[size_t(now)]->done = true; swapcontext(&lanes[size_t(now)]->at, &home); }
template <class F> float across(float v, F f) {
    const int me = now, base = me / 32 * 32;
    const int p = parity[size_t(me)] ^= 1;
    slot[p][size_t(me)] = v;
    meet();
    float r = slot[p][size_t(base)];
    for (int i = 1; i < 32; ++i) r = f(r, slot[p][size_t(base + i)]);
    return r;
}
inline void run_group(int n) {
    group_size = n;
    while (int(lanes.size()) < n) lanes.push_back(std::make_unique<Lane>());
    parity.assign(size_t(n), 0);
    slot[0].assign(size_t(n), 0.f);
    slot[1].assign(size_t(n), 0.f);
    for (int i = 0; i < n; ++i) {
        Lane& l = *lanes[size_t(i)];
        l.done = false;
        getcontext(&l.at);
        l.at.uc_stack.ss_sp = l.stack.data();
        l.at.uc_stack.ss_size = l.stack.size();
        l.at.uc_link = nullptr;
        makecontext(&l.at, enter, 0);
    }
    for (bool any = true; any;) {
        any = false;
        for (now = 0; now < n; ++now)
            if (!lanes[size_t(now)]->done) { swapcontext(&home, &lanes[size_t(now)]->at); any = true; }
    }
}
using Args = std::map<std::string, int>;
struct Call { const std::vector<mlx::core::array>& in; std::vector<mlx::core::array>& out; uint3 grid, group; Args t; };
inline std::map<std::string, std::function<void(Call&)>>& bodies() { static std::map<std::string, std::function<void(Call&)>> b; return b; }
// The kernels' launches, counted by name.
inline std::map<std::string, int>& launches() { static std::map<std::string, int> n; return n; }
inline mlx::core::fast::CustomKernelFunction metal_kernel(const std::string& name, const std::vector<std::string>&,
        const std::vector<std::string>&, const std::string& source, const std::string& header = "", bool = true, bool = false) {
    if (FILE* f = std::getenv("SHIM_DUMP") ? std::fopen((std::string(std::getenv("SHIM_DUMP")) + "/" + name).c_str(), "w") : nullptr) {
        std::fprintf(f, "%s\n//BODY\n%s", header.c_str(), source.c_str());
        std::fclose(f);
    }
    return [name](const std::vector<mlx::core::array>& in, const std::vector<mlx::core::Shape>& shapes,
                  const std::vector<mlx::core::Dtype>& types, std::tuple<int, int, int> grid, std::tuple<int, int, int> group,
                  std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>> templ, std::optional<float>, bool,
                  mlx::core::StreamOrDevice) {
        std::vector<mlx::core::array> ins, out;
        for (const auto& a : in) ins.push_back(mlx::core::contiguous(a));
        mlx::core::eval(ins);
        for (size_t i = 0; i < shapes.size(); ++i) out.push_back(mlx::core::full(shapes[i], mlx::core::array(NAN, types[i])));
        for (auto& a : out) a = mlx::core::contiguous(a);
        mlx::core::eval(out);
        Args t;
        for (const auto& [k, v] : templ) {
            if (auto* i = std::get_if<int>(&v)) t[k] = *i;
            else if (auto* b = std::get_if<bool>(&v)) t[k] = *b;
        }
        const auto u = [](std::tuple<int, int, int> x) { return uint3{unsigned(std::get<0>(x)), unsigned(std::get<1>(x)), unsigned(std::get<2>(x))}; };
        Call c{ins, out, u(grid), u(group), t};
        ++launches()[name];
        const auto it = bodies().find(name);
        if (it == bodies().end()) throw std::runtime_error("shim: kernel " + name + " has no body here");
        it->second(c);
        return out;
    };
}
}  // namespace shim
"""

KERNELS = {
    "rt_paged_sdpa_vector": (["q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"], ["out"], {}),
    "rt_paged_sdpa_vector_2pass_1": (["q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"],
                                     ["partials", "sums", "maxs"], {"TK": 4, "BLOCKS": 64}),
    "rt_paged_sdpa_vector_2pass_2": (["partials", "sums", "maxs"], ["out"], {"BLOCKS": 64}),
}
for solo in ("rt_paged_sdpa_vector", "rt_paged_sdpa_vector_2pass_1"):
    KERNELS[solo + "_streams"] = (*KERNELS[solo][:2], {**KERNELS[solo][2], "KVH": 2, "GQA": 4})


def body_cpp(name, text):
    """One function a kernel, its template parameters taken from the call (they are constants in Metal)."""
    header, body = text.split("//BODY\n")
    ins, outs, extra = KERNELS[name]
    ctype = {"meta": "unsigned", "block_table": "unsigned", "scale": "float", "sums": "float", "maxs": "float"}
    arrays = "".join(f"const {ctype.get(n, 'T')}* {n} = c.in[{i}].data<{ctype.get(n, 'T')}>();\n" for i, n in enumerate(ins))
    arrays += "".join(f"{ctype.get(n, 'T')}* {n} = c.out[{i}].data<{ctype.get(n, 'T')}>();\n" for i, n in enumerate(outs))
    fixed = {"D": 256, "V": 256, "DO_CAUSAL": 0, **extra}
    if name == "rt_paged_sdpa_vector_2pass_2":
        fixed = {"D": 256, **extra}
    consts = "".join(f"constexpr int {k} = {v};\n" for k, v in fixed.items())
    check = "".join(f'if (c.t.at("{k}") != {v}) throw std::runtime_error("shim: {name} called with another {k}");\n'
                    for k, v in fixed.items())
    paged = "PT" in body
    return f"""
namespace k_{name} {{
using T = mlx::core::bfloat16_t;
{header if name.endswith('vector') else ''}
template <int PT> void groups(shim::Call& c) {{
{arrays}
{consts}
{check}
shim::uint3 n{{c.grid.x / c.group.x, c.grid.y / c.group.y, c.grid.z / c.group.z}};
if (n.x * c.group.x != c.grid.x || n.y * c.group.y != c.grid.y || n.z * c.group.z != c.grid.z) throw std::runtime_error("shim: grid");
for (unsigned gz = 0; gz < n.z; ++gz) for (unsigned gy = 0; gy < n.y; ++gy) for (unsigned gx = 0; gx < n.x; ++gx) {{
shim::body = [&](int lane) {{
const shim::uint3 threadgroup_position_in_grid{{gx, gy, gz}}, threadgroups_per_grid = n, threads_per_threadgroup = c.group;
const shim::uint3 thread_position_in_threadgroup{{unsigned(lane) % c.group.x, unsigned(lane) / c.group.x % c.group.y, unsigned(lane) / c.group.x / c.group.y}};
const uint thread_index_in_simdgroup = unsigned(lane) % 32, simdgroup_index_in_threadgroup = unsigned(lane) / 32;
(void)threadgroups_per_grid; (void)threads_per_threadgroup; (void)thread_position_in_threadgroup; (void)simdgroup_index_in_threadgroup; (void)threadgroup_position_in_grid; (void)thread_index_in_simdgroup;
{body}
}};
shim::run_group(int(c.group.x * c.group.y * c.group.z));
}}
}}
const bool made = [] {{ shim::bodies()["{name}"] = [](shim::Call& c) {{
  {'const int pt = c.t.at("PT"); if (pt == 16) groups<16>(c); else if (pt == 256) groups<256>(c); else throw std::runtime_error("shim: page size");' if paged else 'groups<0>(c);'}
}}; return true; }}();
}}
"""


PRELUDE = r"""
#define METAL_FUNC inline
#define device
#define thread
#define threadgroup static
using shim::uint3;
namespace mem_flags { enum { mem_threadgroup }; }
namespace msl { inline float exp(float x) { return std::exp(x); } }
#define fast msl
inline float simd_sum(float v) { return shim::across(v, [](float a, float b) { return a + b; }); }
inline float simd_max(float v) { return shim::across(v, [](float a, float b) { return a > b ? a : b; }); }
inline void threadgroup_barrier(int) { shim::meet(); }
using std::max;
"""


def main():
    mlx, model = sys.argv[1:3]
    work = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    source = (RT / "rt_paged_sdpa.cpp").read_text()
    # A pipeline's maximum is read from Metal. Here it is given: every ordered reduction fits, or, with
    # SHIM_MAX=64, only half the query heads of a first pass do, so its launches are tiled.
    source, n = re.subn(r"PagedPipelineMax pipeline_maximum\(\s*const char\* site, const mx::fast::CustomKernelFunction&,"
                        r".*?\n}\n",
                        "PagedPipelineMax pipeline_maximum(const char* site, const mx::fast::CustomKernelFunction&, "
                        "const std::vector<mx::array>&, const std::vector<mx::Shape>&, const std::vector<mx::Dtype>&, "
                        "const std::vector<std::pair<std::string, mx::fast::TemplateArg>>&) {\n"
                        "    const char* m = std::getenv(\"SHIM_MAX\");\n"
                        "    return {site, m && std::string(site) == \"vec2p1_streams\" ? std::atoi(m) : 1024};\n}\n",
                        source, flags=re.S)
    assert n == 1, "rt_paged_sdpa.cpp: the pipeline maximum of a build without Metal is not where it was"
    if len(sys.argv) > 4:  # a planted fault: old=new
        old, new = sys.argv[4].split("=>")
        assert old in source, old
        source = source.replace(old, new)
    (work / "kernels.cpp").write_text(source.replace("mx::fast::metal_kernel(", "shim::metal_kernel("))
    flags = ["clang++", "-std=c++20", "-O2", "-Wno-everything", "-DRT_HAVE_MLX_EXECUTOR", f"-I{RT}", f"-I{work}", "-isystem", f"{mlx}/include"]
    link = [f"-L{mlx}/lib", "-lmlx", f"-Wl,-rpath,{mlx}/lib"]
    (work / "shim.h").write_text(SHIM)
    calls = "\n".join(f"    {{ (void){fn}(); }}" for fn in
                      ("vec1_kernel", "vec2p1_kernel", "vec2p2_kernel", "vec1_streams_kernel", "vec2p1_streams_kernel"))
    (work / "dump.cpp").write_text('#include "shim.h"\n#include "kernels.cpp"\n'
                                   f"namespace rt {{ void dump() {{\n{calls}\n}} }}\nint main() {{ rt::dump(); }}\n")
    subprocess.run([*flags, str(work / "dump.cpp"), *link, "-o", str(work / "dump")], check=True)
    (work / "text").mkdir(exist_ok=True)
    subprocess.run([str(work / "dump")], check=True, env={"SHIM_DUMP": str(work / "text")})
    text = {n: (work / "text" / n).read_text() for n in KERNELS}
    header = text["rt_paged_sdpa_vector"].split("//BODY\n")[0]
    bodies = "".join(body_cpp(n, t) for n, t in text.items())
    bodies = bodies.replace(header, "")
    (work / "bodies.cpp").write_text('#include "shim.h"\nusing uint = unsigned; using ulong = unsigned long;\n'
                                     + PRELUDE + header + bodies)
    test = (RT / "tests/test_paged_sdpa.cpp").read_text()
    names = "to_bf16_bits|expect_throws_containing|expect_true|load_real_qwen35_layer3|test_streams"
    pick = []
    for want in ("expect_true", "expect_throws_containing", "to_bf16_bits", "RealLayer3Tensors", "load_real_qwen35_layer3", "test_streams"):
        m = re.search(rf"^(?:[^\n/ ][^\n]*)\b{want}\b[^;]*?{{.*?^}};?\n", test, flags=re.S | re.M)
        assert m, f"test_paged_sdpa.cpp: {want} is not there"
        pick.append(m.group(0))
    (work / "main.cpp").write_text(
        '#include <functional>\n#include <cstring>\n#include "shim.h"\n#include "rt_paged_sdpa.h"\nnamespace mx = mlx::core;\nint g_failed = 0;\n'
        + "\n".join(pick) + r"""
int main(int, char** argv) {
    const auto t = load_real_qwen35_layer3(argv[1], 4300);
    test_streams(t, "applegpu_g13g", {{33, 16}, {100, 15, 17, 0}, {4100, 4095, 40, 4096}, {1}}, 16);
    test_streams(t, "applegpu_g13g", {{300, 255, 256, 257}}, 256);
    for (const auto& [name, n] : shim::launches()) std::printf("  %4d launches of %s\n", n, name.c_str());
    std::printf(g_failed ? "FAILED: %d\n" : "paged streams on the CPU: PASS\n", g_failed);
    return g_failed != 0;
}
""")
    (work / "lib.cpp").write_text('#include "shim.h"\n#include "kernels.cpp"\n')
    for f in ("bodies", "main", "lib"):
        subprocess.run([*flags, "-c", str(work / f"{f}.cpp"), "-o", str(work / f"{f}.o")], check=True)
    subprocess.run(["clang++", *(str(work / f"{f}.o") for f in ("bodies", "main", "lib")), *link, "-o", str(work / "run")], check=True)
    sys.exit(subprocess.run([str(work / "run"), model]).returncode)


if __name__ == "__main__":
    main()
