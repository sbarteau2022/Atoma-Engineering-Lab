// Provenance: written in this repository (2026-12-23, packet FX-CUDA, ONE_MIND.md 3.4.5.5). No source counterpart.
//
// Not a test and not part of any served build. scripts/fx/cuda_text_check.py links this file into the MLX math
// suites, built with -DRT_KERNEL_TEXT_CHECK -DRT_MLX_DEVICE_CUDA against MLX's CPU library, so that every op takes
// its kernel path and calls this stand-in for mx::fast::cuda_kernel. The stand-in writes the source MLX 0.32.5
// would hand NVRTC (mlx/backend/cuda/custom_kernel.cpp, build_kernel: the default header, our header, the
// signature from the inputs' dtypes, the template arguments as constexpr, the body) to
// $RT_CUDA_DUMP/<kernel>.<n>.cu and returns zeros, so the suites' comparisons fail by design: only the texts are
// the result. The script then compiles them with NVRTC, which needs no GPU.
// Without MLX's headers (RT_HAVE_MLX_EXECUTOR unset, the gate's syntax pass) the file is empty.
#if defined(RT_HAVE_MLX_EXECUTOR)
#include <mlx/fast.h>
#include <mlx/mlx.h>
#include <cstdlib>
#include <fstream>
#include <map>
namespace mx = mlx::core;
static const char* ctype(mx::Dtype d) {
    switch (d.val()) {
        case mx::Dtype::Val::bool_: return "bool"; case mx::Dtype::Val::int8: return "int8_t";
        case mx::Dtype::Val::int16: return "int16_t"; case mx::Dtype::Val::int32: return "int32_t";
        case mx::Dtype::Val::int64: return "int64_t"; case mx::Dtype::Val::uint8: return "uint8_t";
        case mx::Dtype::Val::uint16: return "uint16_t"; case mx::Dtype::Val::uint32: return "uint32_t";
        case mx::Dtype::Val::uint64: return "uint64_t"; case mx::Dtype::Val::float16: return "__half";
        case mx::Dtype::Val::bfloat16: return "__nv_bfloat16"; case mx::Dtype::Val::float32: return "float";
        default: return "double";
    }
}
namespace mlx::core::fast {
CustomKernelFunction cuda_kernel(const std::string& name, const std::vector<std::string>& in_names,
                                 const std::vector<std::string>& out_names, const std::string& source,
                                 const std::string& header, bool, int) {
    return [=](const std::vector<array>& inputs, const std::vector<Shape>& oshapes, const std::vector<Dtype>& odt,
               std::tuple<int, int, int>, std::tuple<int, int, int>,
               std::vector<std::pair<std::string, TemplateArg>> targs, std::optional<float>, bool, StreamOrDevice) {
        static std::map<std::string, int> seen;
        std::string k = "#include \"mlx/backend/cuda/device/utils.cuh\"\n\n#include <cooperative_groups.h>\n\n";
        k += header;
        k += "namespace mlx::core::cu {\n\nnamespace cg = cooperative_groups;\n\n__global__ void " + name + "(\n";
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& n = in_names[i];
            k += std::string("    const ") + ctype(inputs[i].dtype()) + "* " + n + ",\n";
            if (inputs[i].ndim() > 0) {
                if (source.find(n + "_shape") != std::string::npos) k += "    const __grid_constant__ Shape " + n + "_shape,\n";
                if (source.find(n + "_strides") != std::string::npos) k += "    const __grid_constant__ Strides " + n + "_strides,\n";
                if (source.find(n + "_ndim") != std::string::npos) k += "    const __grid_constant__ int " + n + "_ndim,\n";
            }
        }
        for (size_t i = 0; i < out_names.size(); ++i)
            k += std::string("    ") + ctype(odt[i]) + "* " + out_names[i] + (i + 1 < out_names.size() ? ",\n" : ") {\n");
        for (const auto& [n, a] : targs) {
            if (std::holds_alternative<int>(a)) k += "  constexpr int " + n + " = " + std::to_string(std::get<int>(a)) + ";\n";
            else if (std::holds_alternative<bool>(a)) k += "  constexpr bool " + n + " = " + (std::get<bool>(a) ? "true" : "false") + ";\n";
            else k += "  using " + n + " = " + ctype(std::get<Dtype>(a)) + ";\n";
        }
        k += "\n" + source + "\n}\n\n} // namespace mlx::core::cu\n";
        const char* dir = std::getenv("RT_CUDA_DUMP");
        std::ofstream(std::string(dir ? dir : ".") + "/" + name + "." + std::to_string(seen[name]++) + ".cu") << k;
        std::vector<array> out;
        for (size_t i = 0; i < oshapes.size(); ++i) out.push_back(zeros(oshapes[i], odt[i], Device(Device::cpu)));
        return out;
    };
}
}  // namespace mlx::core::fast
#endif  // RT_HAVE_MLX_EXECUTOR
