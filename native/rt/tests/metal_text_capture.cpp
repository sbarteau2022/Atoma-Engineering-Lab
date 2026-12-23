// Provenance: written in this repository (2026-12-23, thread "Audit the repo and README adversarially").
//
// Records the Metal text of every custom kernel the MLX suites launch, on a machine with no Metal. Linked into a
// suite with -Wl,--wrap on mlx::core::fast::metal_kernel (run_metal_text.sh), it stands between our call sites and
// MLX: the real metal_kernel still builds the text (its generated signature, address spaces, template arguments and
// attributes), called through mlx::core::export_function (its callback form), the one way MLX builds a Metal kernel without a Metal
// device. The call is verbose, so MLX prints the text; it is written to RT_METAL_TEXT_DIR and the call returns zeros.
//
// So a suite linked with this proves nothing about values: its checks fail on the zeros and its exit code is not
// read. What it yields is the exact text MLX would hand to Apple's compiler, for the shapes and settings the suite
// covers, which scripts/ci/metal_compile.sh compiles on a Mac.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/export.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

#define RT_METAL_KERNEL_SYMBOL                                                                                      \
    "_ZN3mlx4core4fast12metal_kernelERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt6vectorIS7_SaIS7_"   \
    "EESE_S9_S9_bbRKNS1_14CompileOptionsE"

using Names = std::vector<std::string>;
mx::fast::CustomKernelFunction real_metal_kernel(const std::string&, const Names&, const Names&, const std::string&,
                                                 const std::string&, bool, bool, const mx::fast::CompileOptions&)
    asm("__real_" RT_METAL_KERNEL_SYMBOL);
mx::fast::CustomKernelFunction wrap_metal_kernel(const std::string&, const Names&, const Names&, const std::string&,
                                                 const std::string&, bool, bool, const mx::fast::CompileOptions&)
    asm("__wrap_" RT_METAL_KERNEL_SYMBOL);

// `printed` is what MLX prints for a verbose call: the text between a line of three backquotes and the next.
static void write_text(const std::string& kernel, const std::string& printed) {
    const char* dir = std::getenv("RT_METAL_TEXT_DIR");
    if (!dir) throw std::runtime_error("metal text capture: RT_METAL_TEXT_DIR is unset");
    const std::string open = "```\n", mark = "[[kernel]] void ";
    const auto a = printed.find(open), b = printed.rfind("\n```");
    if (a == std::string::npos || b == std::string::npos || b < a + open.size())
        throw std::logic_error("metal text capture: MLX printed no text for " + kernel);
    const std::string text = printed.substr(a + open.size(), b - (a + open.size())) + "\n";
    const auto n = text.find(mark);
    const auto e = n == std::string::npos ? n : text.find('(', n);
    if (e == std::string::npos) throw std::logic_error("metal text capture: no kernel function in " + kernel);
    // One kernel name can hold several bodies (a planted fault, a changed arm), so the name carries the text's hash.
    char tail[32];
    std::snprintf(tail, sizeof tail, ".%016zx", std::hash<std::string>{}(text));
    const std::string path =
        std::string(dir) + "/" + text.substr(n + mark.size(), e - (n + mark.size())) + tail + ".metal";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("metal text capture: cannot write " + path);
}

mx::fast::CustomKernelFunction wrap_metal_kernel(const std::string& name, const Names& in_names,
                                                 const Names& out_names, const std::string& source,
                                                 const std::string& header, bool contiguous, bool atomic,
                                                 const mx::fast::CompileOptions& options) {
    const auto kernel = real_metal_kernel(name, in_names, out_names, source, header, contiguous, atomic, options);
    return [kernel, name](const std::vector<mx::array>& inputs, const std::vector<mx::Shape>& shapes,
                          const std::vector<mx::Dtype>& dtypes, std::tuple<int, int, int> grid,
                          std::tuple<int, int, int> group,
                          const std::vector<std::pair<std::string, mx::fast::TemplateArg>>& templ,
                          std::optional<float> init, bool, mx::StreamOrDevice) {
        std::ostringstream printed;
        {
            struct Redirect {
                std::streambuf* old;
                explicit Redirect(std::ostream& to) : old(std::cout.rdbuf(to.rdbuf())) {}
                ~Redirect() { std::cout.rdbuf(old); }
            } const redirect(printed);
            mx::export_function(
                [](const mx::ExportCallbackInput&) {},
                [&](const std::vector<mx::array>& in) {
                    return kernel(in, shapes, dtypes, grid, group, templ, init, /*verbose=*/true, mx::Device::gpu);
                },
                inputs);
        }
        write_text(name, printed.str());
        std::vector<mx::array> zeros;
        for (size_t i = 0; i < shapes.size(); ++i) zeros.push_back(mx::zeros(shapes[i], dtypes[i]));
        return zeros;
    };
}
