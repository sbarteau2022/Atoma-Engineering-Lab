// Provenance: packet T-K1, ONE_MIND.md §8.4.12.
//
// Reads scripts/verify/torus_kernel_vectors.txt and requires every z, s, w,
// wv and every readout raw from the Metal pipeline to equal the file. The
// caller is native/rt/tests/run_torus_kernel.sh.

#include "rt_torus_kernel.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string g_ctx;

[[noreturn]] void die(const std::string& msg) {
    if (g_ctx.empty()) {
        std::fprintf(stderr, "%s\n", msg.c_str());
    } else {
        std::fprintf(stderr, "%s: %s\n", g_ctx.c_str(), msg.c_str());
    }
    std::exit(1);
}

std::vector<std::string> tokens(const std::string& line) {
    std::vector<std::string> out;
    std::istringstream in(line);
    std::string word;
    while (in >> word) out.push_back(word);
    return out;
}

int64_t parse_i64(const std::string& text) {
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || errno != 0) die("not an i64: " + text);
    return static_cast<int64_t>(value);
}

double parse_f64(const std::string& text) {
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || errno != 0) die("not an f64: " + text);
    return value;
}

int parse_index(const std::string& text) {
    const int64_t value = parse_i64(text);
    if (value < 0 || value > 1000000) die("bad index " + text);
    return static_cast<int>(value);
}

struct PushSpec {
    double w;
    double p;
    double v;
};

struct Run {
    rt_torus_pipeline* pipe = nullptr;
    double eps = 0;
    std::vector<PushSpec> header_pushes;
    uint64_t push_ns = 0;
    uint64_t read_ns = 0;
    uint64_t push_n = 0;
    uint64_t read_n = 0;
    int cases = 0;
    bool saw_d1 = false;
    std::vector<int64_t> d1_after0;

    uint32_t degree = 0;
    int64_t leak_raw = 0;
    double leak = 0;
    std::vector<PushSpec> pushes;
    std::vector<int64_t> state;
    int applied = 0;
    uint32_t width = 0;

    void set_ctx() {
        g_ctx = "case degree " + std::to_string(degree) + " leak_raw " + std::to_string(leak_raw);
    }

    void start_case(uint32_t deg, int64_t leak_r, bool overflow_case) {
        degree = deg;
        leak_raw = leak_r;
        if (leak_raw == 0) {
            leak = 0.0;
        } else if (leak_raw == 2097152) {
            leak = std::ldexp(1.0, -10);
        } else {
            die("leak_raw is not 0 or 2^-10");
        }
        set_ctx();
        if (degree == 0 || degree > 32) die("degree is outside 1..=32");
        width = 2 * degree + 1;
        state.assign(static_cast<size_t>(2 * width + 2), 0);
        applied = 0;
        pushes.clear();
        if (overflow_case) {
            g_ctx += " overflow";
            pushes.push_back(PushSpec{1.5e9, 0.1, 1.0});
            pushes.push_back(PushSpec{1.5e9, 0.1, 1.0});
            pushes.push_back(PushSpec{1.5e9, 0.1, 1.0});
        } else {
            pushes = header_pushes;
        }
        if (pushes.empty()) die("the file has no pushes");
        cases += 1;
    }

    void push_at(int index, bool expect_overflow) {
        if (index < 0 || index >= static_cast<int>(pushes.size())) die("push index is outside the protocol");
        const std::vector<int64_t> before = state;
        int32_t status = -1;
        uint64_t ns = 0;
        const PushSpec& key = pushes[static_cast<size_t>(index)];
        const int32_t call = rt_torus_push(pipe, degree, leak, 1, state.data(), &key.w, &key.p, &key.v, &status, &ns);
        if (call != RT_TORUS_OK) die(std::string("push call refused: ") + rt_torus_status_name(call));
        push_ns += ns;
        push_n += 1;
        if (expect_overflow) {
            if (status != RT_TORUS_OVERFLOW || std::strcmp(rt_torus_status_name(status), "overflow") != 0) {
                die(std::string("push ") + std::to_string(index) + " status " + rt_torus_status_name(status) +
                    ", the file says overflow");
            }
            if (state != before) die("overflow push changed the state");
            return;
        }
        if (status != RT_TORUS_OK) {
            std::fprintf(stderr,
                         "case degree %u leak_raw %lld push %d overflowed earlier than the file (%s)\n",
                         degree, static_cast<long long>(leak_raw), index, rt_torus_status_name(status));
            std::exit(1);
        }
    }

    void ensure(int index) {
        while (applied <= index) {
            push_at(applied, false);
            applied += 1;
        }
    }

    void expect_words(const char* label, size_t offset, const std::vector<int64_t>& want) {
        if (offset + want.size() > state.size()) die(std::string(label) + " is longer than the state");
        for (size_t i = 0; i < want.size(); ++i) {
            if (state[offset + i] != want[i]) {
                std::fprintf(stderr,
                             "%s: %s word %zu gpu %lld file %lld\n", g_ctx.c_str(), label, i,
                             static_cast<long long>(state[offset + i]), static_cast<long long>(want[i]));
                std::exit(1);
            }
        }
    }

    std::vector<int64_t> words_from(const std::vector<std::string>& tok, size_t begin) {
        std::vector<int64_t> out;
        for (size_t i = begin; i < tok.size(); ++i) out.push_back(parse_i64(tok[i]));
        return out;
    }

    void on_state_line(const std::vector<std::string>& tok, bool unchanged) {
        if (tok.size() < 3) die("short state line");
        const int index = unchanged ? -1 : parse_index(tok[1]);
        const std::string& kind = unchanged ? tok[1] : tok[2];
        const size_t num_at = unchanged ? 2 : 3;
        if (!unchanged) ensure(index);
        if (kind == "z" || kind == "s") {
            const std::vector<int64_t> got = words_from(tok, num_at);
            if (got.size() != width) die(kind + " width " + std::to_string(got.size()));
            expect_words(kind.c_str(), kind == "z" ? 0 : width, got);
            return;
        }
        if (kind == "w") {
            if (tok.size() != num_at + 3) die("w line is not 'w <raw> wv <raw>'");
            if (tok[num_at + 1] != "wv") die("w line has no wv");
            const int64_t w = parse_i64(tok[num_at]);
            const int64_t wv = parse_i64(tok[num_at + 2]);
            expect_words("w", static_cast<size_t>(2 * width), std::vector<int64_t>{w, wv});
            if (!unchanged && degree == 1 && leak_raw == 0 && index == 0) {
                d1_after0 = state;
                saw_d1 = true;
            }
            return;
        }
        die("unknown state word " + kind);
    }

    void on_readout(const std::vector<std::string>& tok) {
        // readout I phase P raw R   or   readout I phase P status Overflow
        if (tok.size() != 6 || tok[2] != "phase") die("readout line is not the file's shape");
        const int index = parse_index(tok[1]);
        if (applied != index + 1) die("readout is not at the push the file names");
        const double ph = parse_f64(tok[3]);
        const std::vector<int64_t> before = state;
        int32_t status = -1;
        int64_t raw = 0;
        uint64_t ns = 0;
        const int32_t call = rt_torus_readout(pipe, degree, eps, 1, state.data(), &ph, &raw, &status, &ns);
        if (call != RT_TORUS_OK) die(std::string("readout call refused: ") + rt_torus_status_name(call));
        read_ns += ns;
        read_n += 1;
        if (state != before) die("readout changed the state");
        if (tok[4] == "raw") {
            const int64_t want = parse_i64(tok[5]);
            if (status != RT_TORUS_OK) {
                die(std::string("readout status ") + rt_torus_status_name(status) + ", the file has a raw word");
            }
            if (raw != want) {
                std::fprintf(stderr, "%s: readout %d phase %s gpu %lld file %lld\n", g_ctx.c_str(), index,
                             tok[3].c_str(), static_cast<long long>(raw), static_cast<long long>(want));
                std::exit(1);
            }
            return;
        }
        if (tok[4] == "status") {
            if (tok[5] != "Overflow" && tok[5] != "overflow") die("readout status " + tok[5] + " is not overflow");
            if (status != RT_TORUS_OVERFLOW || std::strcmp(rt_torus_status_name(status), "overflow") != 0) {
                die(std::string("readout status ") + rt_torus_status_name(status) + ", the file says overflow");
            }
            return;
        }
        die("readout line is not raw or status");
    }

    void on_push_refusal(const std::vector<std::string>& tok) {
        // push I status overflow
        if (tok.size() != 4 || tok[2] != "status") die("push line is not the file's shape");
        const int index = parse_index(tok[1]);
        if (tok[3] != "overflow" && tok[3] != "Overflow") die("push status " + tok[3] + " is not overflow");
        if (index != applied) die("overflow push is not the next push");
        push_at(index, true);
    }

    void batch_matches_degree1() {
        if (!saw_d1) die("degree 1 leak_raw 0 was not in the file");
        const uint32_t cap = rt_torus_pipeline_max_threads(pipe);
        if (cap == 0) die("maxTotalThreadsPerThreadgroup is 0");
        uint32_t batch = cap + 1;
        if (cap > 8192u) batch = 8193u;
        const size_t stride = d1_after0.size();
        std::vector<int64_t> big(static_cast<size_t>(batch) * stride, 0);
        std::vector<double> w(batch, 1.0);
        std::vector<double> p(batch, 0.0);
        std::vector<double> v(batch, 1.0);
        std::vector<int32_t> status(batch, -1);
        const int32_t call =
            rt_torus_push(pipe, 1, 0.0, batch, big.data(), w.data(), p.data(), v.data(), status.data(), nullptr);
        if (call != RT_TORUS_OK) die(std::string("batch push refused: ") + rt_torus_status_name(call));
        for (uint32_t i = 0; i < batch; ++i) {
            if (status[i] != RT_TORUS_OK) {
                die(std::string("batch sequence ") + std::to_string(i) + " status " + rt_torus_status_name(status[i]));
            }
            for (size_t k = 0; k < stride; ++k) {
                if (big[static_cast<size_t>(i) * stride + k] != d1_after0[k]) {
                    std::fprintf(stderr, "batch sequence %u word %zu gpu %lld file %lld\n", i, k,
                                 static_cast<long long>(big[static_cast<size_t>(i) * stride + k]),
                                 static_cast<long long>(d1_after0[k]));
                    std::exit(1);
                }
            }
        }
    }
};

std::string strip(std::string line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: test_torus_kernel <metal> <vectors>\n");
        return 2;
    }
    char err[8192];
    rt_torus_pipeline* pipe = nullptr;
    const int32_t created = rt_torus_pipeline_create(argv[1], &pipe, err, sizeof err);
    if (created != RT_TORUS_OK) {
        std::fprintf(stderr, "%s\n", err);
        return 1;
    }
    const uint32_t cap = rt_torus_pipeline_max_threads(pipe);
    std::printf("maxTotalThreadsPerThreadgroup %u\n", cap);
    std::fflush(stdout);
    if (cap == 0) {
        std::fprintf(stderr, "metal: maxTotalThreadsPerThreadgroup is 0\n");
        return 1;
    }

    std::ifstream file(argv[2]);
    if (!file) {
        std::fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    Run run;
    run.pipe = pipe;
    enum class Sec { Magic, Eps, Pushes, Phases, Cases };
    Sec sec = Sec::Magic;
    std::string line;
    while (std::getline(file, line)) {
        line = strip(line);
        if (line.empty()) continue;
        const std::vector<std::string> tok = tokens(line);
        if (tok.empty()) continue;
        if (sec == Sec::Magic) {
            if (line != "om-torus-kernel-vectors 1") die("bad vector header: " + line);
            sec = Sec::Eps;
            continue;
        }
        if (sec == Sec::Eps) {
            if (tok.size() != 2 || tok[0] != "eps") die("eps line: " + line);
            run.eps = parse_f64(tok[1]);
            sec = Sec::Pushes;
            continue;
        }
        if (sec == Sec::Pushes) {
            if (tok[0] == "pushes") {
                if (tok.size() != 4) die("pushes line: " + line);
                run.header_pushes.push_back(PushSpec{parse_f64(tok[1]), parse_f64(tok[2]), parse_f64(tok[3])});
                continue;
            }
            if (run.header_pushes.empty()) die("the file has no pushes");
            sec = Sec::Phases;
        }
        if (sec == Sec::Phases) {
            if (tok[0] != "readout_phases" || tok.size() < 2) die("readout_phases line: " + line);
            sec = Sec::Cases;
            continue;
        }
        if (tok[0] == "case") {
            if (tok.size() != 5 && tok.size() != 6) die("case line: " + line);
            if (tok[1] != "degree" || tok[3] != "leak_raw") die("case line: " + line);
            const bool overflow_case = tok.size() == 6;
            if (overflow_case && tok[5] != "overflow") die("case line: " + line);
            run.start_case(static_cast<uint32_t>(parse_index(tok[2])), parse_i64(tok[4]), overflow_case);
            continue;
        }
        if (run.cases == 0) die("line before any case: " + line);
        if (tok[0] == "after") {
            run.on_state_line(tok, false);
            continue;
        }
        if (tok[0] == "unchanged") {
            run.on_state_line(tok, true);
            continue;
        }
        if (tok[0] == "readout") {
            run.on_readout(tok);
            continue;
        }
        if (tok[0] == "push") {
            run.on_push_refusal(tok);
            continue;
        }
        die("unknown line: " + line);
    }
    if (sec != Sec::Cases || run.cases != 11) {
        std::fprintf(stderr, "the file has %d cases, the protocol has 11\n", run.cases);
        return 1;
    }
    if (run.push_n == 0 || run.read_n == 0) die("the file did no push or readout");
    run.batch_matches_degree1();
    std::printf("nanoseconds per push %llu not a claim\n",
                static_cast<unsigned long long>(run.push_ns / run.push_n));
    std::printf("nanoseconds per readout %llu not a claim\n",
                static_cast<unsigned long long>(run.read_ns / run.read_n));
    std::printf("no push overflowed earlier than the file\n");
    std::fflush(stdout);
    rt_torus_pipeline_destroy(pipe);
    return 0;
}
