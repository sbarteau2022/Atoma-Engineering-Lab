// Provenance: written in this repository for packet SV-7b, 2026-12-15 (ONE_MIND.md §8.4.9). Run by run.sh beside it.
// This repository's software SHA-256 and CRC-32C with the CPU's instruction, over the last <bytes> of a file.
#include <arm_acle.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>
#include "rt_sha256.h"
static uint32_t crc(const uint8_t* p, size_t n) { uint32_t c = ~0u; size_t i = 0; for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); c = __crc32cd(c, w); } for (; i < n; i++) c = __crc32cb(c, p[i]); return ~c; }
int main(int, char** v) { std::ifstream f(v[1], std::ios::binary); std::vector<uint8_t> a((std::istreambuf_iterator<char>(f)), {}); size_t n = strtoull(v[2], 0, 10); const uint8_t* p = a.data() + a.size() - n; volatile uint32_t sink = 0;
  if (crc((const uint8_t*)"123456789", 9) != 0xE3069283u) { puts("crc32c wrong"); return 1; }
  auto med = [&](const char* s, auto g) { g(); std::vector<double> t; for (int i = 0; i < 15; i++) { auto b = std::chrono::steady_clock::now(); g(); t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b).count()); } std::sort(t.begin(), t.end()); printf("%s %.2f ms  %.1f GB/s\n", s, t[7], n / t[7] / 1e6); };
  med("sha256 repo software, 1 thread     ", [&] { sink = rt::sha256(p, n)[0]; });
  med("crc32c, 1 thread                   ", [&] { sink = crc(p, n); });
  med("crc32c, 4 blocks                   ", [&] { std::thread t[4]; uint32_t r[4]; for (int i = 0; i < 4; i++) t[i] = std::thread([&, i] { r[i] = crc(p + i * (n / 4), n / 4); }); for (auto& x : t) x.join(); sink = r[0] ^ r[3]; }); }
