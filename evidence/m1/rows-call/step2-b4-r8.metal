template <typename T, int BITS, int COLS, int OUT, int ROWS>
[[kernel]] void custom_kernel_rt_qmv_rows_bfloat16_t_4_1024_1024_8_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t(
  const device uint32_t* w [[buffer(0)]],
  const device bfloat16_t* scales [[buffer(1)]],
  const device bfloat16_t* biases [[buffer(2)]],
  const device bfloat16_t* x [[buffer(3)]],
  device bfloat16_t* y [[buffer(4)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {

  constexpr int values_per_thread = BITS == 8 ? 8 : 16;
  constexpr int block_size = values_per_thread * 32;
  constexpr int lanes_per_group = 64 / values_per_thread;
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int row_bytes = COLS * BITS / 8;
  const int row_groups = COLS / 64;
  const int out_row = tid.y * 8 + simd_gid * 4;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * row_bytes + simd_lid * 8;
  uint group = uint(out_row) * uint(row_groups) + simd_lid / lanes_per_group;
  const device T* xp = x + simd_lid * values_per_thread;
  thread float x_thread[ROWS][values_per_thread];
  thread float sum[ROWS];
  thread float result[ROWS][4] = {{0}};

  for (int k = 0; k < COLS; k += block_size) {
    for (int m = 0; m < ROWS; m++) {
      const device T* xm = xp + m * COLS;
      sum[m] = 0;
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          sum[m] += xm[i];
          x_thread[m][i] = xm[i];
        }
      } else {
        for (int i = 0; i < values_per_thread; i += 4) {
          sum[m] += float(xm[i]) + float(xm[i + 1]) + float(xm[i + 2]) + float(xm[i + 3]);
          x_thread[m][i] = xm[i];
          x_thread[m][i + 1] = xm[i + 1] / 16.0f;
          x_thread[m][i + 2] = xm[i + 2] / 256.0f;
          x_thread[m][i + 3] = xm[i + 3] / 4096.0f;
        }
      }
    }
    for (int row = 0; row < 4; row++) {
      const device uint8_t* wl = ws + row * row_bytes;
      const uint g = group + uint(row * row_groups);
      const float s = scales[g];
      const float b = biases[g];
      if (BITS == 8) {
        thread uint8_t wt[8];
        for (int i = 0; i < 8; i++) wt[i] = wl[i];
        for (int m = 0; m < ROWS; m++) {
          float accum = 0;
          for (int i = 0; i < values_per_thread; i++) {
            accum += x_thread[m][i] * wt[i];
          }
          result[m][row] += s * accum + sum[m] * b;
        }
      } else {
        const device uint16_t* wh = (const device uint16_t*)wl;
        thread uint16_t wt[4];
        for (int i = 0; i < 4; i++) wt[i] = wh[i];
        for (int m = 0; m < ROWS; m++) {
          float accum = 0;
          for (int i = 0; i < values_per_thread / 4; i++) {
            accum += (x_thread[m][4 * i] * (wt[i] & 0x000f) + x_thread[m][4 * i + 1] * (wt[i] & 0x00f0) +
                      x_thread[m][4 * i + 2] * (wt[i] & 0x0f00) + x_thread[m][4 * i + 3] * (wt[i] & 0xf000));
          }
          result[m][row] += s * accum + sum[m] * b;
        }
      }
    }
    ws += block_size * BITS / 8;
    group += uint(block_size / 64);
    xp += block_size;
  }
  for (int m = 0; m < ROWS; m++) {
    for (int row = 0; row < 4; row++) {
      const float r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * OUT + out_row + row] = static_cast<T>(r);
      }
    }
  }

}

template [[host_name("custom_kernel_rt_qmv_rows_bfloat16_t_4_1024_1024_8_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t")]] [[kernel]] decltype(custom_kernel_rt_qmv_rows_bfloat16_t_4_1024_1024_8_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t<bfloat16_t, 4, 1024, 1024, 8>) custom_kernel_rt_qmv_rows_bfloat16_t_4_1024_1024_8_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t<bfloat16_t, 4, 1024, 1024, 8>;

