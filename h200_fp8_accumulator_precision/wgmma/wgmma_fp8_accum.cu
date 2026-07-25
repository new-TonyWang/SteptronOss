// Direct Hopper WGMMA FP8 accumulator probe. No torch, cuBLAS or CUTLASS GEMM.
// CUTLASS is used only for CuTe layouts and the one-instruction WGMMA atom.
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/float8.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace cute;
using E4M3 = cutlass::float_e4m3_t;

template <class SA, class SB>
struct SharedStorage {
  alignas(128) ArrayEngine<E4M3, cosize_v<SA>> a;
  alignas(128) ArrayEngine<E4M3, cosize_v<SB>> b;
};

template <int PromoteEvery>
__global__ __launch_bounds__(128)
void probe_kernel(E4M3 const* a, E4M3 const* b, float* c, int repeats) {
  using SA = decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<E4M3>{},
                                    make_shape(Int<64>{}, Int<32>{})));
  using SB = decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<E4M3>{},
                                    make_shape(Int<8>{}, Int<32>{})));
  __shared__ SharedStorage<SA, SB> storage;
  Tensor sA = make_tensor(make_smem_ptr(storage.a.begin()), SA{});
  Tensor sB = make_tensor(make_smem_ptr(storage.b.begin()), SB{});

  for (int q = threadIdx.x; q < 64 * 32; q += blockDim.x) {
    int m = q % 64, k = q / 64;
    sA(m, k) = a[q];
  }
  for (int q = threadIdx.x; q < 8 * 32; q += blockDim.x) {
    int n = q % 8, k = q / 8;
    sB(n, k) = b[q];
  }
  __syncthreads();

  auto mma = make_tiled_mma(SM90_64x8x32_F32E4M3E4M3_SS_TN<>{});
  auto thr = mma.get_slice(threadIdx.x);
  Tensor tCsA = thr.partition_A(sA);
  Tensor tCsB = thr.partition_B(sB);
  Tensor mC = make_tensor(make_gmem_ptr(c), make_shape(Int<64>{}, Int<8>{}),
                          make_stride(Int<1>{}, Int<64>{}));
  Tensor tCgC = thr.partition_C(mC);
  Tensor rA = thr.make_fragment_A(tCsA);
  Tensor rB = thr.make_fragment_B(tCsB);
  Tensor rC = thr.make_fragment_C(tCgC);
  Tensor outer = thr.make_fragment_C(tCgC);
  clear(rC);
  clear(outer);

  warpgroup_fence_operand(rC);
  for (int i = 0; i < repeats; ++i) {
    warpgroup_arrive();
    cute::gemm(mma, rA, rB, rC); // exactly wgmma.mma_async.m64n8k32.f32.e4m3.e4m3
    warpgroup_commit_batch();
    // Keep at most four async groups outstanding. Waiting is not promotion:
    // raw mode never consumes rC with a normal FP32 ALU instruction here.
    if (((i + 1) & 3) == 0) {
      warpgroup_wait<0>();
    }
    if constexpr (PromoteEvery > 0) {
      if ((i + 1) % PromoteEvery == 0) {
        warpgroup_wait<0>();
        warpgroup_fence_operand(rC);
        CUTE_UNROLL
        for (int j = 0; j < size(rC); ++j) {
          float x = outer(j), y = rC(j);
          asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(x) : "f"(x), "f"(y));
          outer(j) = x;
        }
        clear(rC);
        warpgroup_fence_operand(rC);
      }
    }
  }
  warpgroup_wait<0>();
  warpgroup_fence_operand(rC);
  if constexpr (PromoteEvery > 0) {
    CUTE_UNROLL
    for (int j = 0; j < size(rC); ++j) outer(j) += rC(j);
    copy(outer, tCgC);
  } else {
    copy(rC, tCgC);
  }
}

static void check(cudaError_t e, char const* what) {
  if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

template <int PromoteEvery>
double run(E4M3* da, E4M3* db, float* dc, int repeats, std::vector<float>& out) {
  check(cudaMemset(dc, 0, 64 * 8 * sizeof(float)), "memset C");
  probe_kernel<PromoteEvery><<<1, 128>>>(da, db, dc, repeats);
  check(cudaGetLastError(), "launch");
  check(cudaDeviceSynchronize(), "sync");
  check(cudaMemcpy(out.data(), dc, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy C");
  return out[0];
}

int main() {
  cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop, 0), "device");
  std::printf("gpu=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);
  if (prop.major != 9) { std::fprintf(stderr, "This probe requires Hopper SM90a\n"); return 2; }

  std::vector<E4M3> a(64 * 32, E4M3(1.0f));
  std::vector<E4M3> b(8 * 32, E4M3(1.0f));
  // Every WGMMA contributes 31 + 1/64 = 31.015625 to every C element.
  // Both operands and the exact reference are binary-exact.
  for (int n = 0; n < 8; ++n) b[n + 31 * 8] = E4M3(0.015625f);
  E4M3 *da, *db; float* dc;
  check(cudaMalloc(&da, a.size() * sizeof(E4M3)), "malloc A");
  check(cudaMalloc(&db, b.size() * sizeof(E4M3)), "malloc B");
  check(cudaMalloc(&dc, 64 * 8 * sizeof(float)), "malloc C");
  check(cudaMemcpy(da, a.data(), a.size() * sizeof(E4M3), cudaMemcpyHostToDevice), "copy A");
  check(cudaMemcpy(db, b.data(), b.size() * sizeof(E4M3), cudaMemcpyHostToDevice), "copy B");
  std::vector<float> out(64 * 8);

  std::puts("repeats,effective_k,reference,raw_wgmma,promote_every_4,raw_abs_error,promoted_abs_error");
  for (int repeats : {1, 2, 4, 8, 32, 128, 512, 2048, 8192, 32768, 131072}) {
    double ref = double(repeats) * 31.015625;
    double raw = run<0>(da, db, dc, repeats, out);
    double promoted = run<4>(da, db, dc, repeats, out);
    std::printf("%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g\n", repeats, repeats * 32,
                ref, raw, promoted, std::abs(raw-ref), std::abs(promoted-ref));
  }
  cudaFree(da); cudaFree(db); cudaFree(dc);
}
