// Reproduce the zero-product accumulator-ingress test supplied by the user.
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/float8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace cute;
using E4M3 = cutlass::float_e4m3_t;

template <class SA, class SB>
struct Storage {
  alignas(1024) ArrayEngine<E4M3, cosize_v<SA>> a;
  alignas(1024) ArrayEngine<E4M3, cosize_v<SB>> b;
};

__global__ __launch_bounds__(128)
void zero_add_probe(uint32_t input_bits, uint32_t* output_bits) {
  using SA = decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<E4M3>{},
                                    make_shape(Int<64>{}, Int<32>{})));
  using SB = decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<E4M3>{},
                                    make_shape(Int<16>{}, Int<32>{})));
  __shared__ Storage<SA, SB> storage;
  Tensor sA = make_tensor(make_smem_ptr(storage.a.begin()), SA{});
  Tensor sB = make_tensor(make_smem_ptr(storage.b.begin()), SB{});
  for (int i = threadIdx.x; i < cosize(SA{}); i += 128) storage.a.begin()[i] = E4M3(0);
  for (int i = threadIdx.x; i < cosize(SB{}); i += 128) storage.b.begin()[i] = E4M3(0);
  __syncthreads();

  auto mma = make_tiled_mma(SM90_64x16x32_F32E4M3E4M3_SS_TN<>{});
  auto thr = mma.get_slice(threadIdx.x);
  Tensor tA = thr.partition_A(sA);
  Tensor tB = thr.partition_B(sB);
  // A dummy C tensor is needed only to obtain the architectural fragment map.
  Tensor dummy = make_tensor(make_gmem_ptr(reinterpret_cast<float*>(output_bits)),
                             make_shape(Int<64>{}, Int<16>{}),
                             make_stride(Int<1>{}, Int<64>{}));
  Tensor tC = thr.partition_C(dummy);
  Tensor rA = thr.make_fragment_A(tA);
  Tensor rB = thr.make_fragment_B(tB);
  Tensor rC = thr.make_fragment_C(tC); // 8 FP32 accumulators per thread
  CUTE_UNROLL
  for (int i = 0; i < size(rC); ++i) rC(i) = __uint_as_float(input_bits);

  warpgroup_fence_operand(rC);
  warpgroup_arrive();
  cute::gemm(mma, rA, rB, rC); // one m64n16k32.f32.e4m3.e4m3 WGMMA
  warpgroup_commit_batch();
  warpgroup_wait<0>();
  warpgroup_fence_operand(rC);

  if (threadIdx.x == 0) {
    for (int i = 0; i < 8; ++i) output_bits[i] = __float_as_uint(rC(i));
  }
}

static void check(cudaError_t e, char const* msg) {
  if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

int main() {
  cudaDeviceProp p{}; check(cudaGetDeviceProperties(&p, 0), "device");
  std::printf("gpu=%s cc=%d.%d\n", p.name, p.major, p.minor);
  uint32_t* d_out; check(cudaMalloc(&d_out, 1024 * sizeof(uint32_t)), "malloc");
  std::vector<uint32_t> inputs = {
    0x40407000u, 0x40407001u, 0x404071ffu, 0x40407200u,
    0x404073ffu, // exact bit pattern from the supplied article code
    0x40407400u, 0x404075ffu, 0x40407600u, 0x404077ffu,
  };
  std::puts("input_hex,input_float,output_hex,output_float,ulp_bit_delta,all_8_equal");
  for (uint32_t in : inputs) {
    zero_add_probe<<<1,128>>>(in, d_out);
    check(cudaGetLastError(), "launch"); check(cudaDeviceSynchronize(), "sync");
    uint32_t out[8]; check(cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost), "copy");
    bool same = true; for (int i=1; i<8; ++i) same &= out[i] == out[0];
    float fi, fo; std::memcpy(&fi, &in, 4); std::memcpy(&fo, &out[0], 4);
    std::printf("0x%08x,%.9g,0x%08x,%.9g,%d,%s\n", in, fi, out[0], fo,
                int32_t(out[0] - in), same ? "true" : "false");
  }
  cudaFree(d_out);
}
