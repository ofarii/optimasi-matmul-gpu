"""Perkalian matriks C = A @ B di GPU (Numba CUDA).

Program asal  : kernel naive dari dokumentasi Numba (1 thread = 1 elemen C,
                semua baca langsung dari global memory, float64).
Optimasi      : shared-memory tiling 16x16 + float32 (GTX 1650 lemah di FP64)
                + data tetap di GPU selama pengukuran.
"""
import time
import numpy as np
from numba import cuda, float32

N = 2048   # ukuran matriks N x N
TPB = 16   # threads per block (tile 16x16 = 256 thread/blok)


# ---------- PROGRAM ASAL (naive) ----------
@cuda.jit
def matmul_naive(A, B, C):
    i, j = cuda.grid(2)
    if i < C.shape[0] and j < C.shape[1]:
        tmp = 0.
        for k in range(A.shape[1]):
            tmp += A[i, k] * B[k, j]
        C[i, j] = tmp


# ---------- PROGRAM OPTIMASI (tiled shared memory) ----------
@cuda.jit
def matmul_tiled(A, B, C):
    sA = cuda.shared.array((TPB, TPB), float32)
    sB = cuda.shared.array((TPB, TPB), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row = cuda.blockIdx.y * TPB + ty
    col = cuda.blockIdx.x * TPB + tx
    n = A.shape[1]
    tmp = float32(0.)
    for t in range((n + TPB - 1) // TPB):
        # tiap thread memuat 1 elemen tile A dan B ke shared memory (0 jika di luar batas)
        k = t * TPB + tx
        sA[ty, tx] = A[row, k] if row < A.shape[0] and k < n else float32(0.)
        k = t * TPB + ty
        sB[ty, tx] = B[k, col] if k < n and col < B.shape[1] else float32(0.)
        cuda.syncthreads()
        for kk in range(TPB):
            tmp += sA[ty, kk] * sB[kk, tx]
        cuda.syncthreads()
    if row < C.shape[0] and col < C.shape[1]:
        C[row, col] = tmp


def bench(fn, reps=5):
    fn(); cuda.synchronize()  # warm-up (kompilasi JIT)
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    cuda.synchronize()
    return (time.perf_counter() - t) / reps


def main():
    print("GPU:", cuda.get_current_device().name)
    rng = np.random.default_rng(0)
    A64 = rng.random((N, N))
    B64 = rng.random((N, N))
    ref = A64 @ B64

    blocks = ((N + TPB - 1) // TPB, (N + TPB - 1) // TPB)
    threads = (TPB, TPB)

    # Asal: float64, grid(2) -> i = baris dari x (akses B tidak coalesced)
    dA, dB = cuda.to_device(A64), cuda.to_device(B64)
    dC = cuda.device_array((N, N), np.float64)
    t_naive = bench(lambda: matmul_naive[blocks, threads](dA, dB, dC))
    assert np.allclose(dC.copy_to_host(), ref, rtol=1e-6)

    # Optimasi: float32 + tiling; x -> kolom sehingga akses global memory coalesced
    fA, fB = cuda.to_device(A64.astype(np.float32)), cuda.to_device(B64.astype(np.float32))
    fC = cuda.device_array((N, N), np.float32)
    t_tiled = bench(lambda: matmul_tiled[blocks, threads](fA, fB, fC))
    assert np.allclose(fC.copy_to_host(), ref, rtol=1e-3)

    t0 = time.perf_counter(); A64 @ B64; t_cpu = time.perf_counter() - t0

    gflop = 2 * N**3 / 1e9
    print(f"Matriks {N}x{N}")
    print(f"CPU numpy (float64)   : {t_cpu*1e3:8.1f} ms")
    print(f"GPU asal  (naive f64) : {t_naive*1e3:8.1f} ms  {gflop/t_naive:7.1f} GFLOPS")
    print(f"GPU optimasi (tiled)  : {t_tiled*1e3:8.1f} ms  {gflop/t_tiled:7.1f} GFLOPS")
    print(f"Speedup optimasi vs asal: {t_naive/t_tiled:.1f}x  (hasil diverifikasi vs numpy)")

if __name__ == "__main__":
    main()
