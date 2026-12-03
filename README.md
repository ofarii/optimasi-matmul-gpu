# Optimasi Perkalian Matriks Paralel pada GPU (Numba CUDA)

Perkalian matriks 2048×2048 di GPU NVIDIA GeForce GTX 1650, membandingkan:

- **Program asal**: kernel naive dari dokumentasi Numba (float64, baca langsung dari global memory).
- **Program optimasi**: shared-memory tiling 16×16 + float32 + akses memori coalesced.

Hasil kedua versi diverifikasi terhadap NumPy (`np.allclose`).

| Versi | Waktu (ms) | GFLOPS |
|---|---|---|
| CPU NumPy (float64) | 202,8 | – |
| GPU asal (naive, float64) | 798,4 | 21,5 |
| GPU optimasi (tiled, float32) | 76,1 | 225,9 |

## Menjalankan

Butuh GPU NVIDIA dengan driver CUDA.

```bash
pip install numba-cuda "numpy<2.4"
python matmul_gpu.py
```
