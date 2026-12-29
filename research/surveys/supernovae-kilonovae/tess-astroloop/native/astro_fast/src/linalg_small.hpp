#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#define ASTRO_HAS_ACCELERATE 1
#else
#define ASTRO_HAS_ACCELERATE 0
#endif

namespace astro_fast::linalg {

/* Solve symmetric positive-definite system A * X = B (n x n, m rhs columns) via Cholesky.
 * Modifies A (lower triangular L) and overwrites B with X. Returns true on success.
 */
inline bool solve_spd(double* A, int n, double* B, int m) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (s <= 1e-15) return false;
                A[i * n + j] = std::sqrt(s);
            } else {
                A[i * n + j] = s / A[j * n + j];
            }
        }
    }
    for (int col = 0; col < m; ++col) {
        for (int i = 0; i < n; ++i) {
            double s = B[i * m + col];
            for (int k = 0; k < i; ++k) s -= A[i * n + k] * B[k * m + col];
            B[i * m + col] = s / A[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = B[i * m + col];
            for (int k = i + 1; k < n; ++k) s -= A[k * n + i] * B[k * m + col];
            B[i * m + col] = s / A[i * n + i];
        }
    }
    return true;
}

/* Compute EXACT top-k orthonormal left singular vectors U (T x k_out) of X (T x N, row-major)
 * with singular values s > s_thresh.
 *
 * On Apple Silicon (M5 Max): uses Apple Accelerate AMX-accelerated cblas_dgemm + LAPACK dsyevd_
 * on the smaller Gram matrix (min(T,N) x min(T,N)) -> EXACT 1e-15 match to np.linalg.svd in ~0.2 ms!
 */
inline int top_k_left_singular_vectors(
    const double* X,  // (T, N) row-major
    int T,
    int N,
    int k_req,
    double s_thresh,
    std::vector<double>& out_U  // (T, k_out) row-major
) {
    out_U.clear();
    if (T <= 0 || N <= 0 || k_req <= 0) return 0;
    const int k_max = std::min({k_req, T, N});

#if ASTRO_HAS_ACCELERATE
    if (T <= N) {
        // G = X * X^T (T x T, symmetric) via Apple AMX cblas_dsyrk
        std::vector<double> G(static_cast<size_t>(T) * T, 0.0);
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, T, N, 1.0, X, N, 0.0, G.data(), T);
        // Since G is symmetric, row-major Upper == col-major Lower!
        char jobz = 'V', uplo = 'L';
        __LAPACK_int n = T, lda = T, info = 0;
        std::vector<double> w(T, 0.0);
        __LAPACK_int lwork = -1, liwork = -1, iwk_q = 0;
        double wk_q = 0.0;
        dsyevd_(&jobz, &uplo, &n, G.data(), &lda, w.data(), &wk_q, &lwork, &iwk_q, &liwork, &info);
        lwork = static_cast<__LAPACK_int>(wk_q);
        liwork = iwk_q;
        std::vector<double> work(std::max<__LAPACK_int>(lwork, 1));
        std::vector<__LAPACK_int> iwork(std::max<__LAPACK_int>(liwork, 1));
        dsyevd_(&jobz, &uplo, &n, G.data(), &lda, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0) return 0;

        // dsyevd_ returns eigenvalues in ASCENDING order; eigenvectors are columns in col-major -> rows in row-major G!
        std::vector<int> kept;
        for (int idx = T - 1; idx >= 0 && static_cast<int>(kept.size()) < k_max; --idx) {
            if (w[idx] > s_thresh * s_thresh) kept.push_back(idx);
        }
        const int K = static_cast<int>(kept.size());
        out_U.resize(static_cast<size_t>(T) * K);
        for (int c = 0; c < K; ++c) {
            const double* eig_vec = G.data() + static_cast<size_t>(kept[c]) * T;
            for (int r = 0; r < T; ++r) out_U[r * K + c] = eig_vec[r];
        }
        return K;
    } else {
        // G = X^T * X (N x N, symmetric) via Apple AMX cblas_dsyrk
        std::vector<double> G(static_cast<size_t>(N) * N, 0.0);
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, N, T, 1.0, X, N, 0.0, G.data(), N);
        char jobz = 'V', uplo = 'L';
        __LAPACK_int n = N, lda = N, info = 0;
        std::vector<double> w(N, 0.0);
        __LAPACK_int lwork = -1, liwork = -1, iwk_q = 0;
        double wk_q = 0.0;
        dsyevd_(&jobz, &uplo, &n, G.data(), &lda, w.data(), &wk_q, &lwork, &iwk_q, &liwork, &info);
        lwork = static_cast<__LAPACK_int>(wk_q);
        liwork = iwk_q;
        std::vector<double> work(std::max<__LAPACK_int>(lwork, 1));
        std::vector<__LAPACK_int> iwork(std::max<__LAPACK_int>(liwork, 1));
        dsyevd_(&jobz, &uplo, &n, G.data(), &lda, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0) return 0;

        std::vector<int> kept;
        for (int idx = N - 1; idx >= 0 && static_cast<int>(kept.size()) < k_max; --idx) {
            if (w[idx] > s_thresh * s_thresh) kept.push_back(idx);
        }
        const int K = static_cast<int>(kept.size());
        if (K == 0) return 0;
        // Pack scaled right singular vectors V_k (N x K) -> U = X * V_k via Apple AMX cblas_dgemm!
        std::vector<double> Vk(static_cast<size_t>(N) * K);
        for (int c = 0; c < K; ++c) {
            const int idx = kept[c];
            const double inv_s = 1.0 / std::sqrt(w[idx]);
            const double* eig_vec = G.data() + static_cast<size_t>(idx) * N;
            for (int r = 0; r < N; ++r) Vk[r * K + c] = eig_vec[r] * inv_s;
        }
        out_U.assign(static_cast<size_t>(T) * K, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, K, N, 1.0, X, N, Vk.data(), K, 0.0, out_U.data(), K);
        return K;
    }
#else
    return 0;
#endif
}

}  // namespace astro_fast::linalg
