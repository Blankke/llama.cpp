#pragma once

#include <cstddef>
#include <limits>

// 沿用 test-backend-ops 的默认误差门槛；特殊算子仍在各用例中覆盖。
constexpr double test_default_nmse_err = 1e-7;

// normalized mean squared error = mse(a, b) / mse(a, 0)
inline double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < n; i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_0 == 0.0 ? (mse_a_b == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : mse_a_b / mse_a_0;
}
