// The slow parts of the matching in C++. Python uses it as the module `fast`.
#include <cmath>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;    // N x 3


// Solve H x = g for 6 unknowns (Cholesky). H is symmetric. x is written into g.
void solve(double H[6][6], double g[6]) {
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = H[i][j];
            for (int k = 0; k < j; k++) sum -= H[i][k] * H[j][k];
            if (i == j) {
                if (!(sum > 0)) throw std::runtime_error("not enough points to work out the move");
                H[i][i] = std::sqrt(sum);
            } else {
                H[i][j] = sum / H[j][j];
            }
        }
    }
    for (int i = 0; i < 6; i++) {
        for (int k = 0; k < i; k++) g[i] -= H[i][k] * g[k];
        g[i] /= H[i][i];
    }
    for (int i = 5; i >= 0; i--) {
        for (int k = i + 1; k < 6; k++) g[i] -= H[k][i] * g[k];
        g[i] /= H[i][i];
    }
}


// One step of ICP: the turn (3 numbers) and shift (3 numbers) that bring the points p onto the surfaces at q.
py::array_t<double> step(Points p_all, Points q_all, Points n_all) {
    for (auto *a : {&p_all, &q_all, &n_all})
        if (a->ndim() != 2 || a->shape(1) != 3 || a->shape(0) != p_all.shape(0))
            throw std::invalid_argument("p, q and n must all be N x 3");

    double H[6][6] = {}, g[6] = {};    // start at 0
    const py::ssize_t count = p_all.shape(0);
    for (py::ssize_t i = 0; i < count; i++) {
        const double *p = p_all.data(i, 0), *q = q_all.data(i, 0), *n = n_all.data(i, 0);

        // how far the point is from its surface
        double b = (q[0] - p[0]) * n[0]
                 + (q[1] - p[1]) * n[1]
                 + (q[2] - p[2]) * n[2];

        // what a small turn (p x n) and a small shift (n) do to that distance
        double a[6] = {p[1] * n[2] - p[2] * n[1],
                       p[2] * n[0] - p[0] * n[2],
                       p[0] * n[1] - p[1] * n[0],
                       n[0], n[1], n[2]};

        for (int r = 0; r < 6; r++) {
            g[r] += a[r] * b;
            for (int c = 0; c < 6; c++) H[r][c] += a[r] * a[c];
        }
    }
    for (int r = 0; r < 6; r++) H[r][r] += 1e-9 * count;    // in a tunnel nothing holds the shift along it, this keeps it at 0
    solve(H, g);
    return py::array_t<double>(6, g);
}


PYBIND11_MODULE(fast, m) {
    m.def("step", &step, py::arg("p"), py::arg("q"), py::arg("n"));
}
