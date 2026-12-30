// The slow parts of the matching in C++. Python uses it as the module `fast`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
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


void check_shape(const Points &a, py::ssize_t count) {
    if (a.ndim() != 2 || a.shape(1) != 3 || a.shape(0) != count) throw std::invalid_argument("expected N x 3, the same N everywhere");
}


// Collects what all points say about the move, then works it out.
struct Sum {
    double H[6][6] = {}, g[6] = {};
    long count = 0;

    void add(const double *p, const double *q, const double *n) {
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
        count++;
    }

    // The turn (3 numbers) and shift (3 numbers), written into g.
    void finish() {
        for (int r = 0; r < 6; r++) H[r][r] += 1e-9 * count;    // in a tunnel nothing holds the shift along it, this keeps it at 0
        solve(H, g);
    }
};


// One step of ICP: the small move that brings the points p onto the surfaces at q.
py::array_t<double> step(Points p, Points q, Points n) {
    const py::ssize_t count = p.shape(0);
    check_shape(p, count), check_shape(q, count), check_shape(n, count);
    Sum sum;
    for (py::ssize_t i = 0; i < count; i++) sum.add(p.data(i, 0), q.data(i, 0), n.data(i, 0));
    sum.finish();
    return py::array_t<double>(6, sum.g);
}


// The main axes of a symmetric 3 x 3 table (Jacobi). Afterwards C holds their sizes on its diagonal, V the axes as columns.
void main_axes(double C[3][3], double V[3][3]) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) V[i][j] = (i == j);
    for (int round = 0; round < 30; round++) {
        double off = std::abs(C[0][1]) + std::abs(C[0][2]) + std::abs(C[1][2]);
        if (off <= 1e-15 * (std::abs(C[0][0]) + std::abs(C[1][1]) + std::abs(C[2][2]))) return;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (C[p][q] == 0) continue;
                // the turn in the plane of p and q that makes C[p][q] zero
                double h = (C[q][q] - C[p][p]) / (2 * C[p][q]);
                double t = (h >= 0 ? 1 : -1) / (std::abs(h) + std::sqrt(h * h + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) {
                    double a = C[k][p], b = C[k][q];
                    C[k][p] = c * a - s * b, C[k][q] = s * a + c * b;
                }
                for (int k = 0; k < 3; k++) {
                    double a = C[p][k], b = C[q][k];
                    C[p][k] = c * a - s * b, C[q][k] = s * a + c * b;
                    a = V[k][p], b = V[k][q];
                    V[k][p] = c * a - s * b, V[k][q] = s * a + c * b;
                }
            }
    }
}


// The map points, sorted into boxes. To find the nearest one we only look in the boxes close by.
class Grid {
    struct Box { int64_t key; int first, count; };    // its points are first ... first + count - 1

    double size;
    std::vector<double> xyz;     // the points, box by box
    std::vector<int> number;     // which point of the map each one is
    std::vector<Box> table;      // hash table: the key of a box tells where to look for it
    size_t mask;

    static int64_t key(int64_t x, int64_t y, int64_t z) {
        const int64_t far = 1 << 20;
        return (x + far) << 42 | (y + far) << 21 | (z + far);
    }
    size_t place(int64_t k) const { return (uint64_t(k) * 0x9E3779B97F4A7C15ull >> 32) & mask; }

    // The box with this key, or an empty place in the table.
    size_t look(int64_t k) const {
        size_t i = place(k);
        while (table[i].count && table[i].key != k) i = (i + 1) & mask;
        return i;
    }

public:
    Grid(Points points, double size) : size(size) {
        const py::ssize_t count = points.shape(0);
        check_shape(points, count);
        if (!(size > 0)) throw std::invalid_argument("size must be more than 0");
        size_t room = 16;
        while (room < size_t(count) * 2) room *= 2;
        table.assign(room, {0, 0, 0});
        mask = room - 1;

        // count the points of every box, give each box its part of the list, then fill it
        std::vector<size_t> box(count);
        for (py::ssize_t i = 0; i < count; i++) {
            const double *p = points.data(i, 0);
            int64_t k = key(std::floor(p[0] / size), std::floor(p[1] / size), std::floor(p[2] / size));
            box[i] = look(k);
            table[box[i]].key = k;
            table[box[i]].count++;
        }
        int next = 0;
        for (Box &b : table) { b.first = next; next += b.count; }
        std::vector<int> filled(room, 0);
        xyz.resize(count * 3);
        number.resize(count);
        for (py::ssize_t i = 0; i < count; i++) {
            int at = table[box[i]].first + filled[box[i]]++;
            std::copy_n(points.data(i, 0), 3, &xyz[at * 3]);
            number[at] = int(i);
        }
    }

    size_t points() const { return number.size(); }

    // Go through the points around p, our own box first, then the ones around it, then the next ring ...
    // take(squared distance, number, place in xyz) is called for every point closer than the square root of `best`.
    // It may lower best, and then we can stop earlier.
    template <class Take>
    void search(const double *p, const double &best, Take take) const {
        int64_t c[3];
        double in[3];    // where p is inside its own box
        for (int k = 0; k < 3; k++) {
            double f = std::floor(p[k] / size);
            c[k] = int64_t(f);
            in[k] = p[k] - f * size;
        }
        for (int ring = 0; ring == 0 || (ring - 1) * size < std::sqrt(best); ring++) {
            for (int x = -ring; x <= ring; x++)
                for (int y = -ring; y <= ring; y++) {
                    bool side = std::abs(x) == ring || std::abs(y) == ring;
                    for (int z = -ring; z <= ring; z += side || ring == 0 ? 1 : 2 * ring) {
                        // skip the box if even its nearest corner or side is too far away
                        double gap = 0;
                        const int d[3] = {x, y, z};
                        for (int k = 0; k < 3; k++) {
                            double away = d[k] > 0 ? d[k] * size - in[k] : d[k] < 0 ? in[k] - (d[k] + 1) * size : 0;
                            gap += away * away;
                        }
                        if (gap >= best) continue;
                        const Box &b = table[look(key(c[0] + x, c[1] + y, c[2] + z))];
                        for (int i = b.first; i < b.first + b.count; i++) {
                            const double *q = &xyz[size_t(i) * 3];
                            double dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
                            double far = dx * dx + dy * dy + dz * dz;
                            if (far < best) take(far, number[i], q);
                        }
                    }
                }
        }
    }

    // The number of the nearest point closer than reach, or -1.
    int nearest(const double *p, double reach) const {
        double best = reach * reach;    // squared, so we need no square root
        int found = -1;
        search(p, best, [&](double far, int i, const double *) { best = far; found = i; });
        return found;
    }

    // For every point: is there one here that is closer than its own reach?
    py::array_t<bool> any_closer(Points points, py::array_t<double, py::array::c_style | py::array::forcecast> reach) const {
        const py::ssize_t count = points.shape(0);
        check_shape(points, count);
        if (reach.ndim() != 1 || reach.shape(0) != count) throw std::invalid_argument("reach must have one value per point");
        py::array_t<bool> out(count);
        for (py::ssize_t i = 0; i < count; i++) out.mutable_at(i) = nearest(points.data(i, 0), reach.at(i)) >= 0;
        return out;
    }

    // For every point: the way the surface there faces, how flat it is (0 is perfectly flat),
    // and the distance to the furthest of the k points it was made from.
    py::tuple normals(Points points, int k) const {
        check_shape(points, points.shape(0));
        if (k < 3 || size_t(k) > number.size()) throw std::invalid_argument("k must be at least 3, and not more than the points we have");
        const py::ssize_t count = points.shape(0);
        py::array_t<double> facing({count, py::ssize_t(3)}), bent(count), reach(count);
        struct Near { double far; const double *q; };
        std::vector<Near> near(k);    // the k nearest so far, nearest first
        for (py::ssize_t i = 0; i < count; i++) {
            for (Near &a : near) a = {INFINITY, nullptr};
            double best = INFINITY;
            search(points.data(i, 0), best, [&](double far, int, const double *q) {
                int at = k - 1;
                for (; at > 0 && near[at - 1].far > far; at--) near[at] = near[at - 1];
                near[at] = {far, q};
                best = near[k - 1].far;
            });

            // how the k points are spread around their middle
            double middle[3] = {}, C[3][3] = {}, axes[3][3];
            for (const Near &a : near)
                for (int r = 0; r < 3; r++) middle[r] += a.q[r] / k;
            for (const Near &a : near)
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) C[r][c] += (a.q[r] - middle[r]) * (a.q[c] - middle[c]);

            // the surface faces the way in which they are spread the least
            main_axes(C, axes);
            int thin = 0;
            for (int r = 1; r < 3; r++)
                if (C[r][r] < C[thin][thin]) thin = r;
            for (int r = 0; r < 3; r++) facing.mutable_at(i, r) = axes[r][thin];
            bent.mutable_at(i) = C[thin][thin] / std::max(C[0][0] + C[1][1] + C[2][2], 1e-12);
            reach.mutable_at(i) = std::sqrt(best);
        }
        return py::make_tuple(facing, bent, reach);
    }

    py::array_t<int> nearest_all(Points points, double reach) const {
        check_shape(points, points.shape(0));
        py::array_t<int> out(points.shape(0));
        for (py::ssize_t i = 0; i < points.shape(0); i++) out.mutable_at(i) = nearest(points.data(i, 0), reach);
        return out;
    }
};


// Rotation matrix for a turn around the axis v, by |v| radians.
void small_turn(const double *v, double R[3][3]) {
    double angle = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    double s = angle < 1e-12 ? 1 : std::sin(angle) / angle;
    double c = angle < 1e-12 ? 0.5 : (1 - std::cos(angle)) / (angle * angle);
    double K[3][3] = {{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double KK = K[i][0] * K[0][j] + K[i][1] * K[1][j] + K[i][2] * K[2][j];
            R[i][j] = (i == j) + s * K[i][j] + c * KK;
        }
}


// The whole matching, the same as match() in icp.py.
py::array_t<double> match(Points points, const Grid &grid, Points target, Points normals,
                          py::array_t<bool, py::array::c_style | py::array::forcecast> flat, Points guess, double reach, int rounds) {
    const py::ssize_t count = points.shape(0), size = grid.points();
    check_shape(points, count), check_shape(target, size), check_shape(normals, size);
    if (flat.ndim() != 1 || flat.shape(0) != size) throw std::invalid_argument("flat must have one value per target point");
    if (guess.ndim() != 2 || guess.shape(0) != 4 || guess.shape(1) != 4) throw std::invalid_argument("guess must be 4 x 4");

    double T[3][4];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) T[i][j] = guess.at(i, j);

    for (int round = 0; round < rounds; round++) {
        Sum sum;
        for (py::ssize_t i = 0; i < count; i++) {
            const double *a = points.data(i, 0);
            double p[3];
            for (int k = 0; k < 3; k++) p[k] = T[k][0] * a[0] + T[k][1] * a[1] + T[k][2] * a[2] + T[k][3];
            int j = grid.nearest(p, reach);
            if (j >= 0 && flat.at(j)) sum.add(p, target.data(j, 0), normals.data(j, 0));
        }
        if (sum.count == 0) break;
        sum.finish();

        double R[3][3], next[3][4], change = 0;
        small_turn(sum.g, R);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 4; j++) next[i][j] = R[i][0] * T[0][j] + R[i][1] * T[1][j] + R[i][2] * T[2][j];
            next[i][3] += sum.g[3 + i];
            change += sum.g[3 + i] * sum.g[3 + i];
            for (int j = 0; j < 3; j++) change += (R[i][j] - (i == j)) * (R[i][j] - (i == j));
        }
        std::copy_n(&next[0][0], 12, &T[0][0]);
        reach = std::max(0.5, reach * 0.8);    // start generous, then get strict
        if (std::sqrt(change) < 1e-5) break;
    }
    py::array_t<double> out({4, 4});
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) out.mutable_at(i, j) = i < 3 ? T[i][j] : (j == 3);
    return out;
}


PYBIND11_MODULE(fast, m) {
    m.def("step", &step, py::arg("p"), py::arg("q"), py::arg("n"));
    m.def("match", &match);
    py::class_<Grid>(m, "Grid")
        .def(py::init<Points, double>(), py::arg("points"), py::arg("size"))
        .def("nearest", &Grid::nearest_all, py::arg("points"), py::arg("reach"))
        .def("any_closer", &Grid::any_closer, py::arg("points"), py::arg("reach"))
        .def("normals", &Grid::normals, py::arg("points"), py::arg("k"));
}
