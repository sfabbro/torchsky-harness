// Python binding of the kernel Hough transform in https://github.com/lsst/kht with the arrays
// of pybind11 in place of LSST's ndarray, so that it can be built without the Rubin stack.
#include <cstdint>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "kht.hpp"

namespace py = pybind11;
using Edges = py::array_t<bool, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(pykht, module) {
    module.def("find_lines", [](Edges edges, int size, double deviation, double delta,
                                double height, double sigmas, double least_height) {
        // The transform writes into its image, so it gets a copy.
        std::vector<std::uint8_t> image(edges.data(), edges.data() + edges.size());
        int const rows = edges.shape(0), columns = edges.shape(1);
        kht::ListOfLines lines;
        kht::run_kht(lines, image.data(), columns, rows, size, deviation, delta, height,
                     sigmas, least_height);
        std::vector<std::pair<double, double>> found;
        for (auto const &line : lines) found.emplace_back(line.rho, line.theta);
        return found;
    });
}
