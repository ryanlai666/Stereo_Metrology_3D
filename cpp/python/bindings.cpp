#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstring>
#include <stdexcept>

#include "sgm.hpp"

namespace py = pybind11;
using u8arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

namespace {

void check_pair(const u8arr& l, const u8arr& r) {
  if (l.ndim() != 2 || r.ndim() != 2) throw std::invalid_argument("images must be 2-D grayscale uint8");
  if (l.shape(0) != r.shape(0) || l.shape(1) != r.shape(1)) throw std::invalid_argument("image sizes differ");
}

py::tuple match(const u8arr& left, const u8arr& right, int max_disp, int census_w, int census_h, int p1, int p2,
                int n_paths, float lr_check, bool subpixel, int median, int n_threads) {
  check_pair(left, right);
  const int H = static_cast<int>(left.shape(0)), W = static_cast<int>(left.shape(1));
  sgm::Params p;
  p.max_disp = max_disp;
  p.census_w = census_w;
  p.census_h = census_h;
  p.p1 = p1;
  p.p2 = p2;
  p.n_paths = n_paths;
  p.lr_check = lr_check;
  p.subpixel = subpixel;
  p.median = median;
  p.n_threads = n_threads;
  sgm::Timings t;
  std::vector<float> d;
  {
    py::gil_scoped_release release;
    d = sgm::match(left.data(), right.data(), H, W, p, &t);
  }
  py::array_t<float> out({H, W});
  std::memcpy(out.mutable_data(), d.data(), d.size() * sizeof(float));
  py::dict tim;
  tim["census_ms"] = t.census_ms;
  tim["cost_ms"] = t.cost_ms;
  tim["aggregate_ms"] = t.aggregate_ms;
  tim["post_ms"] = t.post_ms;
  return py::make_tuple(out, tim);
}

py::array_t<uint16_t> aggregate(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> C, int p1, int p2,
                                int n_paths, int n_threads) {
  if (C.ndim() != 3) throw std::invalid_argument("C must be (H, W, D)");
  const int H = static_cast<int>(C.shape(0)), W = static_cast<int>(C.shape(1)), D = static_cast<int>(C.shape(2));
  std::vector<uint16_t> S;
  {
    py::gil_scoped_release release;
    S = sgm::aggregate(C.data(), H, W, D, p1, p2, n_paths, n_threads);
  }
  py::array_t<uint16_t> out({H, W, D});
  std::memcpy(out.mutable_data(), S.data(), S.size() * sizeof(uint16_t));
  return out;
}

py::array_t<uint64_t> census(const u8arr& img, int w, int h) {
  if (img.ndim() != 2) throw std::invalid_argument("image must be 2-D");
  const int H = static_cast<int>(img.shape(0)), W = static_cast<int>(img.shape(1));
  auto c = sgm::census(img.data(), H, W, w, h);
  py::array_t<uint64_t> out({H, W});
  std::memcpy(out.mutable_data(), c.data(), c.size() * sizeof(uint64_t));
  return out;
}

}  // namespace

PYBIND11_MODULE(stereo3d_cpp, m) {
  m.doc() = "C++/OpenMP semi-global matching (census cost), bit-identical to stereo3d.stereo.sgm";
  m.def("match", &match, py::arg("left"), py::arg("right"), py::arg("max_disp") = 64, py::arg("census_w") = 9,
        py::arg("census_h") = 7, py::arg("p1") = 7, py::arg("p2") = 86, py::arg("n_paths") = 8,
        py::arg("lr_check") = 1.0f, py::arg("subpixel") = true, py::arg("median") = 3, py::arg("n_threads") = 4,
        "Returns (disparity float32 HxW with -1 = invalid, timings dict in ms)");
  m.def("aggregate", &aggregate, py::arg("C"), py::arg("p1") = 7, py::arg("p2") = 86, py::arg("n_paths") = 8,
        py::arg("n_threads") = 4);
  m.def("census", &census, py::arg("img"), py::arg("w") = 9, py::arg("h") = 7);
}
