// Semi-global matching (Hirschmueller, PAMI 2008) with census cost.
// Integer arithmetic and tie-breaking follow src/stereo3d/stereo/sgm.py exactly, so the Python reference
// and this implementation produce identical disparity maps.
#pragma once

#include <cstdint>
#include <vector>

namespace sgm {

struct Params {
  int max_disp = 64;    // disparities 0 .. max_disp-1
  int census_w = 9;     // census window (centre excluded, w*h-1 <= 63 bits)
  int census_h = 7;
  int p1 = 7;           // small-jump penalty
  int p2 = 86;          // large-jump penalty
  int n_paths = 8;      // 4 or 8 aggregation directions
  float lr_check = 1.f; // max |dL - dR|; <= 0 disables
  bool subpixel = true; // parabola fit
  int median = 3;       // median filter size (0/1 disables, 3 supported)
  int n_threads = 4;
};

struct Timings {
  double census_ms = 0, cost_ms = 0, aggregate_ms = 0, post_ms = 0;
};

constexpr float kInvalid = -1.f;

// Census transform with edge (clamped) borders. Output H*W.
std::vector<uint64_t> census(const uint8_t* img, int H, int W, int cw, int ch);

// Matching cost C[(y*W + x)*D + d] = popcount(cl ^ cr(x-d)); x-d < 0 -> number of census bits.
std::vector<uint8_t> cost_volume(const uint64_t* cl, const uint64_t* cr, int H, int W, int D, int nbits,
                                 int n_threads);

// Path aggregation: S = sum_r L_r. Returns H*W*D uint16.
std::vector<uint16_t> aggregate(const uint8_t* C, int H, int W, int D, int p1, int p2, int n_paths,
                                int n_threads);

// Full pipeline. Returns H*W float disparities (kInvalid for rejected pixels).
std::vector<float> match(const uint8_t* left, const uint8_t* right, int H, int W, const Params& p,
                         Timings* t = nullptr);

}  // namespace sgm
