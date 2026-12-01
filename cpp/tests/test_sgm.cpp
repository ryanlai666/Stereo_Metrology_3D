#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "sgm.hpp"

namespace {

// Smooth random texture: bilinear upsampling of a random grid.
std::vector<uint8_t> texture(int H, int W, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> u(0, 255);
  const int gh = H / 2 + 2, gw = W / 2 + 2;
  std::vector<float> g(static_cast<size_t>(gh) * gw);
  for (auto& v : g) v = static_cast<float>(u(rng));
  std::vector<uint8_t> img(static_cast<size_t>(H) * W);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const float fy = y * 0.5f, fx = x * 0.5f;
      const int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
      const float ay = fy - y0, ax = fx - x0;
      const float v = (1 - ay) * ((1 - ax) * g[y0 * gw + x0] + ax * g[y0 * gw + x0 + 1]) +
                      ay * ((1 - ax) * g[(y0 + 1) * gw + x0] + ax * g[(y0 + 1) * gw + x0 + 1]);
      img[static_cast<size_t>(y) * W + x] = static_cast<uint8_t>(std::lround(v));
    }
  return img;
}

// Naive single-direction recursion used as an independent reference for one horizontal path.
std::vector<int> naive_path_lr(const std::vector<uint8_t>& C, int H, int W, int D, int p1, int p2) {
  std::vector<int> L(C.size());
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int d = 0; d < D; ++d) {
        const size_t i = (static_cast<size_t>(y) * W + x) * D + d;
        if (x == 0) {
          L[i] = C[i];
          continue;
        }
        const size_t pb = (static_cast<size_t>(y) * W + x - 1) * D;
        int mn = L[pb];
        for (int k = 1; k < D; ++k) mn = std::min(mn, L[pb + k]);
        int best = L[pb + d];
        if (d > 0) best = std::min(best, L[pb + d - 1] + p1);
        if (d < D - 1) best = std::min(best, L[pb + d + 1] + p1);
        best = std::min(best, mn + p2);
        L[i] = C[i] + best - mn;
      }
  return L;
}

}  // namespace

TEST(Census, BitOrder) {
  const std::vector<uint8_t> img = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const auto c = sgm::census(img.data(), 3, 3, 3, 3);
  EXPECT_EQ(c[4], 0b00001111u);  // neighbours 1..4 are darker than the centre 5
}

TEST(Aggregate, TwoOppositeHorizontalPathsMatchNaiveRecursion) {
  const int H = 5, W = 17, D = 6, p1 = 3, p2 = 20;
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> u(0, 40);
  std::vector<uint8_t> C(static_cast<size_t>(H) * W * D);
  for (auto& v : C) v = static_cast<uint8_t>(u(rng));
  // With 4 paths, S = L(->) + L(<-) + L(down) + L(up). Mirror the volume horizontally to get L(<-).
  const auto lr = naive_path_lr(C, H, W, D, p1, p2);
  std::vector<uint8_t> Cm(C.size());
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int d = 0; d < D; ++d)
        Cm[(static_cast<size_t>(y) * W + (W - 1 - x)) * D + d] = C[(static_cast<size_t>(y) * W + x) * D + d];
  const auto rl_m = naive_path_lr(Cm, H, W, D, p1, p2);
  // vertical paths: transpose
  std::vector<uint8_t> Ct(C.size());
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int d = 0; d < D; ++d)
        Ct[(static_cast<size_t>(x) * H + y) * D + d] = C[(static_cast<size_t>(y) * W + x) * D + d];
  const auto tb_t = naive_path_lr(Ct, W, H, D, p1, p2);
  std::vector<uint8_t> Ctm(C.size());
  for (int x = 0; x < W; ++x)
    for (int y = 0; y < H; ++y)
      for (int d = 0; d < D; ++d)
        Ctm[(static_cast<size_t>(x) * H + (H - 1 - y)) * D + d] = Ct[(static_cast<size_t>(x) * H + y) * D + d];
  const auto bt_tm = naive_path_lr(Ctm, W, H, D, p1, p2);

  const auto S = sgm::aggregate(C.data(), H, W, D, p1, p2, 4, 2);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int d = 0; d < D; ++d) {
        const int expect = lr[(static_cast<size_t>(y) * W + x) * D + d] +
                           rl_m[(static_cast<size_t>(y) * W + (W - 1 - x)) * D + d] +
                           tb_t[(static_cast<size_t>(x) * H + y) * D + d] +
                           bt_tm[(static_cast<size_t>(x) * H + (H - 1 - y)) * D + d];
        ASSERT_EQ(S[(static_cast<size_t>(y) * W + x) * D + d], expect) << y << "," << x << "," << d;
      }
}

TEST(Match, FrontoParallelPlaneIntegerDisparityIsExact) {
  const int H = 60, W = 120, dtrue = 7;
  const auto base = texture(H, W + dtrue, 3);
  std::vector<uint8_t> left(static_cast<size_t>(H) * W), right(static_cast<size_t>(H) * W);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      left[static_cast<size_t>(y) * W + x] = base[static_cast<size_t>(y) * (W + dtrue) + x];
      right[static_cast<size_t>(y) * W + x] = base[static_cast<size_t>(y) * (W + dtrue) + x + dtrue];
    }
  sgm::Params p;
  p.max_disp = 16;
  p.median = 0;
  const auto d = sgm::match(left.data(), right.data(), H, W, p);
  int ok = 0, n = 0;
  for (int y = 5; y < H - 5; ++y)
    for (int x = dtrue + 10; x < W - 10; ++x, ++n) ok += (std::lround(d[static_cast<size_t>(y) * W + x]) == dtrue);
  EXPECT_GT(static_cast<double>(ok) / n, 0.99);
}
