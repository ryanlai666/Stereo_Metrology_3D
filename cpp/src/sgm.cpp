#include "sgm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#define SGM_AVX2 1
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sgm {
namespace {

using clock_t_ = std::chrono::steady_clock;
constexpr uint16_t kSentinel = 0xFFFF;  // "infinite" path cost; saturating adds keep it infinite

double ms_since(clock_t_::time_point t0) {
  return std::chrono::duration<double, std::milli>(clock_t_::now() - t0).count();
}

inline int round_up(int v, int m) { return (v + m - 1) / m * m; }

// Internal layout -------------------------------------------------------------------------------------
//   cost volume / S : stride Dv = round_up(D, 16) per pixel (lanes d >= D are padding, never read back)
//   path buffers    : stride P = Dv + 2 per pixel; element 0 and elements D+1 .. P-1 hold kSentinel and
//                     element 1 + d holds L(d). The sentinels make the d-1 / d+1 neighbours branch-free.
struct Layout {
  int D, Dv, P;
  explicit Layout(int d) : D(d), Dv(round_up(d, 16)), P(round_up(d, 16) + 2) {}
};

// L = C + min(prev[d], prev[d-1] + P1, prev[d+1] + P1, min(prev) + P2) - min(prev); S += L.
// Returns min_d L. prev/out point at the start of a padded path buffer.
inline uint16_t step(const uint16_t* prev, uint16_t pm, const uint8_t* cost, uint16_t* out, uint16_t* s,
                     const Layout& L, uint16_t p1, uint16_t p2) {
#if SGM_AVX2
  const __m256i vp1 = _mm256_set1_epi16(static_cast<short>(p1));
  const __m256i vjump = _mm256_set1_epi16(static_cast<short>(pm + p2));
  const __m256i vpm = _mm256_set1_epi16(static_cast<short>(pm));
  __m256i vmin = _mm256_set1_epi16(static_cast<short>(kSentinel));
  for (int d = 0; d < L.Dv; d += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + 1 + d));
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + d));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + 2 + d));
    const __m256i nb = _mm256_adds_epu16(_mm256_min_epu16(lo, hi), vp1);
    const __m256i best = _mm256_min_epu16(_mm256_min_epu16(a, nb), vjump);
    const __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cost + d)));
    __m256i v = _mm256_add_epi16(c, _mm256_sub_epi16(best, vpm));
    if (d + 16 > L.D) {  // last chunk: padding lanes become sentinels
      alignas(32) uint16_t tmp[16];
      _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v);
      for (int k = L.D - d; k < 16; ++k) tmp[k] = kSentinel;
      v = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 1 + d), v);
    vmin = _mm256_min_epu16(vmin, v);
    __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + d));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(s + d), _mm256_add_epi16(sv, v));
  }
  __m128i m = _mm_min_epu16(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1));
  return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_minpos_epu16(m)) & 0xFFFF);
#else
  const int mn = pm, jump = pm + p2;
  uint16_t out_min = kSentinel;
  for (int d = 0; d < L.D; ++d) {
    int best = std::min<int>(prev[1 + d], std::min<int>(prev[d], prev[2 + d]) + p1);
    best = std::min(best, jump);
    const uint16_t v = static_cast<uint16_t>(cost[d] + best - mn);
    out[1 + d] = v;
    s[d] = static_cast<uint16_t>(s[d] + v);
    out_min = std::min(out_min, v);
  }
  return out_min;
#endif
}

inline uint16_t init(const uint8_t* cost, uint16_t* out, uint16_t* s, const Layout& L) {
  uint16_t m = kSentinel;
  for (int d = 0; d < L.D; ++d) {
    out[1 + d] = cost[d];
    s[d] = static_cast<uint16_t>(s[d] + cost[d]);
    m = std::min<uint16_t>(m, cost[d]);
  }
  return m;
}

void set_sentinels(uint16_t* buf, const Layout& L) {
  buf[0] = kSentinel;
  for (int k = L.D + 1; k < L.P; ++k) buf[k] = kSentinel;
}

std::vector<uint8_t> cost_volume_strided(const uint64_t* cl, const uint64_t* cr, int H, int W, int D, int stride,
                                         int nbits, int n_threads) {
  std::vector<uint8_t> C(static_cast<size_t>(H) * W * stride, 0);
#pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      uint8_t* c = &C[(static_cast<size_t>(y) * W + x) * stride];
      const uint64_t l = cl[static_cast<size_t>(y) * W + x];
      const uint64_t* r = &cr[static_cast<size_t>(y) * W];
      const int dmax = std::min(D, x + 1);
      for (int d = 0; d < dmax; ++d) c[d] = static_cast<uint8_t>(std::popcount(l ^ r[x - d]));
      for (int d = dmax; d < D; ++d) c[d] = static_cast<uint8_t>(nbits);
    }
  }
  return C;
}

// S (stride Dv) from a cost volume with stride Dv.
std::vector<uint16_t> aggregate_strided(const uint8_t* C, int H, int W, const Layout& L, int p1, int p2,
                                        int n_paths, int n_threads) {
  const int Dv = L.Dv, P = L.P;
  std::vector<uint16_t> S(static_cast<size_t>(H) * W * Dv, 0);
  auto at = [&](int y, int x) { return (static_cast<size_t>(y) * W + x) * Dv; };
  const uint16_t P1 = static_cast<uint16_t>(p1), P2 = static_cast<uint16_t>(p2);

  // horizontal paths: rows are independent
  for (int dx : {+1, -1}) {
#pragma omp parallel num_threads(n_threads)
    {
      std::vector<uint16_t> a(P + 16), b(P + 16);
      set_sentinels(a.data(), L);
      set_sentinels(b.data(), L);
#pragma omp for schedule(static)
      for (int y = 0; y < H; ++y) {
        uint16_t* prev = a.data();
        uint16_t* cur = b.data();
        const int x0 = dx > 0 ? 0 : W - 1;
        uint16_t pm = init(&C[at(y, x0)], prev, &S[at(y, x0)], L);
        for (int x = x0 + dx; x >= 0 && x < W; x += dx) {
          pm = step(prev, pm, &C[at(y, x)], cur, &S[at(y, x)], L, P1, P2);
          std::swap(prev, cur);
        }
      }
    }
  }

  // vertical and diagonal paths: sweep rows; the pixels of one row are independent
  std::vector<std::array<int, 2>> dirs = {{+1, 0}, {-1, 0}};
  if (n_paths == 8) {
    dirs.push_back({+1, +1});
    dirs.push_back({+1, -1});
    dirs.push_back({-1, +1});
    dirs.push_back({-1, -1});
  }
  std::vector<uint16_t> prev_row(static_cast<size_t>(W) * P + 16), cur_row(static_cast<size_t>(W) * P + 16);
  for (int x = 0; x < W; ++x) {
    set_sentinels(&prev_row[static_cast<size_t>(x) * P], L);
    set_sentinels(&cur_row[static_cast<size_t>(x) * P], L);
  }
  std::vector<uint16_t> prev_min(W), cur_min(W);
  for (const auto& dir : dirs) {
    const int dy = dir[0], dx = dir[1];
    const int y0 = dy > 0 ? 0 : H - 1;
    for (int x = 0; x < W; ++x) prev_min[x] = init(&C[at(y0, x)], &prev_row[static_cast<size_t>(x) * P], &S[at(y0, x)], L);
    for (int y = y0 + dy; y >= 0 && y < H; y += dy) {
#pragma omp parallel for schedule(static) num_threads(n_threads)
      for (int x = 0; x < W; ++x) {
        const int xp = x - dx;
        uint16_t* out = &cur_row[static_cast<size_t>(x) * P];
        if (xp < 0 || xp >= W) {
          cur_min[x] = init(&C[at(y, x)], out, &S[at(y, x)], L);
        } else {
          cur_min[x] = step(&prev_row[static_cast<size_t>(xp) * P], prev_min[xp], &C[at(y, x)], out, &S[at(y, x)],
                            L, P1, P2);
        }
      }
      std::swap(prev_row, cur_row);
      std::swap(prev_min, cur_min);
    }
  }
  return S;
}

std::vector<uint64_t> census_impl(const uint8_t* img, int H, int W, int cw, int ch, int n_threads) {
  if (cw * ch - 1 > 64) throw std::invalid_argument("census window too large for 64 bits");
  const int rw = cw / 2, rh = ch / 2;
  const int Wp = W + 2 * rw, Hp = H + 2 * rh;
  std::vector<uint8_t> pad(static_cast<size_t>(Hp) * Wp);
  for (int y = 0; y < Hp; ++y) {
    const int sy = std::clamp(y - rh, 0, H - 1);
    for (int x = 0; x < Wp; ++x) pad[static_cast<size_t>(y) * Wp + x] = img[static_cast<size_t>(sy) * W + std::clamp(x - rw, 0, W - 1)];
  }
  std::vector<uint64_t> out(static_cast<size_t>(H) * W, 0);
#pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int y = 0; y < H; ++y) {
    uint64_t* o = &out[static_cast<size_t>(y) * W];
    const uint8_t* centre = &pad[static_cast<size_t>(y + rh) * Wp + rw];
    int bit = 0;
    for (int dy = -rh; dy <= rh; ++dy) {
      for (int dx = -rw; dx <= rw; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const uint8_t* nb = &pad[static_cast<size_t>(y + rh + dy) * Wp + rw + dx];
        const uint64_t mask = uint64_t{1} << bit;
        for (int x = 0; x < W; ++x) o[x] |= (nb[x] < centre[x]) ? mask : 0;
        ++bit;
      }
    }
  }
  return out;
}

}  // namespace

std::vector<uint64_t> census(const uint8_t* img, int H, int W, int cw, int ch) {
  return census_impl(img, H, W, cw, ch, 1);
}

std::vector<uint8_t> cost_volume(const uint64_t* cl, const uint64_t* cr, int H, int W, int D, int nbits,
                                 int n_threads) {
  return cost_volume_strided(cl, cr, H, W, D, D, nbits, n_threads);
}

std::vector<uint16_t> aggregate(const uint8_t* C, int H, int W, int D, int p1, int p2, int n_paths, int n_threads) {
  const Layout L(D);
  std::vector<uint8_t> Cp(static_cast<size_t>(H) * W * L.Dv, 0);
  for (size_t i = 0; i < static_cast<size_t>(H) * W; ++i) std::memcpy(&Cp[i * L.Dv], &C[i * D], D);
  const auto Sp = aggregate_strided(Cp.data(), H, W, L, p1, p2, n_paths, n_threads);
  std::vector<uint16_t> S(static_cast<size_t>(H) * W * D);
  for (size_t i = 0; i < static_cast<size_t>(H) * W; ++i) std::memcpy(&S[i * D], &Sp[i * L.Dv], D * sizeof(uint16_t));
  return S;
}

std::vector<float> match(const uint8_t* left, const uint8_t* right, int H, int W, const Params& p, Timings* t) {
  if (p.n_paths != 4 && p.n_paths != 8) throw std::invalid_argument("n_paths must be 4 or 8");
  if (p.median > 1 && p.median != 3) throw std::invalid_argument("only a 3x3 median is implemented");
  const int D = p.max_disp;
  const Layout L(D);
  const int Dv = L.Dv;
  const int nbits = p.census_w * p.census_h - 1;
  if (nbits + 2 * p.p2 > 0xFFFF / 8) throw std::invalid_argument("P2 too large for 16-bit path sums");
  const size_t HW = static_cast<size_t>(H) * W;

  auto t0 = clock_t_::now();
  const auto cl = census_impl(left, H, W, p.census_w, p.census_h, p.n_threads);
  const auto cr = census_impl(right, H, W, p.census_w, p.census_h, p.n_threads);
  if (t) t->census_ms = ms_since(t0);

  t0 = clock_t_::now();
  const auto C = cost_volume_strided(cl.data(), cr.data(), H, W, D, Dv, nbits, p.n_threads);
  if (t) t->cost_ms = ms_since(t0);

  t0 = clock_t_::now();
  const auto S = aggregate_strided(C.data(), H, W, L, p.p1, p.p2, p.n_paths, p.n_threads);
  if (t) t->aggregate_ms = ms_since(t0);

  t0 = clock_t_::now();
  std::vector<float> disp(HW), dr(HW);
#pragma omp parallel num_threads(p.n_threads)
  {
    std::vector<uint32_t> bval(W);
    std::vector<int> bidx(W);
#pragma omp for schedule(static)
  for (int y = 0; y < H; ++y) {
    // right-image disparity dR(x) = argmin_d S(y, x + d, d), computed by one sequential sweep over S:
    // pixel x' = x + d offers S(x', d) to dR(x' - d). For a fixed x the offers arrive in increasing d,
    // so a strict '<' keeps the first minimum exactly like np.argmin.
    std::fill(bval.begin(), bval.end(), std::numeric_limits<uint32_t>::max());
    std::fill(bidx.begin(), bidx.end(), 0);
    for (int xs = 0; xs < W; ++xs) {
      const uint16_t* s = &S[(static_cast<size_t>(y) * W + xs) * Dv];
      const int dmax = std::min(D, xs + 1);
      for (int d = 0; d < dmax; ++d) {
        const int x = xs - d;
        if (s[d] < bval[x]) {
          bval[x] = s[d];
          bidx[x] = d;
        }
      }
    }
    for (int x = 0; x < W; ++x) dr[static_cast<size_t>(y) * W + x] = static_cast<float>(bidx[x]);

    for (int x = 0; x < W; ++x) {
      const uint16_t* s = &S[(static_cast<size_t>(y) * W + x) * Dv];
      int best = 0;
#if SGM_AVX2
      // first minimum via SSE4.1 PHMINPOSUW on 8-lane chunks (chunks visited in increasing d)
      uint32_t bv = std::numeric_limits<uint32_t>::max();
      for (int d = 0; d < D; d += 8) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + d));
        if (d + 8 > D) {
          alignas(16) uint16_t tmp[8];
          _mm_store_si128(reinterpret_cast<__m128i*>(tmp), v);
          for (int k = D - d; k < 8; ++k) tmp[k] = kSentinel;
          v = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
        }
        const int r = _mm_cvtsi128_si32(_mm_minpos_epu16(v));
        const uint32_t mv = static_cast<uint32_t>(r & 0xFFFF);
        if (mv < bv) {
          bv = mv;
          best = d + ((r >> 16) & 0x7);
        }
      }
#else
      for (int d = 1; d < D; ++d)
        if (s[d] < s[best]) best = d;  // first minimum, like np.argmin
#endif
      float v = static_cast<float>(best);
      if (p.subpixel && best > 0 && best < D - 1) {
        const double c0 = s[best - 1], c1 = s[best], c2 = s[best + 1];
        const double den = c0 - 2.0 * c1 + c2;
        const double off = den > 0 ? (c0 - c2) / (2.0 * std::max(den, 1e-12)) : 0.0;
        v = static_cast<float>(static_cast<double>(best) + static_cast<double>(static_cast<float>(off)));
      }
      disp[static_cast<size_t>(y) * W + x] = v;
    }
  }
  }  // omp parallel

  if (p.median > 1) {
    std::vector<float> m(HW);
#pragma omp parallel for schedule(static) num_threads(p.n_threads)
    for (int y = 0; y < H; ++y) {
      std::array<float, 9> w{};
      for (int x = 0; x < W; ++x) {
        int k = 0;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx)
            w[k++] = disp[static_cast<size_t>(std::clamp(y + dy, 0, H - 1)) * W + std::clamp(x + dx, 0, W - 1)];
        std::nth_element(w.begin(), w.begin() + 4, w.end());
        m[static_cast<size_t>(y) * W + x] = w[4];
      }
    }
    disp.swap(m);
  }

  if (p.lr_check > 0) {
#pragma omp parallel for schedule(static) num_threads(p.n_threads)
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        float& dl = disp[static_cast<size_t>(y) * W + x];
        const double xr = std::nearbyint(static_cast<double>(x) - static_cast<double>(dl));
        bool ok = xr >= 0 && xr < W;
        if (ok) {
          const float diff = std::fabs(dl - dr[static_cast<size_t>(y) * W + static_cast<int>(xr)]);
          ok = diff <= p.lr_check;
        }
        if (!ok) dl = kInvalid;
      }
    }
  }
  if (t) t->post_ms = ms_since(t0);
  return disp;
}

}  // namespace sgm
