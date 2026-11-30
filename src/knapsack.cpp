#include "memora/knapsack.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace memora {

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
}

double optimal_value_lost(const std::vector<double>& sizes_mb,
                          const std::vector<double>& values, double required_mb,
                          double scale) {
    const std::size_t n = sizes_mb.size();
    const long long budget = static_cast<long long>(std::ceil(required_mb * scale));
    if (budget <= 0) return 0.0;

    std::vector<long long> units(n);
    long long total = 0;
    for (std::size_t i = 0; i < n; ++i) {
        units[i] = std::max<long long>(1, std::llround(sizes_mb[i] * scale));
        total += units[i];
    }
    if (total < budget) {
        double all = 0.0;
        for (double v : values) all += v;
        return all;
    }

    // dp[j] = minimum value lost by a subset that frees exactly j units,
    // with j saturating at the budget (freeing more than needed is allowed).
    std::vector<double> dp(static_cast<std::size_t>(budget) + 1, kInf);
    dp[0] = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const long long u = units[i];
        const double val = values[i];
        for (long long j = budget; j >= 0; --j) {
            const double cur = dp[static_cast<std::size_t>(j)];
            if (cur == kInf) continue;
            const long long k = (j + u > budget) ? budget : j + u;
            const double cand = cur + val;
            if (cand < dp[static_cast<std::size_t>(k)]) dp[static_cast<std::size_t>(k)] = cand;
        }
    }
    return dp[static_cast<std::size_t>(budget)];
}

double brute_force_value_lost(const std::vector<double>& sizes_mb,
                              const std::vector<double>& values, double required_mb) {
    const std::size_t n = sizes_mb.size();
    if (n > 20) throw std::invalid_argument("brute force is for tiny instances only");
    double best = kInf;
    const unsigned long long limit = 1ULL << n;
    for (unsigned long long mask = 0; mask < limit; ++mask) {
        double freed = 0.0, lost = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (mask & (1ULL << i)) {
                freed += sizes_mb[i];
                lost += values[i];
            }
        }
        if (freed >= required_mb && lost < best) best = lost;
    }
    return best;
}

namespace {

struct BranchAndBound {
    int n = 0;
    std::vector<double> s, v;    // sizes and values, sorted by density
    std::vector<int> id;         // sorted position -> original index
    std::vector<double> ps, pv;  // prefix sums of s and v, length n + 1
    double required = 0.0;
    double best = kInf;
    std::vector<char> take, best_take;
    long long limit = 0;
    BnBStats st;

    // Optimum of the LP relaxation over items i..n-1 with `need` MB still to
    // free: whole items in density order, then a fraction of item k.
    // O(log n) with prefix sums and a binary search for k.
    double lp_bound(int i, double need) const {
        if (need <= 0.0) return 0.0;
        if (ps[std::size_t(n)] - ps[std::size_t(i)] < need) return kInf;
        const double target = ps[std::size_t(i)] + need;
        // first k with ps[k + 1] >= target
        auto it = std::lower_bound(ps.begin() + i + 1, ps.end(), target);
        int k = static_cast<int>(it - ps.begin()) - 1;
        if (k >= n) k = n - 1;  // rounding guard: target a hair above ps[n]
        const double rest = target - ps[std::size_t(k)];
        return (pv[std::size_t(k)] - pv[std::size_t(i)]) +
               v[std::size_t(k)] * std::min(1.0, rest / s[std::size_t(k)]);
    }

    void search(int i, double freed, double lost) {
        if (st.nodes >= limit) {
            st.optimal = false;
            return;
        }
        ++st.nodes;
        if (freed >= required) {
            // Feasible. Values are non-negative, so evicting more only costs.
            if (lost < best) {
                best = lost;
                best_take = take;
            }
            return;
        }
        const double lb = (i < n) ? lp_bound(i, required - freed) : kInf;
        if (lb == kInf) {
            ++st.pruned_infeasible;
            return;
        }
        if (lost + lb >= best) {
            ++st.pruned_bound;
            return;
        }
        take[std::size_t(i)] = 1;  // evict item i: the greedy choice
        search(i + 1, freed + s[std::size_t(i)], lost + v[std::size_t(i)]);
        take[std::size_t(i)] = 0;  // keep item i
        search(i + 1, freed, lost);
    }
};

}  // namespace

double branch_and_bound_value_lost(const std::vector<double>& sizes_mb,
                                   const std::vector<double>& values, double required_mb,
                                   BnBStats* stats, std::vector<int>* chosen,
                                   long long node_limit) {
    const int n = static_cast<int>(sizes_mb.size());
    if (values.size() != sizes_mb.size())
        throw std::invalid_argument("sizes and values differ in length");

    BranchAndBound bb;
    bb.n = n;
    bb.required = required_mb;
    bb.limit = node_limit;
    bb.id.resize(std::size_t(n));
    for (int i = 0; i < n; ++i) bb.id[std::size_t(i)] = i;
    auto density = [&](int i) {
        const double sz = sizes_mb[std::size_t(i)];
        return values[std::size_t(i)] / (sz > 1e-12 ? sz : 1e-12);
    };
    std::sort(bb.id.begin(), bb.id.end(), [&](int a, int b) {
        const double da = density(a), db = density(b);
        if (da != db) return da < db;
        return a < b;
    });
    bb.s.resize(std::size_t(n));
    bb.v.resize(std::size_t(n));
    bb.ps.assign(std::size_t(n) + 1, 0.0);
    bb.pv.assign(std::size_t(n) + 1, 0.0);
    for (int k = 0; k < n; ++k) {
        bb.s[std::size_t(k)] = sizes_mb[std::size_t(bb.id[std::size_t(k)])];
        bb.v[std::size_t(k)] = values[std::size_t(bb.id[std::size_t(k)])];
        bb.ps[std::size_t(k) + 1] = bb.ps[std::size_t(k)] + bb.s[std::size_t(k)];
        bb.pv[std::size_t(k) + 1] = bb.pv[std::size_t(k)] + bb.v[std::size_t(k)];
    }
    bb.take.assign(std::size_t(n), 0);

    bb.search(0, 0.0, 0.0);

    if (chosen) {
        chosen->clear();
        if (bb.best < kInf)
            for (int k = 0; k < n; ++k)
                if (bb.best_take[std::size_t(k)]) chosen->push_back(bb.id[std::size_t(k)]);
        std::sort(chosen->begin(), chosen->end());
    }
    if (stats) *stats = bb.st;
    return bb.best;
}

}  // namespace memora
