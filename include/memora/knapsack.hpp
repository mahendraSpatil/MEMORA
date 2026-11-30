// Exact references for small instances.
//
// Freeing at least B bytes at minimum value lost is a minimum-cost covering
// knapsack: NP-hard, which is what justifies the greedy. But "greedy is
// reasonable because the problem is hard" is a much weaker claim than "greedy
// lands within 4% of optimal on 120-memory instances", and the second one
// costs an O(V*B) dynamic program to obtain.
//
// Run this on the small datasets only and report the gap.
#pragma once

#include <vector>

namespace memora {

// Minimum total value lost by any subset freeing at least required_mb.
// Sizes are discretised at `scale` units per MB.
double optimal_value_lost(const std::vector<double>& sizes_mb,
                          const std::vector<double>& values, double required_mb,
                          double scale = 1.0);

// Exhaustive reference for the test suite. Use with <= 20 items.
// Enumerates all 2^n subsets as bitmasks: O(n * 2^n), no pruning at all.
double brute_force_value_lost(const std::vector<double>& sizes_mb,
                              const std::vector<double>& values, double required_mb);

// -- Exact solver on real-valued sizes: backtracking with branch and bound --
//
// The DP above is exact only for integer sizes. Real sizes have to be scaled
// and rounded first, and at a coarse scale the "optimum" is the optimum of a
// different instance -- coarse enough and greedy can appear to beat it. This
// solver needs no rounding at all.
//
// Backtracking over items sorted by value density (cheapest value per MB
// first). At item i the search either evicts it or keeps it. A subtree is cut
// when
//
//   * the items left cannot free the remaining requirement even all together
//     (infeasible), or
//   * lost_so_far + LP(i, need) >= best answer found so far (bound),
//
// where LP(i, need) is the optimum of the LP relaxation over items i..n-1:
// take whole items in density order and a fraction of the last one -- the
// fractional-knapsack greedy, which is optimal for the relaxation. It is a
// valid lower bound because every integer solution is also a fractional one.
//
// The "evict" branch is explored first, so the first leaf reached is exactly
// the greedy solution; everything after that is the search improving on it
// or proving it cannot be improved.
//
// Worst case O(2^n log n) -- the problem is NP-hard, so no exact method
// avoids exponential worst cases -- but on realistic instances the bound
// prunes almost everything. Recursion depth is n, not 2^n.
struct BnBStats {
    long long nodes = 0;              // search-tree nodes visited
    long long pruned_bound = 0;       // subtrees cut by the LP bound
    long long pruned_infeasible = 0;  // subtrees cut because they cannot free enough
    bool optimal = true;              // false if node_limit stopped the search
};

// Minimum value lost by any subset freeing at least required_mb, or +inf if
// no subset can. If `chosen` is given it receives the evicted item indices.
double branch_and_bound_value_lost(const std::vector<double>& sizes_mb,
                                   const std::vector<double>& values, double required_mb,
                                   BnBStats* stats = nullptr,
                                   std::vector<int>* chosen = nullptr,
                                   long long node_limit = 50000000);

}  // namespace memora
