# Memora — Algorithm Design and Analysis

Companion to the README for **CS3212 Design and Analysis of Algorithms**. The
README says what Memora does and what it found; this file proves the claims,
analyses every algorithm, and maps the project onto the syllabus. It is split
into four parts, one per team member for the CVV.

| Part | Topic | Syllabus | Course outcomes | Code |
|---|---|---|---|---|
| 1 | Problem formulation, ILP, NP-hardness | Unit VI | CO1, CO4 | `scoring.*`, `knapsack.hpp`, `metrics.*` |
| 2 | Graph model, DFS, Tarjan, pair damage, cuts | Units I, V | CO3, CO5 | `graph.*`, `tarjan.*` |
| 3 | Greedy strategy, proofs, data structures | Unit IV (greedy) | CO2, CO6 | `policies.*` |
| 4 | DP, backtracking (branch & bound), experiments | Units III, IV, I | CO2, CO3 | `knapsack.*`, `benchmark.*`, `tests/` |

Project-topic fit: *Graph theoretic algorithms* (topic 10 in the course list).

Live demo for the viva: `MEMORA.bat` → option 2 on Windows, or `make trace`
(`./bin/memora --trace`). It prints one 16-memory graph with every quantity
below: D(v), articulation points, value density, eviction order and repair
edges. It then runs value_greedy and LRU on the same input.

With no `--seed`, it picks the seed (out of 200) where CAFA and value_greedy
evict *different* memories and CAFA keeps the most connectivity, and it says
so in the output. `--seed N` chooses a specific seed. This is an illustration;
the claims rest on the multi-seed sweeps. The seed it picks differs between
GCC and MSVC builds, because the random data differs.

The website (`MEMORA.bat` → option 6) runs on the same C++ engine. Its graph
view, policy benchmark and step-by-step eviction are all `memora --web` output,
and the header badge reads `ENGINE: C++`. If asked whether the website is the
real algorithm: yes when that badge shows; `ENGINE: JS PREVIEW` means it was
opened without the server and is running the JavaScript port.

---

## Part 1 — Problem formulation and intractability

### 1.1 The problem, stated precisely

**Input.** Memories `1..n`, each with size `s_i > 0` (MB) and retention value
`v_i ∈ [0, 1]`; a relationship graph `G = (V, E)`; a requirement `B` (MB to free).

**Output.** A set `S ⊆ V` to evict.

**Constraint.** `Σ_{i∈S} s_i ≥ B` (free at least `B`).

**Objective.** minimise `Σ_{i∈S} v_i` (lose as little value as possible).

The value of a memory combines what it is worth on its own with what the graph
says it holds together:

```
v_i  = (1 − w_C) · U_i  +  w_C · C_i
U_i  = (0.35·importance + 0.20·usage + 0.15·freshness) / 0.70      (each rank-normalised to [0,1])
C_i  = cut_weight · sqrt(D(i) / D_max)  +  (1 − cut_weight) · wdeg(i) / wdeg_max
```

`D(i)` is the pair damage from Part 2. Defaults: `w_C = 0.3`, `cut_weight = 0.7`.

Why a ratio rather than the proposal's weighted sum `w1·A + w2·S + …`: size is
the *benefit* of deleting and value is the *cost*. Adding them treats "big" as
"worthless", and the weights stop meaning anything. Separating them turns the
problem into the covering knapsack below and gives the greedy key `ρ_i = v_i / s_i`.

Precision note: in `cafa_local` the context term `C_i` is recomputed after every
deletion, so the value of a set is not exactly the sum of fixed `v_i`. The model
is exact for `w_C = 0` (value_greedy) and for `cafa_static`; for `cafa_local` it
is the objective evaluated on the starting graph, which is how the benchmark
measures the greedy gap.

### 1.2 Integer linear program

```
minimise    Σ v_i · x_i
subject to  Σ s_i · x_i ≥ B
            x_i ∈ {0, 1}          (x_i = 1  ⇔  memory i is evicted)
```

This is a **minimum-cost covering knapsack**. Relaxing `x_i ∈ {0,1}` to
`0 ≤ x_i ≤ 1` gives the LP relaxation, which the greedy solves exactly
(Part 3, Theorem 3.1). That relaxation is also the bound branch and bound uses
(Part 4).

### 1.3 NP-hardness

**Decision version, EVICT.** Given `(s, v, B, K)`, is there `S` with
`Σ_S s_i ≥ B` and `Σ_S v_i ≤ K`?

**EVICT ∈ NP.** The certificate is `S`; checking both sums takes `O(n)`.

**KNAPSACK ≤ₚ EVICT.** 0/1 KNAPSACK asks: given weights `w_i`, profits `p_i`,
capacity `W` and target `P`, is there `T` with `Σ_T w_i ≤ W` and `Σ_T p_i ≥ P`?

Map it to EVICT with `s_i = w_i`, `v_i = p_i`, `B = Σw − W`, `K = Σp − P`, and
take `S` = the complement of `T` (evict exactly what knapsack does not pack):

```
Σ_T w ≤ W   ⇔   Σ_S w = Σw − Σ_T w ≥ Σw − W = B
Σ_T p ≥ P   ⇔   Σ_S p = Σp − Σ_T p ≤ Σp − P = K
```

The map is computed in `O(n)` and `T` is a yes-certificate exactly when its
complement is. KNAPSACK is NP-complete, so **EVICT is NP-complete** and the
optimisation problem is **NP-hard**. Memora's values lie in `[0, 1]`; dividing
every profit by `max p_i` scales the objective without changing which set is
optimal. The chain back to Cook–Levin is SAT → 3-SAT → SUBSET-SUM → KNAPSACK → EVICT.

The `w_C = 0` case *is* this problem, so adding the graph term cannot make it easier.

**Consequence.** Unless P = NP there is no polynomial exact algorithm. That is
the justification for a greedy, and also why the greedy has to be measured
against an exact answer on instances small enough to solve (Part 4).

### 1.4 Why the O(n·B) DP does not contradict this

The DP runs in `O(n · B')`, where `B' = ⌈B · scale⌉` is the requirement counted
in units. That is polynomial in the *value* of `B` but exponential in its *bit
length* `log B'`, so it is **pseudo-polynomial**. Input size is measured in
bits, so this is not a polynomial algorithm for an NP-hard problem.

The DP also needs integer sizes. At the original 1 MB resolution the rounding
changed the instance enough that greedy appeared to beat the "optimum" (−3.55%
on one seed). The benchmark now runs it at 1/1000 MB (B' ≈ 10⁵ units at n = 120)
and checks it against the exact real-valued branch and bound. The two agree on
every instance.

### 1.5 How "good eviction" is measured (metrics)

- **pairwise_retention.** Among the memories that survive, the share of
  originally connected pairs that are still connected.
- **neighbourhood_retention.** The same on 1-hop neighbourhoods, using the
  original edges so that repair edges cannot inflate it.
- **context_query_success.** Related pairs at distance 2–3, sampled *before*
  eviction, that are still answerable afterwards. CAFA never optimises these
  pairs, which is what breaks the circularity of grading CAFA on pair damage.
- **importance_retained.** Share of *true* importance kept. Policies only ever
  see the noisy *observed* importance.

**Likely questions:**
- *Is the problem NP-hard or NP-complete?* The decision version is
  NP-complete; the optimisation version is NP-hard.
- *Why not just solve it exactly?* NP-hard. The exact solvers in Part 4 work at
  n ≈ 100–200 on this data, but cannot be trusted at n = 10,000 or on hard inputs.
- *Isn't the DP polynomial?* No. It is pseudo-polynomial: polynomial in the
  value of B, exponential in its number of bits.
- *Write the ILP.* See 1.2.

---

## Part 2 — Graph algorithms

### 2.1 Building the graph

Each memory is a vertex, and an edge joins memories whose latent vectors are
similar (cosine similarity, weight = similarity). Comparing all pairs costs
`O(V²)`: 5×10⁷ comparisons at V = 10,000.

`build_graph` instead groups memories by category, compares within groups,
and samples a fixed number of cross-category candidates (randomised):

```
O( Σ_c |cat_c|²  +  V · cross_samples )
```

It keeps a mutual-nearest-neighbour backbone, then fills a global edge budget
so the average degree hits its target. Density is a controlled variable
because it decides whether structure matters (Part 4). Adjacency lists use
`O(V + E)` space, and a deletion is an `O(1)` flag flip.

### 2.2 Articulation points — Tarjan's DFS

The DFS assigns each vertex a discovery time `disc[v]` and computes
`low[v]` = the smallest `disc` reachable from `v`'s DFS subtree using tree edges
plus at most one back edge.

**Lemma (undirected DFS).** Every non-tree edge joins a vertex to one of its
ancestors. There are no cross edges: when the DFS explores `u`, any unvisited
neighbour becomes `u`'s descendant.

**Theorem 2.1.** A non-root `v` is an articulation point ⇔ it has a DFS child
`c` with `low[c] ≥ disc[v]`. The root is an articulation point ⇔ it has ≥ 2
DFS children.

*Proof (⇐, non-root).* `low[c] ≥ disc[v]` means no edge leaves `subtree(c)`
for a proper ancestor of `v`. By the lemma, an edge leaving `subtree(c)` can
only go to an ancestor, so every one goes to `v`. Removing `v` therefore
separates `subtree(c)` from `parent(v)`.

*Proof (⇒, non-root).* Suppose every child `c` has `low[c] < disc[v]`. Then
each child subtree has a back edge to a proper ancestor of `v`. Everything
outside `subtree(v)` is connected through the remaining tree, so removing `v`
leaves the graph connected: `v` is not a cut vertex.

*Root.* By the lemma, two different child subtrees of the root have no edge
between them, so they are connected only through the root. ∎

`tarjan.cpp` handles the root with no special case. `disc[root] = 0`, so every
child of the root satisfies `low ≥ disc[root]` and is recorded as a separated
piece; with one child, the formula below gives D = 0.

### 2.3 Graded damage D(v)

A yes/no flag cannot rank. Cutting off one leaf and halving a 1,000-node
cluster are both "articulation point". So the same DFS computes how many
connected pairs each removal destroys.

Let `v`'s component have `n_c` vertices. Removing `v` splits the other
`n_c − 1` vertices into:

- the *separated subtrees* `c_1 … c_k`: the children with `low[c] ≥ disc[v]`,
  with sizes from `sub[c]`, which the DFS already counts;
- the *rest*, `r = n_c − 1 − Σ c_i`: the parent side plus every non-separated
  child, which all stay connected to each other (proof of Theorem 2.1, ⇒).

```
D(v) = C(n_c − 1, 2) − Σ_i C(c_i, 2) − C(r, 2)
```

It counts pairs among the other vertices that are connected before and
disconnected after. Pairs that involve `v` itself are excluded, because every
deletion loses those and they carry no ranking information.

**Corollary.** `D(v) > 0` ⇔ `v` is an articulation point. If v is not one,
everything stays in one part, so D = 0. If it is, there are ≥ 2 non-empty
parts, and splitting `a + b` vertices into `a` and `b` alone destroys `a·b > 0`
pairs. The test suite checks this on 300 random graphs, against an oracle that
recomputes components after physically removing each vertex.

**Complexity.**
- The DFS pushes every live vertex once and scans every adjacency entry once,
  so `O(V + E)`.
- Computing D(v) sums over separated pieces, and `Σ_v |pieces(v)| ≤ V − 1`
  because each piece is a distinct child.
- Total time `O(V + E)` in one pass; space `O(V)`.

**Why iterative.** On a path graph the DFS recursion depth is `V`. At
V = 10,000 that overflows a default thread stack, and the crash looks like
memory corruption. `tarjan.cpp` keeps an explicit stack of (vertex,
next-edge-index).

### 2.4 Incremental update after a deletion

Deleting `v` can only change the component `v` was in, so
`update_after_delete(v)` re-runs the DFS from `v`'s neighbours alone. That
costs `O(V_c + E_c)` for that component, and components shrink as eviction
proceeds. The worst case over K deletions is `O(K · (V + E))`. The tests check
that the result is identical to a full rebuild (60 graphs × 8 deletions).

### 2.5 Connection to cuts and network flow (Unit V)

An articulation point is a **vertex cut of size 1**. **Menger's theorem**, the
vertex form of **max-flow min-cut**, generalises it: the minimum number of
vertices whose removal separates `s` from `t` equals the maximum number of
internally vertex-disjoint s–t paths.

You compute it with max-flow after *vertex splitting*: each `v` becomes
`v_in → v_out` with capacity 1, and Ford–Fulkerson runs on the result.

What this means for CAFA: a vertex that is part of a 2-vertex cut has
`D(v) = 0`, even though deleting it together with its partner disconnects the
graph. Tarjan only sees 1-connectivity. Edge-weighted minimum cuts, via
max-flow or Stoer–Wagner, are the named future-work extension.

**Likely questions:**
- *Complexity of Tarjan?* `O(V + E)` time and `O(V)` space, in one DFS.
- *Why does low[c] ≥ disc[v] mean v is a cut vertex?* See the proof of
  Theorem 2.1. The key fact is that undirected DFS has no cross edges.
- *Why is D(v) > 0 exactly for articulation points?* See the corollary in 2.3.
- *Why not recursion?* The DFS depth can reach `V`, which overflows the stack.
- *What does BFS give you here?* Connected components and distances. BFS
  discovery times have no ancestor structure, so it cannot find articulation
  points the way DFS low-links do.

---

## Part 3 — Greedy strategy and data structures

### 3.1 The CAFA greedy

Compute `ρ_i = v_i / s_i` (value lost per MB freed). Evict in increasing `ρ`
until `Σ s ≥ B`. In `cafa_local`, re-score the affected component after every
deletion (Part 2.4).

This is the **fractional-knapsack greedy**, applied to the covering form of
the problem.

**Theorem 3.1 (the greedy solves the LP relaxation).** Sort the items so that
`ρ_1 ≤ ρ_2 ≤ … ≤ ρ_n`, and let `k` be the first index where
`s_1 + … + s_k ≥ B`. Then `x = (1, …, 1, f, 0, …, 0)`, with
`f = (B − Σ_{i<k} s_i) / s_k`, is optimal for the LP of 1.2.

*Proof (exchange argument).* Take an optimal `x*` that differs from `x`. Then
some `i < j` has `x*_i < 1` and `x*_j > 0`: a pricier-per-MB item is used while
a cheaper one is not full. Move `δ` MB from `j` to `i`: raise `x_i` by `δ/s_i`
and lower `x_j` by `δ/s_j`. The MB freed is unchanged, and the cost changes by
`δ(ρ_i − ρ_j) ≤ 0`. Repeating this reaches the greedy form without ever
increasing the cost. ∎

**Theorem 3.2 (what the greedy guarantees on 0/1).** Let `G` be the greedy's
cost (take items `1..k` whole) and `OPT` the 0/1 optimum. Then

```
LP* ≤ OPT ≤ G = LP* + (1 − f)·v_k ≤ OPT + max_i v_i
```

*Proof.* `G` pays all of `v_k` where the LP pays `f·v_k`. Every 0/1 solution is
also feasible for the LP, so `LP* ≤ OPT`. ∎

Because values lie in `[0, 1]`, the greedy is never more than one memory's
worth of value above optimal. The *relative* gap therefore shrinks as the
budget grows. The greedy is **not** a constant-factor approximation, though: on
small budgets the relative gap can be large (77.6% on one 40-memory instance in
`results/backtrack.csv`). The test suite checks `OPT ≤ G ≤ OPT + max v` on 300
random instances.

The textbook greedy for the fractional problem is optimal; for the 0/1 problem
it is only a heuristic. The gap between those two is exactly what the
branch-and-bound bound exploits (Part 4).

### 3.2 Overshoot repair — never worse

Greedy overshoots. Walk the evicted list in **decreasing value** and restore
any memory whose return still leaves `freed ≥ B`.

**Theorem 3.3.** The repair pass keeps the solution feasible and never
increases the value lost.

*Proof.* It restores `x` only when `freed − s_x ≥ B`, so `freed ≥ B` holds
after every step (loop invariant). Each restore lowers the value lost by
`v_x ≥ 0`. ∎

It costs `O(K log K)` for the sort. Repair is a local improvement, not an
optimality guarantee. In the code's example (B = 10; X = 6 MB, worth 0.30;
Y = 10 MB, 0.60; Z = 4 MB, 0.28):
- the greedy takes X then Y, losing 0.90;
- repair restores X, losing 0.60;
- the optimum is X + Z, losing 0.58.

Measured over all n in `backtrack.csv`, the mean gap falls from 8.5% (greedy
alone) to 4.5% (greedy + repair).

### 3.3 Bridge repair (cafa_repair)

When a memory is evicted, its surviving neighbours (up to 12, ranked by edge
weight) are reconnected pairwise if they are similar enough (≥ 0.25). The
relationship then outlives its intermediary.

Cost per deletion is `O(min(deg,12)² · (deg + dim))`: `has_edge` is a linear
scan, and similarity is a dot product. These are synthetic edges, so the
evaluation reports them (`bridges_added`) and `neighbourhood_retention` ignores
them.

### 3.4 Data structures

| Structure | Where | Operations | Why |
|---|---|---|---|
| Binary min-heap with **lazy deletion** | `cafa()` | push / pop `O(log H)` | `std::priority_queue` has no decrease-key. A re-scored node is pushed again with a higher version number; a popped entry is skipped if the node is dead or the version is stale. The valid entry for each node is the newest, so the heap still returns the true minimum. |
| Doubly linked list + index array | `LRUList` | touch / evict `O(1)` | Move-to-front and evict-from-tail in constant time. |
| Adjacency list | `MemoryGraph` | scan neighbours `O(deg)` | `O(V + E)` space, cache-friendly DFS |
| Explicit DFS stack | `tarjan.cpp` | — | Iterative DFS, no stack overflow |
| 1-D DP table | `knapsack.cpp` | — | `O(B')` space instead of `O(n·B')` |

### 3.5 Complexity of every policy

`V` memories, `E` edges, `K` evictions, `H` heap size (≤ V + total re-pushes).

| Policy | Time | Main cost |
|---|---|---|
| random | `O(V)` | Shuffle |
| fifo, size_greedy | `O(V log V)` | Sort |
| lru | `O(V log V)` build, `O(1)` per eviction | Sort by recency, then pop the list tail |
| lfu | `O(V log V + K log V)` | Heap |
| value_greedy | `O(V log V + K log V)` | Rank normalisation, then heap |
| cafa_static | `O(V log V + V + E + K log V)` | One Tarjan pass, then heap |
| degree_cafa | `O(V log V + Σ_K deg · log H)` | Neighbours re-scored, no Tarjan |
| cafa_local | `O(V log V + K·(V + E) + R log H)` worst | Tarjan per deletion on one component; `R` = re-scored nodes |
| cafa_repair | cafa_local + `O(K · 12² · (deg + dim))` | Bridge repair |
| overshoot repair | `O(K log K)` | Sort by value |
| graph build | `O(Σ_c |cat_c|² + V · cross_samples)` | Not part of any policy, so timed separately |

In practice `cafa_local` is roughly 750–1,200× slower than `cafa_static` at
V = 10,000, depending on the machine (see the README runtime table), for
about 1.5 points of retention. That is why the README recommends `cafa_static` unless
the graph is very sparse.

**Likely questions:**
- *Why a ratio key?* It is the fractional-knapsack greedy, which is optimal for
  the LP relaxation (Theorem 3.1).
- *Is the greedy optimal?* No. It is within one item's value of OPT
  (Theorem 3.2), with a mean of 3.0% above optimal at V = 120.
- *Why lazy deletion?* There is no decrease-key; stale entries are skipped,
  and correctness follows from the version check.
- *What is value_greedy for?* It is CAFA with `w_C = 0`, the same algorithm
  with the graph switched off. The gap between it and cafa_local is the
  project's actual claim.
- *Does repair cheat?* Bridge repair adds synthetic edges, which is why
  `neighbourhood_retention` uses the original edges only.

---

## Part 4 — Dynamic programming, backtracking and experiments

### 4.1 Exact DP (Unit III)

`dp[j]` = minimum value lost by a subset that frees exactly `j` units, where
`j` saturates at `B'` (freeing more is allowed).

```
dp[0] = 0,   dp[j>0] = ∞
for each item i (u_i units, value v_i):
    for j = B' down to 0:
        dp[min(B', j + u_i)] = min( dp[min(B', j + u_i)],  dp[j] + v_i )
answer = dp[B']
```

**Optimal substructure.** An optimal subset of the first `i` items either
skips item `i` (then it is optimal for `i − 1` items at the same `j`) or uses
it (then it is optimal for `i − 1` items at `j − u_i`).

Iterating `j` *downwards* means each read sees the previous item's row, so
every item is used at most once (0/1 rather than unbounded).

Time `O(n · B')`, space `O(B')`. This is pseudo-polynomial (Part 1.4).
Checked against exhaustive search on 60 instances.

### 4.2 Backtracking with branch and bound (Unit IV)

`branch_and_bound_value_lost` in `knapsack.cpp` works directly on the real sizes.

1. Sort items by density `ρ` (`O(n log n)`). Build prefix sums of sizes and
   values.
2. Depth-first over the items. At item `i`, first **evict** it (the greedy
   choice), then **keep** it.
3. Prune the subtree when:
   - **infeasible:** items `i..n−1` cannot free the remaining requirement even
     all together; or
   - **bound:** `lost_so_far + LP(i, need) ≥ best_so_far`.
4. `LP(i, need)` is Theorem 3.1 applied to the remaining items, found by
   binary search on the prefix sums in `O(log n)`.

**Correctness.**
- `LP(i, need)` is a lower bound on the cost of completing the current
  partial solution, because every 0/1 completion is a fractional one. So a
  pruned subtree cannot contain anything better than `best`.
- Infeasible subtrees contain no solutions at all.
- Every other subtree is explored, so the search is exhaustive except where
  pruning is provably safe.
- Because "evict" is explored first, **the first leaf reached is exactly the
  greedy solution**. Everything after it either improves on the greedy or
  proves it optimal.

**Complexity.** The worst case is `O(2ⁿ log n)`, which is unavoidable for an
NP-hard problem. Measured (`results/backtrack.csv`, `figures/fig8_backtrack.png`):

| n | 2ⁿ subsets (brute force) | B&B nodes, worst of 5 seeds |
|---:|---:|---:|
| 20 | 1.0 × 10⁶ | 83 |
| 60 | 1.2 × 10¹⁸ | 251 |
| 120 | 1.3 × 10³⁶ | 333 |
| 200 | 1.6 × 10⁶⁰ | 675 |

At n = 20, brute force takes about 37 ms and branch and bound about 0.004 ms.
The three exact methods (brute force for n ≤ 20, the DP at 1/1000 MB, and
branch and bound) agree on every instance.

**Honest limit.** These instances are *uncorrelated*: value is not
proportional to size. When `v_i ∝ s_i`, every item has the same density, the
LP bound stops discriminating, and branch and bound degrades towards
exhaustive search. In a separate check, the mean node count at n = 60 was
about 118 for uncorrelated instances and about 263,000 for strongly
correlated ones. That is the expected behaviour of an exact method for an
NP-hard problem.

### 4.3 Validation (`make test`, 2,124 checks)

| What | Oracle |
|---|---|
| Tarjan: D(v) and articulation-point flag | Recompute components after removing each vertex (300 random graphs) |
| Incremental update | Full rebuild (60 graphs × 8 deletions) |
| Knapsack DP | Exhaustive search (60 instances) |
| Branch and bound | Exhaustive search on real sizes (300 instances); DP on integer sizes, 20–60 items (60 instances); chosen set feasible and sums to the reported value |
| Greedy guarantee | `OPT ≤ G ≤ OPT + max v` (300 instances) |
| Every policy | Frees ≥ B; deleted list matches the alive mask; repair never frees less than needed |
| Ablation | `w_C > 0` and `w_C = 0` make different decisions |
| Metrics | Bounds in [0, 1]; empty eviction scores exactly 1.0 |
| Determinism | Same seed gives the same evictions |

The new tests also fail when the code is wrong: multiplying the bound by 1.3
(an invalid bound) makes the brute-force comparison fail on the first
affected instance.

### 4.4 Results to quote

- **Structure pays, on sparse graphs.** At average degree 2, cafa_local keeps
  22.5 points more pairwise connectivity than value_greedy. By degree 12 the
  gap is 0.2 points: dense graphs survive almost any deletion. (README results
  table, `fig1_density.png`.)
- **Repair beats tuning.** cafa_repair keeps ≥ 0.997 pairwise retention at
  every density.
- **Greedy vs exact, V = 120, 8 seeds** (`results/knapsack.csv`):
  - value_greedy is 3.0% above optimal on average (worst 6.0%);
  - cafa_local is 3.4% above (worst 8.1%).
- **Incremental Tarjan costs roughly 750–1,200× the runtime for about 1.5
  points**, so cafa_static is the practical choice (README runtime table).
- **Caveat: everything is synthetic.** The generator plants the cluster
  structure CAFA exploits, so a real graph would be the strongest addition.

**Likely questions:**
- *How close is greedy to optimal?* 3–3.4% on average at V = 120, and provably
  within one memory's value (Theorem 3.2).
- *How do you know the optimum is right?* Three independent exact methods
  agree: brute force, the DP and branch and bound.
- *Why does the advantage vanish on dense graphs?* Dense graphs have almost no
  articulation points, so D(v) is 0 nearly everywhere and the structural term
  has nothing to protect.
- *Why branch and bound and not plain backtracking?* Plain backtracking only
  prunes infeasible branches. The LP bound also prunes branches that cannot
  beat the best answer so far, which cuts the search from 2ⁿ to a few hundred
  nodes here.
- *Is it still exponential?* Yes, in the worst case; see the honest limit in 4.2.
