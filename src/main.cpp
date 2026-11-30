// Memora command line.
//
//   memora --demo                       one configuration, table on stdout
//   memora --list                       available sweeps
//   memora --sweep density --out f.csv  one sweep to CSV
//   memora --all                        every sweep + the knapsack gap
//   memora --knapsack                   greedy vs exact optimum on small instances
//   memora --trace [--policy cafa_repair] one tiny graph, every step printed (viva demo)
//   memora --web generate|compare|steps  JSON for the website (tools/serve.py)
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "memora/benchmark.hpp"
#include "memora/generator.hpp"
#include "memora/graph.hpp"
#include "memora/metrics.hpp"
#include "memora/policies.hpp"
#include "memora/scoring.hpp"
#include "memora/tarjan.hpp"
#include "memora/web.hpp"

using namespace memora;

namespace {

void print_usage() {
    std::cout <<
        "Memora - context-aware memory eviction\n\n"
        "  --demo                 run one configuration and print a table\n"
        "  --list                 list available sweeps\n"
        "  --sweep <name>         run one sweep\n"
        "  --all                  run every sweep and the knapsack gap\n"
        "  --knapsack             greedy vs exact optimum on small instances\n"
        "  --trace                one small graph, every intermediate step printed\n"
        "  --policy <name>        policy for --trace (default cafa_repair)\n"
        "  --web <action>         JSON for the website: info, generate, compare, steps\n"
        "  --policies <a,b,...>   policies for --web compare (default all)\n"
        "  --bridges <float>      fraction of bridge memories (default 0.05)\n"
        "  --out <path>           CSV output path (default results/<sweep>.csv)\n"
        "  --n <int>              memories            (demo 1500, trace 16)\n"
        "  --degree <float>       average degree      (demo 4, trace 2.5)\n"
        "  --categories <int>     topic clusters      (demo 12, trace 3)\n"
        "  --budget <float>       fraction to free    (demo, default 0.25)\n"
        "  --w-context <float>    context weight      (demo, default 0.3)\n"
        "  --cut-weight <float>   damage vs degree    (demo, default 0.7)\n"
        "  --seed <int>           random seed         (demo 0, trace: picked)\n"
        "  --quiet                suppress progress\n";
}

void run_demo(const Config& cfg) {
    std::cout << "n=" << cfg.n << "  degree=" << cfg.target_degree
              << "  budget=" << cfg.budget_frac * 100 << "%"
              << "  w_context=" << cfg.w_context << "  cut_weight=" << cfg.cut_weight
              << "  seed=" << cfg.seed << "\n\n";

    std::vector<std::string> names;
    for (const auto& [k, fn] : policy_registry()) {
        (void)fn;
        names.push_back(k);
    }
    const std::vector<Row> rows = run_config(cfg, names);

    const std::vector<std::string> cols = {
        "policy", "n_deleted", "overshoot", "pairwise_retention",
        "neighbourhood_retention", "context_query_success", "importance_retained",
        "bridge_retention", "runtime_s"};
    const std::vector<std::string> head = {
        "policy", "del", "over", "pair_ret", "nbr_ret", "query_ok", "imp_ret",
        "bridge", "time_s"};

    std::vector<std::size_t> w(cols.size());
    for (std::size_t i = 0; i < cols.size(); ++i) w[i] = head[i].size();
    for (const auto& row : rows)
        for (std::size_t i = 0; i < cols.size(); ++i)
            for (const auto& [k, v] : row)
                if (k == cols[i]) w[i] = std::max(w[i], v.size());

    for (std::size_t i = 0; i < cols.size(); ++i)
        std::cout << std::setw(int(w[i]) + 2) << head[i];
    std::cout << "\n";
    for (std::size_t i = 0; i < cols.size(); ++i)
        std::cout << std::string(w[i] + 2, '-');
    std::cout << "\n";
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < cols.size(); ++i) {
            std::string val;
            for (const auto& [k, v] : row)
                if (k == cols[i]) val = v;
            std::cout << std::setw(int(w[i]) + 2) << val;
        }
        std::cout << "\n";
    }
    std::cout << "\nvalue_greedy is CAFA with w_C = 0: the gap between that row and\n"
                 "cafa_local is what the graph is actually buying.\n";
}

std::string num(double v, int prec) {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(prec);
    os << v;
    return os.str();
}

// --trace: one graph small enough to draw on a board, with every quantity the
// algorithm uses printed -- the Tarjan output (D(v), articulation points),
// the value and value density CAFA starts from, the order the greedy evicts
// in, any bridge-repair edges, and the ablation and LRU on the same input.
Store trace_store(const Config& cfg) {
    GeneratorParams gp;
    gp.n = cfg.n;
    gp.n_categories = cfg.n_categories;
    gp.bridge_fraction = cfg.bridge_fraction;
    gp.seed = cfg.seed;
    return generate_store(gp);
}

MemoryGraph trace_graph(const Store& store, const Config& cfg) {
    GraphParams ggp;
    ggp.target_degree = cfg.target_degree;
    ggp.seed = cfg.seed;
    return build_graph(store, ggp);
}

PolicyParams trace_params(const Config& cfg, const std::vector<double>& static_part) {
    PolicyParams pp;
    pp.w_context = cfg.w_context;
    pp.cut_weight = cfg.cut_weight;
    pp.transform = parse_transform(cfg.transform);
    pp.seed = cfg.seed;
    pp.static_part = &static_part;
    return pp;
}

// The policy a trace is contrasted with: the graph-blind ablation, unless
// that is the policy being traced.
std::string trace_contrast(const std::string& policy) {
    return policy == "value_greedy" ? "lru" : "value_greedy";
}

constexpr int kTraceSeeds = 200;

// With no --seed, --trace shows the seed (of the first kTraceSeeds) on which
// the traced policy and its contrast evict *different* memories and the traced
// policy keeps the most extra pairwise connectivity. Requiring different
// evictions matters: otherwise cafa_repair can "win" on identical decisions
// purely through its synthetic repair edges. The output says the seed was
// picked; it is an illustration, and the claims rest on the multi-seed sweeps.
std::uint64_t pick_trace_seed(Config cfg, const std::string& policy) {
    const std::string contrast = trace_contrast(policy);
    std::uint64_t best_seed = 0;
    double best_gap = 0.0;
    for (int s = 0; s < kTraceSeeds; ++s) {
        cfg.seed = static_cast<std::uint64_t>(s);
        const Store store = trace_store(cfg);
        const MemoryGraph graph = trace_graph(store, cfg);
        const std::vector<double> static_part = static_features(store).combined;
        const PolicyParams pp = trace_params(cfg, static_part);
        const std::vector<QueryPair> queries = sample_context_queries(graph, 60, 3, cfg.seed);
        const double required = cfg.budget_frac * store.total_size_mb();
        double ret[2] = {0.0, 0.0};
        std::vector<int> evicted[2];
        for (int k = 0; k < 2; ++k) {
            MemoryGraph w = graph;
            const EvictionResult r =
                find_policy(k == 0 ? policy : contrast)(store, w, required, pp);
            ret[k] = evaluate(store, graph, w, r, queries).pairwise_retention;
            evicted[k] = r.deleted;
            std::sort(evicted[k].begin(), evicted[k].end());
        }
        if (evicted[0] == evicted[1]) continue;
        if (ret[0] - ret[1] > best_gap + 1e-12) {
            best_gap = ret[0] - ret[1];
            best_seed = cfg.seed;
        }
    }
    return best_seed;
}

int run_trace(const Config& cfg, const std::string& policy, bool seed_picked) {
    PolicyFn fn = find_policy(policy);
    if (!fn) {
        std::cerr << "unknown policy: " << policy << "\n";
        return 2;
    }

    const Store store = trace_store(cfg);
    const MemoryGraph graph = trace_graph(store, cfg);
    const int n = graph.n();
    const auto at = [](int v) { return static_cast<std::size_t>(v); };

    // One O(V + E) Tarjan pass over the intact graph.
    StructuralIndex idx(graph);
    idx.rebuild();
    const std::vector<double>& dmg = idx.damage();

    // The value and value density CAFA starts from (same formulas as cafa()).
    const Transform tf = parse_transform(cfg.transform);
    const std::vector<double> static_part = static_features(store).combined;
    std::vector<double> wdeg(at(n), 0.0);
    for (int v = 0; v < n; ++v) wdeg[at(v)] = graph.weighted_degree(v);
    double wmax = n ? *std::max_element(wdeg.begin(), wdeg.end()) : 1.0;
    if (wmax <= 0.0) wmax = 1.0;
    const double dmax = std::max(1.0, n ? *std::max_element(dmg.begin(), dmg.end()) : 0.0);
    std::vector<double> ctx;
    structural_score(dmg, wdeg, dmax, wmax, cfg.cut_weight, tf, ctx);
    std::vector<double> value(at(n)), rho(at(n));
    for (int v = 0; v < n; ++v) {
        value[at(v)] = retention_value(static_part[at(v)], ctx[at(v)], cfg.w_context);
        rho[at(v)] = value_density(value[at(v)], store[v].size_mb);
    }

    std::vector<int> comp, comp_sizes;
    connected_components(graph, comp, comp_sizes);
    long long pairs = 0;
    for (int c : comp_sizes) pairs += static_cast<long long>(c) * (c - 1) / 2;

    std::cout << "Memora trace   n=" << n << "  degree=" << cfg.target_degree
              << "  budget=" << cfg.budget_frac * 100 << "%  policy=" << policy
              << "  seed=" << cfg.seed << "\n"
              << "w_context=" << cfg.w_context << "  cut_weight=" << cfg.cut_weight << "\n";
    if (seed_picked)
        std::cout << "(seed picked automatically: widest " << policy << " vs "
                  << trace_contrast(policy) << " gap among seeds 0-" << kTraceSeeds - 1
                  << "; use --seed N to choose)\n";
    std::cout << "\n";

    std::cout << "GRAPH  " << n << " memories, " << graph.edge_count() << " edges, "
              << comp_sizes.size() << " component(s), " << pairs << " connected pairs\n"
              << "edges:";
    int shown = 0;
    for (int v = 0; v < n; ++v)
        for (const auto& e : graph.adj(v))
            if (v < e.to) {
                if (shown % 10 == 0) std::cout << "\n ";
                std::cout << " " << v << "-" << e.to;
                ++shown;
            }
    std::cout << "\n\n";

    std::cout << "TARJAN (one DFS, O(V+E))   D(v) = connected pairs destroyed if v is removed\n"
              << "   id  cat  size_mb  importance  deg   D(v)  AP   bridge  C(v)    value    rho\n";
    for (int v = 0; v < n; ++v) {
        const Memory& m = store[v];
        std::cout << std::setw(5) << v << std::setw(5) << m.category << std::setw(9)
                  << num(m.size_mb, 2) << std::setw(12) << num(m.observed_importance, 3)
                  << std::setw(5) << graph.degree(v) << std::setw(7) << num(dmg[at(v)], 0)
                  << std::setw(4) << (dmg[at(v)] > 0 ? "yes" : "-") << std::setw(8)
                  << (m.is_bridge ? "yes" : "-") << std::setw(7) << num(ctx[at(v)], 3)
                  << std::setw(9) << num(value[at(v)], 3) << std::setw(8)
                  << num(rho[at(v)], 4) << "\n";
    }
    std::cout << "articulation points (D(v) > 0):";
    const std::vector<int> aps = idx.articulation_points();
    if (aps.empty()) std::cout << " none";
    for (int v : aps) std::cout << "  " << v << " (D=" << num(dmg[at(v)], 0) << ")";
    std::cout << "\n\n";

    const double required = cfg.budget_frac * store.total_size_mb();
    const std::vector<QueryPair> queries = sample_context_queries(graph, 60, 3, cfg.seed);
    const PolicyParams pp = trace_params(cfg, static_part);

    MemoryGraph working = graph;
    const EvictionResult res = fn(store, working, required, pp);

    std::cout << "EVICTION  free at least " << num(required, 2) << " MB ("
              << cfg.budget_frac * 100 << "% of " << num(store.total_size_mb(), 2) << " MB)\n";
    if (!res.steps.empty()) {
        std::cout << " step  node  size_mb   rho@pop   D(v)@pop  freed_mb\n";
        double freed = 0.0;
        int k = 0;
        for (const auto& st : res.steps) {
            freed += store[st.node].size_mb;
            std::cout << std::setw(5) << ++k << std::setw(6) << st.node << std::setw(9)
                      << num(store[st.node].size_mb, 2) << std::setw(10) << num(st.rho, 4)
                      << std::setw(11) << num(st.damage, 0) << std::setw(10) << num(freed, 2)
                      << "\n";
        }
        std::vector<int> restored;
        for (const auto& st : res.steps)
            if (working.alive(st.node)) restored.push_back(st.node);
        std::cout << "restored by the overshoot repair pass:";
        if (restored.empty()) std::cout << " none";
        for (int v : restored) std::cout << " memory " << v;
        std::cout << "\n";
    } else {
        std::cout << "evicted in order:";
        for (int v : res.deleted) std::cout << " " << v;
        std::cout << "\n";
    }
    if (!res.repair_edges.empty()) {
        std::cout << "bridge-repair edges added (synthetic):";
        for (const auto& [a, b] : res.repair_edges)
            std::cout << "  " << a << "-" << b << " (sim " << num(store.similarity(a, b), 2)
                      << ")";
        std::cout << "\n";
    }
    std::cout << "\n";

    std::vector<std::string> compare = {policy};
    for (const std::string& other : {std::string("value_greedy"), std::string("lru")})
        if (other != policy) compare.push_back(other);

    std::cout << "SAME INPUT, SAME BUDGET\n"
              << "  policy          freed_mb  pair_ret  query_ok  imp_ret  APs evicted  "
                 "evicted\n";
    for (const std::string& name : compare) {
        MemoryGraph w = graph;
        const EvictionResult r = find_policy(name)(store, w, required, pp);
        const Metrics m = evaluate(store, graph, w, r, queries);
        std::vector<int> del = r.deleted;
        std::sort(del.begin(), del.end());
        std::string ap_hit, ids;
        for (int v : del) {
            ids += (ids.empty() ? "" : " ") + std::to_string(v);
            if (dmg[at(v)] > 0) ap_hit += (ap_hit.empty() ? "" : " ") + std::to_string(v);
        }
        std::cout << "  " << std::left << std::setw(14) << name << std::right << std::setw(10)
                  << num(m.bytes_freed_mb, 2) << std::setw(10) << num(m.pairwise_retention, 3)
                  << std::setw(10) << num(m.context_query_success, 3) << std::setw(9)
                  << num(m.importance_retained, 3) << "  " << std::left << std::setw(13)
                  << (ap_hit.empty() ? "-" : ap_hit) << std::right << ids << "\n";
    }
    std::cout << "\npair_ret: share of connected pairs among survivors still connected."
                 "  Try --seed, --degree, --policy.\n";
    return 0;
}

double darg(int argc, char** argv, int i) {
    if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
    return std::stod(argv[i + 1]);
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    std::string sweep_name, out_path, trace_policy = "cafa_repair", web_action, policy_list;
    bool do_demo = false, do_list = false, do_all = false, do_knap = false, quiet = false;
    bool do_trace = false, n_set = false, degree_set = false, cats_set = false;
    bool seed_set = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--demo") do_demo = true;
            else if (a == "--list") do_list = true;
            else if (a == "--all") do_all = true;
            else if (a == "--knapsack") do_knap = true;
            else if (a == "--trace") do_trace = true;
            else if (a == "--web") {
                if (i + 1 >= argc) throw std::runtime_error("missing value for --web");
                web_action = argv[++i];
            }
            else if (a == "--policies") {
                if (i + 1 >= argc) throw std::runtime_error("missing value for --policies");
                policy_list = argv[++i];
            }
            else if (a == "--bridges") { cfg.bridge_fraction = darg(argc, argv, i); ++i; }
            else if (a == "--policy") {
                if (i + 1 >= argc) throw std::runtime_error("missing value for --policy");
                trace_policy = argv[++i];
            }
            else if (a == "--categories") { cfg.n_categories = int(darg(argc, argv, i)); ++i; cats_set = true; }
            else if (a == "--quiet") quiet = true;
            else if (a == "--help" || a == "-h") { print_usage(); return 0; }
            else if (a == "--sweep") { sweep_name = argv[++i]; }
            else if (a == "--out") { out_path = argv[++i]; }
            else if (a == "--n") { cfg.n = int(darg(argc, argv, i)); ++i; n_set = true; }
            else if (a == "--degree") { cfg.target_degree = darg(argc, argv, i); ++i; degree_set = true; }
            else if (a == "--budget") { cfg.budget_frac = darg(argc, argv, i); ++i; }
            else if (a == "--w-context") { cfg.w_context = darg(argc, argv, i); ++i; }
            else if (a == "--cut-weight") { cfg.cut_weight = darg(argc, argv, i); ++i; }
            else if (a == "--seed") { cfg.seed = std::uint64_t(darg(argc, argv, i)); ++i; seed_set = true; }
            else { std::cerr << "unknown argument: " << a << "\n"; print_usage(); return 2; }
        }
    } catch (const std::exception& e) {
        std::cerr << "bad arguments: " << e.what() << "\n";
        return 2;
    }

    if (!web_action.empty()) {
        std::vector<std::string> policies;
        std::string cur;
        for (char c : policy_list + ",") {
            if (c == ',') {
                if (!cur.empty()) policies.push_back(cur);
                cur.clear();
            } else {
                cur += c;
            }
        }
        if (policies.empty())
            for (const auto& [k, fn] : policy_registry()) {
                (void)fn;
                policies.push_back(k);
            }
        std::string out, err;
        if (!web_json(web_action, cfg, policies, out, err)) {
            std::cerr << err << "\n";
            return 2;
        }
        std::cout << out << "\n";
        return 0;
    }
    if (do_trace) {
        if (!n_set) cfg.n = 16;
        if (!degree_set) cfg.target_degree = 2.5;
        if (!cats_set) cfg.n_categories = 3;
        if (cfg.n < 2 || cfg.n > 60) {
            std::cerr << "--trace is for small graphs: use --n between 2 and 60\n";
            return 2;
        }
        if (!find_policy(trace_policy)) {
            std::cerr << "unknown policy: " << trace_policy << "\n";
            return 2;
        }
        if (!seed_set) cfg.seed = pick_trace_seed(cfg, trace_policy);
        return run_trace(cfg, trace_policy, !seed_set);
    }
    if (do_list) {
        std::cout << "sweeps:\n";
        for (const auto& s : sweeps())
            std::cout << "  " << std::left << std::setw(14) << s.name << s.description << "\n";
        return 0;
    }
    if (do_knap) {
        write_csv(knapsack_gap(quiet), out_path.empty() ? "results/knapsack.csv" : out_path);
        return 0;
    }
    if (do_all) {
        for (const auto& s : sweeps()) {
            std::cout << "== sweep: " << s.name << " (" << s.description << ")\n";
            write_csv(s.run(quiet), "results/" + s.name + ".csv");
        }
        std::cout << "== knapsack gap\n";
        write_csv(knapsack_gap(quiet), "results/knapsack.csv");
        return 0;
    }
    if (!sweep_name.empty()) {
        const Sweep* s = find_sweep(sweep_name);
        if (!s) {
            std::cerr << "unknown sweep: " << sweep_name << " (try --list)\n";
            return 2;
        }
        write_csv(s->run(quiet), out_path.empty() ? "results/" + s->name + ".csv" : out_path);
        return 0;
    }
    if (do_demo || argc == 1) {
        run_demo(cfg);
        return 0;
    }
    print_usage();
    return 0;
}
