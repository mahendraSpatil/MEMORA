#include "memora/web.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "memora/generator.hpp"
#include "memora/graph.hpp"
#include "memora/metrics.hpp"
#include "memora/policies.hpp"
#include "memora/scoring.hpp"
#include "memora/tarjan.hpp"

namespace memora {

namespace {

std::string jnum(double v, int prec = 6) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", prec, v);
    std::string s = buf;
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    return s;
}

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    o += buf;
                } else {
                    o += c;
                }
        }
    }
    return o + "\"";
}

const char* jbool(bool b) { return b ? "true" : "false"; }

std::string compiler_name() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#else
    return "unknown compiler";
#endif
}

// MSVC leaves __cplusplus at 199711 unless /Zc:__cplusplus is set.
long cpp_standard() {
#if defined(_MSVC_LANG)
    return static_cast<long>(_MSVC_LANG);
#else
    return static_cast<long>(__cplusplus);
#endif
}

// What every view needs, built identically for every request.
struct Scene {
    Store store;
    MemoryGraph graph;
    std::vector<double> static_part;
    double required = 0.0;
};

Scene make_scene(const Config& cfg) {
    GeneratorParams gp;
    gp.n = cfg.n;
    gp.n_categories = cfg.n_categories;
    gp.bridge_fraction = cfg.bridge_fraction;
    gp.importance_noise = cfg.importance_noise;
    gp.seed = cfg.seed;
    Scene s;
    s.store = generate_store(gp);

    GraphParams ggp;
    ggp.target_degree = cfg.target_degree;
    ggp.seed = cfg.seed;
    s.graph = build_graph(s.store, ggp);
    s.static_part = static_features(s.store).combined;
    s.required = cfg.budget_frac * s.store.total_size_mb();
    return s;
}

PolicyParams params_for(const Config& cfg, const Scene& s) {
    PolicyParams pp;
    pp.w_context = cfg.w_context;
    pp.cut_weight = cfg.cut_weight;
    pp.transform = parse_transform(cfg.transform);
    pp.seed = cfg.seed;
    pp.static_part = &s.static_part;
    return pp;
}

int count_bridges(const Store& store, const MemoryGraph* alive_in = nullptr) {
    int c = 0;
    for (int v = 0; v < static_cast<int>(store.size()); ++v)
        if (store[v].is_bridge && (!alive_in || alive_in->alive(v))) ++c;
    return c;
}

// Nodes and edges in the shape the page's renderer and inspector read.
void graph_json(std::ostringstream& o, const Store& store, const MemoryGraph& g,
                const std::vector<double>& damage) {
    o << "{\"nodes\":[";
    for (int v = 0; v < g.n(); ++v) {
        const Memory& m = store[v];
        o << (v ? "," : "") << "{\"id\":" << v << ",\"alive\":" << jbool(g.alive(v))
          << ",\"name\":" << jstr(m.name) << ",\"category\":" << m.category
          << ",\"size_mb\":" << jnum(m.size_mb, 3)
          << ",\"true_importance\":" << jnum(m.true_importance, 3)
          << ",\"observed_importance\":" << jnum(m.observed_importance, 3)
          << ",\"age_days\":" << jnum(m.age_days, 1)
          << ",\"recency_days\":" << jnum(m.recency_days, 1)
          << ",\"access_count\":" << m.access_count << ",\"is_bridge\":" << jbool(m.is_bridge)
          << ",\"damage\":" << jnum(damage[static_cast<std::size_t>(v)], 0) << "}";
    }
    o << "],\"edges\":[";
    bool first = true;
    for (int v = 0; v < g.n(); ++v)
        for (const auto& e : g.adj(v))
            if (v < e.to) {
                o << (first ? "" : ",") << "{\"source\":" << v << ",\"target\":" << e.to
                  << ",\"weight\":" << jnum(e.w, 3) << "}";
                first = false;
            }
    o << "]}";
}

void info_json(std::ostringstream& o) {
    o << "{\"engine\":\"C++\",\"compiler\":" << jstr(compiler_name())
      << ",\"standard\":" << jnum(static_cast<double>(cpp_standard()), 0) << ",\"policies\":[";
    bool first = true;
    for (const auto& [name, fn] : policy_registry()) {
        (void)fn;
        o << (first ? "" : ",") << jstr(name);
        first = false;
    }
    o << "]}";
}

void generate_json(std::ostringstream& o, const Config& cfg) {
    const Scene s = make_scene(cfg);
    StructuralIndex idx(s.graph);
    idx.rebuild();
    std::vector<int> comp, sizes;
    connected_components(s.graph, comp, sizes);
    const long long edges = s.graph.edge_count();
    const int n = s.graph.n();

    o << "{\"engine\":\"C++\",\"n\":" << n << ",\"edge_count\":" << edges
      << ",\"avg_degree\":" << jnum(n ? 2.0 * double(edges) / n : 0.0, 2)
      << ",\"total_size_mb\":" << jnum(s.store.total_size_mb(), 2)
      << ",\"bridges\":" << count_bridges(s.store) << ",\"categories\":" << cfg.n_categories
      << ",\"components\":" << sizes.size()
      << ",\"articulation_points\":" << idx.articulation_points().size() << ",\"graph\":";
    graph_json(o, s.store, s.graph, idx.damage());
    o << "}";
}

void compare_json(std::ostringstream& o, const Config& cfg,
                  const std::vector<std::string>& policies) {
    const Scene s = make_scene(cfg);
    const PolicyParams pp = params_for(cfg, s);
    const std::vector<QueryPair> queries =
        sample_context_queries(s.graph, cfg.n_queries, 3, cfg.seed);
    const int bridges_total = count_bridges(s.store);

    o << "{\"engine\":\"C++\",\"required_mb\":" << jnum(s.required, 3)
      << ",\"budget_pct\":" << jnum(cfg.budget_frac * 100.0, 2) << ",\"results\":[";
    bool first = true;
    for (const std::string& name : policies) {
        MemoryGraph w = s.graph;
        const EvictionResult r = find_policy(name)(s.store, w, s.required, pp);
        const Metrics m = evaluate(s.store, s.graph, w, r, queries);
        std::vector<int> del = r.deleted;
        std::sort(del.begin(), del.end());

        o << (first ? "" : ",") << "{\"policy\":" << jstr(name)
          << ",\"context_retention\":" << jnum(m.pairwise_retention, 5)
          << ",\"importance_retention\":" << jnum(m.importance_retained, 5)
          << ",\"freed_mb\":" << jnum(m.bytes_freed_mb, 3)
          << ",\"bridges_survived\":" << count_bridges(s.store, &w)
          << ",\"bridges_total\":" << bridges_total
          << ",\"runtime_ms\":" << jnum(r.runtime_s * 1000.0, 3)
          << ",\"n_deleted\":" << m.n_deleted << ",\"overshoot\":" << jnum(m.overshoot, 4)
          << ",\"neighbourhood_retention\":" << jnum(m.neighbourhood_retention, 5)
          << ",\"query_success\":" << jnum(m.context_query_success, 5)
          << ",\"repair_edges\":" << r.bridges_added << ",\"restored\":" << r.restored
          << ",\"deleted\":[";
        for (std::size_t i = 0; i < del.size(); ++i) o << (i ? "," : "") << del[i];
        o << "]}";
        first = false;
    }
    o << "]}";
}

// CAFA-Repair one step at a time. The policy runs once; its deletions and
// repair edges are then replayed on a fresh copy of the graph with the same
// incremental Tarjan, which reproduces D(v) after every step exactly (same
// operations, same order) without instrumenting the policy's inner loop.
void steps_json(std::ostringstream& o, const Config& cfg) {
    const Scene s = make_scene(cfg);
    const PolicyParams pp = params_for(cfg, s);
    MemoryGraph after = s.graph;
    const EvictionResult r = policy_cafa_repair(s.store, after, s.required, pp);

    MemoryGraph g = s.graph;
    StructuralIndex idx(g);
    idx.rebuild();

    o << "{\"engine\":\"C++\",\"policy\":\"cafa_repair\",\"required_mb\":"
      << jnum(s.required, 3) << ",\"total_size_mb\":" << jnum(s.store.total_size_mb(), 3)
      << ",\"graph\":";
    graph_json(o, s.store, g, idx.damage());
    o << ",\"steps\":[";

    std::size_t edge_pos = 0;
    double freed = 0.0;
    for (std::size_t k = 0; k < r.steps.size(); ++k) {
        const auto& st = r.steps[k];
        const Memory& m = s.store[st.node];
        g.kill(st.node);
        o << (k ? "," : "") << "{\"node\":" << st.node << ",\"name\":" << jstr(m.name)
          << ",\"size_mb\":" << jnum(m.size_mb, 3) << ",\"rho\":" << jnum(st.rho, 5)
          << ",\"damage_at_pop\":" << jnum(st.damage, 0)
          << ",\"was_cut\":" << jbool(st.damage > 0.0) << ",\"is_bridge\":" << jbool(m.is_bridge)
          << ",\"repair_edges\":[";
        for (std::size_t e = edge_pos; e < st.repair_edges_end; ++e) {
            const auto [a, b] = r.repair_edges[e];
            const double w = s.store.similarity(a, b);
            g.add_edge(a, b, w);
            o << (e > edge_pos ? "," : "") << "[" << a << "," << b << "," << jnum(w, 3) << "]";
        }
        edge_pos = st.repair_edges_end;
        idx.update_after_delete(st.node);
        freed += m.size_mb;
        o << "],\"freed_mb\":" << jnum(freed, 3) << ",\"damage\":[";
        for (int v = 0; v < g.n(); ++v)
            o << (v ? "," : "") << jnum(idx.damage()[static_cast<std::size_t>(v)], 0);
        o << "]}";
    }
    o << "],\"restored\":[";
    bool first = true;
    for (const auto& st : r.steps)
        if (after.alive(st.node)) {
            o << (first ? "" : ",") << st.node;
            first = false;
        }
    o << "],\"final_freed_mb\":" << jnum(r.bytes_freed, 3) << "}";
}

}  // namespace

bool web_json(const std::string& action, const Config& cfg,
              const std::vector<std::string>& policies, std::string& out, std::string& err) {
    if (action != "info") {
        if (cfg.n < 2 || cfg.n > 5000) { err = "n must be between 2 and 5000"; return false; }
        if (cfg.n_categories < 1 || cfg.n_categories > 64) {
            err = "categories must be between 1 and 64";
            return false;
        }
        if (!(cfg.target_degree > 0.0) || cfg.target_degree > 50.0) {
            err = "degree must be in (0, 50]";
            return false;
        }
        if (cfg.bridge_fraction < 0.0 || cfg.bridge_fraction > 1.0) {
            err = "bridges must be in [0, 1]";
            return false;
        }
        if (!(cfg.budget_frac > 0.0) || cfg.budget_frac > 1.0) {
            err = "budget must be in (0, 1]";
            return false;
        }
    }
    for (const std::string& p : policies)
        if (!find_policy(p)) {
            err = "unknown policy: " + p;
            return false;
        }

    std::ostringstream o;
    if (action == "info") info_json(o);
    else if (action == "generate") generate_json(o, cfg);
    else if (action == "compare") compare_json(o, cfg, policies);
    else if (action == "steps") steps_json(o, cfg);
    else {
        err = "unknown --web action: " + action + " (info, generate, compare, steps)";
        return false;
    }
    out = o.str();
    return true;
}

}  // namespace memora
