// JSON for the website, produced by the C++ engine itself.
//
// The page in docs/ used to run its own JavaScript port of the algorithms, so
// what it drew was not what this program computes. tools/serve.py now runs
// `memora --web <action> ...` for every request and passes this JSON straight
// to the page, which draws it. Every view is rebuilt from the same parameters
// and seed, so the three views always describe the same graph.
//
//   info      engine and compiler, so the page can say what it is running
//   generate  the memory graph: nodes with D(v), edges, summary stats
//   compare   each requested policy on the same graph and byte budget
//   steps     CAFA-Repair one eviction at a time, for the stepper view
#pragma once

#include <string>
#include <vector>

#include "memora/benchmark.hpp"

namespace memora {

// Writes the JSON for `action` to `out`. Returns false and sets `err` for an
// unknown action, an unknown policy, or parameters out of range.
bool web_json(const std::string& action, const Config& cfg,
              const std::vector<std::string>& policies, std::string& out, std::string& err);

}  // namespace memora
