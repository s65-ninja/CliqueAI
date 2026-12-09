#include "max_clique.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define CLIQUEAI_EXPORT extern "C" __declspec(dllexport)
#else
#define CLIQUEAI_EXPORT extern "C"
#endif

CLIQUEAI_EXPORT int cliqueai_max_nodes(void) { return cliqueai::kMaxNodes; }

// edges: flat array [u0, v0, u1, v1, ...] length 2*edge_count
// out_clique: caller-allocated array of size >= n
// seed: 0 = random base seed; nonzero = fixed base seed (always multi-thread)
// returns clique size, or -1 on error
CLIQUEAI_EXPORT int cliqueai_solve(
    int n,
    const int* edges,
    int edge_count,
    double time_limit_sec,
    int* out_clique,
    int out_cap,
    unsigned seed
) {
    if (n <= 0 || n > cliqueai::kMaxNodes || edges == nullptr || out_clique == nullptr || out_cap < 1) {
        return -1;
    }
    cliqueai::MaxCliqueSolver solver(n);
    for (int i = 0; i < edge_count; ++i) {
        const int u = edges[2 * i];
        const int v = edges[2 * i + 1];
        solver.add_edge(u, v);
    }
    std::vector<int> clique = solver.solve(time_limit_sec, seed);
    const int size = static_cast<int>(std::min(clique.size(), static_cast<size_t>(out_cap)));
    for (int i = 0; i < size; ++i) out_clique[i] = clique[static_cast<size_t>(i)];
    return size;
}

// Diagnostics: solve, then write every max-size elite as [hits, size, v...]
// records into out_flat. Returns number of ints written (or -1).
CLIQUEAI_EXPORT int cliqueai_solve_elites(
    int n,
    const int* edges,
    int edge_count,
    double time_limit_sec,
    int* out_flat,
    int out_cap,
    unsigned seed
) {
    if (n <= 0 || n > cliqueai::kMaxNodes || edges == nullptr || out_flat == nullptr) return -1;
    cliqueai::MaxCliqueSolver solver(n);
    for (int i = 0; i < edge_count; ++i) solver.add_edge(edges[2 * i], edges[2 * i + 1]);
    solver.solve(time_limit_sec, seed);
    int w = 0;
    for (const auto& eh : solver.elites_with_hits()) {
        const int need = 2 + static_cast<int>(eh.first.size());
        if (w + need > out_cap) break;
        out_flat[w++] = eh.second;
        out_flat[w++] = static_cast<int>(eh.first.size());
        for (int v : eh.first) out_flat[w++] = v;
    }
    return w;
}

// Diagnostics: run until clique size >= target or the time limit. Returns the
// size reached; *out_seconds = time at which that size was first found.
CLIQUEAI_EXPORT int cliqueai_time_to_target(
    int n,
    const int* edges,
    int edge_count,
    double time_limit_sec,
    int target,
    unsigned seed,
    double* out_seconds
) {
    if (n <= 0 || n > cliqueai::kMaxNodes || edges == nullptr || out_seconds == nullptr) return -1;
    cliqueai::MaxCliqueSolver solver(n);
    for (int i = 0; i < edge_count; ++i) solver.add_edge(edges[2 * i], edges[2 * i + 1]);
    solver.set_target(target);
    const auto c = solver.solve(time_limit_sec, seed);
    *out_seconds = solver.last_time_to_best();
    return static_cast<int>(c.size());
}

// Solve, then write the ranked candidate max cliques (best first) as
// [size, v...] records. Returns ints written, or -1. The first record is the
// clique cliqueai_solve would return.
CLIQUEAI_EXPORT int cliqueai_solve_ranked(
    int n,
    const int* edges,
    int edge_count,
    double time_limit_sec,
    int* out_flat,
    int out_cap,
    unsigned seed
) {
    if (n <= 0 || n > cliqueai::kMaxNodes || edges == nullptr || out_flat == nullptr) return -1;
    cliqueai::MaxCliqueSolver solver(n);
    for (int i = 0; i < edge_count; ++i) solver.add_edge(edges[2 * i], edges[2 * i + 1]);
    solver.solve(time_limit_sec, seed);
    int w = 0;
    for (const auto& c : solver.ranked()) {
        const int need = 1 + static_cast<int>(c.size());
        if (w + need > out_cap) break;
        out_flat[w++] = static_cast<int>(c.size());
        for (int v : c) out_flat[w++] = v;
    }
    return w;
}
