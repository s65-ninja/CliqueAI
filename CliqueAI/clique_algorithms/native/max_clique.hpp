#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef CLIQUEAI_MAX_ELITES
#define CLIQUEAI_MAX_ELITES 2048
#endif

namespace cliqueai {

inline constexpr int kMaxNodes = 1024;
inline constexpr int kWords = (kMaxNodes + 63) / 64;

using Word = std::uint64_t;

struct Bitset {
    Word w[kWords]{};

    void clear() {
        for (int i = 0; i < kWords; ++i) w[i] = 0;
    }

    void set(int v) { w[v >> 6] |= Word(1) << (v & 63); }
    void reset(int v) { w[v >> 6] &= ~(Word(1) << (v & 63)); }
    bool test(int v) const { return (w[v >> 6] >> (v & 63)) & 1ULL; }

    void set_all(int n) {
        clear();
        for (int v = 0; v < n; ++v) set(v);
    }

    static int popcount_word(Word x) {
#if defined(_MSC_VER) && !defined(__clang__)
        x -= (x >> 1) & 0x5555555555555555ULL;
        x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
        return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
#else
        return __builtin_popcountll(x);
#endif
    }

    static int ctz_word(Word x) {
#if defined(_MSC_VER) && !defined(__clang__)
        int n = 0;
        if ((x & 0xFFFFFFFFULL) == 0) {
            n += 32;
            x >>= 32;
        }
        if ((x & 0xFFFFULL) == 0) {
            n += 16;
            x >>= 16;
        }
        if ((x & 0xFFULL) == 0) {
            n += 8;
            x >>= 8;
        }
        if ((x & 0xFULL) == 0) {
            n += 4;
            x >>= 4;
        }
        if ((x & 0x3ULL) == 0) {
            n += 2;
            x >>= 2;
        }
        if ((x & 0x1ULL) == 0) n += 1;
        return n;
#else
        return __builtin_ctzll(x);
#endif
    }

    int count() const {
        int c = 0;
        for (int i = 0; i < kWords; ++i) c += popcount_word(w[i]);
        return c;
    }

    int first(int n) const {
        for (int i = 0; i < kWords; ++i) {
            Word x = w[i];
            if (!x) continue;
            const int v = (i << 6) + ctz_word(x);
            if (v < n) return v;
        }
        return -1;
    }

    void and_with(const Bitset& other) {
        for (int i = 0; i < kWords; ++i) w[i] &= other.w[i];
    }

    Bitset and_copy(const Bitset& other) const {
        Bitset out;
        for (int i = 0; i < kWords; ++i) out.w[i] = w[i] & other.w[i];
        return out;
    }

    void or_with(const Bitset& other) {
        for (int i = 0; i < kWords; ++i) w[i] |= other.w[i];
    }
};

class MaxCliqueSolver {
public:
    explicit MaxCliqueSolver(int n) : n_(n), words_((n + 63) / 64), freq_(n) {
        for (int i = 0; i < n_; ++i) {
            neigh_[i].clear();
            freq_[i].store(0);
        }
        degrees_.assign(n_, 0);
    }

    void add_edge(int u, int v) {
        if (u == v || u < 0 || v < 0 || u >= n_ || v >= n_) return;
        if (!neigh_[u].test(v)) {
            neigh_[u].set(v);
            neigh_[v].set(u);
            ++degrees_[u];
            ++degrees_[v];
        }
    }

    // seed == 0 → random base seed (live). Nonzero → fixed base seed (backtest).
    // Both paths use the same multi-thread parallel schedule as production.
    // Diagnostics: stop as soon as best size >= target (0 = run to the limit).
    void set_target(int target) { target_size_ = target; }
    double last_time_to_best() const { return time_to_best_; }

    std::vector<int> solve(double time_limit_sec, unsigned seed = 0) {
        const auto started = SteadyClock::now();
        const double hard_limit = std::max(0.05, time_limit_sec);
        // Search runs almost to the limit: the local search keeps collecting
        // alternate max-size cliques while it works, so no separate diversity
        // phase is needed. The reserve only absorbs thread join + final pick.
        const double reserve_sec = std::min(0.30, std::max(0.03, hard_limit * 0.025));
        const double work_limit = std::max(0.04, hard_limit - reserve_sec);
        deadline_ = started +
                    std::chrono::duration_cast<SteadyClock::duration>(
                        std::chrono::duration<double>(work_limit));
        stop_.store(false);
        best_size_.store(0);
        {
            std::lock_guard<std::mutex> lock(best_mu_);
            elites_.clear();
            elite_hashes_.clear();
            elite_hits_.clear();
        }
        for (int i = 0; i < n_; ++i) freq_[i].store(0);

        unsigned base_seed = seed;
        if (base_seed == 0) {
            std::random_device rd;
            base_seed = rd();
        }
        started_ = started;
        {
            std::mt19937_64 zrng(base_seed ^ 0x9E3779B97F4A7C15ULL);
            zob_.assign(n_, 0);
            for (int v = 0; v < n_; ++v) zob_[v] = zrng();
        }

        {
            std::mt19937 rng(base_seed);
            std::vector<int> order(n_);
            for (int i = 0; i < n_; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return degrees_[a] > degrees_[b];
            });
            auto warm = greedy_from_order(order);
            extend_maximal(warm, &rng);
            consider(warm);
            {
                std::lock_guard<std::mutex> lock(best_mu_);
                default_clique_ = warm;
            }
        }

        // Sparse complement lists for the incremental local search.
        nonadj_.assign(n_, {});
        for (int v = 0; v < n_; ++v) {
            nonadj_[v].reserve(n_ - 1 - degrees_[v]);
            for (int u = 0; u < n_; ++u) {
                if (u != v && !neigh_[v].test(u)) nonadj_[v].push_back(u);
            }
        }

        const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
        // Portfolio: incremental DLS-MC threads (independent per-thread
        // penalties = independent basins). CLIQUEAI_EXACT / CLIQUEAI_HEUR add
        // the legacy exact BnB / bitset heuristic threads.
        unsigned total = std::min(16u, hw);
        // Optional override for tuning / shared machines: CLIQUEAI_THREADS=N.
        if (const char* env = std::getenv("CLIQUEAI_THREADS")) {
            const int t = std::atoi(env);
            if (t >= 1 && t <= 64) total = static_cast<unsigned>(t);
        }
        auto env_int = [](const char* name, int fallback) {
            const char* e = std::getenv(name);
            return e ? std::atoi(e) : fallback;
        };
        // Backtest (2026-12-09): the exact BnB and bitset heuristic threads added
        // no size or elite-count gain at 16 threads and cost hits at 2 threads,
        // so by default every thread runs DLS-MC. Knobs kept for experiments.
        unsigned exact_workers = 0u;
        unsigned heuristic_workers = 0u;
        exact_workers = static_cast<unsigned>(std::max(0, env_int("CLIQUEAI_EXACT", exact_workers)));
        heuristic_workers =
            static_cast<unsigned>(std::max(0, env_int("CLIQUEAI_HEUR", heuristic_workers)));
        if (exact_workers + heuristic_workers >= total) {
            exact_workers = 0;
            heuristic_workers = 0;
        }
        const unsigned dlsmc_workers =
            std::max(1u, total - exact_workers - heuristic_workers);
        // pd=1 (random-vertex kick, no lasting penalties) solved every hard
        // round single-threaded; pd 2/4/8 missed most dense n~700-900 rounds.
        // Keep a minority of penalty threads for graph types not in the set.
        static constexpr int kPenaltyDelays[] = {1, 1, 2, 1, 1, 4, 1, 1, 2, 1, 1, 8, 1, 1, 2, 1};

        std::vector<std::thread> threads;
        threads.reserve(total + 2);
        for (unsigned t = 0; t < dlsmc_workers; ++t) {
            int pd = kPenaltyDelays[t % (sizeof(kPenaltyDelays) / sizeof(int))];
            if (env_int("CLIQUEAI_PD", 0) > 0) pd = env_int("CLIQUEAI_PD", 0);
            const int g = env_int("CLIQUEAI_GREEDY", 2);  // 2 = odd threads greedy-add
            const bool greedy = g == 1 || (g == 2 && (t % 2) == 1);
            threads.emplace_back([this, base_seed, t, pd, greedy]() {
                dlsmc_worker(base_seed + 15485863u * (t + 1), pd, greedy);
            });
        }
        for (unsigned t = 0; t < heuristic_workers; ++t) {
            threads.emplace_back([this, base_seed, t]() {
                heuristic_worker(base_seed + 7919u * (t + 1));
            });
        }
        for (unsigned t = 0; t < exact_workers; ++t) {
            threads.emplace_back([this, base_seed, t]() {
                exact_worker(base_seed + 104729u * (t + 1));
            });
        }

        while (SteadyClock::now() < deadline_ && !stop_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        stop_.store(true);
        for (auto& th : threads) th.join();

        // End phase uses only private search state: our best size and elites.
        std::mt19937 pick_rng(base_seed ^ 0xA5A5A5A5u);
        return pick_elite(pick_rng);
    }

    // Diagnostics: max-size elites from the last solve() and their LS hit counts.
    std::vector<std::pair<std::vector<int>, int>> elites_with_hits() {
        std::lock_guard<std::mutex> lock(best_mu_);
        std::vector<std::pair<std::vector<int>, int>> out;
        for (const auto& e : elites_) {
            const auto it = elite_hits_.find(clique_hash(e));
            out.emplace_back(e, it == elite_hits_.end() ? 0 : it->second);
        }
        return out;
    }

private:
    using SteadyClock = std::chrono::steady_clock;

    int n_ = 0;
    int words_ = 0;
    Bitset neigh_[kMaxNodes];
    std::vector<int> degrees_;
    std::atomic<int> best_size_{0};
    std::atomic<bool> stop_{false};
    std::mutex best_mu_;
    std::vector<std::vector<int>> elites_;
    std::vector<int> default_clique_;
    std::vector<std::atomic<int>> freq_;
    std::vector<std::vector<int>> nonadj_;
    int target_size_ = 0;
    std::vector<std::vector<int>> ranked_;
    size_t pick_index_ = 0;
    double time_to_best_ = 0.0;
    // Order-independent clique hash (XOR of per-vertex keys), shared by all
    // threads so local-search hit counts can be merged.
    std::vector<std::uint64_t> zob_;
    std::unordered_set<std::uint64_t> elite_hashes_;      // guarded by best_mu_
    std::unordered_map<std::uint64_t, int> elite_hits_;  // guarded by best_mu_
    SteadyClock::time_point deadline_{};
    SteadyClock::time_point started_{};

    bool timed_out() const { return stop_.load() || SteadyClock::now() >= deadline_; }

    static std::vector<int> normalized_key(const std::vector<int>& clique) {
        std::vector<int> key = clique;
        std::sort(key.begin(), key.end());
        return key;
    }

    void reinforce(const std::vector<int>& clique, int weight = 1) {
        if (clique.empty()) return;
        const int known = best_size_.load();
        const int sz = static_cast<int>(clique.size());
        if (sz < known - 1) return;
        for (int v : clique) freq_[v].fetch_add(weight, std::memory_order_relaxed);
    }

    std::uint64_t clique_hash(const std::vector<int>& clique) const {
        std::uint64_t h = 0;
        for (int v : clique) h ^= zob_[v];
        return h;
    }

    void consider(const std::vector<int>& clique) {
        if (clique.empty()) return;
        const int sz = static_cast<int>(clique.size());
        const int known = best_size_.load();
        if (sz >= known - 1) reinforce(clique, sz >= known ? 3 : 1);
        if (sz < known) return;
        const std::uint64_t h = clique_hash(clique);
        std::lock_guard<std::mutex> lock(best_mu_);
        if (elites_.empty() || sz > static_cast<int>(elites_.front().size())) {
            elites_.clear();
            elite_hashes_.clear();
            elite_hits_.clear();
            elites_.push_back(clique);
            elite_hashes_.insert(h);
            best_size_.store(sz);
            time_to_best_ =
                std::chrono::duration<double>(SteadyClock::now() - started_).count();
            if (target_size_ > 0 && sz >= target_size_) stop_.store(true);
            return;
        }
        if (sz < static_cast<int>(elites_.front().size())) return;
        if (elite_hashes_.count(h)) return;
        if (static_cast<int>(elites_.size()) < CLIQUEAI_MAX_ELITES) {
            elites_.push_back(clique);
            elite_hashes_.insert(h);
        }
    }

    // Merge a thread's local-search visit counts for max-size cliques.
    void merge_hits(int size, const std::unordered_map<std::uint64_t, int>& hits) {
        std::lock_guard<std::mutex> lock(best_mu_);
        if (elites_.empty() || static_cast<int>(elites_.front().size()) != size) return;
        for (const auto& kv : hits) elite_hits_[kv.first] += kv.second;
    }

    static int overlap_count(const std::vector<int>& a, const std::vector<int>& b) {
        std::vector<int> x = a, y = b;
        std::sort(x.begin(), x.end());
        std::sort(y.begin(), y.end());
        std::vector<int> z;
        std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(z));
        return static_cast<int>(z.size());
    }

    // Live-safe alternate optima: only uses our private elites / default clique.
    // Ban fractions cycle so we explore mild → aggressive departures from our
    // own obvious constructions (not from unknown network answers).
    void post_search_finish(std::mt19937& rng) {
        intensify_elites(rng);
        int target = best_size();
        if (target <= 0) return;

        static constexpr double kBanFracs[] = {0.30, 0.50, 0.70};
        int guard = 0;
        while (!timed_out() && guard < 400) {
            ++guard;
            target = best_size();
            std::vector<std::vector<int>> pool;
            std::vector<int> default_copy;
            {
                std::lock_guard<std::mutex> lock(best_mu_);
                pool = elites_;
                default_copy = default_clique_;
            }

            Bitset banned;
            const double ban_frac = kBanFracs[guard % 3];
            auto ban_subset = [&](std::vector<int> verts, double frac) {
                if (verts.empty()) return;
                std::shuffle(verts.begin(), verts.end(), rng);
                const int ban_n = std::max(
                    1, std::min(static_cast<int>(verts.size()),
                                static_cast<int>(verts.size() * frac + 0.5)));
                for (int i = 0; i < ban_n; ++i) banned.set(verts[i]);
            };
            for (const auto& e : pool) ban_subset(e, ban_frac);
            // Always push off our degree-greedy default path.
            if (!default_copy.empty()) {
                for (int v : default_copy) banned.set(v);
            }

            std::vector<double> score(n_);
            for (int v = 0; v < n_; ++v) {
                score[v] = degrees_[v] + 0.2 * freq_[v].load(std::memory_order_relaxed) +
                           (rng() % 40) - (banned.test(v) ? 200.0 : 0.0);
            }
            std::vector<int> order(n_);
            for (int i = 0; i < n_; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return score[a] > score[b];
            });
            auto cur = greedy_from_order(order);
            extend_maximal(cur, &rng);
            if (static_cast<int>(cur.size()) >= target - 1) {
                deep_perturb(cur, rng);
                local_search(cur, rng, 0.08, nullptr);
                extend_maximal(cur, &rng);
            }
            // Keep only if it matches our private best size (or improves it).
            if (static_cast<int>(cur.size()) >= target) consider(cur);

            if (!pool.empty() && !timed_out()) {
                auto elite = pool[rng() % pool.size()];
                const int drops = std::max(2, static_cast<int>(elite.size() * ban_frac));
                std::shuffle(elite.begin(), elite.end(), rng);
                elite.erase(
                    elite.begin(),
                    elite.begin() + std::min(drops, static_cast<int>(elite.size()) - 3));
                Bitset cand = common_neighbors(elite);
                while (cand.count() > 0) {
                    int best_v = -1;
                    long long best_s = -1;
                    for (int v = 0; v < n_; ++v) {
                        if (!cand.test(v)) continue;
                        const long long s =
                            (banned.test(v) ? 0 : 1000) +
                            freq_[v].load(std::memory_order_relaxed) * 8 +
                            cand.and_copy(neigh_[v]).count() * 16 + degrees_[v] +
                            static_cast<int>(rng() % 7);
                        if (s > best_s) {
                            best_s = s;
                            best_v = v;
                        }
                    }
                    if (best_v < 0) break;
                    elite.push_back(best_v);
                    cand.and_with(neigh_[best_v]);
                    cand.reset(best_v);
                }
                extend_maximal(elite, &rng);
                if (static_cast<int>(elite.size()) >= target) consider(elite);
            }

            if (best_size() > target) {
                intensify_elites(rng);
            }
        }
    }

    // Live-safe return policy (never uses other miners' answers): rank our own
    // max-size elites and return the first.
    //
    // Evidence (114 public rounds, .tools/fam_rules.py): group max cliques into
    // families (overlap >= L-3). The pack covers small isolated families almost
    // fully but only skims large plateau families, so picking inside the largest
    // family, at the clique with the most plateau neighbours (overlap >= L-1),
    // collides less than a uniform pick: +0.013..+0.023 mean 1/(m+1) on the
    // fitting half, +0.010 on unseen rounds. Rules that failed on unseen
    // rounds (lexicographic, LS hit counts, discovery order) are not used.
    std::vector<int> rank_elites_locked(std::mt19937& rng) const {
        std::vector<int> pool;
        if (elites_.empty()) return pool;
        const int L = static_cast<int>(elites_.front().size());
        const std::uint64_t def_h =
            default_clique_.empty() ? 0 : clique_hash(default_clique_);
        for (size_t i = 0; i < elites_.size(); ++i) {
            if (static_cast<int>(elites_[i].size()) != L) continue;
            if (!default_clique_.empty() && static_cast<int>(default_clique_.size()) == L &&
                clique_hash(elites_[i]) == def_h)
                continue;
            pool.push_back(static_cast<int>(i));
        }
        if (pool.empty()) {
            pool.push_back(0);
            return pool;
        }
        std::shuffle(pool.begin(), pool.end(), rng);
        if (pool.size() > 1024) pool.resize(1024);  // uniform sample keeps family mix
        const int m = static_cast<int>(pool.size());
        std::vector<Bitset> bits(m);
        for (int a = 0; a < m; ++a) {
            for (int v : elites_[pool[a]]) bits[a].set(v);
        }
        std::vector<int> parent(m), nb(m, 0);
        for (int a = 0; a < m; ++a) parent[a] = a;
        auto find = [&](int x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (int a = 0; a < m; ++a) {
            for (int b = a + 1; b < m; ++b) {
                int ov = 0;
                for (int w = 0; w < words_; ++w) {
                    ov += Bitset::popcount_word(bits[a].w[w] & bits[b].w[w]);
                }
                if (ov >= L - 3) parent[find(a)] = find(b);
                if (ov >= L - 1) {
                    ++nb[a];
                    ++nb[b];
                }
            }
        }
        std::vector<int> root(m), fam_size(m, 0);
        for (int a = 0; a < m; ++a) {
            root[a] = find(a);
            ++fam_size[root[a]];
        }
        std::vector<std::uint32_t> fam_key(m), key(m);
        for (int a = 0; a < m; ++a) {
            fam_key[a] = static_cast<std::uint32_t>(rng());
            key[a] = static_cast<std::uint32_t>(rng());
        }
        std::vector<int> order(m);
        for (int a = 0; a < m; ++a) order[a] = a;
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            const int rx = root[x], ry = root[y];
            if (fam_size[rx] != fam_size[ry]) return fam_size[rx] > fam_size[ry];
            if (rx != ry) return fam_key[rx] < fam_key[ry];
            if (nb[x] != nb[y]) return nb[x] > nb[y];
            return key[x] < key[y];
        });
        std::vector<int> ranked(m);
        for (int a = 0; a < m; ++a) ranked[a] = pool[order[a]];
        return ranked;
    }

    std::vector<int> pick_elite(std::mt19937& rng) {
        ranked_.clear();
        pick_index_ = 0;
        {
            std::lock_guard<std::mutex> lock(best_mu_);
            if (elites_.empty()) return {};
            const auto ranked = rank_elites_locked(rng);
            const size_t keep = std::min<size_t>(ranked.size(), 512);
            for (size_t r = 0; r < keep; ++r) ranked_.push_back(elites_[ranked[r]]);
            // Uniform over the top 10% (at least 3): keeps the gain of the
            // ranking (+0.009 / +0.015 on fit / unseen rounds) while several
            // uncoordinated hotkeys of one operator rarely pick the same clique.
            const size_t m = ranked.size();
            size_t top = std::max<size_t>(std::min<size_t>(3, m), (m + 5) / 10);
            top = std::min(top, ranked_.size());
            std::uniform_int_distribution<size_t> dist(0, top - 1);
            pick_index_ = dist(rng);
        }
        for (auto& c : ranked_) extend_maximal(c, &rng);
        return ranked_[pick_index_];
    }

    // Top ranked max cliques from the last solve() (best first), for
    // coordinating several of the operator's own hotkeys.
public:
    const std::vector<std::vector<int>>& ranked() const { return ranked_; }

private:
    int best_size() const { return best_size_.load(); }

    std::vector<int> greedy_from_order(const std::vector<int>& order) const {
        Bitset cand;
        cand.set_all(n_);
        std::vector<int> clique;
        clique.reserve(64);
        for (int v : order) {
            if (!cand.test(v)) continue;
            clique.push_back(v);
            cand.and_with(neigh_[v]);
            cand.reset(v);
        }
        return clique;
    }

    std::vector<int> greedy_from_order_in(const std::vector<int>& order, Bitset universe) const {
        Bitset cand = universe;
        std::vector<int> clique;
        clique.reserve(64);
        for (int v : order) {
            if (!cand.test(v)) continue;
            clique.push_back(v);
            cand.and_with(neigh_[v]);
            cand.reset(v);
        }
        return clique;
    }

    void extend_maximal(std::vector<int>& clique, std::mt19937* rng = nullptr) const {
        if (clique.empty()) return;
        Bitset cand = neigh_[clique[0]];
        for (size_t i = 1; i < clique.size(); ++i) cand.and_with(neigh_[clique[i]]);
        for (int v : clique) cand.reset(v);
        while (true) {
            int best_d = -1;
            std::vector<int> tied;
            for (int v = 0; v < n_; ++v) {
                if (!cand.test(v)) continue;
                if (degrees_[v] > best_d) {
                    best_d = degrees_[v];
                    tied.clear();
                    tied.push_back(v);
                } else if (degrees_[v] == best_d) {
                    tied.push_back(v);
                }
            }
            if (tied.empty()) break;
            int best_v = tied[0];
            if (rng != nullptr && tied.size() > 1) {
                std::uniform_int_distribution<size_t> dist(0, tied.size() - 1);
                best_v = tied[dist(*rng)];
            }
            clique.push_back(best_v);
            cand.and_with(neigh_[best_v]);
            cand.reset(best_v);
        }
    }

    void extend_maximal_in(std::vector<int>& clique, const Bitset& universe, std::mt19937* rng = nullptr) const {
        if (clique.empty()) return;
        Bitset cand = neigh_[clique[0]].and_copy(universe);
        for (size_t i = 1; i < clique.size(); ++i) cand.and_with(neigh_[clique[i]]);
        for (int v : clique) cand.reset(v);
        while (true) {
            int best_d = -1;
            std::vector<int> tied;
            for (int v = 0; v < n_; ++v) {
                if (!cand.test(v)) continue;
                const int d = universe.and_copy(neigh_[v]).count();
                if (d > best_d) {
                    best_d = d;
                    tied.clear();
                    tied.push_back(v);
                } else if (d == best_d) {
                    tied.push_back(v);
                }
            }
            if (tied.empty()) break;
            int best_v = tied[0];
            if (rng != nullptr && tied.size() > 1) {
                std::uniform_int_distribution<size_t> dist(0, tied.size() - 1);
                best_v = tied[dist(*rng)];
            }
            clique.push_back(best_v);
            cand.and_with(neigh_[best_v]);
            cand.reset(best_v);
        }
    }

    std::vector<int> degeneracy_order() const {
        std::vector<int> deg = degrees_;
        std::vector<char> removed(n_, 0);
        std::vector<int> order;
        order.reserve(n_);
        for (int iter = 0; iter < n_; ++iter) {
            int pick = -1;
            int best = 1e9;
            for (int v = 0; v < n_; ++v) {
                if (removed[v]) continue;
                if (deg[v] < best) {
                    best = deg[v];
                    pick = v;
                }
            }
            removed[pick] = 1;
            order.push_back(pick);
            for (int u = 0; u < n_; ++u) {
                if (!removed[u] && neigh_[pick].test(u)) --deg[u];
            }
        }
        std::reverse(order.begin(), order.end());
        return order;
    }

    Bitset common_neighbors(const std::vector<int>& clique) const {
        Bitset cand;
        if (clique.empty()) {
            cand.set_all(n_);
            return cand;
        }
        cand = neigh_[clique[0]];
        for (size_t i = 1; i < clique.size(); ++i) cand.and_with(neigh_[clique[i]]);
        for (int v : clique) cand.reset(v);
        return cand;
    }

    Bitset peel_core(int lb) const {
        Bitset seed;
        for (int v = 0; v < n_; ++v) {
            if (degrees_[v] >= lb) seed.set(v);
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (int v = 0; v < n_; ++v) {
                if (!seed.test(v)) continue;
                if (seed.and_copy(neigh_[v]).count() < lb) {
                    seed.reset(v);
                    changed = true;
                }
            }
        }
        return seed;
    }

    bool try_swap_one_for_two(std::vector<int>& cur, const Bitset* universe = nullptr) {
        for (size_t i = 0; i < cur.size(); ++i) {
            std::vector<int> base;
            base.reserve(cur.size() - 1);
            for (size_t j = 0; j < cur.size(); ++j) {
                if (j != i) base.push_back(cur[j]);
            }
            Bitset cand = common_neighbors(base);
            if (universe) cand.and_with(*universe);
            std::vector<int> opts;
            opts.reserve(cand.count());
            for (int v = 0; v < n_; ++v) if (cand.test(v)) opts.push_back(v);
            if (opts.size() > 64) {
                std::nth_element(opts.begin(), opts.begin() + 64, opts.end(), [&](int a, int b) {
                    return degrees_[a] > degrees_[b];
                });
                opts.resize(64);
            }
            for (size_t a = 0; a < opts.size(); ++a) {
                for (size_t b = a + 1; b < opts.size(); ++b) {
                    if (!neigh_[opts[a]].test(opts[b])) continue;
                    cur = base;
                    cur.push_back(opts[a]);
                    cur.push_back(opts[b]);
                    return true;
                }
            }
        }
        return false;
    }

    bool try_swap_two_for_three(std::vector<int>& cur, const Bitset* universe = nullptr) {
        if (cur.size() < 2) return false;
        const int limit = static_cast<int>(std::min<size_t>(cur.size(), 10));
        for (int i = 0; i < limit; ++i) {
            for (int j = i + 1; j < limit; ++j) {
                std::vector<int> base;
                base.reserve(cur.size() - 2);
                for (size_t k = 0; k < cur.size(); ++k) {
                    if (static_cast<int>(k) == i || static_cast<int>(k) == j) continue;
                    base.push_back(cur[k]);
                }
                Bitset cand = common_neighbors(base);
                if (universe) cand.and_with(*universe);
                std::vector<int> opts;
                for (int v = 0; v < n_; ++v) if (cand.test(v)) opts.push_back(v);
                if (opts.size() > 40) {
                    std::nth_element(opts.begin(), opts.begin() + 40, opts.end(), [&](int a, int b) {
                        return degrees_[a] > degrees_[b];
                    });
                    opts.resize(40);
                }
                for (size_t a = 0; a < opts.size(); ++a) {
                    for (size_t b = a + 1; b < opts.size(); ++b) {
                        if (!neigh_[opts[a]].test(opts[b])) continue;
                        for (size_t c = b + 1; c < opts.size(); ++c) {
                            if (!neigh_[opts[a]].test(opts[c])) continue;
                            if (!neigh_[opts[b]].test(opts[c])) continue;
                            cur = base;
                            cur.push_back(opts[a]);
                            cur.push_back(opts[b]);
                            cur.push_back(opts[c]);
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    void local_search(std::vector<int>& cur, std::mt19937& rng, double slice_sec,
                      const Bitset* universe = nullptr) {
        const auto local_deadline =
            std::min(deadline_, SteadyClock::now() +
                                    std::chrono::duration_cast<SteadyClock::duration>(
                                        std::chrono::duration<double>(slice_sec)));
        std::vector<int> tabu(n_, 0);
        int step = 0;
        while (SteadyClock::now() < local_deadline) {
            ++step;
            Bitset cand = common_neighbors(cur);
            if (universe) cand.and_with(*universe);
            int add = -1;
            int add_score = -1;
            for (int v = 0; v < n_; ++v) {
                if (!cand.test(v) || tabu[v] > step) continue;
                Bitset tmp = cand.and_copy(neigh_[v]);
                const int score = tmp.count() * 16 + degrees_[v] +
                                  freq_[v].load(std::memory_order_relaxed);
                if (score > add_score) {
                    add_score = score;
                    add = v;
                }
            }
            if (add >= 0) {
                cur.push_back(add);
                consider(cur);
                continue;
            }

            // Near the private best: try plateau moves more often (+1/+2 recovery).
            const bool near_best =
                static_cast<int>(cur.size()) >= std::max(1, best_size() - 1);
            const int swap1_every = near_best ? 1 : 3;
            const int swap2_every = near_best ? 4 : 11;
            if ((step % swap1_every) == 0 && try_swap_one_for_two(cur, universe)) {
                consider(cur);
                continue;
            }
            if ((step % swap2_every) == 0 && try_swap_two_for_three(cur, universe)) {
                consider(cur);
                continue;
            }

            if (cur.empty()) {
                if (universe) {
                    const int v = universe->first(n_);
                    if (v < 0) break;
                    cur.push_back(v);
                } else {
                    cur.push_back(static_cast<int>(rng() % n_));
                }
                continue;
            }
            const int drops = (cur.size() > 8 && (rng() % 4) == 0) ? 2 : 1;
            for (int d = 0; d < drops && !cur.empty(); ++d) {
                std::uniform_int_distribution<size_t> pick(0, cur.size() - 1);
                const size_t idx = pick(rng);
                tabu[cur[idx]] = step + 6 + static_cast<int>(rng() % 10);
                cur.erase(cur.begin() + static_cast<std::ptrdiff_t>(idx));
            }

            cand = common_neighbors(cur);
            if (universe) cand.and_with(*universe);
            while (true) {
                int best_v = -1;
                int best_s = -1;
                for (int v = 0; v < n_; ++v) {
                    if (!cand.test(v)) continue;
                    Bitset tmp = cand.and_copy(neigh_[v]);
                    const int score = tmp.count() * 16 + degrees_[v];
                    if (score > best_s) {
                        best_s = score;
                        best_v = v;
                    }
                }
                if (best_v < 0) break;
                cur.push_back(best_v);
                cand.and_with(neigh_[best_v]);
                cand.reset(best_v);
            }
            consider(cur);

            if ((step % 24) == 0) {
                Bitset uni;
                if (universe) {
                    uni = *universe;
                } else {
                    uni = peel_core(std::max(1, best_size() - 1));
                    if (uni.count() < 8) uni.set_all(n_);
                }
                std::vector<int> order;
                order.reserve(uni.count());
                for (int v = 0; v < n_; ++v) if (uni.test(v)) order.push_back(v);
                std::vector<double> score(n_, 0.0);
                std::uniform_real_distribution<double> noise(0.0, 28.0);
                for (int v : order) score[v] = uni.and_copy(neigh_[v]).count() + noise(rng);
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return score[a] > score[b];
                });
                if (!order.empty()) {
                    const int rot = static_cast<int>(rng() % std::min<int>(static_cast<int>(order.size()), 120));
                    std::rotate(order.begin(), order.begin() + rot, order.end());
                }
                cur = greedy_from_order_in(order, uni);
                extend_maximal_in(cur, uni, &rng);
                extend_maximal(cur, &rng);
                consider(cur);
            }
        }
    }

    void residual_kernel_search(std::mt19937& rng, double slice_sec) {
        const int lb = std::max(1, best_size());
        Bitset core = peel_core(lb);
        if (core.count() < lb + 1) core = peel_core(std::max(1, lb - 1));
        if (core.count() == 0) return;

        std::vector<int> order;
        order.reserve(core.count());
        for (int v = 0; v < n_; ++v) if (core.test(v)) order.push_back(v);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const int fa = freq_[a].load(std::memory_order_relaxed);
            const int fb = freq_[b].load(std::memory_order_relaxed);
            const int da = core.and_copy(neigh_[a]).count();
            const int db = core.and_copy(neigh_[b]).count();
            if (fa != fb) return fa > fb;
            return da > db;
        });
        auto cur = greedy_from_order_in(order, core);
        extend_maximal_in(cur, core, &rng);
        extend_maximal(cur, &rng);
        consider(cur);
        local_search(cur, rng, slice_sec, &core);
        extend_maximal(cur, &rng);
        consider(cur);
    }

    // Exact max clique inside a small candidate bitset; returns vertices to add.
    std::vector<int> exact_small(Bitset cand, int /*size_target*/) {
        std::vector<int> best;
        const int cap = n_ >= 650 ? 36 : 48;
        if (cand.count() == 0 || cand.count() > cap) return best;
        std::vector<int> cur;
        std::function<void(Bitset)> rec = [&](Bitset P) {
            if (timed_out()) return;
            if (static_cast<int>(cur.size()) + P.count() <= static_cast<int>(best.size())) return;
            if (P.count() == 0) {
                if (cur.size() > best.size()) best = cur;
                return;
            }
            int pivot = -1, pd = -1;
            for (int v = 0; v < n_; ++v) {
                if (!P.test(v)) continue;
                const int d = P.and_copy(neigh_[v]).count();
                if (d > pd) {
                    pd = d;
                    pivot = v;
                }
            }
            Bitset branch = P;
            if (pivot >= 0) {
                Bitset forb = P.and_copy(neigh_[pivot]);
                for (int i = 0; i < words_; ++i) branch.w[i] &= ~forb.w[i];
            }
            std::vector<int> br;
            for (int v = 0; v < n_; ++v) if (branch.test(v)) br.push_back(v);
            for (int v : br) {
                if (!P.test(v)) continue;
                cur.push_back(v);
                rec(P.and_copy(neigh_[v]));
                cur.pop_back();
                P.reset(v);
                if (static_cast<int>(cur.size()) + P.count() <= static_cast<int>(best.size())) return;
            }
        };
        rec(cand);
        return best;
    }

    void deep_perturb(std::vector<int>& cur, std::mt19937& rng) {
        if (cur.size() < 8) return;
        // Destroy a large chunk so we can leave a false local maximum basin.
        std::uniform_real_distribution<double> frac(0.18, 0.45);
        int drops = std::max(2, static_cast<int>(cur.size() * frac(rng)));
        drops = std::min(drops, static_cast<int>(cur.size()) - 3);
        for (int i = 0; i < drops; ++i) {
            std::uniform_int_distribution<size_t> pick(0, cur.size() - 1);
            cur.erase(cur.begin() + static_cast<std::ptrdiff_t>(pick(rng)));
        }
        Bitset cand = common_neighbors(cur);
        // Prefer frequent vertices when rebuilding.
        while (true) {
            int best_v = -1;
            long long best_s = -1;
            for (int v = 0; v < n_; ++v) {
                if (!cand.test(v)) continue;
                const long long s =
                    static_cast<long long>(freq_[v].load(std::memory_order_relaxed)) * 64 +
                    cand.and_copy(neigh_[v]).count() * 16 + degrees_[v] +
                    static_cast<int>(rng() % 9);
                if (s > best_s) {
                    best_s = s;
                    best_v = v;
                }
            }
            if (best_v < 0) break;
            cur.push_back(best_v);
            cand.and_with(neigh_[best_v]);
            cand.reset(best_v);
        }
        // If the residual candidate set after a small drop is tiny, solve exactly.
        if (cur.size() >= 10) {
            auto base = cur;
            const int r = 2 + static_cast<int>(rng() % 3);
            for (int i = 0; i < r && base.size() > 4; ++i) {
                std::uniform_int_distribution<size_t> pick(0, base.size() - 1);
                base.erase(base.begin() + static_cast<std::ptrdiff_t>(pick(rng)));
            }
            Bitset small = common_neighbors(base);
            if (small.count() > 0 && small.count() <= 40) {
                auto extra = exact_small(small, best_size() - static_cast<int>(base.size()));
                if (static_cast<int>(base.size() + extra.size()) > static_cast<int>(cur.size())) {
                    cur = base;
                    cur.insert(cur.end(), extra.begin(), extra.end());
                }
            }
        }
        extend_maximal(cur, &rng);
        consider(cur);
    }

    double budget_frac() const {
        const double total = std::chrono::duration<double>(deadline_ - started_).count();
        if (total <= 1e-6) return 1.0;
        const double used = std::chrono::duration<double>(SteadyClock::now() - started_).count();
        return std::min(1.0, std::max(0.0, used / total));
    }

    void polish_worker(unsigned seed) {
        std::mt19937 rng(seed);
        while (!timed_out() && best_size() < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        int tick = 0;
        while (!timed_out()) {
            ++tick;
            // First ~70%: grow private best size. Last ~30%: more alternate optima
            // among our own elites (still no network signals).
            const bool diversity_phase = budget_frac() >= 0.70;
            intensify_elites(rng);

            std::vector<std::vector<int>> pool;
            {
                std::lock_guard<std::mutex> lock(best_mu_);
                pool = elites_;
            }
            if (pool.empty()) continue;

            if (diversity_phase) {
                Bitset banned;
                for (const auto& e : pool) {
                    auto tmp = e;
                    std::shuffle(tmp.begin(), tmp.end(), rng);
                    const int ban_n = std::max(1, static_cast<int>(tmp.size()) / 2);
                    for (int i = 0; i < ban_n; ++i) banned.set(tmp[i]);
                }
                std::vector<int> order(n_);
                for (int i = 0; i < n_; ++i) order[i] = i;
                std::vector<double> score(n_);
                for (int v = 0; v < n_; ++v) {
                    score[v] = degrees_[v] + 0.3 * freq_[v].load(std::memory_order_relaxed) +
                               (rng() % 50) - (banned.test(v) ? 120.0 : 0.0);
                }
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return score[a] > score[b];
                });
                auto cur = greedy_from_order(order);
                extend_maximal(cur, &rng);
                consider(cur);
                if (static_cast<int>(cur.size()) >= best_size()) {
                    deep_perturb(cur, rng);
                    consider(cur);
                }
            }

            for (auto elite : pool) {
                if (timed_out()) break;
                std::sort(elite.begin(), elite.end(), [&](int a, int b) {
                    return freq_[a].load(std::memory_order_relaxed) <
                           freq_[b].load(std::memory_order_relaxed);
                });
                for (int r = 1; r <= 3; ++r) {
                    if (static_cast<int>(elite.size()) <= r + 2) break;
                    auto base = elite;
                    base.erase(base.begin(), base.begin() + r);
                    Bitset cand = common_neighbors(base);
                    if (cand.count() == 0) continue;
                    std::vector<int> extra;
                    const int exact_cap = n_ >= 650 ? 36 : 48;
                    if (cand.count() <= exact_cap) {
                        extra = exact_small(cand, best_size() - static_cast<int>(base.size()));
                    } else {
                        while (true) {
                            int best_v = -1;
                            int best_s = -1;
                            for (int v = 0; v < n_; ++v) {
                                if (!cand.test(v)) continue;
                                const int s = cand.and_copy(neigh_[v]).count() * 16 + degrees_[v];
                                if (s > best_s) {
                                    best_s = s;
                                    best_v = v;
                                }
                            }
                            if (best_v < 0) break;
                            extra.push_back(best_v);
                            cand.and_with(neigh_[best_v]);
                            cand.reset(best_v);
                        }
                    }
                    if (base.size() + extra.size() > elite.size()) {
                        elite = base;
                        elite.insert(elite.end(), extra.begin(), extra.end());
                        extend_maximal(elite, &rng);
                        consider(elite);
                    }
                }
            }
        }
    }

    void intensify_elites(std::mt19937& rng) {
        std::vector<std::vector<int>> pool;
        {
            std::lock_guard<std::mutex> lock(best_mu_);
            pool = elites_;
        }
        if (pool.empty()) return;

        auto rebuild_from = [&](std::vector<int> base) {
            Bitset cand = common_neighbors(base);
            if (cand.count() == 0) return;
            std::vector<int> extra;
            const int exact_cap = n_ >= 650 ? 36 : 48;
            if (cand.count() <= exact_cap) {
                extra = exact_small(cand, best_size() - static_cast<int>(base.size()));
            } else {
                while (true) {
                    int best_v = -1;
                    long long best_s = -1;
                    for (int v = 0; v < n_; ++v) {
                        if (!cand.test(v)) continue;
                        const long long s =
                            static_cast<long long>(freq_[v].load(std::memory_order_relaxed)) * 32 +
                            cand.and_copy(neigh_[v]).count() * 16 + degrees_[v];
                        if (s > best_s) {
                            best_s = s;
                            best_v = v;
                        }
                    }
                    if (best_v < 0) break;
                    extra.push_back(best_v);
                    cand.and_with(neigh_[best_v]);
                    cand.reset(best_v);
                }
            }
            auto grown = base;
            grown.insert(grown.end(), extra.begin(), extra.end());
            extend_maximal(grown, &rng);
            consider(grown);
        };

        for (auto cur : pool) {
            if (timed_out()) return;
            // Systematic single drops: often finds +1 on dense mid graphs (e.g. 64→65/66).
            if (static_cast<int>(cur.size()) >= 6) {
                for (size_t i = 0; i < cur.size() && !timed_out(); ++i) {
                    auto base = cur;
                    base.erase(base.begin() + static_cast<std::ptrdiff_t>(i));
                    Bitset cand = common_neighbors(base);
                    if (cand.count() == 0) continue;
                    std::vector<int> extra;
                    const int exact_cap = n_ >= 650 ? 36 : 48;
                    if (static_cast<int>(cand.count()) <= exact_cap) {
                        extra = exact_small(cand, best_size() - static_cast<int>(base.size()));
                    } else {
                        while (cand.count() > 0) {
                            int best_v = -1;
                            long long best_s = -1;
                            for (int v = 0; v < n_; ++v) {
                                if (!cand.test(v)) continue;
                                const long long s =
                                    static_cast<long long>(
                                        freq_[v].load(std::memory_order_relaxed)) *
                                        32 +
                                    cand.and_copy(neigh_[v]).count() * 16 + degrees_[v];
                                if (s > best_s) {
                                    best_s = s;
                                    best_v = v;
                                }
                            }
                            if (best_v < 0) break;
                            extra.push_back(best_v);
                            cand.and_with(neigh_[best_v]);
                            cand.reset(best_v);
                        }
                    }
                    if (base.size() + extra.size() > cur.size()) {
                        cur = base;
                        cur.insert(cur.end(), extra.begin(), extra.end());
                        extend_maximal(cur, &rng);
                        consider(cur);
                        break;
                    }
                }
            }
            // Random tiny drops + exact/greedy residual rebuild.
            for (int r = 1; r <= 4 && !timed_out(); ++r) {
                if (static_cast<int>(cur.size()) <= r + 2) break;
                const int trials = (r <= 2) ? (n_ >= 650 ? 50 : 100) : (n_ >= 650 ? 24 : 48);
                for (int t = 0; t < trials && !timed_out(); ++t) {
                    auto base = cur;
                    for (int i = 0; i < r; ++i) {
                        std::uniform_int_distribution<size_t> pick(0, base.size() - 1);
                        base.erase(base.begin() + static_cast<std::ptrdiff_t>(pick(rng)));
                    }
                    const int before = best_size();
                    rebuild_from(base);
                    if (best_size() > before) {
                        std::lock_guard<std::mutex> lock(best_mu_);
                        if (!elites_.empty()) cur = elites_.front();
                    }
                }
            }
            // One-for-two / two-for-three plateaus.
            if (try_swap_one_for_two(cur, nullptr)) {
                extend_maximal(cur, &rng);
                consider(cur);
            }
            if (try_swap_two_for_three(cur, nullptr)) {
                extend_maximal(cur, &rng);
                consider(cur);
            }
        }
    }

    void consensus_worker(unsigned seed) {
        std::mt19937 rng(seed);
        std::vector<double> score(n_);
        std::vector<int> tabu(n_, 0);
        int stagnant = 0;
        int last_best = 0;
        int step = 0;
        while (!timed_out()) {
            const double left = std::chrono::duration<double>(deadline_ - SteadyClock::now()).count();
            if (left <= 0.01) break;
            ++step;
            const int lb = best_size();
            if (lb != last_best) {
                last_best = lb;
                stagnant = 0;
            } else {
                ++stagnant;
            }

            if ((stagnant % 3) == 2) {
                intensify_elites(rng);
            }

            // Soft basin escape only after real stagnation, and never too hard:
            // over-tabuing loses rare large cliques on dense n~500 graphs.
            if (stagnant >= 10 && (stagnant % 8) == 0) {
                std::vector<int> elite;
                {
                    std::lock_guard<std::mutex> lock(best_mu_);
                    if (!elites_.empty()) {
                        std::uniform_int_distribution<size_t> dist(0, elites_.size() - 1);
                        elite = elites_[dist(rng)];
                    }
                }
                std::shuffle(elite.begin(), elite.end(), rng);
                const int ban_n = std::max(1, static_cast<int>(elite.size()) / 3);
                for (int i = 0; i < ban_n; ++i) {
                    const int v = elite[i];
                    tabu[v] = step + 25 + static_cast<int>(rng() % 25);
                    const int f = freq_[v].load(std::memory_order_relaxed);
                    if (f > 0) freq_[v].store((f * 2) / 3, std::memory_order_relaxed);
                }
            }

            const bool ignore_freq = ((step % 4) == 0) || (stagnant > 8);
            for (int v = 0; v < n_; ++v) {
                const int f = ignore_freq ? 0 : freq_[v].load(std::memory_order_relaxed);
                double pen = (tabu[v] > step) ? 45.0 : 0.0;
                score[v] = degrees_[v] + 0.40 * f + (rng() % 1000) / 30.0 - pen;
            }
            std::vector<int> order(n_);
            for (int i = 0; i < n_; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return score[a] > score[b];
            });
            // Keep a consensus head, shuffle the tail for diversity.
            const int head = std::min(n_, std::max(40, lb + 20));
            if (head < n_) {
                std::shuffle(order.begin() + head, order.end(), rng);
            }
            if (ignore_freq || stagnant > 5) {
                std::shuffle(order.begin(), order.begin() + std::min(n_, head + 100), rng);
            }
            auto cur = greedy_from_order(order);
            extend_maximal(cur, &rng);
            consider(cur);

            Bitset focus = peel_core(std::max(1, best_size() - 1));
            local_search(cur, rng, std::min(0.45, left * 0.18),
                         focus.count() >= best_size() ? &focus : nullptr);
            for (int p = 0; p < 3 && !timed_out(); ++p) deep_perturb(cur, rng);
            extend_maximal(cur, &rng);
            consider(cur);

            // Anchor: force a frequent / high-degree vertex into the clique.
            std::vector<int> anchors(n_);
            for (int i = 0; i < n_; ++i) anchors[i] = i;
            std::sort(anchors.begin(), anchors.end(), [&](int a, int b) {
                const int fa = freq_[a].load(std::memory_order_relaxed);
                const int fb = freq_[b].load(std::memory_order_relaxed);
                if (fa != fb) return fa > fb;
                return degrees_[a] > degrees_[b];
            });
            const int anchor_tries = n_ <= 520 ? 24 : 10;
            for (int i = 0; i < anchor_tries && !timed_out(); ++i) {
                const int a = anchors[i];
                Bitset uni = neigh_[a];
                std::vector<int> ord;
                ord.reserve(uni.count());
                for (int v = 0; v < n_; ++v) if (uni.test(v)) ord.push_back(v);
                std::sort(ord.begin(), ord.end(), [&](int x, int y) {
                    const int fx = freq_[x].load(std::memory_order_relaxed);
                    const int fy = freq_[y].load(std::memory_order_relaxed);
                    if (fx != fy) return fx > fy;
                    return uni.and_copy(neigh_[x]).count() > uni.and_copy(neigh_[y]).count();
                });
                if (!ord.empty()) {
                    const int rot = static_cast<int>(rng() % std::min<int>(static_cast<int>(ord.size()), 60));
                    std::rotate(ord.begin(), ord.begin() + rot, ord.end());
                }
                auto grown = greedy_from_order_in(ord, uni);
                grown.insert(grown.begin(), a);
                extend_maximal(grown, &rng);
                consider(grown);
                if (static_cast<int>(grown.size()) >= best_size() - 1) {
                    local_search(grown, rng, 0.12, &uni);
                    deep_perturb(grown, rng);
                }
            }
        }
    }

    // Indexed vertex set with O(1) add/remove/test (used by the incremental LS).
    struct IdxSet {
        std::vector<int> a, pos;
        int sz = 0;
        void init(int n) {
            a.assign(n, 0);
            pos.assign(n, -1);
            sz = 0;
        }
        void add(int v) {
            if (pos[v] >= 0) return;
            pos[v] = sz;
            a[sz++] = v;
        }
        void rem(int v) {
            const int p = pos[v];
            if (p < 0) return;
            const int last = a[--sz];
            a[p] = last;
            pos[last] = p;
            pos[v] = -1;
        }
    };

    // Incremental DLS-MC (Pullan & Hoos 2006) on private per-thread state.
    // miss[v] = #clique members NOT adjacent to v, maintained over the sparse
    // complement graph, so add/remove cost O(complement degree) instead of
    // rebuilding bitsets. S0 = {miss==0} (add set), S1 = {miss==1} (swap set).
    // pd = penalty delay: 1 behaves like a random-restart walk (brock-like),
    // larger pd gives longer-lived penalties (random/p_hat-like graphs).
    void dlsmc_worker(unsigned seed, int pd, bool greedy_add) {
        std::mt19937_64 rng(seed);
        const int n = n_;
        if (n <= 0) return;
        std::vector<int> miss(n, 0), pen(n, 0), tabu(n, 0), mark(n, 0);
        std::vector<char> in_c(n, 0);
        std::vector<int> C;
        C.reserve(n);
        std::vector<int> pos_c(n, -1);
        IdxSet S0, S1;
        S0.init(n);
        S1.init(n);
        Bitset s0bits;  // mirror of S0 for |N(v) ∩ S0| scoring
        for (int v = 0; v < n; ++v) {
            S0.add(v);
            s0bits.set(v);
        }
        const std::vector<std::uint64_t>& zob = zob_;
        std::uint64_t h = 0;
        int last_added = -1;
        int plateau_id = 0;
        long long updates = 0;
        // Visit counts of max-size local optima (hash -> hits), merged at exit.
        std::unordered_map<std::uint64_t, int> seen;
        int seen_size = -1;

        auto add = [&](int v) {
            S0.rem(v);
            s0bits.reset(v);
            in_c[v] = 1;
            pos_c[v] = static_cast<int>(C.size());
            C.push_back(v);
            h ^= zob[v];
            for (int w : nonadj_[v]) {
                const int m = ++miss[w];
                if (m == 1) {
                    S0.rem(w);
                    s0bits.reset(w);
                    S1.add(w);
                } else if (m == 2) {
                    S1.rem(w);
                }
            }
        };
        auto rem = [&](int v) {
            const int p = pos_c[v];
            const int last = C.back();
            C[p] = last;
            pos_c[last] = p;
            C.pop_back();
            pos_c[v] = -1;
            in_c[v] = 0;
            h ^= zob[v];
            for (int w : nonadj_[v]) {
                const int m = --miss[w];
                if (m == 0) {
                    S1.rem(w);
                    S0.add(w);
                    s0bits.set(w);
                } else if (m == 1) {
                    S1.add(w);
                }
            }
            S0.add(v);
            s0bits.set(v);
        };
        // Min penalty with uniform tie-break: collect ties, draw once.
        std::vector<int> ties(n);
        auto pick_min_pen = [&](const IdxSet& S, bool use_tabu) -> int {
            int bp = 1 << 30;
            int nt = 0;
            for (int i = 0; i < S.sz; ++i) {
                const int v = S.a[i];
                if (use_tabu && tabu[v] == plateau_id) continue;
                const int p = pen[v];
                if (p < bp) {
                    bp = p;
                    nt = 0;
                    ties[nt++] = v;
                } else if (p == bp) {
                    ties[nt++] = v;
                }
            }
            if (nt == 0) return -1;
            return ties[static_cast<int>((rng() >> 11) % static_cast<std::uint64_t>(nt))];
        };
        // Add the S0 vertex keeping the most S0 candidates (max |N(v) ∩ S0|),
        // min penalty first, uniform tie-break.
        auto pick_greedy_add = [&]() -> int {
            int bp = 1 << 30, bd = -1, nt = 0;
            for (int i = 0; i < S0.sz; ++i) {
                const int v = S0.a[i];
                const int p = pen[v];
                if (p > bp) continue;
                const int d = s0bits.and_copy(neigh_[v]).count();
                if (p < bp || d > bd) {
                    bp = p;
                    bd = d;
                    nt = 0;
                    ties[nt++] = v;
                } else if (d == bd) {
                    ties[nt++] = v;
                }
            }
            if (nt == 0) return -1;
            return ties[static_cast<int>((rng() >> 11) % static_cast<std::uint64_t>(nt))];
        };
        auto record = [&]() {
            const int sz = static_cast<int>(C.size());
            if (sz < best_size_.load(std::memory_order_relaxed)) return;
            if (sz != seen_size) {
                seen.clear();
                seen_size = sz;
            }
            auto it = seen.find(h);
            if (it != seen.end()) {
                ++it->second;
                return;
            }
            if (seen.size() >= 200000) return;
            seen.emplace(h, 1);
            consider(C);
        };

        long long outer = 0;
        while (true) {
            if ((++outer & 31) == 0 && timed_out()) break;
            // Iterative improvement.
            while (S0.sz > 0) {
                const int v = greedy_add ? pick_greedy_add() : pick_min_pen(S0, false);
                add(v);
                last_added = v;
            }
            record();
            if (static_cast<int>(C.size()) >= n) break;

            // Plateau search: swaps until C shares no vertex with C' (start).
            ++plateau_id;
            int overlap = static_cast<int>(C.size());
            for (int v : C) mark[v] = plateau_id;
            int steps = 0;
            bool stop = false;
            while (S0.sz == 0 && overlap > 0) {
                const int v = pick_min_pen(S1, true);
                if (v < 0) break;
                int u = -1;
                for (int w : nonadj_[v]) {
                    if (in_c[w]) {
                        u = w;
                        break;
                    }
                }
                if (u < 0) break;
                rem(u);
                tabu[u] = plateau_id;
                if (mark[u] == plateau_id) --overlap;
                add(v);
                last_added = v;
                if (S0.sz == 0) record();
                if ((++steps & 255) == 0 && timed_out()) {
                    stop = true;
                    break;
                }
            }
            if (stop) break;
            if (S0.sz > 0) continue;

            // Local optimum: penalize clique vertices, periodically decay.
            for (int v : C) ++pen[v];
            if ((++updates % pd) == 0) {
                for (int v = 0; v < n; ++v) {
                    if (pen[v] > 0) --pen[v];
                }
            }

            // Perturbation.
            if (pd > 1) {
                int keep = last_added;
                if (keep < 0 || !in_c[keep]) keep = C[rng() % C.size()];
                while (C.size() > 1) {
                    const int u = (C.back() == keep) ? C.front() : C.back();
                    rem(u);
                }
            } else {
                int v = static_cast<int>(rng() % static_cast<unsigned>(n));
                int guard = 0;
                while (in_c[v] && guard++ < 4 * n) v = static_cast<int>(rng() % n);
                if (in_c[v]) continue;
                for (int w : nonadj_[v]) {
                    if (in_c[w]) rem(w);
                }
                add(v);
                last_added = v;
            }
        }
        if (seen_size > 0) merge_hits(seen_size, seen);
    }

    // DLS / PLS-style dynamic local search (Pullan & Hoos):
    // expand by min-penalty adds, plateau via swaps, penalize clique verts on
    // stagnation, then perturb. Phase selects among penalty / degree / random.
    void dls_worker(unsigned seed, unsigned phase_mode) {
        std::mt19937 rng(seed);
        std::vector<int> penalty(n_, 0);
        const int penalty_delay = 2;  // every N stagnations, decay all penalties
        int stagnations = 0;
        int updates = 0;

        auto pick_from = [&](const Bitset& cand) -> int {
            int best_pen = 1e9;
            int best_deg = -1;
            std::vector<int> tied;
            tied.reserve(32);
            for (int v = 0; v < n_; ++v) {
                if (!cand.test(v)) continue;
                if (phase_mode == 0) {
                    // Min penalty, then max residual degree.
                    const int p = penalty[v];
                    const int d = cand.and_copy(neigh_[v]).count();
                    if (p < best_pen || (p == best_pen && d > best_deg)) {
                        best_pen = p;
                        best_deg = d;
                        tied.clear();
                        tied.push_back(v);
                    } else if (p == best_pen && d == best_deg) {
                        tied.push_back(v);
                    }
                } else if (phase_mode == 1) {
                    // Max degree in residual, ignore penalty.
                    const int d = cand.and_copy(neigh_[v]).count();
                    if (d > best_deg) {
                        best_deg = d;
                        tied.clear();
                        tied.push_back(v);
                    } else if (d == best_deg) {
                        tied.push_back(v);
                    }
                } else {
                    // Uniform random among candidates (PLS random phase).
                    tied.push_back(v);
                }
            }
            if (tied.empty()) return -1;
            std::uniform_int_distribution<size_t> dist(0, tied.size() - 1);
            return tied[dist(rng)];
        };

        auto expand = [&](std::vector<int>& cur) {
            while (!timed_out()) {
                Bitset cand = common_neighbors(cur);
                const int v = pick_from(cand);
                if (v < 0) break;
                cur.push_back(v);
                consider(cur);
            }
        };

        auto plateau_swap = [&](std::vector<int>& cur) -> bool {
            // 1-for-1: drop one, add another from its common-neighborhood.
            if (cur.size() < 2) return false;
            std::vector<size_t> order(cur.size());
            for (size_t i = 0; i < cur.size(); ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t idx : order) {
                std::vector<int> base;
                base.reserve(cur.size() - 1);
                for (size_t j = 0; j < cur.size(); ++j) {
                    if (j != idx) base.push_back(cur[j]);
                }
                Bitset cand = common_neighbors(base);
                cand.reset(cur[idx]);
                const int v = pick_from(cand);
                if (v < 0 || v == cur[idx]) continue;
                // Prefer a real swap (different vertex).
                if (!cand.test(v)) continue;
                base.push_back(v);
                cur.swap(base);
                consider(cur);
                return true;
            }
            // 1-for-2 if possible (size improving plateau escape).
            if (try_swap_one_for_two(cur, nullptr)) {
                consider(cur);
                return true;
            }
            return false;
        };

        // Seed from degree order with noise.
        std::vector<int> order(n_);
        for (int i = 0; i < n_; ++i) order[i] = i;
        std::vector<double> score(n_);
        for (int v = 0; v < n_; ++v) score[v] = degrees_[v] + (rng() % 40);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return score[a] > score[b];
        });
        std::vector<int> cur = greedy_from_order(order);
        extend_maximal(cur, &rng);
        consider(cur);

        while (!timed_out()) {
            const int before = static_cast<int>(cur.size());
            expand(cur);
            bool moved = static_cast<int>(cur.size()) > before;
            if (!moved) moved = plateau_swap(cur);
            if (moved) {
                expand(cur);
                stagnations = 0;
                continue;
            }

            // Local optimum: raise penalties on current clique vertices.
            ++stagnations;
            ++updates;
            for (int v : cur) ++penalty[v];
            if ((updates % penalty_delay) == 0) {
                for (int& p : penalty) if (p > 0) --p;
            }

            // Perturb (DLS): either keep last vertex, or walk-perturb with a
            // random vertex and drop non-neighbors.
            std::uniform_int_distribution<int> coin(0, 2);
            const int mode = coin(rng);
            if (mode == 0 && !cur.empty()) {
                const int keep = cur.back();
                cur = {keep};
            } else if (mode == 1 && !cur.empty()) {
                std::uniform_int_distribution<size_t> pick(0, cur.size() - 1);
                const int keep = cur[pick(rng)];
                cur = {keep};
            } else {
                // Walk perturbation: jump to a low-penalty vertex.
                int best_p = 1e9;
                std::vector<int> tied;
                for (int v = 0; v < n_; ++v) {
                    if (penalty[v] < best_p) {
                        best_p = penalty[v];
                        tied.clear();
                        tied.push_back(v);
                    } else if (penalty[v] == best_p) {
                        tied.push_back(v);
                    }
                }
                std::uniform_int_distribution<size_t> pick(0, tied.size() - 1);
                cur = {tied[pick(rng)]};
            }
            expand(cur);
            consider(cur);

            // Occasional hard restart away from reinforced basin.
            if (stagnations > 0 && (stagnations % 25) == 0) {
                Bitset core = peel_core(std::max(1, best_size() - 1));
                std::vector<int> fresh;
                for (int v = 0; v < n_; ++v) if (core.test(v)) fresh.push_back(v);
                if (!fresh.empty()) {
                    std::shuffle(fresh.begin(), fresh.end(), rng);
                    cur = greedy_from_order_in(fresh, core);
                    extend_maximal_in(cur, core, &rng);
                    extend_maximal(cur, &rng);
                    consider(cur);
                }
                // Soft-reset penalties so a new basin can form.
                for (int& p : penalty) p = p / 2;
            }
        }
    }

    void heuristic_worker(unsigned seed) {
        std::mt19937 rng(seed);
        std::vector<int> deg_order(n_);
        for (int i = 0; i < n_; ++i) deg_order[i] = i;
        std::sort(deg_order.begin(), deg_order.end(), [&](int a, int b) {
            return degrees_[a] > degrees_[b];
        });
        auto core_order = degeneracy_order();

        auto first = greedy_from_order(deg_order);
        extend_maximal(first, &rng);
        consider(first);
        auto second = greedy_from_order(core_order);
        extend_maximal(second, &rng);
        consider(second);

        residual_kernel_search(rng, 0.35);

        int round = 0;
        int last_best = best_size();
        int stagnant = 0;
        while (!timed_out()) {
            const double left = std::chrono::duration<double>(deadline_ - SteadyClock::now()).count();
            if (left <= 0.01) break;
            ++round;
            if (best_size() != last_best) {
                last_best = best_size();
                stagnant = 0;
            } else {
                ++stagnant;
            }

            if ((round % 3) == 0) {
                residual_kernel_search(rng, std::min(0.85, left * 0.32));
                if (stagnant >= 2) intensify_elites(rng);
                continue;
            }

            if ((round % 7) == 0 || stagnant >= 3) {
                intensify_elites(rng);
            }

            std::vector<int> order = deg_order;
            std::vector<double> score(n_);
            const double noise_span = n_ >= 650 ? 28.0 : (18.0 + (seed % 9));
            std::uniform_real_distribution<double> noise(0.0, noise_span);
            for (int v = 0; v < n_; ++v) {
                score[v] = degrees_[v] + 0.25 * freq_[v].load(std::memory_order_relaxed) + noise(rng);
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return score[a] > score[b];
            });
            if (n_ > 1) {
                std::uniform_int_distribution<int> rot(0, std::min(n_, 220) - 1);
                std::rotate(order.begin(), order.begin() + rot(rng), order.end());
            }
            auto cur = greedy_from_order(order);
            extend_maximal(cur, &rng);
            const double ls_slice = n_ >= 650 ? std::min(0.75, left * 0.28)
                                              : std::min(0.60, left * 0.24);
            Bitset focus = peel_core(std::max(1, best_size() - 1));
            if (focus.count() >= best_size()) {
                local_search(cur, rng, ls_slice, &focus);
            } else {
                local_search(cur, rng, ls_slice, nullptr);
            }
            if (stagnant >= 2) {
                const int perturbs = n_ >= 650 ? 6 : 4;
                for (int p = 0; p < perturbs && !timed_out(); ++p) deep_perturb(cur, rng);
            }
            extend_maximal(cur, &rng);
            consider(cur);
        }
    }

    // MCS / BBMC: greedy color + recoloring. Fills branch_verts in ascending color;
    // expand branches from the end (highest color first). Returns max color.
    int mcs_color(const Bitset& cand, int cutoff, std::vector<int>& branch_verts,
                  std::vector<int>& color_of) const {
        branch_verts.clear();
        color_of.assign(n_, 0);

        std::vector<int> verts;
        verts.reserve(cand.count());
        for (int v = 0; v < n_; ++v) if (cand.test(v)) verts.push_back(v);
        std::sort(verts.begin(), verts.end(), [&](int a, int b) {
            return degrees_[a] > degrees_[b];
        });

        std::vector<std::vector<int>> classes;
        classes.reserve(64);
        for (int v : verts) {
            int placed = -1;
            for (size_t c = 0; c < classes.size(); ++c) {
                bool ok = true;
                for (int u : classes[c]) {
                    if (neigh_[v].test(u)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    placed = static_cast<int>(c);
                    break;
                }
            }
            if (placed < 0) {
                classes.push_back({v});
                color_of[v] = static_cast<int>(classes.size());
            } else {
                classes[placed].push_back(v);
                color_of[v] = placed + 1;
            }
        }

        // MCS recoloring: try to pull high-color vertices into classes <= cutoff.
        if (cutoff > 0 && static_cast<int>(classes.size()) > cutoff) {
            for (int c = static_cast<int>(classes.size()); c > cutoff; --c) {
                auto& cls = classes[c - 1];
                for (size_t idx = 0; idx < cls.size();) {
                    const int v = cls[idx];
                    bool moved = false;
                    for (int j = 1; j <= cutoff && !moved; ++j) {
                        int only = -1;
                        int neigh_in_j = 0;
                        for (int u : classes[j - 1]) {
                            if (neigh_[v].test(u)) {
                                ++neigh_in_j;
                                only = u;
                                if (neigh_in_j > 1) break;
                            }
                        }
                        if (neigh_in_j != 1) continue;
                        // only is the unique neighbor of v in color class j.
                        for (int l = 1; l <= cutoff; ++l) {
                            if (l == j) continue;
                            bool free = true;
                            for (int w : classes[l - 1]) {
                                if (neigh_[only].test(w)) {
                                    free = false;
                                    break;
                                }
                            }
                            if (!free) continue;
                            // Move only -> class l, v -> class j.
                            auto& cj = classes[j - 1];
                            cj.erase(std::find(cj.begin(), cj.end(), only));
                            classes[l - 1].push_back(only);
                            color_of[only] = l;
                            cls.erase(cls.begin() + static_cast<std::ptrdiff_t>(idx));
                            cj.push_back(v);
                            color_of[v] = j;
                            moved = true;
                            break;
                        }
                    }
                    if (!moved) ++idx;
                }
            }
            // Drop empty high classes and rebuild color numbers.
            while (!classes.empty() && classes.back().empty()) classes.pop_back();
            for (size_t c = 0; c < classes.size(); ++c) {
                for (int v : classes[c]) color_of[v] = static_cast<int>(c + 1);
            }
        }

        branch_verts.reserve(verts.size());
        for (size_t c = 0; c < classes.size(); ++c) {
            // Within a class, prefer high residual degree.
            auto& cls = classes[c];
            std::sort(cls.begin(), cls.end(), [&](int a, int b) {
                return cand.and_copy(neigh_[a]).count() > cand.and_copy(neigh_[b]).count();
            });
            for (int v : cls) branch_verts.push_back(v);
        }
        return static_cast<int>(classes.size());
    }

    void expand(std::vector<int>& R, Bitset cand) {
        if (timed_out()) return;
        const int lb = best_size();
        if (static_cast<int>(R.size()) + cand.count() <= lb) return;
        if (cand.count() == 0) {
            consider(R);
            return;
        }

        const int cutoff = lb - static_cast<int>(R.size());
        std::vector<int> branch_verts;
        std::vector<int> color_of;
        const int colors = mcs_color(cand, std::max(0, cutoff), branch_verts, color_of);
        if (static_cast<int>(R.size()) + colors <= lb) return;

        // Branch high color first (BBMC / MCS).
        for (int i = static_cast<int>(branch_verts.size()) - 1; i >= 0; --i) {
            if (timed_out()) return;
            const int v = branch_verts[i];
            if (!cand.test(v)) continue;
            if (color_of[v] <= cutoff) break;
            if (static_cast<int>(R.size()) + color_of[v] <= lb) break;
            if (static_cast<int>(R.size()) + 1 + cand.and_copy(neigh_[v]).count() <= best_size()) {
                cand.reset(v);
                continue;
            }
            R.push_back(v);
            expand(R, cand.and_copy(neigh_[v]));
            R.pop_back();
            cand.reset(v);
            if (static_cast<int>(R.size()) + cand.count() <= best_size()) return;
        }
    }

    void exact_worker(unsigned seed) {
        std::mt19937 rng(seed);
        // Let heuristics raise the lower bound briefly; shorter warm on large n.
        const int warm_ms = n_ >= 650 ? 40 : (n_ >= 450 ? 80 : 150);
        const auto warm = SteadyClock::now() + std::chrono::milliseconds(warm_ms);
        while (!timed_out() && SteadyClock::now() < warm) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        int pass = 0;
        while (!timed_out()) {
            ++pass;
            const int lb = best_size();
            Bitset core = peel_core(lb);
            if (core.count() == 0) return;

            // Residual kernel LS from the exact thread too (helps large dense graphs).
            {
                std::vector<int> order;
                for (int v = 0; v < n_; ++v) if (core.test(v)) order.push_back(v);
                std::shuffle(order.begin(), order.end(), rng);
                std::sort(order.begin(), order.begin() + std::min<size_t>(order.size(), 48),
                          [&](int a, int b) {
                              return core.and_copy(neigh_[a]).count() > core.and_copy(neigh_[b]).count();
                          });
                auto cur = greedy_from_order_in(order, core);
                extend_maximal_in(cur, core, &rng);
                extend_maximal(cur, &rng);
                consider(cur);
                const double left =
                    std::chrono::duration<double>(deadline_ - SteadyClock::now()).count();
                if (left > 0.05) {
                    local_search(cur, rng, std::min(0.55, left * 0.18), &core);
                }
            }

            if ((pass % 2) == 0) intensify_elites(rng);
            if (best_size() > lb) continue;

            std::vector<int> R;
            expand(R, core);
            if (timed_out()) return;

            if (best_size() == lb) {
                std::vector<int> order;
                order.reserve(core.count());
                for (int v = 0; v < n_; ++v) if (core.test(v)) order.push_back(v);
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    const int fa = freq_[a].load(std::memory_order_relaxed);
                    const int fb = freq_[b].load(std::memory_order_relaxed);
                    if (fa != fb) return fa > fb;
                    return degrees_[a] > degrees_[b];
                });
                // Mid graphs: explore more seeds (closes 64/66-style gaps).
                const int seed_cap =
                    n_ >= 650 ? 64 : (n_ >= 450 ? 120 : static_cast<int>(order.size()));
                int used = 0;
                for (int v : order) {
                    if (timed_out()) return;
                    if (used >= seed_cap) break;
                    if (core.and_copy(neigh_[v]).count() < best_size()) continue;
                    ++used;
                    R.clear();
                    R.push_back(v);
                    expand(R, core.and_copy(neigh_[v]));
                    if (best_size() > lb) break;
                }
                if (best_size() == lb) {
                    // Re-peel with same bound and try again until timeout.
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }
    }
};

}  // namespace cliqueai
