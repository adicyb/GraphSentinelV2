// Native C++17 / OpenMP Two-Tier Segmented CSR Temporal Neighborhood Sampler
// Preserves exact A10 six-relation semantics, strict t_edge < t_query causality,
// forward/reverse logical-edge deduplication, and uniform conditional O(k) selection.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr uint64_t EMPTY_KEY_64 = UINT64_MAX;
static constexpr uint64_t HASH_MULT_1 = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t HASH_MULT_2 = 0x94D049BB133111EBULL;
static constexpr uint64_t GOLDEN_64 = 0x9E3779B97F4A7C15ULL;

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * HASH_MULT_1;
    z = (z ^ (z >> 27)) * HASH_MULT_2;
    return z ^ (z >> 31);
}

static inline int bit_length_u64(uint64_t x) {
    if (x == 0ULL) return 0;
    return 64 - __builtin_clzll(x);
}

struct SplitMix64 {
    uint64_t state;
    bool initialized;
    uint64_t (*seed_cb)(void*);
    void* seed_cb_data;

    inline uint64_t next_u64() {
        if (!initialized) {
            uint64_t seed_val = seed_cb ? seed_cb(seed_cb_data) : state;
            state = seed_val ^ GOLDEN_64;
            initialized = true;
        }
        state += GOLDEN_64;
        return mix64(state);
    }

    inline uint64_t next_int(uint64_t span) {
        if (span <= 1ULL) return 0ULL;
        const int bl = bit_length_u64(span - 1ULL);
        const uint64_t mask = (bl == 64) ? ~0ULL : ((1ULL << bl) - 1ULL);
        const int shift = 64 - bl;
        while (true) {
            uint64_t val = (next_u64() >> shift) & mask;
            if (val < span) return val;
        }
    }
};

// Open-addressed hash set for 64-bit keys with vector reset support.
struct FlatSet64 {
    std::vector<uint64_t> table;
    uint64_t mask = 0;
    size_t count = 0;

    void init(size_t initial_cap_pow2 = 4096) {
        size_t cap = 1024;
        while (cap < initial_cap_pow2) cap <<= 1;
        table.assign(cap, EMPTY_KEY_64);
        mask = cap - 1;
        count = 0;
    }

    void clear() {
        if (count > 0) {
            std::fill(table.begin(), table.end(), EMPTY_KEY_64);
            count = 0;
        }
    }

    void reserve_for_more(size_t extra) {
        if (table.empty()) {
            init(4096);
        }
        if ((count + extra) * 2 >= table.size()) {
            size_t new_cap = table.size() * 2;
            while ((count + extra) * 2 >= new_cap) {
                new_cap *= 2;
            }
            std::vector<uint64_t> old = std::move(table);
            table.assign(new_cap, EMPTY_KEY_64);
            mask = new_cap - 1;
            for (uint64_t k : old) {
                if (k != EMPTY_KEY_64) {
                    size_t pos = static_cast<size_t>(mix64(k)) & mask;
                    while (table[pos] != EMPTY_KEY_64) {
                        pos = (pos + 1) & mask;
                    }
                    table[pos] = k;
                }
            }
        }
    }

    inline bool contains(uint64_t key) const {
        if (count == 0) return false;
        size_t pos = static_cast<size_t>(mix64(key)) & mask;
        while (true) {
            uint64_t cur = table[pos];
            if (cur == key) return true;
            if (cur == EMPTY_KEY_64) return false;
            pos = (pos + 1) & mask;
        }
    }

    // Returns true if newly inserted, false if already present.
    inline bool insert(uint64_t key) {
        if ((count + 1) * 2 >= table.size()) {
            reserve_for_more(1);
        }
        size_t pos = static_cast<size_t>(mix64(key)) & mask;
        while (true) {
            uint64_t cur = table[pos];
            if (cur == key) return false;
            if (cur == EMPTY_KEY_64) {
                table[pos] = key;
                count++;
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }
};

// Open-addressed integer-indexed swap dictionary with O(1) generation stamp clear.
struct StampedSwapMap {
    std::vector<int64_t> keys;
    std::vector<int64_t> vals;
    std::vector<uint32_t> stamps;
    size_t mask = 0;
    uint32_t gen = 1;

    void init(size_t pow2_cap = 512) {
        size_t cap = 64;
        while (cap < pow2_cap) cap <<= 1;
        keys.resize(cap);
        vals.resize(cap);
        stamps.assign(cap, 0);
        mask = cap - 1;
        gen = 1;
    }

    inline void reset_for_trials(size_t max_trials) {
        const size_t needed = (max_trials + 4) * 4;
        if (stamps.empty() || needed > stamps.size()) {
            size_t cap = 512;
            while (cap < needed) cap <<= 1;
            keys.resize(cap);
            vals.resize(cap);
            stamps.assign(cap, 0);
            mask = cap - 1;
            gen = 1;
            return;
        }
        gen++;
        if (gen == 0) {
            std::fill(stamps.begin(), stamps.end(), 0);
            gen = 1;
        }
    }

    inline int64_t get_or_default(int64_t key) const {
        size_t pos = static_cast<size_t>(mix64(static_cast<uint64_t>(key))) & mask;
        while (stamps[pos] == gen) {
            if (keys[pos] == key) return vals[pos];
            pos = (pos + 1) & mask;
        }
        return key;
    }

    inline void set(int64_t key, int64_t val) {
        size_t pos = static_cast<size_t>(mix64(static_cast<uint64_t>(key))) & mask;
        while (stamps[pos] == gen) {
            if (keys[pos] == key) {
                vals[pos] = val;
                return;
            }
            pos = (pos + 1) & mask;
        }
        stamps[pos] = gen;
        keys[pos] = key;
        vals[pos] = val;
    }
};

struct CandidateEdge {
    uint32_t v;
    int32_t slot;
    uint32_t fwd_src;
    uint32_t fwd_dst;
    uint64_t packed_key;
};

struct NodeBatchResult {
    std::vector<CandidateEdge> selected;
    int64_t examined = 0;
    int64_t fallback = 0;
};

}  // namespace

extern "C" {

struct RelationCSRBuffers {
    const int64_t* base_indptr;
    int64_t base_num_nodes;
    const uint32_t* base_nbr;
    const int32_t* base_slot;

    const int64_t* sealed_indptr;
    int64_t sealed_num_nodes;
    const uint32_t* sealed_nbr;
    const int32_t* sealed_slot;
    int32_t has_sealed;

    const int32_t* tail_head;
    const int32_t* tail_deg;
    int64_t tail_num_nodes;
    const uint32_t* tail_nbr;
    const int32_t* tail_slot;
    const int32_t* tail_next;
    int64_t tail_committed_len;
    int32_t has_tail;
};

struct TailEdgePair {
    uint32_t v;
    int32_t slot;
};

struct StoreLastSeenBuffer {
    const double* last_seen;
    int64_t size;
};

struct SampleTopologyStats {
    int64_t num_sampled_users;
    int64_t num_sampled_hosts;
    int64_t edge_counts[3];
    int64_t total_edges;
    int64_t total_nodes;
    int64_t neighbors_examined;
    int64_t neighbors_selected;
    int64_t rejection_fallback_count;
    int64_t hop1_sampled_edges;
    int64_t hop2_sampled_edges;
    int32_t aborted_early;
    int32_t error_code;
};

struct NativeCSRWorkspace {
    FlatSet64 visited_sets[3];
    FlatSet64 sampled_nodes[2];
    FlatSet64 frontier_sets[2];
    FlatSet64 next_frontier_sets[2];

    std::vector<uint32_t> active_nodes;
    std::vector<uint32_t> sorted_nodes[2];
    std::vector<int64_t> rel_edges_src[3];
    std::vector<int64_t> rel_edges_dst[3];
    std::vector<int64_t> rel_edges_slot[3];

    StampedSwapMap swap_map;
    std::vector<CandidateEdge> eligible_scratch;
    std::vector<CandidateEdge> selected_scratch;
    std::vector<TailEdgePair> tail_scratch;
    std::vector<NodeBatchResult> par_results;

    NativeCSRWorkspace() {
        for (int i = 0; i < 3; ++i) visited_sets[i].init(8192);
        for (int i = 0; i < 2; ++i) {
            sampled_nodes[i].init(4096);
            frontier_sets[i].init(2048);
            next_frontier_sets[i].init(4096);
        }
        swap_map.init(512);
        eligible_scratch.reserve(4096);
        selected_scratch.reserve(64);
        tail_scratch.reserve(128);
    }
};

NativeCSRWorkspace* gs_csr_ws_create() {
    return new NativeCSRWorkspace();
}

void gs_csr_ws_destroy(NativeCSRWorkspace* ws) {
    delete ws;
}

}  // extern "C"

namespace {

static inline void collect_all_eligible_single(
    uint32_t u,
    bool is_rev,
    const RelationCSRBuffers& rel_buf,
    const StoreLastSeenBuffer& store_buf,
    double eff_query_time,
    const FlatSet64& visited_set,
    std::vector<CandidateEdge>& out_eligible
) {
    out_eligible.clear();
    const uint64_t u64 = static_cast<uint64_t>(u);

    if (static_cast<int64_t>(u) < rel_buf.base_num_nodes) {
        const int64_t b_start = rel_buf.base_indptr[u];
        const int64_t b_end = rel_buf.base_indptr[u + 1];
        for (int64_t p = b_start; p < b_end; ++p) {
            const int32_t slot = rel_buf.base_slot[p];
            if (slot >= 0 && static_cast<int64_t>(slot) < store_buf.size &&
                store_buf.last_seen[slot] < eff_query_time) {
                const uint32_t v = rel_buf.base_nbr[p];
                const uint64_t v64 = static_cast<uint64_t>(v);
                const uint32_t fs = is_rev ? v : u;
                const uint32_t fd = is_rev ? u : v;
                const uint64_t pkey = is_rev ? ((v64 << 32) | u64) : ((u64 << 32) | v64);
                if (!visited_set.contains(pkey)) {
                    out_eligible.push_back(CandidateEdge{v, slot, fs, fd, pkey});
                }
            }
        }
    }

    if (rel_buf.has_sealed && static_cast<int64_t>(u) < rel_buf.sealed_num_nodes) {
        const int64_t s_start = rel_buf.sealed_indptr[u];
        const int64_t s_end = rel_buf.sealed_indptr[u + 1];
        for (int64_t p = s_start; p < s_end; ++p) {
            const int32_t slot = rel_buf.sealed_slot[p];
            if (slot >= 0 && static_cast<int64_t>(slot) < store_buf.size &&
                store_buf.last_seen[slot] < eff_query_time) {
                const uint32_t v = rel_buf.sealed_nbr[p];
                const uint64_t v64 = static_cast<uint64_t>(v);
                const uint32_t fs = is_rev ? v : u;
                const uint32_t fd = is_rev ? u : v;
                const uint64_t pkey = is_rev ? ((v64 << 32) | u64) : ((u64 << 32) | v64);
                if (!visited_set.contains(pkey)) {
                    out_eligible.push_back(CandidateEdge{v, slot, fs, fd, pkey});
                }
            }
        }
    }

    if (rel_buf.has_tail && static_cast<int64_t>(u) < rel_buf.tail_num_nodes &&
        rel_buf.tail_deg[u] > 0) {
        int32_t e = rel_buf.tail_head[u];
        const int64_t limit = rel_buf.tail_committed_len;
        const int32_t max_steps = rel_buf.tail_deg[u];
        int32_t step_cnt = 0;
        while (e >= 0 && static_cast<int64_t>(e) < limit && step_cnt < max_steps) {
            const int32_t slot = rel_buf.tail_slot[e];
            if (slot >= 0 && static_cast<int64_t>(slot) < store_buf.size &&
                store_buf.last_seen[slot] < eff_query_time) {
                const uint32_t v = rel_buf.tail_nbr[e];
                const uint64_t v64 = static_cast<uint64_t>(v);
                const uint32_t fs = is_rev ? v : u;
                const uint32_t fd = is_rev ? u : v;
                const uint64_t pkey = is_rev ? ((v64 << 32) | u64) : ((u64 << 32) | v64);
                if (!visited_set.contains(pkey)) {
                    out_eligible.push_back(CandidateEdge{v, slot, fs, fd, pkey});
                }
            }
            e = rel_buf.tail_next[e];
            step_cnt++;
        }
    }
}

static inline void partial_fisher_yates(
    std::vector<CandidateEdge>& items,
    int64_t k,
    SplitMix64& rng
) {
    const int64_t n = static_cast<int64_t>(items.size());
    if (k >= n) return;
    for (int64_t i = 0; i < k; ++i) {
        const uint64_t j_off = rng.next_int(static_cast<uint64_t>(n - i));
        const int64_t j = i + static_cast<int64_t>(j_off);
        if (j != i) {
            CandidateEdge tmp = items[i];
            items[i] = items[j];
            items[j] = tmp;
        }
    }
    items.resize(static_cast<size_t>(k));
}

static inline void sample_uniform_single_node(
    uint32_t u,
    bool is_rev,
    const RelationCSRBuffers& rel_buf,
    const StoreLastSeenBuffer& store_buf,
    double eff_query_time,
    const FlatSet64& visited_set,
    int64_t fanout_k,
    SplitMix64& rng,
    StampedSwapMap& swap_map,
    std::vector<CandidateEdge>& eligible_buf,
    std::vector<TailEdgePair>& tail_buf,
    std::vector<CandidateEdge>& out_selected,
    int64_t& out_examined,
    int64_t& out_fallback
) {
    out_selected.clear();
    out_examined = 0;
    out_fallback = 0;

    if (fanout_k <= 0) return;

    int64_t b_start = 0, b_end = 0;
    if (static_cast<int64_t>(u) < rel_buf.base_num_nodes) {
        b_start = rel_buf.base_indptr[u];
        b_end = rel_buf.base_indptr[u + 1];
    }
    const int64_t base_len = b_end - b_start;

    int64_t s_start = 0, s_end = 0;
    if (rel_buf.has_sealed && static_cast<int64_t>(u) < rel_buf.sealed_num_nodes) {
        s_start = rel_buf.sealed_indptr[u];
        s_end = rel_buf.sealed_indptr[u + 1];
    }
    const int64_t sealed_len = s_end - s_start;

    int64_t tail_len_u = 0;
    if (rel_buf.has_tail && static_cast<int64_t>(u) < rel_buf.tail_num_nodes) {
        tail_len_u = static_cast<int64_t>(rel_buf.tail_deg[u]);
    }

    const int64_t delta_len = sealed_len + tail_len_u;
    const int64_t total_deg = base_len + delta_len;
    if (total_deg == 0) return;

    if (total_deg <= 4 * fanout_k) {
        collect_all_eligible_single(
            u, is_rev, rel_buf, store_buf, eff_query_time, visited_set, eligible_buf
        );
        out_examined = total_deg;
        if (static_cast<int64_t>(eligible_buf.size()) <= fanout_k) {
            if (delta_len > 0 && eligible_buf.size() > 1) {
                std::stable_sort(
                    eligible_buf.begin(),
                    eligible_buf.end(),
                    [](const CandidateEdge& a, const CandidateEdge& b) { return a.v < b.v; }
                );
            }
            out_selected.swap(eligible_buf);
            return;
        }
        partial_fisher_yates(eligible_buf, fanout_k, rng);
        out_selected.swap(eligible_buf);
        return;
    }

    // High-degree conditional O(k) sparse Fisher-Yates / Knuth rejection loop
    const int64_t max_trials = std::min<int64_t>(total_deg, 4 * fanout_k + 32);
    swap_map.reset_for_trials(static_cast<size_t>(max_trials));
    int64_t examined = 0;
    const uint64_t u64 = static_cast<uint64_t>(u);
    const int64_t base_plus_sealed = base_len + sealed_len;
    bool tail_materialized = false;

    for (int64_t step = 0; step < max_trials; ++step) {
        const uint64_t span = static_cast<uint64_t>(total_deg - step);
        const int64_t r = step + static_cast<int64_t>(rng.next_int(span));
        const int64_t idx = swap_map.get_or_default(r);
        if (r != step) {
            swap_map.set(r, swap_map.get_or_default(step));
        }
        examined++;

        uint32_t v;
        int32_t slot;
        if (idx < base_len) {
            const int64_t p = b_start + idx;
            v = rel_buf.base_nbr[p];
            slot = rel_buf.base_slot[p];
        } else if (idx < base_plus_sealed) {
            const int64_t sp = s_start + (idx - base_len);
            v = rel_buf.sealed_nbr[sp];
            slot = rel_buf.sealed_slot[sp];
        } else {
            if (!tail_materialized) {
                tail_buf.clear();
                tail_buf.reserve(static_cast<size_t>(tail_len_u));
                int32_t e = rel_buf.tail_head[u];
                const int64_t limit = rel_buf.tail_committed_len;
                while (e >= 0 && static_cast<int64_t>(e) < limit &&
                       static_cast<int64_t>(tail_buf.size()) < tail_len_u) {
                    tail_buf.push_back(TailEdgePair{rel_buf.tail_nbr[e], rel_buf.tail_slot[e]});
                    e = rel_buf.tail_next[e];
                }
                tail_materialized = true;
            }
            const TailEdgePair& tp = tail_buf[static_cast<size_t>(idx - base_plus_sealed)];
            v = tp.v;
            slot = tp.slot;
        }

        if (slot >= 0 && static_cast<int64_t>(slot) < store_buf.size &&
            store_buf.last_seen[slot] < eff_query_time) {
            const uint64_t v64 = static_cast<uint64_t>(v);
            const uint32_t fs = is_rev ? v : u;
            const uint32_t fd = is_rev ? u : v;
            const uint64_t pkey = is_rev ? ((v64 << 32) | u64) : ((u64 << 32) | v64);
            if (!visited_set.contains(pkey)) {
                out_selected.push_back(CandidateEdge{v, slot, fs, fd, pkey});
                if (static_cast<int64_t>(out_selected.size()) == fanout_k) {
                    out_examined = examined;
                    return;
                }
            }
        }
    }

    if (max_trials == total_deg) {
        if (out_selected.size() > 1) {
            std::stable_sort(
                out_selected.begin(),
                out_selected.end(),
                [](const CandidateEdge& a, const CandidateEdge& b) { return a.v < b.v; }
            );
        }
        out_examined = examined;
        return;
    }

    // Exact uniform fallback over unvisited eligible neighbors
    collect_all_eligible_single(
        u, is_rev, rel_buf, store_buf, eff_query_time, visited_set, eligible_buf
    );
    out_examined = examined + total_deg;
    out_fallback = 1;
    if (static_cast<int64_t>(eligible_buf.size()) <= fanout_k) {
        if (eligible_buf.size() > 1) {
            std::stable_sort(
                eligible_buf.begin(),
                eligible_buf.end(),
                [](const CandidateEdge& a, const CandidateEdge& b) { return a.v < b.v; }
            );
        }
        out_selected.swap(eligible_buf);
        return;
    }
    partial_fisher_yates(eligible_buf, fanout_k, rng);
    out_selected.swap(eligible_buf);
}

}  // namespace

extern "C" {

// Mode 0: exact sequential SplitMix64 (bit-for-bit identical to pure-Python _sample_topology_csr)
// Mode 1: deterministic per-node independent SplitMix64 with OpenMP across active frontier nodes
int gs_csr_sample_topology(
    NativeCSRWorkspace* ws,
    const RelationCSRBuffers* rels_6,       // len 6: [R1, R2, R3, R1_REV, R2_REV, R3_REV]
    const StoreLastSeenBuffer* stores_3,  // len 3: [R1, R2, R3]
    const uint32_t* seed_users,
    int64_t num_seed_users,
    const uint32_t* seed_hosts,
    int64_t num_seed_hosts,
    const int64_t* fanout,
    int32_t num_hops,
    double eff_query_time,
    int64_t early_abort_edges,  // < 0 disables early abort
    int32_t mode,               // 0 = exact sequential (torch_legacy), 1 = OpenMP per-node (cpp_csr)
    uint64_t fixed_seed,        // used in mode 1
    uint64_t (*seed_cb)(void*), // used lazily in mode 0
    void* seed_cb_data,
    int32_t omp_min_frontier,
    SampleTopologyStats* out_stats
) {
    if (!ws || !rels_6 || !stores_3 || !fanout || !out_stats || num_hops < 0) {
        return -1;
    }

    for (int i = 0; i < 3; ++i) {
        ws->visited_sets[i].clear();
        ws->rel_edges_src[i].clear();
        ws->rel_edges_dst[i].clear();
        ws->rel_edges_slot[i].clear();
    }
    for (int i = 0; i < 2; ++i) {
        ws->sampled_nodes[i].clear();
        ws->frontier_sets[i].clear();
        ws->next_frontier_sets[i].clear();
    }

    for (int64_t i = 0; i < num_seed_users; ++i) {
        const uint64_t u = static_cast<uint64_t>(seed_users[i]);
        ws->sampled_nodes[0].insert(u);
        ws->frontier_sets[0].insert(u);
    }
    for (int64_t i = 0; i < num_seed_hosts; ++i) {
        const uint64_t h = static_cast<uint64_t>(seed_hosts[i]);
        ws->sampled_nodes[1].insert(h);
        ws->frontier_sets[1].insert(h);
    }

    int64_t current_edge_count = 0;
    int64_t current_node_count =
        static_cast<int64_t>(ws->sampled_nodes[0].count + ws->sampled_nodes[1].count);
    int64_t total_examined = 0;
    int64_t total_selected = 0;
    int64_t total_fallbacks = 0;
    int64_t hop1_edges = 0;
    int64_t hop2_edges = 0;
    int32_t aborted = 0;

    SplitMix64 seq_rng;
    seq_rng.state = fixed_seed;
    seq_rng.initialized = (mode != 0);
    seq_rng.seed_cb = seed_cb;
    seq_rng.seed_cb_data = seed_cb_data;

    // Static metadata matching ALL_RELATIONS incident per NODE_TYPES:
    // src_type 0 (user): [0 (R1), 1 (R2)]
    // src_type 1 (host): [2 (R3), 3 (R1_REV), 4 (R2_REV), 5 (R3_REV)]
    static constexpr int kUserRels[2] = {0, 1};
    static constexpr int kHostRels[4] = {2, 3, 4, 5};
    static constexpr int kRelToPairIdx[6] = {0, 1, 2, 0, 1, 2};
    static constexpr int kRelIsRev[6] = {0, 0, 0, 1, 1, 1};
    static constexpr int kRelDstType[6] = {1, 1, 1, 0, 0, 1};

    for (int32_t hop_idx = 0; hop_idx < num_hops && !aborted; ++hop_idx) {
        const int64_t fanout_k = fanout[hop_idx];
        if (fanout_k <= 0) {
            ws->frontier_sets[0].clear();
            ws->frontier_sets[1].clear();
            continue;
        }
        const bool need_next_frontier = (hop_idx + 1) < num_hops;
        if (need_next_frontier) {
            ws->next_frontier_sets[0].clear();
            ws->next_frontier_sets[1].clear();
        }

        for (int src_type = 0; src_type < 2 && !aborted; ++src_type) {
            const FlatSet64& fset = ws->frontier_sets[src_type];
            if (fset.count == 0) continue;

            ws->active_nodes.clear();
            ws->active_nodes.reserve(fset.count);
            for (uint64_t key : fset.table) {
                if (key != EMPTY_KEY_64) {
                    ws->active_nodes.push_back(static_cast<uint32_t>(key));
                }
            }
            std::sort(ws->active_nodes.begin(), ws->active_nodes.end());
            const int64_t n_active = static_cast<int64_t>(ws->active_nodes.size());

            const int* rel_list = (src_type == 0) ? kUserRels : kHostRels;
            const int n_rels = (src_type == 0) ? 2 : 4;

            for (int ri = 0; ri < n_rels && !aborted; ++ri) {
                const int full_rel_idx = rel_list[ri];
                const int pair_idx = kRelToPairIdx[full_rel_idx];
                const bool is_rev = (kRelIsRev[full_rel_idx] != 0);
                const int dst_type = kRelDstType[full_rel_idx];

                const RelationCSRBuffers& rel_buf = rels_6[full_rel_idx];
                const StoreLastSeenBuffer& store_buf = stores_3[pair_idx];
                FlatSet64& visited_set = ws->visited_sets[pair_idx];
                FlatSet64& src_sampled = ws->sampled_nodes[src_type];
                FlatSet64& dst_sampled = ws->sampled_nodes[dst_type];

                const bool use_parallel =
                    (mode == 1) && (early_abort_edges < 0) && (n_active >= omp_min_frontier);

                if (use_parallel) {
                    if (static_cast<int64_t>(ws->par_results.size()) < n_active) {
                        ws->par_results.resize(static_cast<size_t>(n_active));
                    }
                    #pragma omp parallel for schedule(dynamic, 16)
                    for (int64_t idx = 0; idx < n_active; ++idx) {
                        const uint32_t u = ws->active_nodes[idx];
                        NodeBatchResult& nbr_res = ws->par_results[idx];
                        nbr_res.selected.clear();
                        nbr_res.examined = 0;
                        nbr_res.fallback = 0;

                        SplitMix64 thread_rng;
                        thread_rng.state =
                            mix64(fixed_seed ^ (static_cast<uint64_t>(hop_idx) << 56) ^
                                  (static_cast<uint64_t>(full_rel_idx) << 48) ^
                                  (static_cast<uint64_t>(u) * GOLDEN_64));
                        thread_rng.initialized = true;
                        thread_rng.seed_cb = nullptr;
                        thread_rng.seed_cb_data = nullptr;

                        StampedSwapMap local_swap;
                        local_swap.init(128);
                        std::vector<CandidateEdge> local_elig;
                        local_elig.reserve(64);
                        std::vector<TailEdgePair> local_tail;
                        local_tail.reserve(16);

                        sample_uniform_single_node(
                            u, is_rev, rel_buf, store_buf, eff_query_time,
                            visited_set, fanout_k, thread_rng, local_swap, local_elig, local_tail,
                            nbr_res.selected, nbr_res.examined, nbr_res.fallback
                        );
                    }

                    // Deterministic sequential merge preserving sorted active_nodes order
                    for (int64_t idx = 0; idx < n_active; ++idx) {
                        const uint32_t u = ws->active_nodes[idx];
                        const NodeBatchResult& nbr_res = ws->par_results[idx];
                        total_examined += nbr_res.examined;
                        total_fallbacks += nbr_res.fallback;
                        for (const CandidateEdge& ce : nbr_res.selected) {
                            if (!visited_set.insert(ce.packed_key)) continue;
                            ws->rel_edges_src[pair_idx].push_back(static_cast<int64_t>(ce.fwd_src));
                            ws->rel_edges_dst[pair_idx].push_back(static_cast<int64_t>(ce.fwd_dst));
                            ws->rel_edges_slot[pair_idx].push_back(static_cast<int64_t>(ce.slot));
                            current_edge_count += 2;
                            total_selected += 1;
                            if (src_sampled.insert(static_cast<uint64_t>(u))) current_node_count++;
                            if (dst_sampled.insert(static_cast<uint64_t>(ce.v))) current_node_count++;
                            if (need_next_frontier) {
                                ws->next_frontier_sets[dst_type].insert(static_cast<uint64_t>(ce.v));
                            }
                            if (hop_idx == 0) hop1_edges += 2;
                            else if (hop_idx == 1) hop2_edges += 2;
                        }
                    }
                } else {
                    for (int64_t idx = 0; idx < n_active; ++idx) {
                        const uint32_t u = ws->active_nodes[idx];

                        int64_t examined = 0;
                        int64_t fallback = 0;
                        SplitMix64* rng_ptr = &seq_rng;
                        SplitMix64 node_rng;
                        if (mode == 1) {
                            node_rng.state =
                                mix64(fixed_seed ^ (static_cast<uint64_t>(hop_idx) << 56) ^
                                      (static_cast<uint64_t>(full_rel_idx) << 48) ^
                                      (static_cast<uint64_t>(u) * GOLDEN_64));
                            node_rng.initialized = true;
                            node_rng.seed_cb = nullptr;
                            node_rng.seed_cb_data = nullptr;
                            rng_ptr = &node_rng;
                        }

                        sample_uniform_single_node(
                            u, is_rev, rel_buf, store_buf, eff_query_time,
                            visited_set, fanout_k, *rng_ptr, ws->swap_map,
                            ws->eligible_scratch, ws->tail_scratch, ws->selected_scratch,
                            examined, fallback
                        );
                        total_examined += examined;
                        total_fallbacks += fallback;

                        for (const CandidateEdge& ce : ws->selected_scratch) {
                            if (!visited_set.insert(ce.packed_key)) continue;
                            ws->rel_edges_src[pair_idx].push_back(static_cast<int64_t>(ce.fwd_src));
                            ws->rel_edges_dst[pair_idx].push_back(static_cast<int64_t>(ce.fwd_dst));
                            ws->rel_edges_slot[pair_idx].push_back(static_cast<int64_t>(ce.slot));
                            current_edge_count += 2;
                            total_selected += 1;
                            if (src_sampled.insert(static_cast<uint64_t>(u))) current_node_count++;
                            if (dst_sampled.insert(static_cast<uint64_t>(ce.v))) current_node_count++;
                            if (need_next_frontier) {
                                ws->next_frontier_sets[dst_type].insert(static_cast<uint64_t>(ce.v));
                            }
                            if (hop_idx == 0) hop1_edges += 2;
                            else if (hop_idx == 1) hop2_edges += 2;

                            if (early_abort_edges >= 0 && current_edge_count > early_abort_edges) {
                                aborted = 1;
                                break;
                            }
                        }
                        if (aborted) break;
                    }
                }
            }
        }

        if (need_next_frontier && !aborted) {
            std::swap(ws->frontier_sets[0], ws->next_frontier_sets[0]);
            std::swap(ws->frontier_sets[1], ws->next_frontier_sets[1]);
        }
    }

    if (!aborted) {
        for (int nt = 0; nt < 2; ++nt) {
            ws->sorted_nodes[nt].clear();
            ws->sorted_nodes[nt].reserve(ws->sampled_nodes[nt].count);
            for (uint64_t k : ws->sampled_nodes[nt].table) {
                if (k != EMPTY_KEY_64) ws->sorted_nodes[nt].push_back(static_cast<uint32_t>(k));
            }
            std::sort(ws->sorted_nodes[nt].begin(), ws->sorted_nodes[nt].end());
        }
        out_stats->num_sampled_users = static_cast<int64_t>(ws->sorted_nodes[0].size());
        out_stats->num_sampled_hosts = static_cast<int64_t>(ws->sorted_nodes[1].size());
    } else {
        out_stats->num_sampled_users = 0;
        out_stats->num_sampled_hosts = 0;
    }

    for (int i = 0; i < 3; ++i) {
        out_stats->edge_counts[i] = static_cast<int64_t>(ws->rel_edges_src[i].size());
    }
    out_stats->total_edges = current_edge_count;
    out_stats->total_nodes = current_node_count;
    out_stats->neighbors_examined = total_examined;
    out_stats->neighbors_selected = total_selected;
    out_stats->rejection_fallback_count = total_fallbacks;
    out_stats->hop1_sampled_edges = hop1_edges;
    out_stats->hop2_sampled_edges = hop2_edges;
    out_stats->aborted_early = aborted;
    out_stats->error_code = 0;
    return 0;
}

int gs_csr_copy_results(
    const NativeCSRWorkspace* ws,
    int64_t* out_users,
    int64_t* out_hosts,
    int64_t* out_src_0,
    int64_t* out_dst_0,
    int64_t* out_slot_0,
    int64_t* out_src_1,
    int64_t* out_dst_1,
    int64_t* out_slot_1,
    int64_t* out_src_2,
    int64_t* out_dst_2,
    int64_t* out_slot_2
) {
    if (!ws) return -1;
    if (out_users) {
        const auto& uvec = ws->sorted_nodes[0];
        for (size_t i = 0; i < uvec.size(); ++i) out_users[i] = static_cast<int64_t>(uvec[i]);
    }
    if (out_hosts) {
        const auto& hvec = ws->sorted_nodes[1];
        for (size_t i = 0; i < hvec.size(); ++i) out_hosts[i] = static_cast<int64_t>(hvec[i]);
    }
    int64_t* srcs[3] = {out_src_0, out_src_1, out_src_2};
    int64_t* dsts[3] = {out_dst_0, out_dst_1, out_dst_2};
    int64_t* slots[3] = {out_slot_0, out_slot_1, out_slot_2};
    for (int i = 0; i < 3; ++i) {
        const size_t n = ws->rel_edges_src[i].size();
        if (n > 0) {
            if (srcs[i]) std::memcpy(srcs[i], ws->rel_edges_src[i].data(), n * sizeof(int64_t));
            if (dsts[i]) std::memcpy(dsts[i], ws->rel_edges_dst[i].data(), n * sizeof(int64_t));
            if (slots[i]) std::memcpy(slots[i], ws->rel_edges_slot[i].data(), n * sizeof(int64_t));
        }
    }
    return 0;
}

}  // extern "C"
