#include <chrono>
#include <cmath>
#include <queue>
#include "hypercube.hpp"
#include "search_utils.h"
#include "types.h"



/*
Constructor: save parameters and set up RNG and metric.
build(data): allocate hash parameters (a, b), compute all vertex keys,
and fill the single hash table (vertex -> ids).
knn_search(Q, N): for each query q
compute its home vertex key
enumerate 'probes' vertices in Hamming order (home + neighbors)
collect candidate ids from the table (stop near max_candidates)
compute true distances and keep the best N
range_search(Q, R): same candidate collection as KNN, but return all ids
with distance <= R (no top-N cap).
*/


namespace VectorSearch {

    struct ResultLess_HC {
        bool operator()(const Result& a, const Result& b) const {
            return a.dist < b.dist;
        }
        // same semantics as in LSH::ResultLess (strict by distance)
    };

    //ctor 
    template<typename T>
    Hypercube<T>::Hypercube(int dim, int kproj, double w, int M, int probes, int seed, MetricFn metric_fn)
        : dim_(dim),
          kproj_(kproj),
          w_(w),
          M_(M),
          probes_(probes),
          metric_fn_(metric_fn),
          rng_(seed),
          dataset_(nullptr)
    {
        // here we only store params, actual hash params are set in build()
        if (dim_ <= 0)             throw std::invalid_argument("Hypercube: dim must be > 0");
        if (kproj_ <= 0 || kproj_ > 32) throw std::invalid_argument("Hypercube: kproj must be in [1,32]");
        if (w_ <= 0.0)             throw std::invalid_argument("Hypercube: w must be > 0");
        if (M_ < 0)                throw std::invalid_argument("Hypercube: M must be >= 0");
        if (probes_ <= 0)          throw std::invalid_argument("Hypercube: probes must be > 0");

        allocate_structures_();
        generate_hash_family_();
    }

    //allocation/hash family
    template<typename T>
    void Hypercube<T>::allocate_structures_() {
        a_.assign(kproj_, std::vector<float>(dim_, 0.0f));
        b_.assign(kproj_, 0.0f);
        fbit_.assign(kproj_, std::unordered_map<std::int64_t, uint8_t>());

        table_.clear();
    }

    template<typename T>
    void Hypercube<T>::generate_hash_family_() {
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::uniform_real_distribution<float> unif(0.0f, static_cast<float>(w_));

        for (int i = 0; i < kproj_; ++i) {
            for (int d = 0; d < dim_; ++d) {
                a_[i][d] = gauss(rng_);
            }
            b_[i] = unif(rng_);
        }
    }

    //build
    template<typename T>
    void Hypercube<T>::build(const Dataset<T>& dataset) {
        dataset_ = &dataset;
        table_.clear();
        // heuristic reserve: number of distinct vertices is large, but reserve by dataset size for push_backs
        // (unordered_map will grow as needed)
        for (int id = 0; id < static_cast<int>(dataset.size()); ++id) {
            VertexKey vkey = vertex_of(dataset[id]);
            insert_point_(id, vkey);
        }
    }

    //math helpers 
    template<typename T>
    float Hypercube<T>::dot (const Vec<T>& x, const std::vector<float>& y) {
        float s = 0.0f;
        for (int d = 0; d < dim_; ++d) {
            s += static_cast<float>(x[d]) * y[static_cast<std::size_t>(d)];
        }
        return s;
    }

    template<typename T>
    std::int64_t Hypercube<T>::h_i(int i, const Vec<T>& v) {
        float proj = dot(v, a_[static_cast<std::size_t>(i)]) + b_[static_cast<std::size_t>(i)];
        float q = proj / static_cast<float>(w_);
        return static_cast<std::int64_t>(std::floor(q));
    }

    template<typename T>
    uint8_t Hypercube<T>::bit_i(int i, std::int64_t hi) {
        auto& memo = fbit_[static_cast<std::size_t>(i)];
        auto it = memo.find(hi);
        if (it != memo.end()) return it->second;
        std::uniform_int_distribution<int> bit(0,1);
        uint8_t b = static_cast<uint8_t>(bit(rng_));
        memo.emplace(hi, b);
        return b;
    }

    template<typename T>
    typename Hypercube<T>::VertexKey Hypercube<T>::vertex_of(const Vec<T>& v) {
        VertexKey key = 0U;
        for (int i = 0; i < kproj_; ++i) {
            std::int64_t hi = h_i(i, v);
            uint8_t b = bit_i(i, hi);
            if (b) key |= (VertexKey(1) << i);
        }
        return key;
    }

    template<typename T>
    void Hypercube<T>::insert_point_(int id, VertexKey vkey) {
        table_[vkey].push_back(id);
    }

    //probing (Hamming order)
    template<typename T>
    void Hypercube<T>::probe_vertices_(VertexKey home, std::vector<VertexKey>& out) const {
        out.clear();
        out.reserve(static_cast<std::size_t>(probes_));

        // distance 0
        out.push_back(home);
        if (static_cast<int>(out.size()) >= probes_) return;

        const int k = kproj_;

        // enumerate masks by increasing Hamming weight
        for (int dist = 1; dist <= k; ++dist) {
            // first combination [0..dist-1]
            std::vector<int> idx(static_cast<std::size_t>(dist));
            for (int i = 0; i < dist; ++i) idx[static_cast<std::size_t>(i)] = i;

            while (true) {
                VertexKey mask = 0U;
                for (int j = 0; j < dist; ++j) {
                    mask |= (VertexKey(1) << idx[static_cast<std::size_t>(j)]);
                }
                out.push_back(home ^ mask);
                if (static_cast<int>(out.size()) >= probes_) return;

                // next combination
                int t = dist - 1;
                while (t >= 0 && idx[static_cast<std::size_t>(t)] == (k - dist + t)) { --t; }
                if (t < 0) break;
                ++idx[static_cast<std::size_t>(t)];
                for (int u = t + 1; u < dist; ++u) {
                    idx[static_cast<std::size_t>(u)] = idx[static_cast<std::size_t>(u - 1)] + 1;
                }
            }
        }
    }

    // candidate collection
    template<typename T>
    void Hypercube<T>::collect_candidates_(VertexKey home, std::unordered_set<int>& candidates) const {
        candidates.clear();
        if (!dataset_ || dataset_->empty()) return;

        std::vector<VertexKey> verts;
        probe_vertices_(home, verts);

        for (VertexKey v : verts) {
            auto it = table_.find(v);
            if (it == table_.end()) continue;
            for (int id : it->second) {
                candidates.insert(id);
                if (static_cast<int>(candidates.size()) >= M_) return;
            }
        }
    }

    //KNN 
    template<typename T>
    SearchOutput Hypercube<T>::knn_search(const Dataset<T>& queries, int k_neighbors) {
        SearchOutput out;
        out.knn.clear();
        out.range_ids.clear();
        out.stats = {};

        if (!dataset_ || dataset_->empty() || queries.empty() || k_neighbors <= 0) {
            return out;
        }

        std::chrono::time_point<std::chrono::high_resolution_clock> t0 =
            std::chrono::high_resolution_clock::now();

        out.knn.reserve(queries.size());
        std::unordered_set<int> cand;
        cand.reserve(static_cast<std::size_t>(M_ > 0 ? M_ : 1));

        std::vector<Result> pool;
        pool.reserve(static_cast<std::size_t>(M_ > 0 ? M_ : 1));

        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            const typename Dataset<T>::value_type& q = queries[qi];

            // gather candidates by probing the cube
            VertexKey qv = vertex_of(q);
            collect_candidates_(qv, cand);

            // verify with true distance on candidates
            pool.clear();
            pool.reserve(cand.size());
            for (std::unordered_set<int>::const_iterator it = cand.begin(); it != cand.end(); ++it) {
                int id = *it;
                float d = metric_fn_(q, (*dataset_)[static_cast<std::size_t>(id)]);
                Result r; r.id = static_cast<std::uint32_t>(id); r.dist = d;
                pool.push_back(r);
            }

            if (static_cast<int>(pool.size()) > k_neighbors) {
                // nth_element-shrink-sort the top-k
                std::nth_element(pool.begin(),
                                 pool.begin() + k_neighbors,
                                 pool.end(),
                                 ResultLess_HC());
                pool.resize(static_cast<std::size_t>(k_neighbors));
            }
            std::sort(pool.begin(), pool.end(), ResultLess_HC());

            ResultList rlist;
            rlist.reserve(pool.size());
            for (std::size_t i = 0; i < pool.size(); ++i) {
                rlist.push_back(pool[i]);
            }
            out.knn.push_back(std::move(rlist));
        }

        std::chrono::time_point<std::chrono::high_resolution_clock> t1 =
            std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = t1 - t0;

        out.stats.avg_query_time = (queries.empty()
                                    ? 0.0
                                    : dt.count() / static_cast<double>(queries.size()));
        out.stats.qps = (dt.count() > 0.0
                         ? static_cast<double>(queries.size()) / dt.count()
                         : 0.0);
        return out;
    }

    //  Range
    template<typename T>
    SearchOutput Hypercube<T>::range_search(const Dataset<T>& queries, double radius) {
        SearchOutput out;
        out.knn.clear();
        out.range_ids.clear();
        out.stats = {};

        if (!dataset_ || dataset_->empty() || queries.empty() || radius < 0.0) {
            return out;
        }

        std::chrono::time_point<std::chrono::high_resolution_clock> t0 =
            std::chrono::high_resolution_clock::now();

        out.range_ids.reserve(queries.size());

        std::unordered_set<int> cand;
        cand.reserve(static_cast<std::size_t>(M_ > 0 ? M_ : 1));

        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            const typename Dataset<T>::value_type& q = queries[qi];

            VertexKey qv = vertex_of(q);
            collect_candidates_(qv, cand);

            IdList ids;
            for (std::unordered_set<int>::const_iterator it = cand.begin(); it != cand.end(); ++it) {
                int id = *it;
                float d = metric_fn_(q, (*dataset_)[static_cast<std::size_t>(id)]);
                if (d <= static_cast<float>(radius)) {
                    ids.push_back(id);
                }
            }
            out.range_ids.push_back(std::move(ids));
        }

        std::chrono::time_point<std::chrono::high_resolution_clock> t1 =
            std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = t1 - t0;

        out.stats.avg_query_time = (queries.empty()
                                    ? 0.0
                                    : dt.count() / static_cast<double>(queries.size()));
        out.stats.qps = (dt.count() > 0.0
                         ? static_cast<double>(queries.size()) / dt.count()
                         : 0.0);
        return out;
    }

}
