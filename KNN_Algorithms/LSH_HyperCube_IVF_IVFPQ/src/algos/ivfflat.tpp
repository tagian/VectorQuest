namespace VectorSearch {

// ===== ctor =====
template<typename T>
IVFFlat<T>::IVFFlat(int dim, int kclusters, int nprobe, int M, int max_iters, int seed, MetricFn metric_fn)
    : dim_(dim),
      kclusters_(kclusters),
      nprobe_(nprobe),
      M_(M),
      max_iters_(max_iters),
      seed_(seed),
      metric_fn_(metric_fn),
      rng_(seed)
{
    if (dim_ <= 0)               throw std::invalid_argument("IVFFlat: dim must be > 0");
    if (kclusters_ <= 0)         throw std::invalid_argument("IVFFlat: kclusters must be > 0");
    if (nprobe_ <= 0)            throw std::invalid_argument("IVFFlat: nprobe must be > 0");
    if (max_iters_ <= 0)         throw std::invalid_argument("IVFFlat: max_iters must be > 0");
    if (nprobe_ > kclusters_)    nprobe_ = kclusters_; // clamp
}

//distance query to centroid (float)
template<typename T>
float IVFFlat<T>::dist_q_centroid_(const Vec<T>& v, const std::vector<float>& c) const {
    float s = 0.0f;
    for (int d = 0; d < dim_; ++d) {
        float diff = static_cast<float>(v[d]) - c[static_cast<std::size_t>(d)];
        s += diff * diff;
    }
    return std::sqrt(s);
}

//nearest centroid index 
template<typename T>
int IVFFlat<T>::nearest_centroid_index_(const Vec<T>& v) const {
    int best = 0;
    float bestd = std::numeric_limits<float>::infinity();
    for (int i = 0; i < kclusters_; ++i) {
        float d = dist_q_centroid_(v, centroids_[static_cast<std::size_t>(i)]);
        if (d < bestd) { bestd = d; best = i; }
    }
    return best;
}

//k-means, init + Lloyd 
template<typename T>
void IVFFlat<T>::kmeans_train_(const Dataset<T>& data) {
    const int n = static_cast<int>(data.size());
    if (n <= 0) throw std::invalid_argument("IVFFlat: empty dataset");
    if (n < kclusters_) throw std::invalid_argument("IVFFlat: kclusters > dataset size");

    centroids_.assign(static_cast<std::size_t>(kclusters_), std::vector<float>(static_cast<std::size_t>(dim_), 0.0f));

    // k-means++ init
    std::uniform_int_distribution<int> unif(0, n - 1);
    int first = unif(rng_);
    for (int d = 0; d < dim_; ++d) centroids_[0][d] = static_cast<float>(data[first][d]);

    std::vector<float> min_d2(static_cast<std::size_t>(n), std::numeric_limits<float>::infinity());
    for (int c = 1; c < kclusters_; ++c) {
        // update distances to the latest chosen centroid
        for (int i = 0; i < n; ++i) {
            float d = dist_q_centroid_(data[static_cast<std::size_t>(i)], centroids_[static_cast<std::size_t>(c - 1)]);
            float d2 = d * d;
            if (d2 < min_d2[static_cast<std::size_t>(i)]) min_d2[static_cast<std::size_t>(i)] = d2;
        }
        // sample next centroid proportional to min_d2
        double sum = 0.0; for (float v : min_d2) sum += v;
        std::uniform_real_distribution<double> ur(0.0, sum);
        double r = ur(rng_);
        double acc = 0.0;
        int next = 0;
        for (int i = 0; i < n; ++i) { acc += min_d2[static_cast<std::size_t>(i)]; if (acc >= r) { next = i; break; } }
        for (int d = 0; d < dim_; ++d) centroids_[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)] = static_cast<float>(data[next][d]);
    }

    // Lloyd iterations
    std::vector<int> assign(static_cast<std::size_t>(n), -1);
    for (int it = 0; it < max_iters_; ++it) {
        bool changed = false;

        // assignment
        for (int i = 0; i < n; ++i) {
            int c = nearest_centroid_index_(data[static_cast<std::size_t>(i)]);
            if (c != assign[static_cast<std::size_t>(i)]) {
                assign[static_cast<std::size_t>(i)] = c;
                changed = true;
            }
        }

        // recompute centroids (mean)
        std::vector<std::vector<double>> sum(static_cast<std::size_t>(kclusters_), std::vector<double>(static_cast<std::size_t>(dim_), 0.0));
        std::vector<int> cnt(static_cast<std::size_t>(kclusters_), 0);

        for (int i = 0; i < n; ++i) {
            int c = assign[static_cast<std::size_t>(i)];
            ++cnt[static_cast<std::size_t>(c)];
            for (int d = 0; d < dim_; ++d) {
                sum[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)] += static_cast<double>(data[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)]);
            }
        }

        for (int c = 0; c < kclusters_; ++c) {
            if (cnt[static_cast<std::size_t>(c)] == 0) continue; // keep previous centroid if empty
            for (int d = 0; d < dim_; ++d) {
                centroids_[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)] =
                    static_cast<float>(sum[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)] / static_cast<double>(cnt[static_cast<std::size_t>(c)]));
            }
        }

        if (!changed) break;
    }
}

//rebuild inverted lists
template<typename T>
void IVFFlat<T>::rebuild_inverted_lists_() {
    lists_.assign(static_cast<std::size_t>(kclusters_), IdList{});
    lists_.resize(static_cast<std::size_t>(kclusters_));

    const int n = static_cast<int>(dataset_->size());
    for (int id = 0; id < n; ++id) {
        int c = nearest_centroid_index_((*dataset_)[static_cast<std::size_t>(id)]);
        lists_[static_cast<std::size_t>(c)].push_back(id);
    }
}

//build 
template<typename T>
void IVFFlat<T>::build(const Dataset<T>& dataset) {
    dataset_ = &dataset;
    kmeans_train_(dataset);
    rebuild_inverted_lists_();
}

// knn_search 
template<typename T>
SearchOutput IVFFlat<T>::knn_search(const Dataset<T>& queries, int top_k) {
    SearchOutput out;
    out.knn.clear();
    out.range_ids.clear();
    out.stats = {};

    if (!dataset_ || dataset_->empty() || queries.empty() || top_k <= 0) return out;

    const auto t0 = std::chrono::high_resolution_clock::now();

    out.knn.resize(queries.size());

    std::vector<std::pair<float,int>> centroid_d; centroid_d.reserve(static_cast<std::size_t>(kclusters_));
    std::vector<std::pair<float,int>> pool;       pool.reserve(static_cast<std::size_t>(M_ > 0 ? M_ : 1));

    const int cap = (M_ > 0 ? M_ : std::numeric_limits<int>::max());

    for (std::size_t qi = 0; qi < queries.size(); ++qi) {
        const auto& q = queries[qi];

        //rank centroids by distance to q
        centroid_d.clear();
        for (int c = 0; c < kclusters_; ++c) {
            float d = dist_q_centroid_(q, centroids_[static_cast<std::size_t>(c)]);
            centroid_d.emplace_back(d, c);
        }
        const int take = std::min(nprobe_, static_cast<int>(centroid_d.size()));
        std::nth_element(centroid_d.begin(),
                         centroid_d.begin() + take,
                         centroid_d.end(),
                         [](const auto& a, const auto& b){ return a.first < b.first; });

        //gather candidates from the nprobe closest lists (cap at M_)
        pool.clear();
        int collected = 0;
        for (int i = 0; i < take && collected < cap; ++i) {
            const int ci = centroid_d[static_cast<std::size_t>(i)].second;
            const auto& lst = lists_[static_cast<std::size_t>(ci)];
            for (int id : lst) {
                float d = metric_fn_(q, (*dataset_)[static_cast<std::size_t>(id)]);
                pool.emplace_back(d, id);
                if (++collected >= cap) break;
            }
        }

        //select top-k
        if (static_cast<int>(pool.size()) > top_k) {
            std::nth_element(pool.begin(), pool.begin() + top_k, pool.end(),
                             [](const auto& a, const auto& b){ return a.first < b.first; });
            pool.resize(static_cast<std::size_t>(top_k));
        }
        std::sort(pool.begin(), pool.end(),
                  [](const auto& a, const auto& b){ return a.first < b.first; });

        ResultList rlist;
        rlist.reserve(pool.size());
        for (const auto& pr : pool) {
            Result r; r.id = static_cast<std::uint32_t>(pr.second); r.dist = pr.first;
            rlist.push_back(r);
        }
        out.knn[qi] = std::move(rlist);
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> dt = t1 - t0;
    out.stats.avg_query_time = (queries.empty() ? 0.0 : dt.count() / static_cast<double>(queries.size()));
    out.stats.qps = (dt.count() > 0.0 ? static_cast<double>(queries.size()) / dt.count() : 0.0);
    return out;
}

// range_search 
template<typename T>
SearchOutput IVFFlat<T>::range_search(const Dataset<T>& queries, double radius) {
    SearchOutput out;
    out.knn.clear();
    out.range_ids.clear();
    out.stats = {};

    if (!dataset_ || dataset_->empty() || queries.empty() || radius < 0.0) return out;

    const auto t0 = std::chrono::high_resolution_clock::now();

    out.range_ids.resize(queries.size());

    std::vector<std::pair<float,int>> centroid_d; centroid_d.reserve(static_cast<std::size_t>(kclusters_));
    const int cap = (M_ > 0 ? M_ : std::numeric_limits<int>::max());

    for (std::size_t qi = 0; qi < queries.size(); ++qi) {
        const auto& q = queries[qi];

        // rank centroids
        centroid_d.clear();
        for (int c = 0; c < kclusters_; ++c) {
            float d = dist_q_centroid_(q, centroids_[static_cast<std::size_t>(c)]);
            centroid_d.emplace_back(d, c);
        }
        const int take = std::min(nprobe_, static_cast<int>(centroid_d.size()));
        std::nth_element(centroid_d.begin(),
                         centroid_d.begin() + take,
                         centroid_d.end(),
                         [](const auto& a, const auto& b){ return a.first < b.first; });

        // collect & filter
        IdList ids;
        ids.reserve(128);
        int collected = 0;

        for (int i = 0; i < take && collected < cap; ++i) {
            const int ci = centroid_d[static_cast<std::size_t>(i)].second;
            const auto& lst = lists_[static_cast<std::size_t>(ci)];
            for (int id : lst) {
                float d = metric_fn_(q, (*dataset_)[static_cast<std::size_t>(id)]);
                if (d <= static_cast<float>(radius)) ids.push_back(id);
                if (++collected >= cap) break;
            }
        }

        out.range_ids[qi] = std::move(ids);
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> dt = t1 - t0;
    out.stats.avg_query_time = (queries.empty() ? 0.0 : dt.count() / static_cast<double>(queries.size()));
    out.stats.qps = (dt.count() > 0.0 ? static_cast<double>(queries.size()) / dt.count() : 0.0);
    return out;
}

} // namespace VectorSearch
