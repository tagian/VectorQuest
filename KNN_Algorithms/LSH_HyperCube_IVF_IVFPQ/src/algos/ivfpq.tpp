// tagian
#define MAX_ITERS 10
#define MAX_ITERS_SUB 10


namespace VectorSearch {
    template<typename T>
    IVFPQ<T>::IVFPQ(int dim, int kclusters, int nprobe, int m, int nbits, MetricFn metric_fn, int seed)
        : dim_(dim),
          kclusters_(kclusters),
          nprobe_(nprobe),
          m_(m),
          nbits_(nbits),
          metric_fn_(std::move(metric_fn)),
          rng_(seed),
          dim_sub_(dim_ / m_){
        if (dim_ <= 0 || kclusters_ <= 0 || nprobe_ <= 0) {
            throw std::invalid_argument("IVFPQ: dim, kclusters, and nprobe must be positive.");
        }
        if (nbits_ <= 0 || nbits_ > 8) {
            throw std::invalid_argument("IVFPQ: nbits must be in (0, 8].");
        }
        if (dim_ % m_ != 0) throw std::invalid_argument("IVFPQ: dim must be divisible by m.");
        if (nprobe_ > kclusters_) nprobe_ = kclusters_;
        if (!metric_fn_) {
            throw std::invalid_argument("IVFPQ: metric function must be provided.");
        }
        centroids_.reserve((kclusters_));
        lists_.resize((kclusters_));
    }
    template<typename T>
    void IVFPQ<T>::build(const Dataset<T>& dataset) {
        const size_t N = dataset.size();
        if (N == 0) {
            throw std::invalid_argument("IVFPQ::build: dataset is empty.");
        }
        if (static_cast<int>(dataset[0].size()) != dim_) {
            throw std::invalid_argument("IVFPQ::build: dataset dim mismatch.");
        }
        
        train_kmeans_(dataset, kclusters_, MAX_ITERS);

        std::vector<int> coarse_assign(N);

        lists_.assign((kclusters_), {}); 
        for (uint32_t i = 0; i < N; ++i) {
            int c = nearest_centroid_(dataset[i]);
            coarse_assign[i] = c;
        }
        train_pq_(dataset, coarse_assign, MAX_ITERS_SUB, (std::min<size_t>(N, 10000)));

        for (uint32_t i = 0; i < N; ++i) {
            int c = coarse_assign[i];
            Code code((m_));
            encode_vector_(dataset[i], c, code);
            lists_[(c)].emplace_back(i, std::move(code));
        }
        built_ = true;
    }

    template<typename T>
    SearchOutput IVFPQ<T>::knn_search(const Dataset<T>& queries, int k) {
        if (!built_) throw std::logic_error("IVFPQ::knn_search: index not built.");
        if (k <= 0) throw std::invalid_argument("IVFPQ::knn_search: k must be positive.");
        if (queries.empty()) throw std::invalid_argument("IVFPQ::knn_search: Queries Cannt be Empty.");

        SearchOutput out;
        out.knn.resize(queries.size());

        std::chrono::time_point<std::chrono::high_resolution_clock> t0 =
        std::chrono::high_resolution_clock::now();

        #pragma omp parallel for schedule(static)
        for (long qi = 0; qi < static_cast<long>(queries.size()); ++qi) {
            const auto& q = queries[qi];
            if (static_cast<int>(q.size()) != dim_) {
                throw std::invalid_argument("IVFPQ::knn_search: query dim mismatch.");
            }

            auto probes = top_n_centroids_(q, nprobe_);

            using HeapItem = std::pair<float, uint32_t>;
            auto worse_first = [](const HeapItem& a, const HeapItem& b){ return a.first < b.first; };
            std::priority_queue<HeapItem, std::vector<HeapItem>, decltype(worse_first)> heap(worse_first);


            for (int cid : probes) {
                // LUT[j][k] = || (q - mu_c)^(j) - cb[j][k] ||^2
                std::vector<std::vector<float>> lut;
                build_lut_(queries[qi], cid, lut);

                const auto& bucket = lists_[(cid)];
                for (const auto& item : bucket) {
                    const uint32_t id = item.first;
                    const Code& code = item.second;
                
                    // Sum ADC distance via LUT
                    float d = 0.0f;
                    for (int j = 0; j < m_; ++j) {
                        d += lut[j][code[j]];
                    }
                    d = sqrt(d);
                    if ((int)heap.size() < k) {
                        heap.emplace(d, id);
                    } else if (d < heap.top().first) {
                        heap.pop();
                        heap.emplace(d, id);
                    }
                }
            }

            ResultList rl;
            rl.reserve(heap.size());
            while (!heap.empty()) {
                rl.push_back({heap.top().second, heap.top().first});
                heap.pop();
            }
            std::sort(rl.begin(), rl.end(), [](const auto& a, const auto& b) {
                return a.dist < b.dist;
            });
            out.knn[qi] = std::move(rl);
        }
        std::chrono::time_point<std::chrono::high_resolution_clock> t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = t1 - t0;

        out.stats.avg_query_time = (queries.empty()
                                    ? 0.0
                                    : dt.count() / static_cast<double>(queries.size()));
        
        out.stats.qps = (dt.count() > 0.0
                         ? static_cast<double>(queries.size()) / dt.count()
                         : 0.0);

        return out;
    }

    template<typename T>
    SearchOutput IVFPQ<T>::range_search(const Dataset<T>& queries, double radius) {
        if (!built_) throw std::logic_error("IVFPQ::range_search: index not built.");
        if (radius < 0.0) throw std::invalid_argument("IVFPQ::range_search: radius must be non-negative.");
        if (queries.empty()) throw std::invalid_argument("IVFPQ::knn_search: Queries Cannt be Empty.");

        const float R = static_cast<float>(radius);
        SearchOutput out;
        out.range_ids.resize(queries.size());

        std::chrono::time_point<std::chrono::high_resolution_clock> t0 = std::chrono::high_resolution_clock::now();

        for (size_t qi = 0; qi < queries.size(); ++qi) {
            const auto& q = queries[qi];
            if (static_cast<int>(q.size()) != dim_) {
                throw std::invalid_argument("IVFPQ::range_search: query dim mismatch.");
            }

            auto probes = top_n_centroids_(q, nprobe_);
            IdList ids;

            for (int cid : probes) {
                std::vector<std::vector<float>> lut;
                build_lut_(q, cid, lut);

                const auto& bucket = lists_[cid];
                for (const auto& item : bucket) {
                    float d = 0.0f;
                    const Code& code = item.second;
                    for (int j = 0; j < m_; ++j)
                        d += lut[j][ code[j] ];
                    if (sqrt(d) <= R) ids.push_back(item.first);
                }
            }
            out.range_ids[qi] = std::move(ids);
        }

        std::chrono::time_point<std::chrono::high_resolution_clock> t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = t1 - t0;

        out.stats.avg_query_time = (queries.empty()
                                    ? 0.0
                                    : dt.count() / static_cast<double>(queries.size()));
        out.stats.qps = (dt.count() > 0.0
                         ? static_cast<double>(queries.size()) / dt.count()
                         : 0.0);


        return out;
    }

    template<typename T>
    void IVFPQ<T>::init_centroids_(const Dataset<T>& data, int k, int sample_size) {
    if (k <= 0) throw std::invalid_argument("init_centroids_: k must be > 0");
    if (data.empty()) throw std::invalid_argument("init_centroids_: empty dataset");

    size_t N = data.size();
    size_t m = std::min<size_t>(std::max(sample_size, k), N); 

    centroids_.clear();
    centroids_.reserve(k);

    std::vector<size_t> idx(m);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng_);

    size_t take = std::min(static_cast<size_t>(k), m);
    for (size_t i = 0; i < take; ++i) {
        centroids_.push_back(to_float_vec<T>(data[idx[i]]));
    }

    // If k > m (very small sample/dataset), wrap existing to reach k
    for (size_t i = take; i < static_cast<size_t>(k); ++i) {
        centroids_.push_back(centroids_[i % take]);
    }
}

    template<typename T>
    int IVFPQ<T>::nearest_centroid_(const Vec<T>& v) {
        int best = 0;
        float bestd = std::numeric_limits<float>::infinity();
        for (int c = 0; c < kclusters_; ++c) {
            float d = metric_fn_(v, centroids_[c]);
            if (d < bestd) {
                bestd = d;
                best = c;
            }
        }
        return best;
    }

    template<typename T>
    std::vector<int> IVFPQ<T>::top_n_centroids_(const Vec<T>& v, int nprobe) {
        std::vector<std::pair<float, int>> ds;
        ds.reserve(kclusters_);
        
        for (int c = 0; c < kclusters_; ++c) {
            ds.emplace_back(metric_fn_(v, centroids_[c]), c);
        }

        if (nprobe < kclusters_) {
            std::nth_element(ds.begin(), ds.begin() + nprobe, ds.end(),
                             [](auto& a, auto& b){ return a.first < b.first; });
            ds.resize(nprobe);
        }

        std::sort(ds.begin(), ds.end(), [](auto& a, auto& b){ return a.first < b.first; });
        std::vector<int> out;
        out.reserve(ds.size());
        for (auto& p : ds) out.push_back(p.second);

        return out;
    }

    template <typename T>
    void IVFPQ<T>::train_kmeans_(const Dataset<T>& data, int k, int iters) {
        const size_t N = data.size();

        std::cout << "Starting kmeans train" << std::endl;
        size_t sample_size = static_cast<size_t>(std::sqrt(static_cast<double>(N)));
        sample_size = std::max(sample_size, static_cast<size_t>(k));
        sample_size = std::min(sample_size, N);

        const size_t m = sample_size;

        init_centroids_(data, k, static_cast<int>(m));

        std::vector<int> assign(m, 0); //datapoint, assigned centroid
        std::vector<std::vector<float>> newC(k, std::vector<float>(dim_, 0.0f));
        std::vector<size_t> counts((k), 0); //number of points assigned to each centroid

        // should wait centroids to stabilize
        for (int it = 0; it < iters; ++it) {  
            for (size_t i = 0; i < m; ++i) { //could/should be randomized, maybe later
                assign[i] = nearest_centroid_(data[i]);
            }

            for (int c = 0; c < k; ++c) {
                std::fill(newC[(c)].begin(), newC[(c)].end(), 0.0f);
                counts[(c)] = 0;
            }

            // sums of assigned vectors
            for (size_t i = 0; i < m; ++i) {
                int c = assign[i];
                auto& acc = newC[(c)];
                const auto& v = data[i];
                for (int d = 0; d < dim_; ++d) {
                    acc[(d)] += static_cast<float>(v[d]);
                }
                counts[(c)]++;
            }

            // new centroids
            for (int c = 0; c < k; ++c) {
                if (counts[(c)] == 0) {
                    // If no points assigned, re-seed with a sample point
                    newC[(c)] = to_float_vec(data[(size_t)(c % m)]);
                } else {
                    const float inv = 1.0f / static_cast<float>(counts[(c)]);  
                    for (int d = 0; d < dim_; ++d) {
                        newC[(c)][(d)] =
                            (static_cast<float>(newC[(c)][(d)]) * inv);
                    }
                }
            }

            // update
            centroids_ = newC;
        }
    }

    template<typename T>
    void IVFPQ<T>::residual_subvector_(const Vec<T>& x, int c, int j, std::vector<float>& out) {
        out.resize(dim_sub_);
        const auto& mu = centroids_[c];
        const int off = j * dim_sub_;
        for (int t = 0; t < dim_sub_; ++t) {
            out[t] = static_cast<float>(x[off + t]) - static_cast<float>(mu[off + t]);
        }
    }

    template<typename T>
    void IVFPQ<T>::kmeans_subspace_(const std::vector<std::vector<float>>& data, int k, int iters, std::vector<std::vector<float>>& centers)
    { /*could use the existing but types might be pain to match (mainly dist signature wont work), might worth redesign if time suffices*/
        const size_t N = data.size();
        const int D = dim_sub_;
        centers.assign((k), std::vector<float>((D), 0.0f));

        for (int kk = 0; kk < k; ++kk) {
            centers[(kk)] = data[(kk % N)];
        }

        std::vector<int> assign(N, 0);
        std::vector<std::vector<float>> acc(k, std::vector<float>(D, 0.0f));
        std::vector<size_t> cnt(k, 0);

        auto l2 = [&](const std::vector<float>& a, const std::vector<float>& b){
            float s = 0.0f; for (int d = 0; d < D; ++d){ float diff = a[d]-b[d]; s += diff*diff; } return s;
        };

        // should wait centroids to stabilize
        for (int it = 0; it < iters; ++it) {

            for (size_t i = 0; i < N; ++i) {
                float best = std::numeric_limits<float>::infinity();
                int bidx = 0;
                for (int kk = 0; kk < k; ++kk) {
                    float d = l2(data[i], centers[kk]);
                    if (d < best) { best = d; bidx = kk; }
                }
                assign[i] = bidx;
            }


            for (int kk = 0; kk < k; ++kk) {
                std::fill(acc[kk].begin(), acc[kk].end(), 0.0f);
                cnt[kk] = 0;
            }


            for (size_t i = 0; i < N; ++i) {
                int kk = assign[i];
                auto& a = acc[kk];
                const auto& v = data[i];
                for (int d = 0; d < D; ++d) a[d] += v[d];
                cnt[kk]++;
            }

            for (int kk = 0; kk < k; ++kk) {
                if (cnt[kk] == 0) continue;
                const float inv = 1.0f / static_cast<float>(cnt[kk]);
                for (int d = 0; d < D; ++d) centers[kk][d] = acc[kk][d] * inv;
            }
        }
    }

    template<typename T>
    void IVFPQ<T>::train_pq_(const Dataset<T>& data,
                   const std::vector<int>& coarse_assign,
                   int iters, size_t sample_max)
    {
        std::cout << "Starting pq train" << std::endl;
        const size_t N = data.size();
        const int Ksub = ksub_();
        const size_t S = sample_max;

        std::vector<size_t> idxs;
        idxs.reserve(S);
        for (size_t i = 0; i < S; ++i) idxs.push_back(i); 

        codebooks_.assign((m_), {});

        // for each subspace j, collect residual sub-vectors and run k-means
        for (int j = 0; j < m_; ++j) {
            std::vector<std::vector<float>> subdata;
            subdata.reserve(S);
            std::vector<float> tmp;

            for (size_t s = 0; s < S; ++s) {
                size_t i = idxs[s];
                int c = coarse_assign[i];
                residual_subvector_(data[i], c, j, tmp);
                subdata.push_back(tmp);
            }

            std::vector<std::vector<float>> centers;
            kmeans_subspace_(subdata, Ksub, iters, centers);
            codebooks_[j] = std::move(centers);
        }
    }

    template<typename T>
    void IVFPQ<T>::encode_vector_(const Vec<T>& x, int c, Code& out) {
        const int Ksub = ksub_();
        std::vector<float> rj;

        for (int j = 0; j < m_; ++j) {
            residual_subvector_(x, c, j, rj);

            // find nearest codeword in subspace j
            float best = std::numeric_limits<float>::infinity();
            int   bestk = 0;
            const auto& book = codebooks_[j];
            for (int k = 0; k < Ksub; ++k) {
                float d = 0.0f;
                const auto& cw = book[k];
                for (int t = 0; t < dim_sub_; ++t) {
                    float diff = rj[t] - cw[t];
                    d += diff * diff;
                }
                if (d < best) { best = d; bestk = k; }
            }
            out[j] = static_cast<uint8_t>(bestk);
        }
}

    template<typename T>
    void IVFPQ<T>::build_lut_(const Vec<T>& q, int cid, std::vector<std::vector<float>>& lut) {
        const int Ksub = ksub_();
        lut.assign((m_), std::vector<float>((Ksub), 0.0f));

        std::vector<float> rj;
        for (int j = 0; j < m_; ++j) {
            residual_subvector_(q, cid, j, rj);
            const auto& book = codebooks_[(j)];
            for (int k = 0; k < Ksub; ++k) {
                float s = 0.0f;
                const auto& cw = book[(k)];
                for (int t = 0; t < dim_sub_; ++t) {
                    float diff = rj[(t)] - cw[(t)];
                    s += diff * diff;
                }
                lut[(j)][(k)] = s;
            }
        }
}

}