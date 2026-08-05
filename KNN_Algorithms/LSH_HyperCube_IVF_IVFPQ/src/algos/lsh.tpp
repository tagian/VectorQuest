//tagian
namespace VectorSearch {

    struct ResultLess {
        bool operator()(const Result& a, const Result& b) const {
            return a.dist < b.dist;
        }
    };

    template<typename T>
    LSH<T>::LSH (int dim, int k, int L, double w, int seed, typename LSH<T>::MetricFn metric_fn)
        : dim_(dim), k_(k), L_(L), w_(w), metric_fn_(metric_fn), dataset_(nullptr), rng_(seed)
    {
        allocate_structures_();
        generate_hash_family_();
    }

    template<typename T>
    void LSH<T>::allocate_structures_(){
        a_.assign(L_, std::vector<std::vector<float> >(k_, std::vector<float>(dim_, 0.0f)));
        t_.assign(L_, std::vector<float>(k_, 0.0f));
        r_.assign(L_, std::vector<std::uint64_t>(k_, 0ULL));
        hash_tables_.assign(L_, HashTable());
    }
    
    template<typename T>
    void LSH<T>::generate_hash_family_(){
        std::normal_distribution<float> gaussian(0.0, 1.0);
        std::uniform_real_distribution<float> uniform(0.0, w_);
        std::uniform_int_distribution<std::uint64_t> urand64(0ULL, MOD_ - 1);

        for(int l = 0; l < L_; ++l){
            for(int i = 0; i < k_; ++i){
                for(int d = 0; d < dim_; ++d){
                    a_[l][i][d] = gaussian(rng_);
                }
                t_[l][i] = uniform(rng_);
                r_[l][i] = urand64(rng_);
            }
        }
    }

    template<typename T>
    void LSH<T>::insert_point_(int id){
        const Vec<T>& p = (*dataset_)[id];
        for(int l = 0; l < L_; ++l){
            BucketKey key = g_l(l, p);
            hash_tables_[l][key].push_back(id);
        }
    }

    template<typename T>
    float LSH<T>::dot (const Vec<T>& x, const std::vector<float>& y){
        float result = 0.0f;
        for(int i = 0; i < dim_; ++i){
            result += static_cast<float>(x[i]) * y[i];
        }
        return result;
    }

    template<typename T>
    std::int64_t LSH<T>::h_l_i(int l, int i, const Vec<T>& v){
        float proj = dot(v, a_[l][i]);
        float val = (proj + t_[l][i]) / w_;
        return static_cast<std::int64_t>(std::floor(val));
    }
    template<typename T>
    typename LSH<T>::BucketKey LSH<T>::g_l(int l, const Vec<T>& p){
        std::uint64_t hash_value = 0ULL;
        for(int i = 0; i < k_; ++i){
            std::int64_t h = h_l_i(l, i, p);
            std::uint64_t temp = (static_cast<std::uint64_t>(h) % MOD_) * (r_[l][i] % MOD_) % MOD_;
            hash_value = (hash_value + temp) % MOD_;
        }
        return hash_value;
    }

    template<typename T>
    void LSH<T>::collect_candidates_(const Vec<T>& q, std::unordered_set<int>& candidates){
        for(int l = 0; l < L_; ++l){
            BucketKey key = g_l(l, q);
            auto it = hash_tables_[l].find(key);
            if(it != hash_tables_[l].end()){
                const std::vector<int>& bucket = it->second;
                for(int id : bucket){
                    candidates.insert(id);
                }
            }
        }
    }

    template <typename T>
    void LSH<T>::build(const Dataset<T>& dataset){
        dataset_ = &dataset;
        for(int id = 0; id < static_cast<int>(dataset.size()); ++id)
            insert_point_(id);
    }

    template<typename T>
    SearchOutput LSH<T>::knn_search(const Dataset<T>& queries, int k_neighbors) {
        SearchOutput out;
        out.knn.resize(queries.size());

        std::chrono::time_point<std::chrono::high_resolution_clock> t0 =
            std::chrono::high_resolution_clock::now();

        #pragma omp parallel for
        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            const typename Dataset<T>::value_type& q = queries[qi];

            std::unordered_set<int> cand;
            cand.reserve(256u);
            collect_candidates_(q, cand);

            // if (cand.empty() && dataset_ != 0 && !dataset_->empty()) {
            //     for (int id = 0; id < static_cast<int>(dataset_->size()); ++id) cand.insert(id);
            // }

            std::vector<Result> pool;
            pool.reserve(cand.size());
            for (std::unordered_set<int>::const_iterator it = cand.begin(); it != cand.end(); ++it) {
                int id = *it;
                float d = metric_fn_(q, (*dataset_)[static_cast<std::size_t>(id)]);
                Result r; r.id = static_cast<std::uint32_t>(id); r.dist = d;
                pool.push_back(r);
            }

            if (static_cast<int>(pool.size()) > k_neighbors) {
                // nth_element then full sort of the top-k
                std::nth_element(pool.begin(),
                                 pool.begin() + k_neighbors,
                                 pool.end(),
                                 ResultLess());
                pool.resize(static_cast<std::size_t>(k_neighbors));
                std::sort(pool.begin(), pool.end(), ResultLess());
            } else {
                std::sort(pool.begin(), pool.end(), ResultLess());
            }

            out.knn[qi] = pool;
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

    template<typename T>
    SearchOutput LSH<T>::range_search(const Dataset<T>& queries, double radius) {
        SearchOutput out;
        out.range_ids.resize(queries.size());

        std::chrono::time_point<std::chrono::high_resolution_clock> t0 =
            std::chrono::high_resolution_clock::now();

        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            const typename Dataset<T>::value_type& q = queries[qi];

            std::unordered_set<int> cand;
            cand.reserve(256u);
            collect_candidates_(q, cand);

            // if (cand.empty() && dataset_ != 0 && !dataset_->empty()) {
            //     for (int id = 0; id < static_cast<int>(dataset_->size()); ++id) cand.insert(id);
            // }

            std::vector<int> hits;
            for (std::unordered_set<int>::const_iterator it = cand.begin(); it != cand.end(); ++it) {
                int id = *it;
                float d = metric_fn_(q, (*dataset_)[static_cast<std::size_t>(id)]);
                if (d <= radius) hits.push_back(id);
            }
            out.range_ids[qi] = hits;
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