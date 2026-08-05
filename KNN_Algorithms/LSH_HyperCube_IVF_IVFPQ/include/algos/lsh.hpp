#include <functional>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstdint>
#include <limits>

#include "types.h"

namespace VectorSearch {

    template<typename T>
    class LSH {
        public:
            using MetricFn = std::function<float(const Vec<T>&, const Vec<T>&)>;
            LSH(int dim, int k, int L, double w, int seed, MetricFn metric_fn);
            void build(const Dataset<T>& dataset);
            SearchOutput knn_search(const Dataset<T>& queries, int k);
            SearchOutput range_search(const Dataset<T>& queries, double radius);
        private:
            int dim_; // vector dimension
            int k_; // Hash functions per table
            int L_; // Number of hash tables
            double w_; // Bucket width
            MetricFn metric_fn_;

            std::mt19937 rng_;

            const Dataset<T>* dataset_;
            std::vector<std::vector<std::vector<float>>> a_; // Random projection vectors L x k x dim
            std::vector<std::vector<float>> t_; // Random offsets L x k
            std::vector<std::vector<uint64_t>> r_; // Random weights for compounding hashes L x k

            std::uint64_t MOD_ = 4294967291ULL;

            using BucketKey = std::uint64_t;
            using HashTable = std::unordered_map<BucketKey, std::vector<int>>;
            std::vector<HashTable> hash_tables_; // L hash tables

            float dot (const Vec<T>& x, const std::vector<float>& y);

            std::int64_t h_l_i(int l, int i, const Vec<T>& v); //base hash function
            BucketKey g_l(int l, const Vec<T>& p); //compound hash function

            void allocate_structures_();
            void generate_hash_family_();
            void insert_point_(int id);

            void collect_candidates_(const Vec<T>& q, std::unordered_set<int>& candidates);

    };
}
#include "lsh.tpp"
