#pragma once
#include <vector>
#include <functional>
#include <random>
#include <stdexcept>
#include <algorithm>

#include "types.h"

namespace VectorSearch {
    template<typename T>
    class IVFPQ {
        public:
            using MetricFn = std::function<float(const Vec<T>&, const std::vector<float>&)>;
            IVFPQ(int dim, int kclusters, int nprobe, int m, int nbits, MetricFn metric_fn, int seed);
            void build(const Dataset<T>& dataset);
            SearchOutput knn_search(const Dataset<T>& queries, int k);
            SearchOutput range_search(const Dataset<T>& queries, double radius);
        private:
            using Code = std::vector<uint8_t>;
            using Posting = std::pair<uint32_t, Code>;

            int dim_;
            int kclusters_;
            int nprobe_;
            int m_;
            int nbits_;
            std::mt19937 rng_;
            MetricFn metric_fn_;
            bool built_ = false;
            int dim_sub_ = 0; // = dim_ / m_
            int ksub_() const { return 1 << nbits_; }

            std::vector<std::vector<float>> centroids_;                // size = kclusters_, each of length dim_
            std::vector<std::vector<Posting>> lists_;      // inverted lists, length kclusters_
            std::vector<std::vector<std::vector<float>>> codebooks_; // [m_][ksub][dim_sub]

            void init_centroids_(const Dataset<T>& data, int k, int sample_size);
            void train_kmeans_(const Dataset<T>& data, int k, int iters);
            int nearest_centroid_(const Vec<T>& v);
            std::vector<int> top_n_centroids_(const Vec<T>& v, int nprobe);
            void train_pq_(const Dataset<T>& data, const std::vector<int>& coarse_assign, int iters, size_t sample_max);
            void residual_subvector_(const Vec<T>& x, int c, int j, std::vector<float>& out);
            void kmeans_subspace_(const std::vector<std::vector<float>>& data,int k, int iters,std::vector<std::vector<float>>& centers);
            void encode_vector_(const Vec<T>& x, int c, Code& out);
            void build_lut_(const Vec<T>& q, int cid, std::vector<std::vector<float>>& lut);


        };
}

#include "ivfpq.tpp"
