#pragma once
#include <vector>
#include <functional>
#include <cstdint>
#include <random>
#include <limits>
#include <algorithm>
#include <numeric>
#include <cmath>

#include "types.h"
#include "search_utils.h"

namespace VectorSearch {

/*split (cluster) all dataset vectors into 'kclusters' groups with k-means.
For each group (cluster), we keep a list of ids that belong to that cluster. This is the "inverted list".
At query time:
 We find the 'nprobe' closest cluster centroids to the query.
 We only scan points that live in these clusters (not the whole dataset).
 We compute normal L2 distances and keep the best N results.
This is faster than brute force because we read far fewer points.
 */
template<typename T>
class IVFFlat {
public:
    using MetricFn = std::function<float(const Vec<T>&, const Vec<T>&)>;

    IVFFlat(int dim,//dimensions of each vector
            int kclusters,//number of coarse centroids (nlist)
            int nprobe,//how many lists to visit per query
            int M,             // max candidates per query
            int max_iters,     // k-means iterations
            int seed, //random seed for kmeans++ init
            MetricFn metric_fn); //eucleidian dist

    void build(const Dataset<T>& dataset);

    SearchOutput knn_search(const Dataset<T>& queries, int top_k);
    SearchOutput range_search(const Dataset<T>& queries, double radius);

private:
    // params
    int dim_;
    int kclusters_;
    int nprobe_;
    int M_;
    int max_iters_;
    int seed_;
    MetricFn metric_fn_;
    std::mt19937 rng_;

    // data
    const Dataset<T>* dataset_ = nullptr;
    std::vector<std::vector<float>> centroids_; // [kclusters_][dim_]
    std::vector<IdList> lists_;                 // inverted lists: per centroid, dataset ids

    //dist from vector to centroid
    float dist_q_centroid_(const Vec<T>& v, const std::vector<float>& c) const;

    void kmeans_train_(const Dataset<T>& data);//run kmeans init and lloyd iterations to fill centroids
    int nearest_centroid_index_(const Vec<T>& v) const;//return the index of the closest centroid to vector v
    void rebuild_inverted_lists_();//after we have centroids, assign every dataset to its closest centroid
};

} // namespace VectorSearch

#include "ivfflat.tpp"
