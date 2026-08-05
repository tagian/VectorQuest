#pragma once
#include <functional>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <algorithm>

#include "types.h"

/*
We map each vector to a vertex of a k-dimensional hypercube (k bits).
Each bit comes from a 1D hash of the form: floor((a·x + b)/w) % 2, memoized to {0,1}.
We store, for each k-bit vertex, the ids of points that land there.
At query time, we look at the "home" vertex, then also nearby vertices in increasing Hamming distance
(multi-probe). We only compute distances to the points from these vertices.
This is faster than brute force because we don't check every point
*/



//This class builds and searches a single-table Hypercube LSH index. 
namespace VectorSearch {

    template<typename T>
    class Hypercube {
    public:
        using MetricFn = std::function<float(const Vec<T>&, const Vec<T>&)>;

        Hypercube(int dim,
                  int kproj,
                  double w,
                  int M,
                  int probes,
                  int seed,
                  MetricFn metric_fn);

        void build(const Dataset<T>& dataset);

        SearchOutput knn_search(const Dataset<T>& queries, int k_neighbors);
        SearchOutput range_search(const Dataset<T>& queries, double radius);

    private:
        // === parameters / state ===
        int dim_; //dimensions per vector
        int kproj_;//cube dimension (# projection bits)
        double w_;//bucket width in p-stable hashing
        int M_;// max candidates per query
        int probes_;// how many verticles to try per query
        MetricFn metric_fn_;
        std::mt19937 rng_;//random generator

        const Dataset<T>* dataset_; // not owning

        // p-stable family: a_[i][d], b_[i]
        std::vector<std::vector<float>> a_; // kproj_ x dim_
        std::vector<float> b_;              // kproj_

        // per-dimension memo f_i: Z -> {0,1}
        std::vector<std::unordered_map<std::int64_t, uint8_t>> fbit_;

        // single table keyed by packed k-bit vertex
        using VertexKey = std::uint32_t; // assume kproj_ <= 32


        /*one big hash table:
        key   = VertexKey (k packed bits)
        value = vector of ids that hashed to that vertex 
        */
        std::unordered_map<VertexKey, std::vector<int>> table_;

        // === helpers ===
        void allocate_structures_();
        void generate_hash_family_();

        float dot (const Vec<T>& x, const std::vector<float>& y);//dot product
        std::int64_t h_i(int i, const Vec<T>& v);          // base hash
        uint8_t bit_i(int i, std::int64_t hi);             // memo bit f_i(h)
        VertexKey vertex_of(const Vec<T>& v);              // pack k bits

        void insert_point_(int id, VertexKey vkey);

        void probe_vertices_(VertexKey home, std::vector<VertexKey>& out) const;
        void collect_candidates_(VertexKey home, std::unordered_set<int>& candidates) const;
    };

}
#include "hypercube.tpp"
