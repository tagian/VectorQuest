#pragma once
#include <string>
#include "types.h"
#include "lsh.hpp"
#include "ivfpq.hpp"
#include "ivfflat.hpp"
#include "hypercube.hpp"
#include "search_utils.h"

namespace VectorSearch {
    
    template <typename T>
    void pick_method(
        const Dataset<T>& train,
        const Dataset<T>& test,
        const std::string& method,
        int k,
        int L,
        int kproj,
        int M,
        int probes,
        int kclusters,
        int nprobe,
        int nbits,
        int N,
        double R,
        double w,
        bool doRange,
        SearchOutput& gt_knn,
        SearchOutput& gt_range,
        const std::string& type,
        int seed
    ){
        if (method == "lsh"){
            std::cout << "Using LSH with k=" << k << ", L=" << L << ", w=" << w << ", seed=" << seed << std::endl;
            LSH<T> lsh(type == "sift" ? 128 : type == "mnist" ? 784 : 320, k, L, w, seed, l2DistanceFloat<T>);
            std::cout << "Building LSH index..." << std::endl;
            lsh.build(train);
            std::cout << "Index built. Starting search..." << std::endl;
            gt_knn = lsh.knn_search(test, N);
            std::cout << "KNN search completed." <<  std::endl;
            if (doRange) gt_range = lsh.range_search(test, R);
            std::cout << "Range search completed." <<  std::endl;
        }
        else if (method == "hypercube") {
            VectorSearch::Hypercube<T> hc(
                static_cast<int>(train[0].size()), // dim
                kproj,                              // kproj (cube bits)
                w,                                  // window
                M,                                  // max candidates
                probes,                             // #probes
                seed,                               // RNG seed
                l2DistanceFloat<T>                                // MetricFn (e.g., l2DistanceFloat<T>)
            );
            hc.build(train);
            gt_knn = hc.knn_search(test, N);
            if (doRange) {
                gt_range = hc.range_search(test, R);
            }
        }
        else if (method == "ivfflat") {
            const int dim = (type == "sift" ? 128 : type == "mnist" ? 784 : 320);

            VectorSearch::IVFFlat<T> ivf(
                dim,
                kclusters,            // #clusters (nlist)
                nprobe,               // clusters to probe
                0,                    // TG2026/01/28, this param is wrong to even exist, even more being used
                15,                   // k-means iters (tweakable)
                seed,
                l2DistanceFloat<T>    // SAME metric as LSH/Hypercube
            );

            ivf.build(train);

            gt_knn = ivf.knn_search(test, N);
            if (doRange) gt_range = ivf.range_search(test, R); // R=2000 (MNIST) / 2 (SIFT) from CLI
        }
        else if (method == "ivfpq"){
            std::cout << "Using IVFPQ with kclusters=" << kclusters << ", probes=" << nprobe
                      << ", M=" << M << ", nbits=" << nbits << ", seed=" << seed << std::endl;
            IVFPQ<T> ivfpq(type == "sift" ? 128 : type == "mnist" ? 784 : 320, kclusters, nprobe, M, nbits, l2DistanceFloatIVFPQ<T>, seed);
            std::cout << "Building IVFPQ index..." << std::endl;
            ivfpq.build(train);
            std::cout << "Index built. Starting search..." << std::endl;
            gt_knn = ivfpq.knn_search(test, N);
            std::cout << "KNN search completed." <<  std::endl;
            if (doRange) gt_range = ivfpq.range_search(test, R);
            std::cout << "Range search completed." <<  std::endl;
        }
        else {
            throw std::invalid_argument("Unsupported method: " + method);
        }
    }

    void printUsage();

    // bool check_gt_file(const std::string& gtFile, const std::string& type, int N);
    SearchOutput load_gt_knn_from_file(const std::string& gtfile);
    SearchOutput load_gt_range_from_file(const std::string& gtfile);
    
    // bruteforce only
    void print_results(const SearchOutput& gt_knn, const SearchOutput& gt_range, const std::string& output_file,
                       int N, double R, bool doRange, int dataset_count, int query_count, const std::string& dataset_type); 
    // ann
    void print_results(const SearchOutput& knn_output, const SearchOutput& range_output, const SearchOutput& gt_knn,
                       const SearchOutput& gt_range, const std::string& output_file, int N, double R,
                       bool doRange, const std::string& method, int dataset_count, int query_count, const std::string& dataset_type);

}
