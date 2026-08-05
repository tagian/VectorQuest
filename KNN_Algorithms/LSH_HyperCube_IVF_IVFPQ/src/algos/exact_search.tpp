// tagian
#include <chrono>
#include <queue>
#include <algorithm>

#include "types.h"


namespace VectorSearch {
    template<typename T>
    // inline ResultList topk_from_dists(const std::vector<double>& dists, int top_k) {
    inline ResultList topk_from_dists(const std::vector<float>& dists, int top_k) {

        ResultList results;
        // std::priority_queue<std::pair<double, uint32_t>> maxHeap;
        std::priority_queue<std::pair<float, uint32_t>> maxHeap;
        if (dists.empty() || top_k <= 0) return results;

        for (uint32_t i = 0; i < dists.size(); ++i) {
            maxHeap.push({dists[i], i});
            if (maxHeap.size() > top_k) {
                maxHeap.pop();
            }
        }
        while (!maxHeap.empty()) {
            results.push_back({maxHeap.top().second, maxHeap.top().first});
            maxHeap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }
    template<typename T>
    SearchOutput ExactSearch<T>::search(const Dataset<T>& queries, int top_k) {
        SearchOutput out;
        out.knn.clear();
        out.range_ids.clear();

        if (queries.empty() || dataset_.empty() || top_k <= 0) {
            return out;
        }

        auto start_time = std::chrono::high_resolution_clock::now();
        out.knn.reserve(queries.size());
        for (const auto& query : queries) {
            // std::vector<double> dists(dataset_.size());
            std::vector<float> dists(dataset_.size());
            for (int i = 0; i < dataset_.size(); ++i) {
                dists[i] = metric_fn_(query, dataset_[i]);
            }
            out.knn.push_back(topk_from_dists<T>(dists, top_k));
        }
        auto end_time =  std::chrono::high_resolution_clock::now();
        const double total_time = std::chrono::duration<double>(end_time - start_time).count();
        out.stats.avg_query_time = total_time / static_cast<double>(queries.size());
        out.stats.qps = (total_time > 0.0) ? static_cast<double>(queries.size()) / total_time : 0.0;

        return out;
    }

    template<typename T>
    SearchOutput ExactSearch<T>::range_search(const Dataset<T>& queries, double radius) {
        SearchOutput out;
        out.knn.clear();
        out.range_ids.clear();

        if (queries.empty() || dataset_.empty() || radius < 0.0) {
            return out;
        }

        auto start_time = std::chrono::high_resolution_clock::now();
        out.range_ids.reserve(queries.size());
        for (const auto& query : queries) {
            IdList ids;
            for (int i = 0; i < dataset_.size(); ++i) {
                // double dist = metric_fn_(query, dataset_[i]);
                float dist = metric_fn_(query, dataset_[i]);

                if (dist <= radius) {
                    ids.push_back(i);
                }
            }
            out.range_ids.push_back(ids);
        }
        auto end_time =  std::chrono::high_resolution_clock::now();
        const double total_time = std::chrono::duration<double>(end_time - start_time).count();
        out.stats.avg_query_time = total_time / static_cast<double>(queries.size());
        out.stats.qps = (total_time > 0.0) ? static_cast<double>(queries.size()) / total_time : 0.0;

        return out;
        
    }
} 