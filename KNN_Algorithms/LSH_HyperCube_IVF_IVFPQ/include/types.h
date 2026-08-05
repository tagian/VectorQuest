#pragma once
#include <vector>

namespace VectorSearch {
    template<typename T>
    using Vec = std::vector<T>;
    
    template<typename T>
    using Matrix = std::vector<Vec<T>>; // used internally in the algos

    template<typename T>
    using Dataset = std::vector<Vec<T>>; //for input/output

    struct Result {
        uint32_t id = -1;
        // double dist = -1;
        float dist = -1.0f;
    };
    
    using IdList = std::vector<int>;
    using ResultList = std::vector<Result>;
    using KNNResults = std::vector<ResultList>;
    using RangeResults  = std::vector<IdList>;
    
    enum MetricType {L2, IP, COSINE};

    struct AlgoStats{
        double qps = 0.0; // queries per second 
        double avg_query_time = 0.0;
    };

    struct SearchOutput {
        KNNResults knn; // knn[i] is the knn results for query i
        RangeResults range_ids; // range_ids[i] is the range search results for query i
        AlgoStats stats;
    };

    struct EvalStats {
        double average_AF = 0.0; // average approximation factor
        double recall_at_N = 0.0;
        double qps = 0.0; // queries per second
        double tApproximateAverage = 0.0;
        double tGroundTruthAverage = 0.0;
    };
}
