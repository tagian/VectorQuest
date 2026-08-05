#pragma once
#include <vector>
#include <functional>
#include "types.h"


namespace VectorSearch {
    template<typename T>
    class ExactSearch {
    public:
        // using MetricFn = std::function<double(const Vec<T>&, const Vec<T>&)>;
        using MetricFnFloat = std::function<float(const Vec<T>&, const Vec<T>&)>;

        // ExactSearch(const Dataset<T>& dataset, MetricFn metric_fn) : dataset_(dataset), metric_fn_(metric_fn) {}
        ExactSearch(const Dataset<T>& dataset, MetricFnFloat metric_fn) : dataset_(dataset), metric_fn_(metric_fn) {}
        SearchOutput search(const Dataset<T>& queries, int top_k);
        SearchOutput range_search(const Dataset<T>& queries, double radius);
        SearchOutput search(const Vec<T>& query, int top_k) {
            Dataset<T> qs{query};
            return search(qs, top_k);
        }
        SearchOutput range_search(const Vec<T>& query, double radius) {
            Dataset<T> qs{query};
            return range_search(qs, radius);
        }
  
    private:
        const Dataset<T>& dataset_;
        // MetricFn metric_fn_;
        MetricFnFloat metric_fn_;
    };

}

#include "exact_search.tpp"