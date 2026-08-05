#pragma once
#include <string>
#include <queue>
#include <cmath>
#include "types.h"

namespace VectorSearch {

    template<typename T>
    double l2Distance(const Vec<T>& a, const Vec<T>& b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("Vectors must be of the same dimension for L2 distance.");
        }
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    template<typename T>
    float l2DistanceFloat(const Vec<T>& a, const Vec<T>& b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("Vectors must be of the same dimension for L2 distance.");
        }
        float sum = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    template<typename T>
    float l2DistanceFloatIVFPQ(const Vec<T>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("Vectors must be of the same dimension for L2 distance.");
        }
        float sum = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    template <typename T>
    std::vector<float> to_float_vec(const Vec<T>& v) {
        std::vector<float> out(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            out[i] = static_cast<float>(v[i]);
        return out;
}


}