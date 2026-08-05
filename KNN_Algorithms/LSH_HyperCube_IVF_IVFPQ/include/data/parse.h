#include <cstdint>
#include <string>
#include "types.h"

namespace VectorSearch {

Dataset<uint8_t> parse_MNIST(const std::string& filename);
Dataset<float> parse_SIFT(const std::string& filename, std::string type);
Dataset<float> parse_protein(const std::string& filename);

template <typename T>
T parse(const char* s);

template <>
inline int parse<int>(const char* s) { return std::stoi(std::string{s}); }

template <>
inline double parse<double>(const char* s) { return std::stod(std::string{s}); }

template <>
inline bool parse<bool>(const char* s) {
    std::string v{s};
    if (v == "true" || v == "1") return true;
    if (v == "false" || v == "0") return false;
    throw std::invalid_argument("expected boolean true/false or 1/0");
}


}