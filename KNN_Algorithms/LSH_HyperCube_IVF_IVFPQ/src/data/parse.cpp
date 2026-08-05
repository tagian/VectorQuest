#include <stdexcept>
#include <fstream>
#include <string>

#include "parse.h"
#include "types.h"

namespace VectorSearch {
    
    uint32_t big_to_little_uint32(uint32_t val) {
        return ((val & 0x000000FF) << 24) |
               ((val & 0x0000FF00) << 8)  |
               ((val & 0x00FF0000) >> 8)  |
               ((val & 0xFF000000) >> 24);
    }

    //MNIST is stored in big-endian format
    Dataset<uint8_t> parse_MNIST(const std::string& filename){
    //check if file endianness differs with mine ) ignore for now  
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Failed to open file");
        }
    
        uint32_t magic_number;
        file.read(reinterpret_cast<char*>(&magic_number), sizeof(magic_number));
        magic_number = big_to_little_uint32(magic_number);
        if (magic_number != 2051) {
            throw std::runtime_error("Invalid MNIST file");
        }
    
        uint32_t num_images;
        file.read(reinterpret_cast<char*>(&num_images), sizeof(num_images));
        num_images = big_to_little_uint32(num_images);
    
        uint32_t num_rows;
        uint32_t num_cols;
        file.read(reinterpret_cast<char*>(&num_rows), sizeof(num_rows));
        file.read(reinterpret_cast<char*>(&num_cols), sizeof(num_cols));
        num_rows = big_to_little_uint32(num_rows);
        num_cols = big_to_little_uint32(num_cols);
    
        Dataset<uint8_t> dataset(num_images, Vec<uint8_t>(num_rows * num_cols));
    
        for (uint32_t i = 0; i < num_images; ++i) {
            for (uint32_t j = 0; j < num_rows * num_cols; ++j) {
                uint8_t pixel;
                file.read(reinterpret_cast<char*>(&pixel), sizeof(pixel));
                dataset[i][j] = pixel;
            }
        }

        return dataset;
    }

    //SIFT is stored in little-endian format
    //if type=train ->1000000 vectors else 10.000, always 128 features
    // Dataset<float> parse_SIFT(const std::string& filename, std::string type){
    //     std::ifstream file(filename, std::ios::binary);
    //     if (!file) {
    //         throw std::runtime_error("Failed to open file");
    //     }
        
    //     uint32_t num_vectors;
    //     if (type == "train") {
    //         num_vectors = 1000000;
    //     } else {
    //         num_vectors = 10000;
    //     }

    //     Dataset<float> dataset(num_vectors, Vec<float>(128));

    //     for (uint32_t i = 0; i < num_vectors; ++i) {
    //         file.seekg(4, std::ios::cur); //skip the first 4 bytes (dimension)
    //         for (uint32_t j = 0; j < 128; ++j) {
    //             float value;
    //             file.read(reinterpret_cast<char*>(&value), sizeof(value));
    //             dataset[i][j] = value;
    //         }
    //     }

    //     return dataset;
    // }

    Dataset<float> parse_SIFT(const std::string& filename, std::string type){
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open file");
    }

    Dataset<float> dataset;

    while (true) {
        uint32_t dim;
        if (!file.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
            break; //EOF
        }
        if (dim != 128) {
            throw std::runtime_error("Unexpected SIFT dimension: " + std::to_string(dim));
        }
        Vec<float> vec(128);
        if (!file.read(reinterpret_cast<char*>(vec.data()), dim * sizeof(float))) {
            throw std::runtime_error("Unexpected end of file while reading vector data");
        }

        dataset.push_back(std::move(vec));
    }

    return dataset;
    }

// [uint32 L] [L bytes UTF-8 id] [320 float32 embedding]
Dataset<float> parse_protein(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open file");
    }

    uint32_t kDim = 320;
    Dataset<float> dataset;

    while (true) {
        uint32_t L = 0;

        if (!file.read(reinterpret_cast<char*>(&L), sizeof(L))) {
            break; // EOF
        }

        std::string pid;
        pid.resize(L);
        if (L > 0 && !file.read(pid.data(), static_cast<std::streamsize>(L))) {
            throw std::runtime_error("Unexpected end of file while reading protein id");
        }

        Vec<float> vec(kDim);
        if (!file.read(reinterpret_cast<char*>(vec.data()),
                       static_cast<std::streamsize>(kDim * sizeof(float)))) {
            throw std::runtime_error("Unexpected end of file while reading protein embedding");
        }

        dataset.push_back(std::move(vec));
    }

    return dataset;
}


}