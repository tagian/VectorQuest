#ifdef _WIN32
#include <windows.h>    
#else
#include <unistd.h>
#endif

//new
#include <iomanip>
//new
#include <regex>
#include <iostream>
#include <string>
#include <filesystem>
#include <sstream>
#include <fstream>
#include "types.h"
#include "parse.h"
#include "search_utils.h"
#include "exact_search.hpp"
#include "runtime_helper.h"



namespace VectorSearch {
    

    std::string get_pc_name() {
    #ifdef _WIN32
        char buffer[MAX_COMPUTERNAME_LENGTH + 1];
        DWORD size = sizeof(buffer);
        if (GetComputerNameA(buffer, &size))
            return std::string(buffer);
        else
            return "";
    #else
        char buffer[256];
        if (gethostname(buffer, sizeof(buffer)) == 0)
            return std::string(buffer);
        else
            return "";
    #endif
    }
    
    bool case_insensitive_equal_char(char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    }
   
    void printUsage(){
        std::cout << "Usage: ./search -d <input_file> -q <query_file> -o <output_file> -type <data_type> -lsh/-hypercube/-ivfflat/-ivfpq [options]. Let brute default or give correct gt file" << std::endl;
        std::cout << "Options:" << std::endl;
        std::cout << "-N <int>                Number of nearest neighbors to search (default: 1)" << std::endl;
        std::cout << "-R <double>             Range for range search (default: MNIST: 2, SIFT: 2000.0)" << std::endl;
        std::cout << "-w <double>             Window size for LSH/Hypercube (default: 4.0)" << std::endl;
        std::cout << "-k <int>                Number of hash functions (default: 4)" << std::endl;
        std::cout << "-L <int>                Number of hash tables (for LSH) (default: 5)" << std::endl;
        std::cout << "-kproj <int>            Number of projections (for LSH/Hypercube) (default: 14)" << std::endl;
        std::cout << "-M <int>                Max points to examine (for Hypercube/IVFFlat) (default: 10)" << std::endl;
        std::cout << "-probes <int>           Number of probes (for Hypercube) (default: 2)" << std::endl;
        std::cout << "-kclusters <int>        Number of clusters (for IVFFlat/IVFPQ) (default: 50)" << std::endl;
        std::cout << "-nprobe <int>           Number of probes (for IVFFlat/IVFPQ) (default: 5)" << std::endl;
        std::cout << "-nbits <int>            Number of bits per subvector (for IVFPQ) (default: 8)" << std::endl;
        std::cout << "-seed <int>             Random seed (default: 1)" << std::endl;
        std::cout << "-range <true/false>     Whether to perform range search (default: false)" << std::endl;
        std::cout << "-qcount <int>          Number of queries to process (default: all)" << std::endl;
        std::cout << "-dcount <int>          Number of dataset points to process (default: all)" << std::endl;
        std::cout << "-brute <true/false>    Whether to perform brute-force search for ground truth (default: true)" << std::endl;
        std::cout << "-gt <file>             File to load ground truth (default: none) EG: mnist - 1 Nearest_Neighbors - DESKTOP-U1BC83D - -D5000-Q1000.txt" << std::endl;
        std::cout << "--OverrideAnnOnlyBrute   Produce only brute-force results" << std::endl;

    }

    // Dataset_Type-Nearest_Neighbors-PCName-Timestamp.txt
    // Eg: MNIST-5NN-OfficePC-20251026T130045.txt


    std::string trim(const std::string& s) {
        size_t start = s.find_first_not_of(" \t\r\n");
        size_t end   = s.find_last_not_of(" \t\r\n");
        if (start == std::string::npos) return "";
        return s.substr(start, end - start + 1);
    }

    std::vector<std::string> split_csv(const std::string& line) {
        std::vector<std::string> parts;
        std::istringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ',')) {
            parts.push_back(trim(token));
        }
        return parts;
    }

    SearchOutput load_gt_knn_from_file(const std::string& gtfile) {
        SearchOutput out;
        std::ifstream ifs(gtfile);
        if (!ifs) {
            std::cerr << "Error: cannot open file " << gtfile << "\n";
            return out;
        }
        std::string line;
        bool in_knn = false;
        std::unordered_map<int, ResultList> temp_results;

        while (std::getline(ifs, line)) {
            line = trim(line);
            if (line.empty()) continue;

            if (line.rfind("# KNN_Results", 0) == 0) {
                in_knn = true;
                continue;
            }
            if (line.rfind("#", 0) == 0 && line != "# KNN_Results") {
                in_knn = false;
                continue;
            }

            if (in_knn) {
                if (line == "query,rank,id,dist") continue; // header
                auto parts = split_csv(line);
                if (parts.size() < 4) continue;

                int query = std::stoi(parts[0]);
                // rank = parts[1], but we can ignore it
                int id = std::stoi(parts[2]);
                double dist = std::stod(parts[3]);
                Result r;
                r.id = id;
                r.dist = dist;
                temp_results[query].push_back(r);
            }
        }

        // Fill in vector<ResultList>
        size_t max_query = 0;
        for (const auto& kv : temp_results) max_query = std::max(max_query, (size_t)kv.first);
        out.knn.resize(max_query + 1);
        for (const auto& kv : temp_results) {
            out.knn[kv.first] = kv.second;
        }

        ifs.clear();
        ifs.seekg(0);
        while (std::getline(ifs, line)) {
            if (line.rfind("knn_qps:", 0) == 0)
                out.stats.qps = std::stod(line.substr(line.find(":") + 1));
            if (line.rfind("knn_avg_query_time_s:", 0) == 0)
                out.stats.avg_query_time = std::stod(line.substr(line.find(":") + 1));
        }

        return out;
    }

    SearchOutput load_gt_range_from_file(const std::string& gtfile) {
        SearchOutput out;
        std::ifstream ifs(gtfile);
        if (!ifs) {
            std::cerr << "Error: cannot open file " << gtfile << "\n";
            return out;
        }

        std::string line;
        bool in_range = false;
        std::unordered_map<int, IdList> temp_ids;

        while (std::getline(ifs, line)) {
            line = trim(line);
            if (line.empty()) continue;

            if (line.rfind("# Range_Results", 0) == 0) {
                in_range = true;
                continue;
            }
            if (line.rfind("#", 0) == 0 && line != "# Range_Results") {
                in_range = false;
                continue;
            }

            if (in_range) {
                if (line == "query,id") continue; // header
                auto parts = split_csv(line);
                if (parts.size() < 2) continue;

                int query = std::stoi(parts[0]);
                int id = std::stoi(parts[1]);
                temp_ids[query].push_back(id);
            }
        }

        size_t max_query = 0;
        for (const auto& kv : temp_ids) max_query = std::max(max_query, (size_t)kv.first);
        out.range_ids.resize(max_query + 1);
        for (const auto& kv : temp_ids) {
            out.range_ids[kv.first] = kv.second;
        }

        ifs.clear();
        ifs.seekg(0);
        while (std::getline(ifs, line)) {
            if (line.rfind("range_qps:", 0) == 0)
                out.stats.qps = std::stod(line.substr(line.find(":") + 1));
            if (line.rfind("range_avg_query_time_s:", 0) == 0)
                out.stats.avg_query_time = std::stod(line.substr(line.find(":") + 1));
        }

        return out;
    }

    void print_results(const SearchOutput& gt_knn, const SearchOutput& gt_range, 
    const std::string& output_file, int N, double R, bool doRange, int dataset_count, int query_count, const std::string& dataset_type){
        const std::string pc_name = get_pc_name();
        std::ostringstream fname;
        fname << dataset_type
          << " - " << N << " Nearest_Neighbors - "
          << pc_name
          << " - -D" << dataset_count
          << "-Q" << query_count
          << ".txt";
        std::ofstream ofs(fname.str(), std::ios::out | std::ios::trunc);
        ofs << "# Metadata\n";
        ofs << "dataset_type: " << dataset_type << "\n";
        ofs << "pc_name: " << pc_name << "\n";
        ofs << "N: " << N << "\n";
        ofs << "R: " << std::fixed << std::setprecision(6) << R << "\n";
        ofs << "dataset_count: " << dataset_count << "\n";
        ofs << "query_count: " << query_count << "\n";
        ofs << "knn_qps: " << std::fixed << std::setprecision(6) << gt_knn.stats.qps << "\n";
        ofs << "knn_avg_query_time_s: " << std::fixed << std::setprecision(6) << gt_knn.stats.avg_query_time << "\n";
        if (doRange) {
            ofs << "range_qps: " << std::fixed << std::setprecision(6) << gt_range.stats.qps << "\n";
            ofs << "range_avg_query_time_s: " << std::fixed << std::setprecision(6) << gt_range.stats.avg_query_time << "\n";
        }
        ofs << "\n";

        ofs << "# KNN_Results\n";
        ofs << "query,rank,id,dist\n";

        const auto& all_knn = gt_knn.knn; // vector<ResultList>; Result has {id, dist}
        for (size_t qi = 0; qi < all_knn.size(); ++qi) {
            const auto& list = all_knn[qi];
            const size_t upto = std::min(static_cast<size_t>(N), list.size());
            for (size_t k = 0; k < upto; ++k) {
                const Result& r = list[k];
                ofs << qi << "," << k << "," << r.id << "," << std::fixed << std::setprecision(6) << r.dist << "\n";
            }
        }
    ofs << "\n";

    if (doRange) {
        ofs << "# Range_Results\n";
        ofs << "query,id\n";
        const auto& all_range = gt_range.range_ids; // vector<IdList>
        for (size_t qi = 0; qi < all_range.size(); ++qi) {
            const auto& ids = all_range[qi];
            for (size_t j = 0; j < ids.size(); ++j) {
                ofs << qi << "," << ids[j] << "\n";
            }
        }
        ofs << "\n";
    }

    ofs.flush();

    }

    void print_results(const SearchOutput& knn_output, const SearchOutput& range_output, const SearchOutput& gt_knn,
    const SearchOutput& gt_range, const std::string& output_file, int N, double R,
    bool doRange, const std::string& method, int dataset_count, int query_count, const std::string& dataset_type){
        std::ofstream out(output_file);
        if (!out.is_open()) {
            std::cerr << "Error: Could not open file " << output_file << std::endl;
            return;
        }

        out << "<" << method << ">\n\n";

        double total_AF = 0.0;
        double total_recall = 0.0;
        size_t valid_queries = 0;

        const size_t q_count = std::min(knn_output.knn.size(), gt_knn.knn.size());
        if (q_count == 0) {
            out << "No queries to evaluate.\n";
        }
        if (knn_output.knn.size() != gt_knn.knn.size()) {
            std::cerr << "Warning: mismatch in query counts: knn=" << knn_output.knn.size()
                  << " vs gt=" << gt_knn.knn.size() << std::endl;
        }


        for (size_t q = 0; q < knn_output.knn.size(); ++q) {
            out << "Query: " << q << "\n";

            const auto& knn_res = knn_output.knn[q];
            const auto& gt_res = gt_knn.knn[q];

            if (gt_res.empty()) continue;

            for (size_t i = 0; i < knn_res.size() && i < (size_t)N; ++i) {
                out << "Nearest neighbor-" << (i + 1) << ": image_id_in_data_set = " << knn_res[i].id << "\n";
                out << "distanceApproximate: " << knn_res[i].dist << "\n";

                if (i < gt_res.size()){
                    out << "distanceTrue: " << gt_res[i].dist << "\n";
                }
                else
                    out << "distanceTrue: N/A\n";
            }

            if (!knn_res.empty() && !gt_res.empty() && gt_res[0].dist > 0) {
                total_AF += static_cast<double>(knn_res[0].dist) / gt_res[0].dist;
            }

            std::unordered_set<uint32_t> gt_ids;
            for (size_t i = 0; i < gt_res.size() && i < (size_t)N; ++i) {
                gt_ids.insert(gt_res[i].id);
            }

            int correct = 0;
            for (size_t i = 0; i < knn_res.size() && i < (size_t)N; ++i) {
                if (gt_ids.count(knn_res[i].id)) correct++;
            }

            total_recall += static_cast<double>(correct) / N;
            valid_queries++;

            out << "\n";
        }

        std::cout << "Finished KNN results printing." << std::endl;

        for (size_t q = 0; q < range_output.range_ids.size(); ++q) {
            if (!doRange) break;

            out << "Range Search Query: " << q << "\n";

            const auto& range_res = range_output.range_ids[q];
            const auto& gt_res = gt_range.range_ids[q];

            out << "Approximate Range Neighbors IDs: ";
            for (const auto& id : range_res) {
                out << id << " ";
            }
            out << "\n";
        }

        //     out << "True Range Neighbors IDs: ";
        //     for (const auto& id : gt_res) {
        //         out << id << " ";
        //     }
        //     out << "\n\n";
        // }

        double avg_AF = (valid_queries > 0) ? total_AF / valid_queries : 0.0;
        double recallN = (valid_queries > 0) ? total_recall / valid_queries : 0.0;

        out << "Average AF: " << avg_AF << "\n";
        out << "Recall@N: " << recallN << "\n";
        out << "QPS: " << knn_output.stats.qps << "\n";
        out << "tApproximateAverage: " << knn_output.stats.avg_query_time << "\n";
        out << "tTrueAverage: " << gt_knn.stats.avg_query_time << "\n\n";

        out << "N: " << N << "\n";
        if (doRange)
            out << "R: " << R << "\n";
        out << "Dataset count: " << dataset_count << "\n";
        out << "Query count: " << query_count << "\n";
        out << "Dataset type: " << dataset_type << "\n";

        out.close();

        std::cout << "Results saved to " << output_file << std::endl;
    }

    // void print_results(const SearchOutput& knn_output, const SearchOutput& range_output, const SearchOutput& gt_knn,
    // const SearchOutput& gt_range, const std::string& output_file, int N, double R,
    // bool doRange, const std::string& method, int dataset_count, int query_count, const std::string& dataset_type){
    //     std::ofstream out(output_file);
        
    //     std::cout << "Warning: Printing only knn list based on approximate method, method above for full stats \n";

    //     if (!out.is_open()) {
    //         std::cerr << "Error: Could not open file " << output_file << std::endl;
    //         return;
    //     }
    //     out << "<" << method << ">\n\n";

    //     for (size_t q = 0; q < knn_output.knn.size(); ++q) {
    //         out << "Query: " << q << "->";

    //         const auto& knn_res = knn_output.knn[q];

    //         for (size_t i = 0; i < knn_res.size() && i < (size_t)N; ++i) {
    //             out << knn_res[i].id << ",";
    //         }
    //         out << "\n";
    //     }

    //     out << "Finished KNN results printing."; 

    //     std::cout << "Finished KNN results printing." << std::endl;

    //     out.close();

    //     std::cout << "Results saved to " << output_file << std::endl;
    // }


}   