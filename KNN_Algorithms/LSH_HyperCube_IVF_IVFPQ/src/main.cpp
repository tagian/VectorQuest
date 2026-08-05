#include <iostream>
#include <string>
#include "parse.h"
#include "exact_search.hpp"
#include "types.h"         
#include "search_utils.h"
#include "runtime_helper.h"

using namespace VectorSearch;
using namespace std;

enum class Method {Brute, LSH, Hypercube, IVFFlat, IVFPQ, Unknown};
enum class DataType {SIFT, MNIST, PROTEIN,Unknown};

struct Config {

    string input_file, query_file, output_file, gtFile;

    int N = 10, seed = 1;
    double R = 2000.0, w = 4.0;
    bool doRange = false;
    bool doBrute = true; // whether to also compute GT when doing ANN
    int query_count = 0;
    int dataset_count = 0;
    Method method = Method::Unknown;
    DataType type = DataType::Unknown;

    int k = 4, L = 5, kproj = 14, M = 16;
    int probes = 2, kclusters = 50, nprobe = 5, nbits = 8;
    bool OverrideAnnOnlyBrute = false; 
};

void die(const string& msg) {
    cerr << "Error: " << msg << endl;
    printUsage();
    std::cerr.flush();               // belt-and-suspenders

    std::exit(1);
}

Method parseMethod(const string& flag) {
    if (flag == "-lsh")       return Method::LSH;
    if (flag == "-hypercube") return Method::Hypercube;
    if (flag == "-ivfflat")   return Method::IVFFlat;
    if (flag == "-ivfpq")     return Method::IVFPQ;
    return Method::Unknown;
}

string to_string(Method m) {
    switch (m) {
        case Method::Brute: return "brute";
        case Method::LSH: return "lsh";
        case Method::Hypercube: return "hypercube";
        case Method::IVFFlat: return "ivfflat";
        case Method::IVFPQ: return "ivfpq";
        default: return "unknown";
    }
}

DataType parseType(const string& s) {
    if (s == "sift")  return DataType::SIFT;
    if (s == "mnist") return DataType::MNIST;
    if (s == "protein") return DataType::PROTEIN;
    return DataType::Unknown;
}

Config parseArgs(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage();
        std::exit(1);
    }

    Config c;
    auto needValue = [&](int& i, const char* flag) -> const char* {
        if (i + 1 >= argc) die(string("missing value for ") + flag);
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (auto m = parseMethod(arg); m != Method::Unknown) { c.method = m; continue; }
        if (arg == "--OverrideAnnOnlyBrute") { c.method = Method::Brute; c.OverrideAnnOnlyBrute = true; continue; }

        if (arg == "-d")       { c.input_file  = needValue(i, "-d");       continue; }
        if (arg == "-q")       { c.query_file  = needValue(i, "-q");       continue; }
        if (arg == "-o")       { c.output_file = needValue(i, "-o");       continue; }
        if (arg == "-gt")      { c.gtFile      = needValue(i, "-gt");      continue; }
        if (arg == "-type")    { c.type = parseType(needValue(i, "-type")); continue; }

        if (arg == "-N")       { c.N           = parse<int>(needValue(i, "-N")); continue; }
        if (arg == "-R")       { c.R           = parse<double>(needValue(i, "-R")); continue; }
        if (arg == "-w")       { c.w           = parse<double>(needValue(i, "-w")); continue; }
        if (arg == "-k")       { c.k           = parse<int>(needValue(i, "-k")); continue; }
        if (arg == "-L")       { c.L           = parse<int>(needValue(i, "-L")); continue; }
        if (arg == "-kproj")   { c.kproj       = parse<int>(needValue(i, "-kproj")); continue; }
        if (arg == "-M")       { c.M           = parse<int>(needValue(i, "-M")); continue; }
        if (arg == "-probes")  { c.probes      = parse<int>(needValue(i, "-probes")); continue; }
        if (arg == "-kclusters"){ c.kclusters  = parse<int>(needValue(i, "-kclusters")); continue; }
        if (arg == "-nprobe")  { c.nprobe      = parse<int>(needValue(i, "-nprobe")); continue; }
        if (arg == "-nbits")   { c.nbits       = parse<int>(needValue(i, "-nbits")); continue; }
        if (arg == "-seed")    { c.seed        = parse<int>(needValue(i, "-seed")); continue; }
        if (arg == "-qcount")  { c.query_count = parse<int>(needValue(i, "-qcount")); continue; }
        if (arg == "-dcount")  { c.dataset_count = parse<int>(needValue(i, "-dcount")); continue; }
        if (arg == "-range")   { c.doRange     = parse<bool>(needValue(i, "-range")); continue; }
        if (arg == "-brute")   { c.doBrute     = parse<bool>(needValue(i, "-brute")); continue; }

        die("unknown flag: " + string(arg));
    }

    // if not brute-only, enforce required fields
    if (c.method != Method::Brute) {
        if (c.input_file.empty() || c.query_file.empty() || c.output_file.empty() || c.type == DataType::Unknown || c.method == Method::Unknown) {
            die("missing required arguments for ANN run");
        }
    }
    return c;
}

template <typename T>
void maybe_resize(Dataset<T>& train, Dataset<T>& test, int dataset_count, int query_count) {
    if (query_count > 0 && query_count < static_cast<int>(test.size()))   test.resize(query_count);
    if (dataset_count > 0 && dataset_count < static_cast<int>(train.size())) train.resize(dataset_count);
}

template <typename T, typename ParseTrainFn, typename ParseTestFn, typename DistFn>
void run(const Config& cfg,
         ParseTrainFn parse_train,
         ParseTestFn parse_test,
         DistFn dist)
{
    cout << "Loading dataset..." << endl;
    Dataset<T> train = parse_train(cfg.input_file);
    Dataset<T> test  = parse_test(cfg.query_file);

    if (train.empty() || test.empty()) die("empty dataset or query set");

    maybe_resize(train, test, cfg.dataset_count, cfg.query_count);
    cout << "Dataset loaded." << endl;

    SearchOutput gt_knn, gt_range;

    // "only brute" mode writes persistent GT and exits
    if (cfg.method == Method::Brute) {
        cout << "Performing brute-force search for ground truth..." << endl;
        ExactSearch<T> exact(train, dist);
        gt_knn = exact.search(test, cfg.N);
        if (cfg.doRange) gt_range = exact.range_search(test, cfg.R);
        print_results(gt_knn, gt_range, cfg.output_file, cfg.N, cfg.R, cfg.doRange,
                      cfg.dataset_count, cfg.query_count,
                      cfg.type == DataType::SIFT ? "sift" : "mnist");
        return;
    }

    // Ground truth for Stats
    if (cfg.doBrute) {
        cout << "Performing brute-force search for ground truth..." << endl;
        ExactSearch<T> exact(train, dist);
        gt_knn = exact.search(test, cfg.N);
        if (cfg.doRange) gt_range = exact.range_search(test, cfg.R);
    } else if (!cfg.gtFile.empty()) {
        cout << "Loading ground truth from file..." << endl;
        gt_knn = load_gt_knn_from_file(cfg.gtFile);
        if (cfg.doRange) gt_range = load_gt_range_from_file(cfg.gtFile);
    } else {
        cout << "Warning: Performing ANN without ground truth." << endl;
    }

    // Approximate search
    cout << "Starting approximate search with method=" << to_string(cfg.method) << " ..." << endl;
    SearchOutput appr_knn, appr_range;
    pick_method<T>(train, test,
                   std::string(to_string(cfg.method)),
                   cfg.k, cfg.L, cfg.kproj, cfg.M, cfg.probes,
                   cfg.kclusters, cfg.nprobe, cfg.nbits,
                   cfg.N, cfg.R, cfg.w, cfg.doRange,
                   appr_knn, appr_range,
                   cfg.type == DataType::SIFT ? "sift" :
                   cfg.type == DataType::MNIST ? "mnist" : "protein",
                   cfg.seed);

    cout << "Completed search, printing results..." << endl;
    print_results(appr_knn, appr_range, gt_knn, gt_range, cfg.output_file, cfg.N, cfg.R, cfg.doRange,
                  std::string(to_string(cfg.method)),
                  cfg.dataset_count, cfg.query_count,
                  cfg.type == DataType::SIFT ? "sift" :
                  cfg.type == DataType::MNIST ? "mnist" : "protein");
}

int main(int argc, char* argv[]) {
    Config cfg = parseArgs(argc, argv);
    switch (cfg.type) {
        case DataType::SIFT: {
            auto parse_train = [](const string& path){ return parse_SIFT(path, "train"); };
            auto parse_test  = [](const string& path){ return parse_SIFT(path, "test");  };
            run<float>(cfg, parse_train, parse_test, l2DistanceFloat<float>);
            break;
        }
        case DataType::MNIST: {
            auto parse_train = [](const string& path){ return parse_MNIST(path); };
            auto parse_test  = [](const string& path){ return parse_MNIST(path); };
            run<uint8_t>(cfg, parse_train, parse_test, l2DistanceFloat<uint8_t>);
            break;
        }
        case DataType::PROTEIN: {
            auto parse_train = [](const string& path){ return parse_protein(path); };
            auto parse_test  = [](const string& path){ return parse_protein(path);  };
            run<float>(cfg, parse_train, parse_test, l2DistanceFloat<float>);
            break;
        }
        default:
            die("unsupported data type (use -type sift|mnist|protein)");
    }
    return 0;
}
