// fibi_build_ung — Build a UNG graph on the lt-bounded popular-only subset.
// Uses SubsetBaseStorage so the UNG build reads vectors from the original base.fbin
// without any duplication. After build, removes vecs.bin so the search side can
// reload via the no-fbin path.
#include "fibi_subset_extract.h"
#include "fibi_subset_storage.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>
#include <chrono>

#include "uni_nav_graph.h"
#include "storage.h"
#include "distance.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    std::string base_bin_file, base_label_file, output_dir;
    std::string data_type = "float", dist_fn = "L2";
    std::string scenario = "general";
    uint32_t lt = 0;
    uint32_t num_threads = 32;
    uint32_t max_degree = 32;
    uint32_t Lbuild = 100;
    float alpha = 1.2f;
    uint32_t num_cross_edges = 6;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--base_bin_file" && i+1 < argc)        base_bin_file = argv[++i];
        else if (a == "--base_label_file" && i+1 < argc) base_label_file = argv[++i];
        else if (a == "--output_dir" && i+1 < argc)      output_dir = argv[++i];
        else if (a == "--data_type" && i+1 < argc)       data_type = argv[++i];
        else if (a == "--dist_fn" && i+1 < argc)         dist_fn = argv[++i];
        else if (a == "--scenario" && i+1 < argc)        scenario = argv[++i];
        else if (a == "--lt" && i+1 < argc)              lt = std::stoul(argv[++i]);
        else if (a == "--num_threads" && i+1 < argc)     num_threads = std::stoul(argv[++i]);
        else if (a == "--max_degree" && i+1 < argc)      max_degree = std::stoul(argv[++i]);
        else if (a == "--Lbuild" && i+1 < argc)          Lbuild = std::stoul(argv[++i]);
        else if (a == "--alpha" && i+1 < argc)           alpha = std::stof(argv[++i]);
        else if (a == "--num_cross_edges" && i+1 < argc) num_cross_edges = std::stoul(argv[++i]);
        else { std::cerr << "Unknown: " << a << std::endl; return 1; }
    }
    if (base_bin_file.empty() || base_label_file.empty() || output_dir.empty() || lt == 0) {
        std::cerr << "Usage: fibi_build_ung --base_bin_file <p> --base_label_file <p> "
                  << "--output_dir <p> --lt <lt> [--data_type float] [--dist_fn L2] "
                  << "[--max_degree 32] [--Lbuild 100] [--alpha 1.2] [--num_cross_edges 6] "
                  << "[--num_threads 32]" << std::endl;
        return 1;
    }

    fs::create_directories(output_dir);

    // ---- Step 1: extract subset (writes ung_subset_labels.txt + id_mapping.bin) ----
    fibi::SubsetExtractParams ep;
    ep.base_label_file = base_label_file;
    ep.output_dir = output_dir;
    ep.lt = lt;
    uint32_t subset_count = fibi::extract_lt_bounded_subset(ep);
    if (subset_count == 0) {
        std::cerr << "Subset is empty — nothing to build." << std::endl;
        return 1;
    }

    std::vector<fibi::NodeId> id_map = fibi::load_id_mapping(output_dir + "/id_mapping.bin");

    // ---- Step 1b: load STRIPPED labels (small labels only) from ung_subset_labels.txt ----
    std::vector<std::vector<ANNS::LabelType>> stripped(id_map.size());
    {
        std::ifstream lin(output_dir + "/ung_subset_labels.txt");
        if (!lin.is_open()) {
            std::cerr << "Cannot open ung_subset_labels.txt" << std::endl;
            return 1;
        }
        std::string line;
        uint32_t i = 0;
        while (std::getline(lin, line) && i < id_map.size()) {
            if (!line.empty()) {
                std::stringstream ss(line);
                std::string tok;
                while (std::getline(ss, tok, ','))
                    stripped[i].push_back((ANNS::LabelType)std::stoul(tok));
            }
            i++;
        }
        if (i != id_map.size()) {
            std::cerr << "Warning: stripped labels count (" << i
                      << ") != id_mapping count (" << id_map.size() << ")" << std::endl;
        }
    }
    std::cout << "Loaded " << stripped.size() << " stripped label sets" << std::endl;

    // ---- Step 2: load full base storage, materialize the subset, then drop the base ----
    auto full_storage = ANNS::create_storage(data_type);
    full_storage->load_from_file(base_bin_file, base_label_file);
    auto subset_storage = std::make_shared<fibi::SubsetBaseStorage>(
        full_storage, id_map.data(), std::move(stripped), (uint32_t)id_map.size());
    // SubsetBaseStorage owns a contiguous local copy now; we can free the full base
    // storage to keep peak RAM at ~max(|base|, |subset|) instead of |base| + |subset|.
    full_storage->clean();
    full_storage.reset();
    std::cout << "Dropped full base storage; subset has " << id_map.size()
              << " contiguous vectors" << std::endl;

    std::shared_ptr<ANNS::DistanceHandler> distance_handler =
        ANNS::get_distance_handler(data_type, dist_fn);

    // ---- Step 3: build UNG ----
    std::cout << "\nBuilding UNG (R=" << max_degree << ", L=" << Lbuild
              << ", alpha=" << alpha << ", cross=" << num_cross_edges
              << ") on " << subset_count << " nodes..." << std::endl;
    auto t0 = std::chrono::high_resolution_clock::now();

    ANNS::UniNavGraph ung;
    ung.build(subset_storage, distance_handler, scenario, "Vamana", num_threads,
              num_cross_edges, max_degree, Lbuild, alpha);

    auto sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "UNG built in " << sec << "s" << std::endl;

    // ---- Step 4: save (SubsetBaseStorage skips vecs.bin; search reloads via id_mapping) ----
    std::string ung_prefix = output_dir + "/ung/";
    fs::create_directories(ung_prefix);
    ung.save(ung_prefix);

    std::cout << "\nDone. UNG index at " << ung_prefix << std::endl;
    return 0;
}
