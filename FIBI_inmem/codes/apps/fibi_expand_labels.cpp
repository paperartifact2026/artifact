// fibi_expand_labels — Expand base labels with synthetic IDs from the frequent_sets.csv.
// Output feeds into the LSSG (variable-degree stitched Vamana) build.
#include "fibi_label_expand.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    fibi::LabelExpandParams p;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--base_label_file" && i+1 < argc)     p.base_label_file = argv[++i];
        else if (a == "--frequent_sets_csv" && i+1 < argc) p.frequent_sets_csv = argv[++i];
        else if (a == "--output_label_file" && i+1 < argc) p.output_label_file = argv[++i];
        else if (a == "--output_remap_csv" && i+1 < argc)  p.output_remap_csv = argv[++i];
        else if (a == "--num_labels" && i+1 < argc)        p.num_labels = std::stoul(argv[++i]);
        else if (a == "--max_depth" && i+1 < argc)         p.max_depth = std::stoul(argv[++i]);
        else if (a == "--num_threads" && i+1 < argc)       p.num_threads = std::stoul(argv[++i]);
        else { std::cerr << "Unknown: " << a << std::endl; return 1; }
    }
    if (p.base_label_file.empty() || p.frequent_sets_csv.empty() ||
        p.output_label_file.empty() || p.output_remap_csv.empty() || p.num_labels == 0) {
        std::cerr << "Usage: fibi_expand_labels --base_label_file <p> --frequent_sets_csv <p> "
                  << "--output_label_file <p> --output_remap_csv <p> --num_labels <N> "
                  << "[--max_depth 3] [--num_threads N]" << std::endl;
        return 1;
    }
    fibi::run_label_expand(p);
    return 0;
}
