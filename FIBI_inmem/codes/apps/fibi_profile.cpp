// fibi_profile — Apriori frequent label set mining (Phase 0).
// Mines ALL frequent sets ≥ lst (no `lt` filter).
#include "fibi_apriori.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    fibi::AprioriParams p;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--label_file" && i+1 < argc)        p.label_file = argv[++i];
        else if (a == "--output_dir" && i+1 < argc)   p.output_dir = argv[++i];
        else if (a == "--num_labels" && i+1 < argc)   p.num_labels = std::stoul(argv[++i]);
        else if (a == "--lst" && i+1 < argc)          p.lst = std::stoul(argv[++i]);
        else if (a == "--max_depth" && i+1 < argc)    p.max_depth = std::stoul(argv[++i]);
        else if (a == "--num_threads" && i+1 < argc)  p.num_threads = std::stoul(argv[++i]);
        else { std::cerr << "Unknown: " << a << std::endl; return 1; }
    }
    if (p.label_file.empty() || p.output_dir.empty() || p.num_labels == 0 || p.lst == 0) {
        std::cerr << "Usage: fibi_profile --label_file <p> --num_labels <N> --lst <lst> "
                  << "--output_dir <p> [--max_depth 3] [--num_threads N]" << std::endl;
        return 1;
    }
    fibi::run_apriori(p);
    return 0;
}
