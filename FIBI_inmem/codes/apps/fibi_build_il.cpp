// fibi_build_il — Build per-label inverted lists for Group C scan.
#include "fibi_il_scan.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string base_label_file, output_path;
    fibi::LabelId max_label = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--base_label_file" && i+1 < argc) base_label_file = argv[++i];
        else if (a == "--output_path" && i+1 < argc) output_path = argv[++i];
        else if (a == "--max_label" && i+1 < argc)   max_label = std::stoul(argv[++i]);
        else { std::cerr << "Unknown: " << a << std::endl; return 1; }
    }
    if (base_label_file.empty() || output_path.empty() || max_label == 0) {
        std::cerr << "Usage: fibi_build_il --base_label_file <p> --max_label <N> --output_path <p>" << std::endl;
        return 1;
    }
    fibi::build_inverted_lists(base_label_file, max_label, output_path);
    return 0;
}
