// fibi_extract_subset — Extract the lt-bounded subset for the UNG popular graph.
// Writes only ung_subset_labels.txt + id_mapping.bin (no duplicate .fbin).
#include "fibi_subset_extract.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    fibi::SubsetExtractParams p;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--base_label_file" && i+1 < argc) p.base_label_file = argv[++i];
        else if (a == "--output_dir" && i+1 < argc) p.output_dir = argv[++i];
        else if (a == "--lt" && i+1 < argc)         p.lt = std::stoul(argv[++i]);
        else { std::cerr << "Unknown: " << a << std::endl; return 1; }
    }
    if (p.base_label_file.empty() || p.output_dir.empty() || p.lt == 0) {
        std::cerr << "Usage: fibi_extract_subset --base_label_file <p> --output_dir <p> --lt <lt>" << std::endl;
        return 1;
    }
    fibi::extract_lt_bounded_subset(p);
    return 0;
}
