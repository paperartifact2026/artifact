// fibi_build_lssg_ssd — convert the prebuilt stitched LSSG into the SSD
// per-(node, subset) slice format.
//
// Reads the stitched index binary (lssg/index) produced by DiskANN's
// build_stitched_variable_degree, the per-node label assignments
// (expanded_labels.txt), and the per-label medoids file
// (index_labels_to_medoids.txt).
//
// For each node X and each label L that X carries, it filters X's stitched
// neighbors to those that also carry L, takes up to SLICE_EDGES (16), and
// writes the slice. Because the stitched build used --no_cap (no edge
// pruning), the original per-label Vamana edges are all present, so
// filtering by shared label recovers exact per-label provenance.
//
// Outputs (in --output_dir):
//   meta.txt        # human-readable num_nodes, slice_edges, dim, medoid
//   node_base.bin   # uint64_t[num_nodes]
//   subset_ids.bin  # [uint64_t[num_nodes+1] offsets header][uint32_t flat ids]
//   slices.bin      # 16-edge slices, packed by node, then by sorted subset_id
//   medoids.txt     # per-label medoid (label_id, node_id per line)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include "fibi_lssg_ssd.h"   // for SLICE_EDGES, SLICE_BYTES

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string lssg_index;     // lssg/index binary
    std::string label_file;     // expanded_labels.txt
    std::string medoids_file;   // index_labels_to_medoids.txt
    std::string output_dir;
    uint32_t    out_degree  = fibi::SLICE_EDGES_MAX;  // default 16
    uint32_t    num_threads = 0;
};

void parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if      (s == "--lssg_index"  && i+1 < argc) a.lssg_index  = argv[++i];
        else if (s == "--label_file"  && i+1 < argc) a.label_file  = argv[++i];
        else if (s == "--medoids_file"&& i+1 < argc) a.medoids_file= argv[++i];
        else if (s == "--output_dir"  && i+1 < argc) a.output_dir  = argv[++i];
        else if (s == "--out_degree"  && i+1 < argc) a.out_degree  = (uint32_t)std::stoul(argv[++i]);
        else if (s == "-T"            && i+1 < argc) a.num_threads = (uint32_t)std::stoul(argv[++i]);
        else { std::cerr << "fibi_build_lssg_ssd: unknown arg " << s << std::endl; std::exit(1); }
    }
    if (a.lssg_index.empty() || a.label_file.empty() || a.output_dir.empty()) {
        std::cerr << "Usage: fibi_build_lssg_ssd --lssg_index <path> --label_file <path> "
                  << "[--medoids_file <path>] --output_dir <dir> [--out_degree 16] [-T threads]" << std::endl;
        std::exit(1);
    }
    if (a.out_degree == 0 || a.out_degree > fibi::SLICE_EDGES_MAX) {
        std::cerr << "--out_degree must be in [1, " << fibi::SLICE_EDGES_MAX << "]" << std::endl;
        std::exit(1);
    }
}

// Per-node slice record. nbrs has up to SLICE_EDGES_MAX entries;
// only the first `out_degree` are written to disk.
struct Slice {
    uint32_t subset_id;
    uint32_t nbrs[fibi::SLICE_EDGES_MAX];
};

}  // namespace

int main(int argc, char** argv) {
    Args args;
    parse_args(argc, argv, args);
    if (args.num_threads > 0) omp_set_num_threads((int)args.num_threads);
    fs::create_directories(args.output_dir);

    auto t_start = std::chrono::high_resolution_clock::now();

    // ---- Step 1: read stitched index binary ----
    // Format: [8B file_size][4B max_degree][4B entry_point][8B frozen_count]
    // then per-node: [4B degree][degree × 4B neighbor_ids]
    std::cout << "[1] Reading stitched index: " << args.lssg_index << std::endl;
    uint32_t num_points = 0, max_degree = 0, global_entry = 0;
    std::vector<std::vector<uint32_t>> adj;
    {
        std::ifstream f(args.lssg_index, std::ios::binary);
        if (!f.is_open()) {
            std::cerr << "Cannot open " << args.lssg_index << std::endl;
            return 1;
        }
        uint64_t file_size = 0;
        uint64_t frozen = 0;
        f.read(reinterpret_cast<char*>(&file_size), 8);
        f.read(reinterpret_cast<char*>(&max_degree), 4);
        f.read(reinterpret_cast<char*>(&global_entry), 4);
        f.read(reinterpret_cast<char*>(&frozen), 8);

        // Compute num_points by scanning the file (file_size = total bytes
        // written AFTER the 24-byte header in DiskANN's format).
        // Each node: 4 + degree*4 bytes. We read all nodes sequentially.
        // DiskANN writes file_size = sum of (4 + degree*4) across all nodes.
        // We read until we've consumed file_size bytes.
        uint64_t bytes_read = 0;
        std::vector<uint32_t> read_buf(max_degree);
        while (bytes_read < file_size) {
            uint32_t deg = 0;
            f.read(reinterpret_cast<char*>(&deg), 4);
            if (!f) break;
            bytes_read += 4;
            if (deg > max_degree) deg = max_degree;  // safety
            f.read(reinterpret_cast<char*>(read_buf.data()), (std::streamsize)deg * 4);
            bytes_read += (uint64_t)deg * 4;
            adj.emplace_back(read_buf.begin(), read_buf.begin() + deg);
        }
        num_points = (uint32_t)adj.size();
    }
    std::cout << "    " << num_points << " nodes, max_degree=" << max_degree
              << ", entry_point=" << global_entry << std::endl;

    // ---- Step 2: parse per-node labels ----
    std::cout << "[2] Parsing labels: " << args.label_file << std::endl;
    // node_labels[X] = sorted vector of label IDs for node X.
    std::vector<std::vector<uint32_t>> node_labels(num_points);
    {
        std::ifstream fin(args.label_file);
        if (!fin.is_open()) {
            std::cerr << "Cannot open " << args.label_file << std::endl;
            return 1;
        }
        std::string line;
        uint32_t pid = 0;
        while (std::getline(fin, line) && pid < num_points) {
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok.empty()) continue;
                node_labels[pid].push_back((uint32_t)std::stoul(tok));
            }
            std::sort(node_labels[pid].begin(), node_labels[pid].end());
            pid++;
        }
    }
    // Build per-node label set (for fast O(1) lookup during neighbor filtering).
    // Use sorted vectors + binary_search.
    auto has_label = [&](uint32_t node, uint32_t label) -> bool {
        const auto& v = node_labels[node];
        return std::binary_search(v.begin(), v.end(), label);
    };

    uint64_t total_label_assignments = 0;
    for (auto& v : node_labels) total_label_assignments += v.size();
    std::cout << "    total label assignments: " << total_label_assignments << std::endl;

    // ---- Step 3: extract per-(node, label) slices ----
    const uint32_t od = args.out_degree;
    std::cout << "[3] Extracting per-(node, label) slices (out_degree=" << od << ")..." << std::endl;
    std::vector<std::vector<Slice>> node_slices(num_points);

    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t X = 0; X < (int64_t)num_points; X++) {
        const auto& labels = node_labels[X];
        const auto& neighbors = adj[X];
        if (labels.empty()) continue;

        auto& slices = node_slices[X];
        slices.reserve(labels.size());

        for (uint32_t L : labels) {
            Slice s;
            s.subset_id = L;
            uint32_t cnt = 0;
            for (uint32_t nbr : neighbors) {
                if (cnt >= od) break;
                if (nbr < num_points && has_label(nbr, L)) {
                    s.nbrs[cnt++] = nbr;
                }
            }
            // Pad remaining slots (up to out_degree) with self-edges.
            for (uint32_t i = cnt; i < od; i++)
                s.nbrs[i] = (uint32_t)X;
            slices.push_back(s);
        }
        // Sort by subset_id (labels were already sorted, so this is a no-op,
        // but we sort for safety).
        std::sort(slices.begin(), slices.end(),
                  [](const Slice& a, const Slice& b) { return a.subset_id < b.subset_id; });
    }

    uint64_t total_assignments = 0;
    for (auto& v : node_slices) total_assignments += v.size();
    std::cout << "    total slices: " << total_assignments << std::endl;
    std::cout << "    avg subsets/node: "
              << (double)total_assignments / (double)num_points << std::endl;

    // ---- Step 4: write output files ----
    std::cout << "[4] Writing output files to " << args.output_dir << std::endl;

    fs::path nb_path = fs::path(args.output_dir) / "node_base.bin";
    fs::path si_path = fs::path(args.output_dir) / "subset_ids.bin";
    fs::path sl_path = fs::path(args.output_dir) / "slices.bin";
    fs::path mt_path = fs::path(args.output_dir) / "meta.txt";
    fs::path md_path = fs::path(args.output_dir) / "medoids.txt";

    // node_base.bin + slices.bin
    const size_t slice_bytes = (size_t)od * sizeof(uint32_t);
    {
        std::ofstream nb_out(nb_path, std::ios::binary);
        std::ofstream sl_out(sl_path, std::ios::binary);
        uint64_t cur_off = 0;
        for (uint32_t X = 0; X < num_points; X++) {
            nb_out.write(reinterpret_cast<const char*>(&cur_off), sizeof(uint64_t));
            const auto& v = node_slices[X];
            for (const auto& s : v) {
                sl_out.write(reinterpret_cast<const char*>(s.nbrs), (std::streamsize)slice_bytes);
            }
            cur_off += (uint64_t)v.size() * slice_bytes;
        }
    }

    // subset_ids.bin = [offsets header (num_points+1 uint64)][flat u32 ids]
    {
        std::vector<uint64_t> subset_offsets(num_points + 1, 0);
        for (uint32_t X = 0; X < num_points; X++) {
            subset_offsets[X + 1] = subset_offsets[X] + (uint64_t)node_slices[X].size();
        }
        std::ofstream si_out(si_path, std::ios::binary);
        si_out.write(reinterpret_cast<const char*>(subset_offsets.data()),
                     (std::streamsize)subset_offsets.size() * sizeof(uint64_t));
        for (uint32_t X = 0; X < num_points; X++) {
            for (const auto& s : node_slices[X]) {
                si_out.write(reinterpret_cast<const char*>(&s.subset_id), sizeof(uint32_t));
            }
        }
    }

    // medoids.txt — copy from input or write from scratch.
    if (!args.medoids_file.empty() && fs::exists(args.medoids_file)) {
        fs::copy_file(args.medoids_file, md_path, fs::copy_options::overwrite_existing);
        std::cout << "    copied medoids from " << args.medoids_file << std::endl;
    } else {
        std::cout << "    WARNING: no medoids file provided; medoids.txt not written" << std::endl;
    }

    // meta.txt
    {
        // Global medoid: the entry_point from the stitched index header.
        std::ofstream mt(mt_path);
        mt << "num_nodes="          << num_points           << "\n";
        mt << "slice_edges="        << od                    << "\n";
        mt << "medoid="             << global_entry          << "\n";
        mt << "dim=0\n";  // dim not needed for SSD conversion; search loads it from PQ
        mt << "total_assignments="  << total_assignments     << "\n";
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double secs = std::chrono::duration<double>(t_end - t_start).count();

    std::cout << "[done] LSSG SSD index written to " << args.output_dir
              << " in " << secs << "s" << std::endl;
    std::cout << "  slices.bin     : " << total_assignments * slice_bytes << " B" << std::endl;
    std::cout << "  node_base.bin  : " << num_points * sizeof(uint64_t) << " B" << std::endl;
    std::cout << "  subset_ids.bin : "
              << (num_points + 1) * sizeof(uint64_t) + total_assignments * sizeof(uint32_t)
              << " B" << std::endl;

    return 0;
}
