# FIBI test runners — output file locations

Each `run_<dataset>.sh` runs the full pipeline:

1. `ssd_profile.sh` — storage profiler (graph-vs-scan crossover → `lst`)
2. `profile.sh` — Apriori frequent label-set mining
3. `build.sh` — UNG (popular subset) + LSSG + inverted lists
4. `search.sh` — search dispatcher (currently commented out)

Below `<D>` is the dataset name (e.g. `35M-wiki`).
Below `<R>` = `<repo_root>/FIBI_inmem/_result/<D>`.

## Threading / NUMA

NVMe SSDs are on NUMA **node 1** on this machine.

| Step | Threads | NUMA |
|------|---------|------|
| ssd_profile (GT + index/PQ build)        | 64 | none |
| ssd_profile (graph + scan latency)       | 16 | bound to node 1 |
| profile.sh (Apriori)                     | 64 | none |
| build.sh (UNG + LSSG + IL)               | 64 | none |
| search.sh (commented out)                | 32 | none |

## Step 1 — `ssd_profile.sh -d <D> -bt 64 -pt 16 -numa 1`

Delegates to the SSD profiler driver, which calls `Profiler/profile.sh` in this repo.

| File | Purpose |
|------|---------|
| `/datasets/anns/<D>/profile/base_*.fbin` | Exponential slices of the base vectors |
| `/datasets/anns/<D>/profile/gt_*.ibin` | Per-slice groundtruth |
| `/datasets/anns/<D>/profile/profile_R64_L128_A1.2/index_<size>/` | Per-slice DiskANN index + PQ + memory index + search logs |
| `<repo_root>/_results/profile_storage/<D>/beam4_bf4/beam.csv` | Beam-search latency results |
| `<repo_root>/_results/profile_storage/<D>/beam4_bf4/bruteforce.csv` | Bruteforce latency results |
| `<repo_root>/_results/profile_storage/<D>/beam4_bf4/*.png` | Plots |
| `<R>/lst.txt` | The crossover `lst` value (graph vs scan) — consumed by `profile.sh` |

## Step 2 — `profile.sh -d <D> -l <num_labels> -t 64`

Runs `fibi_profile` (Apriori). Reads `lst` from `<R>/lst.txt`.

| File | Purpose |
|------|---------|
| `<R>/frequent_sets.csv` | All frequent label sets ≥ `lst` (used by classifier + label expansion) |
| `<R>/group1_summary.csv` | Per-level frequent-set stats |
| `<R>/full_il_stats.csv` | Per-label inverted-list sizes |
| `<R>/overall_stats.csv` | Mining-level totals |

## Step 3 — `build.sh -d <D> -l <num_labels> -lt <lt> -bt 64`

Runs three sub-steps; each is skipped if its primary output already exists.

### 3a. UNG on the lt-bounded subset (`fibi_build_ung`)
| File | Purpose |
|------|---------|
| `<R>/ung_subset_labels.txt` | Stripped labels (small labels only) for the UNG subset |
| `<R>/id_mapping.bin` | Subset-idx → original-idx map |
| `<R>/ung/graph`, `meta`, `trie`, `new_to_old_vec_ids`, `group_*`, `labels.txt` | UNG index |
| `<R>/ung/vecs.bin` | Removed after build (search reloads via `id_mapping.bin`) |

### 3b. Label expansion + LSSG (`fibi_expand_labels` + `build_stitched_variable_degree`)
| File | Purpose |
|------|---------|
| `<R>/expanded_labels.txt` | Original labels + synthetic remap IDs for popular multi-label sets |
| `<R>/remap_table.csv` | Multi-label set → synthetic remap ID (used by classifier) |
| `<R>/lssg/index`, `index.data`, `index_labels*`, `index_labels_to_medoids.txt` | LSSG (DiskANN variable-degree stitched) index |

### 3c. Inverted lists (`fibi_build_il`)
| File | Purpose |
|------|---------|
| `<R>/inverted_lists.bin` | Per-label inverted lists for IL scan (Group C) |

## Step 4 — `search.sh -d <D> -l <num_labels> -lt <lt> -t 32` *(commented out)*

If enabled, dispatches each query to UNG / LSSG / IL based on the classifier and writes:

| File | Purpose |
|------|---------|
| `<R>/search_use_ung1.csv` | Recall + QPS at each `L` (UNG enabled for Group A) |
| `<R>/search_use_ung0.csv` | Recall + QPS with Group A folded into LSSG (set via `-use_ung 0`) |

## Inputs (read-only)

| Path | Used by |
|------|---------|
| `/datasets/anns/<D>/base.fbin` | All build/search steps |
| `/datasets/anns/<D>/query.fbin` | search.sh + ssd_profile |
| `/datasets/anns/_filter/<D>/zipf_<L>_base.txt` | profile.sh + build.sh + search.sh |
| `/datasets/anns/_filter/<D>/zipf_<L>_containment_query.txt` | search.sh |
| `/datasets/anns/_filter/<D>/zipf_<L>_containment_gt.bin` | search.sh |
