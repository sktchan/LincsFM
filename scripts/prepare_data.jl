# builds data/lincs.jld2 from the LINCS 2020 release files

using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsProject, DataFrames, JLD2, Random, Statistics, LincsFM

const LINCS_DATA = "/home/golem/scratch/chans/lincs/data"
opts = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in ARGS))
raw_dir = get(opts, "raw_dir", joinpath(LINCS_DATA, "lincs_loading_files"))
cache = get(opts, "cache", joinpath(LINCS_DATA, "lincs_data.jld2"))
out_path = get(opts, "out", joinpath(dirname(@__DIR__), "data", "lincs.jld2"))
const GCTX = "level3_beta_all_n3026460x12328.gctx"

const FILTER = Dict(:qc_pass => [Symbol("1")], :pert_type => [:ctl_untrt, :ctl_vehicle, :trt_cp])
const BAD_PLATES = ["REP.A010_JURKAT_24H_X3_B32"]
const SPLIT_SEED = 42

# seeded 80/10/10 split, same as the old tvsplit
function sample_split(N::Int, seed::Int)
    idx = shuffle(Xoshiro(seed), 1:N)
    n_test = floor(Int, N * 0.1)
    n_val = floor(Int, N * 0.1)
    val_end = N - n_test
    train_end = val_end - n_val
    return (train = idx[1:train_end], val = idx[train_end+1:val_end], test = idx[val_end+1:end])
end

t_start = time()
for file in (GCTX, "geneinfo_beta.txt", "instinfo_beta.txt", "compoundinfo_beta.txt")
    isfile(joinpath(raw_dir, file)) || isfile(cache) || error("missing $(joinpath(raw_dir, file)) (see the wget lines at the top)")
end
println("raw_dir $raw_dir | cache $cache | out $out_path | $(Threads.nthreads()) threads")
lincs = LincsProject.Lincs(joinpath(raw_dir, ""), GCTX, cache)
println("all profiles: $(size(lincs.expr, 1)) genes x $(size(lincs.expr, 2)) samples ($(round(time() - t_start, digits=1)) s)")

keep = LincsProject.create_filter(lincs, FILTER)
inst = lincs.inst[keep, :]
X = lincs.expr[:, keep]
str(v) = String.(string.(v))
genes = (symbol = str(lincs.gene.gene_symbol), id = str(lincs.gene.gene_id))
lincs = nothing
GC.gc()
num_genes, N = size(X)
println("filtered (qc_pass 1, ctl_untrt / ctl_vehicle / trt_cp): $num_genes x $N")

meta = (cell = str(inst.cell_mfc_name),
        cell_iname = str(inst.cell_iname),
        pert_id = str(inst.pert_id),
        pert_type = str(inst.pert_type),
        pert_dose = str(inst.pert_dose),
        pert_time = str(inst.pert_time),
        det_plate = str(inst.det_plate),
        sample_id = str(inst.sample_id))
all(meta.cell_iname .!= "") && all(meta.det_plate .!= "") || error("empty metadata")

splits = sample_split(N, SPLIT_SEED)
println("split sizes ", length.((splits.train, splits.val, splits.test)), " (seed $SPLIT_SEED)")

bad_plates = BAD_PLATES
println("bad plate samples: ", count(in(Set(bad_plates)), meta.det_plate))

# per-gene stats on the pretrain train split (bad plates dropped): RTF medians, ETF mean / sd
bad_set = Set(bad_plates)
stats = LincsFM.gene_stats(X, [i for i in splits.train if !(meta.det_plate[i] in bad_set)])
medians, gene_mean, gene_sd = stats.medians, stats.mean, stats.sd
println("train medians: range $(extrema(medians)), $(count(==(1f0), medians)) genes at 1")

mkpath(dirname(out_path))
jldsave(out_path; X, meta, genes, medians, gene_mean, gene_sd, split=splits, bad_plates, source=raw_dir)
println("wrote $out_path ($(round(filesize(out_path) / 2^30, digits=2)) GiB) in $(round(time() - t_start, digits=1)) s")
