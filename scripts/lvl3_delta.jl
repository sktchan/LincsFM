# lvl3 delta scores from saved predictions: Pearson across genes per test condition of (prediction - control) vs (truth - control), control = plate DMSO / target centroid / target + plate baseline, with replicate ceiling and paired cluster bootstrap -> results/lvl3/<index>/delta_*.tsv
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, Random, JLD2, DelimitedFiles, Printf
const M = LincsFM

cfg = M.cli_config(ARGS)
B = Int(get(cfg, "boot", 1000))   # bootstrap draws
TOP = 20                          # genes of the dmso_top20 score
MIN_TEST = 20                     # test conditions a target needs to be scored
lincs = M.load_data(cfg["data_path"])
task = M.lvl3_task(lincs, cfg["lvl3_path"])
num_genes = size(task.Y, 1)
out_dir = joinpath(cfg["results_dir"], "lvl3", task.name)
mkpath(out_dir)
cluster = jldopen(file -> Int.(file["drug_cluster"]), cfg["lvl3_path"], "r")
ft_rows, ft_header = readdlm(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), '\t', String; header=true)
col = Dict(label => i for (i, label) in enumerate(vec(ft_header)))
finals = Dict{Tuple{String,String},String}()   # (run name, split) -> run dir, last row wins
for i in 1:size(ft_rows, 1)
    if startswith(ft_rows[i, col["name"]], "final_") && ft_rows[i, col["task"]] == task.name
        finals[(ft_rows[i, col["name"]], ft_rows[i, col["split"]])] = ft_rows[i, col["dir"]]
    end
end

# plate DMSO mean per (target cell line, detection plate) of every target well
sample_col = Dict(s => i for (i, s) in enumerate(lincs.meta.sample_id))
well_plate = [lincs.meta.det_plate[sample_col[s]] for s in task.well_sample]
well_cell = task.targets[task.cond_target[task.well_cond]]
needed = Set(zip(well_cell, well_plate))
dmso = Dict{Tuple{String,String},Vector{Float64}}()
dmso_n = Dict{Tuple{String,String},Int}()
for j in findall((lincs.meta.pert_type .== "ctl_vehicle") .& (lincs.meta.pert_id .== "DMSO"))
    k = (lincs.meta.cell_iname[j], lincs.meta.det_plate[j])
    k in needed || continue
    if !haskey(dmso, k)
        dmso[k] = zeros(num_genes)
        dmso_n[k] = 0
    end
    dmso[k] .+= lincs.X[:, j]
    dmso_n[k] += 1
end
for k in keys(dmso)
    dmso[k] ./= dmso_n[k]
end
missing_pairs = setdiff(needed, keys(dmso))
isempty(missing_pairs) || error("no DMSO wells for $(length(missing_pairs)) (cell, plate) pairs, e.g. $(first(missing_pairs))")
@printf("DMSO: %d (cell line, plate) pairs, median %d wells\n", length(dmso), median(collect(values(dmso_n))))
ctrl_wells(wells) = reduce(+, dmso[(well_cell[w], well_plate[w])] for w in wells) ./ length(wells)   # control of a set of wells, weighted by wells
# Pearson per column (condition) of A and C
col_cor(A, C) = vec(sum((A .- mean(A; dims=1)) .* (C .- mean(C; dims=1)); dims=1) ./
                    sqrt.(sum(abs2, A .- mean(A; dims=1); dims=1) .* sum(abs2, C .- mean(C; dims=1); dims=1)))
# Pearson on the TOP genes with the largest true |delta| per condition
function top_cor(DY, DP)
    [(g = partialsortperm(abs.(DY[:, j]), 1:TOP; rev=true); cor(DY[g, j], DP[g, j])) for j in axes(DY, 2)]
end
# control: plate DMSO, plate DMSO on top-20 genes, target centroid of training conditions (Systema), target + plate baseline (ids)
CONTROL_NAMES = ["dmso", "dmso_top20", "centroid", "target_plate"]

rows = Any[["model"; "split"; CONTROL_NAMES; "ceiling_dmso"; "ceiling_centroid"; "n_conditions"]]
split_results = Dict{String,Any}()   # per split: per-condition scores of every model, for the bootstrap
for s in eachindex(task.seeds)
    linear_fit = M.lvl3_linear_baselines(task, s)
    conds = linear_fit.test
    seed = task.seeds[s]
    splits = M.lvl3_split(task, s)
    cond_targets = task.cond_target[conds]
    # baselines refit with the rank-feature reference
    rank_fit = M.lvl3_linear_baselines(M.with_reference(task, M.rank_features(M.gene_ranks(task.R, lincs.medians), task.R)), s)
    preds = Pair{String,Matrix{Float64}}["ids" => linear_fit.base, "ridge_lvl3" => linear_fit.pred["ridge"],
                                         "ridge_rank_lvl3" => rank_fit.pred["ridge"], "linear_lvl3" => linear_fit.pred["linear"]]
    for ((name, run_split), dir) in sort(collect(finals); by = first)
        run_split == seed || continue
        file = jldopen(joinpath(dir, "preds.jld2"))
        file["test_conditions"] == conds || error("$name: test conditions differ")
        push!(preds, name => Float64.(file["preds_best"]))
        close(file)
    end
    # controls per test condition: plate DMSO of its wells (C), mean of its target's training conditions (C_centroid)
    Y = Float64.(M.lvl3_truth(task, conds))
    C = reduce(hcat, [ctrl_wells(M.cond_wells(task, c)) for c in conds])
    train_conds = unique(task.well_cond[splits.train])
    Y_train = M.lvl3_truth(task, train_conds)
    centroid = Dict(k => vec(mean(Float64.(Y_train[:, task.cond_target[train_conds] .== k]); dims=2)) for k in unique(cond_targets))
    C_centroid = reduce(hcat, [centroid[k] for k in cond_targets])
    controls = ["dmso" => C, "dmso_top20" => C, "centroid" => C_centroid, "target_plate" => linear_fit.base]
    # replicate ceiling per condition: halves by alternating RNA plates, each against its own wells' control, Spearman-Brown
    ceiling = Dict(v => fill(NaN, length(conds)) for v in ("dmso", "centroid"))
    for (j, c) in enumerate(conds)
        wells = collect(M.cond_wells(task, c))
        rna_plates = sort(unique(task.well_rna[wells]))
        length(rna_plates) < 2 && continue
        side = [(findfirst(==(task.well_rna[w]), rna_plates) - 1) % 2 for w in wells]
        A = wells[side .== 0]   # wells of half A and half B
        Bw = wells[side .== 1]
        ya = vec(mean(Float64.(task.Y[:, A]); dims=2))
        yb = vec(mean(Float64.(task.Y[:, Bw]); dims=2))
        for (v, ca, cb) in (("dmso", ctrl_wells(A), ctrl_wells(Bw)), ("centroid", C_centroid[:, j], C_centroid[:, j]))
            r = cor(ya .- ca, yb .- cb)
            ceiling[v][j] = sqrt(max(2r / (1 + r), 0.0))
        end
    end
    kept_targets = [k for k in unique(cond_targets) if count(==(k), cond_targets) >= MIN_TEST]
    target_avg(v) = mean(mean(filter(!isnan, v[cond_targets .== k])) for k in kept_targets)   # mean over conditions per target, then over targets
    model_scores = Dict{String,Dict{String,Vector{Float64}}}()
    for (name, pred) in preds
        model_scores[name] = Dict(v => (v == "dmso_top20" ? top_cor(Y .- ctrl, pred .- ctrl) : col_cor(Y .- ctrl, pred .- ctrl))
                                  for (v, ctrl) in controls)
        push!(rows, Any[name; seed; [target_avg(model_scores[name][v]) for v in CONTROL_NAMES];
                        target_avg(ceiling["dmso"]); target_avg(ceiling["centroid"]); length(conds)])
    end
    split_results[seed] = (scores = model_scores, ceiling = ceiling, target = cond_targets, cluster = cluster[task.cond_drug[conds]],
                           keep_t = kept_targets)
    println("split $seed: $(length(preds)) models, $(length(conds)) conditions")
    flush(stdout)
end
writedlm(joinpath(out_dir, "delta_scores.tsv"), permutedims(reduce(hcat, rows)), '\t')
# mean over splits per model
models = unique(r[1] for r in rows[2:end])
n_cols = length(rows[1]) - 3   # score and ceiling columns
table = Any[["model"; "n_splits"; rows[1][3:end-1]]]
for m in models
    rs = [r for r in rows[2:end] if r[1] == m]
    push!(table, Any[m; length(rs); [round(mean(Float64(r[2+j]) for r in rs); digits=4) for j in 1:n_cols]])
end
writedlm(joinpath(out_dir, "delta_table.tsv"), permutedims(reduce(hcat, table)), '\t')
foreach(r -> println(join(r, '\t')), table)

# paired bootstrap over test drug clusters (cluster multiplicities as condition weights)
# short model name => run name
run_of = Dict("emlp_scale" => "final_emlp_scale_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k",
              "emlp_scale_pm" => "final_emlp_scale_pm_lvl3_NPC_80k", "rmlp_pm" => "final_rmlp_pm_lvl3_NPC_80k",
              "ridge" => "ridge_lvl3", "ridge_rank" => "ridge_rank_lvl3",
              "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
              [o * "_" * e => "final_pretrained_$(o)_$(e)_lvl3_NPC" for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]...,
              "mlm_rtf_toknorm" => "final_pretrained_mlm_rtf_toknorm_lvl3_NPC")
contrasts = [("rmlp", "emlp_scale"), ("ridge_rank", "ridge"), ("emlp_scale", "ridge"), ("rmlp", "ridge"),
             ("rmlp_pm", "emlp_scale_pm"), ("scratch_rtf", "scratch_etf"),
             ("scratch_etf", "emlp_scale_pm"), ("scratch_rtf", "rmlp_pm"), ("mlm_etf", "emlp_scale_pm"), ("mlm_rtf", "rmlp_pm"),
             [("$(o)_$e", "scratch_$e") for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]..., ("mlm_rtf_toknorm", "mlm_rtf")]
boot_rows = Any[["split", "metric", "a", "b", "a_score", "b_score", "diff", "lo95", "hi95", "B"]]
for (split_idx, seed) in enumerate(task.seeds)
    res = split_results[seed]
    cluster_ids = sort(unique(res.cluster))
    cluster_pos = Dict(c => j for (j, c) in enumerate(cluster_ids))
    n_clusters = length(cluster_ids)
    cond_cluster = [cluster_pos[c] for c in res.cluster]
    # as target_avg with condition weights w
    weighted_avg(v, w) = mean(begin
                                  m = (res.target .== k) .& .!isnan.(v) .& (w .> 0)
                                  sum(v[m] .* w[m]) / sum(w[m])
                              end
                              for k in res.keep_t)
    rng = MersenneTwister(2026 + split_idx)
    # condition weights of each draw: multiplicity of its cluster among n_clusters clusters drawn with replacement
    draws = [begin
                 m = zeros(n_clusters)
                 for j in rand(rng, 1:n_clusters, n_clusters)
                     m[j] += 1
                 end
                 m[cond_cluster]
             end
             for _ in 1:B]
    for (a, bb) in contrasts, v in CONTROL_NAMES
        haskey(res.scores, run_of[a]) && haskey(res.scores, run_of[bb]) || continue
        scores_a = res.scores[run_of[a]][v]
        scores_b = res.scores[run_of[bb]][v]
        o = ones(length(scores_a))   # unit weights: the observed score
        boot_diffs = [weighted_avg(scores_a, w) - weighted_avg(scores_b, w) for w in draws]
        push!(boot_rows, Any[seed, v, a, bb, weighted_avg(scores_a, o), weighted_avg(scores_b, o),
                             weighted_avg(scores_a, o) - weighted_avg(scores_b, o),
                             quantile(boot_diffs, 0.025), quantile(boot_diffs, 0.975), B])
    end
end
writedlm(joinpath(out_dir, "delta_bootstrap.tsv"), permutedims(reduce(hcat, boot_rows)), '\t')
@printf("\n%-30s %-13s %9s   splits CI above / below 0\n", "contrast (a - b)", "control", "mean diff")
for (a, bb) in contrasts, v in CONTROL_NAMES
    rs = [r for r in boot_rows[2:end] if r[2] == v && r[3] == a && r[4] == bb]
    isempty(rs) && continue
    @printf("%-30s %-13s %+9.4f   %d / %d\n", a * " - " * bb, v, mean(r[7] for r in rs), count(r -> r[8] > 0, rs), count(r -> r[9] < 0, rs))
end
