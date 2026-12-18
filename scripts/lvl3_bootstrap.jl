# lvl3 paired bootstrap over test drug clusters: 95% CIs of score differences between models (raw r, plate-adjusted r, RMSE) per split -> results/lvl3/<index>/bootstrap.tsv
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, LinearAlgebra, Random, JLD2, DelimitedFiles, Printf
const M = LincsFM
BLAS.set_num_threads(1)

cfg = M.cli_config(ARGS)
B = Int(get(cfg, "boot", 1000))   # bootstrap draws
lincs = M.load_data(cfg["data_path"])
task = M.lvl3_task(lincs, cfg["lvl3_path"])
out_dir = joinpath(cfg["results_dir"], "lvl3", task.name)
mkpath(out_dir)
cluster = jldopen(file -> Int.(file["drug_cluster"]), cfg["lvl3_path"], "r")
ft_rows, ft_header = readdlm(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), '\t', String; header=true)
col = Dict(label => i for (i, label) in enumerate(vec(ft_header)))
# dir of the last finetune_lvl3.tsv row of a run on one split
rundir(name, seed) = ft_rows[findlast(i -> ft_rows[i, col["name"]] == name && ft_rows[i, col["split"]] == seed &&
                                               ft_rows[i, col["task"]] == task.name, 1:size(ft_rows, 1)), col["dir"]]
# short model name => final run name
runs = ["emlp" => "final_emlp_z_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k",
        "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
        "mlm_etf" => "final_pretrained_mlm_etf_lvl3_NPC", "mlm_rtf" => "final_pretrained_mlm_rtf_lvl3_NPC",
        "erecon_etf" => "final_pretrained_erecon_etf_lvl3_NPC",
        "emlp_scale" => "final_emlp_scale_lvl3_NPC_80k", "emlp_scale_pm" => "final_emlp_scale_pm_lvl3_NPC_80k",
        "rmlp_pm" => "final_rmlp_pm_lvl3_NPC_80k"]
contrasts = [("rmlp", "ridge"), ("emlp", "ridge"), ("mlm_etf", "ridge"), ("erecon_etf", "ridge"), ("mlm_rtf", "ridge"), ("rmlp", "emlp"),
             ("mlm_etf", "scratch_etf"), ("mlm_rtf", "scratch_rtf"),
             ("emlp_scale", "ridge"), ("rmlp", "emlp_scale"), ("rmlp_pm", "emlp_scale_pm"), ("emlp_scale", "emlp")]   # input-scaled / parameter-matched MLPs (Dec 9)
metrics = ["raw_r", "plate_r", "rmse"]
# Pearson per row (gene) of two matrices whose rows are already centred: sum(a c) / sqrt(sum(a^2) sum(c^2))
row_cor(A, C) = vec(sum(A .* C; dims=2) ./ sqrt.(sum(abs2, A; dims=2) .* sum(abs2, C; dims=2)))
# scores of every model for condition weights w (cluster multiplicities): S[model] = [raw r, plate r, rmse], each averaged over
# targets; raw_targets = condition positions per target, plate_targets = (positions, plate design X) per target
function scores(Y, preds, w, raw_targets, plate_targets)
    S = Dict(m => zeros(3) for m in keys(preds))
    for loc in raw_targets
        idx = loc[w[loc] .> 0]
        w_kept = w[idx]
        sqrt_w = sqrt.(w_kept)'
        # weighted centring over conditions, columns scaled by sqrt(w)
        Y_c = (Y[:, idx] .- Y[:, idx] * w_kept ./ sum(w_kept)) .* sqrt_w
        for (m, pred) in preds
            S[m][1] += M.nanmedian(row_cor(Y_c, (pred[:, idx] .- pred[:, idx] * w_kept ./ sum(w_kept)) .* sqrt_w)) / length(raw_targets)
            S[m][3] += sqrt(sum(vec(mean(abs2, Y[:, idx] .- pred[:, idx]; dims=1)) .* w_kept) / sum(w_kept)) / length(raw_targets)
        end
    end
    for (loc, X) in plate_targets
        keep = w[loc] .> 0
        idx = loc[keep]
        sqrt_w = sqrt.(w[idx])
        X_w = X[keep, :] .* sqrt_w
        Q = I - X_w * pinv(X_w)   # weighted residual projection: removes the plate design
        Y_r = (Y[:, idx] .* sqrt_w') * Q
        for (m, pred) in preds
            S[m][2] += M.nanmedian(row_cor(Y_r, (pred[:, idx] .* sqrt_w') * Q)) / length(plate_targets)
        end
    end
    return S
end
rows = Any[["split", "metric", "a", "b", "a_score", "b_score", "diff", "lo95", "hi95", "B"]]
for split_idx in eachindex(task.seeds)
    linear_fit = M.lvl3_linear_baselines(task, split_idx)
    conds = linear_fit.test
    seed = task.seeds[split_idx]
    Y = Float64.(M.lvl3_truth(task, conds))
    cond_targets = task.cond_target[conds]
    preds = Dict{String,Matrix{Float64}}("ridge" => linear_fit.pred["ridge"])
    for (label, r) in runs
        file = jldopen(joinpath(rundir(r, seed), "preds.jld2"))
        file["test_conditions"] == conds || error("$r: test conditions differ")
        preds[label] = Float64.(file["preds_best"])
        close(file)
    end
    # targets as scored by score_lvl3 (>= 20 conditions) and score_lvl3_plate (conditions on >= 2 RNA plates)
    raw_targets = [findall(==(k), cond_targets) for k in unique(cond_targets) if count(==(k), cond_targets) >= 20]
    n_rna = [length(unique(task.well_rna[M.cond_wells(task, c)])) for c in conds]
    plate_targets = [begin
                         loc = findall((cond_targets .== findfirst(==(x["target"]), task.targets)) .& (n_rna .>= 2))
                         (loc, M.plate_design(task, conds[loc]))
                     end
                     for x in M.score_lvl3_plate(task, conds, preds["ridge"])]
    cond_cluster = cluster[task.cond_drug[conds]]
    cluster_ids = sort(unique(cond_cluster))
    cluster_pos = Dict(c => j for (j, c) in enumerate(cluster_ids))
    n_clusters = length(cluster_ids)
    full_scores = scores(Y, preds, ones(length(conds)), raw_targets, plate_targets)
    rng = MersenneTwister(2026 + split_idx)
    draws = [rand(rng, 1:n_clusters, n_clusters) for _ in 1:B]
    diffs = Dict(c => zeros(3, B) for c in contrasts)   # per contrast: metric x draw
    Threads.@threads for i in 1:B
        m = zeros(n_clusters)   # multiplicity of each cluster in draw i
        for j in draws[i]
            m[j] += 1
        end
        S = scores(Y, preds, [m[cluster_pos[c]] for c in cond_cluster], raw_targets, plate_targets)
        for c in contrasts
            diffs[c][:, i] = S[c[1]] .- S[c[2]]
        end
    end
    for c in contrasts, (k, metric) in enumerate(metrics)
        boot_diffs = filter(!isnan, diffs[c][k, :])
        push!(rows, Any[seed, metric, c[1], c[2], full_scores[c[1]][k], full_scores[c[2]][k], full_scores[c[1]][k] - full_scores[c[2]][k],
                        quantile(boot_diffs, 0.025), quantile(boot_diffs, 0.975), length(boot_diffs)])
    end
    println("split $seed: $n_clusters test clusters, $(length(conds)) conditions")
    flush(stdout)
end
writedlm(joinpath(out_dir, "bootstrap.tsv"), permutedims(reduce(hcat, rows)), '\t')
@printf("\n%-26s %-8s %9s %22s   (a - b; mean over splits; splits whose 95%% CI is above / below 0)\n",
        "contrast", "metric", "mean diff", "splits above / below 0")
for c in contrasts, metric in metrics
    rs = [r for r in rows[2:end] if r[2] == metric && r[3] == c[1] && r[4] == c[2]]
    @printf("%-26s %-8s %+9.4f %12d / %d      per split: %s\n", c[1] * " - " * c[2], metric, mean(r[7] for r in rs),
            count(r -> r[8] > 0, rs), count(r -> r[9] < 0, rs), join([@sprintf("%+.3f [%+.3f, %+.3f]", r[7], r[8], r[9]) for r in rs], "  "))
end
