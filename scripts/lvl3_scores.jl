# lvl3 score table of the baselines and every final run (saved predictions) -> results/lvl3/<index>/scores.tsv (per split) and scores_table.tsv (means)
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, JLD2, DelimitedFiles, Printf
const M = LincsFM

cfg = M.cli_config(ARGS)
lincs = M.load_data(cfg["data_path"])
task = M.lvl3_task(lincs, cfg["lvl3_path"])
out_dir = joinpath(cfg["results_dir"], "lvl3", task.name)
mkpath(out_dir)
ft_rows, ft_header = readdlm(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), '\t', String; header=true)
col = Dict(n => i for (i, n) in enumerate(vec(ft_header)))
finals = Dict{Tuple{String,String},String}()   # (run name, split) -> run dir, last row wins
for i in 1:size(ft_rows, 1)
    if startswith(ft_rows[i, col["name"]], "final_") && ft_rows[i, col["task"]] == task.name
        finals[(ft_rows[i, col["name"]], ft_rows[i, col["split"]])] = ft_rows[i, col["dir"]]
    end
end
score_cols = ["raw_r", "drug_r", "plate_r", "plate_ceiling", "plate_share", "plate_r2", "plate_r_all", "rmse", "mse"]
rows = Any[["model"; "split"; score_cols]]
for split_idx in eachindex(task.seeds)
    linear_fit = M.lvl3_linear_baselines(task, split_idx)
    conds = linear_fit.test
    seed = task.seeds[split_idx]
    # baselines refit with the rank-feature reference
    rank_fit = M.lvl3_linear_baselines(M.with_reference(task, M.rank_features(M.gene_ranks(task.R, lincs.medians), task.R)), split_idx)
    preds = Pair{String,Matrix{Float64}}["ids" => linear_fit.base, "ridge_lvl3" => linear_fit.pred["ridge"],
                                         "ridge_rank_lvl3" => rank_fit.pred["ridge"], "linear_lvl3" => linear_fit.pred["linear"]]
    for ((name, run_split), dir) in sort(collect(finals); by = first)
        run_split == seed || continue
        file = jldopen(joinpath(dir, "preds.jld2"))
        file["test_conditions"] == conds || error("$name: test conditions differ")
        push!(preds, name => Float64.(file["preds_best"]))
        close(file)
    end
    for (name, pred) in preds
        scores = M.score_lvl3(task, conds, pred; base=linear_fit.base)
        plate_scores = M.score_lvl3_plate(task, conds, pred)
        plate_scores_all = M.score_lvl3_plate(task, conds, pred; replicated=false)
        r = M.score_summary(plate_scores, "median_r_plate")
        ceiling = M.score_summary(plate_scores, "ceiling_plate")
        push!(rows, Any[name, seed, M.score_summary(scores), name == "ids" ? NaN : M.score_summary(scores, "median_r_drug"),
                        r, ceiling, r / ceiling, M.score_summary(plate_scores, "median_r2_plate"),
                        M.score_summary(plate_scores_all, "median_r_plate"), mean(sqrt(x["mse"]) for x in scores),
                        M.score_summary(scores, "mse")])
    end
    println("split $seed: $(length(preds)) models")
    flush(stdout)
end
writedlm(joinpath(out_dir, "scores.tsv"), permutedims(reduce(hcat, rows)), '\t')
# mean over splits per model
models = unique(r[1] for r in rows[2:end])
table = Any[["model"; "n_splits"; score_cols]]
for model in models
    model_rows = [r for r in rows[2:end] if r[1] == model]
    push!(table, Any[model; length(model_rows);
                     [round(mean(Float64(r[2+j]) for r in model_rows); digits=4) for j in eachindex(score_cols)]])
end
writedlm(joinpath(out_dir, "scores_table.tsv"), permutedims(reduce(hcat, table)), '\t')
foreach(r -> println(join(r, '\t')), table)
