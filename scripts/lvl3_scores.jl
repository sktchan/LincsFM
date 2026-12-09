# lvl3 score table of the baselines and every final run (saved predictions) -> results/lvl3/<index>/scores.tsv (per split) and scores_table.tsv (means)
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, JLD2, DelimitedFiles, Printf
const M = LincsFM

cfg = M.cli_config(ARGS)
d = M.load_data(cfg["data_path"]); t = M.lvl3_task(d, cfg["lvl3_path"])
out = joinpath(cfg["results_dir"], "lvl3", t.name); mkpath(out)
tsv, hdr = readdlm(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), '\t', String; header=true); h = Dict(n => i for (i, n) in enumerate(vec(hdr)))
finals = Dict{Tuple{String,String},String}()   # (run name, split) -> run dir, last row wins
for i in 1:size(tsv, 1)
    startswith(tsv[i, h["name"]], "final_") && tsv[i, h["task"]] == t.name && (finals[(tsv[i, h["name"]], tsv[i, h["split"]])] = tsv[i, h["dir"]])
end
cols = ["raw_r", "drug_r", "plate_r", "plate_ceiling", "plate_share", "plate_r2", "plate_r_all", "rmse", "mse"]
rows = Any[["model"; "split"; cols]]
for s in eachindex(t.seeds)
    b = M.lvl3_linear_baselines(t, s); conds = b.test; seed = t.seeds[s]
    br = M.lvl3_linear_baselines(M.with_reference(t, M.rank_features(M.gene_ranks(t.R, d.medians), t.R)), s)
    P = Pair{String,Matrix{Float64}}["ids" => b.base, "ridge_lvl3" => b.pred["ridge"], "ridge_rank_lvl3" => br.pred["ridge"], "linear_lvl3" => b.pred["linear"]]
    for ((name, sd), dir) in sort(collect(finals); by = first)
        sd == seed || continue
        f = jldopen(joinpath(dir, "preds.jld2")); f["test_conditions"] == conds || error("$name: test conditions differ"); push!(P, name => Float64.(f["preds_best"])); close(f)
    end
    for (name, p) in P
        sc = M.score_lvl3(t, conds, p; base=b.base); sp = M.score_lvl3_plate(t, conds, p); sa = M.score_lvl3_plate(t, conds, p; replicated=false)
        r = M.score_summary(sp, "median_r_plate"); c = M.score_summary(sp, "ceiling_plate")
        push!(rows, Any[name, seed, M.score_summary(sc), name == "ids" ? NaN : M.score_summary(sc, "median_r_drug"), r, c, r / c, M.score_summary(sp, "median_r2_plate"),
                        M.score_summary(sa, "median_r_plate"), mean(sqrt(x["mse"]) for x in sc), M.score_summary(sc, "mse")])
    end
    println("split $seed: $(length(P)) models"); flush(stdout)
end
writedlm(joinpath(out, "scores.tsv"), permutedims(reduce(hcat, rows)), '\t')
models = unique(r[1] for r in rows[2:end])
tab = Any[["model"; "n_splits"; cols]]
for m in models
    rs = [r for r in rows[2:end] if r[1] == m]; push!(tab, Any[m; length(rs); [round(mean(Float64(r[2+j]) for r in rs); digits=4) for j in eachindex(cols)]])
end
writedlm(joinpath(out, "scores_table.tsv"), permutedims(reduce(hcat, tab)), '\t')
foreach(r -> println(join(r, '\t')), tab)
