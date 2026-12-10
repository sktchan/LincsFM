# lvl3 paired bootstrap over test drug clusters: 95% CIs of score differences between models (raw r, plate-adjusted r, RMSE) per split -> results/lvl3/<index>/bootstrap.tsv
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, LinearAlgebra, Random, JLD2, DelimitedFiles, Printf
const M = LincsFM
BLAS.set_num_threads(1)

cfg = M.cli_config(ARGS); B = Int(get(cfg, "boot", 1000))
d = M.load_data(cfg["data_path"]); t = M.lvl3_task(d, cfg["lvl3_path"])
out = joinpath(cfg["results_dir"], "lvl3", t.name); mkpath(out)
cluster = jldopen(f -> Int.(f["drug_cluster"]), cfg["lvl3_path"], "r")
tsv, hdr = readdlm(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), '\t', String; header=true); h = Dict(n => i for (i, n) in enumerate(vec(hdr)))
rundir(name, seed) = tsv[findlast(i -> tsv[i, h["name"]] == name && tsv[i, h["split"]] == seed && tsv[i, h["task"]] == t.name, 1:size(tsv, 1)), h["dir"]]
runs = ["emlp" => "final_emlp_z_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k", "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
        "mlm_etf" => "final_pretrained_mlm_etf_lvl3_NPC", "mlm_rtf" => "final_pretrained_mlm_rtf_lvl3_NPC", "erecon_etf" => "final_pretrained_erecon_etf_lvl3_NPC",
        "emlp_scale" => "final_emlp_scale_lvl3_NPC_80k", "emlp_scale_pm" => "final_emlp_scale_pm_lvl3_NPC_80k", "rmlp_pm" => "final_rmlp_pm_lvl3_NPC_80k"]
contrasts = [("rmlp", "ridge"), ("emlp", "ridge"), ("mlm_etf", "ridge"), ("erecon_etf", "ridge"), ("mlm_rtf", "ridge"), ("rmlp", "emlp"),
             ("mlm_etf", "scratch_etf"), ("mlm_rtf", "scratch_rtf"),
             ("emlp_scale", "ridge"), ("rmlp", "emlp_scale"), ("rmlp_pm", "emlp_scale_pm"), ("emlp_scale", "emlp")]   # input-scaled / parameter-matched MLPs (Dec 9)
metrics = ["raw_r", "plate_r", "rmse"]
rowr(A, C) = vec(sum(A .* C; dims=2) ./ sqrt.(sum(abs2, A; dims=2) .* sum(abs2, C; dims=2)))
# scores of every model for condition weights w (cluster multiplicities): targets = (loc, X or nothing)
function scores(Y, P, w, raw_t, plate_t)
    S = Dict(m => zeros(3) for m in keys(P))
    for loc in raw_t
        idx = loc[w[loc] .> 0]; ww = w[idx]; sw = sqrt.(ww)'
        Yc = (Y[:, idx] .- Y[:, idx] * ww ./ sum(ww)) .* sw
        for (m, p) in P
            S[m][1] += M.nanmedian(rowr(Yc, (p[:, idx] .- p[:, idx] * ww ./ sum(ww)) .* sw)) / length(raw_t)
            S[m][3] += sqrt(sum(vec(mean(abs2, Y[:, idx] .- p[:, idx]; dims=1)) .* ww) / sum(ww)) / length(raw_t)
        end
    end
    for (loc, X) in plate_t
        keep = w[loc] .> 0; idx = loc[keep]; sw = sqrt.(w[idx]); Xw = X[keep, :] .* sw; Q = I - Xw * pinv(Xw)
        Yr = (Y[:, idx] .* sw') * Q
        for (m, p) in P; S[m][2] += M.nanmedian(rowr(Yr, (p[:, idx] .* sw') * Q)) / length(plate_t); end
    end
    return S
end
rows = Any[["split", "metric", "a", "b", "a_score", "b_score", "diff", "lo95", "hi95", "B"]]
for s in eachindex(t.seeds)
    b = M.lvl3_linear_baselines(t, s); conds = b.test; seed = t.seeds[s]; Y = Float64.(M.lvl3_truth(t, conds)); tg = t.cond_target[conds]
    P = Dict{String,Matrix{Float64}}("ridge" => b.pred["ridge"])
    for (n, r) in runs
        f = jldopen(joinpath(rundir(r, seed), "preds.jld2")); f["test_conditions"] == conds || error("$r: test conditions differ"); P[n] = Float64.(f["preds_best"]); close(f)
    end
    raw_t = [findall(==(k), tg) for k in unique(tg) if count(==(k), tg) >= 20]
    nrna = [length(unique(t.well_rna[M.cond_wells(t, c)])) for c in conds]
    plate_t = [(loc = findall((tg .== findfirst(==(x["target"]), t.targets)) .& (nrna .>= 2)); (loc, M.plate_design(t, conds[loc]))) for x in M.score_lvl3_plate(t, conds, P["ridge"])]
    cl = cluster[t.cond_drug[conds]]; ids = sort(unique(cl)); pos = Dict(c => j for (j, c) in enumerate(ids)); K = length(ids)
    full = scores(Y, P, ones(length(conds)), raw_t, plate_t)
    rng = MersenneTwister(2026 + s); draws = [rand(rng, 1:K, K) for _ in 1:B]
    D = Dict(c => zeros(3, B) for c in contrasts)
    Threads.@threads for i in 1:B
        m = zeros(K); for j in draws[i]; m[j] += 1; end
        S = scores(Y, P, [m[pos[c]] for c in cl], raw_t, plate_t)
        for c in contrasts; D[c][:, i] = S[c[1]] .- S[c[2]]; end
    end
    for c in contrasts, (k, me) in enumerate(metrics)
        v = filter(!isnan, D[c][k, :])
        push!(rows, Any[seed, me, c[1], c[2], full[c[1]][k], full[c[2]][k], full[c[1]][k] - full[c[2]][k], quantile(v, 0.025), quantile(v, 0.975), length(v)])
    end
    println("split $seed: $K test clusters, $(length(conds)) conditions"); flush(stdout)
end
writedlm(joinpath(out, "bootstrap.tsv"), permutedims(reduce(hcat, rows)), '\t')
@printf("\n%-26s %-8s %9s %22s   (a - b; mean over splits; splits whose 95%% CI is above / below 0)\n", "contrast", "metric", "mean diff", "splits above / below 0")
for c in contrasts, me in metrics
    rs = [r for r in rows[2:end] if r[2] == me && r[3] == c[1] && r[4] == c[2]]
    @printf("%-26s %-8s %+9.4f %12d / %d      per split: %s\n", c[1] * " - " * c[2], me, mean(r[7] for r in rs), count(r -> r[8] > 0, rs), count(r -> r[9] < 0, rs),
            join([@sprintf("%+.3f [%+.3f, %+.3f]", r[7], r[8], r[9]) for r in rs], "  "))
end
