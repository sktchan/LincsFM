# lvl3 per-gene scores of every final model, split composition and gene covariates (CPU) -> results/figures/lvl3_genes.jld2
ENV["CUDA_VISIBLE_DEVICES"] = ""
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", "x86_64"); io=devnull)
using LincsFM, Statistics, JLD2, Printf, DelimitedFiles
const M = LincsFM
d = M.load_data(); t = M.lvl3_task(d); G = size(t.Y, 1)
tsv, hdr = readdlm("results/finetune_lvl3.tsv", '\t', String; header=true); h = Dict(n => i for (i, n) in enumerate(vec(hdr)))
rundir(name, seed) = tsv[findfirst(i -> tsv[i, h["name"]] == name && tsv[i, h["split"]] == seed && tsv[i, h["task"]] == t.name, 1:size(tsv, 1)), h["dir"]]
arms = ["emlp" => "final_emlp_z_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k", "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
        ["$(o)_$(e)" => "final_pretrained_$(o)_$(e)_lvl3_NPC" for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]...]
names = ["ids", "ridge", first.(arms)...]
R = Dict(m => zeros(G, 5) for m in names); RD = Dict(m => zeros(G, 5) for m in names); CE = zeros(G, 5)   # mean over targets, per split
SD = zeros(G, 5); testdrugs = Vector{Vector{Int}}(); info = []
gm(sc, key) = (A = reduce(hcat, [x[key] for x in sc]); [mean(filter(!isnan, A[g, :])) for g in 1:G])
for s in 1:5
    sp = M.lvl3_split(t, s); seed = t.seeds[s]; b = M.lvl3_linear_baselines(t, s); conds = b.test; base = b.base
    P = Dict{String,Matrix{Float64}}("ids" => b.pred["ids"], "ridge" => b.pred["ridge"])
    for (m, n) in arms
        f = jldopen(joinpath(rundir(n, seed), "preds.jld2")); f["test_conditions"] == conds || error("test conditions differ"); P[m] = Float64.(f["preds_best"]); close(f)
    end
    for m in names
        sc = M.score_lvl3(t, conds, P[m]; base); R[m][:, s] = gm(sc, "r"); m == "ids" || (RD[m][:, s] = gm(sc, "r_drug"))
    end
    ce = M.lvl3_drug_ceiling(t, s); CE[:, s] = [mean(filter(!isnan, [v[g] for v in values(ce)])) for g in 1:G]
    Y = Float64.(M.lvl3_truth(t, conds)); SD[:, s] = vec(std(Y .- base; dims=2))
    lab = t.split[:, s]; td = findall(==(Int8(3)), lab); push!(testdrugs, td)
    push!(info, (seed, count(==(Int8(1)), lab), count(==(Int8(2)), lab), length(td), length(conds), length(unique(t.cond_target[conds])),
                 sqrt(mean(abs2, Y .- base)), mean(CE[:, s])))
end
println("split: drugs train / val / test, test conditions, targets, rms of compound-specific response, mean ceiling")
for i in info; @printf("  %s: %d / %d / %d, %d, %d, %.3f, %.3f\n", i...); end
println("share of test drugs shared between splits (row in column)")
for a in 1:5; println("  ", join([@sprintf("%.2f", length(intersect(testdrugs[a], testdrugs[b])) / length(testdrugs[a])) for b in 1:5], " ")); end
save("results/figures/lvl3_genes.jld2", Dict("names" => names, "r" => R, "r_drug" => RD, "ceiling" => CE, "sd_specific" => SD, "seeds" => t.seeds,
     "gene_sd_target" => vec(std(Float64.(t.Y); dims=2)), "gene_mean_target" => vec(mean(Float64.(t.Y); dims=2)), "gene_mean_ref" => vec(mean(Float64.(t.R); dims=2)),
     "gene_sd_ref" => vec(std(Float64.(t.R); dims=2))))
println("results/figures/lvl3_genes.jld2")
