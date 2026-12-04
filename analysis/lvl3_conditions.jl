# lvl3 per-condition and per-target scores of every final model, with compound annotations (CPU) -> results/figures/lvl3_conditions.jld2
ENV["CUDA_VISIBLE_DEVICES"] = ""
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", "x86_64"); io=devnull)
using LincsFM, Statistics, JLD2, Printf, DelimitedFiles, LinearAlgebra
const M = LincsFM
d = M.load_data(); t = M.lvl3_task(d); G = size(t.Y, 1)
tsv, hdr = readdlm("results/finetune_lvl3.tsv", '\t', String; header=true); h = Dict(n => i for (i, n) in enumerate(vec(hdr)))
rundir(name, seed) = tsv[findfirst(i -> tsv[i, h["name"]] == name && tsv[i, h["split"]] == seed && tsv[i, h["task"]] == t.name, 1:size(tsv, 1)), h["dir"]]
arms = ["emlp" => "final_emlp_z_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k", "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
        ["$(o)_$(e)" => "final_pretrained_$(o)_$(e)_lvl3_NPC" for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]...]
names = ["ridge", first.(arms)...]
# centred, unit-norm reference profiles (gene z) for the similarity of a test compound to the training compounds
Z = clamp.((Float64.(t.R) .- d.gene_mean) ./ d.gene_sd, -10, 10); Z .-= mean(Z; dims=2); Z ./= sqrt.(sum(abs2, Z; dims=1))
split = Int[]; drug = Int[]; target = Int[]; strength = Float64[]; nearest = Float64[]; ceilc = Float64[]
S = Dict(m => Float64[] for m in names); TG = Dict(m => Dict{String,Vector{Float64}}() for m in [names; "ceiling"])
for s in 1:5
    sp = M.lvl3_split(t, s); seed = t.seeds[s]; b = M.lvl3_linear_baselines(t, s); conds = b.test; base = b.base
    Y = Float64.(M.lvl3_truth(t, conds)); sd = Float64.(M.lvl3_ystats(t, sp.train).sd); TY = Y .- base
    P = Dict{String,Matrix{Float64}}("ridge" => b.pred["ridge"])
    for (m, n) in arms; P[m] = Float64.(load(joinpath(rundir(n, seed), "preds.jld2"), "preds_best")); end
    tr = unique(t.cond_drug[t.well_cond[sp.train]]); te = unique(t.cond_drug[conds]); nn = Dict(dr => maximum(Z[:, tr]' * Z[:, dr]) for dr in te)
    append!(split, fill(s, length(conds))); append!(drug, t.cond_drug[conds]); append!(target, t.cond_target[conds])
    append!(strength, [sqrt(mean(abs2, TY[:, j] ./ sd)) for j in eachindex(conds)]); append!(nearest, [nn[dr] for dr in t.cond_drug[conds]])
    for m in names
        TP = P[m] .- base; append!(S[m], [cor(TY[:, j], TP[:, j]) for j in eachindex(conds)])   # profile correlation of the compound-specific response
        for x in M.score_lvl3(t, conds, P[m]; base); push!(get!(TG[m], x["target"], Float64[]), x["median_r_drug"]); end
    end
    for (k, v) in M.lvl3_drug_ceiling(t, s); push!(get!(TG["ceiling"], k, Float64[]), M.nanmedian(v)); end
end
info = readdlm(joinpath(dirname(dirname(@__DIR__)), "..", "lincs", "data", "lincs_loading_files", "compoundinfo_beta.txt"), '\t', String; quotes=false)
moa = Dict{String,Vector{String}}(); 
for i in 2:size(info, 1), k in (info[i, 1], info[i, 2]); mm = strip(info[i, 4], '"'); isempty(mm) || push!(get!(moa, k, String[]), mm); end
println("drug id example: ", t.drugs[1:3], "; annotated: ", count(haskey(moa, x) for x in t.drugs), " of ", length(t.drugs))
save("results/figures/lvl3_conditions.jld2", Dict("names" => names, "score" => S, "split" => split, "drug" => drug, "target" => target, "strength" => strength, "nearest" => nearest,
     "drugs" => t.drugs, "targets" => t.targets, "moa" => [unique(get(moa, x, String[])) for x in t.drugs], "by_target" => TG, "genes" => t.genes))
for m in names; @printf("%-12s mean profile correlation %.3f\n", m, mean(filter(!isnan, S[m]))); end
