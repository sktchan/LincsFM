# lvl3 per-condition and per-target scores of every final model, with compound annotations (CPU) -> results/figures/lvl3_conditions.jld2
ENV["CUDA_VISIBLE_DEVICES"] = ""
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", "x86_64"); io=devnull)
using LincsFM, Statistics, JLD2, Printf, DelimitedFiles, LinearAlgebra
const M = LincsFM
lincs = M.load_data()
task = M.lvl3_task(lincs)
num_genes = size(task.Y, 1)
ft_rows, ft_header = readdlm("results/finetune_lvl3.tsv", '\t', String; header=true)
col = Dict(n => i for (i, n) in enumerate(vec(ft_header)))
# dir of the first finetune_lvl3.tsv row of a run on one split
rundir(name, seed) = ft_rows[findfirst(i -> ft_rows[i, col["name"]] == name && ft_rows[i, col["split"]] == seed &&
                                                ft_rows[i, col["task"]] == task.name, 1:size(ft_rows, 1)), col["dir"]]
arms = ["emlp" => "final_emlp_z_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k",
        "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
        ["$(o)_$(e)" => "final_pretrained_$(o)_$(e)_lvl3_NPC" for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]...]
models = ["ridge", first.(arms)...]
# centred, unit-norm reference profiles (gene z) for the similarity of a test compound to the training compounds
Z = clamp.((Float64.(task.R) .- lincs.gene_mean) ./ lincs.gene_sd, -10, 10)
Z .-= mean(Z; dims=2)
Z ./= sqrt.(sum(abs2, Z; dims=1))
# per test condition over all splits
cond_split = Int[]
drug = Int[]
target = Int[]
strength = Float64[]
nearest = Float64[]
ceilc = Float64[]
cond_score = Dict(m => Float64[] for m in models)
by_target = Dict(m => Dict{String,Vector{Float64}}() for m in [models; "ceiling"])
for split_idx in 1:5
    splits = M.lvl3_split(task, split_idx)
    seed = task.seeds[split_idx]
    linear_fit = M.lvl3_linear_baselines(task, split_idx)
    conds = linear_fit.test
    base = linear_fit.base
    Y = Float64.(M.lvl3_truth(task, conds))
    y_sd = Float64.(M.lvl3_ystats(task, splits.train).sd)
    Y_spec = Y .- base   # compound-specific response: truth minus the target + plate baseline
    preds = Dict{String,Matrix{Float64}}("ridge" => linear_fit.pred["ridge"])
    for (m, n) in arms
        preds[m] = Float64.(load(joinpath(rundir(n, seed), "preds.jld2"), "preds_best"))
    end
    # nearest training compound: highest cosine of its reference profile to the test compound's
    train_drugs = unique(task.cond_drug[task.well_cond[splits.train]])
    test_drugs = unique(task.cond_drug[conds])
    nearest_sim = Dict(dr => maximum(Z[:, train_drugs]' * Z[:, dr]) for dr in test_drugs)
    append!(cond_split, fill(split_idx, length(conds)))
    append!(drug, task.cond_drug[conds])
    append!(target, task.cond_target[conds])
    append!(strength, [sqrt(mean(abs2, Y_spec[:, j] ./ y_sd)) for j in eachindex(conds)])
    append!(nearest, [nearest_sim[dr] for dr in task.cond_drug[conds]])
    for m in models
        P_spec = preds[m] .- base
        append!(cond_score[m], [cor(Y_spec[:, j], P_spec[:, j]) for j in eachindex(conds)])   # profile correlation of the compound-specific response
        for x in M.score_lvl3(task, conds, preds[m]; base)
            push!(get!(by_target[m], x["target"], Float64[]), x["median_r_drug"])
        end
    end
    for (k, v) in M.lvl3_drug_ceiling(task, split_idx)
        push!(get!(by_target["ceiling"], k, Float64[]), M.nanmedian(v))
    end
end
cpd_info = readdlm(joinpath(dirname(dirname(@__DIR__)), "..", "lincs", "data", "lincs_loading_files", "compoundinfo_beta.txt"), '\t', String;
                   quotes=false)
# mechanisms of action per compound, keyed by pert id (column 1) and by name (column 2); column 4 = moa
moa = Dict{String,Vector{String}}()
for i in 2:size(cpd_info, 1), k in (cpd_info[i, 1], cpd_info[i, 2])
    moa_name = strip(cpd_info[i, 4], '"')
    if !isempty(moa_name)
        push!(get!(moa, k, String[]), moa_name)
    end
end
println("drug id example: ", task.drugs[1:3], "; annotated: ", count(haskey(moa, x) for x in task.drugs), " of ", length(task.drugs))
save("results/figures/lvl3_conditions.jld2",
     Dict("names" => models, "score" => cond_score, "split" => cond_split, "drug" => drug, "target" => target,
          "strength" => strength, "nearest" => nearest, "drugs" => task.drugs, "targets" => task.targets,
          "moa" => [unique(get(moa, x, String[])) for x in task.drugs], "by_target" => by_target, "genes" => task.genes))
for m in models
    @printf("%-12s mean profile correlation %.3f\n", m, mean(filter(!isnan, cond_score[m])))
end
