# lvl3 per-gene scores of every final model, split composition and gene covariates (CPU) -> results/figures/lvl3_genes.jld2
ENV["CUDA_VISIBLE_DEVICES"] = ""
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", "x86_64"); io=devnull)
using LincsFM, Statistics, JLD2, Printf, DelimitedFiles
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
models = ["ids", "ridge", first.(arms)...]
# genes x splits, each the mean over targets
r_gene = Dict(m => zeros(num_genes, 5) for m in models)
r_drug_gene = Dict(m => zeros(num_genes, 5) for m in models)
ceiling_gene = zeros(num_genes, 5)
sd_specific = zeros(num_genes, 5)
test_drugs = Vector{Vector{Int}}()
split_info = []
# per gene: mean over targets of a per-target score vector
per_gene(scores, key) = (A = reduce(hcat, [x[key] for x in scores]); [mean(filter(!isnan, A[g, :])) for g in 1:num_genes])
for split_idx in 1:5
    splits = M.lvl3_split(task, split_idx)
    seed = task.seeds[split_idx]
    b = M.lvl3_linear_baselines(task, split_idx)
    conds = b.test
    base = b.base
    preds = Dict{String,Matrix{Float64}}("ids" => b.pred["ids"], "ridge" => b.pred["ridge"])
    for (m, n) in arms
        file = jldopen(joinpath(rundir(n, seed), "preds.jld2"))
        file["test_conditions"] == conds || error("test conditions differ")
        preds[m] = Float64.(file["preds_best"])
        close(file)
    end
    for m in models
        scores = M.score_lvl3(task, conds, preds[m]; base)
        r_gene[m][:, split_idx] = per_gene(scores, "r")
        if m != "ids"
            r_drug_gene[m][:, split_idx] = per_gene(scores, "r_drug")
        end
    end
    ceil_by_target = M.lvl3_drug_ceiling(task, split_idx)
    ceiling_gene[:, split_idx] = [mean(filter(!isnan, [v[g] for v in values(ceil_by_target)])) for g in 1:num_genes]
    Y = Float64.(M.lvl3_truth(task, conds))
    sd_specific[:, split_idx] = vec(std(Y .- base; dims=2))
    drug_part = task.split[:, split_idx]   # 1 train, 2 val, 3 test per drug
    test_idx = findall(==(Int8(3)), drug_part)
    push!(test_drugs, test_idx)
    push!(split_info, (seed, count(==(Int8(1)), drug_part), count(==(Int8(2)), drug_part), length(test_idx), length(conds),
                       length(unique(task.cond_target[conds])), sqrt(mean(abs2, Y .- base)), mean(ceiling_gene[:, split_idx])))
end
println("split: drugs train / val / test, test conditions, targets, rms of compound-specific response, mean ceiling")
for i in split_info
    @printf("  %s: %d / %d / %d, %d, %d, %.3f, %.3f\n", i...)
end
println("share of test drugs shared between splits (row in column)")
for a in 1:5
    println("  ", join([@sprintf("%.2f", length(intersect(test_drugs[a], test_drugs[b])) / length(test_drugs[a])) for b in 1:5], " "))
end
save("results/figures/lvl3_genes.jld2",
     Dict("names" => models, "r" => r_gene, "r_drug" => r_drug_gene, "ceiling" => ceiling_gene, "sd_specific" => sd_specific,
          "seeds" => task.seeds, "gene_sd_target" => vec(std(Float64.(task.Y); dims=2)),
          "gene_mean_target" => vec(mean(Float64.(task.Y); dims=2)), "gene_mean_ref" => vec(mean(Float64.(task.R); dims=2)),
          "gene_sd_ref" => vec(std(Float64.(task.R); dims=2))))
println("results/figures/lvl3_genes.jld2")
