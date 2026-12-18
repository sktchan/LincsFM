# lvl3 ID-only / Ridge / linear baselines and drug-part ceiling for every drug split -> results/lvl3/<index>[_<split_key>]/baselines.tsv
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, Printf
const M = LincsFM

cfg = M.cli_config(ARGS)
split_key = get(cfg, "split_key", "split")   # split = structure-clustered drug splits, split_random = the earlier random ones
task = M.lvl3_task(M.load_data(cfg["data_path"]), cfg["lvl3_path"]; split_key)
out_dir = joinpath(cfg["results_dir"], "lvl3", split_key == "split" ? task.name : "$(task.name)_$(split_key)")
mkpath(out_dir)
rows = Any[["split", "model", "target", "n_test", "median_r", "median_r_drug", "mse", "ceiling_drug", "alpha"]]
for split_idx in eachindex(task.seeds)
    linear_fit = M.lvl3_linear_baselines(task, split_idx)
    ceiling = M.lvl3_drug_ceiling(task, split_idx)
    # one row per model and scored target
    for name in ("ids", "ridge", "linear"), res in M.score_lvl3(task, linear_fit.test, linear_fit.pred[name]; base=linear_fit.base)
        push!(rows, Any[task.seeds[split_idx], name, res["target"], res["n"], res["median_r"],
                        name == "ids" ? NaN : res["median_r_drug"], res["mse"],
                        M.nanmedian(get(ceiling, res["target"], [NaN])), linear_fit.alpha])
    end
    score_of(name, k) = M.score_summary(M.score_lvl3(task, linear_fit.test, linear_fit.pred[name]; base=linear_fit.base), k)
    @printf("split %s alpha %g | raw: ids %.3f ridge %.3f linear %.3f | drug: ridge %.3f linear %.3f ceiling %.3f\n",
            task.seeds[split_idx], linear_fit.alpha,
            score_of("ids", "median_r"), score_of("ridge", "median_r"), score_of("linear", "median_r"),
            score_of("ridge", "median_r_drug"), score_of("linear", "median_r_drug"), mean(M.nanmedian(v) for v in values(ceiling)))
end
open(joinpath(out_dir, "baselines.tsv"), "w") do io
    foreach(r -> println(io, join(r, '\t')), rows)
end
println(joinpath(out_dir, "baselines.tsv"))
