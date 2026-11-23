# lvl3 ID-only / Ridge / linear baselines and drug-part ceiling for every drug split -> results/lvl3/<index>[_<split_key>]/baselines.tsv
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, Printf
const M = LincsFM

cfg = M.cli_config(ARGS)
key = get(cfg, "split_key", "split")   # split = structure-clustered drug splits, split_random = the earlier random ones
t = M.lvl3_task(M.load_data(cfg["data_path"]), cfg["lvl3_path"]; split_key=key)
out = joinpath(cfg["results_dir"], "lvl3", key == "split" ? t.name : "$(t.name)_$(key)"); mkpath(out)
rows = Any[["split", "model", "target", "n_test", "median_r", "median_r_drug", "mse", "ceiling_drug", "alpha"]]
for s in eachindex(t.seeds)
    b = M.lvl3_linear_baselines(t, s)
    ceil = M.lvl3_drug_ceiling(t, s)
    for name in ("ids", "ridge", "linear"), x in M.score_lvl3(t, b.test, b.pred[name]; base=b.base)
        push!(rows, Any[t.seeds[s], name, x["target"], x["n"], x["median_r"], name == "ids" ? NaN : x["median_r_drug"], x["mse"],
                        M.nanmedian(get(ceil, x["target"], [NaN])), b.alpha])
    end
    sm(name, k) = M.score_summary(M.score_lvl3(t, b.test, b.pred[name]; base=b.base), k)
    @printf("split %s alpha %g | raw: ids %.3f ridge %.3f linear %.3f | drug: ridge %.3f linear %.3f ceiling %.3f\n", t.seeds[s], b.alpha,
            sm("ids", "median_r"), sm("ridge", "median_r"), sm("linear", "median_r"), sm("ridge", "median_r_drug"),
            sm("linear", "median_r_drug"), mean(M.nanmedian(v) for v in values(ceil)))
end
open(joinpath(out, "baselines.tsv"), "w") do io
    foreach(r -> println(io, join(r, '\t')), rows)
end
println(joinpath(out, "baselines.tsv"))
