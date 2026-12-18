# bootstrap CIs of the final_* runs (best-val checkpoint) per level and seed, with the standard contrasts -> results/bootstrap/final_<level>_s<seed>
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM

tsv_path = joinpath(LincsFM.PKG_DIR, "results", "finetune.tsv")
lines = filter(!isempty, readlines(tsv_path))
header = split(lines[1], '\t')
rows = [Dict(String(h) => String(v) for (h, v) in zip(header, split(l, '\t')))
        for l in lines[2:end] if split(l, '\t') != header]

# latest row per (level, name, seed) among final_* runs; arm = name without final_ / _<level>
latest = Dict{Tuple{String,String,String},String}()
for r in rows
    if startswith(r["name"], "final_")
        latest[(r["level"], r["name"], r["seed"])] = r["dir"]
    end
end
arm(name, lvl) = replace(chopsuffix(chopprefix(name, "final_"), "_" * lvl), "pretrained_" => "", "_z" => "")

for lvl in ("lvl1", "lvl2"), seed in ("1", "2", "3")
    arms = sort([arm(n, l) => dir * "#best" for ((l, n, s), dir) in latest if l == lvl && s == seed])
    arm_names = Set(first.(arms))
    length(arms) < 2 && continue
    # bootstrap.jl arguments of the contrast a - b, if both arms ran (pt: pretrain contrast)
    contrast_args(a, b, pt = false) = (a in arm_names && b in arm_names) ? ["--contrast", "$a:$b" * (pt ? ":pt" : "")] : String[]
    contrasts = String[]
    for input in ("etf", "rtf"), objective in ("mlm", "erecon", "lrecon")
        append!(contrasts, contrast_args("$(objective)_$input", "scratch_$input", true))     # pretraining vs none, same input
    end
    for method in ("scratch", "mlm", "erecon", "lrecon")
        append!(contrasts, contrast_args("$(method)_etf", "$(method)_rtf", method != "scratch"))   # expression vs rank
    end
    append!(contrasts, contrast_args("emlp", "rmlp"))
    append!(contrasts, contrast_args("elog", "rlog"))
    append!(contrasts, contrast_args("emlp", "scratch_etf"))
    append!(contrasts, contrast_args("rmlp", "scratch_rtf"))
    append!(contrasts, contrast_args("elog", "scratch_etf"))
    append!(contrasts, contrast_args("rlog", "scratch_rtf"))
    # parameter-matched MLPs (transformer's parameter count) vs the transformers and the large MLPs
    append!(contrasts, contrast_args("emlp_pm", "scratch_etf"))
    append!(contrasts, contrast_args("rmlp_pm", "scratch_rtf"))
    append!(contrasts, contrast_args("emlp_pm", "mlm_etf"))
    append!(contrasts, contrast_args("rmlp_pm", "mlm_rtf"))
    append!(contrasts, contrast_args("emlp", "emlp_pm"))
    append!(contrasts, contrast_args("rmlp", "rmlp_pm"))
    args = vcat(["final_$(lvl)_s$(seed)"], ["$a=$s" for (a, s) in arms], contrasts)
    println("\n## $lvl seed $seed: $(length(arms)) arms")
    run(`julia --threads=1,0 $(joinpath(@__DIR__, "bootstrap.jl")) $args`)
end
