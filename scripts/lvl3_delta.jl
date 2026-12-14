# lvl3 delta scores from saved predictions: Pearson across genes per test condition of (prediction - control) vs (truth - control), control = plate DMSO / target centroid / target + plate baseline, with replicate ceiling and paired cluster bootstrap -> results/lvl3/<index>/delta_*.tsv
using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Statistics, Random, JLD2, DelimitedFiles, Printf
const M = LincsFM

cfg = M.cli_config(ARGS); B = Int(get(cfg, "boot", 1000)); TOP = 20; MIN_TEST = 20
d = M.load_data(cfg["data_path"]); t = M.lvl3_task(d, cfg["lvl3_path"]); G = size(t.Y, 1)
out = joinpath(cfg["results_dir"], "lvl3", t.name); mkpath(out)
cluster = jldopen(f -> Int.(f["drug_cluster"]), cfg["lvl3_path"], "r")
tsv, hdr = readdlm(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), '\t', String; header=true); h = Dict(n => i for (i, n) in enumerate(vec(hdr)))
finals = Dict{Tuple{String,String},String}()   # (run name, split) -> run dir, last row wins
for i in 1:size(tsv, 1)
    startswith(tsv[i, h["name"]], "final_") && tsv[i, h["task"]] == t.name && (finals[(tsv[i, h["name"]], tsv[i, h["split"]])] = tsv[i, h["dir"]])
end

# plate DMSO mean per (target cell line, detection plate) of every target well
pos = Dict(s => i for (i, s) in enumerate(d.meta.sample_id)); wplate = [d.meta.det_plate[pos[s]] for s in t.well_sample]
wcell = t.targets[t.cond_target[t.well_cond]]; need = Set(zip(wcell, wplate))
dmso = Dict{Tuple{String,String},Vector{Float64}}(); nd = Dict{Tuple{String,String},Int}()
for j in findall((d.meta.pert_type .== "ctl_vehicle") .& (d.meta.pert_id .== "DMSO"))
    k = (d.meta.cell_iname[j], d.meta.det_plate[j]); k in need || continue
    haskey(dmso, k) || (dmso[k] = zeros(G); nd[k] = 0); dmso[k] .+= d.X[:, j]; nd[k] += 1
end
for k in keys(dmso); dmso[k] ./= nd[k]; end
missing_k = setdiff(need, keys(dmso)); isempty(missing_k) || error("no DMSO wells for $(length(missing_k)) (cell, plate) pairs, e.g. $(first(missing_k))")
@printf("DMSO: %d (cell line, plate) pairs, median %d wells\n", length(dmso), median(collect(values(nd))))
ctrl_wells(ws) = reduce(+, dmso[(wcell[w], wplate[w])] for w in ws) ./ length(ws)   # control of a set of wells, weighted by wells
colr(A, C) = vec(sum((A .- mean(A; dims=1)) .* (C .- mean(C; dims=1)); dims=1) ./ sqrt.(sum(abs2, A .- mean(A; dims=1); dims=1) .* sum(abs2, C .- mean(C; dims=1); dims=1)))
function topr(DY, DP)   # Pearson on the TOP genes with the largest true |delta| per condition
    [(g = partialsortperm(abs.(DY[:, j]), 1:TOP; rev=true); cor(DY[g, j], DP[g, j])) for j in axes(DY, 2)]
end
VERS = ["dmso", "dmso_top20", "centroid", "target_plate"]   # control: plate DMSO, plate DMSO on top-20 genes, target centroid of training conditions (Systema), target + plate baseline (ids)

rows = Any[["model"; "split"; VERS; "ceiling_dmso"; "ceiling_centroid"; "n_conditions"]]; PERCOND = Dict{String,Any}()
for s in eachindex(t.seeds)
    b = M.lvl3_linear_baselines(t, s); conds = b.test; seed = t.seeds[s]; sp = M.lvl3_split(t, s); tg = t.cond_target[conds]
    br = M.lvl3_linear_baselines(M.with_reference(t, M.rank_features(M.gene_ranks(t.R, d.medians), t.R)), s)
    P = Pair{String,Matrix{Float64}}["ids" => b.base, "ridge_lvl3" => b.pred["ridge"], "ridge_rank_lvl3" => br.pred["ridge"], "linear_lvl3" => b.pred["linear"]]
    for ((name, sd), dir) in sort(collect(finals); by = first)
        sd == seed || continue
        f = jldopen(joinpath(dir, "preds.jld2")); f["test_conditions"] == conds || error("$name: test conditions differ"); push!(P, name => Float64.(f["preds_best"])); close(f)
    end
    Y = Float64.(M.lvl3_truth(t, conds)); C = reduce(hcat, [ctrl_wells(M.cond_wells(t, c)) for c in conds])
    trc = unique(t.well_cond[sp.train]); trY = M.lvl3_truth(t, trc); cen = Dict(k => vec(mean(Float64.(trY[:, t.cond_target[trc] .== k]); dims=2)) for k in unique(tg))
    Cen = reduce(hcat, [cen[k] for k in tg])
    controls = ["dmso" => C, "dmso_top20" => C, "centroid" => Cen, "target_plate" => b.base]
    # replicate ceiling per condition: halves by alternating RNA plates, each against its own wells' control, Spearman-Brown
    ceil = Dict(v => fill(NaN, length(conds)) for v in ("dmso", "centroid"))
    for (j, c) in enumerate(conds)
        ws = collect(M.cond_wells(t, c)); rn = sort(unique(t.well_rna[ws])); length(rn) < 2 && continue
        side = [(findfirst(==(t.well_rna[w]), rn) - 1) % 2 for w in ws]; A = ws[side .== 0]; Bw = ws[side .== 1]
        ya = vec(mean(Float64.(t.Y[:, A]); dims=2)); yb = vec(mean(Float64.(t.Y[:, Bw]); dims=2))
        for (v, ca, cb) in (("dmso", ctrl_wells(A), ctrl_wells(Bw)), ("centroid", Cen[:, j], Cen[:, j]))
            r = cor(ya .- ca, yb .- cb); ceil[v][j] = sqrt(max(2r / (1 + r), 0.0))
        end
    end
    keep_t = [k for k in unique(tg) if count(==(k), tg) >= MIN_TEST]
    agg(v) = mean(mean(filter(!isnan, v[tg .== k])) for k in keep_t)   # mean over conditions per target, then over targets
    PC = Dict{String,Dict{String,Vector{Float64}}}()
    for (name, p) in P
        PC[name] = Dict(v => (v == "dmso_top20" ? topr(Y .- Cc, p .- Cc) : colr(Y .- Cc, p .- Cc)) for (v, Cc) in controls)
        push!(rows, Any[name; seed; [agg(PC[name][v]) for v in VERS]; agg(ceil["dmso"]); agg(ceil["centroid"]); length(conds)])
    end
    PERCOND[seed] = (scores = PC, ceiling = ceil, target = tg, cluster = cluster[t.cond_drug[conds]], keep_t = keep_t)
    println("split $seed: $(length(P)) models, $(length(conds)) conditions"); flush(stdout)
end
writedlm(joinpath(out, "delta_scores.tsv"), permutedims(reduce(hcat, rows)), '\t')
models = unique(r[1] for r in rows[2:end]); nc = length(rows[1]) - 3
tab = Any[["model"; "n_splits"; rows[1][3:end-1]]]
for m in models
    rs = [r for r in rows[2:end] if r[1] == m]; push!(tab, Any[m; length(rs); [round(mean(Float64(r[2+j]) for r in rs); digits=4) for j in 1:nc]])
end
writedlm(joinpath(out, "delta_table.tsv"), permutedims(reduce(hcat, tab)), '\t')
foreach(r -> println(join(r, '\t')), tab)

# paired bootstrap over test drug clusters (cluster multiplicities as condition weights)
short = Dict("emlp_scale" => "final_emlp_scale_lvl3_NPC_80k", "rmlp" => "final_rmlp_lvl3_NPC_80k", "emlp_scale_pm" => "final_emlp_scale_pm_lvl3_NPC_80k", "rmlp_pm" => "final_rmlp_pm_lvl3_NPC_80k",
             "ridge" => "ridge_lvl3", "ridge_rank" => "ridge_rank_lvl3", "scratch_etf" => "final_scratch_etf_lvl3_NPC", "scratch_rtf" => "final_scratch_rtf_lvl3_NPC",
             [o * "_" * e => "final_pretrained_$(o)_$(e)_lvl3_NPC" for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]..., "mlm_rtf_toknorm" => "final_pretrained_mlm_rtf_toknorm_lvl3_NPC")
contrasts = [("rmlp", "emlp_scale"), ("ridge_rank", "ridge"), ("emlp_scale", "ridge"), ("rmlp", "ridge"), ("rmlp_pm", "emlp_scale_pm"), ("scratch_rtf", "scratch_etf"),
             ("scratch_etf", "emlp_scale_pm"), ("scratch_rtf", "rmlp_pm"), ("mlm_etf", "emlp_scale_pm"), ("mlm_rtf", "rmlp_pm"),
             [("$(o)_$e", "scratch_$e") for o in ("mlm", "erecon", "lrecon") for e in ("etf", "rtf")]..., ("mlm_rtf_toknorm", "mlm_rtf")]
brows = Any[["split", "metric", "a", "b", "a_score", "b_score", "diff", "lo95", "hi95", "B"]]
for (si, seed) in enumerate(t.seeds)
    R = PERCOND[seed]; ids = sort(unique(R.cluster)); posc = Dict(c => j for (j, c) in enumerate(ids)); K = length(ids); ci = [posc[c] for c in R.cluster]
    wagg(v, w) = mean(begin m = (R.target .== k) .& .!isnan.(v) .& (w .> 0); sum(v[m] .* w[m]) / sum(w[m]) end for k in R.keep_t)
    rng = MersenneTwister(2026 + si); draws = [(m = zeros(K); for j in rand(rng, 1:K, K); m[j] += 1; end; m[ci]) for _ in 1:B]
    for (a, bb) in contrasts, v in VERS
        haskey(R.scores, short[a]) && haskey(R.scores, short[bb]) || continue
        va = R.scores[short[a]][v]; vb = R.scores[short[bb]][v]; o = ones(length(va))
        D = [wagg(va, w) - wagg(vb, w) for w in draws]
        push!(brows, Any[seed, v, a, bb, wagg(va, o), wagg(vb, o), wagg(va, o) - wagg(vb, o), quantile(D, 0.025), quantile(D, 0.975), B])
    end
end
writedlm(joinpath(out, "delta_bootstrap.tsv"), permutedims(reduce(hcat, brows)), '\t')
@printf("\n%-30s %-13s %9s   splits CI above / below 0\n", "contrast (a - b)", "control", "mean diff")
for (a, bb) in contrasts, v in VERS
    rs = [r for r in brows[2:end] if r[2] == v && r[3] == a && r[4] == bb]; isempty(rs) && continue
    @printf("%-30s %-13s %+9.4f   %d / %d\n", a * " - " * bb, v, mean(r[7] for r in rs), count(r -> r[8] > 0, rs), count(r -> r[9] < 0, rs))
end
