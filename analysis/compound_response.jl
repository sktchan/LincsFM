# per lvl2 compound: response size = median over its profiles of the RMS per-gene-z difference from the same plate's mean DMSO profile
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, JLD2, Statistics, Printf
const M = LincsFM

out = get(Dict(split(a, "="; limit=2) for a in ARGS), "out", joinpath(M.PKG_DIR, "results", "figures", "compound_response.jld2"))
d = M.load_data(); X = d.X; G = size(X, 1); m = d.meta; keep = M.keep_mask(d)

# mean DMSO profile per plate
S = Dict{String,Vector{Float64}}(); C = Dict{String,Int}()
for j in findall(keep .& (m.pert_type .== "ctl_vehicle"))
    p = m.det_plate[j]; s = get!(() -> zeros(G), S, p); s .+= view(X, :, j); C[p] = get(C, p, 0) + 1
end
dmso = Dict(p => S[p] ./ C[p] for p in keys(S))

idx, y, names = M.labels(d, "lvl2")
K = length(names); per = [Float64[] for _ in 1:K]; nodmso = 0
for (j, c) in zip(idx, y)
    p = m.det_plate[j]
    haskey(dmso, p) || (global nodmso += 1; continue)
    push!(per[c], sqrt(mean(abs2, (view(X, :, j) .- dmso[p]) ./ d.gene_sd)))
end
response = [median(v) for v in per]; nprof = length.(per)
mkpath(dirname(out)); jldsave(out; names, response, nprof)
@printf("%d compounds, %d profiles without plate DMSO; response median %.3f (range %.3f-%.3f)\n", K, nodmso, median(response), extrema(response)...)
