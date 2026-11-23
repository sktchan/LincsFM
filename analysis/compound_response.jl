# per lvl2 compound: response size, replicate consistency, distinctness and coverage counts (delta = per-gene z difference from the plate's mean DMSO)
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, JLD2, Statistics, Random, Printf, LinearAlgebra
const M = LincsFM

out = get(Dict(split(a, "="; limit=2) for a in ARGS), "out", joinpath(M.PKG_DIR, "results", "figures", "compound_response.jld2"))
d = M.load_data(); X = d.X; G = size(X, 1); m = d.meta; keep = M.keep_mask(d)

# mean DMSO profile per plate
S = Dict{String,Vector{Float64}}(); C = Dict{String,Int}()
for j in findall(keep .& (m.pert_type .== "ctl_vehicle"))
    p = m.det_plate[j]; s = get!(() -> zeros(G), S, p); s .+= view(X, :, j); C[p] = get(C, p, 0) + 1
end
dmso = Dict(p => S[p] ./ C[p] for p in keys(S))
dz(j) = (view(X, :, j) .- dmso[m.det_plate[j]]) ./ d.gene_sd

idx, y, names = M.labels(d, "lvl2")
K = length(names); prof = [Int[] for _ in 1:K]
for (j, c) in zip(idx, y)
    haskey(dmso, m.det_plate[j]) && push!(prof[c], j)
end

# response size = median RMS delta; centroid = mean delta
response = zeros(K); cent = zeros(G, K)
for c in 1:K
    r = Float64[]
    for j in prof[c]
        v = dz(j); push!(r, sqrt(mean(abs2, v))); cent[:, c] .+= v
    end
    response[c] = median(r); cent[:, c] ./= length(prof[c])
end

# replicate consistency = median Pearson of delta between two profiles of the same compound, cell line and dose (<= 10 pairs per group, <= 300 per compound)
rng = MersenneTwister(1); consistency = fill(NaN, K)
for c in 1:K
    grp = Dict{Tuple{String,String},Vector{Int}}()
    for j in prof[c]; push!(get!(grp, (m.cell_iname[j], m.pert_dose[j]), Int[]), j); end
    rs = Float64[]
    for v in values(grp)
        length(v) < 2 && continue
        for _ in 1:min(10, length(v) * (length(v) - 1) ÷ 2)
            a, b = randperm(rng, length(v))[1:2]; push!(rs, cor(dz(v[a]), dz(v[b])))
        end
        length(rs) >= 300 && break
    end
    isempty(rs) || (consistency[c] = median(rs))
end

# distinctness = 1 - highest cosine between this compound's centroid and any other compound's
cn = cent ./ sqrt.(sum(abs2, cent; dims=1)); Cs = cn' * cn; Cs[diagind(Cs)] .= -Inf
nearest_cos = vec(maximum(Cs; dims=2))

ncell = [length(unique(m.cell_iname[prof[c]])) for c in 1:K]
ndose = [length(unique(m.pert_dose[prof[c]])) for c in 1:K]
nplate = [length(unique(m.det_plate[prof[c]])) for c in 1:K]
topcell = [maximum(values(Dict(u => count(==(u), m.cell_iname[prof[c]]) for u in unique(m.cell_iname[prof[c]])))) / length(prof[c]) for c in 1:K]
nprof = length.(prof)

mkpath(dirname(out)); jldsave(out; names, response, nprof, consistency, nearest_cos, ncell, ndose, nplate, topcell)
@printf("%d compounds; response median %.3f, consistency median %.3f (%d NaN), nearest cos median %.3f, cells median %d\n",
        K, median(response), median(filter(isfinite, consistency)), count(isnan, consistency), median(nearest_cos), median(ncell))
