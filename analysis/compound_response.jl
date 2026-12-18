# per lvl2 compound: response size, replicate consistency, distinctness and coverage counts (delta = per-gene z difference from the plate's mean DMSO)
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, JLD2, Statistics, Random, Printf, LinearAlgebra
const M = LincsFM

out_path = get(Dict(split(a, "="; limit=2) for a in ARGS), "out",
               joinpath(M.PKG_DIR, "results", "figures", "compound_response.jld2"))
lincs = M.load_data()
X = lincs.X
num_genes = size(X, 1)
meta = lincs.meta
keep = M.keep_mask(lincs)

# mean DMSO profile per plate
plate_sums = Dict{String,Vector{Float64}}()
plate_n = Dict{String,Int}()
for j in findall(keep .& (meta.pert_type .== "ctl_vehicle"))
    plate = meta.det_plate[j]
    sums = get!(() -> zeros(num_genes), plate_sums, plate)
    sums .+= view(X, :, j)
    plate_n[plate] = get(plate_n, plate, 0) + 1
end
dmso = Dict(plate => plate_sums[plate] ./ plate_n[plate] for plate in keys(plate_sums))
dz(j) = (view(X, :, j) .- dmso[meta.det_plate[j]]) ./ lincs.gene_sd   # delta of profile j

idx, y, compound_names = M.labels(lincs, "lvl2")
n_compounds = length(compound_names)
profiles = [Int[] for _ in 1:n_compounds]   # profile columns of each compound
for (j, c) in zip(idx, y)
    haskey(dmso, meta.det_plate[j]) && push!(profiles[c], j)
end

# response size = median RMS delta; centroid = mean delta
response = zeros(n_compounds)
centroid = zeros(num_genes, n_compounds)
for c in 1:n_compounds
    rms = Float64[]
    for j in profiles[c]
        v = dz(j)
        push!(rms, sqrt(mean(abs2, v)))
        centroid[:, c] .+= v
    end
    response[c] = median(rms)
    centroid[:, c] ./= length(profiles[c])
end

# replicate consistency = median Pearson of delta between two profiles of the same compound, cell line and dose (<= 10 pairs per group, <= 300 per compound)
rng = MersenneTwister(1)
consistency = fill(NaN, n_compounds)
for c in 1:n_compounds
    groups = Dict{Tuple{String,String},Vector{Int}}()
    for j in profiles[c]
        push!(get!(groups, (meta.cell_iname[j], meta.pert_dose[j]), Int[]), j)
    end
    pair_r = Float64[]
    for v in values(groups)
        length(v) < 2 && continue
        for _ in 1:min(10, length(v) * (length(v) - 1) ÷ 2)
            a, b = randperm(rng, length(v))[1:2]
            push!(pair_r, cor(dz(v[a]), dz(v[b])))
        end
        length(pair_r) >= 300 && break
    end
    if !isempty(pair_r)
        consistency[c] = median(pair_r)
    end
end

# distinctness = 1 - highest cosine between this compound's centroid and any other compound's
unit_centroid = centroid ./ sqrt.(sum(abs2, centroid; dims=1))
cos_sim = unit_centroid' * unit_centroid
cos_sim[diagind(cos_sim)] .= -Inf
nearest_cos = vec(maximum(cos_sim; dims=2))

ncell = [length(unique(meta.cell_iname[profiles[c]])) for c in 1:n_compounds]
ndose = [length(unique(meta.pert_dose[profiles[c]])) for c in 1:n_compounds]
nplate = [length(unique(meta.det_plate[profiles[c]])) for c in 1:n_compounds]
# share of the compound's profiles in its most frequent cell line
topcell = [maximum(values(Dict(u => count(==(u), meta.cell_iname[profiles[c]]) for u in unique(meta.cell_iname[profiles[c]])))) /
           length(profiles[c]) for c in 1:n_compounds]
nprof = length.(profiles)

mkpath(dirname(out_path))
jldsave(out_path; names=compound_names, response, nprof, consistency, nearest_cos, ncell, ndose, nplate, topcell)
@printf("%d compounds; response median %.3f, consistency median %.3f (%d NaN), nearest cos median %.3f, cells median %d\n",
        n_compounds, median(response), median(filter(isfinite, consistency)), count(isnan, consistency), median(nearest_cos), median(ncell))
