# prepared LINCS data (scripts/prepare_data.jl), labels and splits

struct LincsData
    X::Matrix{Float32}        # genes x samples, log2 expression as stored
    meta::NamedTuple          # per-sample string vectors (cell, pert_id, pert_type, det_plate, ...)
    genes::NamedTuple
    medians::Vector{Float32}  # per-gene median of nonzero values, pretrain train split (RTF ranking)
    gene_mean::Vector{Float32} # per-gene mean, pretrain train split (ETF standardization)
    gene_sd::Vector{Float32}   # per-gene sd, pretrain train split
    split::NamedTuple         # canonical train / val / test sample indices (seed-42 pretrain split)
    bad_plates::Vector{String}
end

default_data_path() = joinpath(PKG_DIR, "data", "lincs.jld2")

function load_data(path::AbstractString = default_data_path())
    d = load(path)
    return LincsData(d["X"], d["meta"], d["genes"], d["medians"], d["gene_mean"], d["gene_sd"], d["split"], d["bad_plates"])
end

# per-gene median of nonzero values, mean and sd over the given columns
function gene_stats(X::AbstractMatrix, cols::AbstractVector{<:Integer})
    G = size(X, 1); med = Vector{Float32}(undef, G); mu = similar(med); sd = similar(med)
    buf = Vector{Float32}(undef, length(cols))
    for g in 1:G
        n = 0
        for j in cols
            v = X[g, j]
            v > 0 && (n += 1; buf[n] = v)
        end
        med[g] = n == 0 ? 1f0 : Float32(median!(view(buf, 1:n)))
        r = view(X, g, cols); mu[g] = Float32(mean(r)); sd[g] = Float32(std(r))
    end
    return (medians = med, mean = mu, sd = sd)
end

n_genes(d::LincsData) = size(d.X, 1)

# one mean / sd over all genes and train samples, from the per-gene stats
global_stats(d) = (m = mean(d.gene_mean); (m, sqrt(mean(d.gene_sd .^ 2 .+ d.gene_mean .^ 2) - m^2)))

# ETF input scaling with the pretrain-train stats: raw, gene (per-gene z) or global (one mean / sd), clipped +-10
function etf_scale(X::AbstractMatrix, d, how::AbstractString)
    how == "raw" && return Matrix{Float32}(X)
    mu, sd = how == "gene" ? (d.gene_mean, d.gene_sd) : how == "global" ? Float32.(global_stats(d)) : error("etf_scale must be raw, gene or global, got $how")
    return clamp.((X .- mu) ./ sd, -10f0, 10f0)
end

# samples not on a broken plate
keep_mask(d::LincsData) = (bad = Set(d.bad_plates); BitVector([!(p in bad) for p in d.meta.det_plate]))

# canonical pretrain split with bad plates dropped
function pretrain_split(d::LincsData)
    k = keep_mask(d)
    f(v) = [i for i in v if k[i]]
    return (train = f(d.split.train), val = f(d.split.val), test = f(d.split.test))
end

# lvl1 = cell line (cell_iname); lvl2 = trt_cp compounds with > min_n profiles. returns sample idx, class ids, class names
function labels(d::LincsData, level::AbstractString; min_n::Integer = 500)
    k = keep_mask(d)
    if level == "lvl1"
        idx = findall(k); lab = d.meta.cell_iname[idx]
    elseif level == "lvl2"
        ok = k .& (d.meta.pert_type .== "trt_cp")
        cnt = countmap(d.meta.pert_id[ok])
        valid = Set(c for (c, n) in cnt if n > min_n)
        idx = findall(i -> ok[i] && d.meta.pert_id[i] in valid, eachindex(ok))
        lab = d.meta.pert_id[idx]
    else
        error("level must be lvl1 or lvl2, got $level")
    end
    names = unique(lab)                       # first-appearance order
    id = Dict(n => i for (i, n) in enumerate(names))
    return idx, Int[id[l] for l in lab], names
end

# canonical split mapped to positions within idx (train, val, test)
function finetune_split(d::LincsData, idx::AbstractVector{<:Integer})
    pos = Dict(s => j for (j, s) in enumerate(idx))
    f(v) = [pos[s] for s in v if haskey(pos, s)]
    return (train = f(d.split.train), val = f(d.split.val), test = f(d.split.test))
end
