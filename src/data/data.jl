# prepared LINCS data (scripts/prepare_data.jl), labels and splits

struct LincsData
    X::Matrix{Float32}          # genes x samples, log2 expression as stored
    meta::NamedTuple            # per-sample string vectors (cell, pert_id, pert_type, det_plate, ...)
    genes::NamedTuple
    medians::Vector{Float32}    # per-gene median of nonzero values, pretrain train split (RTF ranking)
    gene_mean::Vector{Float32}  # per-gene mean, pretrain train split (ETF standardization)
    gene_sd::Vector{Float32}    # per-gene sd, pretrain train split
    split::NamedTuple           # canonical train / val / test sample indices (seed-42 pretrain split)
    bad_plates::Vector{String}
end

default_data_path() = joinpath(PKG_DIR, "data", "lincs.jld2")

function load_data(path::AbstractString = default_data_path())
    stored = load(path)
    return LincsData(
        stored["X"], stored["meta"], stored["genes"], stored["medians"],
        stored["gene_mean"], stored["gene_sd"], stored["split"], stored["bad_plates"],
    )
end

# per-gene median of nonzero values, mean and sd over the given columns
function gene_stats(X::AbstractMatrix, cols::AbstractVector{<:Integer})
    num_genes = size(X, 1)
    med = Vector{Float32}(undef, num_genes)
    mu = similar(med)
    sd = similar(med)
    nonzero = Vector{Float32}(undef, length(cols))   # the gene's nonzero values
    for g in 1:num_genes
        n_nonzero = 0
        for j in cols
            value = X[g, j]
            value > 0 && (n_nonzero += 1; nonzero[n_nonzero] = value)
        end
        med[g] = n_nonzero == 0 ? 1f0 : Float32(median!(view(nonzero, 1:n_nonzero)))
        row = view(X, g, cols)
        mu[g] = Float32(mean(row))
        sd[g] = Float32(std(row))
    end
    return (medians = med, mean = mu, sd = sd)
end

n_genes(lincs::LincsData) = size(lincs.X, 1)

# one mean / sd over all genes and train samples, from the per-gene stats: sd^2 = mean(sd_g^2 + mean_g^2) - mean^2
function global_stats(lincs)
    m = mean(lincs.gene_mean)
    (m, sqrt(mean(lincs.gene_sd .^ 2 .+ lincs.gene_mean .^ 2) - m^2))
end

# ETF input scaling with the pretrain-train stats: raw, gene (per-gene z) or global (one mean / sd), clipped +-10
function etf_scale(X::AbstractMatrix, lincs, how::AbstractString)
    how == "raw" && return Matrix{Float32}(X)
    mu, sd = if how == "gene"
        (lincs.gene_mean, lincs.gene_sd)
    elseif how == "global"
        Float32.(global_stats(lincs))
    else
        error("etf_scale must be raw, gene or global, got $how")
    end
    return clamp.((X .- mu) ./ sd, -10f0, 10f0)
end

# samples not on a broken plate
function keep_mask(lincs::LincsData)
    bad = Set(lincs.bad_plates)
    BitVector([!(plate in bad) for plate in lincs.meta.det_plate])
end

# canonical pretrain split with bad plates dropped
function pretrain_split(lincs::LincsData)
    keep = keep_mask(lincs)
    kept(v) = [i for i in v if keep[i]]
    return (
        train = kept(lincs.split.train),
        val = kept(lincs.split.val),
        test = kept(lincs.split.test),
    )
end

# lvl1 = cell line (cell_iname); lvl2 = trt_cp compounds with > min_n profiles. returns sample idx, class ids, class names
function labels(lincs::LincsData, level::AbstractString; min_n::Integer = 500)
    keep = keep_mask(lincs)
    if level == "lvl1"
        idx = findall(keep)
        sample_labels = lincs.meta.cell_iname[idx]
    elseif level == "lvl2"
        eligible = keep .& (lincs.meta.pert_type .== "trt_cp")
        n_profiles = countmap(lincs.meta.pert_id[eligible])
        frequent = Set(c for (c, n) in n_profiles if n > min_n)
        idx = findall(i -> eligible[i] && lincs.meta.pert_id[i] in frequent, eachindex(eligible))
        sample_labels = lincs.meta.pert_id[idx]
    else
        error("level must be lvl1 or lvl2, got $level")
    end
    class_names = unique(sample_labels)   # first-appearance order
    class_id = Dict(n => i for (i, n) in enumerate(class_names))
    return idx, Int[class_id[l] for l in sample_labels], class_names
end

# canonical split mapped to positions within idx (train, val, test)
function finetune_split(lincs::LincsData, idx::AbstractVector{<:Integer})
    pos = Dict(s => j for (j, s) in enumerate(idx))   # sample -> position in idx
    positions(v) = [pos[s] for s in v if haskey(pos, s)]
    return (
        train = positions(lincs.split.train),
        val = positions(lincs.split.val),
        test = positions(lincs.split.test),
    )
end
