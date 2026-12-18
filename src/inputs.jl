# inputs: ETF = expression values, RTF = rank of each gene by x / gene median (rank 1 = highest); both kept in gene order

abstract type Input end
struct ETF <: Input end
struct RTF <: Input end

function parse_input(input::AbstractString)
    if input == "etf"
        ETF()
    elseif input == "rtf"
        RTF()
    else
        error("input must be etf or rtf, got $input")
    end
end

input_name(::ETF) = "etf"
input_name(::RTF) = "rtf"

# rank of gene g in sample j (gene order); ties keep gene order, as sortperm in the original rank_genes
function gene_ranks(X::AbstractMatrix{<:Real}, medians::AbstractVector{<:Real})
    num_genes, num_samples = size(X)
    ranks = Matrix{Int32}(undef, num_genes, num_samples)
    scaled = Vector{Float32}(undef, num_genes)
    perm = Vector{Int}(undef, num_genes)   # genes from highest to lowest scaled value
    @inbounds for j in 1:num_samples
        @. scaled = X[:, j] / medians
        sortperm!(perm, scaled, rev=true)
        for r in 1:num_genes
            ranks[perm[r], j] = Int32(r)
        end
    end
    return ranks
end

# model input for one set of columns
encode_input(::ETF, X, medians) = Matrix{Float32}(X)
encode_input(::RTF, X, medians) = gene_ranks(X, medians)

# model input of raw columns X: ETF scaled by cfg etf_scale, RTF gene ranks
function model_input(input::Input, X, lincs, cfg::AbstractDict)
    if input isa RTF
        gene_ranks(X, lincs.medians)
    else
        etf_scale(X, lincs, get(cfg, "etf_scale", "raw"))
    end
end

# rank baseline features as the original rmlp/rlog: (n_detected + 1 - rank) / n_genes for detected genes (x > 0), else 0
function rank_features(R::AbstractMatrix{<:Integer}, X::AbstractMatrix{<:Real})
    num_genes = size(R, 1)
    n_detected = vec(sum(X .> 0, dims=1))   # detected genes per sample
    return Float32.(ifelse.(
        (R .<= n_detected') .& (X .> 0),
        (n_detected' .+ 1 .- R) ./ num_genes,
        0,
    ))
end
