# lvl3 scores: per-gene Pearson across test drugs within each target (raw and drug part), MSE, replicate ceiling of the drug part

# Pearson per gene (row) across samples (columns); NaN where either side is constant
function per_gene_r(Y::AbstractMatrix, P::AbstractMatrix)
    A = Float64.(Y) .- mean(Y; dims=2); B = Float64.(P) .- mean(P; dims=2)
    return vec(sum(A .* B; dims=2) ./ sqrt.(sum(abs2, A; dims=2) .* sum(abs2, B; dims=2)))
end

nanmedian(v) = (w = filter(!isnan, v); isempty(w) ? NaN : median(w))

# per target (>= min_test conditions): per-gene r on raw profiles and on the drug part (minus the ID-only baseline), MSE
function score_lvl3(t::Lvl3Task, conds, pred::AbstractMatrix; base::Union{Nothing,AbstractMatrix} = nothing, min_test::Integer = 20)
    Y = lvl3_truth(t, conds); tg = t.cond_target[conds]
    out = Dict{String,Any}[]
    for k in eachindex(t.targets)
        loc = findall(==(k), tg)
        length(loc) < min_test && continue
        r = per_gene_r(Y[:, loc], pred[:, loc])
        rd = isnothing(base) ? fill(NaN, length(r)) : per_gene_r(Y[:, loc] .- base[:, loc], pred[:, loc] .- base[:, loc])
        push!(out, Dict{String,Any}("target" => t.targets[k], "n" => length(loc), "r" => r, "r_drug" => rd,
                                    "median_r" => nanmedian(r), "median_r_drug" => nanmedian(rd),
                                    "mse" => mean(abs2, Float64.(Y[:, loc]) .- pred[:, loc])))
    end
    return out
end
score_summary(s, key = "median_r") = isempty(s) ? NaN : mean(x[key] for x in s)

# drug-part replicate ceiling per target and gene: wells minus their plate's training-well mean, alternating RNA-plate halves
function lvl3_drug_ceiling(t::Lvl3Task, s; min_test::Integer = 20)
    sp = lvl3_split(t, s); G = size(t.Y, 1)
    S = zeros(G, length(t.plates)); cnt = zeros(Int, length(t.plates))
    for w in sp.train
        S[:, t.well_plate[w]] .+= view(t.Y, :, w); cnt[t.well_plate[w]] += 1
    end
    halves = Dict{Int,Vector{Tuple{Vector{Float64},Vector{Float64}}}}()
    for c in sp.test
        ws = [w for w in cond_wells(t, c) if cnt[t.well_plate[w]] > 0]
        rnas = sort(unique(t.well_rna[ws]))
        length(rnas) < 2 && continue
        side = Dict(r => (k - 1) % 2 for (k, r) in enumerate(rnas))
        res(w) = Float64.(t.Y[:, w]) .- S[:, t.well_plate[w]] ./ cnt[t.well_plate[w]]
        a = mean(res(w) for w in ws if side[t.well_rna[w]] == 0); b = mean(res(w) for w in ws if side[t.well_rna[w]] == 1)
        push!(get!(halves, t.cond_target[c], []), (a, b))
    end
    out = Dict{String,Vector{Float64}}()
    for (k, h) in halves
        length(h) < min_test && continue
        r = per_gene_r(reduce(hcat, first.(h)), reduce(hcat, last.(h)))
        out[t.targets[k]] = sqrt.(max.(2 .* r ./ (1 .+ r), 0.0))
    end
    return out
end
