# lvl3 scores: per-gene Pearson across test drugs within each target (raw, drug part, plate-adjusted), MSE, replicate ceilings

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

# plate design of conditions: share of each condition's wells on each plate, with intercept (keep filters the wells)
function plate_design(t::Lvl3Task, conds; keep = w -> true)
    ws = [[w for w in cond_wells(t, c) if keep(w)] for c in conds]; pl = sort(unique(t.well_plate[reduce(vcat, ws)]))
    X = zeros(length(conds), length(pl) + 1); X[:, 1] .= 1
    for (j, w) in enumerate(ws), x in w
        X[j, 1 + searchsortedfirst(pl, t.well_plate[x])] += 1 / length(w)
    end
    return X
end
plate_residual(A::AbstractMatrix, X::AbstractMatrix) = Float64.(A) * (I - X * pinv(X))   # genes x conditions, plate regressed out per gene

# plate-adjusted scores per target: truth and prediction each regressed on the plate design of the scored conditions, then per-gene
# Pearson (partial correlation given plate) and R2. replicated = true keeps conditions with wells on >= 2 RNA plates and adds the
# replicate ceiling (halves by alternating RNA plates, each regressed on its own plate design); targets need min_df residual df
function score_lvl3_plate(t::Lvl3Task, conds, pred::AbstractMatrix; replicated::Bool = true, min_test::Integer = 20, min_df::Integer = 20)
    Y = lvl3_truth(t, conds); tg = t.cond_target[conds]; out = Dict{String,Any}[]
    side(c, w) = (findfirst(==(t.well_rna[w]), sort(unique(t.well_rna[cond_wells(t, c)]))) - 1) % 2
    nrna = [length(unique(t.well_rna[cond_wells(t, c)])) for c in conds]
    for k in eachindex(t.targets)
        loc = findall((tg .== k) .& (replicated ? nrna .>= 2 : trues(length(conds))))
        length(loc) < min_test && continue
        X = plate_design(t, conds[loc]); df = length(loc) - rank(X)
        df < min_df && continue
        ceil = NaN
        if replicated
            XA = plate_design(t, conds[loc]; keep = w -> side(t.well_cond[w], w) == 0); XB = plate_design(t, conds[loc]; keep = w -> side(t.well_cond[w], w) == 1)
            length(loc) - max(rank(XA), rank(XB)) < min_df && continue
            half(s) = reduce(hcat, [vec(mean(Float64.(t.Y[:, [w for w in cond_wells(t, c) if side(c, w) == s]]); dims=2)) for c in conds[loc]])
            r = per_gene_r(plate_residual(half(0), XA), plate_residual(half(1), XB))
            ceil = nanmedian(sqrt.(max.(2 .* r ./ (1 .+ r), 0.0)))
        end
        Yr = plate_residual(Y[:, loc], X); Pr = plate_residual(pred[:, loc], X); r = per_gene_r(Yr, Pr)
        r2 = vec(1 .- sum(abs2, Yr .- Pr; dims=2) ./ sum(abs2, Yr; dims=2))
        push!(out, Dict{String,Any}("target" => t.targets[k], "n" => length(loc), "df" => df, "r_plate" => r, "median_r_plate" => nanmedian(r),
                                    "median_r2_plate" => nanmedian(r2), "ceiling_plate" => ceil))
    end
    return out
end
