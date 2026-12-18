# lvl3 scores: per-gene Pearson across test drugs within each target (raw, drug part, plate-adjusted), MSE, replicate ceilings

# Pearson per gene (row) across samples (columns); NaN where either side is constant
function per_gene_r(Y::AbstractMatrix, P::AbstractMatrix)
    Y_c = Float64.(Y) .- mean(Y; dims=2)
    P_c = Float64.(P) .- mean(P; dims=2)
    # r_g = sum_j Y_c[g, j] P_c[g, j] / sqrt(sum_j Y_c[g, j]^2 * sum_j P_c[g, j]^2)
    return vec(sum(Y_c .* P_c; dims=2) ./ sqrt.(sum(abs2, Y_c; dims=2) .* sum(abs2, P_c; dims=2)))
end

function nanmedian(v)
    vals = filter(!isnan, v)
    isempty(vals) ? NaN : median(vals)
end

# per target (>= min_test conditions): per-gene r on raw profiles and on the drug part (minus the ID-only baseline), MSE
function score_lvl3(
    task::Lvl3Task, conds, pred::AbstractMatrix; base::Union{Nothing,AbstractMatrix} = nothing, min_test::Integer = 20,
)
    truth = lvl3_truth(task, conds)
    cond_targets = task.cond_target[conds]
    out = Dict{String,Any}[]
    for k in eachindex(task.targets)
        in_target = findall(==(k), cond_targets)
        length(in_target) < min_test && continue
        r = per_gene_r(truth[:, in_target], pred[:, in_target])
        r_drug = if isnothing(base)
            fill(NaN, length(r))
        else
            per_gene_r(truth[:, in_target] .- base[:, in_target], pred[:, in_target] .- base[:, in_target])
        end
        push!(out, Dict{String,Any}(
            "target" => task.targets[k], "n" => length(in_target), "r" => r, "r_drug" => r_drug,
            "median_r" => nanmedian(r), "median_r_drug" => nanmedian(r_drug),
            "mse" => mean(abs2, Float64.(truth[:, in_target]) .- pred[:, in_target]),
        ))
    end
    return out
end
score_summary(scores, key = "median_r") = isempty(scores) ? NaN : mean(x[key] for x in scores)

# drug-part replicate ceiling per target and gene: wells minus their plate's training-well mean, alternating RNA-plate halves
function lvl3_drug_ceiling(task::Lvl3Task, split_id; min_test::Integer = 20)
    splits = lvl3_split(task, split_id)
    num_genes = size(task.Y, 1)
    plate_sums = zeros(num_genes, length(task.plates))
    plate_n = zeros(Int, length(task.plates))
    for w in splits.train
        plate_sums[:, task.well_plate[w]] .+= view(task.Y, :, w)
        plate_n[task.well_plate[w]] += 1
    end
    halves = Dict{Int,Vector{Tuple{Vector{Float64},Vector{Float64}}}}()   # target -> (half a, half b) per condition
    for c in splits.test
        wells = [w for w in cond_wells(task, c) if plate_n[task.well_plate[w]] > 0]
        rnas = sort(unique(task.well_rna[wells]))
        length(rnas) < 2 && continue
        side = Dict(r => (k - 1) % 2 for (k, r) in enumerate(rnas))   # RNA plates alternate between the two halves
        resid(w) = Float64.(task.Y[:, w]) .- plate_sums[:, task.well_plate[w]] ./ plate_n[task.well_plate[w]]
        half_a = mean(resid(w) for w in wells if side[task.well_rna[w]] == 0)
        half_b = mean(resid(w) for w in wells if side[task.well_rna[w]] == 1)
        push!(get!(halves, task.cond_target[c], []), (half_a, half_b))
    end
    out = Dict{String,Vector{Float64}}()
    for (k, half_pairs) in halves
        length(half_pairs) < min_test && continue
        r = per_gene_r(reduce(hcat, first.(half_pairs)), reduce(hcat, last.(half_pairs)))
        # Spearman-Brown: split-half r -> full reliability 2r / (1 + r); the ceiling on r is its square root
        out[task.targets[k]] = sqrt.(max.(2 .* r ./ (1 .+ r), 0.0))
    end
    return out
end

# plate design of conditions: share of each condition's wells on each plate, with intercept (keep filters the wells)
function plate_design(task::Lvl3Task, conds; keep = w -> true)
    kept_wells = [[w for w in cond_wells(task, c) if keep(w)] for c in conds]
    plates = sort(unique(task.well_plate[reduce(vcat, kept_wells)]))
    X = zeros(length(conds), length(plates) + 1)
    X[:, 1] .= 1
    # row j: share of condition j's kept wells w on each plate
    for (j, w) in enumerate(kept_wells), x in w
        X[j, 1 + searchsortedfirst(plates, task.well_plate[x])] += 1 / length(w)
    end
    return X
end
# A (I - X X^+): genes x conditions, plate regressed out per gene
plate_residual(A::AbstractMatrix, X::AbstractMatrix) = Float64.(A) * (I - X * pinv(X))

# plate-adjusted scores per target: truth and prediction each regressed on the plate design of the scored conditions, then per-gene
# Pearson (partial correlation given plate) and R2. replicated = true keeps conditions with wells on >= 2 RNA plates and adds the
# replicate ceiling (halves by alternating RNA plates, each regressed on its own plate design); targets need min_df residual df
function score_lvl3_plate(
    task::Lvl3Task, conds, pred::AbstractMatrix;
    replicated::Bool = true, min_test::Integer = 20, min_df::Integer = 20,
)
    truth = lvl3_truth(task, conds)
    cond_targets = task.cond_target[conds]
    out = Dict{String,Any}[]
    # half (0 or 1) of well w of condition c: RNA plates of the condition alternate
    side(c, w) = (findfirst(==(task.well_rna[w]), sort(unique(task.well_rna[cond_wells(task, c)]))) - 1) % 2
    n_rna = [length(unique(task.well_rna[cond_wells(task, c)])) for c in conds]
    for k in eachindex(task.targets)
        in_target = findall((cond_targets .== k) .& (replicated ? n_rna .>= 2 : trues(length(conds))))
        length(in_target) < min_test && continue
        X = plate_design(task, conds[in_target])
        df = length(in_target) - rank(X)
        df < min_df && continue
        ceiling = NaN
        if replicated
            X_a = plate_design(task, conds[in_target]; keep = w -> side(task.well_cond[w], w) == 0)
            X_b = plate_design(task, conds[in_target]; keep = w -> side(task.well_cond[w], w) == 1)
            length(in_target) - max(rank(X_a), rank(X_b)) < min_df && continue
            # genes x conditions: mean of each condition's wells in half s
            half_means(s) = reduce(hcat, [
                vec(mean(Float64.(task.Y[:, [w for w in cond_wells(task, c) if side(c, w) == s]]); dims=2))
                for c in conds[in_target]
            ])
            r = per_gene_r(plate_residual(half_means(0), X_a), plate_residual(half_means(1), X_b))
            ceiling = nanmedian(sqrt.(max.(2 .* r ./ (1 .+ r), 0.0)))   # Spearman-Brown, as lvl3_drug_ceiling
        end
        truth_resid = plate_residual(truth[:, in_target], X)
        pred_resid = plate_residual(pred[:, in_target], X)
        r = per_gene_r(truth_resid, pred_resid)
        r2 = vec(1 .- sum(abs2, truth_resid .- pred_resid; dims=2) ./ sum(abs2, truth_resid; dims=2))
        push!(out, Dict{String,Any}(
            "target" => task.targets[k], "n" => length(in_target), "df" => df, "r_plate" => r,
            "median_r_plate" => nanmedian(r), "median_r2_plate" => nanmedian(r2), "ceiling_plate" => ceiling,
        ))
    end
    return out
end
