# pretraining diagnostics on the fixed val set: per hidden token loss (and extras), summed per gene, per rank and per sample

# per hidden token stats (cpu vectors over tgt.idx); loss averages to pretext_loss
function token_stats(o::MLM, input::Input, model, x, hide, tgt; teacher = nothing)
    h = encode(model.encoder, x, hide, hide_what(o, input))
    logits = model.heads.cls(hidden_tokens(h, tgt.idx))
    onehot_y = Flux.onehotbatch(tgt.y, 1:size(logits, 1))
    logp = logsoftmax(logits; dims=1)
    loss = -vec(sum(logp .* onehot_y; dims=1))
    correct = vec(sum(logits .* onehot_y; dims=1)) .>= vec(maximum(logits; dims=1))
    stats = (loss = Array(loss), correct = Array(Float32.(correct)))
    # ETF classes are ranks: abs error of the expected rank
    if input isa ETF
        expected_rank = vec(sum(exp.(logp) .* Float32.(dev(collect(1:size(logits, 1)))); dims=1))
        stats = merge(stats, (rank_abserr = Array(abs.(expected_rank .- Float32.(tgt.y))),))
    end
    return stats
end

function token_stats(o::ERecon, input::Input, model, x, hide, tgt; teacher = nothing)
    h = encode(model.encoder, x, hide, :value)
    pred = Array(vec(model.heads.reg(hidden_tokens(h, tgt.idx))))
    z = Array(tgt.z)
    return (loss = (pred .- z) .^ 2, pred = pred, z = z)
end

function token_stats(o::LRecon, input::Input, model, x, hide, tgt; teacher = nothing)
    target_states = hidden_tokens(teacher_targets(teacher, x), tgt.idx)
    pred_states = model.heads.dec(hidden_tokens(encode(model.encoder, x, hide, :value), tgt.idx))
    cos_sim = vec(
        sum(pred_states .* target_states; dims=1) ./
        (sqrt.(sum(pred_states .^ 2; dims=1)) .* sqrt.(sum(target_states .^ 2; dims=1)) .+ 1f-6)
    )
    return (loss = Array(1f0 .- cos_sim),)
end

# sums per gene, per rank (rank of the gene in the sample by x / median, both inputs) and per sample
function new_diag(num_genes::Int, n_samples::Int)
    zero_vec(k) = zeros(Float64, k)
    return Dict{String,Any}(
        "gene_n" => zero_vec(num_genes),
        "rank_n" => zero_vec(num_genes),
        "sample_n" => zero_vec(n_samples),
        "gene_loss" => zero_vec(num_genes),
        "rank_loss" => zero_vec(num_genes),
        "sample_loss" => zero_vec(n_samples),
    )
end

# hidden token j sits at linear index li of the genes x batch hide mask: gene g of sample s, with rank r
function add_diag!(
    sums::Dict, stats::NamedTuple, idx::AbstractVector, cols::AbstractVector{<:Integer},
    ranks::AbstractMatrix, num_genes::Int,
)
    for (j, li) in enumerate(idx)
        g = mod1(li, num_genes)
        s = cols[div(li - 1, num_genes) + 1]
        r = ranks[g, s]
        sums["gene_n"][g] += 1
        sums["rank_n"][r] += 1
        sums["sample_n"][s] += 1
        sums["gene_loss"][g] += stats.loss[j]
        sums["rank_loss"][r] += stats.loss[j]
        sums["sample_loss"][s] += stats.loss[j]
        for key in keys(stats)
            key in (:loss, :pred, :z) && continue
            value = stats[key][j]
            get!(sums, "gene_$key", zeros(num_genes))[g] += value
            get!(sums, "rank_$key", zeros(num_genes))[r] += value
        end
        # erecon: sums for per-gene R2 / correlation (trivial predict-zero = gene_z2)
        if haskey(stats, :pred)
            p = stats.pred[j]
            y = stats.z[j]
            get!(sums, "gene_p", zeros(num_genes))[g] += p
            get!(sums, "gene_p2", zeros(num_genes))[g] += p^2
            get!(sums, "gene_z", zeros(num_genes))[g] += y
            get!(sums, "gene_z2", zeros(num_genes))[g] += y^2
            get!(sums, "gene_pz", zeros(num_genes))[g] += p * y
            get!(sums, "rank_z2", zeros(num_genes))[r] += y^2
        end
    end
    return sums
end

save_diag(path::String, D::Dict, step::Int, val_idx) = jldsave(path; step, val_sample_idx=collect(val_idx), sums=D)

# median over features of the across-sample sd of the mean-pooled last layer (unmasked; caller sets testmode)
function pooled_sd(enc, xin, batch_size::Int)
    pooled = reduce(hcat, [
        Array(meanpool(encode(enc, dev(xin[:, c]))))
        for c in Iterators.partition(1:size(xin, 2), batch_size)
    ])
    return Float64(median(vec(std(pooled; dims=2))))
end

# lrecon: median across-sample sd of the raw (unnormalised) layer-averaged teacher states
function teacher_raw_sd(teacher, x)
    layer_states = run_layers(teacher, tokens(teacher, x); states=true)
    mean_state = Array(sum(layer_states) ./ Float32(length(layer_states)))
    return Float64(median(vec(std(mean_state; dims=3))))
end
