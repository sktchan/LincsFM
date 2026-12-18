# health checks of a pretrained encoder against its init checkpoint: activation spread, variance shares, weight change, pretext vs trivial

# flat Float64 vector of all trainable arrays
function _flat(m)
    arrays = [vec(Float64.(Array(x))) for x in Flux.trainables(m)]
    isempty(arrays) ? Float64[] : reduce(vcat, arrays)
end
_relchg(w, w0) = norm(w .- w0) / norm(w0)
# rms change of the seed-independent init entries (equal in b0 and br, two inits of different seeds: LayerNorm, zero biases)
function _detchg(b, b0, br)
    w, w0, wr = _flat(b), _flat(b0), _flat(br)
    same = w0 .== wr
    return any(same) ? norm(w[same] .- w0[same]) / sqrt(count(same)) : NaN
end
# named weight blocks: value and gene embeddings, then each transformer layer
_blocks(enc::Encoder) = vcat([("value", enc.value), ("gene", enc.gene)],
                             [("L$i", layer) for (i, layer) in enumerate(enc.layers.layers)])

# last-layer token-state stats streamed over batches: total / sample / gene / token x sample sums of squares (balanced two-way split),
# plus the share of rank-position means (ranks by x / median, the old RTF position axis)
function state_stats(enc::Encoder, Xin::AbstractMatrix, ranks::AbstractMatrix{<:Integer}; bs::Int = 50)
    model = eval_device(enc)
    D = embed_dim(enc)
    T, N = size(Xin)   # tokens x samples
    sample_means = zeros(Float64, D, N)   # mean over tokens, per sample
    gene_sums = zeros(Float64, D, T)      # sum over samples, per gene position
    rank_sums = zeros(Float64, D, T)      # sum over samples, per rank position
    h_sum = zeros(Float64, D)
    h_sq_sum = zeros(Float64, D)
    for start in 1:bs:N
        cols = start:min(start + bs - 1, N)
        h = Float64.(Array(token_states(model, dev(Xin[:, cols]))[end]))
        sample_means[:, cols] .= dropdims(mean(h, dims=2), dims=2)
        gene_sums .+= dropdims(sum(h, dims=3), dims=3)
        for (k, j) in enumerate(cols)
            rank_sums[:, ranks[:, j]] .+= h[:, :, k]
        end
        h_sum .+= vec(sum(h, dims=(2, 3)))
        h_sq_sum .+= vec(sum(h .^ 2, dims=(2, 3)))
    end
    # sums of squares per dim around the grand mean mu: sample = T sum_n (mean_t h - mu)^2, gene / rank = N sum_t (mean_n h - mu)^2
    mu = h_sum ./ (N * T)
    ss_total = h_sq_sum .- N * T .* mu .^ 2
    ss_sample = T .* vec(sum((sample_means .- mu) .^ 2, dims=2))
    ss_gene = N .* vec(sum((gene_sums ./ N .- mu) .^ 2, dims=2))
    ss_rank = N .* vec(sum((rank_sums ./ N .- mu) .^ 2, dims=2))
    ss_resid = ss_total .- ss_sample .- ss_gene
    ss_all = sum(ss_total)
    return (pool_sd = median(vec(std(sample_means, dims=2))), tok_sd = median(sqrt.(max.(ss_total, 0) ./ (N * T - 1))),
            frac_sample = sum(ss_sample) / ss_all, frac_gene = sum(ss_gene) / ss_all, frac_rank = sum(ss_rank) / ss_all,
            frac_tokxsmp = sum(ss_resid) / ss_all, var_tot = ss_all / (D * T * N), var_tokxsmp = sum(ss_resid) / (D * T * N))
end

# pretext value and trivial of a checkpoint from the run's log.tsv: init = step 0, best = its saved step, else the last row
function pretext_from_log(ckpt::AbstractString, extra::Dict)
    log_path = joinpath(dirname(ckpt), "log.tsv")
    isfile(log_path) || return NaN, NaN
    rows = [split(line, '\t') for line in readlines(log_path)]
    header = rows[1]
    rows = rows[2:end]
    isempty(rows) && return NaN, NaN
    col(k) = findfirst(==(k), header)
    target_step = if basename(ckpt) == "init"
        0
    elseif basename(ckpt) == "best"
        get(extra, "step", -1)
    else
        -1
    end
    row = if target_step >= 0
        something(findlast(x -> parse(Int, x[col("step")]) == target_step, rows), length(rows))
    else
        length(rows)
    end
    return parse(Float64, rows[row][col("val")]), parse(Float64, rows[row][col("trivial")])
end

function run_health(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    t_start = time()
    ckpt = String(rstrip(string(cfg["ckpt"]), '/'))
    name = string(get(cfg, "name", join(splitpath(ckpt)[end-2:end], "/")))
    n_health = get(cfg, "nh", 5000)
    batch_size = get(cfg, "probe_bs", 50)
    lincs = isnothing(data) ? load_data(cfg["data_path"]) : data
    val_samples = sort(shuffle(MersenneTwister(3), pretrain_split(lincs).val)[1:min(n_health, length(pretrain_split(lincs).val))])
    X_raw = lincs.X[:, val_samples]
    println("health subset: $(length(val_samples)) pretrain-val samples")

    # checkpoint, its run's init/ and an unrelated init (seed + 1) of the same arch and scheme
    is_ref = basename(ckpt) == "init"
    init_dir = joinpath(dirname(ckpt), "init")
    enc, pt_cfg, extra = load_encoder(ckpt)
    enc_init, _, _ = load_encoder(init_dir)
    seed = Int(pt_cfg["seed"])
    enc_other, _, _ = load_encoder(init_dir; random=true, init_seed=seed + 1)
    enc_rebuilt, _, _ = load_encoder(init_dir; random=true, init_seed=seed)
    rebuild = maximum(abs.(_flat(enc_rebuilt) .- _flat(enc_init)))
    @printf("init rebuild from seed %d: max |diff| vs saved init %.3g\n", seed, rebuild)
    input = parse_input(pt_cfg["input"])
    Xin = model_input(input, X_raw, lincs, pt_cfg)
    ranks = gene_ranks(X_raw, lincs.medians)
    lincs = nothing
    X_raw = nothing
    GC.gc()

    # relative change of each block from the saved init: trained, another seed's init (ref), seed-independent entries (det, rms)
    blocks, blocks_init, blocks_other = _blocks(enc), _blocks(enc_init), _blocks(enc_other)
    change = Dict(n => _relchg(_flat(b), _flat(b0)) for ((n, b), (_, b0)) in zip(blocks, blocks_init))
    ref_change = Dict(n => _relchg(_flat(b), _flat(b0)) for ((n, b), (_, b0)) in zip(blocks_other, blocks_init))
    det_change = Dict(n => _detchg(b, b0, br) for ((n, b), (_, b0), (_, br)) in zip(blocks, blocks_init, blocks_other))
    layer_names = ["L$i" for i in 1:length(enc.layers.layers)]
    last_layer = layer_names[end]

    fwd_start = time()
    stats = state_stats(enc, Xin, ranks; bs=batch_size)
    GC.gc()
    CUDA.functional() && CUDA.reclaim()
    stats_init = state_stats(enc_init, Xin, ranks; bs=batch_size)
    t_fwd = time() - fwd_start

    # pretext vs trivial (log.tsv, or pretext= / trivial= overrides)
    pretext_val, trivial_val = pretext_from_log(ckpt, extra)
    if haskey(cfg, "pretext")
        pretext_val = Float64(cfg["pretext"])
    end
    if haskey(cfg, "trivial")
        trivial_val = Float64(cfg["trivial"])
    end
    ratio = (isfinite(pretext_val) && isfinite(trivial_val)) ? pretext_val / trivial_val : NaN
    learned = if isnan(ratio)
        "na"
    elseif ratio < 0.97
        "yes"
    else
        "no"
    end

    # drug probe of the same name, if present
    probe_drug = NaN
    probe_path = joinpath(cfg["results_dir"], "probe.tsv")
    if isfile(probe_path)
        lines = [split(l, '\t') for l in readlines(probe_path)]
        col = findfirst(==("drug_h2_test"), lines[1])
        for fields in lines[2:end]
            if fields[1] == name
                probe_drug = parse(Float64, fields[col])
            end
        end
    end

    # verdict, rules checked in order; x_* = trained / init ratio
    x_pool, x_tok, x_tokxsmp, x_tot = (stats.pool_sd / stats_init.pool_sd, stats.tok_sd / stats_init.tok_sd,
                                       stats.var_tokxsmp / stats_init.var_tokxsmp, stats.var_tot / stats_init.var_tot)
    moved = maximum(change[l] for l in layer_names)
    frac_pos = max(stats.frac_gene, stats.frac_rank)
    verdict, verdict_note = if is_ref
        "reference", "init checkpoint (seed $seed)"
    elseif moved < 0.1
        "near_init", @sprintf("transformer weights moved %.3g < 0.1 of init", moved)
    elseif x_tokxsmp < 0.1 && frac_pos > 0.98
        "token_uniform_collapse", @sprintf("h_L position-constant (gene share %.3f rank share %.3f, tokxsmp var x%.3g init)",
                                           stats.frac_gene, stats.frac_rank, x_tokxsmp)
    elseif x_pool < 0.1
        "scale_collapse", @sprintf("pooled sd x%.3g init", x_pool)
    elseif x_pool > 1000
        "scale_blowup", @sprintf("pooled sd x%.3g init", x_pool)
    elseif learned == "no"
        "pretext_not_learned", @sprintf("pretext %.4g / trivial %.4g = %.3f >= 0.97", pretext_val, trivial_val, ratio)
    else
        "healthy", learned == "na" ? "no trivial baseline" : @sprintf("pretext %.3f of trivial", ratio)
    end
    if x_tot > 100
        verdict_note *= @sprintf("; h_L variance x%.3g init", x_tot)
    end

    row = (name = name, input = pt_cfg["input"], objective = pt_cfg["objective"], verdict = verdict, pool_drug_test = probe_drug,
           pool_sd_med = stats.pool_sd, pool_sd_x_init = x_pool, tok_sd_med = stats.tok_sd, tok_sd_x_init = x_tok,
           frac_sample = stats.frac_sample, frac_gene = stats.frac_gene, frac_rank = stats.frac_rank,
           frac_tokxsmp = stats.frac_tokxsmp, var_tokxsmp = stats.var_tokxsmp, var_tokxsmp_x_init = x_tokxsmp,
           var_tot_x_init = x_tot, chg_value = change["value"], chg_gene = change["gene"], chg_L1 = change["L1"],
           chg_L2 = change[last_layer], ref_L1 = ref_change["L1"], ref_L2 = ref_change[last_layer],
           det_value = det_change["value"], det_L1 = det_change["L1"], det_L2 = det_change[last_layer],
           init_seed = seed, step = get(extra, "step", -1), pretext = pretext_val, trivial = trivial_val,
           pretext_ratio = ratio, pretext_learned = learned, n_val = length(val_samples),
           verdict_note = verdict_note * @sprintf("; fwd %.0fs total %.0fs", t_fwd, time() - t_start), ckpt = ckpt)
    append_row(joinpath(cfg["results_dir"], "health.tsv"), row)
    println(join(["$k=$(v isa AbstractFloat ? @sprintf("%.4g", v) : v)" for (k, v) in pairs(row)], " | "))
    println("appended to ", joinpath(cfg["results_dir"], "health.tsv"))
    return row
end
