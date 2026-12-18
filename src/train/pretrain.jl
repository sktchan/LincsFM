# pretraining loop for every objective and input

function pretrain(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    set_math!(cfg)
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    eval_every = get(cfg, "eval_every", 1000)
    max_val = get(cfg, "max_val_samples", 5000)
    weight_decay = Float64(get(cfg, "weight_decay", 0.0))
    clip = Float64(get(cfg, "clip", 1.0))
    input = parse_input(cfg["input"])
    objective = objective_from(cfg)
    lincs = isnothing(data) ? load_data(cfg["data_path"]) : data
    num_genes = n_genes(lincs)
    splits = pretrain_split(lincs)
    X_train = lincs.X[:, splits.train]
    n_val = min(max_val, length(splits.val))
    X_val = lincs.X[:, splits.val[1:n_val]]

    # per-gene train stats (erecon target)
    mu_g = vec(mean(X_train, dims=2))
    sd_g = max.(vec(std(X_train, dims=2)), 1f-6)
    # global stats of the ETF model input (tok_norm init)
    x_mean, x_sd = if cfg["etf_scale"] == "raw"
        (Float64(mean(X_train)), Float64(std(X_train)))
    else
        x_scaled = etf_scale(X_train, lincs, cfg["etf_scale"])
        (Float64(mean(x_scaled)), Float64(std(x_scaled)))
    end
    ctx0 = (G = num_genes, medians = lincs.medians, mu_g = mu_g, sd_g = sd_g, input = input)

    # model: encoder + objective heads, built right after the seed
    seed_all!(seed)
    enc = Encoder(
        input; n_genes=num_genes, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], drop_prob=Float64(cfg["drop_prob"]), norm=cfg["norm"],
    )
    scheme = Symbol(get(cfg, "init", string(init_scheme(objective))))
    init_encoder!(enc, scheme; seed, x_mean, x_sd)
    heads = make_heads(objective, cfg["embed_dim"], cfg["hidden_dim"], num_genes)
    model = (encoder = enc, heads = heads)

    name = "$(cfg["objective"])_$(cfg["input"])"
    dir = run_dir(cfg, "pretrain", get(cfg, "run_name", name))
    cfg = merge(cfg, Dict("wandb_name" => "$(get(cfg, "run_name", name))_s$(seed)"))
    extra = Dict{String,Any}(
        "n_genes" => num_genes, "init_scheme" => string(scheme), "x_mean" => x_mean, "x_sd" => x_sd,
        "git" => git_hash(), "gpu" => gpu_name(),
    )
    save_checkpoint(joinpath(dir, "init"), enc, cfg; heads, extra)
    norms = channel_norms(enc, model_input(input, X_train[:, 1:batch_size], lincs, cfg))
    @printf("pretrain %s | init %s: gene %.3f value %.3f mask %.3f | train %d val %d (eval on %d) | dir %s\n",
            name, scheme, norms.gene, norms.value, norms.mask, length(splits.train), length(splits.val), n_val, dir)
    flush(stdout)

    model = to_device(model)
    teacher = uses_teacher(objective) ? Flux.testmode!(deepcopy(model.encoder)) : nothing
    opt = Flux.setup(
        OptimiserChain(ClipNorm(clip), Optimisers.AdamW(Float64(cfg["lr"]), (0.9, 0.999), weight_decay)),
        model,
    )
    warmup = max(1, div(total_steps, 10))

    # fixed val masks and inputs; same masks for ETF and RTF
    hide_val = hide_mask(num_genes, n_val, objective.mask_ratio, MersenneTwister(1001))
    xin_val = model_input(input, X_val, lincs, cfg)
    zero_mse = objective isa ERecon ? Float64(mean(abs2, ((X_val .- mu_g) ./ sd_g)[hide_val])) : NaN
    ctx = merge(ctx0, (zero_mse = zero_mse,))
    trivial = trivial_loss(objective, ctx)

    # val loss as the mean over hidden tokens, with per-gene / per-rank / per-sample sums (diag_*.jld2)
    ranks_val = gene_ranks(X_val, lincs.medians)
    function val_eval()
        Flux.testmode!(model)
        sums = new_diag(num_genes, n_val)
        for start in 1:batch_size:n_val
            val_cols = start:min(start + batch_size - 1, n_val)
            tgt = targets(objective, input, X_val[:, val_cols], xin_val[:, val_cols], hide_val[:, val_cols], ctx)
            stats = token_stats(
                objective, input, model, dev(xin_val[:, val_cols]), hide_val[:, val_cols], map(dev, tgt); teacher,
            )
            add_diag!(sums, stats, tgt.idx, val_cols, ranks_val, num_genes)
        end
        Flux.trainmode!(model)
        return sum(sums["gene_loss"]) / sum(sums["gene_n"]), sums
    end
    # per-eval scale checks: pooled sd of the downstream encoder, raw teacher target sd (lrecon)
    xin_sd = xin_val[:, 1:min(n_val, 1000)]
    function scale_stats()
        Flux.testmode!(model)
        scales = (
            pool_sd = pooled_sd(_ckpt_encoder(model, teacher), xin_sd, batch_size),
            tgt_raw_sd = isnothing(teacher) ? NaN :
                teacher_raw_sd(teacher, dev(xin_val[:, 1:min(n_val, batch_size)])),
        )
        Flux.trainmode!(model)
        return scales
    end
    val_idx = splits.val[1:n_val]

    println("model on $(gpu_name()) ($(CUDA.math_mode()) $(CUDA.math_precision())), first eval")
    flush(stdout)
    run_log = pretrain_log(dir, cfg)
    hide_rng = MersenneTwister(seed + 1000)    # hidden genes (shared by ETF and RTF)
    batch_rng = MersenneTwister(seed + 3000)   # batch order (shared by ETF and RTF)
    perm = randperm(batch_rng, size(X_train, 2))
    pos = 1
    best = Inf
    step = 0
    t_start = time()
    sums_val = nothing
    val0, sums0 = val_eval()
    save_diag(joinpath(dir, "diag_init.jld2"), sums0, 0, val_idx)
    log_eval!(run_log, 0, NaN, val0, trivial, 0.0, 0.0; extra=merge((lr = 0.0,), scale_stats()))
    while step < total_steps
        losses = Float64[]
        grad_max = 0.0
        for _ in 1:min(eval_every, total_steps - step)
            # reshuffle once the permutation runs out
            if pos + batch_size - 1 > length(perm)
                perm = randperm(batch_rng, size(X_train, 2))
                pos = 1
            end
            cols = perm[pos:pos+batch_size-1]
            pos += batch_size
            X_batch = X_train[:, cols]
            xin = model_input(input, X_batch, lincs, cfg)
            hide = hide_mask(num_genes, batch_size, objective.mask_ratio, hide_rng)
            tgt = map(dev, targets(objective, input, X_batch, xin, hide, ctx))
            x = dev(xin)
            step += 1
            Optimisers.adjust!(opt, cosine_lr(step, total_steps, Float64(cfg["lr"]), warmup))
            batch_loss, grads = Flux.withgradient(m -> pretext_loss(objective, input, m, x, hide, tgt; teacher), model)
            isfinite(batch_loss) || error("non-finite loss at step $step")
            grad_max = max(grad_max, grad_norm(grads[1]))
            Flux.update!(opt, model, grads[1])
            isnothing(teacher) || ema_update!(teacher, model.encoder, objective.tau)
            push!(losses, batch_loss)
        end
        val_loss, sums_val = val_eval()
        log_eval!(
            run_log, step, mean(losses), val_loss, trivial, grad_max, time() - t_start;
            extra=merge((lr = cosine_lr(step, total_steps, Float64(cfg["lr"]), warmup),), scale_stats()),
        )
        if val_loss < best
            best = val_loss
            save_diag(joinpath(dir, "diag_best.jld2"), sums_val, step, val_idx)
            save_checkpoint(joinpath(dir, "best"), _ckpt_encoder(model, teacher), cfg;
                            heads=model.heads, extra=merge(extra, Dict("step" => step)))
        end
    end
    save_diag(joinpath(dir, "diag_final.jld2"), sums_val, step, val_idx)
    save_checkpoint(
        joinpath(dir, "final"), _ckpt_encoder(model, teacher), cfg; heads=model.heads,
        extra=merge(extra, Dict("step" => step, "s_per_step" => (time() - t_start) / max(step, 1))),
    )
    if !isnothing(teacher)
        save_checkpoint(joinpath(dir, "final_student"), model.encoder, cfg; heads=model.heads, extra=extra)
    end
    final_dir = joinpath(dir, "final")
    @printf("done %s: best val %.4f (trivial %.4f), %.3f s/step, final ckpt %s\n",
            name, best, trivial, (time() - t_start) / max(step, 1), final_dir)
    ckpt_name = get(cfg, "run_name", name) * (seed == 1 ? "" : "_s$seed")
    pointer_path = ckpt_pointer(cfg["results_dir"], ckpt_name)
    mkpath(dirname(pointer_path))
    write(pointer_path, final_dir)
    println("checkpoint pointer $pointer_path (ckpt=@$ckpt_name)")
    model = nothing
    teacher = nothing
    opt = nothing
    GC.gc()
    CUDA.functional() && CUDA.reclaim()
    post_eval(cfg, final_dir, "$(get(cfg, "run_name", name))_s$seed", lincs)
    close_log!(run_log)
    return final_dir
end

# frozen lvl2 probe and health check of a finished pretrain checkpoint (cfg probe / health = false skips); failures only warn
function post_eval(cfg::Dict, ckpt_dir::AbstractString, name::AbstractString, lincs::LincsData)
    for (key, run_check) in (("probe", run_probe), ("health", run_health))
        get(cfg, key, true) || continue
        try
            row = run_check(merge(cfg, Dict{String,Any}("ckpt" => ckpt_dir, "name" => name)); data=lincs)
            if key == "probe"
                log_wandb(cfg, Dict(
                    "probe_drug_h2" => row.drug_h2_test,
                    "probe_drug_clc_h2" => row.drug_clc_h2_test,
                    "probe_cell_h2" => row.cell_h2_test,
                ))
            end
            key == "health" && log_wandb(cfg, Dict("health_verdict" => row.verdict))
        catch e
            @warn "$key failed for $ckpt_dir" exception=(e, catch_backtrace())
        end
    end
end

# the encoder that downstream uses: the EMA teacher for objectives with a teacher, else the student
_ckpt_encoder(model, teacher) = isnothing(teacher) ? model.encoder : teacher
