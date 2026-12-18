# lvl3 finetune / baselines: Regressor / MLPRegressor trained with MSE on per-gene z, scored per gene within target (eval/lvl3.jl)

# per-drug model inputs (genes x drugs) of the reference profiles, as lvl1 / lvl2: transformer ETF (etf_scale) / RTF ranks;
# MLP baselines e* raw or z-scored (standardize, clip), r* rank features
function lvl3_inputs(cfg::Dict, task::Lvl3Task, lincs::LincsData)
    model_name = get(cfg, "model", "")
    if model_name in ("emlp", "rmlp")
        if model_name == "rmlp"
            return rank_features(gene_ranks(task.R, lincs.medians), task.R) .*
                   Float32(get(cfg, "input_scale", 1))
        end
        _flag(get(cfg, "standardize", false)) || return Matrix{Float32}(task.R)
        clip = Float32(get(cfg, "clip", 10))
        z_ref = (task.R .- lincs.gene_mean) ./ lincs.gene_sd
        # input_scale shrinks the z-scores (rank features have sd ~0.29)
        return (clip > 0 ? clamp.(z_ref, -clip, clip) : z_ref) .* Float32(get(cfg, "input_scale", 1))
    end
    return model_input(parse_input(cfg["input"]), task.R, lincs, cfg)
end

# per-gene mean / sd of the training wells: targets are z-scored with them, predictions mapped back
function lvl3_ystats(task::Lvl3Task, train)
    mu = vec(mean(view(task.Y, :, train); dims=2))
    sd = vec(std(view(task.Y, :, train); dims=2))
    sd[sd .< 1f-6] .= 1f0
    return (mu = Float32.(mu), sd = Float32.(sd))
end

# training batch of wells: drug inputs, target and plate ids, z-scored target profiles
function lvl3_batch(task::Lvl3Task, Xin, y_stats, wells)
    conds = task.well_cond[wells]
    return (
        x = Xin[:, task.cond_drug[conds]],
        target = task.cond_target[conds],
        plate = task.well_plate[wells],
        y = (task.Y[:, wells] .- y_stats.mu) ./ y_stats.sd,
    )
end

# condition predictions (genes x conds, raw scale), conditions grouped by drug so each drug is encoded once per chunk
function lvl3_predict(m, task::Lvl3Task, Xin, y_stats, conds; bs::Int = 100)
    Flux.testmode!(m)
    order = sortperm(task.cond_drug[conds])
    out = Matrix{Float32}(undef, size(task.Y, 1), length(conds))
    for start in 1:bs:length(order)
        chunk_conds = conds[order[start:min(end, start + bs - 1)]]
        drugs = unique(task.cond_drug[chunk_conds])
        pos = Dict(d => i for (i, d) in enumerate(drugs))
        drug_h = lvl3_drug(m, dev(Xin[:, drugs]))
        wells = reduce(vcat, [collect(cond_wells(task, c)) for c in chunk_conds])
        well_drug = [pos[task.cond_drug[task.well_cond[w]]] for w in wells]
        well_h = ndims(drug_h) == 3 ? drug_h[:, :, well_drug] : drug_h[:, well_drug]
        well_preds = Array(lvl3_head(
            m, well_h, dev(task.cond_target[task.well_cond[wells]]), dev(task.well_plate[wells]),
        )) .* y_stats.sd .+ y_stats.mu
        offset = 0
        for (j, c) in enumerate(chunk_conds)
            n_wells = length(cond_wells(task, c))
            out[:, order[start+j-1]] = vec(mean(view(well_preds, :, offset+1:offset+n_wells); dims=2))
            offset += n_wells
        end
    end
    Flux.trainmode!(m)
    return out
end

# training loop as train_classifier!: uniform training wells, periodic validation, best = highest validation score
# (mean over targets of the median per-gene Pearson), always runs max_steps; returns test scores of the final and best states
function train_regressor!(model, opt, task::Lvl3Task, Xin, y_stats, splits, base, cfg::Dict; lr_scale! = nothing)
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    micro = get(cfg, "micro_bs", 0)
    warmup = isnothing(lr_scale!) ? 0 : Int(get(cfg, "warmup_steps", 0))
    warmup > 0 && lr_scale!(1 / warmup)
    steps_per_epoch = div(length(splits.train), batch_size)
    eval_every = get(cfg, "eval_every", steps_per_epoch)
    rng = MersenneTwister(cfg["seed"])
    curve = NamedTuple[]
    best = (score = -Inf, step = 0)
    best_state = nothing
    step = 0
    losses = Float64[]
    t_start = time()
    while step < total_steps
        batch = lvl3_batch(task, Xin, y_stats, splits.train[rand(rng, 1:length(splits.train), batch_size)])
        batch_loss, grads = _lvl3_grad(model, dev(batch.x), dev(batch.target), dev(batch.plate), dev(batch.y), micro)
        Flux.update!(opt, model, grads)
        push!(losses, batch_loss)
        step += 1
        warmup > 0 && step < warmup && lr_scale!((step + 1) / warmup)
        (step % eval_every == 0 || step == total_steps) || continue
        val_score = score_summary(score_lvl3(task, splits.val,
                                             lvl3_predict(model, task, Xin, y_stats, splits.val; bs=batch_size)))
        epoch = step / steps_per_epoch
        push!(curve, (step = step, epoch = epoch, train = mean(losses), val_score = val_score))
        @printf("step %d (epoch %.2f) train %.4f val per-gene r %.4f | %.0f s\n",
                step, epoch, mean(losses), val_score, time() - t_start)
        flush(stdout)
        log_wandb(cfg, Dict(
            "step" => step, "epoch" => epoch, "train_loss" => mean(losses), "val_score" => val_score,
            "best_val_score" => max(best.score, val_score),
        ))
        losses = Float64[]
        if val_score > best.score
            best = (score = val_score, step = step)
            best_state = Flux.state(cpu(model))
        end
    end
    wall = time() - t_start
    # no scorable validation target: best = final
    if best_state === nothing
        best_state = Flux.state(cpu(model))
        best = (score = NaN, step = step)
    end
    p_final = lvl3_predict(model, task, Xin, y_stats, splits.test; bs=batch_size)
    final_state = Flux.state(cpu(model))
    Flux.loadmodel!(model, best_state)
    p_best = lvl3_predict(model, task, Xin, y_stats, splits.test; bs=batch_size)
    return (
        curve = curve, steps = step, wall = wall, best = best, final_state = final_state, best_state = best_state,
        p_final = p_final, p_best = p_best,
        s_final = score_lvl3(task, splits.test, p_final; base), s_best = score_lvl3(task, splits.test, p_best; base),
    )
end

# MSE gradient, optionally accumulated over micro-batches (same gradient as one pass)
function _lvl3_grad(model, x, target, plate, y, micro::Integer)
    batch_size = size(y, 2)
    chunk_loss(m, cols) = Flux.mse(m(selectdim(x, ndims(x), cols), target[cols], plate[cols]), y[:, cols])
    if micro <= 0 || micro >= batch_size
        res = Flux.withgradient(m -> chunk_loss(m, 1:batch_size), model)
        return res.val, res.grad[1]
    end
    loss_sum = 0f0
    grad = nothing
    for start in 1:micro:batch_size
        cols = start:min(start + micro - 1, batch_size)
        weight = Float32(length(cols) / batch_size)   # chunk share of the batch, so chunk losses sum to the batch mean
        res = Flux.withgradient(m -> chunk_loss(m, cols) * weight, model)
        loss_sum += res.val
        grad = isnothing(grad) ? res.grad[1] : Flux.Zygote.accum(grad, res.grad[1])
    end
    return loss_sum, grad
end

# shared setup as finetune() / baseline(): LINCS data -> lvl3 task, drug split (cfg split, 1-5), ID-only base for the drug part
function lvl3_setup(cfg::Dict, data::Union{Nothing,LincsData})
    lincs = isnothing(data) ? load_data(cfg["data_path"]) : data
    task = lvl3_task(lincs, cfg["lvl3_path"])
    split_idx = Int(get(cfg, "split", 1))
    splits = lvl3_split(task, split_idx)
    base = lvl3_linear_predict(Lvl3Linear(task, splits.train), task, splits.test, nothing)
    return lincs, task, split_idx, splits, base
end

# lvl3 finetune: same modes as finetune() (scratch / random / pretrained encoder), Regressor instead of Classifier
function finetune_lvl3(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    set_math!(cfg)
    seed = cfg["seed"]
    lr = Float64(cfg["lr"])
    mode = cfg["mode"]
    input = parse_input(cfg["input"])
    drop = Float64(cfg["drop_prob"])
    lincs, task, split_idx, splits, base = lvl3_setup(cfg, data)
    num_genes = size(task.Y, 1)
    obj_name = "none"
    if mode == "scratch"
        seed_all!(seed)
        enc = Encoder(
            input; n_genes=num_genes, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"],
            n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], drop_prob=drop, norm=cfg["norm"],
        )
    elseif mode in ("pretrained", "random")
        enc, pt_cfg, _ = load_encoder(cfg["ckpt"]; random=(mode == "random"), init_seed=get(cfg, "init_seed", 0))
        pt_cfg["input"] == cfg["input"] || error("checkpoint input $(pt_cfg["input"]) != finetune input $(cfg["input"])")
        cfg = merge(cfg, Dict("norm" => get(pt_cfg, "norm", "pre"), "etf_scale" => get(pt_cfg, "etf_scale", "raw")))
        enc = set_dropout(enc, drop)
        obj_name = pt_cfg["objective"]
        seed_all!(seed)
    else
        error("mode must be scratch, pretrained or random")
    end
    Xin = lvl3_inputs(cfg, task, lincs)
    y_stats = lvl3_ystats(task, splits.train)
    if mode == "scratch" && get(cfg, "init", "default") != "default"
        init_encoder!(enc, Symbol(cfg["init"]); seed, x_mean=Float64(mean(Xin)), x_sd=Float64(std(Xin)))
    end
    model = to_device(Regressor(
        enc, length(task.targets), length(task.plates);
        hidden_dim=get(cfg, "head_dim", cfg["hidden_dim"]), drop_prob=drop,
    ))
    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), Float64(get(cfg, "weight_decay", 0.0))), model)
    lr_scale!(factor) = Optimisers.adjust!(opt, lr * factor)
    name = get(
        cfg, "run_name",
        obj_name == "none" ? "$(mode)_$(cfg["input"])_lvl3" : "$(mode)_$(obj_name)_$(cfg["input"])_lvl3",
    )
    dir = run_dir(cfg, "finetune", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(split_idx)"))
    @printf("finetune %s | %s, split %s | train wells %d val %d test %d conditions | dir %s\n",
            name, task.name, task.seeds[split_idx], length(splits.train), length(splits.val), length(splits.test), dir)
    result = train_regressor!(model, opt, task, Xin, y_stats, splits, base, cfg; lr_scale!)
    return save_regression_run(
        dir, cfg, result, task, split_idx, splits,
        (name = name, input = cfg["input"], mode = mode, objective = obj_name),
    )
end

# lvl3 baselines: ids (target + plate means) / ridge / linear (baselines/linear_lvl3.jl) or emlp / rmlp (MLPRegressor);
# ref_input = "rank" gives ridge / linear the rank features of the reference profile (as rmlp) instead of raw expression
function baseline_lvl3(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    set_math!(cfg)
    model_name = cfg["model"]
    if model_name in ("ids", "ridge", "linear")
        lincs, task, split_idx, _, _ = lvl3_setup(cfg, data)
        ref_input = get(cfg, "ref_input", "raw")
        ref_input in ("raw", "rank") || error("ref_input must be raw or rank, got $ref_input")
        if ref_input == "rank"
            task = with_reference(task, rank_features(gene_ranks(task.R, lincs.medians), task.R))
        end
        linear_fit = lvl3_linear_baselines(task, split_idx)
        scores = score_lvl3(task, linear_fit.test, linear_fit.pred[model_name]; base=linear_fit.base)
        drug_score = model_name == "ids" ? NaN : score_summary(scores, "median_r_drug")
        row = (
            name = "$(model_name)$(ref_input == "rank" ? "_rank" : "")_lvl3",
            input = ref_input == "rank" ? "rtf" : "etf", mode = "baseline", objective = model_name,
            level = "lvl3", seed = cfg["seed"], split = task.seeds[split_idx], task = task.name, steps = 0,
            final_test = score_summary(scores), best_test = score_summary(scores),
            final_test_drug = drug_score, best_test_drug = drug_score,
            final_mse = score_summary(scores, "mse"), best_step = 0,
            best_val = model_name == "ridge" ? linear_fit.val[linear_fit.alpha] : NaN,
            alpha = model_name == "ridge" ? linear_fit.alpha : model_name == "linear" ? 0.0 : NaN,
            gpu = "cpu", job = get(ENV, "SLURM_JOB_ID", "local"), wall_s = 0, git = git_hash(), dir = "",
        )
        append_row(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), row)
        @printf("%-7s split %s | test per-gene r %.4f drug part %.4f mse %.4f%s\n",
                model_name, task.seeds[split_idx], row.final_test, row.final_test_drug, row.final_mse,
                model_name == "ridge" ? @sprintf(" (alpha %g)", linear_fit.alpha) : "")
        return [row]
    end
    model_name in ("emlp", "rmlp") || error("lvl3 baseline model must be ids, ridge, linear, emlp or rmlp, got $model_name")
    seed = cfg["seed"]
    lr = Float64(cfg["lr"])
    drop = Float64(get(cfg, "drop_prob", 0.0))
    weight_decay = Float64(get(cfg, "weight_decay", 0.0))
    lincs, task, split_idx, splits, base = lvl3_setup(cfg, data)
    num_genes = size(task.Y, 1)
    Xin = lvl3_inputs(cfg, task, lincs)
    y_stats = lvl3_ystats(task, splits.train)
    id_dim = Int(get(cfg, "id_dim", 64))   # size of the target and plate embeddings
    seed_all!(seed)
    # param_budget: constant width set so MLP + target / plate embeddings match a parameter count (e.g. the lvl3 transformer's)
    width = if haskey(cfg, "param_budget")
        mlp_width(
            num_genes + 2id_dim, num_genes, cfg["n_layers"],
            cfg["param_budget"] - id_dim * (length(task.targets) + length(task.plates)),
        )
    else
        get(cfg, "mlp_hidden_dim", 0)
    end
    sizes = mlp_sizes(num_genes + 2id_dim, num_genes, cfg["n_layers"], width; shape=get(cfg, "mlp_shape", "const"))
    model = to_device(MLPRegressor(
        Flux.Embedding(length(task.targets) => id_dim), Flux.Embedding(length(task.plates) => id_dim),
        mlp_model(sizes, drop),
    ))
    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), weight_decay), model)
    name = get(cfg, "run_name", "$(model_name)\
        $(model_name == "emlp" && _flag(get(cfg, "standardize", false)) ? "_z" : "")\
        $(haskey(cfg, "param_budget") ? "_pm" : "")_lvl3")
    dir = run_dir(cfg, "baseline", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(split_idx)"))
    @printf("baseline %s | %s, split %s | MLP %s (%d params) | lr %.3g | dir %s\n",
            name, task.name, task.seeds[split_idx], join(sizes, "-"), length(Flux.destructure(model)[1]), lr, dir)
    result = train_regressor!(model, opt, task, Xin, y_stats, splits, base, cfg)
    return save_regression_run(
        dir, cfg, result, task, split_idx, splits,
        (name = name, input = baseline_input_name(model_name), mode = "baseline", objective = model_name),
    )
end

# save states, test predictions and per-target scores, curve, config and the results row (results/finetune_lvl3.tsv)
function save_regression_run(dir::String, cfg::Dict, result, task::Lvl3Task, split_idx::Int, splits, row_head::NamedTuple)
    if get(cfg, "save_model", true)
        jldsave(joinpath(dir, "model.jld2"); final=result.final_state, best=result.best_state, config=cfg)
    end
    jldsave(
        joinpath(dir, "preds.jld2");
        preds_final=Float16.(result.p_final), preds_best=Float16.(result.p_best), test_conditions=splits.test,
        targets=task.targets, scores_final=result.s_final, scores_best=result.s_best,
    )
    write_curve(joinpath(dir, "curve.tsv"), result.curve)
    open(
        io -> TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool})),
        joinpath(dir, "config.toml"), "w",
    )
    score_of(x, k = "median_r") = score_summary(x, k)
    row = merge(row_head, (
        level = "lvl3", seed = cfg["seed"], split = task.seeds[split_idx], task = task.name, steps = result.steps,
        final_test = score_of(result.s_final), best_test = score_of(result.s_best),
        final_test_drug = score_of(result.s_final, "median_r_drug"),
        best_test_drug = score_of(result.s_best, "median_r_drug"),
        final_mse = score_of(result.s_final, "mse"), best_step = result.best.step,
        best_val = result.best.score, alpha = NaN, gpu = gpu_name(), job = get(ENV, "SLURM_JOB_ID", "local"),
        wall_s = round(Int, result.wall), git = git_hash(), dir = dir,
    ))
    append_row(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), row)
    log_wandb_summary(cfg, Dict(
        "final_test" => row.final_test, "best_test" => row.best_test, "best_test_drug" => row.best_test_drug,
    ))
    @printf("test per-gene r final %.4f best %.4f (step %d) | drug part final %.4f best %.4f | %.0f s\n",
            row.final_test, row.best_test, result.best.step, row.final_test_drug, row.best_test_drug, result.wall)
    return row
end
