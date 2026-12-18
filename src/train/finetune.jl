# end-to-end finetuning on lvl1 (cell line) or lvl2 (drug); mode scratch (T0), random (T1) or pretrained (T2)

function finetune(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    cfg["level"] == "lvl3" && return finetune_lvl3(cfg; data)   # regression on the lvl3 index (train/regress.jl)
    set_math!(cfg)
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    lr = Float64(cfg["lr"])
    mode = cfg["mode"]
    input = parse_input(cfg["input"])
    level = cfg["level"]
    drop = Float64(cfg["drop_prob"])
    micro = get(cfg, "micro_bs", 0)
    lincs = isnothing(data) ? load_data(cfg["data_path"]) : data
    idx, y, class_names = labels(lincs, level)
    splits = finetune_split(lincs, idx)
    num_genes = n_genes(lincs)
    n_classes = length(class_names)

    # model; a pretrained / random encoder keeps its pretraining norm and ETF input scaling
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

    X_train, X_val, X_test = finetune_inputs(cfg, lincs, idx, splits)
    # scratch encoder init scheme (default, or tok_norm as in erecon / lrecon pretraining, with the train input's global mean / sd)
    if mode == "scratch" && get(cfg, "init", "default") != "default"
        init_encoder!(enc, Symbol(cfg["init"]); seed, x_mean=Float64(mean(X_train)), x_sd=Float64(std(X_train)))
    end
    y_train, y_val, y_test = y[splits.train], y[splits.val], y[splits.test]
    model = Classifier(enc, n_classes; hidden_dim=get(cfg, "head_dim", cfg["hidden_dim"]), drop_prob=drop)
    model = to_device(model)
    head_sd = if get(cfg, "head_init", false)
        head_init!(model, batches(dev, X_train[:, 1:min(5000, size(X_train, 2))], batch_size))
    else
        NaN
    end

    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), Float64(get(cfg, "weight_decay", 0.0))), model)
    # lr x factor (warmup)
    lr_scale!(factor) = Optimisers.adjust!(opt, lr * factor)

    name = get(
        cfg, "run_name",
        obj_name == "none" ? "$(mode)_$(cfg["input"])_$(level)" : "$(mode)_$(obj_name)_$(cfg["input"])_$(level)",
    )
    dir = run_dir(cfg, "finetune", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)"))
    @printf("finetune %s | %d classes | train %d val %d test %d | head_init dim-sd %.3g | dir %s\n",
            name, n_classes, length(y_train), length(y_val), length(y_test), head_sd, dir)

    result = train_classifier!(
        model, opt, (m, x, t) -> _ft_grad(m, x, t, micro),
        (X_train, y_train, X_val, y_val, X_test, y_test), cfg, n_classes; lr_scale!,
    )
    return save_classifier_run(
        dir, cfg, result, idx, splits, y_test, class_names,
        (name = name, input = cfg["input"], mode = mode, objective = obj_name), head_sd,
    )
end

# batch gradient, optionally accumulated over micro-batches (same gradient as one pass)
function _ft_grad(model, x, y, micro::Integer)
    batch_size = size(x, 2)
    if micro <= 0 || micro >= batch_size
        res = Flux.withgradient(m -> Flux.logitcrossentropy(m(x), y), model)
        return res.val, res.grad[1]
    end
    loss_sum = 0f0
    grad = nothing
    for start in 1:micro:batch_size
        cols = start:min(start + micro - 1, batch_size)
        weight = Float32(length(cols) / batch_size)   # chunk share of the batch, so chunk losses sum to the batch mean
        x_chunk = x[:, cols]
        y_chunk = y[:, cols]
        res = Flux.withgradient(m -> Flux.logitcrossentropy(m(x_chunk), y_chunk) * weight, model)
        loss_sum += res.val
        grad = isnothing(grad) ? res.grad[1] : Flux.Zygote.accum(grad, res.grad[1])
    end
    return loss_sum, grad
end

# finetune inputs (train, val, test): the model input of the labelled samples (cfg etf_scale for ETF)
function finetune_inputs(cfg::Dict, lincs::LincsData, idx, splits)
    X = model_input(parse_input(cfg["input"]), lincs.X[:, idx], lincs, cfg)
    return X[:, splits.train], X[:, splits.val], X[:, splits.test]
end
