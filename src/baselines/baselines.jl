# no-pretraining baselines: e* = expression, r* = rank features; log = logistic regression, mlp = relu MLP, lda = shrinkage LDA

include("logistic.jl")
include("mlp.jl")
include("trivial.jl")

_flag(x) = x isa Bool ? x : x != 0

function baseline_input_name(model::AbstractString)
    if model[1] == 'e'
        "etf"
    elseif model[1] == 'r'
        "rtf"
    else
        error("unknown baseline $model")
    end
end

# run name: model, _z if z-scored expression, _pm if param-matched, then the level (e.g. emlp_z_pm_lvl2)
function baseline_name(cfg::Dict)
    z_tag = cfg["model"][1] == 'e' && _flag(get(cfg, "standardize", false)) ? "_z" : ""
    pm_tag = haskey(cfg, "param_budget") ? "_pm" : ""
    return "$(cfg["model"])$(z_tag)$(pm_tag)_$(cfg["level"])"
end

# train / val / test inputs: rank features, or expression z-scored per gene with the stored pretrain-train mean/sd (as ETF A) and clipped to +-clip (0 = no clip)
function baseline_inputs(lincs::LincsData, idx, splits, model::AbstractString, cfg::Dict)
    X = lincs.X[:, idx]
    if model[1] == 'r'
        X = rank_features(gene_ranks(X, lincs.medians), X)
        info = "rank features"
    elseif _flag(get(cfg, "standardize", false))
        clip = Float32(get(cfg, "clip", 10))
        X = (X .- lincs.gene_mean) ./ lincs.gene_sd
        frac = mean(abs.(X[:, splits.train]) .> clip)
        if clip > 0
            X = clamp.(X, -clip, clip)
        end
        info = @sprintf("z-scored, clip %g (%.4f%% of train values)", clip, 100 * (clip > 0 ? frac : 0.0))
    else
        info = "raw expression"
    end
    # input_scale: constant multiplier (as lvl3)
    scale = Float32(get(cfg, "input_scale", 1))
    if scale != 1
        X = X .* scale
        info *= @sprintf(", input scale %g", scale)
    end
    return X[:, splits.train], X[:, splits.val], X[:, splits.test], info
end

# train one logistic / MLP baseline with the finetune() loop conventions (train/classify.jl)
function baseline(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    set_math!(cfg)
    model_name = cfg["model"]
    level = cfg["level"]
    level == "lvl3" && return baseline_lvl3(cfg; data)   # regression on the lvl3 index (train/regress.jl)
    model_name in ("elda", "rlda") && return lda_baseline(cfg; data)
    model_name in ("elog", "rlog", "emlp", "rmlp") || error("model must be elog, rlog, emlp, rmlp, elda or rlda, got $model_name")
    is_log = endswith(model_name, "log")
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    lr = Float64(is_log ? get(cfg, "lr", 1e-3) : cfg["lr"])
    drop = Float64(get(cfg, "drop_prob", 0.0))
    weight_decay = Float64(get(cfg, "weight_decay", 0.0))
    cfg = merge(cfg, Dict("lr" => lr, "job_type" => get(cfg, "job_type", "baseline")))
    lincs = isnothing(data) ? load_data(cfg["data_path"]) : data
    idx, y, class_names = labels(lincs, level)
    splits = finetune_split(lincs, idx)
    num_genes = n_genes(lincs)
    n_classes = length(class_names)
    X_train, X_val, X_test, info = baseline_inputs(lincs, idx, splits, model_name, cfg)
    y_train, y_val, y_test = y[splits.train], y[splits.val], y[splits.test]

    # model
    seed_all!(seed)
    if is_log
        model = logistic_model(num_genes, n_classes)
        arch = "linear $num_genes => $n_classes"
    else
        # param_budget: constant width set so the MLP matches a parameter count (e.g. the transformer's)
        width = if haskey(cfg, "param_budget")
            mlp_width(num_genes, n_classes, cfg["n_layers"], cfg["param_budget"])
        else
            get(cfg, "mlp_hidden_dim", 0)
        end
        sizes = mlp_sizes(num_genes, n_classes, cfg["n_layers"], width; shape=get(cfg, "mlp_shape", "const"))
        model = mlp_model(sizes, drop)
        arch = "MLP $(join(sizes, "-")) ($(length(Flux.destructure(model)[1])) params)"
    end
    model = to_device(model)
    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), weight_decay), model)

    name = get(cfg, "run_name", baseline_name(cfg))
    dir = run_dir(cfg, "baseline", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)"))
    @printf("baseline %s | %d classes | train %d val %d test %d | %s | %s | lr %.3g | dir %s\n",
            name, n_classes, length(y_train), length(y_val), length(y_test), arch, info, lr, dir)

    # loss and gradient of one batch
    function grad(m, x, target)
        loss_grad = Flux.withgradient(m -> Flux.logitcrossentropy(m(x), target), m)
        (loss_grad.val, loss_grad.grad[1])
    end
    result = train_classifier!(model, opt, grad, (X_train, y_train, X_val, y_val, X_test, y_test), cfg, n_classes)
    return save_classifier_run(dir, cfg, result, idx, splits, y_test, class_names,
                               (name = name, input = baseline_input_name(model_name), mode = "baseline", objective = model_name),
                               NaN)
end
