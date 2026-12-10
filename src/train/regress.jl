# lvl3 finetune / baselines: Regressor / MLPRegressor trained with MSE on per-gene z, scored per gene within target (eval/lvl3.jl)

# per-drug model inputs (genes x drugs) of the reference profiles, as lvl1 / lvl2: transformer ETF (etf_scale) / RTF ranks;
# MLP baselines e* raw or z-scored (standardize, clip), r* rank features
function lvl3_inputs(cfg::Dict, t::Lvl3Task, d::LincsData)
    m = get(cfg, "model", "")
    if m in ("emlp", "rmlp")
        m == "rmlp" && return rank_features(gene_ranks(t.R, d.medians), t.R) .* Float32(get(cfg, "input_scale", 1))
        _flag(get(cfg, "standardize", false)) || return Matrix{Float32}(t.R)
        clip = Float32(get(cfg, "clip", 10)); Z = (t.R .- d.gene_mean) ./ d.gene_sd
        return (clip > 0 ? clamp.(Z, -clip, clip) : Z) .* Float32(get(cfg, "input_scale", 1))   # input_scale shrinks the z-scores (rank features have sd ~0.29)
    end
    return model_input(parse_input(cfg["input"]), t.R, d, cfg)
end

# per-gene mean / sd of the training wells: targets are z-scored with them, predictions mapped back
function lvl3_ystats(t::Lvl3Task, train)
    mu = vec(mean(view(t.Y, :, train); dims=2)); sd = vec(std(view(t.Y, :, train); dims=2)); sd[sd .< 1f-6] .= 1f0
    return (mu = Float32.(mu), sd = Float32.(sd))
end

function lvl3_batch(t::Lvl3Task, Xin, ys, w)
    c = t.well_cond[w]
    return (x = Xin[:, t.cond_drug[c]], target = t.cond_target[c], plate = t.well_plate[w], y = (t.Y[:, w] .- ys.mu) ./ ys.sd)
end

# condition predictions (genes x conds, raw scale), conditions grouped by drug so each drug is encoded once per chunk
function lvl3_predict(m, t::Lvl3Task, Xin, ys, conds; bs::Int = 100)
    Flux.testmode!(m)
    order = sortperm(t.cond_drug[conds]); out = Matrix{Float32}(undef, size(t.Y, 1), length(conds))
    for s in 1:bs:length(order)
        cs = conds[order[s:min(end, s + bs - 1)]]
        drugs = unique(t.cond_drug[cs]); pos = Dict(d => i for (i, d) in enumerate(drugs))
        h = lvl3_drug(m, dev(Xin[:, drugs]))
        wells = reduce(vcat, [collect(cond_wells(t, c)) for c in cs])
        di = [pos[t.cond_drug[t.well_cond[w]]] for w in wells]
        hw = ndims(h) == 3 ? h[:, :, di] : h[:, di]
        P = Array(lvl3_head(m, hw, dev(t.cond_target[t.well_cond[wells]]), dev(t.well_plate[wells]))) .* ys.sd .+ ys.mu
        k = 0
        for (j, c) in enumerate(cs)
            n = length(cond_wells(t, c)); out[:, order[s+j-1]] = vec(mean(view(P, :, k+1:k+n); dims=2)); k += n
        end
    end
    Flux.trainmode!(m)
    return out
end

# training loop as train_classifier!: uniform training wells, periodic validation, best = highest validation score
# (mean over targets of the median per-gene Pearson), always runs max_steps; returns test scores of the final and best states
function train_regressor!(model, opt, t::Lvl3Task, Xin, ys, sp, base, cfg::Dict; lr_scale! = nothing)
    bs = cfg["batch_size"]; total = cfg["max_steps"]; micro = get(cfg, "micro_bs", 0)
    wu = isnothing(lr_scale!) ? 0 : Int(get(cfg, "warmup_steps", 0)); wu > 0 && lr_scale!(1 / wu)
    bpe = div(length(sp.train), bs); eval_every = get(cfg, "eval_every", bpe)
    rng = MersenneTwister(cfg["seed"])
    curve = NamedTuple[]; best = (score = -Inf, step = 0); best_state = nothing
    step = 0; losses = Float64[]; t0 = time()
    while step < total
        b = lvl3_batch(t, Xin, ys, sp.train[rand(rng, 1:length(sp.train), bs)])
        l, g = _lvl3_grad(model, dev(b.x), dev(b.target), dev(b.plate), dev(b.y), micro)
        Flux.update!(opt, model, g)
        push!(losses, l); step += 1
        wu > 0 && step < wu && lr_scale!((step + 1) / wu)
        (step % eval_every == 0 || step == total) || continue
        vs = score_summary(score_lvl3(t, sp.val, lvl3_predict(model, t, Xin, ys, sp.val; bs)))
        ep = step / bpe
        push!(curve, (step = step, epoch = ep, train = mean(losses), val_score = vs))
        @printf("step %d (epoch %.2f) train %.4f val per-gene r %.4f | %.0f s\n", step, ep, mean(losses), vs, time() - t0); flush(stdout)
        log_wandb(cfg, Dict("step" => step, "epoch" => ep, "train_loss" => mean(losses), "val_score" => vs, "best_val_score" => max(best.score, vs)))
        losses = Float64[]
        vs > best.score && (best = (score = vs, step = step); best_state = Flux.state(cpu(model)))
    end
    wall = time() - t0
    best_state === nothing && (best_state = Flux.state(cpu(model)); best = (score = NaN, step = step))   # no scorable validation target
    p_final = lvl3_predict(model, t, Xin, ys, sp.test; bs); final_state = Flux.state(cpu(model))
    Flux.loadmodel!(model, best_state)
    p_best = lvl3_predict(model, t, Xin, ys, sp.test; bs)
    return (curve = curve, steps = step, wall = wall, best = best, final_state = final_state, best_state = best_state,
            p_final = p_final, p_best = p_best, s_final = score_lvl3(t, sp.test, p_final; base), s_best = score_lvl3(t, sp.test, p_best; base))
end

# MSE gradient, optionally accumulated over micro-batches (same gradient as one pass)
function _lvl3_grad(model, x, tg, pl, y, micro::Integer)
    B = size(y, 2)
    loss(m, c) = Flux.mse(m(selectdim(x, ndims(x), c), tg[c], pl[c]), y[:, c])
    if micro <= 0 || micro >= B
        r = Flux.withgradient(m -> loss(m, 1:B), model); return r.val, r.grad[1]
    end
    lv = 0f0; g = nothing
    for s in 1:micro:B
        c = s:min(s + micro - 1, B); w = Float32(length(c) / B)
        r = Flux.withgradient(m -> loss(m, c) * w, model)
        lv += r.val; g = isnothing(g) ? r.grad[1] : Flux.Zygote.accum(g, r.grad[1])
    end
    return lv, g
end

# shared setup as finetune() / baseline(): LINCS data -> lvl3 task, drug split (cfg split, 1-5), ID-only base for the drug part
function lvl3_setup(cfg::Dict, data::Union{Nothing,LincsData})
    d = isnothing(data) ? load_data(cfg["data_path"]) : data
    t = lvl3_task(d, cfg["lvl3_path"]); s = Int(get(cfg, "split", 1)); sp = lvl3_split(t, s)
    base = lvl3_linear_predict(Lvl3Linear(t, sp.train), t, sp.test, nothing)
    return d, t, s, sp, base
end

# lvl3 finetune: same modes as finetune() (scratch / random / pretrained encoder), Regressor instead of Classifier
function finetune_lvl3(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    set_math!(cfg)
    seed = cfg["seed"]; lr = Float64(cfg["lr"]); mode = cfg["mode"]; input = parse_input(cfg["input"]); drop = Float64(cfg["drop_prob"])
    d, t, s, sp, base = lvl3_setup(cfg, data); G = size(t.Y, 1)
    obj_name = "none"
    if mode == "scratch"
        seed_all!(seed)
        enc = Encoder(input; n_genes=G, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"], n_heads=cfg["n_heads"],
                      n_layers=cfg["n_layers"], drop_prob=drop, norm=cfg["norm"])
    elseif mode in ("pretrained", "random")
        enc, pcfg, _ = load_encoder(cfg["ckpt"]; random=(mode == "random"), init_seed=get(cfg, "init_seed", 0))
        pcfg["input"] == cfg["input"] || error("checkpoint input $(pcfg["input"]) != finetune input $(cfg["input"])")
        cfg = merge(cfg, Dict("norm" => get(pcfg, "norm", "pre"), "etf_scale" => get(pcfg, "etf_scale", "raw")))
        enc = set_dropout(enc, drop); obj_name = pcfg["objective"]
        seed_all!(seed)
    else
        error("mode must be scratch, pretrained or random")
    end
    Xin = lvl3_inputs(cfg, t, d); ys = lvl3_ystats(t, sp.train)
    if mode == "scratch" && get(cfg, "init", "default") != "default"
        init_encoder!(enc, Symbol(cfg["init"]); seed, x_mean=Float64(mean(Xin)), x_sd=Float64(std(Xin)))
    end
    model = to_device(Regressor(enc, length(t.targets), length(t.plates); hidden_dim=get(cfg, "head_dim", cfg["hidden_dim"]), drop_prob=drop))
    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), Float64(get(cfg, "weight_decay", 0.0))), model)
    lr_scale!(x) = Optimisers.adjust!(opt, lr * x)
    name = get(cfg, "run_name", obj_name == "none" ? "$(mode)_$(cfg["input"])_lvl3" : "$(mode)_$(obj_name)_$(cfg["input"])_lvl3")
    dir = run_dir(cfg, "finetune", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(s)"))
    @printf("finetune %s | %s, split %s | train wells %d val %d test %d conditions | dir %s\n",
            name, t.name, t.seeds[s], length(sp.train), length(sp.val), length(sp.test), dir)
    r = train_regressor!(model, opt, t, Xin, ys, sp, base, cfg; lr_scale!)
    return save_regression_run(dir, cfg, r, t, s, sp, (name = name, input = cfg["input"], mode = mode, objective = obj_name))
end

# lvl3 baselines: ids (target + plate means) / ridge / linear (baselines/linear_lvl3.jl) or emlp / rmlp (MLPRegressor);
# ref_input = "rank" gives ridge / linear the rank features of the reference profile (as rmlp) instead of raw expression
function baseline_lvl3(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    set_math!(cfg)
    model_name = cfg["model"]
    if model_name in ("ids", "ridge", "linear")
        d, t, s, _, _ = lvl3_setup(cfg, data)
        ref_input = get(cfg, "ref_input", "raw")
        ref_input in ("raw", "rank") || error("ref_input must be raw or rank, got $ref_input")
        ref_input == "rank" && (t = with_reference(t, rank_features(gene_ranks(t.R, d.medians), t.R)))
        b = lvl3_linear_baselines(t, s)
        sc = score_lvl3(t, b.test, b.pred[model_name]; base=b.base)
        drug = model_name == "ids" ? NaN : score_summary(sc, "median_r_drug")
        row = (name = "$(model_name)$(ref_input == "rank" ? "_rank" : "")_lvl3", input = ref_input == "rank" ? "rtf" : "etf", mode = "baseline", objective = model_name, level = "lvl3", seed = cfg["seed"],
               split = t.seeds[s], task = t.name, steps = 0, final_test = score_summary(sc), best_test = score_summary(sc),
               final_test_drug = drug, best_test_drug = drug, final_mse = score_summary(sc, "mse"), best_step = 0,
               best_val = model_name == "ridge" ? b.val[b.alpha] : NaN,
               alpha = model_name == "ridge" ? b.alpha : model_name == "linear" ? 0.0 : NaN,
               gpu = "cpu", job = get(ENV, "SLURM_JOB_ID", "local"), wall_s = 0, git = git_hash(), dir = "")
        append_row(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), row)
        @printf("%-7s split %s | test per-gene r %.4f drug part %.4f mse %.4f%s\n", model_name, t.seeds[s], row.final_test,
                row.final_test_drug, row.final_mse, model_name == "ridge" ? @sprintf(" (alpha %g)", b.alpha) : "")
        return [row]
    end
    model_name in ("emlp", "rmlp") || error("lvl3 baseline model must be ids, ridge, linear, emlp or rmlp, got $model_name")
    seed = cfg["seed"]; lr = Float64(cfg["lr"]); drop = Float64(get(cfg, "drop_prob", 0.0)); wd = Float64(get(cfg, "weight_decay", 0.0))
    d, t, s, sp, base = lvl3_setup(cfg, data); G = size(t.Y, 1)
    Xin = lvl3_inputs(cfg, t, d); ys = lvl3_ystats(t, sp.train)
    e = Int(get(cfg, "id_dim", 64))
    seed_all!(seed)
    # param_budget: constant width set so MLP + target / plate embeddings match a parameter count (e.g. the lvl3 transformer's)
    h = haskey(cfg, "param_budget") ? mlp_width(G + 2e, G, cfg["n_layers"], cfg["param_budget"] - e * (length(t.targets) + length(t.plates))) : get(cfg, "mlp_hidden_dim", 0)
    sizes = mlp_sizes(G + 2e, G, cfg["n_layers"], h; shape=get(cfg, "mlp_shape", "const"))
    model = to_device(MLPRegressor(Flux.Embedding(length(t.targets) => e), Flux.Embedding(length(t.plates) => e), mlp_model(sizes, drop)))
    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), wd), model)
    name = get(cfg, "run_name", "$(model_name)$(model_name == "emlp" && _flag(get(cfg, "standardize", false)) ? "_z" : "")$(haskey(cfg, "param_budget") ? "_pm" : "")_lvl3")
    dir = run_dir(cfg, "baseline", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(s)"))
    @printf("baseline %s | %s, split %s | MLP %s (%d params) | lr %.3g | dir %s\n", name, t.name, t.seeds[s], join(sizes, "-"), length(Flux.destructure(model)[1]), lr, dir)
    r = train_regressor!(model, opt, t, Xin, ys, sp, base, cfg)
    return save_regression_run(dir, cfg, r, t, s, sp, (name = name, input = baseline_input_name(model_name), mode = "baseline", objective = model_name))
end

# save states, test predictions and per-target scores, curve, config and the results row (results/finetune_lvl3.tsv)
function save_regression_run(dir::String, cfg::Dict, r, t::Lvl3Task, s::Int, sp, row_head::NamedTuple)
    get(cfg, "save_model", true) && jldsave(joinpath(dir, "model.jld2"); final=r.final_state, best=r.best_state, config=cfg)
    jldsave(joinpath(dir, "preds.jld2"); preds_final=Float16.(r.p_final), preds_best=Float16.(r.p_best), test_conditions=sp.test,
            targets=t.targets, scores_final=r.s_final, scores_best=r.s_best)
    write_curve(joinpath(dir, "curve.tsv"), r.curve)
    open(io -> TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool})), joinpath(dir, "config.toml"), "w")
    sm(x, k = "median_r") = score_summary(x, k)
    row = merge(row_head, (level = "lvl3", seed = cfg["seed"], split = t.seeds[s], task = t.name, steps = r.steps,
           final_test = sm(r.s_final), best_test = sm(r.s_best), final_test_drug = sm(r.s_final, "median_r_drug"),
           best_test_drug = sm(r.s_best, "median_r_drug"), final_mse = sm(r.s_final, "mse"), best_step = r.best.step,
           best_val = r.best.score, alpha = NaN, gpu = gpu_name(), job = get(ENV, "SLURM_JOB_ID", "local"), wall_s = round(Int, r.wall),
           git = git_hash(), dir = dir))
    append_row(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), row)
    log_wandb_summary(cfg, Dict("final_test" => row.final_test, "best_test" => row.best_test, "best_test_drug" => row.best_test_drug))
    @printf("test per-gene r final %.4f best %.4f (step %d) | drug part final %.4f best %.4f | %.0f s\n",
            row.final_test, row.best_test, r.best.step, row.final_test_drug, row.best_test_drug, r.wall)
    return row
end
