# supervised training loop shared by finetune() and baseline(): sampling, periodic val eval, best-val tracking, test eval

# mean loss, accuracy and predictions over all columns of X; full = also the true-class probability and the top-10 classes / probabilities
function evaluate_classifier(m, X, y, n_classes::Int, batch_size::Int; full::Bool = false)
    Flux.testmode!(m)
    loss = 0.0
    preds = Int[]
    n_top = min(10, n_classes)
    n_samples = size(X, 2)
    p_true = full ? zeros(Float32, n_samples) : nothing
    topk = full ? zeros(Int16, n_top, n_samples) : nothing
    topk_p = full ? zeros(Float16, n_top, n_samples) : nothing
    for start in 1:batch_size:n_samples
        cols = start:min(start + batch_size - 1, n_samples)
        logits = m(dev(X[:, cols]))
        loss += Float64(
            Flux.logitcrossentropy(logits, dev(Flux.onehotbatch(y[cols], 1:n_classes)))
        ) * length(cols)
        logits_cpu = Array(logits)
        append!(preds, Flux.onecold(logits_cpu))
        if full
            probs = softmax(logits_cpu; dims=1)
            for (j, i) in enumerate(cols)
                p_true[i] = probs[y[i], j]
                top = partialsortperm(view(probs, :, j), 1:n_top; rev=true)
                topk[:, i] .= top
                topk_p[:, i] .= probs[top, j]
            end
        end
    end
    Flux.trainmode!(m)
    return loss / n_samples, mean(preds .== y), preds, (p_true = p_true, top10 = topk, top10_p = topk_p)
end

# grad(model, x, y) -> (loss, gradient); lvl2 samples class-balanced (uniform class, then uniform sample), lvl1 walks shuffled epochs
# eval_every (steps, default one epoch); best = highest val acc, ties by lower val loss; always runs max_steps
# lr_scale!(s) sets every lr to s x its base value; with it, cfg warmup_steps gives a linear warmup then a constant lr
function train_classifier!(model, opt, grad, data, cfg::Dict, n_classes::Int; lr_scale! = nothing)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    level = cfg["level"]
    warmup = isnothing(lr_scale!) ? 0 : Int(get(cfg, "warmup_steps", 0))
    warmup > 0 && lr_scale!(1 / warmup)
    steps_per_epoch = div(length(y_train), batch_size)
    eval_every = get(cfg, "eval_every", steps_per_epoch)
    class_samples = Dict{Int,Vector{Int}}()   # class -> its training samples
    for (i, c) in enumerate(y_train)
        push!(get!(class_samples, c, Int[]), i)
    end
    classes = collect(keys(class_samples))
    perm = randperm(length(y_train))
    pos = 1
    function next_batch()
        level == "lvl2" && return [rand(class_samples[rand(classes)]) for _ in 1:batch_size]
        # lvl1: next slice of the shuffled epoch, reshuffled once it runs out
        if pos + batch_size - 1 > length(perm)
            perm = randperm(length(y_train))
            pos = 1
        end
        batch = perm[pos:pos+batch_size-1]
        pos += batch_size
        return batch
    end

    curve = NamedTuple[]
    best = (acc = -Inf, loss = Inf, step = 0)
    best_state = nothing
    step = 0
    losses = Float64[]
    t_start = time()
    while step < total_steps
        batch = next_batch()
        batch_loss, grads = grad(model, dev(X_train[:, batch]), dev(Flux.onehotbatch(y_train[batch], 1:n_classes)))
        Flux.update!(opt, model, grads)
        push!(losses, batch_loss)
        step += 1
        warmup > 0 && step < warmup && lr_scale!((step + 1) / warmup)
        (step % eval_every == 0 || step == total_steps) || continue
        val_loss, val_acc, _ = evaluate_classifier(model, X_val, y_val, n_classes, batch_size)
        epoch = step / steps_per_epoch
        push!(curve, (step = step, epoch = epoch, train = mean(losses), val_loss = val_loss, val_acc = val_acc))
        @printf("step %d (epoch %.2f) train %.4f val %.4f val_acc %.4f | %.0f s\n",
                step, epoch, mean(losses), val_loss, val_acc, time() - t_start)
        flush(stdout)
        log_wandb(cfg, Dict(
            "step" => step, "epoch" => epoch, "train_loss" => mean(losses), "val_loss" => val_loss,
            "val_acc" => val_acc, "best_val_acc" => max(best.acc, val_acc),
        ))
        losses = Float64[]
        if val_acc > best.acc || (val_acc == best.acc && val_loss < best.loss)
            best = (acc = val_acc, loss = val_loss, step = step)
            best_state = Flux.state(cpu(model))
        end
    end
    wall = time() - t_start
    _, acc_final, p_final, e_final = evaluate_classifier(model, X_test, y_test, n_classes, batch_size; full=true)
    final_state = Flux.state(cpu(model))
    Flux.loadmodel!(model, best_state)
    _, acc_best, p_best, e_best = evaluate_classifier(model, X_test, y_test, n_classes, batch_size; full=true)
    return (
        curve = curve, steps = step, wall = wall, best = best, final_state = final_state, best_state = best_state,
        acc_final = acc_final, p_final = p_final, acc_best = acc_best, p_best = p_best,
        e_final = e_final, e_best = e_best,
    )
end

# save model states, test predictions, curve, config and the results row; returns the row
function save_classifier_run(
    dir::String, cfg::Dict, result, idx, splits, y_test, class_names, row_head::NamedTuple, head_sd::Real,
)
    if get(cfg, "save_model", true)
        jldsave(joinpath(dir, "model.jld2"); final=result.final_state, best=result.best_state, config=cfg)
    end
    jldsave(
        joinpath(dir, "predstrues.jld2");
        preds_final=result.p_final, preds_best=result.p_best, trues=y_test,
        ptrue_final=result.e_final.p_true, ptrue_best=result.e_best.p_true,
        top10_final=result.e_final.top10, top10_best=result.e_best.top10,
        top10p_final=result.e_final.top10_p, top10p_best=result.e_best.top10_p,
        test_sample_idx=idx[splits.test], label_names=class_names,
    )
    write_curve(joinpath(dir, "curve.tsv"), result.curve)
    open(
        io -> TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool})),
        joinpath(dir, "config.toml"), "w",
    )
    row = merge(row_head, (
        level = cfg["level"], seed = cfg["seed"], steps = result.steps,
        final_test = result.acc_final, best_test = result.acc_best,
        best_step = result.best.step, best_val_acc = result.best.acc, head_init_sd = head_sd, gpu = gpu_name(),
        job = get(ENV, "SLURM_JOB_ID", "local"), wall_s = round(Int, result.wall), git = git_hash(), dir = dir,
    ))
    append_row(joinpath(cfg["results_dir"], "finetune.tsv"), row)
    log_wandb_summary(cfg, Dict(
        "final_test" => result.acc_final, "best_test" => result.acc_best, "best_step" => result.best.step,
    ))
    @printf("test final %.4f best %.4f (step %d) | %.0f s\n", result.acc_final, result.acc_best, result.best.step, result.wall)
    return row
end
