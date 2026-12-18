# predicted vs true on the pretraining val masks (final checkpoints): mlm = rank position, erecon = per-gene z -> results/figures/pretext_preds.jld2
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

out_path = joinpath(M.PKG_DIR, "results", "figures", "pretext_preds.jld2")
lincs = M.load_data()
num_genes = M.n_genes(lincs)
# 240 bins of width 0.05 on [-6, 6], values outside go to the end bins
zedges = range(-6, 6, length=241)
zbin(v) = clamp(floor(Int, (v - first(zedges)) / step(zedges)) + 1, 1, 240)
results = Dict{String,Any}("zedges" => collect(zedges))
for arm in ("mlm_etf", "mlm_rtf", "erecon_etf", "erecon_rtf")
    ckpt_dir = String(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    saved = load(joinpath(ckpt_dir, "checkpoint.jld2"))
    cfg = saved["config"]
    enc, _, _ = M.load_encoder(ckpt_dir)
    input = M.parse_input(cfg["input"])
    objective = M.objective_from(cfg)
    heads = M.make_heads(objective, cfg["embed_dim"], cfg["hidden_dim"], num_genes)
    Flux.loadmodel!(heads, saved["heads"])
    model = Flux.testmode!(M.to_device((encoder = enc, heads = heads)))
    # same val samples and masks as pretrain()
    splits = M.pretrain_split(lincs)
    n_val = min(get(cfg, "max_val_samples", 5000), length(splits.val))
    X_val = lincs.X[:, splits.val[1:n_val]]
    hide_val = M.hide_mask(num_genes, n_val, objective.mask_ratio, MersenneTwister(1001))
    xin = M.model_input(input, X_val, lincs, cfg)
    # per-gene train mean / sd for the erecon z targets
    X_train = lincs.X[:, splits.train]
    mu_g = vec(mean(X_train, dims=2))
    sd_g = max.(vec(std(X_train, dims=2)), 1f-6)
    X_train = nothing
    ctx = (G = num_genes, medians = lincs.medians, mu_g = mu_g, sd_g = sd_g, input = input)
    batch_size = cfg["batch_size"]
    is_mlm = objective isa M.MLM
    hist = is_mlm ? zeros(Int, num_genes, num_genes) : zeros(Int, 240, 240)   # [true, predicted]
    err_hist = zeros(Int, num_genes, 240)                                     # erecon: [true rank, error bin]
    for start in 1:batch_size:n_val
        cols = start:min(start + batch_size - 1, n_val)
        ranks = M.gene_ranks(X_val[:, cols], lincs.medians)
        tgt = M.targets(objective, input, X_val[:, cols], xin[:, cols], hide_val[:, cols], ctx)
        states = M.encode(model.encoder, M.dev(xin[:, cols]), hide_val[:, cols], M.hide_what(objective, input))
        if is_mlm
            logits = Array(model.heads.cls(M.hidden_tokens(states, M.dev(tgt.idx))))
            for (j, lin) in enumerate(tgt.idx)
                g = mod1(lin, num_genes)
                col = div(lin - 1, num_genes) + 1
                pred = argmax(view(logits, :, j))
                hist[ranks[g, col], input isa M.ETF ? pred : ranks[pred, col]] += 1      # RTF: rank position of the predicted gene in this sample
            end
        else
            pred_z = Array(vec(model.heads.reg(M.hidden_tokens(states, M.dev(tgt.idx)))))
            z = Array(tgt.z)
            for (j, lin) in enumerate(tgt.idx)
                g = mod1(lin, num_genes)
                col = div(lin - 1, num_genes) + 1
                hist[zbin(z[j]), zbin(pred_z[j])] += 1
                err_hist[ranks[g, col], zbin(pred_z[j] - z[j])] += 1
            end
        end
    end
    results[arm] = hist
    if !is_mlm
        results[arm * "_err_by_rank"] = err_hist
    end
    @printf("%s done, %d tokens\n", arm, sum(hist))
    flush(stdout)
end
mkpath(dirname(out_path))
save(out_path, results)
println(out_path)
