# MLM on the pretraining val masks, gene level: [true gene, predicted gene] counts for both inputs (expression input: the gene at the predicted rank in that profile)
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

out_path = joinpath(M.PKG_DIR, "results", "figures", "mlm_gene_preds.jld2")
lincs = M.load_data()
num_genes = M.n_genes(lincs)
splits = M.pretrain_split(lincs)
results = Dict{String,Any}()
for arm in ("mlm_etf", "mlm_rtf")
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
    n_val = min(get(cfg, "max_val_samples", 5000), length(splits.val))
    X_val = lincs.X[:, splits.val[1:n_val]]
    hide_val = M.hide_mask(num_genes, n_val, objective.mask_ratio, MersenneTwister(1001))
    xin = M.model_input(input, X_val, lincs, cfg)
    ctx = (G = num_genes, medians = lincs.medians, input = input)
    batch_size = cfg["batch_size"]
    confusion = zeros(Int, num_genes, num_genes)   # [true gene, predicted gene]
    rank_sum = zeros(num_genes)
    rank_n = zeros(Int, num_genes)
    for start in 1:batch_size:n_val
        cols = start:min(start + batch_size - 1, n_val)
        ranks = M.gene_ranks(X_val[:, cols], lincs.medians)
        tgt = M.targets(objective, input, X_val[:, cols], xin[:, cols], hide_val[:, cols], ctx)
        states = M.encode(model.encoder, M.dev(xin[:, cols]), hide_val[:, cols], M.hide_what(objective, input))
        logits = Array(model.heads.cls(M.hidden_tokens(states, M.dev(tgt.idx))))
        for (j, lin) in enumerate(tgt.idx)
            g = mod1(lin, num_genes)
            col = div(lin - 1, num_genes) + 1
            pred = argmax(view(logits, :, j))
            pred_gene = input isa M.ETF ? findfirst(==(pred), view(ranks, :, col)) : pred     # expression input predicts a rank: the gene holding it
            confusion[g, pred_gene] += 1
        end
        for col in axes(ranks, 2), g in 1:num_genes
            rank_sum[g] += ranks[g, col]
            rank_n[g] += 1
        end
    end
    results[arm] = confusion
    results["mean_rank"] = rank_sum ./ rank_n
    @printf("%s: gene top-1 %.4f\n", arm, sum(confusion[i, i] for i in 1:num_genes) / sum(confusion))
    flush(stdout)
end
results["gene_mean"] = Float64.(lincs.gene_mean)
mkpath(dirname(out_path))
save(out_path, results)
println(out_path)
