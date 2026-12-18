# MLM top-k accuracy on the fixed pretraining val masks (init / best / final checkpoints) -> results/mlm_topk.tsv
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

opts = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in ARGS))
arms = split(get(opts, "arms", "mlm_etf,mlm_rtf"), ',')
ks = (1, 5, 10)
out_path = get(opts, "out", joinpath(M.PKG_DIR, "results", "mlm_topk.tsv"))
lincs = M.load_data(get(opts, "data", joinpath(M.PKG_DIR, "data", "lincs.jld2")))
num_genes = M.n_genes(lincs)

rows = Any[["arm", "ckpt", "n_tokens", "val_loss", ["top$k" for k in ks]..., ["rank_within$k" for k in ks]..., "rank_mae"]]
for arm in arms
    arm_dir = dirname(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    for ckpt in ("init", "best", "final")
        saved = load(joinpath(arm_dir, ckpt, "checkpoint.jld2"))
        cfg = saved["config"]
        enc, _, extra = M.load_encoder(joinpath(arm_dir, ckpt))
        input = M.parse_input(cfg["input"])
        objective = M.objective_from(cfg)
        heads = M.make_heads(objective, cfg["embed_dim"], cfg["hidden_dim"], num_genes)
        Flux.loadmodel!(heads, saved["heads"])
        model = Flux.testmode!(M.to_device((encoder = enc, heads = heads)))
        # same val samples, masks and inputs as pretrain()
        splits = M.pretrain_split(lincs)
        n_val = min(get(cfg, "max_val_samples", 5000), length(splits.val))
        X_val = lincs.X[:, splits.val[1:n_val]]
        hide_val = M.hide_mask(num_genes, n_val, objective.mask_ratio, MersenneTwister(1001))
        xin = M.model_input(input, X_val, lincs, cfg)
        ctx = (G = num_genes, medians = lincs.medians, input = input)
        batch_size = cfg["batch_size"]
        loss = 0.0
        n_tokens = 0
        hit = zeros(Int, length(ks))      # true class in the top k
        within = zeros(Int, length(ks))   # predicted rank within k of the true rank (ETF)
        mae = 0.0
        for start in 1:batch_size:n_val
            cols = start:min(start + batch_size - 1, n_val)
            tgt = M.targets(objective, input, X_val[:, cols], xin[:, cols], hide_val[:, cols], ctx)
            states = M.encode(model.encoder, M.dev(xin[:, cols]), hide_val[:, cols], M.hide_what(objective, input))
            logits = Array(model.heads.cls(M.hidden_tokens(states, M.dev(tgt.idx))))
            for j in eachindex(tgt.y)
                token_logits = view(logits, :, j)
                y = tgt.y[j]
                r = count(>(token_logits[y]), token_logits) + 1   # rank of the true class among the logits
                hit .+= r .<= collect(ks)
                # cross-entropy: logsumexp(logits) - logits[y]
                max_logit = maximum(token_logits)
                loss += max_logit + log(sum(exp.(token_logits .- max_logit))) - token_logits[y]
                pred = argmax(token_logits)
                within .+= abs(pred - y) .<= collect(ks)   # ETF classes are ranks
                mae += abs(pred - y)
            end
            n_tokens += length(tgt.y)
        end
        is_etf = input isa M.ETF
        push!(rows, Any[arm, ckpt, n_tokens, loss / n_tokens, (hit ./ n_tokens)...,
                        (is_etf ? within ./ n_tokens : fill(NaN, length(ks)))..., is_etf ? mae / n_tokens : NaN])
        @printf("%-8s %-5s n %d loss %.4f top1 %.4f top5 %.4f top10 %.4f%s\n", arm, ckpt, n_tokens, loss / n_tokens, (hit ./ n_tokens)...,
                is_etf ? @sprintf(" | rank within 1/5/10 %.4f %.4f %.4f mae %.1f", (within ./ n_tokens)..., mae / n_tokens) : "")
    end
end
open(out_path, "w") do io
    for r in rows
        println(io, join(r, '\t'))
    end
end
println(out_path)
