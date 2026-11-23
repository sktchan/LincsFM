# MLM top-k accuracy on the fixed pretraining val masks (init / best / final checkpoints) -> results/mlm_topk.tsv
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

opts = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in ARGS))
arms = split(get(opts, "arms", "mlm_etf,mlm_rtf"), ',')
ks = (1, 5, 10)
out = get(opts, "out", joinpath(M.PKG_DIR, "results", "mlm_topk.tsv"))
d = M.load_data(get(opts, "data", joinpath(M.PKG_DIR, "data", "lincs.jld2")))
G = M.n_genes(d)

rows = Any[["arm", "ckpt", "n_tokens", "val_loss", ["top$k" for k in ks]..., ["rank_within$k" for k in ks]..., "rank_mae"]]
for arm in arms
    run = dirname(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    for ck in ("init", "best", "final")
        c = load(joinpath(run, ck, "checkpoint.jld2")); cfg = c["config"]
        enc, _, ex = M.load_encoder(joinpath(run, ck))
        input = M.parse_input(cfg["input"]); obj = M.objective_from(cfg)
        heads = M.make_heads(obj, cfg["embed_dim"], cfg["hidden_dim"], G); Flux.loadmodel!(heads, c["heads"])
        model = Flux.testmode!(M.to_device((encoder = enc, heads = heads)))
        # same val samples, masks and inputs as pretrain()
        sp = M.pretrain_split(d); nv = min(get(cfg, "max_val_samples", 5000), length(sp.val)); Xva = d.X[:, sp.val[1:nv]]
        hv = M.hide_mask(G, nv, obj.mask_ratio, MersenneTwister(1001)); xin = M.model_input(input, Xva, d, cfg)
        ctx = (G = G, medians = d.medians, input = input); bs = cfg["batch_size"]
        loss = 0.0; n = 0; hit = zeros(Int, length(ks)); within = zeros(Int, length(ks)); mae = 0.0
        for s in 1:bs:nv
            b = s:min(s + bs - 1, nv)
            t = M.targets(obj, input, Xva[:, b], xin[:, b], hv[:, b], ctx)
            h = M.encode(model.encoder, M.dev(xin[:, b]), hv[:, b], M.hide_what(obj, input))
            lg = Array(model.heads.cls(M.hidden_tokens(h, M.dev(t.idx))))
            for j in eachindex(t.y)
                l = view(lg, :, j); y = t.y[j]
                r = count(>(l[y]), l) + 1                                  # rank of the true class among the logits
                hit .+= r .<= collect(ks)
                m = maximum(l); loss += m + log(sum(exp.(l .- m))) - l[y]
                p = argmax(l); within .+= abs(p - y) .<= collect(ks); mae += abs(p - y)   # ETF classes are ranks
            end
            n += length(t.y)
        end
        etf = input isa M.ETF
        push!(rows, Any[arm, ck, n, loss / n, (hit ./ n)..., (etf ? within ./ n : fill(NaN, length(ks)))..., etf ? mae / n : NaN])
        @printf("%-8s %-5s n %d loss %.4f top1 %.4f top5 %.4f top10 %.4f%s\n", arm, ck, n, loss / n, (hit ./ n)...,
                etf ? @sprintf(" | rank within 1/5/10 %.4f %.4f %.4f mae %.1f", (within ./ n)..., mae / n) : "")
    end
end
open(out, "w") do io
    for r in rows
        println(io, join(r, '\t'))
    end
end
println(out)
