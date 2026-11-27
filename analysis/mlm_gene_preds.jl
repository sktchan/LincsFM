# MLM on the pretraining val masks, gene level: [true gene, predicted gene] counts for both inputs (expression input: the gene at the predicted rank in that profile)
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

out = joinpath(M.PKG_DIR, "results", "figures", "mlm_gene_preds.jld2")
d = M.load_data(); G = M.n_genes(d); sp = M.pretrain_split(d)
res = Dict{String,Any}()
for arm in ("mlm_etf", "mlm_rtf")
    run = String(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    c = load(joinpath(run, "checkpoint.jld2")); cfg = c["config"]
    enc, _, _ = M.load_encoder(run); input = M.parse_input(cfg["input"]); obj = M.objective_from(cfg)
    heads = M.make_heads(obj, cfg["embed_dim"], cfg["hidden_dim"], G); Flux.loadmodel!(heads, c["heads"])
    model = Flux.testmode!(M.to_device((encoder = enc, heads = heads)))
    nv = min(get(cfg, "max_val_samples", 5000), length(sp.val)); Xva = d.X[:, sp.val[1:nv]]
    hv = M.hide_mask(G, nv, obj.mask_ratio, MersenneTwister(1001)); xin = M.model_input(input, Xva, d, cfg)
    ctx = (G = G, medians = d.medians, input = input); bs = cfg["batch_size"]
    H = zeros(Int, G, G); rsum = zeros(G); rn = zeros(Int, G)
    for s in 1:bs:nv
        b = s:min(s + bs - 1, nv); R = M.gene_ranks(Xva[:, b], d.medians)
        t = M.targets(obj, input, Xva[:, b], xin[:, b], hv[:, b], ctx)
        h = M.encode(model.encoder, M.dev(xin[:, b]), hv[:, b], M.hide_what(obj, input))
        lg = Array(model.heads.cls(M.hidden_tokens(h, M.dev(t.idx))))
        for (j, li) in enumerate(t.idx)
            g = mod1(li, G); col = div(li - 1, G) + 1; p = argmax(view(lg, :, j))
            pg = input isa M.ETF ? findfirst(==(p), view(R, :, col)) : p     # expression input predicts a rank: the gene holding it
            H[g, pg] += 1
        end
        for col in axes(R, 2), g in 1:G; rsum[g] += R[g, col]; rn[g] += 1; end
    end
    res[arm] = H; res["mean_rank"] = rsum ./ rn
    @printf("%s: gene top-1 %.4f\n", arm, sum(H[i, i] for i in 1:G) / sum(H)); flush(stdout)
end
res["gene_mean"] = Float64.(d.gene_mean)
mkpath(dirname(out)); save(out, res); println(out)
