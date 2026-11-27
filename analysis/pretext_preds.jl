# predicted vs true on the pretraining val masks (final checkpoints): mlm = rank position, erecon = per-gene z -> results/figures/pretext_preds.jld2
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

out = joinpath(M.PKG_DIR, "results", "figures", "pretext_preds.jld2")
d = M.load_data(); G = M.n_genes(d)
zedges = range(-6, 6, length=241); zbin(v) = clamp(floor(Int, (v - first(zedges)) / step(zedges)) + 1, 1, 240)
res = Dict{String,Any}("zedges" => collect(zedges))
for arm in ("mlm_etf", "mlm_rtf", "erecon_etf", "erecon_rtf")
    run = String(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    c = load(joinpath(run, "checkpoint.jld2")); cfg = c["config"]
    enc, _, _ = M.load_encoder(run); input = M.parse_input(cfg["input"]); obj = M.objective_from(cfg)
    heads = M.make_heads(obj, cfg["embed_dim"], cfg["hidden_dim"], G); Flux.loadmodel!(heads, c["heads"])
    model = Flux.testmode!(M.to_device((encoder = enc, heads = heads)))
    sp = M.pretrain_split(d); nv = min(get(cfg, "max_val_samples", 5000), length(sp.val)); Xva = d.X[:, sp.val[1:nv]]
    hv = M.hide_mask(G, nv, obj.mask_ratio, MersenneTwister(1001)); xin = M.model_input(input, Xva, d, cfg)
    Xtr = d.X[:, sp.train]; mu_g = vec(mean(Xtr, dims=2)); sd_g = max.(vec(std(Xtr, dims=2)), 1f-6); Xtr = nothing
    ctx = (G = G, medians = d.medians, mu_g = mu_g, sd_g = sd_g, input = input); bs = cfg["batch_size"]
    mlm = obj isa M.MLM; H = mlm ? zeros(Int, G, G) : zeros(Int, 240, 240)       # [true, predicted]
    Hr = zeros(Int, G, 240)                                                        # erecon: [true rank, error bin]
    for s in 1:bs:nv
        b = s:min(s + bs - 1, nv); R = M.gene_ranks(Xva[:, b], d.medians)
        t = M.targets(obj, input, Xva[:, b], xin[:, b], hv[:, b], ctx)
        h = M.encode(model.encoder, M.dev(xin[:, b]), hv[:, b], M.hide_what(obj, input))
        if mlm
            lg = Array(model.heads.cls(M.hidden_tokens(h, M.dev(t.idx))))
            for (j, li) in enumerate(t.idx)
                g = mod1(li, G); col = div(li - 1, G) + 1; p = argmax(view(lg, :, j))
                H[R[g, col], input isa M.ETF ? p : R[p, col]] += 1      # RTF: rank position of the predicted gene in this sample
            end
        else
            pr = Array(vec(model.heads.reg(M.hidden_tokens(h, M.dev(t.idx))))); z = Array(t.z)
            for (j, li) in enumerate(t.idx)
                g = mod1(li, G); col = div(li - 1, G) + 1
                H[zbin(z[j]), zbin(pr[j])] += 1; Hr[R[g, col], zbin(pr[j] - z[j])] += 1
            end
        end
    end
    res[arm] = H; mlm || (res[arm * "_err_by_rank"] = Hr)
    @printf("%s done, %d tokens\n", arm, sum(H)); flush(stdout)
end
mkpath(dirname(out)); save(out, res)
println(out)
