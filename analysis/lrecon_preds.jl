# latent reconstruction on the pretraining val masks: student prediction vs EMA-teacher target (each token's vector z-scored over features) -> results/figures/lrecon_preds.jld2
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

out = joinpath(M.PKG_DIR, "results", "figures", "lrecon_preds.jld2")
d = M.load_data(); G = M.n_genes(d); sp = M.pretrain_split(d)
edges = range(-4, 4, length=161); bin(v) = clamp(floor(Int, (v - first(edges)) / step(edges)) + 1, 1, 160)
zs(A) = (A .- mean(A; dims=1)) ./ (std(A; dims=1) .+ 1f-6)
res = Dict{String,Any}("edges" => collect(edges))
for arm in ("lrecon_etf", "lrecon_rtf")
    run = String(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    teacher, cfg, _ = M.load_encoder(run); student, _, _ = M.load_encoder(joinpath(dirname(run), "final_student"))
    c = load(joinpath(dirname(run), "final_student", "checkpoint.jld2"))
    obj = M.objective_from(cfg); input = M.parse_input(cfg["input"])
    heads = M.make_heads(obj, cfg["embed_dim"], cfg["hidden_dim"], G); Flux.loadmodel!(heads, c["heads"])
    teacher, student, heads = Flux.testmode!.(M.to_device.((teacher, student, heads)))
    nv = min(get(cfg, "max_val_samples", 5000), length(sp.val)); Xva = d.X[:, sp.val[1:nv]]
    hv = M.hide_mask(G, nv, obj.mask_ratio, MersenneTwister(1001)); xin = M.model_input(input, Xva, d, cfg); bs = cfg["batch_size"]
    H = zeros(Int, 160, 160); cs = zeros(G); cn = zeros(Int, G)
    for s in 1:bs:nv
        b = s:min(s + bs - 1, nv); R = M.gene_ranks(Xva[:, b], d.medians)
        idx = findall(vec(hv[:, b])); x = M.dev(xin[:, b])
        Y = Array(M.hidden_tokens(M.teacher_targets(teacher, x), M.dev(idx)))
        P = Array(heads.dec(M.hidden_tokens(M.encode(student, x, hv[:, b], :value), M.dev(idx))))
        cosv = vec(sum(P .* Y; dims=1) ./ (sqrt.(sum(abs2, P; dims=1)) .* sqrt.(sum(abs2, Y; dims=1)) .+ 1f-6))
        Yz, Pz = zs(Y), zs(P)
        for (j, li) in enumerate(idx)
            g = mod1(li, G); col = div(li - 1, G) + 1; r = R[g, col]
            cs[r] += cosv[j]; cn[r] += 1
            for f in axes(Y, 1); H[bin(Yz[f, j]), bin(Pz[f, j])] += 1; end
        end
    end
    res[arm] = H; res[arm * "_cos_by_rank"] = cs ./ max.(cn, 1)
    @printf("%s: mean cosine %.3f\n", arm, sum(cs) / sum(cn)); flush(stdout)
end
mkpath(dirname(out)); save(out, res); println(out)
