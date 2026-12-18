# latent reconstruction on the pretraining val masks: student prediction vs EMA-teacher target (each token's vector z-scored over features) -> results/figures/lrecon_preds.jld2
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, Flux, JLD2, Random, Statistics, Printf
const M = LincsFM

out_path = joinpath(M.PKG_DIR, "results", "figures", "lrecon_preds.jld2")
lincs = M.load_data()
num_genes = M.n_genes(lincs)
splits = M.pretrain_split(lincs)
# 160 bins of width 0.05 on [-4, 4], values outside go to the end bins
edges = range(-4, 4, length=161)
bin(v) = clamp(floor(Int, (v - first(edges)) / step(edges)) + 1, 1, 160)
zscore_cols(A) = (A .- mean(A; dims=1)) ./ (std(A; dims=1) .+ 1f-6)
results = Dict{String,Any}("edges" => collect(edges))
for arm in ("lrecon_etf", "lrecon_rtf")
    ckpt_dir = String(readchomp(joinpath(M.PKG_DIR, "results", "ckpt", arm)))
    teacher, cfg, _ = M.load_encoder(ckpt_dir)
    student, _, _ = M.load_encoder(joinpath(dirname(ckpt_dir), "final_student"))
    student_ckpt = load(joinpath(dirname(ckpt_dir), "final_student", "checkpoint.jld2"))
    objective = M.objective_from(cfg)
    input = M.parse_input(cfg["input"])
    heads = M.make_heads(objective, cfg["embed_dim"], cfg["hidden_dim"], num_genes)
    Flux.loadmodel!(heads, student_ckpt["heads"])
    teacher, student, heads = Flux.testmode!.(M.to_device.((teacher, student, heads)))
    # same val samples and masks as pretrain()
    n_val = min(get(cfg, "max_val_samples", 5000), length(splits.val))
    X_val = lincs.X[:, splits.val[1:n_val]]
    hide_val = M.hide_mask(num_genes, n_val, objective.mask_ratio, MersenneTwister(1001))
    xin = M.model_input(input, X_val, lincs, cfg)
    batch_size = cfg["batch_size"]
    hist = zeros(Int, 160, 160)    # [target bin, prediction bin] over all features of hidden tokens
    cos_sum = zeros(num_genes)     # per rank
    cos_n = zeros(Int, num_genes)
    for start in 1:batch_size:n_val
        cols = start:min(start + batch_size - 1, n_val)
        ranks = M.gene_ranks(X_val[:, cols], lincs.medians)
        idx = findall(vec(hide_val[:, cols]))   # hidden tokens, linear index into genes x samples
        x = M.dev(xin[:, cols])
        Y = Array(M.hidden_tokens(M.teacher_targets(teacher, x), M.dev(idx)))
        P = Array(heads.dec(M.hidden_tokens(M.encode(student, x, hide_val[:, cols], :value), M.dev(idx))))
        cos_tok = vec(sum(P .* Y; dims=1) ./ (sqrt.(sum(abs2, P; dims=1)) .* sqrt.(sum(abs2, Y; dims=1)) .+ 1f-6))
        Yz, Pz = zscore_cols(Y), zscore_cols(P)
        for (j, lin) in enumerate(idx)
            g = mod1(lin, num_genes)
            col = div(lin - 1, num_genes) + 1
            r = ranks[g, col]
            cos_sum[r] += cos_tok[j]
            cos_n[r] += 1
            for f in axes(Y, 1)
                hist[bin(Yz[f, j]), bin(Pz[f, j])] += 1
            end
        end
    end
    results[arm] = hist
    results[arm * "_cos_by_rank"] = cos_sum ./ max.(cos_n, 1)
    @printf("%s: mean cosine %.3f\n", arm, sum(cos_sum) / sum(cos_n))
    flush(stdout)
end
mkpath(dirname(out_path))
save(out_path, results)
println(out_path)
