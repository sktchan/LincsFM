# rank position statistics for ch3 fig 4: entropy per rank / per gene and the frequency lookups for the MLM pretext tasks
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, JLD2, Statistics, Printf
const M = LincsFM

out = get(Dict(split(a, "="; limit=2) for a in ARGS), "out", joinpath(M.PKG_DIR, "results", "figures", "rank_stats.jld2"))
d = M.load_data(); G = M.n_genes(d); sp = M.pretrain_split(d)

# counts[g, r] = train profiles with gene g at rank r
C = zeros(Int, G, G)
for c in Iterators.partition(sp.train, 4096)
    R = M.gene_ranks(view(d.X, :, c), d.medians)
    for j in axes(R, 2), g in 1:G; C[g, R[g, j]] += 1; end
end
ent(p) = (p = p[p .> 0] ./ sum(p); -sum(p .* log2.(p)))
H_rank = [ent(view(C, :, r)) for r in 1:G]       # which gene sits at rank r
H_gene = [ent(view(C, g, :)) for g in 1:G]       # which rank gene g takes

# lookups on the pretraining val samples (all tokens): RTF task = gene given rank, ETF task = rank given gene; top-k by train frequency
val = sp.val[1:min(5000, length(sp.val))]; Rv = M.gene_ranks(d.X[:, val], d.medians)
ks = (1, 5, 10)
pos_gene = [invperm(sortperm(view(C, :, r); rev=true)) for r in 1:G]   # position of each gene in rank r's frequency order
pos_rank = [invperm(sortperm(view(C, g, :); rev=true)) for g in 1:G]   # position of each rank in gene g's frequency order
rtf_hit = zeros(G, 3); etf_hit = zeros(G, 3); etf_within = zeros(G, 3); ce_rtf = 0.0; ce_etf = 0.0
Pr = (C .+ 0.5) ./ sum(C .+ 0.5; dims=1); Pg = (C .+ 0.5) ./ sum(C .+ 0.5; dims=2)
modal_rank = [argmax(view(C, g, :)) for g in 1:G]
for j in axes(Rv, 2), g in 1:G
    r = Rv[g, j]
    for (i, k) in enumerate(ks)
        rtf_hit[r, i] += pos_gene[r][g] <= k; etf_hit[g, i] += pos_rank[g][r] <= k; etf_within[g, i] += abs(modal_rank[g] - r) <= k
    end
    global ce_rtf -= log(Pr[g, r]); global ce_etf -= log(Pg[g, r])
end
n = length(val)
jldsave(out; H_rank, H_gene, ks=collect(ks), rtf_lookup_by_rank=rtf_hit ./ n, etf_lookup_by_gene=etf_hit ./ n, etf_within_by_gene=etf_within ./ n,
        rtf_lookup=vec(sum(rtf_hit; dims=1)) ./ (n * G), etf_lookup=vec(sum(etf_hit; dims=1)) ./ (n * G), etf_within=vec(sum(etf_within; dims=1)) ./ (n * G),
        ce_rtf=ce_rtf / (n * G), ce_etf=ce_etf / (n * G), n_val=n, n_train=length(sp.train))
@printf("entropy per rank %.2f-%.2f bits (max %.2f); lookup top1/5/10 RTF %.4f %.4f %.4f (CE %.3f), ETF %.4f %.4f %.4f (CE %.3f)\n",
        extrema(H_rank)..., log2(G), (vec(sum(rtf_hit; dims=1)) ./ (n * G))..., ce_rtf / (n * G), (vec(sum(etf_hit; dims=1)) ./ (n * G))..., ce_etf / (n * G))
