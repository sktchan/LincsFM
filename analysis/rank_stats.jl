# rank position statistics for ch3 fig 4: entropy per rank / per gene and the frequency lookups for the MLM pretext tasks
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using LincsFM, JLD2, Statistics, Printf
const M = LincsFM

out_path = get(Dict(split(a, "="; limit=2) for a in ARGS), "out", joinpath(M.PKG_DIR, "results", "figures", "rank_stats.jld2"))
lincs = M.load_data()
num_genes = M.n_genes(lincs)
splits = M.pretrain_split(lincs)

# rank_counts[g, r] = train profiles with gene g at rank r
rank_counts = zeros(Int, num_genes, num_genes)
for cols in Iterators.partition(splits.train, 4096)
    ranks = M.gene_ranks(view(lincs.X, :, cols), lincs.medians)
    for j in axes(ranks, 2), g in 1:num_genes
        rank_counts[g, ranks[g, j]] += 1
    end
end
# entropy in bits of a count vector
function entropy_bits(p)
    p = p[p .> 0] ./ sum(p)
    -sum(p .* log2.(p))
end
H_rank = [entropy_bits(view(rank_counts, :, r)) for r in 1:num_genes]       # which gene sits at rank r
H_gene = [entropy_bits(view(rank_counts, g, :)) for g in 1:num_genes]       # which rank gene g takes

# lookups on the pretraining val samples (all tokens): RTF task = gene given rank, ETF task = rank given gene; top-k by train frequency
val_samples = splits.val[1:min(5000, length(splits.val))]
ranks_val = M.gene_ranks(lincs.X[:, val_samples], lincs.medians)
ks = (1, 5, 10)
pos_gene = [invperm(sortperm(view(rank_counts, :, r); rev=true)) for r in 1:num_genes]   # position of each gene in rank r's frequency order
pos_rank = [invperm(sortperm(view(rank_counts, g, :); rev=true)) for g in 1:num_genes]   # position of each rank in gene g's frequency order
rtf_hit = zeros(num_genes, 3)
etf_hit = zeros(num_genes, 3)
etf_within = zeros(num_genes, 3)
ce_rtf = 0.0
ce_etf = 0.0
# add-0.5 smoothed train frequencies: P(gene | rank) (columns sum to 1) and P(rank | gene) (rows sum to 1)
p_gene_at_rank = (rank_counts .+ 0.5) ./ sum(rank_counts .+ 0.5; dims=1)
p_rank_of_gene = (rank_counts .+ 0.5) ./ sum(rank_counts .+ 0.5; dims=2)
modal_rank = [argmax(view(rank_counts, g, :)) for g in 1:num_genes]
for j in axes(ranks_val, 2), g in 1:num_genes
    r = ranks_val[g, j]
    for (i, k) in enumerate(ks)
        rtf_hit[r, i] += pos_gene[r][g] <= k
        etf_hit[g, i] += pos_rank[g][r] <= k
        etf_within[g, i] += abs(modal_rank[g] - r) <= k
    end
    global ce_rtf -= log(p_gene_at_rank[g, r])
    global ce_etf -= log(p_rank_of_gene[g, r])
end
n_val = length(val_samples)
jldsave(out_path; H_rank, H_gene, ks=collect(ks),
        rtf_lookup_by_rank=rtf_hit ./ n_val, etf_lookup_by_gene=etf_hit ./ n_val, etf_within_by_gene=etf_within ./ n_val,
        rtf_lookup=vec(sum(rtf_hit; dims=1)) ./ (n_val * num_genes), etf_lookup=vec(sum(etf_hit; dims=1)) ./ (n_val * num_genes),
        etf_within=vec(sum(etf_within; dims=1)) ./ (n_val * num_genes),
        ce_rtf=ce_rtf / (n_val * num_genes), ce_etf=ce_etf / (n_val * num_genes), n_val, n_train=length(splits.train))
@printf("entropy per rank %.2f-%.2f bits (max %.2f); lookup top1/5/10 RTF %.4f %.4f %.4f (CE %.3f), ETF %.4f %.4f %.4f (CE %.3f)\n",
        extrema(H_rank)..., log2(num_genes), (vec(sum(rtf_hit; dims=1)) ./ (n_val * num_genes))..., ce_rtf / (n_val * num_genes),
        (vec(sum(etf_hit; dims=1)) ./ (n_val * num_genes))..., ce_etf / (n_val * num_genes))
