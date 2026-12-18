# lvl3 regressors: reference profile + target / plate embeddings -> target treated profile (one value per gene)

# transformer, as the lvl1 / lvl2 Classifier: mean-pooled encoder states of the reference profile, concatenated with the target and
# plate embeddings, -> ft_head -> one value per gene
struct Regressor{E<:Encoder,T,P,H}
    encoder::E
    target::T
    plate::P
    head::H
end
Flux.@layer Regressor

function Regressor(enc::Encoder, n_targets::Int, n_plates::Int; hidden_dim::Int = 128, drop_prob::Float64 = 0.1)
    D = embed_dim(enc)
    Regressor(
        enc, Flux.Embedding(n_targets => D), Flux.Embedding(n_plates => D),
        ft_head(3D, hidden_dim, n_genes(enc), drop_prob),   # input: [pooled reference; target; plate] (3D)
    )
end

# MLP baseline: [reference input features, target embedding, plate embedding] -> genes
struct MLPRegressor{T,P,M}
    target::T
    plate::P
    mlp::M
end
Flux.@layer MLPRegressor

# the forward pass in two parts so evaluation encodes each drug once: drug part (reference input only), then wells
lvl3_drug(m::Regressor, x) = meanpool(encode(m.encoder, x))
lvl3_drug(::MLPRegressor, x) = x
lvl3_head(m::Regressor, h, target, plate) = m.head(vcat(h, m.target(target), m.plate(plate)))
lvl3_head(m::MLPRegressor, x, target, plate) = m.mlp(vcat(x, m.target(target), m.plate(plate)))
(m::Union{Regressor,MLPRegressor})(x, target, plate) = lvl3_head(m, lvl3_drug(m, x), target, plate)
