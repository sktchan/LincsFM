# lvl3 regressors: reference profile + target / plate embeddings -> target treated profile (one value per gene)

# transformer: encoder states of the reference profile + (target + plate) embedding on every token -> one value per gene
struct Regressor{E<:Encoder,T,P,H}
    encoder::E
    target::T
    plate::P
    head::H
end
Flux.@layer Regressor

Regressor(enc::Encoder, n_targets::Int, n_plates::Int; hidden_dim::Int = 128, drop_prob::Float64 = 0.1) =
    (D = embed_dim(enc); Regressor(enc, Flux.Embedding(n_targets => D), Flux.Embedding(n_plates => D),
                                   Flux.Chain(Flux.Dense(D => hidden_dim, gelu), Flux.Dropout(drop_prob), Flux.Dense(hidden_dim => 1))))

# MLP baseline: [reference input features, target embedding, plate embedding] -> genes
struct MLPRegressor{T,P,M}
    target::T
    plate::P
    mlp::M
end
Flux.@layer MLPRegressor

# the forward pass in two parts so evaluation encodes each drug once: drug part (reference input only), then wells
lvl3_drug(m::Regressor, x) = encode(m.encoder, x)
lvl3_drug(::MLPRegressor, x) = x
function lvl3_head(m::Regressor, h, target, plate)
    c = m.target(target) .+ m.plate(plate)
    y = m.head(h .+ reshape(c, size(c, 1), 1, size(c, 2)))
    return reshape(y, size(y, 2), size(y, 3))
end
lvl3_head(m::MLPRegressor, x, target, plate) = m.mlp(vcat(x, m.target(target), m.plate(plate)))
(m::Union{Regressor,MLPRegressor})(x, target, plate) = lvl3_head(m, lvl3_drug(m, x), target, plate)
