# mlm: ETF hides the value and predicts the gene's rank; RTF hides the gene and predicts which gene it is (mlm_hide = "value": RTF hides the value and predicts the rank too)

struct MLM <: Objective
    mask_ratio::Float64
    hide::Symbol   # :auto (input decides) or :value
end
MLM(r::Real) = MLM(r, :auto)

init_scheme(::MLM) = :default
hide_what(o::MLM, ::RTF) = o.hide === :value ? :value : :gene
make_heads(::MLM, D::Int, H::Int, G::Int) = (cls = class_head(D, G),)

# class of each hidden token (cpu): rank of the gene when the value is hidden, gene id when the gene is hidden
function targets(o::MLM, input::Input, Xraw, xin, hide::AbstractMatrix{Bool}, ctx)
    idx = findall(vec(hide))
    y = hide_what(o, input) === :value ? vec(gene_ranks(Xraw, ctx.medians))[idx] : mod1.(idx, size(hide, 1))
    return (idx = idx, y = Int32.(y))
end

function pretext_loss(o::MLM, input::Input, model, x, hide, t; teacher = nothing)
    h = encode(model.encoder, x, hide, hide_what(o, input))
    logits = model.heads.cls(hidden_tokens(h, t.idx))
    return Flux.logitcrossentropy(logits, Flux.onehotbatch(t.y, 1:size(logits, 1)))
end

trivial_loss(::MLM, ctx) = log(Float64(ctx.G))   # uniform over G classes
