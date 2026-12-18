# pretraining objectives: each defines its corruption, target, head and loss; one training loop (train/pretrain.jl)

abstract type Objective end

# defaults for every objective (overridden by the objective or the config)
init_scheme(::Objective) = :tok_norm
hide_what(::Objective, ::Input) = :value
uses_teacher(::Objective) = false

# hidden genes: n_hidden = ceil(num_genes * ratio) per column, one randperm per column; true = hidden
function hide_mask(num_genes::Int, batch_size::Int, ratio::Real, rng::AbstractRNG)
    n_hidden = ceil(Int, num_genes * ratio)
    hide = falses(num_genes, batch_size)
    for b in 1:batch_size
        @inbounds for g in view(randperm(rng, num_genes), 1:n_hidden)
            hide[g, b] = true
        end
    end
    return hide
end

# gather the hidden tokens: D x (number hidden)
hidden_tokens(h, idx) = reshape(h, size(h, 1), :)[:, idx]

# make_heads(objective, D, H, G): heads for embedding size D, head width H and G genes
function objective_from(cfg::Dict)
    name = cfg["objective"]
    ratio = Float64(cfg["mask_ratio"])
    if name == "mlm"
        hide = Symbol(get(cfg, "mlm_hide", "auto"))
        hide in (:auto, :value) || error("mlm_hide must be auto or value")
        return MLM(ratio, hide)
    end
    name == "erecon" && return ERecon(ratio)
    name == "lrecon" && return LRecon(ratio, Float32(cfg["ema_decay"]))
    error("unknown objective $name (mlm, erecon, lrecon)")
end
