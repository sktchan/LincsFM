# relu MLP baselines (emlp / rmlp), as the old emlp.jl / rmlp.jl

# layer sizes n_in -> ... -> n_out: width = 0 -> tapered linearly over n_layers hidden layers; else n_layers hidden layers of
# constant width (const) or halving from width (funnel, floor n_out)
function mlp_sizes(n_in::Integer, n_out::Integer, n_layers::Integer, width::Integer; shape::AbstractString = "const")
    width == 0 && return [round(Int, n_in + (n_out - n_in) * i / (n_layers + 1)) for i in 0:n_layers+1]
    hidden = shape == "funnel" ? [max(width ÷ 2^(i-1), n_out) for i in 1:n_layers] : fill(width, n_layers)
    return [n_in; hidden; n_out]
end

# constant width h whose MLP n_in -> h (x n_layers) -> n_out has about `budget` parameters:
# (L-1)h^2 + (n_in+n_out+L)h + n_out = budget, solved as a h^2 + b h + c = 0 (positive root)
function mlp_width(n_in::Integer, n_out::Integer, n_layers::Integer, budget::Real)
    a, b, c = n_layers - 1, n_in + n_out + n_layers, n_out - budget
    return round(Int, a == 0 ? -c / b : (-b + sqrt(b^2 - 4a * c)) / (2a))
end

# Dense(relu) + Dropout per hidden layer, linear output, no input dropout
function mlp_model(sizes::Vector{Int}, drop_prob::Real)
    layers = Any[]
    for i in 1:length(sizes)-1
        is_output = i == length(sizes) - 1
        push!(layers, Flux.Dense(sizes[i] => sizes[i+1], is_output ? identity : relu))
        if !is_output
            push!(layers, Flux.Dropout(Float64(drop_prob)))
        end
    end
    return Flux.Chain(layers...)
end
