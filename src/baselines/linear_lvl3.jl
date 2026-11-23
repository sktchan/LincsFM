# lvl3 linear baselines: [R, target one-hot, plate one-hot]; ids = IDs only, ridge = penalty on R only (IDs unpenalized), linear = no penalty

struct Lvl3Linear
    xbar::Vector{Float64}; ybar::Vector{Float64}
    V::Matrix{Float64}; values::Vector{Float64}; E::Matrix{Float64}
    Cp::Matrix{Float64}; B::Matrix{Float64}; HI::Matrix{Float64}
    nt::Int
end

# exact sufficient statistics of the training wells from count matrices (no dense feature matrix); IDs partialled out of R
function Lvl3Linear(t::Lvl3Task, train)
    G, D = size(t.R); T = length(t.targets); P = length(t.plates)
    d = t.cond_drug[t.well_cond[train]]; tg = t.cond_target[t.well_cond[train]]; p = t.well_plate[train]
    n = length(train); R = Float64.(t.R)
    nd = zeros(D); Cdt = zeros(D, T); Cdp = zeros(D, P); Ctp = zeros(T, P); nt = zeros(T); np_ = zeros(P)
    Sd = zeros(G, D); St = zeros(G, T); Sp = zeros(G, P)
    for (i, w) in enumerate(train)
        nd[d[i]] += 1; Cdt[d[i], tg[i]] += 1; Cdp[d[i], p[i]] += 1; Ctp[tg[i], p[i]] += 1; nt[tg[i]] += 1; np_[p[i]] += 1
        y = view(t.Y, :, w); Sd[:, d[i]] .+= y; St[:, tg[i]] .+= y; Sp[:, p[i]] .+= y
    end
    XX = [R * (nd .* R') R * Cdt R * Cdp; (R * Cdt)' Diagonal(nt) Ctp; (R * Cdp)' Ctp' Diagonal(np_)]
    XY = [R * Sd'; St'; Sp']
    xbar = vcat(R * nd, nt, np_) ./ n; ybar = vec(sum(Sd; dims=2)) ./ n
    Gc = XX .- n .* (xbar * xbar'); H = XY .- n .* (xbar * ybar')
    A, Bm, C = Gc[1:G, 1:G], Gc[1:G, G+1:end], Gc[G+1:end, G+1:end]
    Cp = pinv(Symmetric((C + C') ./ 2))
    HI = H[G+1:end, :]
    As = A - Bm * Cp * Bm'
    ev = eigen(Symmetric((As + As') ./ 2))
    return Lvl3Linear(xbar, ybar, ev.vectors, max.(ev.values, 0.0), ev.vectors' * (H[1:G, :] - Bm * Cp * HI), Cp, Bm, HI, T)
end

# weights for alpha (nothing = IDs only, 0 = minimum-norm least squares)
function lvl3_weights(m::Lvl3Linear, alpha)
    G = size(m.V, 1)
    if alpha === nothing
        WR = zeros(G, size(m.E, 2))
    else
        inv = alpha == 0 ? (keep = m.values .> maximum(m.values) * length(m.values) * eps(Float64); [k ? 1 / v : 0.0 for (k, v) in zip(keep, m.values)]) :
                           1 ./ (m.values .+ alpha)
        WR = m.V * (inv .* m.E)
    end
    return WR, m.Cp * (m.HI - m.B' * WR)
end

# centred condition features: R of the drug; target one-hot; plate weights = share of the condition's wells on each plate
function lvl3_features(m::Lvl3Linear, t::Lvl3Task, conds)
    G = size(m.V, 1)
    XR = Float64.(t.R[:, t.cond_drug[conds]]) .- m.xbar[1:G]
    XI = zeros(length(m.xbar) - G, length(conds))
    for (j, c) in enumerate(conds)
        XI[t.cond_target[c], j] = 1
        ws = cond_wells(t, c)
        for w in ws
            XI[m.nt + t.well_plate[w], j] += 1 / length(ws)
        end
    end
    return XR, XI .- m.xbar[G+1:end]
end

function lvl3_linear_predict(m::Lvl3Linear, t::Lvl3Task, conds, alpha; features = lvl3_features(m, t, conds))
    WR, WI = lvl3_weights(m, alpha)
    return WR' * features[1] .+ WI' * features[2] .+ m.ybar
end

const LVL3_ALPHAS = [10.0^k for k in -6:6]

# ids / ridge / linear for one split; ridge alpha = best validation mean-over-targets median per-gene r (ties: smaller)
function lvl3_linear_baselines(t::Lvl3Task, s; alphas = LVL3_ALPHAS, min_test::Integer = 20)
    sp = lvl3_split(t, s)
    m = Lvl3Linear(t, sp.train)
    fv, ft = lvl3_features(m, t, sp.val), lvl3_features(m, t, sp.test)
    val = Dict(a => score_summary(score_lvl3(t, sp.val, lvl3_linear_predict(m, t, sp.val, a; features=fv); min_test)) for a in alphas)
    alpha = first(sort(alphas; by = a -> (isnan(val[a]) ? Inf : -val[a], a)))
    pred = Dict(name => lvl3_linear_predict(m, t, sp.test, a; features=ft) for (name, a) in (("ids", nothing), ("ridge", alpha), ("linear", 0)))
    return (alpha = alpha, val = val, test = sp.test, pred = pred, base = pred["ids"], model = m)
end
