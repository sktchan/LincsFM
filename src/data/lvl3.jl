# lvl3 data: seen-target / unseen-drug regression from the LINCS data + an index file (sample ids, conditions, plates, drug splits)

struct Lvl3Task
    name::String
    genes::Vector{String}; gene_ids::Vector{String}
    drugs::Vector{String}
    R::Matrix{Float32}             # genes x drugs: reference treated profile (mean of the reference wells, raw Level 3)
    targets::Vector{String}; plates::Vector{String}
    Y::Matrix{Float32}             # genes x wells: target treated wells, ordered by condition
    well_cond::Vector{Int}; well_plate::Vector{Int}; well_rna::Vector{Int}; well_sample::Vector{String}
    cond_drug::Vector{Int}; cond_target::Vector{Int}; cond_ptr::Vector{Int}
    seeds::Vector{String}
    split::Matrix{Int8}            # drugs x seeds: 1 train, 2 validation, 3 test
    py::NamedTuple                 # Python reference scores from the export (tests)
end

# copy of the task with another reference block (genes x drugs), e.g. rank features of the reference profiles
with_reference(t::Lvl3Task, R::AbstractMatrix) = Lvl3Task(t.name, t.genes, t.gene_ids, t.drugs, Matrix{Float32}(R), t.targets, t.plates, t.Y,
    t.well_cond, t.well_plate, t.well_rna, t.well_sample, t.cond_drug, t.cond_target, t.cond_ptr, t.seeds, t.split, t.py)

default_lvl3_path(ref::AbstractString = "NPC") = joinpath(PKG_DIR, "data", "lvl3_$(ref)_10uM.h5")

# task from the LINCS data (expression by sample id) and the index written by lvl3_testing/lincs/scripts/export_lvl3_index.py;
# split_key "split" = structure-clustered drug splits (default), "split_random" = the earlier random splits (Python cross-check)
function lvl3_task(d::LincsData, path::AbstractString = default_lvl3_path(); split_key::AbstractString = "split")
    f = jldopen(path, "r"); g(k) = f[k]
    g("gene_id") == d.genes.id || error("lvl3 index gene order differs from the LINCS data")
    pos = Dict(s => i for (i, s) in enumerate(d.meta.sample_id))
    col(s) = haskey(pos, s) ? pos[s] : error("lvl3 sample $s is not in the LINCS data")
    ws = g("well_sample"); rptr = Int.(g("ref_ptr")); Xr = d.X[:, col.(g("ref_sample"))]
    R = reduce(hcat, [Float32.(vec(mean(Float64.(view(Xr, :, rptr[k]:rptr[k+1]-1)); dims=2))) for k in 1:length(rptr)-1])
    ptr = Int.(g("cond_ptr"))
    well_cond = reduce(vcat, [fill(c, ptr[c+1] - ptr[c]) for c in 1:length(ptr)-1])
    py = haskey(f, "py_models") ? (models = g("py_models"), median_r = g("py_median_r"), median_r_drug = g("py_median_r_drug"),
          mse = g("py_mse"), ceiling_drug = g("py_ceiling_drug"), alpha = g("py_alpha")) : (models = String[],)
    t = Lvl3Task(splitext(basename(path))[1], g("gene_symbol"), g("gene_id"), g("drugs"), R, g("targets"), g("plates"),
                 d.X[:, col.(ws)], well_cond, Int.(g("well_plate")), Int.(g("well_rna")), ws,
                 Int.(g("cond_drug")), Int.(g("cond_target")), ptr, g("seeds"), g(split_key), py)
    close(f)
    return t
end

n_conditions(t::Lvl3Task) = length(t.cond_drug)
cond_wells(t::Lvl3Task, c::Integer) = t.cond_ptr[c]:t.cond_ptr[c+1]-1
split_index(t::Lvl3Task, s) = s isa Integer && s <= length(t.seeds) ? s : findfirst(==(string(s)), t.seeds)

# training wells and validation / test conditions of one drug split (drug groups never cross)
function lvl3_split(t::Lvl3Task, s)
    lab = t.split[:, split_index(t, s)]; cl = lab[t.cond_drug]
    return (train = findall(==(Int8(1)), cl[t.well_cond]), val = findall(==(Int8(2)), cl), test = findall(==(Int8(3)), cl))
end

# model inputs of wells: reference profile (genes x n), target and plate ids (1-based)
well_inputs(t::Lvl3Task, wells) = (x = t.R[:, t.cond_drug[t.well_cond[wells]]], target = t.cond_target[t.well_cond[wells]],
                                   plate = t.well_plate[wells])

# condition means of the observed wells (genes x n)
lvl3_truth(t::Lvl3Task, conds) = reduce(hcat, [vec(mean(view(t.Y, :, cond_wells(t, c)); dims=2)) for c in conds])

# condition predictions from any per-well predictor f(x, target, plate) -> genes x n, averaged over each condition's wells
function predict_conditions(f, t::Lvl3Task, conds; chunk::Integer = 4096)
    wells = reduce(vcat, [collect(cond_wells(t, c)) for c in conds])
    P = Matrix{Float32}(undef, size(t.Y, 1), length(wells))
    for s in 1:chunk:length(wells)
        w = wells[s:min(end, s + chunk - 1)]; inp = well_inputs(t, w)
        P[:, s:s+length(w)-1] = f(inp.x, inp.target, inp.plate)
    end
    out = similar(P, size(P, 1), length(conds)); k = 0
    for (j, c) in enumerate(conds)
        n = length(cond_wells(t, c)); out[:, j] = vec(mean(view(P, :, k+1:k+n); dims=2)); k += n
    end
    return out
end
