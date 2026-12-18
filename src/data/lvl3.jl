# lvl3 data: seen-target / unseen-drug regression from the LINCS data + an index file (sample ids, conditions, plates, drug splits)

struct Lvl3Task
    name::String
    genes::Vector{String}
    gene_ids::Vector{String}
    drugs::Vector{String}
    R::Matrix{Float32}             # genes x drugs: reference treated profile (mean of the reference wells, raw Level 3)
    targets::Vector{String}
    plates::Vector{String}
    Y::Matrix{Float32}             # genes x wells: target treated wells, ordered by condition
    well_cond::Vector{Int}
    well_plate::Vector{Int}
    well_rna::Vector{Int}
    well_sample::Vector{String}
    cond_drug::Vector{Int}
    cond_target::Vector{Int}
    cond_ptr::Vector{Int}          # wells of condition c: cond_ptr[c]:cond_ptr[c+1]-1
    seeds::Vector{String}
    split::Matrix{Int8}            # drugs x seeds: 1 train, 2 validation, 3 test
    py::NamedTuple                 # Python reference scores from the export (tests)
end

# copy of the task with another reference block (genes x drugs), e.g. rank features of the reference profiles
with_reference(task::Lvl3Task, R::AbstractMatrix) = Lvl3Task(
    task.name, task.genes, task.gene_ids, task.drugs, Matrix{Float32}(R), task.targets, task.plates, task.Y,
    task.well_cond, task.well_plate, task.well_rna, task.well_sample, task.cond_drug, task.cond_target,
    task.cond_ptr, task.seeds, task.split, task.py,
)

default_lvl3_path(ref::AbstractString = "NPC") = joinpath(PKG_DIR, "data", "lvl3_$(ref)_10uM.h5")

# task from the LINCS data (expression by sample id) and the index written by lvl3_testing/lincs/scripts/export_lvl3_index.py;
# split_key "split" = structure-clustered drug splits (default), "split_random" = the earlier random splits (Python cross-check)
function lvl3_task(lincs::LincsData, path::AbstractString = default_lvl3_path(); split_key::AbstractString = "split")
    index_file = jldopen(path, "r")
    entry(k) = index_file[k]
    entry("gene_id") == lincs.genes.id || error("lvl3 index gene order differs from the LINCS data")
    pos = Dict(s => i for (i, s) in enumerate(lincs.meta.sample_id))   # sample id -> column of X
    col(s) = haskey(pos, s) ? pos[s] : error("lvl3 sample $s is not in the LINCS data")
    well_samples = entry("well_sample")
    ref_ptr = Int.(entry("ref_ptr"))   # reference wells of drug k: ref_ptr[k]:ref_ptr[k+1]-1
    X_ref = lincs.X[:, col.(entry("ref_sample"))]
    # reference profile of each drug: mean of its reference wells (in Float64)
    R = reduce(hcat, [
        Float32.(vec(mean(Float64.(view(X_ref, :, ref_ptr[k]:ref_ptr[k+1]-1)); dims=2)))
        for k in 1:length(ref_ptr)-1
    ])
    cond_ptr = Int.(entry("cond_ptr"))
    well_cond = reduce(vcat, [fill(c, cond_ptr[c+1] - cond_ptr[c]) for c in 1:length(cond_ptr)-1])
    py = if haskey(index_file, "py_models")
        (
            models = entry("py_models"),
            median_r = entry("py_median_r"),
            median_r_drug = entry("py_median_r_drug"),
            mse = entry("py_mse"),
            ceiling_drug = entry("py_ceiling_drug"),
            alpha = entry("py_alpha"),
        )
    else
        (models = String[],)
    end
    task = Lvl3Task(
        splitext(basename(path))[1], entry("gene_symbol"), entry("gene_id"), entry("drugs"), R,
        entry("targets"), entry("plates"), lincs.X[:, col.(well_samples)], well_cond,
        Int.(entry("well_plate")), Int.(entry("well_rna")), well_samples,
        Int.(entry("cond_drug")), Int.(entry("cond_target")), cond_ptr, entry("seeds"), entry(split_key), py,
    )
    close(index_file)
    return task
end

n_conditions(task::Lvl3Task) = length(task.cond_drug)
cond_wells(task::Lvl3Task, c::Integer) = task.cond_ptr[c]:task.cond_ptr[c+1]-1

# split number (1-5) of a split given by number or by seed name (e.g. "42")
function split_index(task::Lvl3Task, split_id)
    if split_id isa Integer && split_id <= length(task.seeds)
        split_id
    else
        findfirst(==(string(split_id)), task.seeds)
    end
end

# training wells and validation / test conditions of one drug split (drug groups never cross)
function lvl3_split(task::Lvl3Task, split_id)
    drug_part = task.split[:, split_index(task, split_id)]   # 1 train, 2 validation, 3 test
    cond_part = drug_part[task.cond_drug]
    return (
        train = findall(==(Int8(1)), cond_part[task.well_cond]),
        val = findall(==(Int8(2)), cond_part),
        test = findall(==(Int8(3)), cond_part),
    )
end

# model inputs of wells: reference profile (genes x n), target and plate ids (1-based)
well_inputs(task::Lvl3Task, wells) = (
    x = task.R[:, task.cond_drug[task.well_cond[wells]]],
    target = task.cond_target[task.well_cond[wells]],
    plate = task.well_plate[wells],
)

# condition means of the observed wells (genes x n)
function lvl3_truth(task::Lvl3Task, conds)
    reduce(hcat, [vec(mean(view(task.Y, :, cond_wells(task, c)); dims=2)) for c in conds])
end

# condition predictions from any per-well predictor(x, target, plate) -> genes x n, averaged over each condition's wells
function predict_conditions(predictor, task::Lvl3Task, conds; chunk::Integer = 4096)
    wells = reduce(vcat, [collect(cond_wells(task, c)) for c in conds])
    well_preds = Matrix{Float32}(undef, size(task.Y, 1), length(wells))
    for start in 1:chunk:length(wells)
        chunk_wells = wells[start:min(end, start + chunk - 1)]
        inputs = well_inputs(task, chunk_wells)
        well_preds[:, start:start+length(chunk_wells)-1] = predictor(inputs.x, inputs.target, inputs.plate)
    end
    out = similar(well_preds, size(well_preds, 1), length(conds))
    offset = 0
    for (j, c) in enumerate(conds)
        n_wells = length(cond_wells(task, c))
        out[:, j] = vec(mean(view(well_preds, :, offset+1:offset+n_wells); dims=2))
        offset += n_wells
    end
    return out
end
