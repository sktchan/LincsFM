# trivial label baselines on the test set: chance, majority class, and majority train class per plate / cell / (plate, dose)

# most frequent value, ties -> smallest class id
function _majority(v::AbstractVector{<:Integer})
    freq = countmap(v)
    return minimum(c for (c, n) in freq if n == maximum(values(freq)))
end

# per-key majority train class, unseen keys -> global train majority; returns accuracy and fraction of test keys seen in train
function key_majority(y_train, keys_train, y_test, keys_test)
    overall = _majority(y_train)
    groups = Dict{eltype(keys_train),Vector{Int}}()
    for (y, k) in zip(y_train, keys_train)
        push!(get!(groups, k, Int[]), y)
    end
    best = Dict(k => _majority(v) for (k, v) in groups)
    pred = [get(best, k, overall) for k in keys_test]
    return mean(pred .== y_test), mean(haskey(best, k) for k in keys_test)
end

function trivial_baselines(level::AbstractString = "lvl2"; data::Union{Nothing,LincsData} = nothing,
                           results_dir::AbstractString = joinpath(PKG_DIR, "results"))
    lincs = isnothing(data) ? load_data() : data
    idx, y, class_names = labels(lincs, level)
    splits = finetune_split(lincs, idx)
    meta = lincs.meta
    plate = meta.det_plate[idx]
    cell = meta.cell_iname[idx]
    plate_dose = collect(zip(meta.det_plate[idx], meta.pert_dose[idx]))
    y_train, y_test = y[splits.train], y[splits.test]
    n_classes = length(class_names)
    n_test = length(y_test)
    rows = NamedTuple[]
    add(kind, acc, seen) = push!(rows, (level = level, baseline = kind, n_classes = n_classes, n_train = length(y_train),
                                        n_test = n_test, acc = acc, test_key_in_train = seen))
    add("chance", 1 / n_classes, NaN)
    add("majority", mean(y_test .== _majority(y_train)), NaN)
    for (kind, k) in (("plate_majority", plate), ("cell_majority", cell), ("plate_dose_majority", plate_dose))
        add(kind, key_majority(y_train, k[splits.train], y_test, k[splits.test])...)
    end
    path = joinpath(results_dir, "trivial.tsv")
    foreach(r -> append_row(path, r), rows)
    foreach(r -> @printf("%s %-20s acc %.4f (test keys in train %.3f)\n", r.level, r.baseline, r.acc, r.test_key_in_train), rows)
    return rows
end
