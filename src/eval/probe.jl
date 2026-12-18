# frozen encoder probe: shrinkage LDA on mean-pooled layer states for drug, drug after cell-line centring, and cell line

const PROBE_COLS = ["drug_h2", "drug_clc_h2", "drug_meanstd", "cell_h2", "drug_all", "drug_clc_all", "cell_all", "drug_h0", "drug_h1"]

# encoder to probe and its input name; random[:seed] = default arch, Random.seed!(seed), default init (as the old random:seed)
function probe_encoder(ckpt::AbstractString, input_name::AbstractString, num_genes::Int;
                       random::Bool = false, init_seed::Int = 0)
    if startswith(ckpt, "random")
        seed = occursin(':', ckpt) ? parse(Int, split(ckpt, ':')[2]) : 0
        Random.seed!(seed)
        enc = Encoder(parse_input(input_name); n_genes=num_genes,
                      embed_dim=DEFAULTS["embed_dim"], hidden_dim=DEFAULTS["hidden_dim"],
                      n_heads=DEFAULTS["n_heads"], n_layers=DEFAULTS["n_layers"], drop_prob=0.1)
        return enc, input_name, DEFAULTS
    end
    enc, pt_cfg, _ = load_encoder(ckpt; random, init_seed)
    return enc, pt_cfg["input"], pt_cfg
end

# pooled token states of every layer and the last layer's token sd (D x n_samples each)
function pooled_states(enc::Encoder, Xin::AbstractMatrix; bs::Int = 50)
    model = eval_device(enc)
    D = embed_dim(enc)
    n_samples = size(Xin, 2)
    n_layers = length(enc.layers.layers)
    pools = [zeros(Float32, D, n_samples) for _ in 0:n_layers]
    sd_last = zeros(Float32, D, n_samples)
    for start in 1:bs:n_samples
        cols = start:min(start + bs - 1, n_samples)
        states = token_states(model, dev(Xin[:, cols]))
        for l in eachindex(states)
            pools[l][:, cols] .= Array(meanpool(states[l]))
        end
        sd_last[:, cols] .= Array(dropdims(std(states[end], dims=2, corrected=false), dims=2))
    end
    return pools, sd_last
end

function run_probe(cfg::Dict; data::Union{Nothing,LincsData} = nothing)
    t_start = time()
    name = string(cfg["name"])
    ckpt = String(rstrip(string(cfg["ckpt"]), '/'))
    max_train = get(cfg, "ntr", 60000)
    max_val = get(cfg, "nva", 10000)
    batch_size = get(cfg, "probe_bs", 50)
    notes = string(get(cfg, "notes", ""))
    is_input = ckpt == "input"
    lincs = isnothing(data) ? load_data(cfg["data_path"]) : data
    num_genes = n_genes(lincs)

    # split exactly as finetune: level lvl2 (default) = drug split, cell line = lvl1 label of the same samples;
    # level lvl1 = cell-line split and its full test set (drug columns NaN)
    level = string(get(cfg, "level", "lvl2"))
    level in ("lvl1", "lvl2") || error("probe level must be lvl1 or lvl2, got $level")
    idx, y, class_names = labels(lincs, level)
    splits = finetune_split(lincs, idx)
    @printf("%s split: train %d val %d test %d (%d classes)\n",
            level, length(splits.train), length(splits.val), length(splits.test), length(class_names))
    # random subsets of train and val (fixed seeds), all of test
    train_pick = sort(randperm(MersenneTwister(1), length(splits.train))[1:min(max_train, length(splits.train))])
    val_pick = sort(randperm(MersenneTwister(2), length(splits.val))[1:min(max_val, length(splits.val))])
    pos = vcat(splits.train[train_pick], splits.val[val_pick], splits.test)
    cols = idx[pos]
    y_drug = level == "lvl2" ? y[pos] : Int[]
    n_drugs = level == "lvl2" ? length(class_names) : 0
    if level == "lvl2"
        cell_names = lincs.meta.cell_iname[cols]
        cell_lines = sort(unique(cell_names))
        cell_id = Dict(c => i for (i, c) in enumerate(cell_lines))
        y_cell = [cell_id[c] for c in cell_names]
        n_cell_lines = length(cell_lines)
    else
        cell_lines = class_names
        y_cell = y[pos]
        n_cell_lines = length(class_names)
    end
    n_train, n_val, n_test = length(train_pick), length(val_pick), length(splits.test)
    # columns of the probe matrices: train, then val, then test
    train_cols, val_cols, test_cols = 1:n_train, n_train+1:n_train+n_val, n_train+n_val+1:n_train+n_val+n_test
    @printf("probe sizes: train %d val %d test %d | drugs %d cell lines %d\n", n_train, n_val, n_test, n_drugs, n_cell_lines)

    gpu = "cpu"
    t_fwd = 0.0
    if is_input
        input = string(cfg["input"])
        F = if input == "etf"
            X_train = lincs.X[:, idx[splits.train]]
            gene_mu = vec(mean(X_train, dims=2))
            gene_sd = vec(std(X_train, dims=2))
            gene_sd[gene_sd .< 1f-6] .= 1f0
            X_train = nothing
            (lincs.X[:, cols] .- gene_mu) ./ gene_sd
        elseif input == "rtf"
            rank_features(gene_ranks(lincs.X[:, cols], lincs.medians), lincs.X[:, cols])
        elseif input == "raw"
            lincs.X[:, cols]
        else
            error("input reference must be etf (z), rtf (rank) or raw, got $input")
        end
        F_pca = pca_project(F, train_cols, 256)
        pools = [F_pca, F_pca, F_pca]
        sd_last = nothing
        println("input reference ($input): $(size(F, 1)) dims; h2 columns = PCA256 fit on probe train, *_all columns = all dims")
    else
        enc, input, pt_cfg = probe_encoder(ckpt, string(get(cfg, "input", "")), num_genes;
                                           random=get(cfg, "random", false), init_seed=get(cfg, "init_seed", 0))
        Xin = model_input(parse_input(input), lincs.X[:, cols], lincs, pt_cfg)
        fwd_start = time()
        pools, sd_last = pooled_states(enc, Xin; bs=batch_size)
        t_fwd = time() - fwd_start
        gpu = gpu_name()
        @printf("forward %.0f s (%.2f ms/sample) on %s\n", t_fwd, 1000 * t_fwd / size(Xin, 2), gpu)
        flush(stdout)
        Xin = nothing
        emb_dir = joinpath(cfg["results_dir"], "probe_emb")
        mkpath(emb_dir)
        jldsave(joinpath(emb_dir, "$name.jld2");
                pools, std_last=sd_last, ydrug=y_drug, ycell=y_cell, cell_lines, sample_idx=cols,
                ntr=n_train, nva=n_val, nte=n_test, ckpt, input)
    end
    lincs = nothing
    GC.gc()

    # readouts, each (val acc, test acc, alpha, test predictions)
    lda_start = time()
    readout(F, y_class, n_classes) = lda_readout(F, y_class, n_classes, train_cols, val_cols, test_cols)
    # drug readout after removing each cell line's mean (fit on train) and scaling to unit sd
    function centred_drug(F)
        Z = lda_zprep(F, train_cols)
        cell_means, _ = lda_group_means(Z[:, train_cols], y_cell[train_cols], n_cell_lines)
        R = Z .- cell_means[:, y_cell]
        resid_sd = std(R[:, train_cols], dims=2)
        resid_sd[resid_sd .< 1e-12] .= 1
        R ./= resid_sd
        return shrink_lda(R[:, train_cols], y_drug[train_cols], R[:, val_cols], y_drug[val_cols],
                          R[:, test_cols], y_drug[test_cols], n_drugs)
    end
    no_readout = (NaN, NaN, NaN, Int[])
    drug_readout(F) = level == "lvl2" ? readout(F, y_drug, n_drugs) : no_readout   # drug readouts only on the drug split
    centred_readout(F) = level == "lvl2" ? centred_drug(F) : no_readout
    h_last = pools[end]
    results = if is_input
        Dict("drug_h2" => drug_readout(h_last), "drug_clc_h2" => centred_readout(h_last), "drug_meanstd" => no_readout,
             "cell_h2" => readout(h_last, y_cell, n_cell_lines),
             "drug_all" => drug_readout(F), "drug_clc_all" => centred_readout(F), "cell_all" => readout(F, y_cell, n_cell_lines),
             "drug_h0" => no_readout, "drug_h1" => no_readout)
    else
        all_states = vcat(pools..., sd_last)
        Dict("drug_h2" => drug_readout(h_last), "drug_clc_h2" => centred_readout(h_last),
             "drug_meanstd" => drug_readout(vcat(h_last, sd_last)), "cell_h2" => readout(h_last, y_cell, n_cell_lines),
             "drug_all" => drug_readout(all_states), "drug_clc_all" => centred_readout(all_states),
             "cell_all" => readout(all_states, y_cell, n_cell_lines),
             "drug_h0" => drug_readout(pools[1]), "drug_h1" => drug_readout(pools[2]))
    end
    t_lda = time() - lda_start
    println(name, " ($level) | ",
            join([@sprintf("%s %.3f (val %.3f)", c, results[c][2], results[c][1]) for c in PROBE_COLS], " | "))

    col_names = vcat([:name, :input, :ckpt], Symbol.(PROBE_COLS .* "_test"),
                     [:ntr, :nva, :nte, :val_accs, :gpu, :fwd_s, :lda_s, :total_s, :notes])
    col_values = vcat(Any[name, is_input ? "input_" * input : input, ckpt],
                      Any[results[c][2] for c in PROBE_COLS],
                      Any[n_train, n_val, n_test],
                      Any[join([@sprintf("%.4f", results[c][1]) for c in PROBE_COLS], "/"), replace(gpu, ' ' => '_'),
                          round(Int, t_fwd), round(Int, t_lda), round(Int, time() - t_start), isempty(notes) ? "-" : notes])
    row = NamedTuple{Tuple(col_names)}(Tuple(col_values))
    append_row(joinpath(cfg["results_dir"], "probe.tsv"), row)
    println("appended to ", joinpath(cfg["results_dir"], "probe.tsv"))
    return row
end
