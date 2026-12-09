module LincsFM

# LINCS L1000 transformer experiments: expression (ETF) vs rank (RTF) input, pretraining objectives, finetuning, baselines

using CUDA, Flux, Functors, JLD2, LinearAlgebra, NNlib, Optimisers, Printf, Random, Statistics, StatsBase, TOML, Dates
import PyCall

const PKG_DIR = dirname(@__DIR__)   # thesis/lincs

include("models/fastattn.jl")
using .FastAttn: attend

include("data/data.jl")
include("data/lvl3.jl")
include("inputs.jl")
include("models/transformer.jl")
include("models/encoder.jl")
include("models/heads.jl")
include("models/classifier.jl")
include("models/regressor.jl")
include("objectives/objective.jl")
include("objectives/mlm.jl")
include("objectives/erecon.jl")
include("objectives/lrecon.jl")
include("train/common.jl")
include("train/checkpoint.jl")
include("train/diag.jl")
include("train/pretrain.jl")
include("train/classify.jl")
include("train/finetune.jl")
include("log.jl")
include("eval/eval.jl")
include("eval/lvl3.jl")
include("baselines/baselines.jl")
include("baselines/linear_lvl3.jl")
include("train/regress.jl")

export LincsData, load_data, labels, pretrain_split, finetune_split
export Input, ETF, RTF, parse_input, gene_ranks, rank_features
export Encoder, Classifier, MLM, ERecon, LRecon, objective_from
export pretrain, finetune, load_config, load_encoder
export baseline, lda_baseline, trivial_baselines
export run_probe, run_health, run_bootstrap
export Lvl3Task, lvl3_task, lvl3_split, well_inputs, predict_conditions, score_lvl3, score_lvl3_plate, plate_design, lvl3_drug_ceiling
export Regressor, MLPRegressor, finetune_lvl3, baseline_lvl3, lvl3_linear_baselines

end
