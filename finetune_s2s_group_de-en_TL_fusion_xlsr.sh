#!/bin/bash
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false

code_dir=examples/s2s
num_gpus_per_node=$(( $(echo ${CUDA_VISIBLE_DEVICES} | tr -cd ',' | wc -c) + 1 ))
num_nodes=1
num_gpus=$(( num_gpus_per_node * num_nodes ))

whisper_size=large-v3                  # tiny base small medium large-v3
speech_encoder_path="/home/models/Encoder/${whisper_size}.pt"
llm_path="/home/models/LLM/Qwen2-0.5B"
llm_name=Qwen2-0.5B_fr-en_TL

encoder_dim=1280                     # 384 512 768 1024 1280
mel_size=128                         # 80 128 ( only whisper-large-v3 supports 128 )
llm_dim=896                       # 896 1536 2048 3584  -> 0.5B 1.5B 3B 7B

# vocabulary settings
code_layer=1
total_audio_vocabsize=4160
llm_vocabsize=152000
total_vocabsize=$((total_audio_vocabsize + llm_vocabsize))

# code settings
code_type=CosyVoice
num_latency_tokens=0
do_layershift=false

# =============================================================================
# NEW: DS2ST-LM-TL / informed-init / contrastive-alignment settings
# =============================================================================
text_branch_enabled=false          # set true to run the TA baseline instead
use_informed_semantic_init=true
semantic_embed_init_path=/home/init/sem_embed_05b_input.pt
semantic_embed_init_out_path=""    # only needed for untied models (e.g. 7B) -- leave empty for 0.5B
use_contrastive_alignment=false    # set true to also test mitigation #4 on top of this run
lambda_contrastive=0.1
contrastive_temperature=0.07
# =============================================================================

# =============================================================================
# NEW: encoder-feature fusion design study settings -- STAGE 2 (Whisper + XLS-R)
# =============================================================================
encoder_fusion=concat_norm                 # only 'concat' implemented for multi-encoder fusion so far
second_encoder_name=xlsr
# EDIT this to your actual local XLS-R-1b directory:
second_encoder_path="/home/model/encoder/xlsr-enc/wav2vec2-xls-r-1b"
# EDIT this to match "hidden_size" in that directory's config.json -- do not
# assume it matches encoder_dim (1280) above without checking the file.
second_encoder_dim=1280
# fusion_layers is NOT used in this stage-2 run (it's stage-1-only), but
# leaving it unset is fine -- setup_feature_fusion() branches on
# second_encoder_name first and ignores fusion_layers when it's set.
# =============================================================================

# dataset settings
manifest_format=jsonl
train_data_path=/home/Multilingual_folders/new_French_English_datasets/student_train_tokenized1.jsonl
val_data_path=/home/Multilingual_folders/new_French_English_datasets/student_dev_tokenized1.jsonl
load_from_cache_file=false

# training settings
batch_size_training=8
use_fp16=true
use_peft=false
num_epochs=10
lr=1e-4
task_type=s2s
warmup_steps=1000
total_steps=1000000

# validation settings
validation_interval=3000
split_size=0.01

# model settings
group_decode=true
group_decode_adapter_type=linear

# log settings
exp_name="s2s_train_TL_notextwithini_fusionxlsr11-${llm_name}-gpu${num_gpus}-btz${batch_size_training}-lr${lr}-fp16-epochs${num_epochs}-whisper_${whisper_size}-latency${num_latency_tokens}-group${code_layer}"
wandb_entity_name=lucky_arya_004
wandb_project_name=Qwen2-0.5B-fr-en-TL

home_dir=/home/LLM-NEW/LLM
output_dir=/home//student_checkpoits/$exp_name
#output_dir=$home_dir/$exp_name

# === Warm-start (mitigation #1) ===
# Fresh start -- the second encoder (XLS-R) and the ConcatEncoderFusion
# module are both brand new, with no counterpart in any prior checkpoint.

ckpt_path=/home/student_checkpoits/s2s_train_TL_notextwithini_fusionxlsr11-Qwen2-0.5B_fr-en_TL_student_notextwithini_fusionxlsr11-gpu1-btz8-lr1e-4-fp16-epochs10-whisper_large-v3-latency0-group3/s2s_epoch_1_step_9000/model.pt

if [ "$exp_name" = "debug" ]; then
    use_wandb=false
else
    use_wandb=false
fi
wandb_exp_name=$exp_name

hydra_args="
hydra.run.dir=$output_dir \
++model_config.llm_name=$llm_name \
++model_config.llm_path=$llm_path \
++model_config.llm_dim=$llm_dim \
++model_config.encoder_name=whisper \
++model_config.encoder_projector_ds_rate=5 \
++model_config.encoder_path=$speech_encoder_path \
++model_config.encoder_dim=$encoder_dim \
++model_config.encoder_projector=linear \
++model_config.encoder_fusion=$encoder_fusion \
++model_config.second_encoder_name=$second_encoder_name \
++model_config.second_encoder_path=$second_encoder_path \
++model_config.second_encoder_dim=$second_encoder_dim \
++model_config.vocab_config.code_layer=$code_layer \
++model_config.vocab_config.total_audio_vocabsize=$total_audio_vocabsize \
++model_config.vocab_config.total_vocabsize=$total_vocabsize \
++model_config.code_type=$code_type \
++model_config.group_decode=$group_decode \
++model_config.group_decode_adapter_type=$group_decode_adapter_type \
++model_config.text_branch_enabled=$text_branch_enabled \
++model_config.use_informed_semantic_init=$use_informed_semantic_init \
++model_config.semantic_embed_init_path=$semantic_embed_init_path \
++model_config.use_contrastive_alignment=$use_contrastive_alignment \
++model_config.lambda_contrastive=$lambda_contrastive \
++model_config.contrastive_temperature=$contrastive_temperature \
++dataset_config.dataset=speech_dataset_s2s \
++dataset_config.train_data_path=$train_data_path \
++dataset_config.val_data_path=$val_data_path \
++dataset_config.input_type=mel \
++dataset_config.mel_size=$mel_size \
++dataset_config.load_second_encoder_audio=true \
++dataset_config.seed=42 \
++dataset_config.manifest_format=$manifest_format \
++dataset_config.split_size=$split_size \
++dataset_config.load_from_cache_file=$load_from_cache_file \
++dataset_config.task_type=$task_type \
++dataset_config.vocab_config.code_layer=$code_layer \
++dataset_config.vocab_config.total_audio_vocabsize=$total_audio_vocabsize \
++dataset_config.vocab_config.total_vocabsize=$total_vocabsize \
++dataset_config.code_type=$code_type \
++dataset_config.num_latency_tokens=$num_latency_tokens \
++dataset_config.do_layershift=$do_layershift \
++train_config.model_name=s2s \
++train_config.num_epochs=$num_epochs \
++train_config.freeze_encoder=true \
++train_config.resume=true \
++train_config.ckpt_path=$ckpt_path \
++train_config.freeze_llm=false \
++train_config.batching_strategy=custom \
++train_config.warmup_steps=$warmup_steps \
++train_config.total_steps=$total_steps \
++train_config.lr=$lr \
++train_config.validation_interval=$validation_interval \
++train_config.batch_size_training=$batch_size_training \
++train_config.val_batch_size=$batch_size_training \
++train_config.num_workers_dataloader=0 \
++train_config.output_dir=$output_dir \
++train_config.use_fp16=$use_fp16 \
++train_config.task_type=$task_type \
++train_config.use_peft=$use_peft \
++metric=acc \
++log_config.use_wandb=$use_wandb \
++log_config.wandb_entity_name=$wandb_entity_name \
++log_config.wandb_project_name=$wandb_project_name \
++log_config.wandb_exp_name=$wandb_exp_name \
++log_config.wandb_dir=$output_dir \
++log_config.log_file=$output_dir/exp.log \
++log_config.log_interval=100 \
"

if [[ $CUDA_VISIBLE_DEVICES != *","* ]]; then
    if [ "$exp_name" = "debug" ]; then
        python -m debugpy --listen 5678 --wait-for-client $code_dir/finetune_s2s_TL_fusion_xlsr.py \
            --config-path "conf" \
            --config-name "prompt.yaml" \
            $hydra_args
    else
        python3 $code_dir/finetune_s2s_TL_fusion_xlsr.py \
            --config-path "conf" \
            --config-name "prompt.yaml" \
            $hydra_args
    fi
else
    torchrun \
        --nnodes $num_nodes \
        --nproc_per_node $num_gpus_per_node \
        --master_port=29505 \
        $code_dir/finetune_s2s.py \
        --config-path "conf" \
        --config-name "prompt.yaml" \
        ++train_config.enable_ddp=true \
        ++train_config.enable_fsdp=false \
        $hydra_args
fi

# Usage:
#   bash examples/s2s/scripts/finetune/finetune_s2s_group_de-en_TL_fusion_xlsr.sh
#
# BEFORE RUNNING:
#   1. Set second_encoder_path above to your actual local XLS-R-1b directory.
#   2. Open that directory's config.json, read "hidden_size", and set
#      second_encoder_dim above to match (currently guessed as 1280 --
#      verify, don't trust the guess).
#   3. Make sure transformers' Wav2Vec2Model can load that directory
#      (python -c "from transformers import Wav2Vec2Model; Wav2Vec2Model.from_pretrained('<path>')")
#      as a quick sanity check before launching the full run.
#   4. Apply the slam_model_s2s_TL.py update (second_encoder wiring) and
#      fix the XLSREncoder import path inside it to match wherever your
#      encoder.py/encoder_fusion1.py file actually lives.
#
# CUDA_VISIBLE_DEVICES=5 here -- different from the concat (=3) and
# gated_residual (=4) runs so all three could in principle run at once;
# check `nvidia-smi` and adjust to a GPU that's actually free on your box.
