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
text_branch_enabled=true          # set true to run the TA baseline instead
use_informed_semantic_init=true
semantic_embed_init_path=/home/init/sem_embed_05b_input.pt
semantic_embed_init_out_path=""    # only needed for untied models (e.g. 7B) -- leave empty for 0.5B
use_contrastive_alignment=true    # set true to also test mitigation #4 on top of this run
lambda_contrastive=0.1
contrastive_temperature=0.07

# === Testing the NEW per-position local cross-attentive projector
# (encoder_projector="local_crossattn") in isolation -- both the gated
# projector and the LLM-layer cross-attention adapter are disabled below,
# so results can be attributed to this mechanism alone. ===
encoder_projector=local_crossattn_hierarchical    # B1 ACTIVE
local_crossattn_num_heads=8
local_crossattn_gate_init=-2.0
gate_init=-3.0

# === A1/A2 improvements -- defaulted to no-op values (exact original
# behavior) so this run is unaffected unless you deliberately change them.
# See earlier discussion for what each does. ===
local_crossattn_overlap=2          # A1 ACTIVE (combined with B1)
local_crossattn_gate_min=0.1       # A2 ACTIVE (combined with B1)
local_crossattn_gate_max=0.9       # A2 ACTIVE (combined with B1)
local_crossattn_global_gate_init=-2.0   # B1 Stage 2 gate -- near-zero start, same rationale as everything else

# === NEW: gated cross-attention adapter (heavier novelty item, "optional
# heavier version"). Wraps the last N decoder layers so the LLM can
# re-attend to the RAW (un-projected) Whisper encoder states at every
# generation step, not just the one-shot compressed projector prefix.
# TRAINING-ONLY for now -- generate()/stream_generate() are not yet wired. ===
use_cross_attn_adapter=false
num_cross_attn_layers=4
cross_attn_gate_init=-2.0
# =============================================================================

# dataset settings
manifest_format=jsonl
train_data_path=/home/Multilingual_folders/new_French_English_datasets/student_train_tokenized1.jsonl
val_data_path=/home/Multilingual_folders/new_French_English_datasets/student_dev_tokenized1.jsonl
#train_data_path=/home/student/Lalaram/nfsshare/Adarsh/SLAM/Multilingual_folders/German-Eng/student_train_manifest.jsonl
#val_data_path=/home/student/Lalaram/nfsshare/Adarsh/SLAM/Multilingual_folders/German-Eng/student_dev_manifest.jsonl
#train_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/German-Eng/train_manifest.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/German-Eng/dev_manifest.jsonl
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
exp_name="s2s_train_TL_fr-en_local_crossatt_b1_a1a2_withtextcont1-${llm_name}-gpu${num_gpus}-btz${batch_size_training}-lr${lr}-fp16-epochs${num_epochs}-whisper_${whisper_size}-latency${num_latency_tokens}-group${code_layer}"
wandb_entity_name=lucky_arya_004
wandb_project_name=test_Qwen2-0.5B-fr-en1-TL

home_dir=/home/LLM-NEW/LLM
output_dir=/home/student_checkpoits/$exp_name

# === Warm-start: currently EMPTY (fresh-start run) ===
# The de-en checkpoint previously used here to keep this a fair comparison
# against the other mechanisms tested on this machine (gated,
# cross-attention) no longer exists on disk (confirmed via
# FileNotFoundError). Set to "" for now -- fresh init, no crash.
#
# Fill in a real, currently-existing checkpoint path once located, to
# restore the fair-comparison warm-start. NOTE: do not warm-start from
# the cross-attention run's own checkpoint instead -- that run's
# projector was plain "linear" (flat keys:
# encoder_projector.linear1.weight), but LocalCrossAttentiveProjector
# wraps that same layer inside self.linear_branch (nested keys:
# encoder_projector.linear_branch.linear1.weight) -- those key names
# don't match, so strict=False loading would silently skip the
# projector's weights entirely if warm-started from that checkpoint.
#ckpt_path=/home/student/Lalaram/nfsshare/lalaram/SLAM/student_checkpoits/s2s_train_TL_fr-en_local_crossatt_b1_a1a2-Qwen2-0.5B_fr-en_TL_local_crossatt_b1_a1a2-gpu1-btz8-lr1e-4-fp16-epochs10-whisper_large-v3-latency0-group3/s2s_epoch_4_step_10137/model.pt
ckpt_path=""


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
++model_config.encoder_projector=$encoder_projector \
++model_config.local_crossattn_num_heads=$local_crossattn_num_heads \
++model_config.local_crossattn_gate_init=$local_crossattn_gate_init \
++model_config.local_crossattn_overlap=$local_crossattn_overlap \
++model_config.local_crossattn_gate_min=$local_crossattn_gate_min \
++model_config.local_crossattn_gate_max=$local_crossattn_gate_max \
++model_config.local_crossattn_global_gate_init=$local_crossattn_global_gate_init \
++model_config.gate_init=$gate_init \
++model_config.use_cross_attn_adapter=$use_cross_attn_adapter \
++model_config.num_cross_attn_layers=$num_cross_attn_layers \
++model_config.cross_attn_gate_init=$cross_attn_gate_init \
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
++train_config.resume=false \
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
        python -m debugpy --listen 5678 --wait-for-client $code_dir/finetune_s2s_TL_local_crossatt_new.py \
            --config-path "conf" \
            --config-name "prompt.yaml" \
            $hydra_args
    else
        python3 $code_dir/finetune_s2s_TL_local_crossatt_new.py \
            --config-path "conf" \
            --config-name "prompt.yaml" \
            $hydra_args
    fi
else
    torchrun \
        --nnodes $num_nodes \
        --nproc_per_node $num_gpus_per_node \
        --master_port=29503 \
        $code_dir/finetune_s2s.py \
        --config-path "conf" \
        --config-name "prompt.yaml" \
        ++train_config.enable_ddp=true \
        ++train_config.enable_fsdp=false \
        $hydra_args
fi
