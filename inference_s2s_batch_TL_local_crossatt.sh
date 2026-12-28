#!/bin/bash
export CUDA_VISIBLE_DEVICES=7
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export PYDEVD_WARN_SLOW_RESOLVE_TIMEOUT=2
export CUDA_LAUNCH_BLOCKING=1

code_dir=examples/s2s

whisper_size=large-v3
speech_encoder_path="/home/student/Lalaram/nfsshare/Adarsh/SLAM/models/Encoder/${whisper_size}.pt"
llm_path="/home/student/Lalaram/nfsshare/Adarsh/SLAM/models/LLM/Qwen2-0.5B"
codec_decoder_path="/home/student/Lalaram/nfsshare/Adarsh/SLAM/models/Decoder/pretrained_models/CosyVoice-300M-SFT"

encoder_dim=1280
mel_size=128
llm_dim=896

task_type=s2s
split_size=0.002

# vocabulary settings -- must match training exactly
code_layer=3
total_audio_vocabsize=4160
llm_vocabsize=152000
total_vocabsize=$((total_audio_vocabsize + llm_vocabsize))

# code settings
code_type=CosyVoice
codec_decoder_type=CosyVoice
num_latency_tokens=0
do_layershift=false

# =============================================================================
# Settings that MUST match how THIS SPECIFIC checkpoint (b1_a1a2) was trained.
# Source: finetune_s2s_group_fr-en_TL_local_crossatt_b1_a1a2.sh
# =============================================================================
text_branch_enabled=false

# b1_a1a2 = local_crossattn_hierarchical (B1 ACTIVE), A1 (overlap) ACTIVE, A2 (gate cap) ACTIVE
encoder_projector=local_crossattn_hierarchical
local_crossattn_num_heads=8
local_crossattn_gate_init=-2.0
gate_init=-3.0

# --- A1/A2 -- MUST match b1_a1a2's training values exactly ---
local_crossattn_overlap=2          # A1 ACTIVE in this run
local_crossattn_gate_min=0.1       # A2 ACTIVE in this run
local_crossattn_gate_max=0.9       # A2 ACTIVE in this run
# B1's Stage-2 gate -- required for hierarchical projector construction.
# Only needed for b1_a1a2/b1_a1a2_a1a2 (hierarchical); local_crossattn (a1/a2) has no such param.
local_crossattn_global_gate_init=-2.0

# Cross-attention adapter -- OFF for this checkpoint (isolated test).
use_cross_attn_adapter=false
num_cross_attn_layers=4
cross_attn_gate_init=-2.0
# =============================================================================

# Point this at the ACTUAL checkpoint produced by finetune_s2s_group_fr-en_TL_local_crossatt_b1_a1a2.sh
# (exp_name: s2s_train_TL_fr-en_local_crossatt_b1_a1a2-...). Update epoch/step once
# a real checkpoint exists on disk.
ckpt_path=/home/student/Lalaram/nfsshare/lalaram/SLAM/student_checkpoits/s2s_train_TL_fr-en_local_crossatt_b1_a1a2_newproj-Qwen2-0.5B_fr-en_TL_local_crossatt_b1_a1a2_newproj-gpu1-btz8-lr1e-4-fp16-epochs10-whisper_large-v3-latency0-group3/s2s_epoch_3_step_6352  # <-- EDIT epoch/step

#jsonl dataset
manifest_format=jsonl
val_data_path=/home/student/Lalaram/nfsshare/Adarsh/SLAM/Multilingual_folders/new_French_English_datasets/221ktest_tokenized1.jsonl
load_from_cache_file=false
dataset_sample_seed=777

# model settings
group_decode=true
group_decode_adapter_type=linear

# decode config
text_repetition_penalty=1.2
audio_repetition_penalty=1.2
max_new_tokens=1000
do_sample=false
top_p=1.0
top_k=0
temperature=1.0
decode_text_only=false

output_text_only=false
speech_sample_rate=22050
inference_online=false
audio_prompt_path=/home/student/Lalaram/SLAM-LLM-NEW/SLAM-LLM/examples/s2s/audio_prompt/en/prompt_2.wav

decode_log=$ckpt_path/TL_local_crossatt_b1_a1a2_fr-en_s2s_decode_${split}_trp${text_repetition_penalty}_arp${audio_repetition_penalty}_seed${dataset_sample_seed}_greedy
if [ "$do_sample" = true ] ; then
    decode_log=$ckpt_path/TL_local_crossatt_b1_a1a2_fr-en_s2s_decode_${split}_trp${text_repetition_penalty}_arp${audio_repetition_penalty}_seed${dataset_sample_seed}_sampling_topk${top_k}_topp${top_p}_temp${temperature}
fi

if [ "$decode_text_only" = true ] ; then
    decode_log=$decode_log"_text_only"
fi

/home/student/miniconda3/envs/Lalaram_slam_new/bin/python3 $code_dir/inference_s2s_TL_local_crossatt_new.py \
        --config-path "conf" \
        --config-name "prompt.yaml" \
        hydra.run.dir=$ckpt_path \
        ++model_config.text_branch_enabled=$text_branch_enabled \
        ++model_config.llm_name=Qwen2-0.5B \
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
        ++model_config.codec_decoder_path=$codec_decoder_path \
        ++model_config.codec_decode=true \
        ++model_config.vocab_config.code_layer=$code_layer \
        ++model_config.vocab_config.total_audio_vocabsize=$total_audio_vocabsize \
        ++model_config.vocab_config.total_vocabsize=$total_vocabsize \
        ++model_config.code_type=$code_type \
        ++model_config.codec_decoder_type=$codec_decoder_type \
        ++model_config.group_decode=$group_decode \
        ++model_config.group_decode_adapter_type=$group_decode_adapter_type \
        ++dataset_config.dataset=speech_dataset_s2s \
        ++dataset_config.val_data_path=$val_data_path \
        ++dataset_config.train_data_path=$val_data_path \
        ++dataset_config.input_type=mel \
        ++dataset_config.mel_size=$mel_size \
        ++dataset_config.inference_mode=true \
        ++dataset_config.manifest_format=$manifest_format \
        ++dataset_config.split_size=$split_size \
        ++dataset_config.load_from_cache_file=$load_from_cache_file \
        ++dataset_config.task_type=$task_type \
        ++dataset_config.seed=$dataset_sample_seed \
        ++dataset_config.vocab_config.code_layer=$code_layer \
        ++dataset_config.vocab_config.total_audio_vocabsize=$total_audio_vocabsize \
        ++dataset_config.vocab_config.total_vocabsize=$total_vocabsize \
        ++dataset_config.code_type=$code_type \
        ++dataset_config.num_latency_tokens=$num_latency_tokens \
        ++dataset_config.do_layershift=$do_layershift \
        ++train_config.model_name=s2s \
        ++train_config.freeze_encoder=true \
        ++train_config.freeze_llm=true \
        ++train_config.freeze_encoder_projector=true \
        ++train_config.freeze_group_decode_adapter=true \
        ++train_config.batching_strategy=custom \
        ++train_config.num_epochs=1 \
        ++train_config.val_batch_size=1 \
        ++train_config.num_workers_dataloader=2 \
        ++train_config.task_type=$task_type \
        ++decode_config.text_repetition_penalty=$text_repetition_penalty \
        ++decode_config.audio_repetition_penalty=$audio_repetition_penalty \
        ++decode_config.max_new_tokens=$max_new_tokens \
        ++decode_config.task_type=$task_type \
        ++decode_config.do_sample=$do_sample \
        ++decode_config.top_p=$top_p \
        ++decode_config.top_k=$top_k \
        ++decode_config.temperature=$temperature \
        ++decode_config.decode_text_only=$decode_text_only \
        ++decode_config.do_layershift=$do_layershift \
        ++decode_log=$decode_log \
        ++decode_config.num_latency_tokens=$num_latency_tokens \
        ++ckpt_path=$ckpt_path/model.pt \
        ++output_text_only=$output_text_only \
        ++inference_online=$inference_online \
        ++speech_sample_rate=$speech_sample_rate \
        ++audio_prompt_path=$audio_prompt_path

# bash ./examples/s2s/scripts/inference/inference_s2s_batch_TL_local_crossatt_b1_a1a2.sh
#
# NOTE: val_batch_size is hardcoded to 1 -- the custom generate()/
# stream_generate() decode loop only supports batch_size=1 safely.
