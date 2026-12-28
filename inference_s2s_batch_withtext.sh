#!/bin/bash
export CUDA_VISIBLE_DEVICES=5
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
#export LD_LIBRARY_PATH=/home/v-wenxichen/anaconda3/envs/slam/lib:$LD_LIBRARY_PATH
export PYDEVD_WARN_SLOW_RESOLVE_TIMEOUT=2
export CUDA_LAUNCH_BLOCKING=1


code_dir=examples/s2s

whisper_size=large-v3                  # tiny base small medium large-v3
speech_encoder_path="/home/student/Lalaram/nfsshare/Adarsh/SLAM/models/Encoder/${whisper_size}.pt"  # replace this with your own whisper model path (different whisper size)
llm_path="/home/student/Lalaram/nfsshare/Adarsh/SLAM/models/LLM/Qwen2-0.5B"
#llm_path="/DATA/Lalaram/SLAM_omni_Jsn/SLAM-LLM/model/Qwen2-0.5B"
codec_decoder_path="/home/student/Lalaram/nfsshare/Adarsh/SLAM/models/Decoder/pretrained_models/CosyVoice-300M-SFT" # replace this with your own CosyVoice model path

encoder_dim=1280                     # 384 512 768 896 1024 1280 
mel_size=128                         # 80 128 (128 for whisper-large only, 80 for others)
llm_dim=896                         # 896 1536 2048 3584  -> 0.5B 1.5B 3B 7B

task_type=s2s
split_size=0.002

# vocabulary settings
code_layer=3                        # 1 single semantic code layer   2 3 4 5 6 7 8 group semantic code layers 
total_audio_vocabsize=4160          # the vocab size of the codec token
llm_vocabsize=152000                # the vocab size of the LLM model (Qwen2 here)
total_vocabsize=$((total_audio_vocabsize + llm_vocabsize))

# code settings
code_type=CosyVoice                 # CosyVoice or SNAC
codec_decoder_type=CosyVoice
num_latency_tokens=0                # number of latency tokens (same as the number in training)
do_layershift=false                 # if false, tokens in each layers use the same codebook, otherwise, use different codebooks

#ckpt_path=/DATA/Lalaram/SLAM_omni/SLAM-LLM/models/Qwen2-0.5b-whisper_small-latency0-group3-single-round-English-20250201T121121Z-002/Qwen2-0.5b-whisper_small-latency0-group3-single-round-English
#ckpt_path=/DATA/Lalaram/SLAM_omni_Jsn/SLAM-LLM/model/Qwen2.5-7B-Instruct
#ckpt_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/Lin/s2s_epoch_2_step_45147
#ckpt_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/Lin/fr-en/s2s_epoch_2_step_12702
#ckpt_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/Lin/s2s_epoch_2_step_45147
ckpt_path=/home/student/Lalaram/nfsshare/lalaram/SLAM/student_checkpoits/s2s_train_v4-Qwen2-0.5B_fr-en_student-main-gpu1-btz8-lr1e-4-fp16-epochs10-whisper_large-v3-latency0-group3/s2s_epoch_3_step_12352
#jsonl dataset
manifest_format=jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/bhasaanuvad/man_ki_baat/hi-en/SLAM_Json/test_manifest.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/chinese_data/giga-zh-en-new-text-tokens/18-1k_test_output.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/chinese_data/s3-tokens/flores-101/only_male-fleurs_zh2en_prompt_format.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/manm-Urdu-English/test_manifest.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/mann-ban-en/Transliteration/test_manifest.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/mann-Hindi-en/Transliteration/test_manifest.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/new_French_English/1ktest_tokenized1.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/fr-en-text-tokens/key-18-1kfiltered_test_output.jsonl
val_data_path=/home/student/Lalaram/nfsshare/Adarsh/SLAM/Multilingual_folders/new_French_English_datasets/221ktest_tokenized1.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/SpanishSLAM/1ktest_manifest.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/chinese_data/s3-tokens/seamless/training/1test.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/chinese_data/s3-tokens/GigaST_txt/test1K.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/chinese_data/s3-tokens/Gigast/1ktest_giga.jsonl
#val_data_path=/Data1/Lalaram/SLAM-LLM/SLAM-LLM/dataset/chinese_data/s3-tokens/flores-101/FLORES-101_zh2en.jsonl
#val_data_path=/DATA/Lalaram/SLAM_omni/SLAM-LLM/Dataset/VoiceAssistant-400K-SLAM-Omni/data/test_manifest.jsonl

# huggingface dataset
#manifest_format=parquet
#val_data_path="/DATA/Lalaram/SLAM_omni/SLAM-LLM/Dataset/VoiceAssistant-400K-SLAM-Omni/data3"
load_from_cache_file=false
dataset_sample_seed=777

# model settings
group_decode=true
group_decode_adapter_type=linear

# decode config
text_repetition_penalty=1.2
audio_repetition_penalty=1.2        # default 1.0, set to 1.2 for reduce silence
max_new_tokens=1000               # 500 for SNAC, 3000 for CosyVoice-single
do_sample=false
top_p=1.0
top_k=0
temperature=1.0
decode_text_only=false

output_text_only=false
speech_sample_rate=22050            # 22050 for CosyVoice, 24000 for SNAC
inference_online=false
#audio_prompt_path=./examples/s2s/audio_prompt/zh/prompt_6.wav      # replace this with your own audio prompt path or our provided audio prompt path
#audio_prompt_path=./examples/s2s/audio_prompt/fr1/common_voice_fr_1730196021.wav
audio_prompt_path=/home/student/Lalaram/SLAM-LLM-NEW/SLAM-LLM/examples/s2s/audio_prompt/en/prompt_2.wav      # replace this with your own audio prompt path or our provided audio prompt path

decode_log=$ckpt_path/student-fr-en_s2s_decode_${split}_trp${text_repetition_penalty}_arp${audio_repetition_penalty}_seed${dataset_sample_seed}_greedy
if [ "$do_sample" = true ] ; then
    decode_log=$ckpt_path/s2s_decode_${split}_trp${text_repetition_penalty}_arp${audio_repetition_penalty}_seed${dataset_sample_seed}_sampling_topk${top_k}_topp${top_p}_temp${temperature}
fi

if [ "$decode_text_only" = true ] ; then
    decode_log=$decode_log"_text_only"
fi

# -m debugpy --listen 5678 --wait-for-client
/home/student/miniconda3/envs/Lalaram_slam_new/bin/python3 $code_dir/inference_s2s18.py \
        --config-path "conf" \
        --config-name "prompt.yaml" \
        hydra.run.dir=$ckpt_path \
        ++model_config.llm_name=student-Qwen2-0.5B-fr-en \
        ++model_config.llm_path=$llm_path \
        ++model_config.llm_dim=$llm_dim \
        ++model_config.encoder_name=whisper \
        ++model_config.encoder_projector_ds_rate=5 \
        ++model_config.encoder_path=$speech_encoder_path \
        ++model_config.encoder_dim=$encoder_dim \
        ++model_config.encoder_projector=linear \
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

# bash ./examples/s2s/scripts/inference/inference_s2s_batch.sh
#++model_config.encoder_projector=linear \
#        ++model_config.encoder_projector=q-former \
 #       ++model_config.qformer_layers=6 \
#        ++model_config.encoder_projector=linear \
 #       ++model_config.encoder_projector=cov1d-linear \
