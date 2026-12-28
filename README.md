# DS2ST-LM: Textless LLM-Based Speech-to-Speech Translation with Codebook Initialization, Encoder Fusion, and Cross-Attentive Projection

Official code and checkpoints for **DS2ST-LM**, a textless LLM-based direct speech-to-speech translation (S2ST) framework. Frozen Whisper-large-v3 and XLS-R-1B encoders feed a projector, an LLM predicts discrete target-language semantic (S3) speech tokens, and a frozen CosyVoice decoder converts the tokens to speech, conditioned on a reference speaker prompt. No target-language text is used to train the translation model or at inference.

<!-- TODO: add paper link (arXiv / journal) when available -->

<p align="center">
  <img src="final-Textless-slam_s2s_informed_init3.pdf" alt="DS2ST-LM framework" width="520">
</p>

## Main contributions

* We systematically investigate **textless LLM-based direct S2ST**, quantify the impact of removing textual supervision relative to a text-supervised counterpart (DS2ST-LM-WT), and introduce a **codebook-informed initialization** of the semantic speech-token embeddings.
* We propose **local and hierarchical cross-attentive projectors** and **LEW (Layer and Encoder Weighted) gated fusion** of Whisper and XLS-R representations to improve speech-to-LLM mapping, particularly in the textless setting.
* We evaluate the framework across speech-encoder sizes, LLM families and scales, **multilingual training on 18 language pairs**, and **zero-shot translation** to five unseen Indic languages, together with speaker timbre preservation and naturalness.
* We construct and release **GigaS2S-1000**, a 1000-hour parallel English–Chinese speech corpus (synthetic Chinese side) for non-commercial S2ST research.

## Method

**Codebook-informed initialization.** The embeddings of the 4096 S3 tokens are initialized from the S3 tokenizer codebook as `e_v = s · U · c_v`, where `U` is a fixed random projection and `s` matches the mean norm of the text-token embeddings. This is done once before training and adds no parameters or inference cost.

**LEW fusion.** Learned softmax weights over selected layers of each encoder, followed by a frame-wise, channel-wise gated residual that adds XLS-R features to the Whisper pathway.

**Cross-attentive projectors.** The local projector lets each compressed frame group attend to its original frames (optional overlap and gate cap); the hierarchical projector adds a gated global self-attention stage.

<p align="center">
  <img src="projector_v9.pdf" alt="Local and hierarchical cross-attentive projectors" width="480">
</p>

## Results (summary)

Average ASR-BLEU on fr–en, de–en and hi–en (Qwen2-0.5B, textless). Combining LEW fusion with the hierarchical projector reduces the gap to the text-supervised model from 9.03 to 3.29 points. Full tables (nine evaluation settings, 18-pair multilingual training, zero-shot, timbre preservation) are in the paper.

## Repository structure

<!-- TODO: replace the file names below with your actual file names -->

All files are in the repository root.

```
DS2ST-LM/
├── framework.png / projectors.png     # figures used in this README
├── init_semantic_embeddings.py        # codebook-informed initialization
├── check_qwen.py
├── check_tokenizer.py
├── verify_projection_quality.py
├── check_dead_codes.py
├── train.py                           # training (TODO: actual name)
├── infer.py                           # inference (TODO: actual name)
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/Lalaramarya/DS2ST-LM.git
cd DS2ST-LM
conda create -n ds2st-lm python=3.10 -y     # TODO: confirm Python version
conda activate ds2st-lm
pip install -r requirements.txt
```

External models (download separately):

| Component | Model |
|---|---|
| Speech encoders (frozen) | `openai/whisper-large-v3`, `facebook/wav2vec2-xls-r-1b` |
| LLM backbone | `Qwen/Qwen2-0.5B` (other LLMs in the paper: Qwen2/2.5/3, Llama3.2, Gemma2, Phi-3.5-mini) |
| Speech decoder (frozen) | CosyVoice (S3 tokenizer and token-to-speech decoder) |
| ASR for ASR-BLEU | `nvidia/parakeet-tdt-0.6b-v3` |
| Semantic evaluation | `Unbabel/XCOMET-XXL` |
| Naturalness | UTMOSv2 |
| Speaker similarity | `microsoft/wavlm-base-plus-sv` |

<!-- TODO: add CosyVoice setup / version used -->

## Data

| Dataset | Use | Link |
|---|---|---|
| **GigaS2S-1000** | training and evaluation (zh→en), released by us | https://huggingface.co/datasets/latentvector/GigaS2S-1000 |
| CVSS-C | fr, de, ca, es, zh → en | https://github.com/google-research-datasets/cvss |
| BhasaAnuvaad | 13 Indic languages → en | AI4Bharat |
| BharatVaani | zero-shot evaluation (kok, hne, mai, sgj, snd) | https://huggingface.co/datasets/latentvector/BharatVaani |

GigaS2S-1000 is built from GigaST/GigaSpeech. The Chinese speech is synthesized with XTTS-v2 from machine-translated text, so it is a training resource; real Chinese speech is evaluated on CVSS-C zh. It is released for **non-commercial research use only**, subject to the licenses of the underlying datasets and models (GigaSpeech, GigaST, XTTS-v2).

```bash
# TODO: data preparation commands
python <data_prep_script>.py --help
```

## Codebook-informed initialization

Run once before training:

```bash
# TODO: confirm arguments against the script
python init_semantic_embeddings.py --help
```

## Checkpoints

Checkpoints are hosted on Hugging Face: https://huggingface.co/latentvector/DS2ST-LM

| Checkpoint | Setting | LLM |
|---|---|---|
| [`model_withtext.pt`](https://huggingface.co/latentvector/DS2ST-LM/blob/main/checkpoints/model_withtext.pt) | DS2ST-LM-WT (text-supervised) | Qwen2-0.5B |
| [`model_TL_fusion.pt`](https://huggingface.co/latentvector/DS2ST-LM/blob/main/checkpoints/model_TL_fusion.pt) | textless, LEW fusion | Qwen2-0.5B |
| [`model_full.pt`](https://huggingface.co/latentvector/DS2ST-LM/blob/main/checkpoints/model_full.pt) | textless, LEW + hierarchical projector | Qwen2-0.5B |
| [`model_multi.pt`](https://huggingface.co/latentvector/DS2ST-LM/blob/main/checkpoints/model_multi.pt) | textless, multilingual (18 pairs) | Qwen2-0.5B |

<!-- TODO: confirm the rows above -->

```bash
pip install -U huggingface_hub
huggingface-cli download latentvector/DS2ST-LM checkpoints/model_full.pt --local-dir ./ckpt
```

The speech encoders (Whisper-large-v3, XLS-R-1B) and the CosyVoice decoder are frozen and are not included in the checkpoints.

## Training

```bash
# DS2ST-LM-WoT (textless)
python train.py <arguments>    # TODO

# DS2ST-LM-WT (text-supervised)
python train.py <arguments>    # TODO
```

Default setup: Qwen2-0.5B with full fine-tuning, AdamW, learning rate 1e-4 with 1000 warm-up steps and ×0.85 per epoch, at most 4 epochs, FP16, 2× NVIDIA H100 (80 GB). Larger LLMs (7B/8B) use FSDP.

## Inference

```bash
python infer.py --checkpoint ./ckpt/checkpoints/model_full.pt \
                --input <source.wav> --prompt <speaker_prompt.wav> --output <out_dir>   # TODO
```

Decoding is greedy with repetition penalty 1.2.

## Evaluation

```bash
# TODO: add evaluation commands / scripts (or remove this section if they are not shared)
# ASR-BLEU: Parakeet-TDT-0.6B-v3 transcription + sacreBLEU
# xCOMET-XXL, UTMOSv2, SIM (WavLM-SV cosine similarity)
```

## Citation

<!-- TODO: replace with the final reference when available -->

```bibtex
@article{arya2026ds2stlm,
  title   = {Textless {LLM}-Based Speech-to-Speech Translation with Codebook Initialization, Encoder Fusion, and Cross-Attentive Projection},
  author  = {Lalaram Arya and Mrinmoy Bhattacharjee and S. R. Mahadeva Prasanna},
  year    = {2026},
  note    = {Under review}
}
```

## License

<!-- TODO: choose a code license (e.g., MIT or Apache-2.0) and add a LICENSE file -->
The code is released under the **<LICENSE>** license. GigaS2S-1000 is released separately for non-commercial research use only. Pretrained components (Whisper, XLS-R, Qwen, CosyVoice and others) keep their own licenses.

## Acknowledgements

This work builds on SLAM-Omni, CosyVoice, Whisper, XLS-R and the Qwen model families.

## Contact

Lalaram Arya — 202021004@iitdh.ac.in
Mrinmoy Bhattacharjee (corresponding author) — mrinmoy.bhattacharjee@iitjammu.ac.in
