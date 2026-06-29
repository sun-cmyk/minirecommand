# MiniOneRec Sports SFT Workspace

This is a clean Sports_and_Outdoors workspace under:

```text
/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft
```

Raw data is linked under:

```text
/root/autodl-tmp/minionerec1/data/Sports_and_Outdoors.json
/root/autodl-tmp/minionerec1/data/meta_Sports_and_Outdoors.json
```

The training pipeline intentionally stops at SFT. RL is not included.

## Pipeline

```bash
cd /root/autodl-tmp/minionerec1/MiniOneRec_sports_sft
bash scripts/00_check_layout.sh
bash scripts/01_process_sports_amazon18.sh
```

Generate item embeddings:

```bash
# Defaults to Qwen/Qwen3-Embedding-4B, matching the MiniOneRec paper.
# Override EMB_MODEL_PATH only if you use a local downloaded copy.
export EMB_MODEL_PATH=Qwen/Qwen3-Embedding-4B
export NUM_PROCESSES=1
bash scripts/02_make_item_embeddings.sh
```

Build semantic IDs:

```bash
bash scripts/03_build_sid_constrained.sh
```

Optional RQ-KMeans+ refinement:

```bash
export DEVICE=cuda:0
export E_DIM=2560  # Qwen3-Embedding-4B output dimension
bash scripts/03b_build_sid_plus_optional.sh
export RQ_PLUS_CKPT=/path/to/best_loss_model.pth
bash scripts/03c_generate_sid_plus_index_optional.sh
```

Convert to MiniOneRec SFT CSV format:

```bash
bash scripts/04_convert_for_sft.sh
```

SFT only, no RL:

```bash
export BASE_MODEL=/path/to/base/llm
export NUM_GPUS=1
export OUTPUT_DIR=/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft/outputs/sft_sports
bash scripts/05_sft_sports_only.sh
```

Optional evaluation/generation after SFT:

```bash
export MODEL_PATH=/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft/outputs/sft_sports/final_checkpoint
export CUDA_LIST=0
bash scripts/06_evaluate_sports_optional.sh
```

## Naming

MiniOneRec `sft.py` expects `--category Sports`, while the processed raw dataset directory remains `Sports_and_Outdoors`.

```text
Processed item/inter files: data/Amazon18/Sports_and_Outdoors
SFT csv/info files:        data/Amazon/{train,valid,test,info}/Sports_*.csv
```

## Embedding model

The item text embedding stage now defaults to `Qwen/Qwen3-Embedding-4B`, matching the MiniOneRec paper. The script uses last-token pooling, left padding, and L2 normalization. Output remains named `Sports_and_Outdoors.emb-qwen-td.npy` so downstream scripts keep working.
