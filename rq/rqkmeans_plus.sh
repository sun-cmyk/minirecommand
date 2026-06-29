python rqkmeans_plus.py \
  --data_path ../data/Amazon18/Sports_and_Outdoors/Sports_and_Outdoors.emb-qwen-td.npy \
  --pretrained_codebook_path ../data/Amazon18/Sports_and_Outdoors/Sports_and_Outdoors.codebooks_constrained.npz \
  --num_emb_list 256 256 256 \
  --e_dim 1536 \
  --lr 1e-4 \
  --epochs 300 \
  --batch_size 2048
