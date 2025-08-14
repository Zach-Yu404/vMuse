#!/bin/bash

## 1. Extract features from ImageNet
# CUDA_VISIBLE_DEVICES=2,3 torchrun --nnodes=1 --nproc_per_node=2 extract_features.py --model DiT-XL/2 --data-path ../dataset/imageNet256 --features-path ../dataset/imageNet256_features_fluxVAE

## 2. Train UFO on ImageNet
# debug:
# CUDA_VISIBLE_DEVICES=0 accelerate launch --main_process_port 60882 --num_processes 1 --mixed_precision bf16 train_vMUSE.py --results_dir ./results/most_basic_settings/ --model DiT-XL/2 --feature_path ../dataset/imageNet256_features --pretrained_ckpt_dir ../Pretrained_for_usage/DiT-XL-2-256x256.pt --preEncoder_ckpt ./preEncoder/noise_encoder_bestR.pt --global_batch_size 512 --num_times 4 --energy_weight 1.0 --condition_weight 1.0

# CUDA_VISIBLE_DEVICES=3 accelerate launch --main_process_port 60882 --num_processes 1 --mixed_precision bf16 train_vMUSE.py --model DiT-XL/2 --learn_sigma True --feature_path ../dataset/imageNet256_features --pretrained_ckpt_dir ../Pretrained_for_usage/DiT-XL-2-256x256.pt --preEncoder_ckpt ./preEncoder/noise_encoder_bestR.pt --global_batch_size 256 --num_times 4
CUDA_VISIBLE_DEVICES=0 accelerate launch --main_process_port 60882 --num_processes 1 --mixed_precision bf16 train_vMuse2.py --model DiT-XL/2  --feature-path ../dataset/imageNet256_features --pretrained-ckpt-dir ../Pretrained_for_usage/DiT-XL-2-256x256.pt --global-batch-size 256 --num_times 4
# accelerate launch --main_process_port 60882 --num_processes 1 --mixed_precision bf16 train_ufo.py --model DiT-XL/2 --feature-path ../dataset/imageNet256_features --pretrained-ckpt-dir ../Pretrained_for_usage/DiT-XL-2-256x256.pt --global-batch-size 256 --num_times 4