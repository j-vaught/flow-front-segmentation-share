# Flow-Front Model: Retained Best Checkpoint

Created: 2026-08-14
Machine: COMECH-2080
Source project: /home/jvaught2/marshall/vrifa

## Checkpoint

- File: best.pt
- Source: /home/jvaught2/marshall/vrifa/runs_docs/flow_front_share_holdout_input8_yolo26s_imgsz1280_100ep_adamw_freeze10_20260814/weights/best.pt
- Source size: 51,690,175 bytes
- Source timestamp: 2026-08-14 14:01:24 EDT
- This is the retained best checkpoint requested by the project owner.

## Training configuration

- Architecture: YOLO26s segmentation
- Image size: 1280
- Dataset: flow-front share dataset
- Holdout: input 8
- Epoch budget: 100
- Optimizer: AdamW
- Initial learning rate: 0.0001
- Weight decay: 0.0001
- Cosine learning-rate schedule
- Frozen layers: 10
- Batch size: 4
- Workers: 8
- AMP: disabled
- Mosaic: 0.5, closed for final 5 epochs
- Early stopping patience: 20

## Best recorded validation metrics

Recorded at epoch 5:

| Metric | Value |
| --- | ---: |
| Box precision | 0.99325 |
| Box recall | 0.97780 |
| Box mAP50 | 0.99446 |
| Box mAP50-95 | 0.97946 |
| Mask precision | 0.98791 |
| Mask recall | 0.98226 |
| Mask mAP50 | 0.99442 |
| Mask mAP50-95 | 0.97168 |

Losses at epoch 5:

- Box loss: 0.28298
- Segmentation loss: 0.21564
- Classification loss: 0.14405
- DFL loss: 0.00437
- Semantic loss: 0.13692

## Run status when archived

The 100-epoch run was still active. It had completed 5 epochs and was partway through epoch 6. The live training process and monitor were left running.

Training script: /home/jvaught2/marshall/vrifa/train_flow_front_share_20260814_yolo26s_1280.py
Live status: /home/jvaught2/marshall/vrifa/logs/flow_front_share_20260814_status.jsonl

## Interpretation

These are validation metrics against the current flow-front share labels. The repository documentation describes videos 8 through 11 as deterministic pseudo-labels constrained by human final-state annotations, rather than independent frame-by-frame human labels. Therefore these scores demonstrate excellent agreement with the training/evaluation label process, but should not be treated as an independent estimate of real-world segmentation accuracy without a separate human-labeled test set.


