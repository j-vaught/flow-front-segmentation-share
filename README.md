# Flow-front YOLO segmentation checkpoint

This branch contains the retained YOLO26s segmentation checkpoint created on
August 14, 2026.

- Checkpoint: `model/flow_front_yolo26s_best_20260814.pt`
- Input size: 1280 pixels
- SHA-256: `f5ec78e29fd2655689942ca6cfdbebf4554fd85ce50833425a9ec37897c3da70`

See `model/performance_metrics.md` for training configuration, validation
metrics, and the pseudo-label evaluation caveat.

Load it with Ultralytics:

```python
from ultralytics import YOLO

model = YOLO("model/flow_front_yolo26s_best_20260814.pt")
```
