## Experiments
Checklist experiment for dynamic selection method run by LeKim
### Dynamic Method
```bash
python ./paper_model.py --config config/imbalance_cifar10.yaml --method dynamic_method --gpu 3
```

### Random Method
```bash
python ./paper_model.py --config config/imbalance_cifar100.yaml --method random_method --gpu 3
```
### Results and Progress

| Date | Experiment | Status | Notes |
|------|-----------|--------|-------|
| 16/12/2025 | Weighted Batch Sampling | 🔄 In Progress |2 augmentations ,0.7-0.9 ratio selection,k-grouping=[20,50] |
| 13/12/2025 | CIFAR-10 Random Method | ✅ Completed | GPU 3, 2 augmentations, 0.7-0.9 ratio selection |

