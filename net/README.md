```bash
# Run with dynamic method
python ./paper_model.py --config config/cifar100.yaml --method dynamic_method --gpu 1

# Run with random method
python ./paper_model.py --config config/cifar100.yaml --method random_method --gpu 3
```
still running 
cifar10 -random method -gpu 3 vs 2 augmentation and 0,7 to 0.9 ratio selection
will run 
imbalance-cifar10 -random_method --gpu 2
imbalance_cifar100 --random_method --gpu 0
