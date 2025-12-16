import argparse
import yaml
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument('-c', '--config', help='Path to configuration file')
    parser.add_argument('--method', type=str, default='dynamic_method',choices=['dynamic_method','random_method'], help='sampling method to use')
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--augmentation", type=str, default=None)
    parser.add_argument("--ratio", type=float, default=0.7)
    parser.add_argument("--k",type =int, default =20 , help="K value for density group estimation")
    args, _ = parser.parse_known_args()
    config = {}
    # Default settings
    if args.config:
        with open(args.config) as fp:
            config = yaml.load(fp, Loader=yaml.SafeLoader)
    # parameters
    parser.add_argument('--gpu', default=0,type=int, help='GPU id to use.')
    parser.add_argument('--backbone', default='resnet18', type=str, help='model type (default: ResNet18)')
    parser.set_defaults(**config)
    args = parser.parse_args()
    return args