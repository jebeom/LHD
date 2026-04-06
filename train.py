import os
import sys
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.train.train_setup import prepare_train_resources
from src.train.train_utils import load_checkpoint
from src.train.runner import run_training
    
import torch

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--map', type=str, required=True, choices=['drop', 'conveyor', 'room', 'shelf', 'ood'])
    parser.add_argument('--num_goals', type=int, required=True, choices=[3, 6, 9])
    parser.add_argument('--config', type=str, default='configs/base_config.yaml')
    parser.add_argument('--train_config', type=str, default='configs/train_config.yaml')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--iterations', type=int, default=None)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("Training")
    print("=" * 70)
    print(f"Map: {args.map}")
    print(f"Number of goals: {args.num_goals}")
    print(f"Device: {args.device}")
    if args.resume:
        print(f"Resuming from: {args.resume}")
    print("=" * 70)
    
    print("\nPreparing training resources...")
    resources = prepare_train_resources(args, project_root)
    
    model = resources['model']
    config = resources['config']
    device = resources['device']
    
    train_config = config.get('training', {})
    learning_rate = train_config.get('learning_rate', 0.0001)

    optimizer = torch.optim.Adam(params=model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    
    start_iter = 0
    if args.resume:
        if os.path.exists(args.resume):
            print(f"\nLoading checkpoint from {args.resume}...")
            start_iter = load_checkpoint(model, optimizer, scaler, args.resume, device)
        else:
            print(f"⚠ Checkpoint file not found: {args.resume}")
            print("Starting training from scratch")
    
    if args.iterations is not None:
        config['training']['iterations'] = args.iterations
        print(f"Overriding iterations to: {args.iterations}")
    
    print("\n" + "=" * 70)
    run_training(args, resources, start_iter=start_iter)
    print("=" * 70)


if __name__ == "__main__":
    main()

