"""
Falcon-Perception evaluation script.
Lightweight version that doesn't require SAM3 or Qwen dependencies.

Usage:
    python eval_falcon.py configs/cfg_falcon_vaihingen.py --out ./results/
    python eval_falcon.py configs/cfg_falcon_vaihingen.py --percent 10
"""
import os
import argparse
from mmengine.runner import Runner
from mmengine.config import Config, DictAction

# Register Falcon-Perception segmentor (and all datasets)
import falcon_perception_segmentor  # noqa: F401
import mmseg.datasets  # noqa: F401
import custom_datasets  # noqa: F401  # Load all dataset registrations


def parse_args():
    parser = argparse.ArgumentParser(description='Falcon-Perception evaluation')
    parser.add_argument('config', help='Config file path')
    parser.add_argument('--out', type=str, help='Output directory')
    parser.add_argument('--percent', type=float, default=100.0,
                        help='Percentage of data to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--show', action='store_true', help='Show predictions')
    parser.add_argument('--show_dir', default='./show_dir/',
                        help='Directory for visualization')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction,
                        help='Override config settings')
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    if args.out:
        cfg.work_dir = args.out
    elif 'work_dir' not in cfg:
        config_name = os.path.splitext(os.path.basename(args.config))[0]
        if config_name.startswith('cfg_'):
            config_name = config_name[4:]
        cfg.work_dir = f'./results_{config_name}/'

    if args.percent < 100.0:
        import random
        from mmengine.registry import init_default_scope
        from mmseg.registry import DATASETS

        # Build dataset in the config's default scope
        init_default_scope(cfg.default_scope)
        dataset = DATASETS.build(cfg.test_dataloader.dataset)
        full_length = len(dataset)
        n = max(1, int(full_length * args.percent / 100))
        random.seed(args.seed)
        cfg.test_dataloader.dataset.indices = random.sample(range(full_length), n)
        print(f"Using {n}/{full_length} samples ({args.percent}%)")
        del dataset

    if args.show:
        cfg.default_hooks.visualization = dict(type='SegVisualizationHook', interval=1)

    runner = Runner.from_cfg(cfg)
    runner.test()


def _get_dataset_length(dataset_cfg, full_cfg):
    """Get the length of a dataset from its config."""
    from mmengine.registry import DATASETS
    from mmengine.dataset import Compose
    dataset = DATASETS.build(dataset_cfg)
    length = len(dataset)
    return length


if __name__ == '__main__':
    main()
