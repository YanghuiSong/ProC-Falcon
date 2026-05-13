# Falcon-Perception config for iSAID dataset
_base_ = ['./base_config.py']

# Dataset
data_root = '/data/public/iSAID'
dataset_type = 'iSAIDDataset'

# Class names for iSAID dataset
class_names = [
    'background', 'ship', 'storage_tank', 'baseball_diamond',
    'tennis_court', 'basketball_court', 'ground_track_field',
    'bridge', 'large_vehicle', 'small_vehicle', 'helicopter',
    'swimming_pool', 'roundabout', 'soccer_ball_field', 'plane',
    'harbor'
]

# Falcon-Perception model
model = dict(
    type='FalconPerceptionSegmentor',
    classname_path='./configs/cls_iSAID.txt',
    model_path='/data/public/Falcon-Perception',
    device='cuda:0',
    prob_thd=0.1,
    bg_idx=0,
    confidence_threshold=0.3,
    use_single_query=False,
    max_image_size=1024,
    min_image_size=256,
    dtype='float32',
    compile_model=False,
    flex_attn_safe=False,
)

test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        data_root='/data/public/iSAID',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        type='iSAIDDataset'),
    num_workers=2)
