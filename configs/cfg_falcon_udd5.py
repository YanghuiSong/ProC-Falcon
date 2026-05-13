# Falcon-Perception config for UDD5 dataset
_base_ = ['./base_config.py']

# Dataset
data_root = '/data/public/UDD5'
dataset_type = 'UDD5Dataset'

# Class names for UDD5 dataset
class_names = [
    'background', 'building', 'road', 'vegetation', 'vehicle', 'water'
]

# Falcon-Perception model
model = dict(
    type='FalconPerceptionSegmentor',
    classname_path='./configs/cls_udd5.txt',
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
        data_root='/data/public/UDD5',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        type='UDD5Dataset'),
    num_workers=2)
