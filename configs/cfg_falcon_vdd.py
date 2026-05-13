# Falcon-Perception config for VDD dataset
_base_ = ['./base_config.py']

# Dataset
data_root = '/data/public/VDD'
dataset_type = 'VDDDataset'

# Class names for VDD dataset
class_names = [
    'background', 'building', 'road', 'vegetation', 'vehicle'
]

# Falcon-Perception model
model = dict(
    type='FalconPerceptionSegmentor',
    classname_path='./configs/cls_vdd.txt',
    model_path='/data/public/Falcon-Perception',
    device='cuda:0',
    prob_thd=0.1,
    bg_idx=0,
    confidence_threshold=0.3,
    use_single_query=False,
    max_image_size=1024,
    min_image_size=256,
    max_seq_length=4096,
    max_new_tokens=512,
    dtype='float32',
    compile_model=False,
    flex_attn_safe=False,
)

test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_prefix=dict(img_path='test/src', seg_map_path='test/gt'),
        data_root='/data/public/VDD',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        type='VDDDataset'),
    num_workers=2)
