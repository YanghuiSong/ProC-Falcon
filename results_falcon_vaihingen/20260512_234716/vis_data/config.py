class_names = [
    'impervious_surface',
    'building',
    'low_vegetation',
    'tree',
    'car',
    'clutter',
]
data_root = '/data/public/Vaihingen'
dataset_type = 'ISPRSDataset'
default_hooks = dict(
    checkpoint=dict(by_epoch=False, interval=2000, type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(interval=1, type='SegVisualizationHook'))
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)
model = dict(
    bg_idx=5,
    classname_path='./configs/cls_vaihingen.txt',
    compile_model=False,
    confidence_threshold=0.3,
    device='cuda:0',
    dtype='float32',
    flex_attn_safe=True,
    max_image_size=512,
    max_new_tokens=512,
    max_seq_length=4096,
    min_image_size=256,
    model_path='/data/public/Falcon-Perception',
    model_type='SAM3',
    prob_thd=0.1,
    type='FalconPerceptionSegmentor',
    use_single_query=False)
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        data_root='/data/public/Vaihingen',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        type='ISPRSDataset'),
    num_workers=0)
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
    ], type='IoUMetric')
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    alpha=0.7,
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = './results_falcon_vaihingen/'
