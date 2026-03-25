_base_ = ['./petr_swin-l-p4-w7-224-22kto1k_16x1_100e_crowdpose.py']

data_root = '/media/D/datasets/crowdpose/'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='mmdet.LoadImageFromFile', to_float32=True),
    dict(
        type='opera.LoadAnnotations',
        with_bbox=True,
        with_keypoint=True,
        with_area=True),
    dict(
        type='mmdet.PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18),
    dict(
        type='opera.KeypointRandomAffine',
        max_rotate_degree=30.0,
        max_translate_ratio=0.0,
        scaling_ratio_range=(1.0, 1.0),
        max_shear_degree=2.0,
        border_val=img_norm_cfg['mean'][::-1]),
    dict(type='opera.RandomFlip', flip_ratio=0.5),
    dict(
        type='mmdet.AutoAugment',
        policies=[
            [
                dict(
                    type='opera.Resize',
                    img_scale=[(400, 1400), (1400, 1400)],
                    multiscale_mode='range',
                    keep_ratio=True)
            ],
            [
                dict(
                    type='opera.Resize',
                    img_scale=[(400, 4200), (500, 4200), (600, 4200)],
                    multiscale_mode='value',
                    keep_ratio=True),
                dict(
                    type='opera.RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='opera.Resize',
                    img_scale=[(400, 1400), (1400, 1400)],
                    multiscale_mode='range',
                    override=True,
                    keep_ratio=True)
            ]
        ]),
    dict(type='mmdet.Normalize', **img_norm_cfg),
    dict(type='mmdet.Pad', size_divisor=1),
    dict(type='opera.DefaultFormatBundle', extra_keys=['gt_keypoints', 'gt_areas']),
    dict(
        type='mmdet.Collect',
        keys=['img', 'gt_bboxes', 'gt_labels', 'gt_keypoints', 'gt_areas']),
]

test_pipeline = [
    dict(type='mmdet.LoadImageFromFile'),
    dict(
        type='mmdet.MultiScaleFlipAug',
        img_scale=(1333, 800),
        flip=False,
        transforms=[
            dict(type='mmdet.Resize', keep_ratio=True),
            dict(type='mmdet.RandomFlip'),
            dict(type='mmdet.Normalize', **img_norm_cfg),
            dict(type='mmdet.Pad', size_divisor=1),
            dict(type='mmdet.ImageToTensor', keys=['img']),
            dict(type='mmdet.Collect', keys=['img']),
        ])
]

data = dict(
    train=dict(
        type='mmdet.ConcatDataset',
        datasets=[
            dict(
                type='opera.CrowdPoseDataset',
                ann_file=data_root + 'annotations/mmpose_crowdpose_train.json',
                img_prefix=data_root + 'images/',
                pipeline=train_pipeline),
            dict(
                type='opera.CrowdPoseDataset',
                ann_file=data_root + 'annotations/mmpose_crowdpose_val.json',
                img_prefix=data_root + 'images/',
                pipeline=train_pipeline)
        ]),
    val=dict(
        type='opera.CrowdPoseDataset',
        ann_file=data_root + 'annotations/mmpose_crowdpose_test.json',
        img_prefix=data_root + 'images/',
        pipeline=test_pipeline),
    test=dict(
        type='opera.CrowdPoseDataset',
        ann_file=data_root + 'annotations/mmpose_crowdpose_test.json',
        img_prefix=data_root + 'images/',
        pipeline=test_pipeline))
