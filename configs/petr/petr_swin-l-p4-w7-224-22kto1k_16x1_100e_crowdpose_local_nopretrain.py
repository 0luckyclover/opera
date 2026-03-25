_base_ = ['./petr_swin-l-p4-w7-224-22kto1k_16x1_100e_crowdpose_local.py']

pretrained = None

model = dict(backbone=dict(init_cfg=None))

load_from = None
