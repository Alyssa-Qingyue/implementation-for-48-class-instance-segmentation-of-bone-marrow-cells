from .build import BACKBONE_REGISTRY
from .vit import ViT, SimpleFeaturePyramid


@BACKBONE_REGISTRY.register()
def build_vitdet_backbone(cfg, input_shape):
    """
    ViT-Det backbone = ViT + SimpleFeaturePyramid
    """
    vit = ViT(
        img_size=cfg.INPUT.MIN_SIZE_TRAIN[0],
        patch_size=cfg.MODEL.VIT.PATCH_SIZE,
        in_chans=input_shape.channels,
        embed_dim=cfg.MODEL.VIT.EMBED_DIM,
        depth=cfg.MODEL.VIT.DEPTH,
        num_heads=cfg.MODEL.VIT.NUM_HEADS,
        window_block_indexes=cfg.MODEL.VIT.WINDOW_BLOCK_INDEXES,
        residual_block_indexes=cfg.MODEL.VIT.RESIDUAL_BLOCK_INDEXES,
        use_abs_pos=cfg.MODEL.VIT.USE_ABS_POS,
        use_rel_pos=cfg.MODEL.VIT.USE_REL_POS,
        out_feature="last_feat",
    )

    backbone = SimpleFeaturePyramid(
        net=vit,
        in_feature="last_feat",
        out_channels=cfg.MODEL.FPN.OUT_CHANNELS,
        scale_factors=cfg.MODEL.VIT.SCALE_FACTORS,
        norm=cfg.MODEL.FPN.NORM,
    )
    return backbone
