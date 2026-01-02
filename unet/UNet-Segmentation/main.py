if __name__ == "__main__":
    # Import
    import os
    import torch.nn as nn
    import pandas as pd
    from torch.utils.data import DataLoader
    from utils import load_config, get_model, has_files
    from model.unet import EnsembleUNet
    from dataset.dataset import Augmentation, SegmentationDataset
    from train.train import Trainer


    # Configs
    cfg = load_config("config/config.yaml")

    # Task
    cfg_task = cfg["task"]
    task_train = cfg_task["train"]
    task_test = cfg_task["test"]

    # Model
    cfg_model = cfg["model"]
    cfg_ensemble = cfg_model["ensemble"]
    if task_train or task_test:
        # Ensemble model
        if len(cfg_ensemble) > 0:
            model_list = []

            for model in cfg_ensemble:
                model_list.append(get_model(model))
            
            model = EnsembleUNet(
                model_list,
                channels=cfg_model["channels"],
                num_classes=cfg_model["num_classes"],
                backbone=cfg_model["backbone"],
                pretrained=cfg_model["pretrained"],
                freeze_backbone=cfg_model["freeze_backbone"],
                bias=cfg_model["bias"],
                normalize=cfg_model["normalize"],
                dropout=cfg_model["dropout"],
                init_weights=cfg_model["init_weights"],
                deep_supervision=cfg_model["deep_supervision"],
                cgm=cfg_model["cgm"]
            )
            print(f"Ensemble model: {model_list}")

        # Single model
        else:
            model = get_model(cfg_model["name"])

            model = model(
                channels=cfg_model["channels"],
                num_classes=cfg_model["num_classes"],
                backbone=cfg_model["backbone"],
                pretrained=cfg_model["pretrained"],
                freeze_backbone=cfg_model["freeze_backbone"],
                bias=cfg_model["bias"],
                normalize=cfg_model["normalize"],
                dropout=cfg_model["dropout"],
                init_weights=cfg_model["init_weights"],
                deep_supervision=cfg_model["deep_supervision"],
                cgm=cfg_model["cgm"]
            )
            print(f"Single model: {cfg_model['name']}")

        # Print model parameters
        parameters = model._get_parameters()
        print(f"Total Model Parameters: {parameters}, ({parameters / 1e6:.2f} M)")
        # Print backbone
        print(f"Backbone: {cfg_model['backbone']}")
        
    # MaskDatasetGenerator
    if task_train:
        # Augmentation（保持不变）
        cfg_augmentation = cfg["augmentation"]
        augmentation = Augmentation(
            cfg_augmentation["channels"],
            cfg_augmentation["resize"],
            cfg_augmentation["hflip"],
            cfg_augmentation["vflip"],
            cfg_augmentation["rotate"],
            cfg_augmentation["saturation"],
            cfg_augmentation["brightness"],
            cfg_augmentation["factor"],
            cfg_augmentation["p"],
        )

        # 读取 Excel 的 fold 信息
        excel_path = "/root/qingyue_chen_forseg/unet/UNet-Segmentation/按病人划分5fold_整图.xlsx"
        fold_id = cfg["fold"]["id"]  # 例如 fold1、fold2，可在 YAML 里配置

        train_sheet = f"{fold_id}train"
        test_sheet = f"{fold_id}test"

        # 创建 dataset
        train_dataset = SegmentationDataset(fold_name=train_sheet, augmentation=augmentation)
        valid_dataset = SegmentationDataset(fold_name=test_sheet, augmentation=None)

        # 直接创建 DataLoader
        
        cfg_dataloader = cfg["segmentation_dataLoader"]

        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=cfg_dataloader["batch_size"],
            shuffle=True,
            num_workers=cfg_dataloader["num_workers"],
            pin_memory=cfg_dataloader["pin_memory"],
            drop_last=True
        )
        valid_loader = DataLoader(
            dataset=valid_dataset,
            batch_size=cfg_dataloader["batch_size"],
            shuffle=False,
            num_workers=cfg_dataloader["num_workers"],
            pin_memory=cfg_dataloader["pin_memory"],
            drop_last=False
        )

        dataloader = {"train": train_loader, "valid": valid_loader, "test": valid_loader}  # ✅ 保持Trainer兼容

        # Trainer
        cfg_trainer = cfg["trainer"]
        # Loss
        cfg_loss_fn = cfg_trainer["loss_fn"]
        if cfg_loss_fn == 'BCEWithLogitsLoss':
            loss_fn = nn.BCEWithLogitsLoss()
        elif cfg_loss_fn == 'CrossEntropyLoss':
            loss_fn = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Loss function {cfg_loss_fn} not recognized. Please check the loss function in the config file.")

        trainer = Trainer(
            device=cfg_trainer["device"],
            model=model,
            loss_fn=loss_fn,
            metrics_fn=cfg_trainer["metrics_fn"],
            num_classes=cfg_model["num_classes"],
            dataloader=dataloader,
            lr=cfg_trainer["lr"],
            weight_decay=cfg_trainer["weight_decay"],
            mixed_precision=cfg_trainer["mixed_precision"],
            epochs=cfg_trainer["epochs"],
            accumulation_step=cfg_trainer["accumulation_step"],
            checkpoint_step=cfg_trainer["checkpoint_step"],
            early_stopping_patience=cfg_trainer["early_stopping_patience"]
        ).fit()

