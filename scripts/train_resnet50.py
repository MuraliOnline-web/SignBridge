import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn

from signbridge.constants import CONFIG_DIR
from signbridge.utils.config_utils import load_yaml_config
from signbridge.data import StaticSignDataset, DataLoaderWrapper, load_dataset_by_name
from signbridge.models.static.resnet50 import ResNet50FeatureExtractor
from signbridge.training.train_static import run_training_static
from signbridge.training.optimizer import OptimizerFactory
from signbridge.training.scheduler import SchedulerFactory
from signbridge.training.losses import LossFactory

def main():
    parser = argparse.ArgumentParser(description="Train ResNet50")
    parser.add_argument(
        "--dataset",
        type=str,
        default="asl",
        choices=["asl", "isl_alphabet"],
        help="Dataset to train on ('asl' or 'isl_alphabet'). Default is 'asl'."
    )
    args = parser.parse_args()

    print("Loading configurations...")
    config = load_yaml_config(CONFIG_DIR / "training.yaml")
    
    img_size = config["image"]["image_size"]

    print(f"Loading dataset '{args.dataset}'...")
    dataset = load_dataset_by_name(args.dataset, image_size=(img_size, img_size), training=True)
    
    # Validate dataset-model class-count alignment
    num_classes = config["model"]["num_classes"]
    if len(dataset.classes) != num_classes:
        raise ValueError(
            f"Dataset-Model Class Mismatch: The selected dataset '{args.dataset}' "
            f"has {len(dataset.classes)} classes, but the model configuration expects "
            f"{num_classes} classes. Please check configs/training.yaml or dataset.yaml."
        )

    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(
        dataset, 
        batch_size=config["dataloader"]["batch_size"], 
        num_workers=config["dataloader"]["num_workers"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ResNet50FeatureExtractor(
        num_classes=num_classes,
        pretrained=config["model"]["pretrained"]
    ).to(device)
    
    optimizer = OptimizerFactory.get_optimizer(model.parameters(), config["training"])
    scheduler = SchedulerFactory.get_scheduler(optimizer, config["scheduler"])
    loss_fn = LossFactory.get_loss("crossentropy", config["training"])

    dataset_name_map = {
        "asl": "ASL Alphabet",
        "isl_alphabet": "ISL Alphabet"
    }
    dataset_display_name = dataset_name_map.get(args.dataset, args.dataset)

    run_training_static(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        config=config,
        dataset_name=dataset_display_name,
        model_name="ResNet50",
        classes=dataset.classes
    )


if __name__ == "__main__":
    main()
