import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn

from signbridge.constants import CONFIG_DIR
from signbridge.utils.config_utils import load_yaml_config
from signbridge.data.dataset import StaticSignDataset, DataLoaderWrapper
from signbridge.models.static.resnet50 import ResNet50FeatureExtractor
from signbridge.training.train_static import run_training_static
from signbridge.training.optimizer import OptimizerFactory
from signbridge.training.scheduler import SchedulerFactory
from signbridge.training.losses import LossFactory

def main():
    parser = argparse.ArgumentParser(description="Train ResNet50")
    args = parser.parse_args()

    print("Loading configurations...")
    config = load_yaml_config(CONFIG_DIR / "training.yaml")
    dataset_cfg = load_yaml_config(CONFIG_DIR / "dataset.yaml")
    
    asl_path = Path(dataset_cfg["asl"]["path"])
    img_size = config["image"]["image_size"]

    print(f"Loading ASL Alphabet dataset from {asl_path}...")
    dataset = StaticSignDataset(asl_path, training=True, image_size=(img_size, img_size))
    
    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(
        dataset, 
        batch_size=config["dataloader"]["batch_size"], 
        num_workers=config["dataloader"]["num_workers"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ResNet50FeatureExtractor(
        num_classes=config["model"]["num_classes"], 
        pretrained=config["model"]["pretrained"]
    ).to(device)
    
    optimizer = OptimizerFactory.get_optimizer(model.parameters(), config["training"])
    scheduler = SchedulerFactory.get_scheduler(optimizer, config["scheduler"])
    loss_fn = LossFactory.get_loss("crossentropy", config["training"])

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
        dataset_name="ASL Alphabet",
        model_name="ResNet50",
        classes=dataset.classes
    )

if __name__ == "__main__":
    main()
