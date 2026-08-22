"""
run_training.py

Model-agnostic training entry point for SignBridge static architectures.
Reads model name and all hyperparameters exclusively from configs/training.yaml.
Uses ModelFactory to instantiate any configured architecture (MobileNetV3, EfficientNet-B0, ResNet50, etc.).
"""

import sys
import logging
from pathlib import Path
import torch

import argparse
from signbridge.constants import CONFIG_DIR
from signbridge.utils.config_utils import load_yaml_config
from signbridge.data import StaticSignDataset, DataLoaderWrapper, load_dataset_by_name
from signbridge.models import ModelFactory
from signbridge.training import run_training_static
from signbridge.training.optimizer import OptimizerFactory
from signbridge.training.scheduler import SchedulerFactory
from signbridge.training.losses import LossFactory

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_training")

def main():
    parser = argparse.ArgumentParser(description="SignBridge Training Entry Point")
    parser.add_argument(
        "--dataset",
        type=str,
        default="asl",
        choices=["asl", "isl_alphabet"],
        help="Dataset to train on ('asl' or 'isl_alphabet'). Default is 'asl'."
    )
    args = parser.parse_args()

    logger.info("Loading training configuration from configs/training.yaml...")
    try:
        config = load_yaml_config(CONFIG_DIR / "training.yaml")
    except Exception as e:
        logger.error("Failed to load configuration files: %s", e)
        sys.exit(1)
        
    model_name = config.get("model", {}).get("name", "mobilenetv3_small")
    num_classes = config.get("model", {}).get("num_classes", 29)
    pretrained = config.get("model", {}).get("pretrained", True)
    
    img_size = config.get("image", {}).get("image_size", 224)

    logger.info("Loading dataset '%s'...", args.dataset)
    dataset = load_dataset_by_name(args.dataset, image_size=(img_size, img_size), training=True)
    
    # Validate dataset-model class-count alignment
    if len(dataset.classes) != num_classes:
        logger.error(
            "Dataset-Model Class Mismatch: The selected dataset '%s' has %d classes, "
            "but the model configuration expects %d classes. Please check configs/training.yaml.",
            args.dataset, len(dataset.classes), num_classes
        )
        sys.exit(1)

    train_loader, val_loader, test_loader = DataLoaderWrapper.get_loaders(
        dataset, 
        batch_size=config["dataloader"]["batch_size"], 
        num_workers=config["dataloader"]["num_workers"]
    )

    device_cfg = config.get("general", {}).get("device", "auto")
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)
        
    logger.info("Using device: %s for model '%s'", device, model_name)

    # ModelFactory instantiates any model by name dynamically
    model = ModelFactory.get_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained
    ).to(device)
    
    optimizer = OptimizerFactory.get_optimizer(model.parameters(), config["training"])
    scheduler = SchedulerFactory.get_scheduler(optimizer, config["scheduler"])
    loss_fn = LossFactory.get_loss("crossentropy", config["training"])

    dataset_name_map = {
        "asl": "ASL Alphabet",
        "isl_alphabet": "ISL Alphabet"
    }
    dataset_display_name = dataset_name_map.get(args.dataset, args.dataset)

    logger.info("Launching Static Training Pipeline for %s...", model_name)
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
        model_name=model_name,
        classes=dataset.classes
    )

if __name__ == "__main__":
    main()
