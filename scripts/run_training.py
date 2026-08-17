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

from signbridge.constants import CONFIG_DIR
from signbridge.utils.config_utils import load_yaml_config
from signbridge.data.dataset import StaticSignDataset, DataLoaderWrapper
from signbridge.models import ModelFactory
from signbridge.training import run_training_static
from signbridge.training.optimizer import OptimizerFactory
from signbridge.training.scheduler import SchedulerFactory
from signbridge.training.losses import LossFactory

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_training")

def main():
    logger.info("Loading training configuration from configs/training.yaml...")
    try:
        config = load_yaml_config(CONFIG_DIR / "training.yaml")
        dataset_cfg = load_yaml_config(CONFIG_DIR / "dataset.yaml")
    except Exception as e:
        logger.error("Failed to load configuration files: %s", e)
        sys.exit(1)
        
    model_name = config.get("model", {}).get("name", "mobilenetv3_small")
    num_classes = config.get("model", {}).get("num_classes", 29)
    pretrained = config.get("model", {}).get("pretrained", True)
    
    asl_path = Path(dataset_cfg["asl"]["path"])
    img_size = config.get("image", {}).get("image_size", 224)

    logger.info("Loading ASL Alphabet dataset from %s...", asl_path)
    dataset = StaticSignDataset(asl_path, training=True, image_size=(img_size, img_size))
    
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
        dataset_name="ASL Alphabet",
        model_name=model_name,
        classes=dataset.classes
    )

if __name__ == "__main__":
    main()
