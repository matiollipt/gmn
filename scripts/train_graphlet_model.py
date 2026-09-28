# train_graphlet_model.py
# Training entry point for graphlet-based PPI prediction.

import pandas as pd
import torch
from torch.utils.data import DataLoader
import mlflow
from mlflow import pytorch as mlflow_torch

from gmn.datasets import GraphletPairDataset, collate_graphlet_pairs
from gmn.graphlet_model import GraphletLinkPredictor, train_epoch, evaluate
from gmn.paths import GRAPHLET_DIR, PROCESSED_DATA_DIR, MODELS_DIR


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load datasets
    train_path = PROCESSED_DATA_DIR / "train_filtered.csv"
    val_path = PROCESSED_DATA_DIR / "val_filtered.csv"
    if not train_path.exists() or train_path.stat().st_size < 100:
        train_path = PROCESSED_DATA_DIR / "train.csv"
        val_path = PROCESSED_DATA_DIR / "val.csv"
    
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found at {train_path}. Run preprocessing first.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    train_ds = GraphletPairDataset(train_df, GRAPHLET_DIR)
    val_ds = GraphletPairDataset(val_df, GRAPHLET_DIR)

    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_graphlet_pairs)
    val_dl = DataLoader(val_ds, batch_size=32, collate_fn=collate_graphlet_pairs)

    # Initialize model
    model = GraphletLinkPredictor(in_dim=20, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    mlflow.set_experiment("graphlet_model")
    
    print(f"Starting training on {device}...")
    with mlflow.start_run():
        mlflow.log_params({"lr": 1e-3, "hidden_dim": 64, "batch_size": 32})
        
        for epoch in range(10):
            train_loss = train_epoch(model, train_dl, optimizer, device)
            acc, auc, val_loss = evaluate(model, val_dl, device)
            
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": acc,
                "val_auc": auc,
            }, step=epoch)
            
            print(
                f"Epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {acc:.3f} | val_auc {auc:.3f}"
            )

        MODELS_DIR.mkdir(exist_ok=True, parents=True)
        mlflow_torch.log_model(model, artifact_path="model", serialization_format="pickle")
        torch.save(model.state_dict(), MODELS_DIR / "graphlet_model.pt")
        print(f"Model saved to {MODELS_DIR / 'graphlet_model.pt'}")


if __name__ == "__main__":
    main()
