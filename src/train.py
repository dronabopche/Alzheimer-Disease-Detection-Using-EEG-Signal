"""
Model Training and Validation Pipeline.
Supports Stratified Cross-Validation for ML models and PyTorch training for 1D-CNN-BiLSTM.
"""

import os
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .utils import set_seed, load_config, ensure_dir
from .data_loader import load_or_generate_dataset, ECGDataset
from .models import ECG_CNN_BiLSTM, get_ml_models
from .evaluate import evaluate_predictions, print_evaluation_summary


def train_ml_pipeline(X_df, y, n_splits=5, random_state=42, save_dir="models"):
    """
    Train and evaluate classical ML classifiers using Stratified K-Fold Cross-Validation.
    
    Parameters:
        X_df (pd.DataFrame): Tabular HRV features.
        y (np.ndarray): Binary labels.
        n_splits (int): Number of CV folds.
        random_state (int): Random seed.
        save_dir (str): Directory to save best model artifacts.
        
    Returns:
        dict: Cross-validation results summary across all evaluated models.
    """
    ensure_dir(save_dir)
    feature_names = list(X_df.columns)
    X = X_df.values

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model_templates = get_ml_models(random_state=random_state)

    results = {}

    for model_name, model in model_templates.items():
        print(f"\n--- Training and Evaluating: {model_name} ({n_splits}-Fold CV) ---")
        fold_metrics = []
        best_fold_acc = -1.0
        best_model_artifact = None

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            # Fit model
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
            y_prob = model.predict_proba(X_val_scaled)[:, 1] if hasattr(model, "predict_proba") else None

            metrics = evaluate_predictions(y_val, y_pred, y_prob)
            fold_metrics.append(metrics)

            if metrics["accuracy"] > best_fold_acc:
                best_fold_acc = metrics["accuracy"]
                best_model_artifact = {"model": model, "scaler": scaler, "features": feature_names}

        # Average metrics
        avg_acc = np.mean([m["accuracy"] for m in fold_metrics])
        avg_sens = np.mean([m["sensitivity"] for m in fold_metrics])
        avg_spec = np.mean([m["specificity"] for m in fold_metrics])
        avg_f1 = np.mean([m["f1_score"] for m in fold_metrics])
        avg_auc = np.mean([m["roc_auc"] for m in fold_metrics])

        results[model_name] = {
            "avg_accuracy": float(avg_acc),
            "avg_sensitivity": float(avg_sens),
            "avg_specificity": float(avg_spec),
            "avg_f1": float(avg_f1),
            "avg_auc": float(avg_auc),
        }

        print(f"Mean Accuracy:    {avg_acc * 100:.2f}%")
        print(f"Mean Sensitivity: {avg_sens * 100:.2f}%")
        print(f"Mean Specificity: {avg_spec * 100:.2f}%")
        print(f"Mean F1-Score:    {avg_f1:.4f}")
        print(f"Mean ROC-AUC:     {avg_auc:.4f}")

        # Save model
        clean_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        save_path = os.path.join(save_dir, f"{clean_name}_best.joblib")
        joblib.dump(best_model_artifact, save_path)
        print(f"Saved {model_name} model checkpoint to {save_path}")

    return results


def train_deep_learning_pipeline(X_raw, y, epochs=30, batch_size=32, lr=0.001, save_dir="models", device=None):
    """
    Train 1D-CNN + BiLSTM deep learning model on raw segmented ECG signals.
    
    Parameters:
        X_raw (np.ndarray): Segmented ECG signals of shape (N, sequence_length).
        y (np.ndarray): Binary labels.
        epochs (int): Number of training epochs.
        batch_size (int): Mini-batch size.
        lr (float): Initial learning rate.
        save_dir (str): Directory for model weights.
        device (str/torch.device): Compute device ('cpu' or 'cuda').
        
    Returns:
        tuple: (trained_model, test_metrics, history_dict)
    """
    ensure_dir(save_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Training Deep Learning Model (1D-CNN + BiLSTM) on {device} ---")

    # Stratified Train/Test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    train_dataset = ECGDataset(X_train_raw, y_train)
    test_dataset = ECGDataset(X_test_raw, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = ECG_CNN_BiLSTM(in_channels=1, num_classes=2, lstm_hidden_dim=64, lstm_layers=2, dropout_rate=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_acc = 0.0
    best_model_path = os.path.join(save_dir, "best_ecg_cnn_bilstm.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)

        epoch_train_loss = running_loss / len(train_dataset)

        # Validation phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())

        epoch_val_loss = val_loss / len(test_dataset)
        epoch_val_acc = np.mean(np.array(all_preds) == np.array(all_targets))

        scheduler.step(epoch_val_loss)

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_accuracy"].append(epoch_val_acc)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {epoch_train_loss:.4f} - Val Loss: {epoch_val_loss:.4f} - Val Acc: {epoch_val_acc * 100:.2f}%")

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_path)

    # Load best checkpoint for final evaluation
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    y_test_pred = []
    y_test_prob = []
    y_test_true = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            y_test_pred.extend(preds.cpu().numpy())
            y_test_prob.extend(probs.cpu().numpy())
            y_test_true.extend(batch_y.numpy())

    test_metrics = evaluate_predictions(y_test_true, y_test_pred, y_test_prob)
    print("\n--- Final Deep Learning (1D-CNN + BiLSTM) Test Set Results ---")
    print_evaluation_summary(test_metrics, model_name="1D-CNN + BiLSTM")

    return model, test_metrics, history


def main():
    """
    Main training execution function.
    """
    set_seed(42)
    config = load_config()

    fs = config["data"]["sampling_rate"]
    window_sec = config["data"]["segment_length_sec"]
    overlap = config["data"]["overlap_ratio"]
    save_dir = config["logging"]["save_dir"]

    print("Step 1: Ingesting dataset and computing features...")
    X_features, X_raw, y, subject_ids = load_or_generate_dataset(
        data_dir=config["data"]["raw_dir"],
        fs=fs,
        window_sec=window_sec,
        overlap_ratio=overlap,
    )
    print(f"Total processed ECG segments: {len(y)} across {len(subject_ids)} subjects.")

    print("\nStep 2: Training Machine Learning Classifiers...")
    ml_results = train_ml_pipeline(
        X_features, y, n_splits=config["data"]["n_splits"], random_state=42, save_dir=save_dir
    )

    print("\nStep 3: Training Deep Learning 1D-CNN + BiLSTM Model...")
    dl_model, dl_metrics, dl_history = train_deep_learning_pipeline(
        X_raw,
        y,
        epochs=config["models"]["deep_learning"]["epochs"],
        batch_size=config["models"]["deep_learning"]["batch_size"],
        lr=config["models"]["deep_learning"]["learning_rate"],
        save_dir=save_dir,
    )

    print("\nAll model training and validation completed successfully.")


if __name__ == "__main__":
    main()
