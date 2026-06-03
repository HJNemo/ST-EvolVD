import os
import gc
import time
import torch
import argparse
import json
import numpy as np
from pathlib import Path
from datetime import timedelta
from sklearn.model_selection import KFold
from torch.utils.data import ConcatDataset, Subset
from torch_geometric.loader import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from model import VulnerabilityDataset, DualTowerTransformerModel, seed_worker, set_seed

g = torch.Generator()
g.manual_seed(42)

def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        data.edge_type = data.edge_attr
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device, criterion, return_details=False, threshold=0.5):
    model.eval()
    all_preds, all_labels = [], []
    all_probs = []
    all_embeddings = []
    total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            data.edge_type = data.edge_attr
            if return_details:
                out, emb = model(data, return_embedding=True)
                probs = torch.softmax(out, dim=1)[:, 1]
                all_probs.append(probs.cpu())
                all_embeddings.append(emb.cpu())
            else:
                out = model(data)
                probs = torch.softmax(out, dim=1)[:, 1]
                all_probs.append(probs.cpu())
            loss = criterion(out, data.y)
            total_loss += loss.item() * data.num_graphs
            preds = (probs >= threshold).long()
            all_preds.append(preds.cpu())
            all_labels.append(data.y.cpu())
    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs_np = torch.cat(all_probs).numpy()
    val_loss = total_loss / len(loader.dataset)
    try:
        auc_score = roc_auc_score(all_labels, all_probs_np)
    except ValueError:
        auc_score = 0.5
    metrics = {
        "val_loss": val_loss,
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "auc": auc_score
    }
    if return_details:
        return metrics, all_labels, all_probs_np, torch.cat(all_embeddings).numpy()
    else:
        return metrics


def main(args):
    SEED = 42
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    param_path_RGCN = "Hyperparameter/params_RGCN.json"
    if os.path.exists(param_path_RGCN):
        with open(param_path_RGCN, 'r') as f:
            rgcn = json.load(f)["params"]
            HIDDEN_CHANNELS = rgcn.get("hidden_channels", 256)
            DROPOUT_RGCN = rgcn.get("dropout", 0.4)

    param_path_Trans = "Hyperparameter/params_transformer.json"
    if os.path.exists(param_path_Trans):
        with open(param_path_Trans, 'r') as f:
            trans = json.load(f)["params"]
            TRANS_DROPOUT = trans.get("dropout", 0.16)

    param_path_DualTower = "Hyperparameter/params_DualBranch.json"
    if os.path.exists(param_path_DualTower):
        with open(param_path_DualTower, 'r') as f:
            dt = json.load(f)["params"]
            FUSION_HIDDEN_DIM = dt.get("fusion_hidden_dim", 64)
            FUSION_DROPOUT = dt.get("fusion_dropout", 0.3)
            GLOBAL_BATCH_SIZE = dt.get("batch_size", 64)
            GLOBAL_WEIGHT_DECAY = dt.get("weight_decay", 1e-05)
            LR = dt.get("lr", 0.001)
    else:
        raise FileNotFoundError(f"DualTower parameter file not found: {param_path_DualTower}")

    EPOCHS = 100
    NUM_FOLDS = 5

    PYG_DATASET_ROOT_DIR = Path(args.data_dir)
    CSV_ROOT = Path("../dataset/devign/features")
    train_csv = [str(CSV_ROOT / "train.csv")]
    val_csv = [str(CSV_ROOT / "validation.csv")]

    try:
        train_dataset = VulnerabilityDataset(root=str(PYG_DATASET_ROOT_DIR / "train"), csv_paths=train_csv,
                                             max_history_ver=args.history_length)
        val_dataset = VulnerabilityDataset(root=str(PYG_DATASET_ROOT_DIR / "validation"), csv_paths=val_csv,
                                           max_history_ver=args.history_length)
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        return

    unified_dataset = ConcatDataset([train_dataset, val_dataset])

    NUM_RELATIONS = 7
    try:
        with open("../data_process/edge_type_map.json", 'r') as f:
            NUM_RELATIONS = len(json.load(f))
    except:
        pass

    num_node_features = unified_dataset[0].num_node_features
    num_workers = 8

    rgcn_args = {
        'in_channels': num_node_features,
        'hidden_channels': HIDDEN_CHANNELS,
        'num_relations': NUM_RELATIONS,
        'dropout': DROPOUT_RGCN,
        'max_ver_lookback': args.history_length
    }

    transformer_args = {
        'input_size': 5,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': TRANS_DROPOUT
    }

    kfold = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

    oof_true = []
    oof_prob = []
    oof_pred = []
    oof_emb = []
    oof_emb_untrained = []
    all_histories = []
    fold_metrics = []

    print("\n" + "=" * 60)
    print(f"[INFO] Starting {NUM_FOLDS}-Fold cross-validation")
    print("=" * 60)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(np.arange(len(unified_dataset)))):
        print(f"\n{'=' * 20} Fold {fold + 1}/{NUM_FOLDS} {'=' * 20}")

        train_sub = Subset(unified_dataset, train_idx)
        val_sub = Subset(unified_dataset, val_idx)

        g_fold = torch.Generator()
        g_fold.manual_seed(SEED + fold)

        train_loader = DataLoader(train_sub, batch_size=GLOBAL_BATCH_SIZE, shuffle=True,
                                  num_workers=num_workers, worker_init_fn=seed_worker, generator=g_fold,
                                  pin_memory=True)
        val_loader = DataLoader(val_sub, batch_size=GLOBAL_BATCH_SIZE, shuffle=False,
                                num_workers=num_workers, worker_init_fn=seed_worker, generator=g_fold, pin_memory=True)

        model = DualTowerTransformerModel(
            rgcn_args=rgcn_args,
            transformer_args=transformer_args,
            fusion_hidden_dim=FUSION_HIDDEN_DIM
        ).to(device)

        model.fusion.classifier[1].p = FUSION_DROPOUT

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=GLOBAL_WEIGHT_DECAY)
        criterion = torch.nn.CrossEntropyLoss()

        _, _, _, untrained_emb = evaluate(model, val_loader, device, criterion, return_details=True)
        oof_emb_untrained.append(untrained_emb)

        best_model_path = f"best_Model_5Fold/best_DualBranch_{args.history_length}ver_fold{fold + 1}.pt"
        os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

        best_val_f1 = 0.0

        fold_history = {'loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
        start_time = time.time()

        for epoch in range(1, EPOCHS + 1):
            start_time_epoch = time.time()

            loss = train(model, train_loader, optimizer, criterion, device)

            val_mets = evaluate(model, val_loader, device, criterion, threshold=0.5)

            fold_history['loss'].append(loss)
            fold_history['val_loss'].append(val_mets['val_loss'])
            fold_history['val_acc'].append(val_mets['accuracy'])
            fold_history['val_f1'].append(val_mets['f1'])
            fold_history['val_auc'].append(val_mets['auc'])

            if val_mets["f1"] > best_val_f1:
                best_val_f1 = val_mets["f1"]
                torch.save(model.state_dict(), best_model_path)

            end_time_epoch = time.time()
            elapsed_time = end_time_epoch - start_time_epoch
            formatted_time_epoch = str(timedelta(seconds=int(elapsed_time)))

            if epoch % 10 == 0 or epoch == EPOCHS:
                acc = val_mets["accuracy"]
                print(
                    f"  [Fold {fold + 1}] Ep {epoch:02d} | Train Loss: {loss:.4f} | Val Loss: {val_mets['val_loss']:.4f} "
                    f"| Val F1: {val_mets['f1']:.4f} | time: {formatted_time_epoch} | best F1: {best_val_f1:.4f} (acc: {acc:.4f})")

        all_histories.append(fold_history)

        model.load_state_dict(torch.load(best_model_path))
        fold_mets, y_true_val, y_prob_val, emb = evaluate(model, val_loader, device, criterion, return_details=True)

        print(f" Fold {fold + 1} Best Results -> F1: {fold_mets['f1']:.4f} | Acc: {fold_mets['accuracy']:.4f}")

        elapsed_time = time.time() - start_time
        formatted_time = str(timedelta(seconds=int(elapsed_time)))

        print("\n" + "=" * 50)
        print(f"[TIME] Fold {fold + 1} training completed in {formatted_time} ({elapsed_time:.2f}s)")
        print("=" * 50 + "\n")

        fold_metrics.append(fold_mets)
        oof_true.append(y_true_val)
        oof_prob.append(y_prob_val)
        oof_pred.append((y_prob_val >= 0.5).astype(int))
        oof_emb.append(emb)

        try:
            del model, optimizer, train_loader, val_loader, train_sub, val_sub
        except NameError:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(2)

    save_plot_dir = f"plots_5Fold/"
    os.makedirs(save_plot_dir, exist_ok=True)

    raw_data_path = os.path.join(save_plot_dir, "CV5_raw_plot_data.pt")
    torch.save({
        'histories': all_histories,
        'y_true_list': oof_true,
        'y_prob_list': oof_prob,
        'y_pred_list': oof_pred,
        'embeddings_list': oof_emb,
        'untrained_embeddings_list': oof_emb_untrained
    }, raw_data_path)

    print("\n" + "=" * 50)
    print(f"    5-Fold CV")
    print("=" * 50)
    f1_list = [m['f1'] for m in fold_metrics]
    auc_list = [m['auc'] for m in fold_metrics]
    acc_list = [m['accuracy'] for m in fold_metrics]
    prec_list = [m['precision'] for m in fold_metrics]
    rec_list = [m['recall'] for m in fold_metrics]
    print(f"  Accuracy:  {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
    print(f"  Precision: {np.mean(prec_list):.4f} ± {np.std(prec_list):.4f}")
    print(f"  Recall:    {np.mean(rec_list):.4f} ± {np.std(rec_list):.4f}")
    print(f"  F1 Score:  {np.mean(f1_list):.4f} ± {np.std(f1_list):.4f}")
    print(f"  AUC Score: {np.mean(auc_list):.4f} ± {np.std(auc_list):.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--history_length', type=int, required=True)
    args = parser.parse_args()
    os.chdir(Path(__file__).parent)
    main(args)

