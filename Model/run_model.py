import os
import time
import torch
import json
from pathlib import Path
import gc
from datetime import timedelta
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


def evaluate(model, loader, device, return_details=False, threshold=0.5):
    model.eval()
    all_preds, all_labels = [], []
    all_probs = []
    all_embeddings = []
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
            preds = (probs >= threshold).long()
            all_preds.append(preds.cpu())
            all_labels.append(data.y.cpu())
    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs_np = torch.cat(all_probs).numpy()
    try:
        auc_score = roc_auc_score(all_labels, all_probs_np)
    except ValueError:
        auc_score = 0.5
    metrics = {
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
    PYG_DATASET_ROOT_DIR = Path(args.data_dir)
    CSV_ROOT = Path("../dataset/devign/features")
    train_csv = [str(CSV_ROOT / "train.csv")]
    val_csv = [str(CSV_ROOT / "validation.csv")]
    train_dataset = VulnerabilityDataset(root=str(PYG_DATASET_ROOT_DIR / "train"), csv_paths=train_csv,
                                         max_history_ver=args.history_length)
    val_dataset = VulnerabilityDataset(root=str(PYG_DATASET_ROOT_DIR / "validation"), csv_paths=val_csv,
                                       max_history_ver=args.history_length)

    NUM_RELATIONS = 7
    try:
        with open("../data_process/edge_type_map.json", 'r') as f:
            NUM_RELATIONS = len(json.load(f))
    except:
        pass
    num_node_features = train_dataset[0].num_node_features
    num_workers = 8
    train_loader = DataLoader(train_dataset, batch_size=GLOBAL_BATCH_SIZE, shuffle=True,
                              num_workers=num_workers, worker_init_fn=seed_worker, generator=g, pin_memory=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=GLOBAL_BATCH_SIZE, shuffle=False,
                            num_workers=num_workers, worker_init_fn=seed_worker, generator=g, pin_memory=True,
                            persistent_workers=True)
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

    model = DualTowerTransformerModel(
        rgcn_args=rgcn_args,
        transformer_args=transformer_args,
        fusion_hidden_dim=FUSION_HIDDEN_DIM
    ).to(device)

    model.fusion.classifier[1].p = FUSION_DROPOUT
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=GLOBAL_WEIGHT_DECAY)
    criterion = torch.nn.CrossEntropyLoss()

    EPOCHS = 50
    best_val_f1 = 0.0
    best_model_path = f"best_Model/best_DualBranc_{args.history_length}ver.pt"

    history = {'loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        start_time_epoch = time.time()
        loss = train(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, device)
        history['loss'].append(loss)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])
        MIN_THRESHOLD = 0.60
        current_acc = val_metrics["accuracy"]
        current_f1 = val_metrics["f1"]
        current_pre = val_metrics["precision"]
        current_rec = val_metrics["recall"]
        meets_basic_requirements = (
                current_acc >= MIN_THRESHOLD and
                current_f1 >= MIN_THRESHOLD and
                current_pre >= MIN_THRESHOLD and
                current_rec >= MIN_THRESHOLD
        )
        if current_f1 > best_val_f1 and meets_basic_requirements:
            best_val_f1 = val_metrics["f1"]
            print(f"Best Model Updated: Ep {epoch} | F1: {best_val_f1:.4f} | (Acc: {val_metrics['accuracy']:.4f})")
            torch.save(model.state_dict(), best_model_path)
        end_time_epoch = time.time()
        elapsed_time_epoch = end_time_epoch - start_time_epoch
        formatted_time_epoch = str(timedelta(seconds=int(elapsed_time_epoch)))
        print(
            f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Val Acc: {val_metrics["accuracy"]:.4f}, Val F1: {val_metrics["f1"]:.4f}, '
            f'Val Pre: {val_metrics["precision"]:.4f}, Val Recall: {val_metrics["recall"]:.4f}, Val AUC: {val_metrics["auc"]:.4f}, time: {formatted_time_epoch}')
    elapsed_time = time.time() - start_time
    formatted_time = str(timedelta(seconds=int(elapsed_time)))

    print("\n" + "=" * 50)
    print(f" train time: {formatted_time} ({elapsed_time:.2f} s)")
    print("=" * 50 + "\n")

    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))

    _, y_true_val, y_prob_val_raw, embeddings = evaluate(model, val_loader, device, return_details=True)

    best_thr = 0.5
    y_pred_final = (y_prob_val_raw >= best_thr).astype(int)

    final_metrics = {
        "accuracy": accuracy_score(y_true_val, y_pred_final),
        "precision": precision_score(y_true_val, y_pred_final, zero_division=0),
        "recall": recall_score(y_true_val, y_pred_final, zero_division=0),
        "f1": f1_score(y_true_val, y_pred_final, zero_division=0),
        "auc": roc_auc_score(y_true_val, y_prob_val_raw)
    }

    print("\n" + "=" * 50)
    print(f"        Raw Probabilities")
    print("=" * 50)
    print(f"  Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"  Precision: {final_metrics['precision']:.4f}")
    print(f"  Recall:    {final_metrics['recall']:.4f}")
    print(f"  F1 Score:  {final_metrics['f1']:.4f}")
    print(f"  AUC Score: {final_metrics['auc']:.4f}")
    print("=" * 50 + "\n")

    try:
        del model, optimizer, train_loader, val_loader
    except NameError:
        pass

if __name__ == "__main__":
    experiment_configs = [
        {"data_dir": ".your path", "history": 3}
    ]
    class DummyArgs:
        pass
    for experiment in experiment_configs:
        args = DummyArgs()
        args.data_dir = experiment["data_dir"]
        args.history_length = experiment["history"]
        print(f" Start test -> : dataset：{args.data_dir}")
        try:
            main(args)
        except Exception as e:
            print(f"running {args.data_dir} : {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            time.sleep(5)
