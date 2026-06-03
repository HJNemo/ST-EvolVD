import os
import json
import torch
import gc
import concurrent.futures
import pandas as pd  # 新增 pandas 用于读取 CSV
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from torch_geometric.data import Data

os.environ["TOKENIZERS_PARALLELISM"] = "false"

INPUT_ROOT = Path(f"your path")
OUTPUT_ROOT = Path(f"your path")
MAP_FILE = Path("edge_type_map.json")

CSV_DIR = Path("your path")
CSV_FILES = [
    "train"
]

MODEL_NAME = "microsoft/codebert-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FILE_CHUNK_SIZE = 1000
BERT_BATCH_SIZE = 64
IO_WORKERS = 16
SAVE_WORKERS = 8

def save_in_process(args):
    x, edge_idxs, edge_types, versions, label, save_path = args

    try:
        pyg_data = Data(
            x=x,
            edge_index=torch.tensor(edge_idxs, dtype=torch.long),
            edge_attr=torch.tensor(edge_types, dtype=torch.long),
            node_version=torch.tensor(versions, dtype=torch.float).unsqueeze(1),
            y=torch.tensor([label], dtype=torch.long)
        )

        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pyg_data, save_path)
        return True
    except Exception as e:
        print(f"Save Error {save_path}: {e}")
        return False

def build_global_edge_map():
    if MAP_FILE.exists():
        with open(MAP_FILE, 'r') as f: return json.load(f)

    edge_types = set()
    all_files = list(INPUT_ROOT.rglob("fused.json"))

    def scan_file(path):
        local_types = set()
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for edge in data.get('edges', []):
                    local_types.add(edge.get('type', 'UNKNOWN'))
        except:
            pass
        return local_types
    with concurrent.futures.ThreadPoolExecutor(max_workers=IO_WORKERS) as executor:
        results = list(tqdm(executor.map(scan_file, all_files), total=len(all_files), desc="Scanning Edges"))
    for res in results: edge_types.update(res)
    sorted_types = sorted(list(edge_types))
    edge_map = {etype: i for i, etype in enumerate(sorted_types)}
    with open(MAP_FILE, 'w', encoding='utf-8') as f:
        json.dump(edge_map, f, indent=2)
    return edge_map


def load_all_labels():
    label_map = {}
    for filename in CSV_FILES:
        path = CSV_DIR / filename
        if not path.exists():
            continue
        try:
            try:
                df = pd.read_csv(path, encoding='utf-8')
            except:
                df = pd.read_csv(path, encoding='utf-8-sig')
            count = 0
            for _, row in df.iterrows():
                sid = str(row['id']).strip()
                label = int(row['label'])
                label_map[sid] = label
                count += 1
        except Exception as e:
            print(f"{path}: {e}")
    return label_map


class DatasetProcessor:
    def __init__(self, edge_map, label_map):
        self.edge_map = edge_map
        self.label_map = label_map
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
        self.model.eval()

    def get_embeddings_batched(self, all_texts: list):
        all_embeddings = []
        iterator = tqdm(range(0, len(all_texts), BERT_BATCH_SIZE),
                        desc="  -> [GPU] Encoding", leave=False, unit="batch")
        for i in iterator:
            batch = all_texts[i: i + BERT_BATCH_SIZE]
            batch = [t if t and t.strip() else "<UNK>" for t in batch]
            with torch.no_grad():
                inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(
                    DEVICE)
                outputs = self.model(**inputs)
                emb = outputs.last_hidden_state[:, 0, :].cpu()
                all_embeddings.append(emb)
        if not all_embeddings: return torch.empty(0, 768)
        return torch.cat(all_embeddings, dim=0)

    def process_chunk(self, file_paths: list):
        def load_one(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f), path
            except:
                return None, path

        with concurrent.futures.ThreadPoolExecutor(max_workers=IO_WORKERS) as executor:
            results = list(tqdm(executor.map(load_one, file_paths), total=len(file_paths),
                                desc="  -> [IO] Reading JSONs", leave=False))

        valid_data = [(d, p) for d, p in results if d is not None]
        if not valid_data: return

        all_node_texts = []
        graph_node_counts = []
        for data, _ in valid_data:
            nodes = data.get('nodes', [])
            nodes.sort(key=lambda x: x['id'])
            for n in nodes:
                text = f"{n.get('label', 'UNKNOWN')}: {n.get('name', '')} [SEP] {n.get('code', '')}"
                all_node_texts.append(text)
            graph_node_counts.append(len(nodes))

        total_embeddings = self.get_embeddings_batched(all_node_texts)

        process_tasks = []
        cursor = 0

        for idx, (data_json, path) in enumerate(valid_data):
            num_nodes = graph_node_counts[idx]
            x_slice = total_embeddings[cursor: cursor + num_nodes].clone()
            cursor += num_nodes

            nodes = data_json.get('nodes', [])
            nodes.sort(key=lambda x: x['id'])
            versions = [n.get('version', 0) for n in nodes]

            edges = data_json.get('edges', [])
            src_list, dst_list, type_list = [], [], []
            for edge in edges:
                src_list.append(edge['src'])
                dst_list.append(edge['dst'])
                t_str = edge.get('type', 'UNKNOWN')
                t_id = self.edge_map.get(t_str, self.edge_map.get("UNKNOWN", 0))
                type_list.append(t_id)

            subset = path.parent.parent.name
            fid = path.parent.name
            save_path = OUTPUT_ROOT / subset / f"{fid}.pt"

            label = self.label_map.get(fid, 0)

            task_args = (x_slice, [src_list, dst_list], type_list, versions, label, save_path)
            process_tasks.append(task_args)

        with concurrent.futures.ProcessPoolExecutor(max_workers=SAVE_WORKERS) as executor:
            list(tqdm(executor.map(save_in_process, process_tasks),
                      total=len(process_tasks),
                      desc="  -> [IO] Saving .pt",
                      leave=False))

        del total_embeddings, all_node_texts, process_tasks, valid_data


def main():
    edge_map = build_global_edge_map()

    label_map = load_all_labels()

    processor = DatasetProcessor(edge_map, label_map)

    all_files = list(INPUT_ROOT.rglob("fused.json"))

    files_to_process = []
    for p in tqdm(all_files, desc="Checking"):
        subset = p.parent.parent.name
        fid = p.parent.name
        if not (OUTPUT_ROOT / subset / f"{fid}.pt").exists():
            files_to_process.append(p)

    if not files_to_process: return

    chunks = [files_to_process[i:i + FILE_CHUNK_SIZE] for i in range(0, len(files_to_process), FILE_CHUNK_SIZE)]

    for chunk in tqdm(chunks, desc="Total Progress", unit="chunk"):
        processor.process_chunk(chunk)
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.multiprocessing.set_sharing_strategy('file_system')
    main()
