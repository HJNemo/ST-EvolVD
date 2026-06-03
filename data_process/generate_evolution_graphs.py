import json
import hashlib
import difflib
import copy
from pathlib import Path
from typing import List, Dict, Any, Optional


MAX_HISTORY_DEPTH = 1
CONTAINER_LABELS = {"METHOD", "BLOCK", "CONTROL_STRUCTURE"}
IGNORED_LABELS = {"META_DATA", "COMMENT"}

class ASTNode:
    def __init__(self, data: Dict[str, Any]):
        self.raw_data = data
        self.id = data.get("id")
        self.label = data.get("label", "UNKNOWN")
        self.name = data.get("name", "")
        self.code = data.get("code", "")
        self.line = data.get("line", -1)
        self.order = data.get("order", 0)
        self.children: List['ASTNode'] = []
        self.hash: str = ""
        self.fused_id = None

    def add_child(self, node: 'ASTNode'):
        self.children.append(node)

    def sort_children(self):
        self.children.sort(key=lambda x: (x.order, x.line, x.id))


class ASTTreeBuilder:
    def build(self, graph_data: Dict[str, Any]) -> ASTNode:
        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])
        if not nodes: return None
        node_map = {n["id"]: ASTNode(n) for n in nodes}
        children_ids = set()
        for edge in edges:
            if edge.get("type") == "AST":
                src, dst = edge["src"], edge["dst"]
                if src in node_map and dst in node_map:
                    node_map[src].add_child(node_map[dst])
                    children_ids.add(dst)
        root = None
        for nid, node in node_map.items():
            node.sort_children()
            if nid not in children_ids and node.label == "METHOD":
                root = node
                break
        if not root and node_map:
            for nid, node in node_map.items():
                if nid not in children_ids:
                    root = node
                    break
        if root: self._compute_merkle_hash(root)
        return root
    def _compute_merkle_hash(self, node: ASTNode) -> str:
        child_hashes = "".join([self._compute_merkle_hash(child) for child in node.children])
        content = f"{node.label}|{node.name}|{node.code}|{child_hashes}"
        node.hash = hashlib.md5(content.encode("utf-8")).hexdigest()
        return node.hash


class TemporalGraphGenerator:
    def __init__(self, curr_json: Dict[str, Any]):
        self.fused_nodes = copy.deepcopy(curr_json.get("nodes", []))
        self.fused_edges = copy.deepcopy(curr_json.get("edges", []))

        curr_ids = {n["id"] for n in self.fused_nodes}
        for n in self.fused_nodes:
            n["version"] = 0

        self.next_id = max(curr_ids) + 1 if curr_ids else 10000

    def get_new_id(self) -> int:
        nid = self.next_id
        self.next_id += 1
        return nid

    def create_null_node(self, version: int) -> Dict:
        return {
            "id": self.get_new_id(),
            "label": "NULL_NODE",
            "name": "NULL",
            "code": "<empty>",
            "line": -1,
            "order": 0,
            "version": version
        }

    def generate_n_versions(self, root_curr: ASTNode, history_roots: List[Optional[ASTNode]]) -> Dict[str, Any]:
        if root_curr:
            self._init_curr_mapping(root_curr)
        current_new_root = root_curr
        for idx, root_old in enumerate(history_roots):
            ver_num = idx + 1
            target_ver_label = -ver_num
            if root_old and current_new_root:
                self._process_step(root_old, current_new_root, old_ver_label=target_ver_label)
            elif root_old and not current_new_root:
                self._process_step_all_deleted(root_old, old_ver_label=target_ver_label)
            elif not root_old:
                pass
            current_new_root = root_old
        return self._renumber_graph()

    def _init_curr_mapping(self, node: ASTNode):
        node.fused_id = node.id
        for child in node.children:
            self._init_curr_mapping(child)

    def _process_step(self, root_old: ASTNode, root_new: ASTNode, old_ver_label: int):
        if root_old.hash == root_new.hash:
            self._inherit_fused_ids(root_old, root_new)
            return
        self._process_layer([root_old], [root_new], parent_fused_id_for_old=None, old_ver_label=old_ver_label)

    def _inherit_fused_ids(self, node_old: ASTNode, node_new: ASTNode):
        node_old.fused_id = node_new.fused_id
        for c_old, c_new in zip(node_old.children, node_new.children):
            self._inherit_fused_ids(c_old, c_new)

    def _process_layer(self, nodes_old: List[ASTNode], nodes_new: List[ASTNode],
                       parent_fused_id_for_old: Optional[int], old_ver_label: int):
        matched_indices = self._compute_lcs_indices(nodes_old, nodes_new)
        matched_old_idxs = {m[0] for m in matched_indices}
        matched_new_idxs = {m[1] for m in matched_indices}
        unmatched_old = [i for i in range(len(nodes_old)) if i not in matched_old_idxs]
        unmatched_new_idxs = [j for j in range(len(nodes_new)) if j not in matched_new_idxs]
        paired_new_indices = set()
        for i in unmatched_old:
            node_old = nodes_old[i]
            if node_old.label in IGNORED_LABELS: continue
            found_pair = False
            if node_old.label in CONTAINER_LABELS:
                best_match_idx = -1
                best_sim = 0.0
                for j in unmatched_new_idxs:
                    if j in paired_new_indices: continue
                    node_new = nodes_new[j]
                    if node_old.label != node_new.label: continue
                    if node_old.label == "CONTROL_STRUCTURE":
                        if node_old.name and node_new.name and node_old.name != node_new.name:
                            continue
                    sim = difflib.SequenceMatcher(None, node_old.code, node_new.code).ratio()
                    if sim > best_sim:
                        best_sim = sim
                        best_match_idx = j
                is_block = (node_old.label == "BLOCK")
                threshold = 0.0 if is_block else 0.4
                if best_match_idx != -1 and (best_sim >= threshold or is_block):
                    node_new_match = nodes_new[best_match_idx]
                    node_old.fused_id = node_new_match.fused_id
                    self._process_layer(node_old.children, node_new_match.children,
                                        parent_fused_id_for_old=node_old.fused_id,
                                        old_ver_label=old_ver_label)
                    paired_new_indices.add(best_match_idx)
                    found_pair = True
            if not found_pair:
                revived_node = copy.deepcopy(node_old.raw_data)
                new_uid = self.get_new_id()
                revived_node["id"] = new_uid
                revived_node["version"] = old_ver_label
                self.fused_nodes.append(revived_node)
                node_old.fused_id = new_uid
                if parent_fused_id_for_old is not None:
                    self.fused_edges.append({
                        "src": parent_fused_id_for_old,
                        "dst": new_uid,
                        "type": "PHA"
                    })
                null_ver = old_ver_label + 1
                null_node = self.create_null_node(version=null_ver)
                self.fused_nodes.append(null_node)

                self.fused_edges.append({
                    "src": new_uid,
                    "dst": null_node["id"],
                    "type": "DEL"
                })
                pass
        for j in unmatched_new_idxs:
            if j not in paired_new_indices:
                node_new = nodes_new[j]
                if node_new.label in IGNORED_LABELS: continue
                null_node = self.create_null_node(version=old_ver_label)
                self.fused_nodes.append(null_node)
                target_id = node_new.fused_id
                if target_id is not None:
                    self.fused_edges.append({
                        "src": null_node["id"],
                        "dst": target_id,
                        "type": "ADD"
                    })
        for idx_old, idx_new in matched_indices:
            node_old = nodes_old[idx_old]
            node_new = nodes_new[idx_new]
            node_old.fused_id = node_new.fused_id
            if node_old.children or node_new.children:
                self._process_layer(node_old.children, node_new.children,
                                    parent_fused_id_for_old=node_old.fused_id,
                                    old_ver_label=old_ver_label)

    def _process_step_all_deleted(self, nodes_root: ASTNode, old_ver_label: int):
        self._process_layer([nodes_root], [], parent_fused_id_for_old=None, old_ver_label=old_ver_label)

    def _compute_lcs_indices(self, seq_a: List[ASTNode], seq_b: List[ASTNode]):
        m, n = len(seq_a), len(seq_b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq_a[i - 1].hash == seq_b[j - 1].hash:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        matches = []
        i, j = m, n
        while i > 0 and j > 0:
            if seq_a[i - 1].hash == seq_b[j - 1].hash:
                matches.append((i - 1, j - 1))
                i -= 1
                j -= 1
            elif dp[i - 1][j] > dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        matches.reverse()
        return matches

    def _renumber_graph(self) -> Dict[str, Any]:
        node_map = {}
        new_nodes_list = []
        for idx, node in enumerate(self.fused_nodes):
            old_id = node["id"]
            node_map[old_id] = idx
            node["id"] = idx
            if "fused_id" in node: del node["fused_id"]
            new_nodes_list.append(node)
        new_edges_list = []
        for edge in self.fused_edges:
            src, dst = edge["src"], edge["dst"]
            if src in node_map and dst in node_map:
                edge["src"] = node_map[src]
                edge["dst"] = node_map[dst]
                new_edges_list.append(edge)
        return {"nodes": new_nodes_list, "edges": new_edges_list}


def process_single_sample(curr_path: Path, history_paths: List[Path], output_path: Path) -> str:
    if not curr_path.exists():
        return "SKIP_NO_CURR"
    try:
        builder = ASTTreeBuilder()
        with open(curr_path, 'r', encoding='utf-8') as f:
            data_curr = json.load(f)
        root_curr = builder.build(data_curr)
        generator = TemporalGraphGenerator(data_curr)
        history_roots = []
        found_any_history = False
        for p in history_paths:
            root_v = None
            if p.exists():
                with open(p, 'r', encoding='utf-8') as f:
                    data_v = json.load(f)
                if data_v:
                    root_v = builder.build(data_v)
                    found_any_history = True
            history_roots.append(root_v)
        final_graph = generator.generate_n_versions(root_curr, history_roots)
        status = "SUCCESS"
        if not found_any_history:
            status = "SUCCESS_NO_HISTORY"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_graph, f, indent=2, ensure_ascii=False)
        return status
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"ERR_EXCEPTION: {str(e)}"


def main():
    input_root_dir = Path("your path")
    output_root_dir = Path(f"your path")
    subsets = ["set name"]
    print(f" Start processing with depth = {MAX_HISTORY_DEPTH} (Ver1 ~ Ver{MAX_HISTORY_DEPTH})")
    print(f" Output Dir: {output_root_dir}")
    stats = {"total": 0, "success": 0, "failed": 0}
    for subset in subsets:
        subset_input_dir = input_root_dir / subset
        subset_output_dir = output_root_dir / subset
        if not subset_input_dir.exists(): continue
        try:
            sample_dirs = sorted([d for d in subset_input_dir.iterdir() if d.is_dir()],
                                 key=lambda x: int(x.name) if x.name.isdigit() else x.name)
        except:
            sample_dirs = sorted([d for d in subset_input_dir.iterdir() if d.is_dir()])
        for sample_dir in sample_dirs:
            sample_id = sample_dir.name
            stats["total"] += 1
            curr_file = sample_dir / "func.json"
            history_paths = []
            for i in range(1, MAX_HISTORY_DEPTH + 1):
                history_paths.append(sample_dir / f"ver{i}.json")
            output_file = subset_output_dir / sample_id / "fused.json"
            if stats["total"] % 100 == 0:
                print(f"   -> {stats['total']} samples processed...")
            res = process_single_sample(curr_file, history_paths, output_file)
            if "ERR" in res:
                stats["failed"] += 1
            else:
                stats["success"] += 1
    print(f"\nDone. Total: {stats['total']}, Success: {stats['success']}, Failed: {stats['failed']}")

if __name__ == "__main__":
    main()
