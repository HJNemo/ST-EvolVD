import json
from pathlib import Path
from typing import Dict, Any, List, Set

# ---------------------------------------------------------
# 1. 配置区域
# ---------------------------------------------------------
# validation  test   train
filename = "case"
INPUT_ROOT = Path(f"temp/exported_graphson/{filename}")
OUTPUT_ROOT = Path(f"cleaned_graphs_dataset/{filename}")

# 定义核心边的类型
CORE_EDGE_TYPES = {"AST", "CFG", "REACHING_DEF", "CDG"}

# 不需要显示剔除 LABEL，因为我们通过 AST 遍历只抓取函数内部的节点，
# 像 META_DATA, NAMESPACE 这些游离节点自然会被排除在外。
def get_property(node: Dict, prop_name: str, default=None):
    """从节点属性中提取值，解包复杂结构"""
    props = node.get("properties", {})
    prop_field = props.get(prop_name)

    if prop_field is None:
        return node.get(prop_name, default)

    def unwrap(val):
        if isinstance(val, list):
            return unwrap(val[0]) if val else default
        if isinstance(val, dict):
            return unwrap(val["@value"]) if "@value" in val else default
        return val

    result = unwrap(prop_field)
    return result if result is not None else default


def build_indices(nodes, edges):
    """构建快速查找索引"""
    node_map = {}
    for n in nodes:
        raw_id = n.get("id", {}).get("@value") if isinstance(n.get("id"), dict) else n.get("id")
        node_map[raw_id] = n

    ast_children = {nid: [] for nid in node_map}
    processed_edges = []

    for e in edges:
        label = e.get("label")
        src = e.get("outV", {}).get("@value") if isinstance(e.get("outV"), dict) else e.get("outV")
        dst = e.get("inV", {}).get("@value") if isinstance(e.get("inV"), dict) else e.get("inV")

        if src not in node_map or dst not in node_map:
            continue

        processed_edges.append({"src": src, "dst": dst, "label": label})
        if label == "AST":
            ast_children[src].append(dst)

    return node_map, ast_children, processed_edges


def collect_subgraph_nodes(root_id, ast_children) -> Set:
    """从 Method 根节点开始，通过 AST 遍历收集所有子节点 ID"""
    nodes_in_func = set()
    stack = [root_id]

    while stack:
        curr = stack.pop()
        if curr in nodes_in_func: continue
        nodes_in_func.add(curr)
        for child in ast_children.get(curr, []):
            stack.append(child)
    return nodes_in_func


# ================= 核心清洗逻辑 =================
def clean_graphson(filepath: Path) -> List[Dict[str, Any]]:
    if not filepath.exists(): return []

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            raw = json.load(f)
    except Exception as e:
        print(f"⚠️ 读取错误 {filepath}: {e}")
        return []

    graph = raw.get("@value", raw) if "@value" in raw else raw
    raw_nodes = graph.get("vertices", [])
    raw_edges = graph.get("edges", [])

    if not raw_nodes: return []

    # 1. 构建索引
    node_map, ast_children_map, all_edges = build_indices(raw_nodes, raw_edges)

    # 2. 寻找用户 Method
    user_methods = []
    for nid, node in node_map.items():
        if node.get("label") == "METHOD":
            is_external = get_property(node, "IS_EXTERNAL", False)
            name = get_property(node, "NAME", "")
            if (not is_external) and (name != "<global>") and ("<operator>" not in name):
                user_methods.append(node)

    cleaned_function_graphs = []

    # 3. 提取子图
    for method_node in user_methods:
        method_root_id = method_node.get("id", {}).get("@value") if isinstance(method_node.get("id"),
                                                                               dict) else method_node.get("id")
        method_name = get_property(method_node, "NAME", "unknown")

        node_ids_in_scope = collect_subgraph_nodes(method_root_id, ast_children_map)

        new_nodes = []
        raw_to_new_id = {}
        curr_id = 0
        sorted_ids = [method_root_id] + sorted([nid for nid in node_ids_in_scope if nid != method_root_id])

        for raw_id in sorted_ids:
            n = node_map[raw_id]

            # --- 属性提取 ---
            original_label = n.get("label")
            prop_name = get_property(n, "NAME", "")
            prop_type = get_property(n, "TYPE_FULL_NAME", "")
            prop_code = get_property(n, "CODE", "") or get_property(n, "code", "")
            # [新增] 提取 ORDER 属性，默认为 0
            prop_order = get_property(n, "ORDER", 0)

            # --- 过滤噪声 ---
            if original_label == "METHOD_PARAMETER_OUT": continue
            if original_label == "MODIFIER": continue

            # --- 标签与代码清洗 ---
            final_label = original_label
            final_code = str(prop_code) if prop_code else ""

            # 1. 参数重命名
            if original_label == "METHOD_PARAMETER_IN":
                final_label = "PARAM"

            # 2. 运算符显示优化
            elif original_label == "CALL":
                if prop_name.startswith("<operator>"):
                    final_label = prop_name
                    final_label = "CALL"

                    # 3. 修复 METHOD_RETURN
            elif original_label == "METHOD_RETURN":
                if prop_type:
                    final_code = prop_type

            # --- 构建新节点 ---
            raw_to_new_id[raw_id] = curr_id
            new_nodes.append({
                "id": curr_id,
                "label": final_label,
                "name": prop_name,
                "type": prop_type,
                "code": final_code,
                "line": get_property(n, "LINE_NUMBER", -1),
                "order": int(prop_order)
            })
            curr_id += 1

        # 4. 边提取
        new_edges = []
        for e in all_edges:
            if e["label"] not in CORE_EDGE_TYPES: continue
            if e["src"] in raw_to_new_id and e["dst"] in raw_to_new_id:
                lbl = "DDG" if e["label"] == "REACHING_DEF" else e["label"]
                new_edges.append({
                    "src": raw_to_new_id[e["src"]],
                    "dst": raw_to_new_id[e["dst"]],
                    "type": lbl
                })

        if len(new_nodes) > 1:
            cleaned_function_graphs.append({
                "function_name": method_name,
                "nodes": new_nodes,
                "edges": new_edges
            })

    return cleaned_function_graphs


# =========================================================
# 3. 批量处理逻辑
# =========================================================
def batch_process():
    # 1. 检查输入目录
    if not INPUT_ROOT.exists():
        print(f"❌ 错误：输入目录不存在 -> {INPUT_ROOT}")
        return

    # 2. 获取所有样本目录
    all_sample_dirs = [d for d in INPUT_ROOT.iterdir() if d.is_dir()]

    # 尝试按数字排序 (如 1, 2, 10)，失败则按字符串排序
    try:
        all_sample_dirs.sort(key=lambda x: int(x.name))
    except ValueError:
        all_sample_dirs.sort(key=lambda x: x.name)

    # 去掉切片限制，使用全量数据
    target_dirs = all_sample_dirs
    total_samples = len(target_dirs)

    print(f"🚀 开始全量处理，共发现 {total_samples} 个样本...")
    print(f"📂 输入: {INPUT_ROOT}")
    print(f"📂 输出: {OUTPUT_ROOT}")
    print("-" * 50)

    count_processed = 0
    count_skipped = 0

    # 3. 遍历处理
    for idx, sample_dir in enumerate(target_dirs, 1):
        sample_id = sample_dir.name
        versions = ["func", "func_v1"]

        has_valid_output = False

        for ver in versions:
            json_path = sample_dir / ver / "export.json"

            # --- 定义输出路径 ---
            output_dir = OUTPUT_ROOT / sample_id
            final_name = f"{ver}.json"
            output_file = output_dir / final_name

            if output_file.exists():
                has_valid_output = True  # 标记为有效，防止被计入 skipped
                continue  # <--- 跳过后续清洗步骤

            if json_path.exists():
                # 调用清洗函数
                cleaned_graphs_list = clean_graphson(json_path)

                if cleaned_graphs_list:
                    # 取第一个函数图
                    g_data = cleaned_graphs_list[0]

                    output_dir = OUTPUT_ROOT / sample_id
                    output_dir.mkdir(parents=True, exist_ok=True)

                    final_name = f"{ver}.json"
                    output_file = output_dir / final_name

                    with open(output_file, 'w', encoding='utf-8') as f:
                        json.dump(g_data, f, indent=2, ensure_ascii=False)

                    has_valid_output = True

        if has_valid_output:
            count_processed += 1
        else:
            count_skipped += 1
            print(json_path)
            print(sample_id)
            print(json_path.exists())

        # 每处理 100 个打印一次进度，避免刷屏
        if idx % 100 == 0 or idx == total_samples:
            print(f"[{idx}/{total_samples}] 已处理 {sample_id} ...")

    print("-" * 50)
    print(f"✅ 全量处理完成！")
    print(f"   成功生成: {count_processed} 个样本")
    print(f"   跳过/无效: {count_skipped} 个样本")
    print(f"📂 结果保存在: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    batch_process()

