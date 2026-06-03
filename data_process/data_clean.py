from tree_sitter_languages import get_language, get_parser
import pandas as pd
from pathlib import Path
from tqdm import tqdm

LANG = get_language("cpp")
PARSER = get_parser("cpp")

COMMENT_QUERY = LANG.query("(comment) @comment")


def remove_comments_treesitter(code: str) -> str:
    if not isinstance(code, str):
        return code

    code_bytes = bytes(code, "utf8")
    tree = PARSER.parse(code_bytes)
    root = tree.root_node

    captures = COMMENT_QUERY.captures(root)

    if not captures:
        return code

    cleaned = bytearray(code_bytes)

    for node, _ in reversed(captures):
        start = node.start_byte
        end = node.end_byte

        cleaned[start:end] = b' ' * (end - start)

    return cleaned.decode("utf8")


def clean_code_completely(code):
    if pd.isna(code):
        return code
    if not isinstance(code, str):
        code = str(code)

    code_no_comments = remove_comments_treesitter(code)

    lines = code_no_comments.splitlines()
    cleaned_lines = [line.strip() for line in lines if line.strip()]

    return "\n".join(cleaned_lines)

def main():
    DATA_DIR = Path("your path")
    FILENAMES = ["file name"]
    TARGET_COLUMNS = ["func"]

    for name in FILENAMES:
        input_csv = DATA_DIR / f"{name}.csv"
        output_csv = DATA_DIR / f"{name}.csv"

        if not input_csv.exists():
            print(f"not existed: {input_csv}")
            continue

        df = pd.read_csv(input_csv)

        if not df.empty and "func" in df.columns:
            sample = df.iloc[0]["func"]
            print(f"--- Sample ID: {df.iloc[0]['id']} ---")
            print("[Raw]:\n" + str(sample)[:100].replace("\n", "\\n"))
            print("[Cleaned]:\n" + clean_code_completely(sample)[:100].replace("\n", "\\n"))

        for col in TARGET_COLUMNS:
            if col in df.columns:
                tqdm.pandas(desc=f"Cleaning {col}")
                df[col] = df[col].progress_apply(clean_code_completely)

        df.to_csv(output_csv, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
