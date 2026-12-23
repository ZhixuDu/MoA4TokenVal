"""GSM-Symbolic (apple/GSM-Symbolic, config main, full 5,000-row test split)
prepared in our items format as dataset "gsm_symbolic" (D11)."""
import json
import re

from datasets import load_dataset

SUFFIX = ("\n\nPlease reason step by step, and end your response with "
          "'The final answer is X.'")


def main():
    d = load_dataset("apple/GSM-Symbolic", "main", split="test")
    n = 0
    with open("data/items_symbolic.jsonl", "w") as f:
        for i, row in enumerate(d):
            ans = row["answer"]
            m = re.search(r"####\s*([-\d,\.]+)", ans)
            if not m:
                nums = re.findall(r"[-\d,\.]+", ans)
                if not nums:
                    continue
                gold = nums[-1]
            else:
                gold = m.group(1)
            gold = gold.replace(",", "").rstrip(".")
            f.write(json.dumps({
                "item_id": f"gsm_symbolic:{i:05d}",
                "dataset": "gsm_symbolic",
                "prompt": row["question"] + SUFFIX,
                "gold": {"answer": gold},
                "meta": {"template": row["original_id"],
                         "instance": row["instance"]}}) + "\n")
            n += 1
    print(f"[symbolic_prep] {n} items -> data/items_symbolic.jsonl")


if __name__ == "__main__":
    main()
