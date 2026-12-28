import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path("data/processed")
SEED = 42
HDFS_RE = re.compile(r"^\d{6} \d{6} \d+ \w+ [\w\.\$]+: (.*)$")
BLK_RE = re.compile(r"blk_-?\d+")


def find(name):
    """Tìm file theo tên trong các thư mục có thể chứa nó (bỏ qua .venv)."""
    for root in (Path("data/raw"), Path("HDFS_v1"), Path("BGL")):
        if root.exists():
            hits = list(root.rglob(name))
            if hits:
                return hits[0]
    if Path(name).exists():
        return Path(name)
    raise FileNotFoundError(f"Không tìm thấy {name}. Kiểm tra lại thư mục giải nén.")


def split(labels, test_size=0.3):
    tr, te = train_test_split(labels["group"], test_size=test_size,
                              stratify=labels["y"], random_state=SEED)
    labels["split"] = "train"
    labels.loc[labels["group"].isin(set(te)), "split"] = "test"
    return labels


def report(name, labels):
    for s in ("train", "test"):
        d = labels[labels.split == s]
        print(f"  [{name}] {s}: {len(d)} mẫu, {int(d.y.sum())} bất thường "
              f"({d.y.mean():.2%})")
    n_test_abn = int(labels[labels.split == "test"].y.sum())
    if n_test_abn < 100:
        print(f"  !! [{name}] tập test chỉ có {n_test_abn} mẫu bất thường (< 100). "
              f"Hãy tăng số mẫu lấy (HDFS: --hdfs-blocks, BGL: --bgl-lines).")


def prepare_hdfs_sampled(n_blocks=15000):
    """Chọn ngẫu nhiên n_blocks block (giữ tỉ lệ bất thường tự nhiên) rồi lấy ĐỦ
    mọi dòng của các block đó bằng một lượt quét toàn bộ HDFS.log."""
    log, labf = find("HDFS.log"), find("anomaly_label.csv")
    print(f"HDFS: chọn ngẫu nhiên {n_blocks} block, quét {log}")
    lab = pd.read_csv(labf)
    lab["y"] = (lab["Label"] == "Anomaly").astype(int)
    lab = lab.rename(columns={"BlockId": "group"})[["group", "y"]]
    samp, _ = train_test_split(lab, train_size=n_blocks, stratify=lab["y"],
                               random_state=SEED)
    keep = set(samp["group"])

    lines, members = [], []
    with open(log, encoding="utf-8", errors="ignore") as f:
        for line in f:
            blks = set(BLK_RE.findall(line)) & keep   # 1 dòng có thể thuộc nhiều block
            if not blks:
                continue
            j = len(lines)                            # lid mới, liên tục từ 0
            line = line.strip()
            m = HDFS_RE.match(line)
            lines.append((j, m.group(1) if m else line))
            members += [(j, b) for b in blks]
    lines = pd.DataFrame(lines, columns=["lid", "content"])
    members = pd.DataFrame(members, columns=["lid", "group"])
    return lines, members, split(samp.reset_index(drop=True))


def prepare_bgl(n_lines, chunk):
    log = find("BGL.log")
    print(f"BGL: đọc {n_lines} dòng đầu từ {log}, đoạn {chunk} dòng")
    lines, members, alert = [], [], {}
    with open(log, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            p = line.rstrip("\n").split(" ", 9)    # 9 trường đầu + Content
            lines.append((i, p[9] if len(p) > 9 else ""))
            g = i // chunk
            members.append((i, g))
            alert[g] = alert.get(g, False) or (p[0] != "-")
    lines = pd.DataFrame(lines, columns=["lid", "content"])
    members = pd.DataFrame(members, columns=["lid", "group"])
    labels = pd.DataFrame({"group": list(alert), "y": [int(v) for v in alert.values()]})
    return lines, members, split(labels)


def save(ds, lines, members, labels):
    OUT.mkdir(parents=True, exist_ok=True)
    lines.to_csv(OUT / f"{ds}_lines.csv", index=False)
    members.to_csv(OUT / f"{ds}_members.csv", index=False)
    labels.to_csv(OUT / f"{ds}_labels.csv", index=False)
    print(f"  [{ds}] {len(lines)} dòng, {len(labels)} nhóm -> {OUT}")
    report(ds, labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdfs-blocks", type=int, default=15_000)
    ap.add_argument("--bgl-lines", type=int, default=500_000)
    ap.add_argument("--chunk", type=int, default=100)
    a = ap.parse_args()
    save("hdfs", *prepare_hdfs_sampled(a.hdfs_blocks))
    save("bgl", *prepare_bgl(a.bgl_lines, a.chunk))