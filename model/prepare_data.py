"""Prepare the IAM Handwriting Database (text lines) for training.

Two input formats are supported (the script picks whichever it finds):

1. Hugging Face copy (data/raw/iam-hf/), parquet files with columns `image` and `text`:
       train.parquet       6482 lines
       validation.parquet   976 lines
       test.parquet        2915 lines
   These counts are the "Aachen" (RWTH) split of IAM lines, the writer-independent
   split most recent handwriting-recognition papers report on.

2. Official IAM download (data/raw/iam/), not unpacked:
       lines.tgz, ascii.tgz (lines.txt), largeWriterIndependentTextLineRecognitionTask.zip
   Split: train = trainset.txt, val = validationset1+2, test = testset.txt.
   Lines IAM marks as 'err' (bad segmentation) are dropped from training only.

Output:
    data/processed/iam/images/<split>/<line_id>.png   grayscale, fixed height
    data/processed/iam/{train,val,test}.tsv           line_id <TAB> image path <TAB> text
    data/processed/iam/charset.txt                    characters seen in the training set
    data/processed/iam/stats.json                     counts and lengths per split

Usage (from the project folder):
    py model/prepare_data.py                 # auto-detect the input
    py model/prepare_data.py --source hf --height 32
"""

import argparse
import io
import json
import tarfile
import zipfile
from pathlib import Path

from PIL import Image

HF_FILES = {"train": "train.parquet", "val": "validation.parquet", "test": "test.parquet"}
OFFICIAL_SPLIT_FILES = {
    "train": ["trainset.txt"],
    "val": ["validationset1.txt", "validationset2.txt"],
    "test": ["testset.txt"],
}
OFFICIAL_ARCHIVES = {
    "lines": "lines.tgz",
    "ascii": "ascii.tgz",
    "split": "largeWriterIndependentTextLineRecognitionTask.zip",
}
DEFAULT_RAW = {"hf": Path("data/raw/iam-hf"), "official": Path("data/raw/iam")}


# ---------- Hugging Face parquet ----------

def read_hf(raw: Path):
    """Yield (split, line_id, PIL image, text) from the parquet files."""
    import pyarrow.parquet as pq

    for split, filename in HF_FILES.items():
        path = raw / filename
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        table = pq.read_table(path, columns=["image", "text"])
        print(f"[read] {filename}: {table.num_rows} lines")
        # The parquet copy has no IAM line ids, so number the lines within each split.
        k = 0
        for batch in table.to_batches(max_chunksize=500):
            for row in batch.to_pylist():
                image = Image.open(io.BytesIO(row["image"]["bytes"]))
                yield split, f"{split}-{k:05d}", image, row["text"], "ok"
                k += 1


# ---------- Official IAM archives ----------

def extract(raw: Path, work: Path) -> None:
    """Unpack the three archives into work/<name>/ (skipped if already done)."""
    for name, filename in OFFICIAL_ARCHIVES.items():
        archive = raw / filename
        target = work / name
        if (target / ".done").exists():
            print(f"[extract] {filename}: already unpacked")
            continue
        if not archive.exists():
            raise SystemExit(f"Missing {archive}. Download it from the IAM website first.")
        print(f"[extract] {filename} -> {target}")
        target.mkdir(parents=True, exist_ok=True)
        if filename.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(target)
        else:
            with tarfile.open(archive) as t:
                t.extractall(target, filter="data")
        (target / ".done").touch()


def find_one(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise SystemExit(f"Could not find {filename} under {root}")
    return matches[0]


def read_transcriptions(lines_txt: Path) -> dict:
    """Parse IAM lines.txt.

    Each non-comment line looks like:
        a01-000u-00 ok 154 19 408 746 1661 89 A|MOVE|to|stop|Mr.|Gaitskell|from
    id, segmentation status (ok/err), gray level, #components, x y w h, text ('|' = space).
    """
    records = {}
    for raw_line in lines_txt.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.startswith("#"):
            continue
        parts = raw_line.split(" ")
        records[parts[0]] = {"status": parts[1], "text": " ".join(parts[8:]).replace("|", " ")}
    return records


def read_official(raw: Path, skipped: dict):
    """Yield (split, line_id, PIL image, text, status) from the official archives."""
    work = raw / "extracted"
    extract(raw, work)
    records = read_transcriptions(find_one(work / "ascii", "lines.txt"))
    split_of = {}
    for split, files in OFFICIAL_SPLIT_FILES.items():
        for filename in files:
            for line_id in find_one(work / "split", filename).read_text().split():
                split_of[line_id] = split
    images = {p.stem: p for p in (work / "lines").rglob("*.png")}
    print(f"[read] {len(records)} transcriptions, {len(images)} images, {len(split_of)} ids in the official split")
    for line_id, rec in sorted(records.items()):
        split = split_of.get(line_id)
        if split is None:
            skipped["not_in_split"] += 1
        elif line_id not in images:
            skipped["missing_image"] += 1
        else:
            yield split, line_id, Image.open(images[line_id]), rec["text"], rec["status"]


# ---------- Shared ----------

def preprocess(img: Image.Image, dst: Path, height: int) -> int:
    """Grayscale + resize to a fixed height, keeping the aspect ratio. Returns new width."""
    img = img.convert("L")
    width = max(1, round(img.width * height / img.height))
    img = img.resize((width, height), Image.Resampling.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
    return width


def detect_source() -> str:
    if (DEFAULT_RAW["hf"] / "train.parquet").exists():
        return "hf"
    if (DEFAULT_RAW["official"] / "lines.tgz").exists():
        return "official"
    raise SystemExit("No IAM data found in data/raw/iam-hf/ (parquet) or data/raw/iam/ (official archives).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["hf", "official"], help="input format (default: auto-detect)")
    parser.add_argument("--raw", type=Path, help="input folder (default depends on --source)")
    parser.add_argument("--out", type=Path, default=Path("data/processed/iam"))
    parser.add_argument("--height", type=int, default=64, help="image height in pixels (default 64)")
    parser.add_argument("--keep-err", action="store_true",
                        help="official source only: keep lines marked 'err' in the training set")
    args = parser.parse_args()

    source = args.source or detect_source()
    raw = args.raw or DEFAULT_RAW[source]
    print(f"[source] {source}: {raw}")

    skipped = {"not_in_split": 0, "missing_image": 0, "err_in_train": 0, "empty_text": 0}
    lines = read_hf(raw) if source == "hf" else read_official(raw, skipped)

    rows = {s: [] for s in HF_FILES}
    for split, line_id, img, text, status in lines:
        text = text.strip()
        if not text:
            skipped["empty_text"] += 1
            continue
        # Drop possibly mis-segmented lines from training only, so val/test match the benchmark.
        if split == "train" and status == "err" and not args.keep_err:
            skipped["err_in_train"] += 1
            continue
        rel = Path("images") / split / f"{line_id}.png"
        width = preprocess(img, args.out / rel, args.height)
        rows[split].append((line_id, rel.as_posix(), text, width))

    args.out.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        with open(args.out / f"{split}.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("id\tpath\ttext\n")
            for line_id, rel, text, _ in items:
                f.write(f"{line_id}\t{rel}\t{text}\n")

    charset = sorted({c for _, _, text, _ in rows["train"] for c in text})
    (args.out / "charset.txt").write_text("".join(charset), encoding="utf-8")

    stats = {"source": source, "height": args.height, "skipped": skipped, "num_chars": len(charset), "splits": {}}
    for split, items in rows.items():
        lengths = [len(t) for _, _, t, _ in items]
        widths = [w for *_, w in items]
        unseen = sorted({c for _, _, t, _ in items for c in t} - set(charset))
        stats["splits"][split] = {
            "lines": len(items),
            "avg_chars": round(sum(lengths) / len(lengths), 1) if items else 0,
            "max_chars": max(lengths, default=0),
            "avg_width": round(sum(widths) / len(widths)) if items else 0,
            "max_width": max(widths, default=0),
            "chars_not_in_train": "".join(unseen),
        }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[done] skipped: {skipped}")
    for split, s in stats["splits"].items():
        print(f"[done] {split:5s}: {s['lines']} lines, avg {s['avg_chars']} chars, avg width {s['avg_width']} px")
    print(f"[done] {len(charset)} characters in charset -> {args.out}")


if __name__ == "__main__":
    main()
