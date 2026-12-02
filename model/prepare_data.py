"""Prepare the IAM Handwriting Database (text lines) for training.

Input  (downloaded from the official IAM site, not unpacked):
    data/raw/iam/lines.tgz                                         line images
    data/raw/iam/ascii.tgz                                         contains lines.txt (transcriptions)
    data/raw/iam/largeWriterIndependentTextLineRecognitionTask.zip official split

Output:
    data/processed/iam/images/<split>/<line_id>.png   grayscale, fixed height
    data/processed/iam/{train,val,test}.tsv           line_id <TAB> image path <TAB> text
    data/processed/iam/charset.txt                    characters seen in the training set
    data/processed/iam/stats.json                     counts and lengths per split

Split (IAM "Large Writer Independent Text Line Recognition Task"):
    train = trainset.txt
    val   = validationset1.txt + validationset2.txt
    test  = testset.txt
Every writer appears in only one split.

Usage (from the project folder):
    py model/prepare_data.py
    py model/prepare_data.py --height 32
"""

import argparse
import json
import tarfile
import zipfile
from pathlib import Path

from PIL import Image

SPLIT_FILES = {
    "train": ["trainset.txt"],
    "val": ["validationset1.txt", "validationset2.txt"],
    "test": ["testset.txt"],
}
ARCHIVES = {
    "lines": "lines.tgz",
    "ascii": "ascii.tgz",
    "split": "largeWriterIndependentTextLineRecognitionTask.zip",
}


def extract(raw: Path, work: Path) -> None:
    """Unpack the three archives into work/<name>/ (skipped if already done)."""
    for name, filename in ARCHIVES.items():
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
        line_id, status = parts[0], parts[1]
        text = " ".join(parts[8:]).replace("|", " ")
        records[line_id] = {"status": status, "text": text}
    return records


def read_split(split_root: Path) -> dict:
    split_of = {}
    for split, files in SPLIT_FILES.items():
        for filename in files:
            for line_id in find_one(split_root, filename).read_text().split():
                split_of[line_id] = split
    return split_of


def preprocess(src: Path, dst: Path, height: int) -> int:
    """Grayscale + resize to a fixed height, keeping the aspect ratio. Returns new width."""
    img = Image.open(src).convert("L")
    width = max(1, round(img.width * height / img.height))
    img = img.resize((width, height), Image.Resampling.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
    return width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/iam"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/iam"))
    parser.add_argument("--height", type=int, default=64, help="image height in pixels (default 64)")
    parser.add_argument("--keep-err", action="store_true",
                        help="keep lines IAM marks as badly segmented in the training set")
    args = parser.parse_args()

    work = args.raw / "extracted"
    extract(args.raw, work)

    records = read_transcriptions(find_one(work / "ascii", "lines.txt"))
    split_of = read_split(work / "split")
    images = {p.stem: p for p in (work / "lines").rglob("*.png")}
    print(f"[read] {len(records)} transcriptions, {len(images)} images, {len(split_of)} ids in the official split")

    rows = {s: [] for s in SPLIT_FILES}
    skipped = {"not_in_split": 0, "missing_image": 0, "err_in_train": 0}
    for line_id, rec in sorted(records.items()):
        split = split_of.get(line_id)
        if split is None:
            skipped["not_in_split"] += 1
            continue
        if line_id not in images:
            skipped["missing_image"] += 1
            continue
        # 'err' = IAM's automatic segmentation may be wrong. Drop from training only,
        # so val/test stay identical to the official benchmark.
        if split == "train" and rec["status"] == "err" and not args.keep_err:
            skipped["err_in_train"] += 1
            continue
        rel = Path("images") / split / f"{line_id}.png"
        width = preprocess(images[line_id], args.out / rel, args.height)
        rows[split].append((line_id, rel.as_posix(), rec["text"], width))

    args.out.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        with open(args.out / f"{split}.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("id\tpath\ttext\n")
            for line_id, rel, text, _ in items:
                f.write(f"{line_id}\t{rel}\t{text}\n")

    charset = sorted({c for _, _, text, _ in rows["train"] for c in text})
    (args.out / "charset.txt").write_text("".join(charset), encoding="utf-8")

    stats = {"height": args.height, "skipped": skipped, "num_chars": len(charset), "splits": {}}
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
