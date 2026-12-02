# TextLens — AI Text Recognition

Website template for an AI/ML project on **text recognition (OCR)**: detecting and reading
printed and handwritten text in images.

## Website

Static site, no build step. Open `index.html` in a browser, or serve it locally:

```bash
python3 -m http.server 8000
# then open http://localhost:8000
```

Sections: hero · about · ML pipeline · live demo · dataset · results · team.

The **live demo** runs [Tesseract.js](https://github.com/naptha/tesseract.js) in the browser as a
baseline. To plug in your own model, replace `recognize()` in `assets/js/main.js` with a call to
your inference API (an example is in the comments).

## Project structure

```
.
├── index.html          # website
├── assets/
│   ├── css/style.css
│   └── js/main.js      # nav + OCR demo
├── model/              # training / inference code (TODO)
├── notebooks/          # experiments (TODO)
└── data/               # datasets (git-ignored)
```

## Data (IAM Handwriting Database)

Datasets are not stored in git (`data/` is ignored), so each person downloads them once.

1. Get the IAM text lines in **one** of these formats:
   - **What we use:** the Hugging Face copy [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line).
     Download these 3 files (about 265 MB) into `data/raw/iam-hf/`:
     [train.parquet](https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/train.parquet),
     [validation.parquet](https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/validation.parquet),
     [test.parquet](https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/test.parquet).
     These are 6,482 / 976 / 2,915 lines, the writer-independent "Aachen" split used by most
     recent papers.
   - Or the official download: register on the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database)
     site and put `lines.tgz`, `ascii.tgz` and `largeWriterIndependentTextLineRecognitionTask.zip`
     (not unpacked) in `data/raw/iam/`.
2. Install packages and prepare the data (Windows: use `py` instead of `python3`):

   ```bash
   py -m pip install -r requirements.txt
   py model/prepare_data.py
   ```

   This finds whichever format you have, resizes line images to 64 px height and writes
   `data/processed/iam/{train,val,test}.tsv`, `charset.txt` and `stats.json` (takes about a minute).
3. Load batches for training with `model/dataset.py` (`Charset`, `make_loader`), and look at the
   data in `notebooks/01_data_exploration.ipynb`. Use `make_loader(..., augment=True)` for the
   training set only: `model/augment.py` then adds small random changes (rotation, width,
   stroke thickness, blur) to each image.

Citation: U.-V. Marti and H. Bunke, *The IAM-database: an English sentence database for offline
handwriting recognition*, IJDAR 5, 39–46, 2002.

## Working on it

The site runs on localhost only for now (not deployed).

```bash
git clone https://github.com/KvantaGeorg/ai-ml-project.git
cd ai-ml-project
python3 -m http.server 8000   # open http://localhost:8000
```

Edit, then push:

```bash
git pull
git add -A
git commit -m "Describe your change"
git push
```

## Team

- [@KvantaGeorg](https://github.com/KvantaGeorg)
- [@Bohdan-Shablii](https://github.com/Bohdan-Shablii)
- [@Maksym7M](https://github.com/Maksym7M)
