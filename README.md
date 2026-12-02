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
