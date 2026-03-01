# Plant Seedlings Classification

> Determine the species of a plant seedling from an image using CNN classification.

## About

| | |
|---|---|
| **Type** | Computer Vision |
| **Metric** | MeanF1-Score |
| **Kaggle** | [Plant Seedlings Classification](https://www.kaggle.com/competitions/plant-seedlings-classification) |
| **Live Demo** | [HuggingFace Space](https://huggingface.co/spaces/yusufbodur/KG_PlantSeedlings_CV) |

## Project Files

| File | Purpose |
|------|---------|
| `notebook.ipynb` | End-to-end ML pipeline |
| `streamlit_app.py` | Interactive demo app |
| `data/` | Dataset files *(not tracked by Git)* |
| `models/` | Saved model artifacts |
| `outputs/` | Submission CSV |

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add data** — Download from the [Kaggle competition page](https://www.kaggle.com/competitions/plant-seedlings-classification) and place files in `data/`.

**3. Run the notebook**
```bash
jupyter notebook notebook.ipynb
```

**4. Launch the demo app**
```bash
streamlit run streamlit_app.py
```
