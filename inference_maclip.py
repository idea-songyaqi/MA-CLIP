import os
import torch
from tqdm import tqdm
import json
from plcc_srcc_cal import correlation_evaluation

# ── Dataset paths ── fill these in before running ──────────────────────────
AGIQA_1K_PATH = "./datasets/AGIQA-1k/"   # e.g. "/data/AGIQA-1K/file/"
AGIQA_3K_PATH = "./datasets/AGIQA-3k/"   # e.g. "/data/AGIQA-3K/"
# ───────────────────────────────────────────────────────────────────────────

JSON_PREFIX = "./jsons/"

DATASET_CONFIG = {
    "AGIQA-1k": {
        "image_path": AGIQA_1K_PATH,
        "json": JSON_PREFIX + "AGIQA-1k.json",
    },
    "AGIQA-3k": {
        "image_path": AGIQA_3K_PATH,
        "json": JSON_PREFIX + "AGIQA-3k.json",
    },
}


def evaluate(scorer, dataset_name, image_path, json_path):
    with open(json_path) as f:
        all_data = json.load(f)

    gts = [float(d["gt_score"]) for d in all_data]
    prs = []

    with torch.set_grad_enabled(False):
        for d in tqdm(all_data, desc=dataset_name):
            img_file = os.path.join(image_path, d["img_path"])
            score = scorer(img_file, dataset_name)
            prs.append(score.squeeze().cpu().numpy())

    plcc, srcc, rmse = correlation_evaluation(prs, gts, is_plot=False, plot_path="")
    print(f"[{dataset_name}]  SRCC: {srcc:.4f}  PLCC: {plcc:.4f}  RMSE: {rmse:.4f}")
    return plcc, srcc, rmse


if __name__ == '__main__':
    from Maclip.model import MaclipEnsemble

    print("Loading ensemble models (RN50 + ViT-B/32 + ViT-L/14)...")
    scorer = MaclipEnsemble()

    for dataset_name, cfg in DATASET_CONFIG.items():
        evaluate(scorer, dataset_name, cfg["image_path"], cfg["json"])
