import torch
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import numpy as np

def top1_acc(logits, y):
    preds = logits.argmax(dim=1).cpu().numpy()
    return float(accuracy_score(y.cpu().numpy(), preds))

def multiclass_auroc(logits, y):
    y_true = y.cpu().numpy()
    probs = logits.softmax(dim=1).detach().cpu().numpy()
    try:
        return float(roc_auc_score(y_true, probs, multi_class="ovo"))
    except Exception:
        return float("nan")

def confmat(logits, y):
    preds = logits.argmax(dim=1).cpu().numpy()
    return confusion_matrix(y.cpu().numpy(), preds)
