#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_curve, auc, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import SubsetRandomSampler
from sklearn.metrics import roc_curve


# In[ ]:


def metrics_performance(target_true, target_pred, target_pred_prob):

    #define TP, TN, FP and FN from confusion matrix
    TN, FP, FN, TP = confusion_matrix(target_true, target_pred).ravel()

    #compute P and N
    P = TP + FN
    N = TN + FP

    #define TPR, TNR, FPR and FNR
    #TPR and FNR
    if P == 0:
      TPR = np.nan
      FNR = np.nan
    else:
      TPR = TP/P
      FNR = FN/P

    #TNR and FPR
    if N == 0:
      TNR = np.nan
      FPR = np.nan
    else:
      TNR = TN/N
      FPR = FP/N

    #define accuracy, balanced accuracy
    accuracy = (TP + TN) / (P + N)
    balanced_accuracy = (TPR + TNR) / 2


    #define precision, recall, f1score and error rate
    #precision
    if (TP + FP) == 0:
      precision = np.nan
    else:
      precision = TP / (TP + FP)

    #recall
    if (TP + FN) == 0:
      recall = np.nan
    else:
      recall = TP / (TP + FN)

    #f1score
    if (precision + recall) == 0:
      f1score = np.nan
    else:
      f1score = 2 * (precision * recall) / (precision + recall)

    #error rate
    error_rate = (FP + FN) / (P + N)


    #define ROC, AUC, BS and BSS using libraries
    #ROC and AUC
    FPR_roc, TPR_roc, thresholds_roc = roc_curve(target_true, target_pred_prob)
    AUC = auc(FPR_roc, TPR_roc)

    #BS
    BS = brier_score_loss(target_true, target_pred_prob)

    #BSS
    baseline_probs = [np.mean(target_true)] * len(target_true)
    BSS_score = brier_score_loss(target_true, baseline_probs)
    if BSS_score == 0:
      BSS = np.nan
    else:
      BSS = BS / BSS_score
    
    #define TSS and HSS
    #TSS
    TSS = TPR - FPR

    #HSS
    num_hss = 2 * ((TP * TN) - (FP * FN))
    den_hss = ((TP + FN) * (FN + TN)) + ((TP + FP) * (FP + TN))
    if den_hss == 0:
      HSS = np.nan
    else:
      HSS = num_hss / den_hss

    metrics = {
        'TP': TP,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'P': P,
        'N': N,
        'TPR': TPR,
        'TNR': TNR,
        'FPR': FPR,
        'FNR': FNR,
        'accuracy': accuracy,
        'balanced_accuracy': balanced_accuracy,
        'precision': precision,
        'recall': recall,
        'f1score': f1score,
        'error_rate': error_rate,
        'AUC': AUC,
        'BS': BS,
        'BSS': BSS,
        'TSS': TSS,
        'HSS': HSS
    }

    return metrics

