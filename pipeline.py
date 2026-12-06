# The popular "DEGs -> four ML selectors -> intersect -> core gene" pipeline, plus the checks it usually skips.
import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LassoCV
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC


def degs(X, y, fdr=0.05, min_lfc=1.0):
    t, p = stats.ttest_ind(X[y == 1], X[y == 0])
    lfc = X[y == 1].mean(0) - X[y == 0].mean(0)
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.flatnonzero((q < fdr) & (np.abs(lfc) >= min_lfc))


def select_features(X, y, feats, seed=0, top=20):
    """Four selectors as in many published pipelines: LASSO, SVM-RFE, boosting importance, Boruta-like."""
    Z = (X[:, feats] - X[:, feats].mean(0)) / (X[:, feats].std(0) + 1e-9)
    lasso = LassoCV(cv=5, random_state=seed, max_iter=5000).fit(Z, y)  # L1 on the 0/1 label (glmnet-like)
    s_lasso = set(feats[np.abs(lasso.coef_) > 0])
    rfe = RFE(LinearSVC(C=1.0, dual=False, max_iter=5000), n_features_to_select=top, step=0.2).fit(Z, y)
    s_svm = set(feats[rfe.support_])
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed).fit(Z, y)
    s_gb = set(feats[np.argsort(-gb.feature_importances_)[:top]])
    rng = np.random.default_rng(seed)
    shadow = np.column_stack([rng.permutation(c) for c in Z.T])  # Boruta idea: beat your shuffled twin
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(np.hstack([Z, shadow]), y)
    imp = rf.feature_importances_
    s_boruta = set(feats[imp[:len(feats)] > imp[len(feats):].max()])
    return {"LASSO": s_lasso, "SVM-RFE": s_svm, "boosting": s_gb, "Boruta-like": s_boruta}


def core_genes(selections):
    sets = list(selections.values())
    return set.intersection(*sets) if all(sets) else set()


def single_gene_auc(X, y):
    return np.array([max(roc_auc_score(y, x), 1 - roc_auc_score(y, x)) for x in X.T])


def c_index(risk, time, event):
    """Harrell's concordance: of comparable pairs, how often does higher risk die first? 0.5 = no information."""
    i, j = np.meshgrid(np.arange(len(time)), np.arange(len(time)), indexing="ij")
    comparable = (time[i] < time[j]) & event[i].astype(bool)
    conc = (risk[i] > risk[j]) & comparable
    ties = (risk[i] == risk[j]) & comparable
    return (conc.sum() + 0.5 * ties.sum()) / comparable.sum()
