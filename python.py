"""Part B (B2-B5): link prediction. Reads the graph exported by Part A (R)."""
import random
from pathlib import Path

import igraph as ig

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from xgboost import XGBClassifier

SEED = 42
FEATURES = ["common_neighbors", "jaccard", "adamic_adar", "preferential_attachment"]
BASE = Path(__file__).resolve().parent
OUT, FIG = BASE / "Outputs", BASE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
random.seed(SEED)  # used by igraph (Louvain)

# ---------- load the graph written by R ----------
edges = pd.read_csv(OUT / "edges.csv", dtype=str)
nodes = pd.read_csv(OUT / "nodes.csv", dtype=str)["node"].tolist()
positives = list(zip(edges["from"], edges["to"]))
existing = {frozenset(e) for e in positives}

# ---------- negative pairs: distinct nodes, not connected, no duplicates ----------
seen, negatives = set(), []
while len(negatives) < len(positives):
    i, j = rng.integers(len(nodes), size=2)
    u, v = nodes[i], nodes[j]
    key = frozenset((u, v))
    if i != j and key not in existing and key not in seen:
        seen.add(key)
        negatives.append((u, v))

# ---------- 80/20 split ----------
def split(pairs, label):
    df = pd.DataFrame(pairs, columns=["from", "to"]).assign(label=label)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    cut = int(0.8 * len(df))
    return df.iloc[:cut], df.iloc[cut:]

train_pos, test_pos = split(positives, 1)
train_neg, test_neg = split(negatives, 0)
train_data = pd.concat([train_pos, train_neg]).sample(frac=1, random_state=SEED)
test_data = pd.concat([test_pos, test_neg]).sample(frac=1, random_state=SEED)

# ---------- training graph: training positive edges only ----------
adj = {n: set() for n in nodes}
for u, v in zip(train_pos["from"], train_pos["to"]):
    adj[u].add(v)
    adj[v].add(u)

def pair_features(u, v, remove_edge=False):
    nu, nv = adj[u], adj[v]
    if remove_edge:  # hide the edge being predicted (prevents leakage)
        nu, nv = nu - {v}, nv - {u}
    common = nu & nv
    union = len(nu | nv)
    return (len(common),
            len(common) / union if union else 0.0,
            sum(1 / np.log(len(adj[w])) for w in common if len(adj[w]) > 1),
            len(nu) * len(nv))

def build(data, training):
    rows = [pair_features(u, v, training and y == 1)
            for u, v, y in zip(data["from"], data["to"], data["label"])]
    out = pd.DataFrame(rows, columns=FEATURES)
    out["label"] = data["label"].to_numpy()
    return out

train, test = build(train_data, True), build(test_data, False)
print(train.shape, test.shape)
print(train["label"].value_counts(), test["label"].value_counts(), sep="\n")
print(train.describe())

X_train, y_train = train[FEATURES], train["label"]
X_test, y_test = test[FEATURES], test["label"]

# ---------- Model 1: logistic regression (log-transform skewed counts) ----------
def prep(df):
    df = df.copy()
    for col in ["common_neighbors", "preferential_attachment"]:
        df[col] = np.log1p(df[col])
    return df

lr = smf.logit("label ~ " + " + ".join(FEATURES), data=prep(train)).fit(maxiter=200)
print(lr.summary())
print("Odds ratios:\n", np.exp(lr.params).round(3))
p_lr = lr.predict(prep(test)).to_numpy()

# ---------- Model 2: random forest ----------
rf = RandomForestClassifier(n_estimators=500, max_features="sqrt",
                            random_state=SEED, n_jobs=-1)
rf.fit(X_train, y_train)
p_rf = rf.predict_proba(X_test)[:, 1]

perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc",
                              n_repeats=5, random_state=SEED)
importance = pd.DataFrame({"feature": FEATURES,
                           "impurity": rf.feature_importances_,
                           "permutation_auc_drop": perm.importances_mean})
print(importance)
importance.plot.barh(x="feature", subplots=True, layout=(1, 2),
                     figsize=(12, 4), legend=False, sharex=False)
plt.tight_layout()
plt.savefig(FIG / "rf_importance.png", dpi=120)
plt.close()

# ---------- Model 3: XGBoost ----------
xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                    objective="binary:logistic", random_state=SEED)
xgb.fit(X_train, y_train)
p_xgb = xgb.predict_proba(X_test)[:, 1]

# ---------- compare on the test set ----------
probs = {"Logistic Regression": p_lr, "Random Forest": p_rf, "XGBoost": p_xgb}
results = []
for name, p in probs.items():
    pred = (p >= 0.5).astype(int)
    results.append({"model": name,
                    "AUC": roc_auc_score(y_test, p),
                    "accuracy": accuracy_score(y_test, pred),
                    "precision": precision_score(y_test, pred),
                    "recall": recall_score(y_test, pred),
                    "F1": f1_score(y_test, pred)})
results = pd.DataFrame(results)
print(results)
results.to_csv(OUT / "model_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 7))
for name, p in probs.items():
    RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
ax.set_title("ROC: link prediction")
fig.savefig(FIG / "roc_models.png", dpi=120)


# =====================================================================
# B4: fair before/after comparison (same model, same split, no leakage)
# Uses train_pos, train_neg and test_data from B2. The test set is unchanged.
# =====================================================================
# 80% training edges -> 75% feature graph + 25% labelled training positives
n_feat = int(0.75 * len(train_pos))
shuffled = train_pos.sample(frac=1, random_state=SEED)
feat_edges, lab_pos = shuffled.iloc[:n_feat], shuffled.iloc[n_feat:]
lab_neg = train_neg.sample(n=len(lab_pos), random_state=SEED)  # balanced
fair_train = pd.concat([lab_pos, lab_neg]).sample(frac=1, random_state=SEED)
fair_test = test_data

index = {name: i for i, name in enumerate(nodes)}
feat_graph = ig.Graph(n=len(nodes),
                      edges=[(index[u], index[v]) for u, v in zip(feat_edges["from"], feat_edges["to"])])

# ---------- leakage checks (all must pass) ----------
def keys(df):
    return {frozenset(p) for p in zip(df["from"], df["to"])}

graph_keys = keys(feat_edges)
assert feat_graph.ecount() == len(feat_edges), "graph must hold feature edges only"
assert not keys(fair_test[fair_test["label"] == 1]) & graph_keys, "test edge in graph"
assert not keys(fair_train[fair_train["label"] == 1]) & graph_keys, "train-label edge in graph"
assert not keys(fair_train) & keys(fair_test), "train and test pairs overlap"
print("Feature graph:", feat_graph.vcount(), "nodes,", feat_graph.ecount(), "edges")
print("Train pairs:", len(fair_train), " Test pairs:", len(fair_test))

y_tr, y_te = fair_train["label"].to_numpy(), fair_test["label"].to_numpy()

def evaluate(name, p):
    pred = (p >= 0.5).astype(int)
    return {"setup": name,
            "AUC": roc_auc_score(y_te, p),
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred, zero_division=0),
            "recall": recall_score(y_te, pred, zero_division=0),
            "F1": f1_score(y_te, pred, zero_division=0)}

# ---------- BEFORE SNA: the data has no node attributes, so use baselines ----------
p_major = np.full(len(y_te), fair_train["label"].mode()[0], dtype=float)
p_random = rng.random(len(y_te))

# ---------- AFTER SNA: features from the feature graph only ----------
print("Computing node features (betweenness takes a while)...")
pagerank = np.array(feat_graph.pagerank())
clustering = np.array(feat_graph.transitivity_local_undirected(mode="zero"))
closeness = np.nan_to_num(np.array(feat_graph.closeness(normalized=False)))  # isolated -> 0
betweenness = np.array(feat_graph.betweenness())
community = np.array(feat_graph.community_multilevel().membership)  # Louvain

neigh = [set(feat_graph.neighbors(i)) for i in range(feat_graph.vcount())]

def fair_features(pairs):
    rows = []
    for u, v in zip(pairs["from"], pairs["to"]):
        i, j = index[u], index[v]
        common = neigh[i] & neigh[j]
        union = len(neigh[i] | neigh[j])
        rows.append({
            "common_neighbors": len(common),
            "jaccard": len(common) / union if union else 0.0,
            "adamic_adar": sum(1 / np.log(len(neigh[w])) for w in common if len(neigh[w]) > 1),
            "preferential_attachment": len(neigh[i]) * len(neigh[j]),
            "pagerank_sum": pagerank[i] + pagerank[j],
            "clustering_mean": (clustering[i] + clustering[j]) / 2,
            "closeness_sum": closeness[i] + closeness[j],
            "betweenness_log": np.log1p(betweenness[i] + betweenness[j]),
            "same_community": float(community[i] == community[j]),
        })
    return pd.DataFrame(rows)

Xtr, Xte = fair_features(fair_train), fair_features(fair_test)
assert not Xtr.isna().any().any() and not Xte.isna().any().any()
all_cols = list(Xtr.columns)

Xtr.assign(label=y_tr).to_csv(OUT / "b4_train_features.csv", index=False)
Xte.assign(label=y_te).to_csv(OUT / "b4_test_features.csv", index=False)

def fit_eval(label, cols):
    model = RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                   random_state=SEED, n_jobs=-1)
    model.fit(Xtr[cols], y_tr)
    p = model.predict_proba(Xte[cols])[:, 1]
    return evaluate(label, p), model, p

res_pair, rf_pair, p_pair = fit_eval("AFTER: pair features (4)", FEATURES)
res_all, rf_all, p_all = fit_eval("AFTER: pair + node + community (9)", all_cols)

b4 = pd.DataFrame([evaluate("BEFORE: majority class", p_major),
                   evaluate("BEFORE: random", p_random),
                   res_pair, res_all]).round(4)
print(b4.to_string(index=False))
b4.to_csv(OUT / "b4_comparison.csv", index=False)

perm = permutation_importance(rf_all, Xte, y_te, scoring="roc_auc",
                              n_repeats=5, random_state=SEED)
print(pd.DataFrame({"feature": all_cols,
                    "impurity": rf_all.feature_importances_,
                    "permutation_auc_drop": perm.importances_mean})
      .sort_values("permutation_auc_drop", ascending=False).to_string(index=False))

# =====================================================================
# B5: evaluation
# =====================================================================
# 1. confusion matrix (final model, 0.5 threshold)
cm = confusion_matrix(y_te, (p_all >= 0.5).astype(int), labels=[0, 1])
print(cm)
disp = ConfusionMatrixDisplay(cm, display_labels=["No edge", "Edge"])
disp.plot(cmap="Greens", values_format="d")
disp.ax_.set_title("Confusion matrix (all 9 features)")
disp.figure_.savefig(FIG / "b5_confusion_matrix.png", dpi=120)
plt.close(disp.figure_)

# 2. before vs after improvement
metrics = ["AUC", "accuracy", "precision", "recall", "F1"]
before = b4.set_index("setup").loc["BEFORE: random", metrics].astype(float)
after = b4.set_index("setup").loc["AFTER: pair + node + community (9)", metrics].astype(float)
improve = pd.DataFrame({"metric": metrics, "before": before.values,
                        "after": after.values,
                        "improvement": (after - before).round(4).values})
print(improve.to_string(index=False))
improve.to_csv(OUT / "b5_improvement.csv", index=False)

# 3. ROC curves, before vs after
fig, ax = plt.subplots(figsize=(8, 6.5))
for name, p, color in [("Before: random", p_random, "grey"),
                       ("After: 4 pair features", p_pair, "steelblue"),
                       ("After: all 9 features", p_all, "darkgreen")]:
    RocCurveDisplay.from_predictions(y_te, p, name=name, ax=ax)
    ax.lines[-1].set_color(color)
ax.legend(loc="lower right")
ax.set_title("ROC: before vs after SNA")
fig.savefig(FIG / "b5_roc_before_after.png", dpi=120)
plt.close(fig)

# 4. AUC bar chart
fig, ax = plt.subplots(figsize=(8, 5.5))
bars = ax.bar(["Majority", "Random", "Pair (4)", "All (9)"], b4["AUC"],
              color=["grey", "grey", "steelblue", "darkgreen"])
ax.bar_label(bars, fmt="%.3f")
ax.set_ylim(0, 1.1)
ax.set_ylabel("ROC-AUC")
ax.set_title("ROC-AUC: before vs after SNA")
fig.savefig(FIG / "b5_auc_barplot.png", dpi=120)
plt.close(fig)