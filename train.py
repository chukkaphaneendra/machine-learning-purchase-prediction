"""Purchase-intention prediction on the UCI Online Shoppers dataset."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


# 1. Load and clean
df = pd.read_csv(ROOT / "data" / "online_shoppers_intention.csv")
df = df.dropna().drop_duplicates()
df[["Weekend", "Revenue"]] = df[["Weekend", "Revenue"]].astype(int)

# 2. Exploratory plots
sns.barplot(data=df, x="VisitorType", y="Revenue", errorbar=None)
plt.ylabel("Conversion rate")
save("conversion_by_visitor.png")

# 3. Encode categorical columns
for col in ["Month", "VisitorType"]:
    df[col] = LabelEncoder().fit_transform(df[col])

plt.figure(figsize=(11, 9))
sns.heatmap(df.corr(), cmap="coolwarm", center=0)
save("correlation_heatmap.png")

# 4. Split first, then balance only the training data
X, y = df.drop(columns="Revenue"), df["Revenue"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
X_bal, y_bal = SMOTE(sampling_strategy=0.5, random_state=SEED).fit_resample(X_train, y_train)
X_bal, y_bal = RandomUnderSampler(random_state=SEED).fit_resample(X_bal, y_bal)

# 5. Cost-sensitive decision tree
model = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED)
model.fit(X_bal, y_bal)
pred = model.predict(X_test)

# 6. Evaluate
lines = [f"Rows after cleaning: {len(df)}"]
for name, fn in [("Accuracy", accuracy_score), ("Precision", precision_score),
                 ("Recall", recall_score), ("F1", f1_score)]:
    lines.append(f"{name}: {fn(y_test, pred):.3f}")
lines.append(f"Accuracy if always predicting 'no purchase': {1 - y_test.mean():.3f}")
report = "\n".join(lines)
print(report)
(OUT / "metrics.txt").write_text(report + "\n")

ConfusionMatrixDisplay.from_predictions(y_test, pred)
save("confusion_matrix.png")

pd.Series(model.feature_importances_, index=X.columns).nlargest(8).sort_values().plot.barh()
save("feature_importance.png")

plt.figure(figsize=(24, 10))
plot_tree(model, feature_names=list(X.columns), class_names=["No", "Yes"], filled=True, fontsize=7)
save("decision_tree.png")
