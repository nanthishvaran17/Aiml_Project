# ==========================================
# ADVANCED ML MODEL COMPARISON PROJECT
# ==========================================

print("🚀 Advanced ML Project Started")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, classification_report,
                             mean_squared_error, r2_score, confusion_matrix)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------
# Load Dataset
# ------------------------------------------
try:
    df = pd.read_csv("data.csv")
    print("\n✅ Dataset Loaded Successfully")
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print("\nFirst 5 rows:")
    print(df.head())
except FileNotFoundError:
    print("⚠️  'data.csv' not found. Generating sample dataset for demo...")

    # --- Sample Dataset (Iris-style classification) ---
    np.random.seed(42)
    n = 150
    df = pd.DataFrame({
        "feature_1": np.random.normal(5.0, 1.5, n),
        "feature_2": np.random.normal(3.0, 0.8, n),
        "feature_3": np.random.normal(4.0, 1.2, n),
        "feature_4": np.random.normal(1.5, 0.6, n),
        "target":    np.random.choice([0, 1, 2], size=n)
    })
    df.to_csv("data.csv", index=False)
    print("✅ Sample dataset created and loaded.")
    print(df.head())

except Exception as e:
    print("❌ Unexpected Error:", e)
    raise SystemExit(1)

# ------------------------------------------
# Dataset Info
# ------------------------------------------
print("\n📋 Dataset Information:")
print(df.info())

print("\n📊 Basic Statistics:")
print(df.describe())

# ------------------------------------------
# Check & Handle Missing Values
# ------------------------------------------
print("\n🔍 Missing Values per Column:")
missing = df.isnull().sum()
print(missing)

if missing.sum() > 0:
    print(f"\n⚠️  Total missing values: {missing.sum()} — filling with column means...")
    df = df.fillna(df.mean(numeric_only=True))
    print("✅ Missing values handled.")
else:
    print("✅ No missing values found.")

# ------------------------------------------
# Encode Categorical Target (if needed)
# ------------------------------------------
target_col = df.columns[-1]
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

if y.dtype == object:
    print(f"\n🔄 Encoding categorical target '{target_col}'...")
    le = LabelEncoder()
    y = le.fit_transform(y)
    print(f"   Classes: {list(le.classes_)}")
else:
    y = y.values

X = X.select_dtypes(include=[np.number])   # keep numeric features only

# ------------------------------------------
# Feature Scaling
# ------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------
# Train / Test Split
# ------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
    if len(np.unique(y)) > 1 else None
)
print(f"\n📂 Data Split — Train: {len(X_train)} | Test: {len(X_test)}")

# ------------------------------------------
# Determine Task Type
# ------------------------------------------
unique_vals = np.unique(y)
is_classification = (len(unique_vals) <= 20 and
                     not np.issubdtype(y.dtype, np.floating))

print(f"\n🎯 Task Type: {'Classification' if is_classification else 'Regression'}")

# ------------------------------------------
# Results Storage
# ------------------------------------------
results       = {}   # model_name -> score
report_data   = {}   # model_name -> full report dict

# ==========================================
# MODELS
# ==========================================

if is_classification:

    # ----------------------------------------
    # 1. Logistic Regression
    # ----------------------------------------
    print("\n" + "="*45)
    print("  1. LOGISTIC REGRESSION")
    print("="*45)

    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train, y_train)
    y_pred_log = log_reg.predict(X_test)

    acc_log = accuracy_score(y_test, y_pred_log)
    cv_log  = cross_val_score(log_reg, X_scaled, y, cv=5).mean()

    print(f"  Accuracy       : {acc_log:.4f}")
    print(f"  CV Mean Score  : {cv_log:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_log))

    results["Logistic Regression"] = acc_log
    report_data["Logistic Regression"] = {
        "Accuracy": acc_log, "CV Score": cv_log
    }

    # ----------------------------------------
    # 2. Decision Tree
    # ----------------------------------------
    print("="*45)
    print("  2. DECISION TREE CLASSIFIER")
    print("="*45)

    dt = DecisionTreeClassifier(random_state=42, max_depth=5)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)

    acc_dt = accuracy_score(y_test, y_pred_dt)
    cv_dt  = cross_val_score(dt, X_scaled, y, cv=5).mean()

    print(f"  Accuracy       : {acc_dt:.4f}")
    print(f"  CV Mean Score  : {cv_dt:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_dt))

    results["Decision Tree"] = acc_dt
    report_data["Decision Tree"] = {
        "Accuracy": acc_dt, "CV Score": cv_dt
    }

    # ----------------------------------------
    # 3. Random Forest
    # ----------------------------------------
    print("="*45)
    print("  3. RANDOM FOREST CLASSIFIER")
    print("="*45)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    acc_rf = accuracy_score(y_test, y_pred_rf)
    cv_rf  = cross_val_score(rf, X_scaled, y, cv=5).mean()

    print(f"  Accuracy       : {acc_rf:.4f}")
    print(f"  CV Mean Score  : {cv_rf:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf))

    results["Random Forest"] = acc_rf
    report_data["Random Forest"] = {
        "Accuracy": acc_rf, "CV Score": cv_rf
    }

    # ----------------------------------------
    # 4. Linear Regression (Regression baseline)
    # ----------------------------------------
    print("="*45)
    print("  4. LINEAR REGRESSION (Regression Baseline)")
    print("="*45)

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    mse_lr = mean_squared_error(y_test, y_pred_lr)
    r2_lr  = r2_score(y_test, y_pred_lr)

    print(f"  MSE            : {mse_lr:.4f}")
    print(f"  R² Score       : {r2_lr:.4f}")

    results["Linear Regression (R²)"] = max(r2_lr, 0)   # clip negatives for chart
    report_data["Linear Regression (R²)"] = {
        "MSE": mse_lr, "R² Score": r2_lr
    }

else:
    # Regression-only path
    print("\n===== Linear Regression =====")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    mse = mean_squared_error(y_test, y_pred_lr)
    r2  = r2_score(y_test, y_pred_lr)
    print(f"MSE: {mse:.4f}  |  R²: {r2:.4f}")
    results["Linear Regression"] = r2

# ------------------------------------------
# Comparison Table
# ------------------------------------------
print("\n" + "="*50)
print("📊  MODEL COMPARISON SUMMARY")
print("="*50)
print(f"{'Model':<30} {'Score':>10}")
print("-"*50)
best_model = max(results, key=results.get)
for model, score in results.items():
    tag = " ← BEST" if model == best_model else ""
    print(f"{model:<30} {score:>10.4f}{tag}")
print("="*50)

# ------------------------------------------
# Visualizations
# ------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("ML Model Comparison", fontsize=16, fontweight="bold")

# --- Bar Chart: Model Scores ---
ax1 = axes[0]
models_list = list(results.keys())
scores_list = list(results.values())
colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

bars = ax1.bar(models_list, scores_list, color=colors[:len(models_list)],
               edgecolor="black", linewidth=0.7)
ax1.set_title("Model Scores", fontsize=13, fontweight="bold")
ax1.set_xlabel("Models")
ax1.set_ylabel("Score / Accuracy")
ax1.set_ylim(0, 1.15)
ax1.tick_params(axis="x", rotation=15)

for bar, score in zip(bars, scores_list):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.02,
             f"{score:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

# Highlight best model
best_idx = scores_list.index(max(scores_list))
bars[best_idx].set_edgecolor("gold")
bars[best_idx].set_linewidth(3)

# --- Confusion Matrix for Best Classifier ---
ax2 = axes[1]
if is_classification:
    best_preds = {
        "Logistic Regression": y_pred_log,
        "Decision Tree":       y_pred_dt,
        "Random Forest":       y_pred_rf,
    }
    best_key = max(
        {k: v for k, v in results.items() if k in best_preds},
        key=lambda k: results[k]
    )
    cm = confusion_matrix(y_test, best_preds[best_key])
    im = ax2.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax2.set_title(f"Confusion Matrix\n({best_key})", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    plt.colorbar(im, ax=ax2)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black",
                     fontsize=12, fontweight="bold")
else:
    ax2.scatter(y_test, y_pred_lr, alpha=0.6, color="#4C72B0")
    ax2.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], "r--", lw=2)
    ax2.set_title("Actual vs Predicted (Linear Reg)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Actual")
    ax2.set_ylabel("Predicted")

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📈 Graph saved as 'model_comparison.png'")

# ------------------------------------------
# Feature Importance (Random Forest)
# ------------------------------------------
if is_classification and hasattr(rf, "feature_importances_"):
    feature_names = X.columns.tolist()
    importances   = rf.feature_importances_
    indices       = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(importances)),
            importances[indices],
            color="#55A868", edgecolor="black")
    plt.title("Feature Importances — Random Forest", fontsize=13, fontweight="bold")
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.xticks(range(len(importances)),
               [feature_names[i] for i in indices],
               rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("📈 Feature importance graph saved as 'feature_importance.png'")

print("\n✅ Project Completed Successfully!")
print(f"🏆 Best Model: {best_model}  |  Score: {results[best_model]:.4f}")