import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pickle
import os
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                             balanced_accuracy_score, cohen_kappa_score, precision_recall_fscore_support,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- 1. الإعدادات ---

#DATA_TYPE = 'arabic_data'  
DATA_TYPE = 'turkish_data'  # أو 'turkish_data'
MODEL_PATH = f'Models/{DATA_TYPE}_model.h5'
HISTORY_PATH = f'Models/{DATA_TYPE}_history.pkl'
DATA_DIR = f'Data/{DATA_TYPE}/'
OUTPUT_DIR = f'Results/{DATA_TYPE}_Q1_Final_Report/'

if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# التأكد من وجود الملفات
for p in [MODEL_PATH, HISTORY_PATH, DATA_DIR]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing critical file or directory: {p}")

# --- 2. تحميل الموديل والبيانات ---
print(f"\n[1/5] Loading Model and Data: {DATA_TYPE}...")
model = load_model(MODEL_PATH)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

BATCH_SIZE = 128 
val_gen = datagen.flow_from_directory(
    DATA_DIR, target_size=(64, 64), batch_size=BATCH_SIZE, 
    subset='validation', shuffle=False
)

classes = list(val_gen.class_indices.keys())
y_true = val_gen.classes
# تحسين (2): تنظيف الترمينال
y_pred_probs = model.predict(val_gen, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# --- 3. النتائج الرقمية والتقارير ---
print("\n" + "="*85)
print(f"📊 Q1 FINAL ACADEMIC EVALUATION: {DATA_TYPE.upper()}")
print("="*85)

report_dict = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
df_report = pd.DataFrame(report_dict).transpose()

overall_acc = accuracy_score(y_true, y_pred)
balanced_acc = balanced_accuracy_score(y_true, y_pred)
kappa = cohen_kappa_score(y_true, y_pred)

# تحسين (1): إضافة Weighted F1 في الملخص
with open(f"{OUTPUT_DIR}metrics_summary.txt", "w", encoding="utf-8") as f:
    sum_text = (f"Evaluation for: {DATA_TYPE}\n"
                f"Accuracy: {overall_acc:.6f}\n"
                f"Balanced Acc: {balanced_acc:.6f}\n"
                f"Kappa: {kappa:.6f}\n"
                f"Macro F1: {df_report.loc['macro avg','f1-score']:.6f}\n"
                f"Weighted F1: {df_report.loc['weighted avg','f1-score']:.6f}\n")
    f.write(sum_text)
    print(sum_text)

df_report.to_csv(f"{OUTPUT_DIR}classification_report.csv")

# تحسين (3): تحليل الأخطاء وطباعة أفضل 10
cm = confusion_matrix(y_true, y_pred)
errors = sorted([(classes[i], classes[j], cm[i,j]) for i in range(len(classes)) for j in range(len(classes)) if i!=j and cm[i,j]>0], key=lambda x:x[2], reverse=True)

print("🔍 TOP CONFUSIONS:")
with open(f"{OUTPUT_DIR}top_confusions.txt", "w", encoding="utf-8") as f:
    for src, dst, count in errors[:50]:
        line = f"{src} -> {dst}: {int(count)}"
        f.write(line + "\n")
    for src, dst, count in errors[:10]:
        print(f"⚠️ {src} -> {dst}: {int(count)}")

# --- 4. الرسوم البيانية ---

# (1) Training Curves
with open(HISTORY_PATH, 'rb') as f: h = pickle.load(f)
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1); plt.plot(h['accuracy'], label='Train'); plt.plot(h['val_accuracy'], ls='--', label='Val')
plt.title('Accuracy Evolution'); plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(alpha=0.3)
plt.subplot(1, 2, 2); plt.plot(h['loss'], label='Train'); plt.plot(h['val_loss'], ls='--', label='Val')
plt.title('Loss Evolution'); plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}01_curves.png", dpi=300); plt.close()

# (2) Confusion Matrix (ALL NUMBERS )
plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}02_cm.png", dpi=300); plt.close()


# (3) ROC Analysis (Micro & Macro)
y_true_bin = label_binarize(y_true, classes=range(len(classes)))
fpr, tpr, roc_auc = {}, {}, {}
for i in range(len(classes)):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_probs.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(classes))]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(len(classes)): mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= len(classes)
fpr["macro"], tpr["macro"], roc_auc["macro"] = all_fpr, mean_tpr, auc(all_fpr, mean_tpr)

# حفظ ملف AUC Scores
with open(f"{OUTPUT_DIR}roc_auc_scores.csv", "w", encoding="utf-8") as f:
    f.write("class,auc\n")
    for i in range(len(classes)): f.write(f"{classes[i]},{roc_auc[i]:.6f}\n")
    f.write(f"micro,{roc_auc['micro']:.6f}\nmacro,{roc_auc['macro']:.6f}\n")

plt.figure(figsize=(8, 7))
plt.plot(fpr["micro"], tpr["micro"], label=f"Micro ROC (AUC={roc_auc['micro']:.4f})", lw=3)
plt.plot(fpr["macro"], tpr["macro"], label=f"Macro ROC (AUC={roc_auc['macro']:.4f})", lw=3, ls=':')
plt.plot([0,1], [0,1], 'k--')
# تحسين (5): العنوان والمحاور الأكاديمية
plt.title("ROC Curves (Micro & Macro Support)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(); plt.grid(alpha=0.2); plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}03_roc.png", dpi=300); plt.close()

# (4) Bar Chart
# تحسين (4): تفادي تعارض matplotlib
metrics_df = df_report.loc[classes, ["precision", "recall", "f1-score"]]
ax = metrics_df.plot(kind='bar', figsize=(18, 7), color=['#1f77b4', '#ff7f0e', '#2ca02c'])
ax.set_title('Class-wise Performance Metrics')
ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}04_bars.png", dpi=300); plt.close()

# (5) Confidence Histogram
plt.figure(figsize=(10, 6)); plt.hist(np.max(y_pred_probs, axis=1), bins=30, color='skyblue', edgecolor='black')
plt.title('Confidence Distribution Histogram'); plt.axvline(0.6, color='red', ls='--'); plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}05_conf.png", dpi=300); plt.close()

print(f"\n✅ COMPLETE: Q1 Scientific Bundle ready in {OUTPUT_DIR}")