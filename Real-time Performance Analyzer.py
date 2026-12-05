import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

#DATA_TYPE = 'arabic_data' 
DATA_TYPE = 'turkish_data'# أو 'turkish_data'
log_path = f"Results/{DATA_TYPE}_Q1_Final_Report/realtime_log_{DATA_TYPE}.csv"
out_dir = f"Results/{DATA_TYPE}_Q1_Final_Report/"
df = pd.read_csv(log_path)

# التعديل (4): عتبات تلقائية للمحلل
if DATA_TYPE == "arabic_data":
    THRESH, MARGIN_THRESH = 0.72, 0.12
else:
    THRESH, MARGIN_THRESH = 0.75, 0.15

avg_fps = df['fps'].mean()
search_ratio = (df['label'] == 'Searching...').mean() * 100
active_df = df[df['label'] != 'Searching...']

# تحليل التداخل
confusion = active_df.groupby(['top1', 'top2']).size().reset_index(name='count').sort_values('count', ascending=False)
confusion.to_csv(f"{out_dir}realtime_confusions_summary.csv", index=False)

plt.figure(figsize=(15, 6))

# الرسم 1: القرار (Confidence vs Margin)
plt.subplot(1, 2, 1)
plt.scatter(active_df['conf'], active_df['margin'], alpha=0.4, c='blue', label='Accepted Frames')
plt.axhline(MARGIN_THRESH, color='red', linestyle='--', label=f'Margin Thresh ({MARGIN_THRESH})')
plt.axvline(THRESH, color='green', linestyle='--', label=f'Conf Thresh ({THRESH})')
plt.title(f'Decision Space ({DATA_TYPE.upper()})')
plt.xlabel('Confidence'); plt.ylabel('Margin'); plt.legend()

# الرسم 2: أهم التداخلات
plt.subplot(1, 2, 2)
top_5_conf = confusion.head(5)
sns.barplot(data=top_5_conf, x='count', y='top1', hue='top2')
plt.title('Top 5 Real-time Competitors')

plt.tight_layout()
plt.savefig(f"{out_dir}07_realtime_analytics_final.png", dpi=300)
plt.show()

print(f"Analysis Complete. Average FPS: {avg_fps:.2f}")