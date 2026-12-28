import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, roc_auc_score, average_precision_score

# Cach chay: python src/detect.py <hdfs|bgl> <ten_file_template_trong_results> [time]
# Vi du:    python src/detect.py bgl bgl_drain.csv time   (chia theo thoi gian: 70% dau train, 30% sau test)
if len(sys.argv) not in (3, 4):
    sys.exit('Cach dung: python src/detect.py <hdfs|bgl> <file_template.csv> [time]')
ds, tpl_file = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) == 4 else 'random'
if mode not in ('random', 'time'):
    sys.exit('Tham so thu 3 chi nhan: time')

lines = pd.read_csv('results/' + tpl_file, keep_default_na=False)       # lid, template
mem = pd.read_csv('data/processed/' + ds + '_members.csv')                # lid, group
lab = pd.read_csv('data/processed/' + ds + '_labels.csv').set_index('group')  # y, split

if mode == 'time':
    order = sorted(lab.index)                       # group da theo thu tu thoi gian (BGL: i // 100)
    cut = int(len(order) * 0.7)
    lab['split'] = 'test'
    lab.loc[order[:cut], 'split'] = 'train'

# Moi nhom (block / doan 100 dong) -> so lan xuat hien cua tung template
df = mem.merge(lines, on='lid')
X = pd.crosstab(df['group'], df['template']).reindex(lab.index, fill_value=0)

tr = lab.index[lab['split'] == 'train']
te = lab.index[lab['split'] == 'test']
# Tu vung chi lay tu tap train; template chi co o test thi bo qua
vocab = X.loc[tr].columns[X.loc[tr].sum() > 0]
X = np.log1p(X[vocab])

clf = LogisticRegression(class_weight='balanced', max_iter=2000)
clf.fit(X.loc[tr], lab.loc[tr, 'y'])
pred = clf.predict(X.loc[te])
y_te = lab.loc[te, 'y']

prob = clf.predict_proba(X.loc[te])[:, 1]          # xac suat bat thuong, khong phu thuoc nguong 0.5
auc = roc_auc_score(y_te, prob)
ap = average_precision_score(y_te, prob)
p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average='binary', zero_division=0)
print(ds, tpl_file, '(chia ' + mode + ')')
print('Train: %d mau (%d bat thuong); Test: %d mau (%d bat thuong)' % (
    len(tr), lab.loc[tr, 'y'].sum(), len(te), y_te.sum()))
print('So template (tu vung train):', len(vocab))
print('Precision=%.4f Recall=%.4f F1=%.4f' % (p, r, f1))
print('ROC-AUC=%.4f  PR-AUC(AP)=%.4f  (khong phu thuoc nguong)' % (auc, ap))
print('Ma tran nham lan [[TN FP] [FN TP]]:')
print(confusion_matrix(y_te, pred))

os.makedirs('results', exist_ok=True)

# Dau ra (b) cua proposal: ket luan binh thuong/bat thuong cho tung nhom (block / doan 100 dong) o tap test
tag = tpl_file.replace('.csv', '') + ('_time' if mode == 'time' else '')
pd.DataFrame({'group': te, 'y_true': y_te.values, 'y_pred': pred, 'prob': prob}).to_csv(
    'results/pred_%s_%s.csv' % (ds, tag), index=False)

log_ds = ds if mode == 'random' else ds + '_time'   # tach rieng de summarize.py khong lan ket qua
with open('results/detect_log.csv', 'a') as out:
    out.write('%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%d' % (log_ds, tpl_file, p, r, f1, auc, ap, len(vocab)) + chr(10))