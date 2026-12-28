import sys
import pandas as pd
from metrics import norm

# Cach chay: python src/compare_templates.py <file_A> <file_B>   (file trong thu muc results)
# Vi du:    python src/compare_templates.py hdfs_drain.csv hdfs_full_llm.csv
a = pd.read_csv('results/' + sys.argv[1], keep_default_na=False)    # lid, template
b = pd.read_csv('results/' + sys.argv[2], keep_default_na=False)
d = a.merge(b, on='lid', suffixes=('_a', '_b'))

na = {t: norm(t) for t in d['template_a'].unique()}
nb = {t: norm(t) for t in d['template_b'].unique()}
d['same'] = d['template_a'].map(na) == d['template_b'].map(nb)

print('So template khac nhau: A=%d, B=%d' % (d['template_a'].nunique(), d['template_b'].nunique()))
print('Ti le dong co template trung nhau (sau khi chuan hoa): %.2f%%' % (d['same'].mean() * 100))

pd.set_option('display.max_colwidth', 75)
pd.set_option('display.width', 250)
diff = (d[~d['same']].groupby(['template_a', 'template_b']).size()
        .sort_values(ascending=False).reset_index(name='so_dong'))
print()
print('Cac cap template khac nhau nhieu nhat (A = %s, B = %s):' % (sys.argv[1], sys.argv[2]))
print(diff.head(15).to_string())

cb = d['template_b'].value_counts()
print()
print('Template cua B xuat hien it nhat (de phat hien template bi tach vun):')
print(cb.tail(10).to_string())