import sys
import pandas as pd

for f in sys.argv[1:]:
    d = pd.read_csv(f, keep_default_na=False)
    d['loai_tay'] = ''      # để trống: bạn tự điền bằng tay
    d['ghi_chu'] = ''
    out = f.replace('.csv', '_tay.csv')
    d.to_csv(out, index=False, encoding='utf-8-sig')
    print('Da tao', out, '-', len(d), 'dong')