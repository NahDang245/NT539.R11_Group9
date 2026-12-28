"""Ve TAT CA bieu do cho slide cuoi ky tu cac file ket qua trong results/ (PNG -> results/charts_slide/).

Chay (tu thu muc goc cua repo, da bat .venv):
    pip install matplotlib
    python src/make_charts.py

Moi bieu do doc file ket qua co san; thieu file thi bo qua bieu do do va in ro file thieu.
Ten file anh bat dau bang so slide (s09_..., s10_...) de biet chen vao slide nao.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from metrics import norm

R = 'results'
OUT = os.path.join(R, 'charts_slide')
DS = ['hdfs', 'bgl']
DS_NAME = {'hdfs': 'HDFS', 'bgl': 'BGL', 'bgl_time': 'BGL (chia theo thời gian)'}

# He thong -> (ten hien thi, mau). Mau co dinh cho moi bieu do de nguoi xem nhin mau la nhan ra.
SYS = {
    'drain': ('Drain chuẩn', '#8c8c8c'),
    'extra': ('Drain + đổi số', '#4d5a66'),
    'l3s': ('Llama 3.2 3B', '#f58518'),
    'q7': ('Qwen 2.5 7B', '#4c78a8'),
    'g3': ('Gemma 3 4B', '#b279a2'),
}
LLMS = ['l3s', 'q7', 'g3']
ORDER = ['drain', 'extra'] + LLMS
PROMPTS = [('zero', 'Zero-shot\n(không ví dụ)'), ('cache', 'Few-shot\n(có ví dụ)'), ('rules', 'Few-shot\n+ quy tắc')]

# Thoi gian Drain tren 10.000 dong (giay): doc tu results/drain_time.csv neu co, khong thi dung so nay.
DRAIN_SEC = {'hdfs': 0.08, 'bgl': 0.04}

# Phan loai TAY 30 cap loi BGL cua moi mo hinh (1 nhan moi cap): qua rieng / nhan sai bien / khac / qua chung.
# Sua so neu nhom phan loai lai.
TAXONOMY_KEYS = ['Quá riêng\n(giữ nguyên phần đổi được)', 'Nhận sai\nphần thay đổi', 'Khác\n(cắt cụt, vỡ cấu trúc)', 'Quá chung']
TAXONOMY = {'l3s': [13, 10, 5, 2], 'q7': [19, 2, 8, 1], 'g3': [25, 1, 4, 0]}

SCALE = 0.75     # < 1: thu nho khung hinh -> chu to hon tuong doi khi chen vao slide


def FS(w, h):
    return (w * SCALE, h * SCALE)


plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25,
                     'axes.axisbelow': True})


# ---------------------------------------------------------------- tien ich
def fmt(v, d=3):
    return (('%.' + str(d) + 'f') % v).replace('.', ',')


def thousands(v):
    return '{:,}'.format(int(round(v))).replace(',', '.')


def comma_axis(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v).replace('.', ',')))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  da luu', path)


def legend_bottom(fig, ax, ncol):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=ncol, frameon=False, bbox_to_anchor=(0.5, -0.06))


def load_json(p):
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def parse_metrics(path):
    """PA, GA tu file csv (cot gt, pred) - cung cach tinh voi metrics.py."""
    d = pd.read_csv(path, keep_default_na=False)
    g, p = d['gt'].map(norm), d['pred'].map(norm)
    pa = float((g == p).mean())
    sizes = p.value_counts()
    ok = 0
    for _, grp in pd.DataFrame({'g': g, 'p': p}).groupby('g'):
        u = grp['p'].unique()
        if len(u) == 1 and sizes[u[0]] == len(grp):
            ok += len(grp)
    return pa, ok / len(d)


def drain_pa_ga(ds, key):
    p = os.path.join(R, ds + ('_2k_drain_extra.csv' if key == 'extra' else '_2k_drain.csv'))
    if not os.path.exists(p):
        print('  thieu', p)
        return None
    pa, ga = parse_metrics(p)
    return dict(PA=(pa, 0.0), GA=(ga, 0.0), n=1)


def llm_pa_ga(ds, tag):
    """PA/GA cua LLM: trung binh +- do lech chuan cua cac lan chay xao tron (run1..3); thieu thi lay lan chay goc."""
    runs = [s for s in (load_json('%s/%s_2k_%s_run%d_stats.json' % (R, ds, tag, i)) for i in (1, 2, 3)) if s]
    if len(runs) >= 2:
        out = {k: (float(np.mean([s[k] for s in runs])), float(np.std([s[k] for s in runs], ddof=1))) for k in ('PA', 'GA')}
        out['n'] = len(runs)
        return out
    s = load_json('%s/%s_2k_%s_cache_stats.json' % (R, ds, tag))
    if s:
        return dict(PA=(s['PA'], 0.0), GA=(s['GA'], 0.0), n=1)
    print('  thieu ket qua 2k cua', ds, tag)
    return None


def system_scores(ds):
    res = {}
    for k in ORDER:
        v = drain_pa_ga(ds, k) if k in ('drain', 'extra') else llm_pa_ga(ds, k)
        if v:
            res[k] = v
    return res


# ---------------------------------------------------------------- slide 9
def chart_s09_parsing():
    """Slide 9 - Giai doan 1: PA va GA cua 5 he thong tren HDFS va BGL."""
    fig, axes = plt.subplots(1, 2, figsize=FS(13, 5.2), sharey=True)
    ok = False
    for ax, ds in zip(axes, DS):
        res = system_scores(ds)
        if not res:
            continue
        ok = True
        keys = [k for k in ORDER if k in res]
        x, w = np.arange(len(keys)), 0.38
        for j, (m, lab, hatch) in enumerate([('PA', 'PA (đúng theo từng dòng)', None), ('GA', 'GA (gom đúng nhóm)', '//')]):
            ys = [res[k][m][0] for k in keys]
            es = [res[k][m][1] for k in keys]
            bars = ax.bar(x + (j - 0.5) * w, ys, w, yerr=es, capsize=3, label=lab, hatch=hatch,
                          color=[SYS[k][1] for k in keys], edgecolor='white')
            for b, y, e in zip(bars, ys, es):
                ax.text(b.get_x() + b.get_width() / 2, y + e + 0.015, fmt(y, 2), ha='center', fontsize=9.5)
        ax.axhline(0.8, color='k', ls='--', lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SYS[k][0].replace(' ', '\n', 1) for k in keys], fontsize=10.5)
        ax.set_ylim(0, 1.15)
        ax.set_title('%s (bộ 2.000 dòng)' % DS_NAME[ds])
        comma_axis(ax)
    if not ok:
        plt.close(fig)
        return
    axes[0].set_ylabel('Tỉ lệ đúng')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor='#bbbbbb', label='Cột đặc: PA (đúng theo từng dòng)'),
                        Patch(facecolor='#bbbbbb', hatch='//', edgecolor='white', label='Cột sọc: GA (gom đúng nhóm)'),
                        plt.Line2D([], [], color='k', ls='--', label='Ngưỡng 0,8 của đề cương')],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle('Ai chuẩn hóa log đúng hơn? (LLM: trung bình 3 lần chạy, thanh nhỏ là độ lệch chuẩn)', y=1.0, fontsize=13)
    fig.tight_layout()
    save(fig, 's09_chuan_hoa_pa_ga.png')


# ---------------------------------------------------------------- slide 10
def chart_s10_stability():
    """Slide 10 - do on dinh: PA cua tung lan chay (xao tron thu tu dong) cho moi LLM."""
    fig, axes = plt.subplots(1, 2, figsize=FS(12, 4.8), sharey=False)
    ok = False
    for ax, ds in zip(axes, DS):
        for i, tag in enumerate(LLMS):
            runs = [load_json('%s/%s_2k_%s_run%d_stats.json' % (R, ds, tag, r)) for r in (1, 2, 3)]
            runs = [s for s in runs if s]
            if not runs:
                print('  thieu cac lan chay xao tron cua', ds, tag)
                continue
            ok = True
            ys = [s['PA'] for s in runs]
            ax.scatter([i] * len(ys), ys, color='k', s=30, zorder=3)
            ax.bar(i, np.mean(ys), 0.55, color=SYS[tag][1], yerr=np.std(ys, ddof=1) if len(ys) > 1 else None, capsize=5)
            ax.text(i, max(ys) + 0.012, '%s ± %s' % (fmt(np.mean(ys), 3), fmt(np.std(ys, ddof=1) if len(ys) > 1 else 0, 3)),
                    ha='center', fontsize=10)
        for k in ('drain', 'extra'):
            v = drain_pa_ga(ds, k)
            if v:
                ax.axhline(v['PA'][0], ls='--', color=SYS[k][1], lw=1.2, label=SYS[k][0])
        ax.set_xticks(range(len(LLMS)))
        ax.set_xticklabels([SYS[t][0] for t in LLMS])
        ax.set_ylim(0.6, 1.08)
        ax.set_title('%s: PA qua 3 lần chạy' % DS_NAME[ds])
        comma_axis(ax)
        ax.legend(loc='upper left', fontsize=9.5, frameon=False)
    if not ok:
        plt.close(fig)
        return
    axes[0].set_ylabel('PA')
    fig.suptitle('Chạy lại 3 lần (xáo trộn thứ tự dòng) có ổn định không? Chấm đen = từng lần chạy', fontsize=13)
    fig.tight_layout()
    save(fig, 's10_on_dinh_3_lan.png')


# ---------------------------------------------------------------- slide 11
def prompt_score(ds, tag, key, metric):
    s = load_json('%s/%s_2k_%s_stats.json' % (R, ds, ('%s_cache' % tag) if key == 'cache' else '%s_%s' % (tag, key)))
    return None if not s else s[metric]


def chart_s11_prompt():
    """Slide 11 - Giai doan 2: PA (va GA) cua 3 LLM x 3 kieu prompt tren BGL, dang heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=FS(12.5, 4.4))
    ok = False
    for ax, metric in zip(axes, ('PA', 'GA')):
        M = np.full((len(LLMS), len(PROMPTS)), np.nan)
        for i, tag in enumerate(LLMS):
            for j, (key, _) in enumerate(PROMPTS):
                v = prompt_score('bgl', tag, key, metric)
                if v is not None:
                    M[i, j] = v
        if np.isnan(M).all():
            continue
        ok = True
        im = ax.imshow(M, cmap='Blues', vmin=0.6, vmax=1.0, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isnan(M[i, j]):
                    ax.text(j, i, 'thiếu', ha='center', va='center', color='gray')
                else:
                    best = M[i, j] == np.nanmax(M[i])
                    ax.text(j, i, fmt(M[i, j], 3), ha='center', va='center', fontsize=14,
                            fontweight='bold' if best else 'normal', color='white' if M[i, j] > 0.85 else '#1a1a1a')
        ax.set_xticks(range(len(PROMPTS)))
        ax.set_xticklabels([p[1] for p in PROMPTS], fontsize=10.5)
        ax.set_yticks(range(len(LLMS)))
        ax.set_yticklabels([SYS[t][0] for t in LLMS])
        ax.set_title('BGL – %s' % ('PA (đúng từng dòng)' if metric == 'PA' else 'GA (gom đúng nhóm)'))
        ax.grid(False)
    if not ok:
        plt.close(fig)
        return
    fig.suptitle('Cách hỏi LLM có quan trọng không? (chữ đậm = prompt tốt nhất của mỗi mô hình)', fontsize=13)
    fig.tight_layout()
    save(fig, 's11_prompt_heatmap_bgl.png')


# ---------------------------------------------------------------- slide 12 + 13
def detect_table():
    p = os.path.join(R, 'detect_log.csv')
    if not os.path.exists(p):
        print('  thieu', p)
        return None
    d = pd.read_csv(p, header=None, names=['ds', 'file', 'P', 'R', 'F1', 'AUC', 'AP', 'n_tpl'])
    d = d.drop_duplicates(['ds', 'file'], keep='last')

    def method(f):
        for t in LLMS:
            if '_full_%s_run' % t in f:
                return t
        if f.endswith('_drain_extra.csv'):
            return 'extra'
        if f.endswith('_drain.csv'):
            return 'drain'
        return None
    d['m'] = d['file'].map(method)
    return d[d['m'].notna()]


def f1_stats(d, ds, m):
    v = d.loc[(d['ds'] == ds) & (d['m'] == m), 'F1'].values
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else None


def chart_s12_detection(d):
    """Slide 12 - Giai doan 3a: F1 phat hien bat thuong (chia ngau nhien) cua 5 he thong."""
    fig, axes = plt.subplots(1, 2, figsize=FS(12.5, 4.8))
    ok = False
    for ax, ds in zip(axes, DS):
        keys = [k for k in ORDER if f1_stats(d, ds, k)]
        if not keys:
            continue
        ok = True
        for i, k in enumerate(keys):
            m, s = f1_stats(d, ds, k)
            ax.bar(i, m, 0.6, color=SYS[k][1], yerr=s or None, capsize=4)
            ax.text(i, m + s + (0.0006 if ds == 'bgl' else 0.012), fmt(m, 4 if ds == 'bgl' else 3), ha='center', fontsize=10)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([SYS[k][0].replace(' ', '\n', 1) for k in keys], fontsize=10)
        if ds == 'bgl':
            ax.set_ylim(0.99, 1.002)
            ax.set_title('BGL – F1 (trục dọc CẮT, bắt đầu từ 0,99)')
        else:
            ax.set_ylim(0, 1.1)
            ax.set_title('HDFS – F1')
        comma_axis(ax)
    if not ok:
        plt.close(fig)
        return
    axes[0].set_ylabel('F1')
    fig.suptitle('Ai phát hiện bất thường tốt hơn? (chia ngẫu nhiên: F1 gần như bằng nhau)', fontsize=13)
    fig.tight_layout()
    save(fig, 's12_phat_hien_f1_ngau_nhien.png')


def chart_s13_time_split(d, unseen, anomalous):
    """Slide 13 - Giai doan 3b: F1 ngau nhien so voi chia theo thoi gian + ti le template chua tung thay."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=FS(12.5, 4.8), gridspec_kw={'width_ratios': [1.5, 1]})
    keys = [k for k in ORDER if f1_stats(d, 'bgl', k) and f1_stats(d, 'bgl_time', k)]
    if not keys:
        plt.close(fig)
        print('  thieu F1 BGL ngau nhien / theo thoi gian')
        return
    x, w = np.arange(len(keys)), 0.38
    for j, (ds, lab, col) in enumerate([('bgl', 'Chia ngẫu nhiên', '#54a24f'), ('bgl_time', 'Chia theo thời gian', '#e45756')]):
        ys = [f1_stats(d, ds, k)[0] for k in keys]
        bars = a1.bar(x + (j - 0.5) * w, ys, w, label=lab, color=col)
        for b, y in zip(bars, ys):
            a1.text(b.get_x() + b.get_width() / 2, y + 0.012, fmt(y, 2), ha='center', fontsize=10)
    a1.set_xticks(x)
    a1.set_xticklabels([SYS[k][0].replace(' ', '\n', 1) for k in keys], fontsize=10)
    a1.set_ylim(0, 1.3)
    a1.set_ylabel('F1 trên BGL')
    a1.set_title('F1 tụt từ ~1,00 xuống 0,51')
    a1.legend(frameon=False, loc='upper center', ncol=2)
    comma_axis(a1)
    # ben phai: trong 782 doan bat thuong, bao nhieu doan chua template la
    rest = anomalous - unseen
    a2.barh([0], [unseen], color='#e45756', label='Chứa template chưa từng thấy: %d' % unseen)
    a2.barh([0], [rest], left=[unseen], color='#bbbbbb', label='Còn lại: %d' % rest)
    a2.text(unseen / 2, 0, '%d/%d\n(%s%%)' % (unseen, anomalous, fmt(100 * unseen / anomalous, 0)), ha='center', va='center',
            color='white', fontsize=15, fontweight='bold')
    a2.set_yticks([])
    a2.set_xlim(0, anomalous)
    a2.set_title('Đoạn bất thường ở tập kiểm tra')
    a2.set_xlabel('Số đoạn log bất thường (tổng %d)' % anomalous)
    a2.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.28), fontsize=10)
    a2.grid(False)
    fig.suptitle('Chia BGL theo thời gian: mọi hệ thống chỉ còn F1 ≈ 0,51', fontsize=13)
    fig.tight_layout()
    save(fig, 's13_chia_theo_thoi_gian.png')


# ---------------------------------------------------------------- slide 14
def chart_s14_cost(n):
    """Slide 14 - Giai doan 4: chi phi co cache / khong cache (Llama) + thoi gian cua cac he thong."""
    data = {}
    for ds in DS:
        c = load_json('%s/%s_full_l3s_cache%d_stats.json' % (R, ds, n))
        nc, clean = None, False
        for suf in ('_clean', ''):
            s = load_json('%s/%s_full_l3s_nocache%d%s_stats.json' % (R, ds, n, suf))
            if s:
                nc, clean = s, suf == '_clean'
                break
        if c and nc:
            data[ds] = (c, nc, clean)
        else:
            print('  thieu file chi phi (cache/khong cache) cua', ds)
    if data:
        panels = [('Số lần gọi LLM', lambda s: s['calls']), ('Số token (vào + ra)', lambda s: s['pt'] + s['ct']),
                  ('Thời gian chạy (giây)', lambda s: s['sec'])]
        fig, axes = plt.subplots(1, 3, figsize=FS(14, 4.8))
        for ax, (title, f) in zip(axes, panels):
            top = max(max(f(c), f(nc)) for c, nc, _ in data.values()) * 4
            for i, ds in enumerate(data):
                c, nc, clean = data[ds]
                vc, vn = f(c), f(nc)
                ax.bar(i - 0.2, vc, 0.38, color='#f58518', label='Có cache' if i == 0 else None)
                ax.bar(i + 0.2, vn, 0.38, color='#e45756', label='Không cache' if i == 0 else None)
                for xx, v in ((i - 0.2, vc), (i + 0.2, vn)):
                    ax.text(xx, v * 1.15, fmt(v, 1) if ('giây' in title and v < 100) else thousands(v), ha='center', fontsize=9.5)
                note = 'giảm %s%%' % fmt(100 * (1 - vc / vn), 2)
                if 'giây' in title and not clean:
                    note += ' *'
                ax.text(i, top, note, ha='center', fontsize=10.5, fontweight='bold')
            ax.set_yscale('log')
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels([DS_NAME[d] for d in data])
            ax.set_title(title)
            ax.set_ylim(top=ax.get_ylim()[1] * 6)
        legend_bottom(fig, axes[0], 2)
        fig.suptitle('Chi phí của Llama 3.2 3B trên %s dòng đầu (trục dọc thang logarit)' % thousands(n), y=1.02, fontsize=13)
        if any(not v[2] for v in data.values()):
            fig.text(0.5, -0.12, '* thời gian không cache được cộng từ từng lần gọi LLM (chạy ngắt quãng)', ha='center', fontsize=9)
        fig.tight_layout()
        save(fig, 's14_chi_phi_cache.png')

    # thoi gian chay (co cache) cua tung he thong tren n dong
    dsec = {}
    p = os.path.join(R, 'drain_time.csv')
    if os.path.exists(p):
        t = pd.read_csv(p)
        for ds in DS:
            r = t[(t['bo'] == ds) & (t['bien_the'] == 'mac dinh')]
            if len(r):
                dsec[ds] = float(r['sec'].iloc[0])
    for ds in DS:
        dsec.setdefault(ds, DRAIN_SEC[ds])
    fig, ax = plt.subplots(figsize=FS(9.5, 4.8))
    x, w, any_bar = np.arange(len(DS)), 0.18, False
    for j, k in enumerate(['drain'] + LLMS):
        ys = []
        for ds in DS:
            if k == 'drain':
                ys.append(dsec[ds])
            else:
                s = load_json('%s/%s_full_%s_cache%d_stats.json' % (R, ds, k, n))
                ys.append(s['sec'] if s else np.nan)
        if np.isnan(ys).all():
            print('  thieu file thoi gian cua', k)
            continue
        any_bar = True
        bars = ax.bar(x + (j - 1.5) * w, ys, w, color=SYS[k][1], label=SYS[k][0])
        for b, y in zip(bars, ys):
            if not np.isnan(y):
                ax.text(b.get_x() + b.get_width() / 2, y * 1.15, fmt(y, 2 if y < 1 else 1), ha='center', fontsize=9)
    if any_bar:
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([DS_NAME[d] for d in DS])
        ax.set_ylabel('Giây (thang logarit)')
        ax.set_title('Thời gian xử lý %s dòng đầu khi có cache' % thousands(n))
        ax.set_ylim(top=ax.get_ylim()[1] * 3)
        ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        save(fig, 's14b_thoi_gian_cac_he_thong.png')
    else:
        plt.close(fig)


# ---------------------------------------------------------------- slide 15
def chart_s15_errors():
    """Slide 15 - LLM hay sai o dau: phan loai tay 30 cap loi BGL cua 3 mo hinh."""
    fig, ax = plt.subplots(figsize=FS(11, 4.8))
    x, w = np.arange(len(TAXONOMY_KEYS)), 0.26
    for j, tag in enumerate(LLMS):
        ys = TAXONOMY[tag]
        bars = ax.bar(x + (j - 1) * w, ys, w, color=SYS[tag][1], label=SYS[tag][0])
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.4, '%d' % y, ha='center', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(TAXONOMY_KEYS, fontsize=10.5)
    ax.set_ylabel('Số cặp lỗi (trên 30)')
    ax.set_ylim(0, max(max(v) for v in TAXONOMY.values()) + 4)
    ax.set_title('LLM hay sai ở đâu? (30 cặp lỗi BGL mỗi mô hình, phân loại tay)')
    ax.legend(frameon=False, ncol=3, loc='upper right')
    fig.tight_layout()
    save(fig, 's15_phan_loai_loi.png')


SLIDE_MAP = [
    ('s09_chuan_hoa_pa_ga.png', 'Slide 9  - Giai đoạn 1: Ai chuẩn hóa log đúng hơn?'),
    ('s10_on_dinh_3_lan.png', 'Slide 10 - Chạy lại 3 lần có ổn định không?'),
    ('s11_prompt_heatmap_bgl.png', 'Slide 11 - Giai đoạn 2: Cách hỏi LLM có quan trọng không?'),
    ('s12_phat_hien_f1_ngau_nhien.png', 'Slide 12 - Giai đoạn 3a: phát hiện bất thường (chia ngẫu nhiên)'),
    ('s13_chia_theo_thoi_gian.png', 'Slide 13 - Giai đoạn 3b: chia theo thời gian, F1 còn 0,51'),
    ('s14_chi_phi_cache.png', 'Slide 14 - Giai đoạn 4: LLM tốn bao nhiêu thời gian? (cache / không cache)'),
    ('s14b_thoi_gian_cac_he_thong.png', 'Slide 14 - (tùy chọn) thời gian Drain, Llama, Qwen, Gemma'),
    ('s15_phan_loai_loi.png', 'Slide 15 - LLM hay sai ở đâu?'),
]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10000, help='so dong dung cho bieu do chi phi (mac dinh 10000)')
    ap.add_argument('--unseen', type=int, default=516, help='so doan bat thuong chua template chua tung thay (slide 13)')
    ap.add_argument('--anomalous', type=int, default=782, help='tong so doan bat thuong o tap kiem tra chia theo thoi gian')
    ap.add_argument('--out', default=OUT, help='thu muc luu anh')
    a = ap.parse_args()
    OUT = a.out
    det = detect_table()
    jobs = [('slide 9: chuan hoa', chart_s09_parsing), ('slide 10: on dinh', chart_s10_stability),
            ('slide 11: prompt', chart_s11_prompt), ('slide 15: phan loai loi', chart_s15_errors),
            ('slide 14: chi phi', lambda: chart_s14_cost(a.n))]
    if det is not None:
        jobs += [('slide 12: F1 ngau nhien', lambda: chart_s12_detection(det)),
                 ('slide 13: chia theo thoi gian', lambda: chart_s13_time_split(det, a.unseen, a.anomalous))]
    for name, fn in jobs:
        print('Ve bieu do', name)
        try:
            fn()
        except Exception as e:                      # mot bieu do loi khong lam dung cac bieu do con lai
            print('  BO QUA vi loi: %s: %s' % (type(e).__name__, e))
    print('\nXong. Anh nam trong', OUT)
    print('Chen anh vao slide:')
    for f, desc in SLIDE_MAP:
        print('  %-36s %s%s' % (f, desc, '' if os.path.exists(os.path.join(OUT, f)) else '   <-- CHUA CO (thieu file ket qua)'))