"""Tao trang demo xem ket qua phan tich log -> results/demo.html
Chay (tu thu muc goc NT539):  python src/make_demo.py
Sau do mo results/demo.html bang trinh duyet. Khong can server, khong goi LLM:
trang chi doc ket qua co san trong results/ va data/processed/."""
import json
import os
import random

import pandas as pd

R, D = 'results/', 'data/processed/'
SEED = 1
N_GROUPS = {'hdfs': 60, 'bgl': 40}      # so nhom dua vao demo moi (bo, cach chia); chinh neu muon nhieu/it hon

# (ten hien thi, file template trong results/). File pred_* tuong ung do detect.py tao ra.
METHODS = {
    'hdfs': [('Drain', 'hdfs_drain.csv'),
             ('Llama3.2:3b', 'hdfs_full_l3s_run1.csv'),
             ('Qwen2.5-7B', 'hdfs_full_q7_run1.csv'),
             ('Gemma3:4b', 'hdfs_full_g3_run1.csv')],
    'bgl': [('Drain', 'bgl_drain.csv'),
            ('Drain che số/hex', 'bgl_drain_extra.csv'),
            ('Llama3.2:3b', 'bgl_full_l3s_run1.csv'),
            ('Qwen2.5-7B', 'bgl_full_q7_run1.csv'),
            ('Gemma3:4b', 'bgl_full_g3_run1.csv')],
}
SPLITS = {'hdfs': [('random', '')], 'bgl': [('random', ''), ('time', '_time')]}


def metrics(rows):
    tp = sum(1 for y, p in rows if y == 1 and p == 1)
    tn = sum(1 for y, p in rows if y == 0 and p == 0)
    fp = sum(1 for y, p in rows if y == 0 and p == 1)
    fn = sum(1 for y, p in rows if y == 1 and p == 0)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'p': round(pr, 4), 'r': round(rc, 4), 'f1': round(f1, 4)}


def build(ds):
    meths = [(lab, f) for lab, f in METHODS[ds] if os.path.exists(R + f)]
    if not meths:
        print('  [%s] khong co file template nao, bo qua' % ds)
        return None
    lines = pd.read_csv(D + ds + '_lines.csv', keep_default_na=False)
    content = dict(zip(lines['lid'], lines['content'].astype(str)))
    mem = pd.read_csv(D + ds + '_members.csv')
    mem['group'] = mem['group'].astype(str)
    by_group = {g: sorted(v.tolist()) for g, v in mem.groupby('group')['lid']}
    tpl = {}
    for lab, f in meths:
        d = pd.read_csv(R + f, keep_default_na=False)
        tpl[lab] = dict(zip(d['lid'], d['template'].astype(str)))

    lid_index, out_lines = {}, []
    tpl_list = {lab: [] for lab, _ in meths}
    tpl_idx = {lab: {} for lab, _ in meths}
    lt = {lab: [] for lab, _ in meths}

    def line_idx(lid):
        if lid in lid_index:
            return lid_index[lid]
        i = len(out_lines)
        lid_index[lid] = i
        out_lines.append(content.get(lid, ''))
        for lab, _ in meths:
            t = tpl[lab].get(lid, '')
            if t not in tpl_idx[lab]:
                tpl_idx[lab][t] = len(tpl_list[lab])
                tpl_list[lab].append(t)
            lt[lab].append(tpl_idx[lab][t])
        return i

    rng = random.Random(SEED)
    splits = {}
    for split, suf in SPLITS[ds]:
        P = {}
        for lab, f in meths:
            pf = R + 'pred_%s_%s%s.csv' % (ds, f[:-4], suf)
            if os.path.exists(pf):
                d = pd.read_csv(pf)
                d['group'] = d['group'].astype(str)
                P[lab] = {r.group: (int(r.y_pred), float(r.prob), int(r.y_true)) for r in d.itertuples()}
        if not P:
            print('  [%s/%s] chua co file pred_*, bo qua (chay detect.py truoc)' % (ds, split))
            continue
        first = next(iter(P.values()))
        test_groups = list(first.keys())

        def wrong(g):
            return any(g in P[m] and P[m][g][0] != P[m][g][2] for m in P)

        err = [g for g in test_groups if wrong(g)]
        abn = [g for g in test_groups if first[g][2] == 1 and not wrong(g)]
        nor = [g for g in test_groups if first[g][2] == 0 and not wrong(g)]
        n = N_GROUPS[ds]
        pick = rng.sample(err, min(len(err), n // 3))
        pick += rng.sample(abn, min(len(abn), n // 3))
        pick += rng.sample(nor, min(len(nor), n - len(pick)))
        rng.shuffle(pick)
        groups = []
        for g in pick:
            groups.append({'id': g, 'y': first[g][2],
                           'preds': {m: [P[m][g][0], round(P[m][g][1], 4)] for m in P if g in P[m]},
                           'lines': [line_idx(l) for l in by_group.get(g, [])]})
        splits[split] = {'groups': groups, 'total': len(test_groups),
                         'metrics': {m: metrics([(P[m][g][2], P[m][g][0]) for g in P[m]]) for m in P}}
        print('  [%s/%s] %d nhom (tap kiem tra %d nhom, %d nhom co he thong sai)' %
              (ds, split, len(groups), len(test_groups), len(err)))
    if not splits:
        return None
    return {'methods': [lab for lab, _ in meths], 'splits': splits, 'lines': out_lines,
            'tpl': tpl_list, 'lt': lt}


HTML = r'''<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NT539 · Phân tích log: Drain và LLM</title>
<style>
:root{--bg:#f5f7fb;--panel:#fff;--fg:#172033;--mut:#5f6b81;--bd:#e3e8f1;--acc:#2456d6;--soft:#eaf0fd;--ok:#14804a;--okbg:#e4f5ec;--bad:#c0283c;--badbg:#fde9ec;--warn:#a85a00;--warnbg:#fdf0dc;--shadow:0 1px 2px rgba(16,30,60,.06),0 4px 16px rgba(16,30,60,.05)}
@media (prefers-color-scheme:dark){:root{--bg:#0c111b;--panel:#141b29;--fg:#e8edf7;--mut:#98a4bb;--bd:#263147;--acc:#7aa2ff;--soft:#1b2744;--ok:#4cd08a;--okbg:#12301f;--bad:#ff8593;--badbg:#3a1a21;--warn:#f0b35c;--warnbg:#35270f;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
header{background:linear-gradient(120deg,#132a63,#2456d6);color:#fff;padding:22px 28px 0}
.eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;opacity:.75}
h1{font-size:22px;margin:2px 0 2px;font-weight:650}
.who{font-size:13px;opacity:.8}
nav{display:flex;gap:4px;margin-top:16px}
nav button{border:0;background:transparent;color:#fff;opacity:.75;padding:10px 18px;font:inherit;font-weight:600;cursor:pointer;border-radius:10px 10px 0 0}
nav button.on{background:var(--bg);color:var(--fg);opacity:1}
.page{display:none;padding:22px 28px 40px;max-width:1440px;margin:0 auto}
.page.on{display:block}
.panel{background:var(--panel);border:1px solid var(--bd);border-radius:12px;box-shadow:var(--shadow);padding:16px 18px;margin-bottom:16px}
h2{font-size:15px;margin:0 0 10px}
.grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
.kpis{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));margin-bottom:16px}
.kpis .panel{margin:0}
.lab{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);font-weight:600}
.big{font-size:26px;font-weight:700;font-variant-numeric:tabular-nums}
.note{color:var(--mut);font-size:12px;margin-top:6px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--bd);padding:7px 10px;text-align:left;vertical-align:top}
tr:last-child td{border-bottom:0}
th{font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:var(--mut);font-weight:600}
.meter{display:flex;align-items:center;gap:8px}.meter i{flex:1;height:7px;border-radius:4px;background:var(--bd);overflow:hidden;min-width:60px}.meter i b{display:block;height:100%;background:var(--acc)}
.meter.low i b{background:var(--warn)}
.tbl{overflow-x:auto}td.nw{white-space:nowrap}
.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end}
.controls label{display:flex;flex-direction:column;gap:3px;font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:var(--mut);font-weight:600}
.controls label.chk{flex-direction:row;align-items:center;gap:6px;text-transform:none;letter-spacing:0;font-size:13px;font-weight:400;padding-bottom:6px}
select,input[type=search]{font:inherit;padding:7px 10px;border:1px solid var(--bd);border-radius:8px;background:var(--panel);color:var(--fg);min-width:170px}
.main{display:grid;grid-template-columns:290px 1fr;gap:16px;align-items:start}
.list{padding:6px;max-height:80vh;overflow:auto;position:sticky;top:12px}
.item{display:block;width:100%;text-align:left;border:0;border-radius:8px;background:transparent;color:inherit;padding:9px 11px;cursor:pointer;font:inherit}
.item:hover{background:var(--soft)}
.item.sel{background:var(--soft);box-shadow:inset 3px 0 0 var(--acc)}
.mono{font-family:"Cascadia Mono",Consolas,ui-monospace,monospace;font-size:12px;word-break:break-all}
.badge{display:inline-block;padding:1px 9px;border-radius:999px;font-size:11px;font-weight:600;margin-right:4px}
.badge.abn{background:var(--warnbg);color:var(--warn)}.badge.nor{background:var(--okbg);color:var(--ok)}.badge.bad{background:var(--badbg);color:var(--bad)}
.ok{color:var(--ok)}.bad{color:var(--bad)}
.wc{background:var(--soft);color:var(--acc);border-radius:3px;padding:0 2px;font-weight:600}
.alt{color:var(--mut);margin-top:3px;border-left:2px solid var(--bd);padding-left:6px}
.right{text-align:right;white-space:nowrap}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;font-size:12px;text-align:center;margin-top:6px}
.cm span{padding:5px;border-radius:6px;background:var(--bg)}.cm span.h{background:transparent;color:var(--mut)}.cm span.g{background:var(--okbg);color:var(--ok)}.cm span.r{background:var(--badbg);color:var(--bad)}
@media (max-width:820px){.main{grid-template-columns:minmax(0,1fr)}.list{max-height:240px;position:static}.grid{grid-template-columns:minmax(0,1fr)}.main>*,.grid>*{min-width:0}.page,header{padding-left:14px;padding-right:14px}}
@media print{nav,.controls,.list{display:none}.page{display:block}}
</style>
</head>
<body>
<header>
<div class="eyebrow">NT539.R11 · AI ứng dụng trong mạng và truyền thông · Nhóm 09</div>
<h1>Phân tích log: LLM so với phương pháp cổ điển</h1>
<div class="who">Đặng Nam Anh (23520037) · Đỗ Minh Nhật (23521095)</div>
<nav><button data-p="over" class="on">Tổng quan</button><button data-p="explore">Tra cứu kết quả</button></nav>
</header>
<section class="page on" id="over"></section>
<section class="page" id="explore">
<div class="panel controls">
<label>Bộ dữ liệu <select id="ds"></select></label>
<label>Cách chia <select id="split"></select></label>
<label>Phương pháp <select id="method"></select></label>
<label>Lọc <select id="filter">
<option value="all">Tất cả</option><option value="abn">Bất thường thật</option>
<option value="wrong">Kết luận sai</option><option value="diff">Các phương pháp bất đồng</option></select></label>
<label>Tìm nhóm <input type="search" id="q" placeholder="mã block hoặc số đoạn"></label>
<label class="chk"><input type="checkbox" id="alt"> Template của phương pháp khác</label>
<label class="chk"><input type="checkbox" id="onlydiff"> Chỉ dòng khác nhau</label>
</div>
<div class="main"><div class="panel list" id="list"></div><div id="detail"></div></div>
<div class="note">Mẫu hiển thị chủ ý chọn nhiều nhóm sai và nhóm bất thường hơn tỉ lệ thật; chỉ số "toàn tập kiểm tra" mới là số đánh giá.</div>
</section>
<script>
const DATA = __DATA__;
const OVER = __OVER__;
const NAME = {hdfs: 'HDFS', bgl: 'BGL', bgl_time: 'BGL (theo thời gian)'};
const SPLITNAME = {random: 'Chia ngẫu nhiên', time: 'Chia theo thời gian'};
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const tplHtml = t => esc(t).split('&lt;*&gt;').join('<span class="wc">&lt;*&gt;</span>');
const vi = (x, n = 3) => Number(x).toFixed(n).replace('.', ',');
const num = x => Math.round(Number(x)).toLocaleString('vi-VN');
const table = (head, rows) => '<div class="tbl"><table><tr>' + head.map(h => '<th>' + h + '</th>').join('') + '</tr>' + rows.map(r => '<tr>' + r.map(c => '<td>' + c + '</td>').join('') + '</tr>').join('') + '</table></div>';
const meter = (v, pct) => '<div class="meter' + (v < 0.8 ? ' low' : '') + '"><span>' + (pct ? vi(v * 100, 1) + '%' : vi(v)) + '</span><i><b style="width:' + (v * 100) + '%"></b></i></div>';

function overview() {
  const {norm, prompt, detect, cost} = OVER;
  let h = '', k = [];
  const single = norm.filter(r => r.bo === 'bgl' && /co cache$/.test(r.phuong_phap));
  if (single.length) { const b = single.reduce((a, r) => +r.PA > +a.PA ? r : a); k.push(['PA cao nhất trên BGL (LLM chạy trên máy)', vi(b.PA), esc(b.phuong_phap.replace(' co cache', ''))]); }
  const dr = norm.find(r => r.bo === 'bgl' && r.phuong_phap === 'Drain + doi so');
  if (dr) k.push(['Drain + đổi số trên BGL', vi(dr.PA), 'PA, không tốn token']);
  const cut = cost.filter(r => /^Giam nho cache/.test(r.phuong_phap));
  if (cut.length) k.push(['Bộ nhớ đệm giảm số lần gọi', vi(Math.min(...cut.map(r => +r.so_lan_goi)), 2) + '%', 'mức thấp nhất giữa HDFS và BGL (Llama)']);
  const f1 = detect.filter(r => r.chia === 'hdfs').map(r => parseFloat(r.F1));
  if (f1.length) k.push(['F1 phát hiện bất thường, HDFS', vi(Math.min(...f1)) + (Math.max(...f1) - Math.min(...f1) > 0.0005 ? ' – ' + vi(Math.max(...f1)) : ''), 'mọi phương pháp']);
  h += '<div class="kpis">' + k.map(x => '<div class="panel"><div class="lab">' + x[0] + '</div><div class="big">' + x[1] + '</div><div class="note">' + x[2] + '</div></div>').join('') + '</div>';
  if (norm.length) h += '<div class="grid">' + ['hdfs', 'bgl'].map(ds => '<div class="panel"><h2>Chuẩn hóa log · ' + NAME[ds] + '</h2>' + table(['Phương pháp', 'PA', 'GA'],
    norm.filter(r => r.bo === ds && !/lan/.test(r.phuong_phap)).map(r => [esc(r.phuong_phap.replace('doi so', 'đổi số').replace('khong cache', 'không cache').replace('co cache', 'có cache').replace('tham chieu', 'tham chiếu')), meter(+r.PA), meter(+r.GA)])) + '</div>').join('') + '</div>' +
    '<div class="note" style="margin:-6px 0 16px">Vạch màu cam: dưới ngưỡng 80% của đề cương. PA/GA tính sau khi chuẩn hóa: token chứa &lt;*&gt; được coi là &lt;*&gt;, các &lt;*&gt; liền nhau được gộp.</div>';
  if (prompt.length) {
    const ps = [...new Set(prompt.map(r => r.prompt))];
    h += '<div class="grid">' + ['hdfs', 'bgl'].map(ds => { const rs = prompt.filter(r => r.bo === ds), ms = [...new Set(rs.map(r => r.mo_hinh))];
      return '<div class="panel"><h2>So sánh prompt (PA / GA) · ' + NAME[ds] + '</h2>' + table(['Mô hình', ...ps.map(esc)], ms.map(m => [esc(m), ...ps.map(p => { const r = rs.find(x => x.mo_hinh === m && x.prompt === p); return r ? '<span style="white-space:nowrap">' + vi(r.PA) + ' / ' + vi(r.GA) + '</span>' : '–'; })])) + '<div class="note">Mỗi ô là một lượt chạy.</div></div>'; }).join('') + '</div>';
  }
  if (detect.length) h += '<div class="panel"><h2>Phát hiện bất thường (Logistic Regression)</h2>' + table(['Cách chia', 'Phương pháp', 'Số lần', 'Precision', 'Recall', 'F1', 'ROC-AUC'],
    detect.map(r => [NAME[r.chia] || esc(r.chia), esc(r.phuong_phap), r.so_lan, ...['P', 'R', 'F1', 'AUC'].map(c => esc(String(r[c]).replace(/\./g, ',')))])) + '</div>';
  if (cost.length) h += '<div class="panel"><h2>Chi phí trên 10.000 dòng đầu</h2>' + table(['Bộ', 'Phương pháp', 'Số lần gọi', 'Token', 'Thời gian (giây)'],
    cost.filter(r => !/^Giam/.test(r.phuong_phap)).map(r => [NAME[r.bo], esc(r.phuong_phap.replace('khong cache', 'không cache').replace('co cache', 'có cache').replace('mac dinh', 'mặc định').replace('doi so', 'đổi số')), num(r.so_lan_goi), num(r.token), vi(r.giay, 2)])) + '</div>';
  $('over').innerHTML = h || '<div class="panel">Chưa có file final_*.csv trong results/.</div>';
}

let sel = 0;
function fill(el, vals, labels) { el.innerHTML = vals.map(v => '<option value="' + esc(v) + '">' + esc(labels ? labels[v] || v : v) + '</option>').join(''); }
function cur() { const d = DATA[$('ds').value]; return {d, s: d.splits[$('split').value], m: $('method').value}; }
function onDs() { const d = DATA[$('ds').value]; fill($('split'), Object.keys(d.splits), SPLITNAME); fill($('method'), d.methods); sel = 0; renderList(); }
function disagree(g) { const v = Object.values(g.preds).map(p => p[0]); return v.some(x => x !== v[0]); }
const unit = () => $('ds').value === 'hdfs' ? 'Block ' : 'Đoạn ';
function visible() {
  const {s, m} = cur(), f = $('filter').value, q = $('q').value.trim();
  return s.groups.filter(g => String(g.id).includes(q) && (f === 'all' || (f === 'abn' && g.y === 1) || (f === 'wrong' && g.preds[m] && g.preds[m][0] !== g.y) || (f === 'diff' && disagree(g))));
}
function renderList() {
  const {m} = cur(), gs = visible();
  if (sel >= gs.length) sel = 0;
  $('list').innerHTML = gs.length ? gs.map((g, i) => {
    const p = g.preds[m];
    const tag = p && p[0] !== g.y ? '<span class="badge bad">' + (g.y === 1 ? 'bỏ sót' : 'báo nhầm') + '</span>' : '';
    const id = $('ds').value === 'hdfs' ? '…' + String(g.id).slice(-10) : '#' + g.id;
    return '<button class="item' + (i === sel ? ' sel' : '') + '" data-i="' + i + '"><div class="mono">' + unit() + esc(id) + '</div><span class="badge ' + (g.y === 1 ? 'abn">bất thường' : 'nor">bình thường') + '</span>' + tag + '</button>';
  }).join('') : '<div class="note">Không có nhóm nào khớp bộ lọc.</div>';
  $('list').querySelectorAll('.item').forEach(b => b.onclick = () => { sel = +b.dataset.i; const y = $('list').scrollTop; renderList(); $('list').scrollTop = y; });
  renderDetail(gs[sel]);
}
function renderDetail(g) {
  const el = $('detail');
  if (!g) { el.innerHTML = ''; return; }
  const {d, s, m} = cur(), ms = d.methods, p = g.preds[m], mt = s.metrics[m];
  const verdict = x => x ? (x[0] === 1 ? 'Bất thường' : 'Bình thường') : '–';
  let h = '<div class="kpis"><div class="panel"><div class="lab">Nhãn thật</div><div class="big">' + (g.y === 1 ? 'Bất thường' : 'Bình thường') + '</div><div class="note mono">' + unit() + esc(g.id) + ' · ' + g.lines.length + ' dòng</div></div>';
  h += '<div class="panel"><div class="lab">Kết luận của ' + esc(m) + '</div><div class="big ' + (p && p[0] !== g.y ? 'bad' : 'ok') + '">' + verdict(p) + '</div>' + (p ? '<div class="note">' + (p[0] !== g.y ? 'Sai' : 'Đúng') + ' · xác suất bất thường ' + vi(p[1] * 100, 1) + '%</div>' : '') + '</div>';
  h += '<div class="panel"><div class="lab">Toàn tập kiểm tra · ' + num(s.total) + ' nhóm</div>' + (mt ? '<div>P ' + vi(mt.p) + ' · R ' + vi(mt.r) + ' · F1 <b>' + vi(mt.f1) + '</b></div><div class="cm"><span class="h"></span><span class="h">đoán thường</span><span class="h">đoán bất thường</span><span class="h">thật thường</span><span class="g">' + num(mt.tn) + '</span><span class="r">' + num(mt.fp) + '</span><span class="h">thật bất thường</span><span class="r">' + num(mt.fn) + '</span><span class="g">' + num(mt.tp) + '</span></div>' : '<div class="note">chưa có file pred_*</div>') + '</div></div>';
  h += '<div class="panel"><h2>Kết luận giữa các phương pháp</h2>' + table(['Phương pháp', 'Kết luận', 'Xác suất bất thường', 'So với nhãn'], ms.map(x => { const q = g.preds[x]; return [esc(x), verdict(q), q ? meter(q[1], true).replace(' low', '') : '–', q ? (q[0] === g.y ? '<span class="ok">đúng</span>' : '<span class="bad">' + (g.y === 1 ? 'bỏ sót' : 'báo nhầm') + '</span>') : '–']; })) + '</div>';
  const lt = d.lt[m], tp = d.tpl[m], cnt = {};
  g.lines.forEach(i => { cnt[lt[i]] = (cnt[lt[i]] || 0) + 1; });
  const rows = Object.entries(cnt).sort((a, b) => b[1] - a[1]);
  h += '<div class="panel"><h2>Đếm sự kiện · ' + rows.length + ' template khác nhau</h2>' + table(['Số lần', 'Template'], rows.slice(0, 15).map(r => [r[1], '<div class="mono">' + tplHtml(tp[r[0]]) + '</div>'])) + (rows.length > 15 ? '<div class="note">Còn ' + (rows.length - 15) + ' template khác.</div>' : '') + '</div>';
  const showAlt = $('alt').checked, onlyDiff = $('onlydiff').checked, body = [];
  g.lines.forEach((i, n) => {
    const mine = tp[lt[i]], alts = ms.filter(x => x !== m && d.tpl[x][d.lt[x][i]] !== mine);
    if (onlyDiff && !alts.length) return;
    body.push([n + 1, '<div class="mono">' + esc(d.lines[i]) + '</div>', '<div class="mono">' + tplHtml(mine) + (showAlt ? alts.map(x => '<div class="alt"><b>' + esc(x) + ':</b> ' + tplHtml(d.tpl[x][d.lt[x][i]]) + '</div>').join('') : '') + '</div>']);
  });
  el.innerHTML = h + '<div class="panel"><h2>Log thô và template · ' + esc(m) + '</h2>' + table(['#', 'Log thô', 'Template'], body) + '<div class="note">Hiển thị ' + body.length + ' / ' + g.lines.length + ' dòng.</div></div>';
}
document.querySelectorAll('nav button').forEach(b => b.onclick = () => { document.querySelectorAll('nav button,.page').forEach(x => x.classList.remove('on')); b.classList.add('on'); $(b.dataset.p).classList.add('on'); });
overview();
fill($('ds'), Object.keys(DATA), NAME);
$('ds').onchange = onDs;
['split', 'method', 'filter', 'alt', 'onlydiff'].forEach(id => $(id).onchange = () => { if (id !== 'alt' && id !== 'onlydiff') sel = 0; renderList(); });
$('q').oninput = () => { sel = 0; renderList(); };
onDs();
</script>
</body>
</html>
'''


def overview():
    out = {}
    for k in ('norm', 'prompt', 'detect', 'cost'):
        f = R + 'final_%s.csv' % k
        out[k] = pd.read_csv(f, dtype=str, keep_default_na=False).to_dict('records') if os.path.exists(f) else []
    return out


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')


def main():
    data = {}
    for ds in ('hdfs', 'bgl'):
        print('Dang xu ly', ds)
        r = build(ds)
        if r:
            data[ds] = r
    if not data:
        raise SystemExit('Khong co du lieu nao. Kiem tra results/ (template, pred_*) va data/processed/.')
    out = R + 'demo.html'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(HTML.replace('__OVER__', dump(overview())).replace('__DATA__', dump(data)))
    print('Da tao %s (%.1f MB). Mo file nay bang trinh duyet.' % (out, os.path.getsize(out) / 1e6))


if __name__ == '__main__':
    main()