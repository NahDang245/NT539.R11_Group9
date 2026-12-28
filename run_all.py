"""Chay toan bo thi nghiem tu thu muc goc cua repo.

  python run_all.py --quick --models llama3.2:3b   # chay thu: chi bo 2k (Drain + 1 LLM)
  python run_all.py                                # day du (nhieu gio)

Luot chay LLM da co file ket qua se duoc bo qua (dung --force de chay lai).
"""
import argparse
import os
import subprocess
import sys

TAGS = {'llama3.2:3b': 'l3s', 'qwen2.5:7b': 'q7', 'gemma3:4b': 'g3'}

ap = argparse.ArgumentParser()
ap.add_argument('--models', default=','.join(TAGS), help='danh sach model Ollama, cach nhau dau phay')
ap.add_argument('--quick', action='store_true', help='chi chay bo 2.000 dong')
ap.add_argument('--skip-nocache', action='store_true', help='bo doi chung khong cache (rat lau)')
ap.add_argument('--hdfs-blocks', type=int, default=15000)
ap.add_argument('--bgl-lines', type=int, default=500000)
ap.add_argument('--force', action='store_true', help='chay lai ca nhung luot da co ket qua')
a = ap.parse_args()
models = a.models.split(',')
unknown = [m for m in models if m not in TAGS]
if unknown:
    ap.error('model khong ho tro: %s (chon trong %s)' % (unknown, list(TAGS)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('results', exist_ok=True)


def run(script, *args):
    print('\n>>> python src/%s %s' % (script, ' '.join(args)), flush=True)
    subprocess.run([sys.executable, 'src/' + script, *args], check=True)


def llm(model, mode, ds, tag, *args, resume=False):
    name = 'results/%s_%s_%s' % (ds, mode, tag)
    if os.path.exists(name + '_stats.json') and not a.force:
        print('Da co, bo qua:', name)
        return
    if resume:   # luu cau tra loi de chay tiep neu bi ngat
        ans = 'results/ans_%s_%s.jsonl' % (ds, tag)
        if a.force and os.path.exists(ans):
            os.remove(ans)
        args += ('--answers', ans)
    run('llm_parser.py', mode, ds, '--provider', 'ollama', '--model', model, '--strict', '--tag', tag, *args)


DS = ('hdfs', 'bgl')
need = ['data/raw/%s_2k.log_structured.csv' % d.upper() for d in DS]
missing = [f for f in need if not os.path.exists(f)]
if missing:
    sys.exit('Thieu du lieu: %s (xem README, muc Du lieu)' % missing)

if not a.quick and (a.force or not all(os.path.exists('data/processed/%s_labels.csv' % d) for d in DS)):
    run('prepare.py', '--hdfs-blocks', str(a.hdfs_blocks), '--bgl-lines', str(a.bgl_lines))

# 1) Drain
for ds in DS:
    for extra in ((), ('extra',)):
        run('drain_parser.py', '2k', ds, *extra)
        if not a.quick:
            run('drain_parser.py', 'full', ds, *extra)

# 2) LLM
for m in models:
    t = TAGS[m]
    for ds in DS:
        llm(m, '2k', ds, t + '_cache')
        if a.quick:
            continue
        for p in ('zero', 'rules'):
            llm(m, '2k', ds, t + '_' + p, '--prompt', p)
        for i in (1, 2, 3):
            llm(m, '2k', ds, '%s_run%d' % (t, i), '--shuffle', '--seed', str(i))
        llm(m, 'full', ds, t + '_cache10000', '--limit', '10000')
        for i in (1, 2, 3):
            llm(m, 'full', ds, '%s_run%d' % (t, i), '--shuffle', '--seed', str(i), resume=True)
        if t == 'l3s' and not a.skip_nocache:
            llm(m, '2k', ds, t + '_nocache', '--no-cache')
            llm(m, 'full', ds, t + '_nocache10000', '--limit', '10000', '--no-cache')

# 3) Phat hien bat thuong, bang va bieu do
if not a.quick:
    run('drain_time.py')
    if os.path.exists('results/detect_log.csv'):
        os.remove('results/detect_log.csv')
    for ds in DS:
        files = ['%s_drain.csv' % ds] + (['bgl_drain_extra.csv'] if ds == 'bgl' else [])
        files += ['%s_full_%s_run%d.csv' % (ds, TAGS[m], i) for m in models for i in (1, 2, 3)]
        for f in files:
            run('detect.py', ds, f)
            if ds == 'bgl':
                run('detect.py', ds, f, 'time')
    run('summarize.py')

run('prompt_table.py')
if not a.quick:
    run('final_tables.py')
    for m in models:
        run('make_charts.py', '--tag', TAGS[m])
print('\nXONG. Ket qua nam trong thu muc results/')
