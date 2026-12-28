import argparse
import json
import os
import random
import re
import time
import openai
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
from metrics import pa, ga

load_dotenv()
# Cac nha cung cap co API tuong thich OpenAI nen dung chung thu vien openai.
# Ten model va gia hay thay doi: kiem tra tren trang cua nha cung cap (chay src/list_models.py de xem ten model).
PROVIDERS = {
    'groq': dict(base_url='https://api.groq.com/openai/v1', key_env='GROQ_API_KEY',
                 model='openai/gpt-oss-20b', price_in=0.075, price_out=0.30),
    'mistral': dict(base_url='https://api.mistral.ai/v1', key_env='MISTRAL_API_KEY',
                    model=None, price_in=0.0, price_out=0.0),
    'cerebras': dict(base_url='https://api.cerebras.ai/v1', key_env='CEREBRAS_API_KEY',
                     model=None, price_in=0.0, price_out=0.0),
    # Chay tren may bang Ollama: khong can API key va khong co han muc
    'ollama': dict(base_url='http://localhost:11434/v1', key_env=None,
                   model=None, price_in=0.0, price_out=0.0),
}
client = None


def make_client(base_url, key_env):
    key = os.getenv(key_env) if key_env else 'ollama'
    if not key:
        raise SystemExit('Chua co API key: dat ' + key_env + ' trong file .env')
    return OpenAI(api_key=key, base_url=base_url, max_retries=0)


# Cau hinh (co the doi bang tham so dong lenh).
# Ten model va gia hay thay doi: kiem tra tren console.groq.com (chay src/list_models.py de xem ten model)
CFG = dict(
    provider='groq',
    model='openai/gpt-oss-20b',
    price_in=0.075,    # USD moi 1 trieu token vao (gpt-oss-20b), HAY KIEM TRA LAI BANG GIA
    price_out=0.30,    # USD moi 1 trieu token ra
    max_tokens=700,    # tran so token dau ra; dat thap de giam muc 'Requested' bi tinh vao han muc cua Groq
    effort=None,       # muc suy luan cua model gpt-oss: low / medium / high (None = tu dong)
    delay=0.0,         # so giay nghi sau moi lan goi API that (de tranh bi gioi han toc do)
)

SYSTEM = ('You are a log parser. Replace every variable part (numbers, IPs, ids, paths, hostnames) '
          'with <*>, keep constant words unchanged. Return ONLY the template on a single line.')

# THAY BANG VI DU CUA BAN (dong log lay ngoai bo 2k, xem src/pick_fewshot.py).
FEWSHOT = {
    'hdfs': [
        ('PacketResponder 2 for block blk_-73953549506111069 terminating',
         'PacketResponder <*> for block <*> terminating'),
        ('Receiving block blk_-4017637023667203709 src: /10.251.198.196:46640 dest: /10.251.198.196:50010',
         'Receiving block <*> src: <*> dest: <*>'),
        ('Received block blk_71358664454240061 of size 67108864 from /10.251.39.179',
         'Received block <*> of size <*> from <*>'),
        ('BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.65.237:50010 is added to blk_2881374652711667865 size 67108864',
         'BLOCK* NameSystem.addStoredBlock: blockMap updated: <*> is added to <*> size <*>'),
        ('BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/_task_200811092030_0001_m_000027_0/part-00027. blk_-8341102018333037248',
         'BLOCK* NameSystem.allocateBlock: <*> <*>'),
        ('Verification succeeded for blk_-514432457196518151',
         'Verification succeeded for <*>'),
    ],
    'bgl': [
        ('generating core.6758', 'generating <*>'),
        ('182 double-hummer alignment exceptions', '<*> double-hummer alignment exceptions'),
        ('ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33715',
         'ciod: failed to read message prefix on control stream (CioStream socket to <*>'),
    ],
}

RULES = (' Rules: 1) Keep all punctuation and spacing exactly as in the log. '
         '2) Replace a whole value (IP with port, file path, block id) with a single <*>. '
         '3) Do not replace ordinary English words. 4) Do not explain and do not use quotes.')

MASK = re.compile('0x[0-9a-fA-F]+|[0-9]+')
DIGITS = re.compile('[0-9]+')
THINK = re.compile('<think>.*?</think>', re.S)

# Loi khong the khac phuc bang cach thu lai (sai ten model, sai key...): dung ngay va bao ro nguyen nhan
FATAL = (openai.NotFoundError, openai.AuthenticationError, openai.PermissionDeniedError, openai.BadRequestError,
         openai.UnprocessableEntityError)

ANSWERS = {}        # (dong, goi y) -> (template, token vao, token ra, giay): de chay tiep khi bi dung giua chung
ANSWER_FILE = None


def wait_from(e, default):
    # Doc thoi gian can cho tu header Retry-After hoac tu cau 'try again in 1m23.4s' trong thong bao loi
    try:
        ra = e.response.headers.get('retry-after')
        if ra:
            return float(ra) + 1
    except Exception:
        pass
    m = re.search(r'try again in ([0-9hms.]+)', str(e))
    if m:
        unit = {'h': 3600.0, 'm': 60.0, 's': 1.0, 'ms': 0.001}
        parts = re.findall(r'([0-9]+(?:[.][0-9]+)?)(ms|h|m|s)', m.group(1))
        if parts:
            return sum(float(v) * unit[u] for v, u in parts) + 1
    return default


def ask(line, fewshot, bad=None):
    msgs = [{'role': 'system', 'content': SYSTEM}]
    for q, a in fewshot:
        msgs.append({'role': 'user', 'content': q})
        msgs.append({'role': 'assistant', 'content': a})
    text = line if bad is None else line + ' (Hint: your previous answer ' + bad + ' is not acceptable: it must match this log exactly and every number, ID, IP address, path or size must be replaced by <*>. Try again)'
    msgs.append({'role': 'user', 'content': text})
    t0 = time.perf_counter()
    for k in range(8):
        try:
            extra = {'reasoning_effort': CFG['effort']} if CFG['effort'] else {}
            kw = {}
            if CFG['max_tokens']:
                if CFG['provider'] == 'groq':
                    extra['max_completion_tokens'] = CFG['max_tokens']
                else:
                    kw['max_tokens'] = CFG['max_tokens']
            r = client.chat.completions.create(model=CFG['model'], messages=msgs, temperature=0,
                                               extra_body=extra, **kw)
            break
        except FATAL as e:
            raise SystemExit('LOI API KHONG THE THU LAI (%s): %s' % (type(e).__name__, e))
        except openai.InternalServerError as e:
            if 'repeat' in str(e) or 'aborted' in str(e):   # Ollama: model lap token
                return '', 0, 0, time.perf_counter() - t0
            print('Loi API (%s): %s' % (type(e).__name__, str(e)[:300]))
            time.sleep(5 * 2 ** k)
        except openai.RateLimitError as e:
            w = wait_from(e, 5 * 2 ** k)
            print('Bi gioi han toc do (429): ' + str(e)[:400])
            if w > 900:
                raise SystemExit('Phai cho %.0f giay (het han muc ngay?). Dung lai; chay lai sau voi cung --answers '
                                 'de tiep tuc ma khong goi lai cac dong da xong.' % w)
            print('Cho %.0f giay roi thu lai' % w)
            time.sleep(w)
        except openai.APIConnectionError as e:
            if CFG['provider'] == 'ollama':
                raise SystemExit('Khong ket noi duoc Ollama o http://localhost:11434. Hay mo ung dung Ollama '
                                 '(hoac chay: ollama serve) roi thu lai.')
            print('Loi ket noi (%s), thu lai' % type(e).__name__)
            time.sleep(5 * 2 ** k)
        except Exception as e:
            print('Loi API (%s): %s' % (type(e).__name__, str(e)[:300]))
            time.sleep(5 * 2 ** k)
    else:
        raise RuntimeError('API loi lien tuc (co the het han muc toc do hoac han muc ngay). '
                           'Chay lai voi --answers de tiep tuc ma khong goi lai cac dong da xong.')
    sec = time.perf_counter() - t0
    raw = THINK.sub('', r.choices[0].message.content or '').strip()
    t = next((x.strip().strip('`').strip() for x in raw.splitlines() if x.strip()), '')
    if CFG['delay']:
        time.sleep(CFG['delay'])
    return t, r.usage.prompt_tokens, r.usage.completion_tokens, sec


def ask_cached(line, fewshot, bad=None):
    if not ANSWER_FILE:                      # khong dung --answers: luon goi API that
        return ask(line, fewshot, bad)
    key = json.dumps([line, bad] if CFG['model'] == 'openai/gpt-oss-20b' else [CFG['model'], line, bad])
    if key in ANSWERS:
        return ANSWERS[key]
    res = ask(line, fewshot, bad)
    ANSWERS[key] = res
    if ANSWER_FILE:
        with open(ANSWER_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps([key, list(res)], ensure_ascii=False) + chr(10))
    return res


def load_answers(path):
    if os.path.exists(path):
        for row in open(path, encoding='utf-8'):
            key, res = json.loads(row)
            ANSWERS[key] = tuple(res)


class to_regex:
    # Moi <*> khop it nhat 1 ky tu; tim lan luot tung doan hang so tu trai sang phai
    def __init__(self, t):
        self.p = t.split('<*>')

    def match(self, line):
        p = self.p
        if len(p) == 1:
            return line == p[0]
        if not (line.startswith(p[0]) and line.endswith(p[-1])):
            return False
        pos, end = len(p[0]), len(line) - len(p[-1])
        for part in p[1:-1]:
            i = line.find(part, pos + 1, end)
            if i < 0:
                return False
            pos = i + len(part)
        return pos < end


def spec(t):
    return len(t.replace('<*>', '').strip())


LONGNUM = re.compile('[0-9]{3,}')


def is_valid(t, line, strict):
    # Co ban: template khong rong, khop dung dong goc. Strict: phan hang so khong con so dai (>= 3 chu so)
    if not t or spec(t) == 0 or not to_regex(t).match(line):
        return False
    if strict and LONGNUM.search(t.replace('<*>', ' ')):
        return False
    return True


class LLMParser:
    def __init__(self, fewshot, use_cache=True, strict=False):
        self.fs, self.use_cache, self.strict = fewshot, use_cache, strict
        self.rx, self.memo = {}, {}
        self.stats = dict(lines=0, llm_lines=0, calls=0, fallbacks=0, empty=0, pt=0, ct=0, sec=0.0)

    def lookup(self, line):
        key = MASK.sub('0', line)            # tang toc: nho theo dong da che so
        t = self.memo.get(key)
        if t and self.rx[t].match(line):
            return t
        hits = [t for t, rx in self.rx.items() if rx.match(line)]
        if not hits:
            return None
        t = max(hits, key=spec)              # neu khop nhieu template, chon cai cu the nhat
        self.memo[key] = t
        return t

    def parse(self, line):
        s = self.stats
        s['lines'] += 1
        if not line.strip():
            return ''
        if self.use_cache:
            t = self.lookup(line)
            if t:
                return t
        s['llm_lines'] += 1
        bad = None
        for attempt in range(2):             # hoi lai toi da 1 lan
            t, p, c, sec = ask_cached(line, self.fs, bad)
            if not t:
                s['empty'] += 1
            s['calls'] += 1
            s['pt'] += p
            s['ct'] += c
            s['sec'] += sec
            if is_valid(t, line, self.strict):
                break
            bad = t
        else:
            s['fallbacks'] += 1              # LLM sai 2 lan: thay so bang <*>
            t = DIGITS.sub('<*>', line)
        if self.use_cache:
            self.rx[t] = to_regex(t)
        return t


def cost(s):
    return s['pt'] / 1e6 * CFG['price_in'] + s['ct'] / 1e6 * CFG['price_out']


def main(argv=None):
    global ANSWER_FILE, client
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['2k', 'full'])
    ap.add_argument('ds', choices=['hdfs', 'bgl'])
    ap.add_argument('--prompt', choices=['zero', 'few', 'rules'], default='few', help='bien the prompt')
    ap.add_argument('--no-cache', action='store_true', help='goi LLM cho moi dong (doi chung chi phi)')
    ap.add_argument('--strict', action='store_true',
                    help='tu choi template con so dai (>= 3 chu so) o phan hang so, hoi lai hoac dung phuong an du phong')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--shuffle', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='llm')
    ap.add_argument('--provider', choices=list(PROVIDERS), default=os.getenv('LLM_PROVIDER', 'groq'))
    ap.add_argument('--base-url', default=None, help='ghi de dia chi API cua nha cung cap')
    ap.add_argument('--key-env', default=None, help='ten bien chua API key trong .env')
    ap.add_argument('--model', default=os.getenv('LLM_MODEL'))
    ap.add_argument('--price-in', type=float, default=None, help='USD / 1 trieu token vao')
    ap.add_argument('--price-out', type=float, default=None, help='USD / 1 trieu token ra')
    ap.add_argument('--reasoning-effort', choices=['low', 'medium', 'high'], default=None,
                    help='muc suy luan cho model gpt-oss (mac dinh low). Giam token suy luan thi nhanh va re hon')
    ap.add_argument('--max-tokens', type=int, default=CFG['max_tokens'], help='tran token dau ra moi lan goi (0 = khong gioi han)')
    ap.add_argument('--delay', type=float, default=CFG['delay'], help='giay nghi sau moi lan goi API')
    ap.add_argument('--max-usd', type=float, default=3.0, help='dung neu chi phi uoc tinh vuot muc nay')
    ap.add_argument('--answers', default=None,
                    help='file luu cau tra loi cua LLM de chay tiep khi bi dung (KHONG dung khi do thoi gian)')
    a = ap.parse_args(argv)
    P0 = PROVIDERS[a.provider]
    model = a.model or P0['model']
    if not model:
        raise SystemExit('Chua co ten model: dung --model <ten> (chay list_models.py --provider ' + a.provider + ' de xem)')
    price_in = P0['price_in'] if a.price_in is None else a.price_in
    price_out = P0['price_out'] if a.price_out is None else a.price_out
    if price_in == 0 and price_out == 0 and a.provider != 'ollama':
        print('CANH BAO: chua dat gia (--price-in / --price-out), chi phi USD se la 0')
    effort = a.reasoning_effort or ('low' if 'gpt-oss' in model and a.provider in ('groq', 'cerebras') else None)
    CFG.update(provider=a.provider, model=model, price_in=price_in, price_out=price_out,
               delay=a.delay, effort=effort, max_tokens=a.max_tokens)
    global SYSTEM
    if a.prompt == 'rules':
        SYSTEM = SYSTEM + RULES
    if a.prompt != 'few' and a.answers:
        raise SystemExit('Khong dung --answers voi --prompt zero/rules (file tra loi khong phan biet prompt).')
    client = make_client(a.base_url or P0['base_url'], a.key_env or P0['key_env'])
    if a.answers:
        ANSWER_FILE = a.answers
        load_answers(a.answers)

    os.makedirs('results', exist_ok=True)
    if a.mode == '2k':
        d = pd.read_csv('data/raw/' + a.ds.upper() + '_2k.log_structured.csv', keep_default_na=False)
        d = d.rename(columns={'Content': 'content'})
    else:
        d = pd.read_csv('data/processed/' + a.ds + '_lines.csv', keep_default_na=False)
    if a.limit:
        d = d.head(a.limit)

    order = list(range(len(d)))
    if a.shuffle:
        random.Random(a.seed).shuffle(order)
    P = LLMParser([] if a.prompt == 'zero' else FEWSHOT[a.ds], use_cache=not a.no_cache, strict=a.strict)
    preds = [None] * len(d)
    t0 = time.perf_counter()
    for i in tqdm(order):
        preds[i] = P.parse(str(d['content'].iloc[i]))
        if cost(P.stats) > a.max_usd:
            raise SystemExit('DUNG: chi phi uoc tinh vuot --max-usd (%.2f USD). Chua luu ket qua.' % a.max_usd)
    s = P.stats
    s['provider'] = CFG['provider']
    s['prompt'] = a.prompt
    s['strict'] = a.strict
    s['model'] = CFG['model']
    s['effort'] = CFG['effort']
    s['max_tokens'] = CFG['max_tokens']
    s['wall_sec'] = time.perf_counter() - t0
    s['hit_rate'] = 1 - s['llm_lines'] / max(s['lines'], 1)
    s['usd'] = cost(s)

    name = 'results/' + a.ds + '_' + a.mode + '_' + a.tag
    if a.mode == '2k':
        gt = d['EventTemplate'].tolist()
        s['PA'], s['GA'] = pa(gt, preds), ga(gt, preds)
        pd.DataFrame({'content': d['content'], 'gt': gt, 'pred': preds}).to_csv(name + '.csv', index=False)
    else:
        pd.DataFrame({'lid': d['lid'], 'template': preds}).to_csv(name + '.csv', index=False)
    json.dump(s, open(name + '_stats.json', 'w'), indent=2)
    print(s)


if __name__ == '__main__':
    main()