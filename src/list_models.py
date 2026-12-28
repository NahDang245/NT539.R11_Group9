import argparse
import os
from dotenv import load_dotenv
from openai import OpenAI
from llm_parser import PROVIDERS

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument('--provider', choices=list(PROVIDERS), default=os.getenv('LLM_PROVIDER', 'groq'))
a = ap.parse_args()
p = PROVIDERS[a.provider]
c = OpenAI(api_key=(os.getenv(p['key_env']) if p['key_env'] else 'ollama'), base_url=p['base_url'])
for m in sorted(c.models.list().data, key=lambda m: m.id):
    print(m.id)