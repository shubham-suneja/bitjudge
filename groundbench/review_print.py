import json,sys
ab={json.loads(l)['arxiv_id']:json.loads(l) for l in open('sources/abstracts.jsonl')}
for line in open(sys.argv[1]):
    s=json.loads(line)
    if not s.get('suitable'): continue
    sid=s['source_id']; ex=s.get('excerpt') or ab[sid[6:]]['abstract']
    print('='*8, sid); print(ex)
    for i,c in enumerate(s['claims']): print(f"  [{i}] {c['label'][:4].upper()}/{c['transform']}: {c['claim']}")
