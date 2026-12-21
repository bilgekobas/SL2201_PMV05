"""Assemble preprocessed tables without imputing measurements."""
import csv
from collections import defaultdict
from verify import ROOT, SCHEMA, KEY, validate, index, flag, require, availability

def build(root=ROOT):
    tables=validate(root,derived=False)
    sources=[index(tables['data/'+n],KEY) for n in ('context','climate','physiology')]
    events=defaultdict(list)
    for r in tables['data/behaviour']:
        if flag(r['matched']):
            events[r['session_id'],r['minute']].append(r['event'])
    presses=defaultdict(int)
    for r in tables['data/thermal_votes']:
        if r['feedback']=='thermal_stress_button':
            presses[r['session_id'],r['minute']]+=1
    minutes=[]
    coverage=[]
    for s in tables['metadata/sessions']:
        sid=s['session_id']
        rows=[]
        for m in range(int(s['minutes'])):
            k=(s['part_id'],sid,str(m))
            row=dict.fromkeys(SCHEMA['data/minutes'],'')
            row.update(zip(KEY,k))
            for source in sources:
                row.update(source.get(k,{}))
            if flag(row['valid_session']):
                require(flag(row['in_room']) is True, f"Unconfirmed presence {k}")
            row['events']='|'.join(events[k[1:]])
            row['stress_presses']=presses.get(k[1:],'')
            rows.append(row)
        minutes.extend(rows)
        q={'session_id':sid}
        for c in SCHEMA['qc/coverage'][1:-3]:
            q[c]=sum(bool(r[c]) for r in rows)
        q['missing_source']=sum(r['source_rows'] in ('','0') for r in rows)
        q['duplicate_minutes']=sum(int(r['source_rows'] or 0)>1 for r in rows)
        q['room_minutes']=sum(flag(r['in_room']) is True for r in rows)
        coverage.append(q)
    for name,rows in [('data/minutes',minutes),('qc/coverage',coverage),('qc/availability',availability(tables['metadata/sessions'],minutes))]:
        path=root/(name+'.csv')
        with path.with_suffix('.tmp').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,SCHEMA[name],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix('.tmp').replace(path)
    validate(root)

if __name__=='__main__':
    build()
