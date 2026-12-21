"""Structural checks for SenseLab datasets. Python 3.10+."""
import csv
import json
from metadata_checks import check_links, reporting_gaps
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
SCHEMA = json.loads((ROOT / "schema.json").read_text())
KEY = ("part_id","session_id","minute")

def require(test, message):
    if not test:
        raise ValueError(message)

def read(name, root=ROOT):
    with (root / (name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == SCHEMA[name], f"Check header of {name}")
        rows = list(reader)
        for i,row in enumerate(rows,2):
            require(None not in row and None not in row.values(), f"{name} row {i} has wrong width")
        return rows

def flag(value):
    v=value.strip().lower()
    require(v in ("","true","false","0","1"),"Use true, false, 1, 0 or blank")
    return None if not v else v in ("1","true")

def index(rows, fields):
    result={}
    for row in rows:
        k=tuple(row[f] for f in fields)
        require(all(v.strip() for v in k) and k not in result, f"Missing or duplicate {fields} {k}")
        result[k]=row
    return result

def validate(root=ROOT, release=False, derived=True):
    tables={n:read(n,root) for n in SCHEMA if derived or n not in ('data/minutes','qc/coverage','qc/availability')}
    sessions={k[0]:r for k,r in index(tables['metadata/sessions'],['session_id']).items()}
    ids=check_links(tables, SCHEMA, index, require)
    exp=tables['metadata/experiment']
    require(len(exp)<=1,"Use one study per repository")
    if release:
        require(exp and exp[0]['exp_id'] and sessions and ids['part_id'], "Incomplete study metadata")
        for field,total in [('participants',len(ids['part_id'])),('sessions',len(sessions))]:
            require(exp[0][field]==str(total),f"Update experiment {field}")
    for sid,s in sessions.items():
        require(s['part_id'] in ids['part_id'] and int(s['minutes'])>=0, f"Check participant or duration {sid}")
    for name,rows in tables.items():
        for i,r in enumerate(rows,2):
            loc=f"{name} row {i}"
            for field,values in ids.items():
                if r.get(field):
                    require(r[field] in values, f"{loc} unknown {field}")
            if name in ('data/observations','data/surveys','data/device_tags','data/task_results'):
                require(r['second'].strip(),f"{loc} missing elapsed seconds")
            if 'session_id' not in r:
                continue
            sid=r['session_id']
            require(sid in sessions, f"{loc} unknown session")
            session=sessions[sid]
            n=int(session['minutes'])
            require(r.get('part_id',session['part_id'])==session['part_id'], f"{loc} participant mismatch")
            if 'matched' in r and flag(r['matched']) is False:
                continue
            if 'minute' in r:
                m=int(r['minute'])
                require(str(m)==r['minute'] and 0<=m<n, f"{loc} invalid minute")
            if r.get('second'):
                t=float(r['second'])
                require(0<=t<60*n and ('minute' not in r or t//60==m),f"{loc} inconsistent time")
            if name in ('data/windows','data/segments','metadata/sensor_applications','metadata/signal_links') or r.get('start_s') or r.get('end_s'):
                require(0<=float(r['start_s'])<float(r['end_s'])<=60*n,f"{loc} invalid interval")
            for key,limit in [('coverage',1),('rh_pct',100),('ppd_iso_pct',100)]:
                if r.get(key):
                    require(0<=float(r[key])<=limit, f"{loc} invalid {key}")
            if name in ('data/minutes','data/context'):
                if flag(r['valid_session']):
                    require(flag(r['on_break']) is False and flag(r['conflict']) is False and r['segment'].lower() not in ('','break','transit','sleep'), f"{loc} invalid exposure")
            if name=='data/minutes' and flag(r['valid_session']):
                require(flag(r['in_room']) is True,f"{loc} absent or unknown presence")
    for name in ('context','climate','physiology','minutes'):
        if 'data/'+name in tables:
            index(tables['data/'+name],KEY)
    index(tables['data/recordings'],['recording_id'])
    for r in tables['data/recordings']:
        require(r['measurement_id'] and r['source_id'] and r['start_s'] and r['end_s'], "Recording lacks links or timing")
        require(r['identity_status']==('linked' if r['application_id'] else 'unresolved'),"Check device identity")
        if r['application_id']:
            app=ids['application_id'][r['application_id']]
            require(r['measurement_id']==app['measurement_id'] and r['source_id']==app['source_id'], "Recording and application disagree")
        require(int(r['samples'])>=0 and 0<float(r['frequency_hz'])<float('inf'),"Invalid recording counts or rate")
    if derived:
        minutes=index(tables['data/minutes'],KEY)
        counts=Counter(k[1] for k in minutes)
        if release or minutes:
            require(all(counts[k]==int(s['minutes']) for k,s in sessions.items()),"Incomplete grid")
            for name in ('context','climate','physiology'):
                rows=index(tables['data/'+name],KEY)
                for k,r in rows.items():
                    require(k in minutes and all(minutes[k][c]==v for c,v in r.items()),f"Rebuild {name} {k}")
            require(set(k[0] for k in index(tables['qc/coverage'],['session_id']))==set(sessions),"Rebuild coverage")
            actual=tables['qc/availability']
            expected=availability(tables['metadata/sessions'],tables['data/minutes'])
            require(actual==expected, 'Rebuild endpoint availability')
    return tables

def availability(sessions,minutes):
    from collections import defaultdict
    groups=defaultdict(list)
    for r in minutes:
        groups[r['session_id']].append(r)
    result=[]
    fields=[c for c in SCHEMA['data/physiology'][3:] if not c.endswith('_n')]
    fields+=['ta_c','tg_c','tr_iso_c','rh_pct','v_ms','co2_ppm','top_iso_c','pmv_iso','ppd_iso_pct','illuminance_lx','melanopic_edi_lx']
    for s in sessions:
        sid=s['session_id']
        rows=groups[sid]
        eligible=[r for r in rows if flag(r['valid_session']) is True]
        for c in fields:
            keep=[r for r in eligible if r[c].strip()]
            counts=[len(rows),len(eligible),sum(bool(r[c].strip()) for r in rows),len(keep),sum(bool(r['top_iso_c'].strip()) for r in keep)]
            result.append(dict(zip(SCHEMA['qc/availability'],[sid,c,*map(str,counts)])))
    return result

if __name__=="__main__":
    import sys
    t=validate(release='--release' in sys.argv or '--wwmw' in sys.argv)
    if '--wwmw' in sys.argv:
        gaps=reporting_gaps(t,ROOT)
        if gaps:
            raise SystemExit(f"{len(gaps)} unresolved Tier 1 fields. First 20 shown.\n"+'\n'.join(gaps[:20]))
        print('Tier 1 reporting accounted for. Review conditional and mixed tiers separately.')
    print("Checks passed.",len(t['metadata/sessions']),"sessions,",len(t['data/minutes']),"minutes")
