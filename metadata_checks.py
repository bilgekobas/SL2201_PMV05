"""Cross-table constraints and WWMW core reporting checks."""
import csv
from collections import defaultdict

PK = dict(experiment='exp_id', participants='part_id', sessions='session_id',
          conditions='condition_id', devices='device_id', device_models='model_id',
          model_signals='model_signal_id', calibrations='calibration_id',
          measurement_definitions='measurement_id', sensor_applications='application_id',
          derived_metrics='metric_id', processing='processing_id', sources='source_id',
          questionnaires='scale_id', tasks='task_id', administrations='administration_id')
CODES = {'not_reported','not_collected','unknown','not_applicable','protocol_derived'}

def check_links(tables, schema, index, require):
    by_id = {}
    for table,key in PK.items():
        by_id[key]={k[0]:r for k,r in index(tables['metadata/'+table],[key]).items()}
    def lookup(key,value):
        require(value in by_id[key], f"Unknown {key} {value!r}")
        return by_id[key][value]
    for name,rows in tables.items():
        for r in rows:
            if 'exp_id' in r:
                lookup('exp_id',r['exp_id'])
            for field in ('source_id','resource_id'):
                if r.get(field):
                    lookup('source_id',r[field])
    for name in ('measurement_definitions','sensor_applications'):
        for r in tables['metadata/'+name]:
            field='frequency_hz' if name=='measurement_definitions' else 'frequency_override_hz'
            if r[field]:
                require(0<float(r[field])<float('inf'),f"Invalid {field}")
    for d in by_id['device_id'].values():
        model=lookup('model_id',d['model_id'])
        for field in ('brand','model'):
            if d[field] and model[field]:
                require(d[field]==model[field],"Inconsistent device and model labels")
    for capability in by_id['model_signal_id'].values():
        lookup('model_id',capability['model_id'])
    for c in by_id['calibration_id'].values():
        lookup('device_id',c['device_id'])
    for m in by_id['measurement_id'].values():
        cap=lookup('model_signal_id',m['model_signal_id'])
        require(m['signal'] and cap['signal']==m['signal'],"Signal does not match model capability")
    assigned=defaultdict(set)
    for a in by_id['application_id'].values():
        m=lookup('measurement_id',a['measurement_id'])
        d=lookup('device_id',a['device_id'])
        cap=lookup('model_signal_id',m['model_signal_id'])
        require(cap['model_id']==d['model_id'],"Device model does not support this definition")
        if a['calibration_id']:
            c=lookup('calibration_id',a['calibration_id'])
            require(c['device_id']==a['device_id'],"Calibration belongs to another device")
            require(c['signal'] in ('',m['signal']),"Calibration signal mismatch")
        assigned[a['session_id']].add(a['application_id'])
    for sid,s in by_id['session_id'].items():
        refs=set(s['application_refs'].split('|')) if s['application_refs'] else set()
        require(refs==assigned[sid],f"Check application_refs for {sid}")
    edges=defaultdict(set)
    for r in tables['metadata/metric_inputs']:
        lookup('metric_id',r['metric_id'])
        require(bool(r['measurement_id']) != bool(r['input_metric_id']),"Select one metric input per row")
        if r['measurement_id']:
            lookup('measurement_id',r['measurement_id'])
        else:
            lookup('metric_id',r['input_metric_id'])
            edges[r['metric_id']].add(r['input_metric_id'])
    done=set()
    def visit(mid,path):
        require(mid not in path,"Cyclic metric input")
        if mid in done:
            return
        for upstream in edges[mid]:
            visit(upstream,path|{mid})
        done.add(mid)
    inputs={r['metric_id'] for r in tables['metadata/metric_inputs']}
    for mid,m in by_id['metric_id'].items():
        require(mid in inputs and m['formula'].strip(),f"Missing input or definition for {mid}")
        visit(mid,set())
    for a in by_id['administration_id'].values():
        require(bool(a['scale_id'])!=bool(a['task_id']),"Choose a questionnaire or task")
    for name,rows in tables.items():
        for r in rows:
            if name in ('data/observations','data/windows','metadata/signal_links'):
                require(bool(r['application_id'])!=bool(r['metric_id']),f"Choose a direct or derived source in {name}")
            if name=='metadata/signal_links':
                require(r['field'] in schema.get(r['table'],[]),"Invalid linked output field")
            if r.get('application_id') and name!='metadata/sensor_applications':
                a=lookup('application_id',r['application_id'])
                require(a['session_id']==r['session_id'],"Application belongs to a different visit")
                if name in ('data/windows','data/observations'):
                    m=lookup('measurement_id',a['measurement_id'])
                    require(m['signal']==r['signal'],"Direct signal mismatch")
                if r.get('second'):
                    require(float(a['start_s'])<=float(r['second'])<float(a['end_s']),"Outside device interval")
                if r.get('start_s') and r.get('end_s'):
                    require(float(a['start_s'])<=float(r['start_s'])<float(r['end_s'])<=float(a['end_s']),"Window outside application")
            if name in ('data/windows','data/observations','data/session_metrics') and r.get('metric_id'):
                require(lookup('metric_id',r['metric_id'])['signal']==r['signal'],"Derived signal mismatch")
            if name=='data/task_results':
                require(r['administration_id'],"Missing task administration")
            if name in ('data/surveys','data/thermal_votes','data/task_results') and r['administration_id']:
                a=lookup('administration_id',r['administration_id'])
                require(a['session_id']==r['session_id'] and (bool(a['task_id']) if name=='data/task_results' else a['scale_id']==r['scale_id'] and bool(a['scale_id'])),"Administration mismatch")
    provenance=tables['metadata/provenance']
    index(provenance,['table','record_id','field'])
    for r in provenance:
        table=r['table']
        require(table.startswith('metadata/') and table[9:] in PK,"Provenance needs a keyed metadata table")
        obj=lookup(PK[table[9:]],r['record_id'])
        require(r['field'] in obj and r['code'] in CODES and r['basis'].strip(),"Check provenance field, code and basis")
        require(bool(obj[r['field']].strip())==(r['code']=='protocol_derived'),"Provenance conflicts with value")
    return by_id

def reporting_gaps(tables,root):
    reasons={(r['table'],r['record_id'],r['field']) for r in tables['metadata/provenance']}
    with (root/'metadata/dictionary.csv').open(encoding='utf8') as f:
        core=[r for r in csv.DictReader(f) if r['tier']=='1']
    if len(core)!=95 or len({(r['table'],r['field']) for r in core})!=95:
        raise ValueError('Check Tier 1 dictionary against pinned WWMW version')
    gaps=[]
    for item in core:
        table,field=item['table'],item['field']
        for row in tables[table]:
            rid=row[PK[table[9:]]]
            if not row[field].strip() and (table,rid,field) not in reasons:
                gaps.append(f'{table} / {rid} / {field}')
    return gaps
