"""Pure local-probe aggregation and predeclared alert evaluation."""
import math


def percentile(values,minimum):
    if len(values)<minimum:return None
    return sorted(values)[math.ceil(.95*len(values))-1]


def summarize(records,plan):
    rows=[r for r in records if r['phase']=='operational'];n=len(rows)
    minimum=plan['metrics']['minimum_count_per_rate_or_percentile']
    successful=[r for r in rows if r['status']==200]
    errors=sum(r['status'] is None or r['status']>=500 for r in rows)
    client_errors=sum(r['status'] is not None and 400<=r['status']<500 for r in rows)
    latency={}
    for stage in ['retrieval','rerank','queue','server_total']:
        eligible=[r for r in successful if stage!='rerank' or r['response']['runtime']['request_model_batch']>0]
        values=[r['response']['timing_ms'][stage] for r in eligible]
        latency[stage]={'n':len(values),'p95_ms':percentile(values,minimum)}
    latency['client_round_trip']={'n':len(rows),'p95_ms':percentile([r['client_ms'] for r in rows],minimum)}
    rates={'service_error_rate':{'numerator':errors,'denominator':n,'value':errors/n if n>=minimum else None},'client_error_rate':{'numerator':client_errors,'denominator':n,'value':client_errors/n if n>=minimum else None}}
    decisions={}
    for name,value in rates.items():
        actual=value['value'];limit=plan['thresholds'][name+'_max']
        decisions[name]={'threshold':limit,'observed':actual,'state':'unevaluable' if actual is None else ('breach' if actual>limit else 'clear')}
    for name,value in latency.items():
        actual=value['p95_ms'];limit=plan['thresholds'][name+'_p95_ms_max']
        decisions[name+'_p95_ms']={'threshold':limit,'observed':actual,'state':'unevaluable' if actual is None else ('breach' if actual>limit else 'clear')}
    return {'attempts':n,'successful_http200':len(successful),'empty_results':sum(r['response']['candidate_count']==0 for r in successful),'rates':rates,'latency':latency,'alert_decisions':decisions,'minimum_count':minimum,'percentile_method':plan['metrics']['percentile']}
