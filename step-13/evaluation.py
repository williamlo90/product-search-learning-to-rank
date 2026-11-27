"""Known-relevant recall and judgment coverage; unjudged products stay unknown."""
import numpy as np
import pandas as pd

def evaluate(queries,rankings,qrels,catalog_ids,split,method):
    known={int(qid):dict(zip(rows.product_id,rows.esci_label)) for qid,rows in qrels.groupby('query_id',sort=False)}
    catalog_set=set(catalog_ids);records=[];coverage=[]
    for row in queries.itertuples(index=False):
        labels=known.get(int(row.query_id),{});head=rankings.get(int(row.query_id),[])
        coverage.append({'split':split,'method':method,'query_id':int(row.query_id),'k':50,'returned':len(head),'judged_returned':sum(p in labels for p in head),'unjudged_returned':sum(p not in labels for p in head)})
        for definition,positive in [('exact',{'E'}),('exact_or_substitute',{'E','S'})]:
            relevant={p for p,label in labels.items() if label in positive};indexed=relevant & catalog_set
            for k in [10,20,50]:
                hits=len(relevant & set(head[:k]));records.append({'split':split,'method':method,'query_id':int(row.query_id),'relevance':definition,'k':k,'known_relevant':len(relevant),'indexed_relevant':len(indexed),'hits':hits,'recall':hits/len(relevant) if relevant else np.nan,'indexed_recall':hits/len(indexed) if indexed else np.nan,'returned':len(head[:k]),'judged_returned':sum(p in labels for p in head[:k]),'unjudged_returned':sum(p not in labels for p in head[:k])})
    per=pd.DataFrame(records);cover=pd.DataFrame(coverage);summary=[]
    for (definition,k),group in per.groupby(['relevance','k'],sort=True):
        positive=group[group.known_relevant>0];available=group[group.indexed_relevant>0]
        summary.append({'split':split,'method':method,'relevance':definition,'k':int(k),'queries':len(group),'positive_queries':len(positive),'no_positive_queries':len(group)-len(positive),'known_relevant':int(group.known_relevant.sum()),'indexed_relevant':int(group.indexed_relevant.sum()),'hits':int(group.hits.sum()),'macro_recall':float(positive.recall.mean()),'micro_recall':float(group.hits.sum()/group.known_relevant.sum()),'known_positive_catalog_coverage':float(group.indexed_relevant.sum()/group.known_relevant.sum()),'queries_with_indexed_positive':len(available),'mean_returned':float(group.returned.mean()),'judged_returned':int(group.judged_returned.sum()),'unjudged_returned':int(group.unjudged_returned.sum())})
    return per,cover,summary
