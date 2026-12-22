"""Deterministic, bounded analytical tools. SQL is compiled from validated plans."""
import sqlite3
import math
import numpy as np
import pandas as pd
from scipy import stats

def quote(c):
    return '"' + c.replace('"','""') + '"'

def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(x) for x in value]
    if isinstance(value,np.generic): return clean(value.item())
    if value is pd.NA or (isinstance(value,float) and not math.isfinite(value)): return None
    return value

def rows(frame):
    return clean(frame.to_dict(orient='records'))

def execute_sql(frame,sql,params=()):
    with sqlite3.connect(':memory:') as connection:
        frame.to_sql('data',connection,index=False)
        connection.execute('PRAGMA query_only=ON')
        allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION}
        connection.set_authorizer(lambda action,*args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        calls=[0]
        def progress():
            calls[0]+=1
            return int(calls[0]>10_000)
        connection.set_progress_handler(progress,1000)
        result=pd.read_sql_query(sql,connection,params=params)
    return rows(result)

def run_tool(plan,frame):
    i=plan.intent
    c=plan.columns[0] if plan.columns else None
    g=plan.group
    sql=None
    chart=None
    notes=[]
    if i=='count':
        sql='SELECT COUNT(*) AS row_count FROM data'
        table=execute_sql(frame,sql)
    elif i=='profile':
        table=[{'column':x,'dtype':str(frame[x].dtype),'missing':int(frame[x].isna().sum()),'unique':int(frame[x].nunique())} for x in frame]
    elif i=='summary':
        s=frame[c].dropna()
        if not len(s): raise ValueError("Selected column contains no numeric observations.")
        table=[{'column':c,'n':len(s),'missing':int(frame[c].isna().sum()),'mean':s.mean(),'median':s.median(),'std':s.std(ddof=1),'min':s.min(),'max':s.max(),'q1':s.quantile(.25),'q3':s.quantile(.75)}]
        counts,edges=np.histogram(s.astype(float),bins=min(12,max(1,int(np.sqrt(len(s))))))
        chart={'kind':'bar','title':f'Distribution of {c}','labels':[f'{a:.3g}–{b:.3g}' for a,b in zip(edges,edges[1:])],'values':counts.tolist()}
        notes.append('Sample standard deviation uses n−1; missing observations excluded.')
    elif i=='group':
        if plan.agg=='median':
            table=rows(frame.groupby(g,dropna=True,sort=True)[c].median().reset_index(name='value'))
        else:
            expr='COUNT(*)' if plan.agg=='count' else f'{ {"mean":"AVG","sum":"SUM"}[plan.agg] }({quote(c)})'
            sql=f'SELECT {quote(g)} AS group_label, {expr} AS value FROM data WHERE {quote(g)} IS NOT NULL GROUP BY {quote(g)} ORDER BY {quote(g)} LIMIT 501'
            table=execute_sql(frame,sql)
        if plan.agg=='median': table=[{'group_label':x[g],'value':x['value']} for x in table]
        if len(table)>500: raise ValueError("Too many groups; choose a lower-cardinality column.")
        chart={'kind':'bar','title':f'{plan.agg} by {g}','labels':[str(x['group_label']) for x in table[:30]],'values':[x['value'] for x in table[:30]]}
        if len(table)>30: notes.append('Chart shows first 30 groups; table contains all groups.')
        notes.append('Null group labels are excluded; numeric aggregates ignore missing values.')
    elif i=='top':
        selected=[c]+([g] if g else [])
        sql=f'SELECT '+', '.join(map(quote,selected))+f' FROM data WHERE {quote(c)} IS NOT NULL ORDER BY {quote(c)} '+('DESC' if plan.descending else 'ASC')+', rowid ASC LIMIT ?'
        table=execute_sql(frame,sql,(plan.limit,))
        chart={'kind':'bar','title':f'Ranked {c}','labels':[str(j+1) for j in range(len(table))],'values':[x[c] for x in table]}
        notes.append(f'LIMIT parameter = {plan.limit}; ties use original row order.')
    elif i=='correlation':
        a,b=plan.columns
        pair=frame[[a,b]].dropna()
        if len(pair)<3 or pair[a].nunique()<2 or pair[b].nunique()<2: raise ValueError("Correlation requires at least three paired observations and two nonconstant variables.")
        r,p=stats.pearsonr(pair[a],pair[b])
        table=[{'x':a,'y':b,'n':len(pair),'pearson_r':r,'p_value':p}]
        points=pair.iloc[np.linspace(0,len(pair)-1,min(400,len(pair)),dtype=int)]
        chart={'kind':'scatter','title':f'{a} vs {b}','x_label':a,'y_label':b,'x':points[a].tolist(),'y':points[b].tolist()}
        notes.append('Pearson r measures linear association, not causality. P-value assumes independent paired observations.')
    elif i=='test':
        a,b=plan.groups
        x=frame.loc[frame[g].astype(str)==a,c].dropna().astype(float)
        y=frame.loc[frame[g].astype(str)==b,c].dropna().astype(float)
        if min(len(x),len(y))<2 or (x.var()==0 and y.var()==0): raise ValueError("Welch test requires at least two observations per group and nonzero variance in at least one group.")
        t,p=stats.ttest_ind(x,y,equal_var=False)
        interval=stats.ttest_ind(x,y,equal_var=False).confidence_interval()
        table=[{'group_a':a,'group_b':b,'n_a':len(x),'n_b':len(y),'mean_a':x.mean(),'mean_b':y.mean(),'mean_difference':x.mean()-y.mean(),'t_statistic':t,'p_value':p,'ci95_low':interval.low,'ci95_high':interval.high}]
        chart={'kind':'bar','title':f'Mean {c} by group','labels':[a,b],'values':[x.mean(),y.mean()]}
        notes.append('Two-sided Welch test; assumes independent samples. A small p-value is not proof of causation or practical importance; no multiple-testing correction.')
    else: raise ValueError("Unknown intent.")
    return clean({'table':table,'sql':sql,'chart':chart,'notes':notes})
