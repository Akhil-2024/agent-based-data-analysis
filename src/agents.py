"""Supervisor graph: plan → validate → execute → verify/report, with bounded repair."""
from dataclasses import asdict
from time import perf_counter
from typing import TypedDict, Any
from src.planner import forbidden, local_plan, llm_plan, validate
from src.tools import run_tool, clean

class State(TypedDict, total=False):
    question: str
    frame: Any
    mode: str
    plan: Any
    confidence: float
    trace: list
    error: str
    result: dict
    repaired: bool
    status: str

def event(s, agent, status, detail):
    return [*s.get('trace',[]), {'agent':agent,'status':status,'detail':detail}]

def planning(s):
    q=s['question']
    if not isinstance(q,str) or not q.strip() or len(q)>500 or forbidden(q):
        return {'error':'Question rejected: empty, too long, or requests unsafe operations.',
                'trace':event(s,'Supervisor','blocked','Input policy rejected the request.')}
    try:
        p,confidence=(llm_plan(q,s['frame']) if s['mode']=='llm' else local_plan(q,s['frame'],s['mode']=='baseline',s['mode']=='ml_only'))
        return {'plan':p,'confidence':confidence,'trace':event(s,'Planner','ok',f'Proposed {p.intent} plan.')}
    except Exception as e:
        # Remote errors can include sensitive request metadata; do not expose them.
        detail='LLM planner unavailable or returned invalid JSON.' if s['mode']=='llm' else str(e)
        return {'error':detail,'trace':event(s,'Planner','failed',detail)}

def validation(s):
    if s.get('error'): return {}
    try:
        validate(s['plan'],s['frame'])
        return {'trace':event(s,'Validator','ok','Intent, schema, types and bounds validated.')}
    except (ValueError,TypeError) as e:
        return {'error':str(e),'trace':event(s,'Validator','failed',str(e))}

def repair(s):
    if s['mode']!='llm' or s.get('repaired') or forbidden(s['question']): return {}
    try:
        p,conf=local_plan(s['question'],s['frame'])
        validate(p,s['frame'])
        return {'plan':p,'confidence':conf,'error':'','repaired':True,'trace':event(s,'Repair','ok','Recovered using local schema-grounded planner.')}
    except (ValueError,TypeError) as e:
        return {'repaired':True,'trace':event(s,'Repair','failed',str(e))}

def execution(s):
    if s.get('error'): return {}
    try:
        r=run_tool(s['plan'],s['frame'])
        return {'result':r,'trace':event(s,'Analysis tool','ok','Computed results using SQLite or deterministic statistics.')}
    except (ValueError,TypeError,ArithmeticError) as e:
        return {'error':str(e),'trace':event(s,'Analysis tool','failed',str(e))}
    except Exception:
        return {'error':'Analysis could not be completed for the selected data.','trace':event(s,'Analysis tool','failed','Tool execution failed.')}

def report(s):
    if s.get('error'):
        return {'status':'rejected','trace':event(s,'Reporter','abstained','No unverified answer produced.')}
    table=s['result']['table']
    if not table:
        return {'error':'No matching observations.','status':'rejected','trace':event(s,'Reporter','abstained','Empty result.')}
    plan=s['plan']; first=table[0]
    def f(x): return 'unavailable' if x is None else f'{x:.5g}' if isinstance(x,float) else str(x)
    if plan.intent=='count': answer=f"The dataset contains {first['row_count']} rows."
    elif plan.intent=='summary': answer=f"{plan.columns[0]}: mean {f(first['mean'])}, median {f(first['median'])}, sample SD {f(first['std'])}, n={first['n']}."
    elif plan.intent=='correlation': answer=f"Pearson r = {f(first['pearson_r'])} (n={first['n']}; p={f(first['p_value'])}). Association is not causation."
    elif plan.intent=='test':
        answer=f"Welch test: mean difference {f(first['mean_difference'])}, p={f(first['p_value'])}, 95% CI [{f(first['ci95_low'])}, {f(first['ci95_high'])}]."
    elif plan.intent=='group': answer=f"Computed {plan.agg} for {len(table)} groups; see the table for values."
    elif plan.intent=='top': answer=f"Returned {len(table)} ranked observations, ordered by {plan.columns[0]}."
    else: answer=f"Profiled {len(table)} columns, including missing and unique values."
    return {'status':'ok','result':{**s['result'],'answer':answer},'trace':event(s,'Reporter','ok','Report generated solely from computed evidence.')}

def native_graph(s):
    for node in (planning,validation):
        s.update(node(s))
    if s.get('error') and s['mode']=='llm' and not forbidden(s['question']):
        s.update(repair(s))
    for node in (execution,report): s.update(node(s))
    return s

def langgraph_graph(s):
    from langgraph.graph import StateGraph, START, END
    graph=StateGraph(State)
    for name, fn in [('plan',planning),('validate',validation),('repair',repair),('execute',execution),('report',report)]:
        graph.add_node(name,fn)
    graph.add_edge(START,'plan'); graph.add_edge('plan','validate')
    graph.add_conditional_edges('validate',lambda x:'repair' if x.get('error') and x['mode']=='llm' and not forbidden(x['question']) else 'execute',{'repair':'repair','execute':'execute'})
    graph.add_edge('repair','execute'); graph.add_edge('execute','report'); graph.add_edge('report',END)
    return graph.compile().invoke(s)

def analyze(question,frame,mode='local',engine='native'):
    if mode not in ('local','baseline','llm','ml_only'): raise ValueError("Invalid planner mode.")
    if engine not in ('native','langgraph'): raise ValueError("Invalid graph engine.")
    start=perf_counter()
    state={'question':question,'frame':frame,'mode':mode,'trace':[]}
    state=(langgraph_graph(state) if engine=='langgraph' else native_graph(state))
    return clean({'status':state['status'],'question':question,'mode':mode,'engine':engine,
      'plan':asdict(state['plan']) if 'plan' in state else None,'confidence':state.get('confidence'),
      'trace':state['trace'],'error':state.get('error') or None,'repaired':state.get('repaired',False),
      'result':state.get('result') if state['status']=='ok' else None,'latency_ms':round((perf_counter()-start)*1000,2)})
