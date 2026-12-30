"""Supervisor graph: plan → validate → execute → verify/report, with bounded repair."""
from dataclasses import asdict
from time import perf_counter
from typing import Any
from typing_extensions import TypedDict
from functools import lru_cache
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph, START, END
from src.planner import forbidden, local_plan, llm_plan, validate, reject_unsupported_scope
from src.tools import clean
from src.langchain_agents import execute_plan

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
    blocked: bool
    planner_used: str
    selected_tool: str

def event(s, agent, status, detail):
    return [*s.get('trace',[]), {'agent':agent,'status':status,'detail':detail}]

def input_policy(s):
    q=s['question']
    if not isinstance(q,str) or not q.strip() or len(q)>500 or forbidden(q):
        return {'blocked':True,'error':'Question rejected: empty, too long, or requests unsafe operations.',
                'trace':event(s,'Supervisor','blocked','Input policy rejected the request.')}
    try:
        reject_unsupported_scope(q)
    except ValueError as e:
        return {'blocked':True,'error':str(e),'trace':event(s,'Supervisor','blocked',str(e))}
    return {'blocked':False,'trace':event(s,'Supervisor','ok','Input policy accepted the request.')}

def planning(s):
    q=s['question']
    try:
        p,confidence=(llm_plan(q,s['frame']) if s['mode']=='llm' else local_plan(q,s['frame'],s['mode']=='baseline',s['mode']=='ml_only'))
        source='langchain_llm' if s['mode']=='llm' else s['mode']
        return {'plan':p,'confidence':confidence,'planner_used':source,'trace':event(s,'Planner','ok',f'{source}: proposed {p.intent} plan.')}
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
    if s['mode']!='llm' or s.get('repaired') or s.get('blocked'): return {}
    try:
        p,conf=local_plan(s['question'],s['frame'])
        return {'plan':p,'confidence':conf,'error':'','repaired':True,'planner_used':'local_fallback','trace':event(s,'Repair','ok','Proposed local schema-grounded fallback; revalidating.')}
    except (ValueError,TypeError) as e:
        return {'repaired':True,'trace':event(s,'Repair','failed',str(e))}

def execution(s):
    if s.get('error'): return {}
    try:
        r,name=execute_plan(s['plan'],s['frame'])
        return {'result':r,'selected_tool':name,'trace':event(s,'Analysis tool','ok',f'LangChain tool {name} computed local evidence.')}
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

def after_policy(s):
    return 'report' if s.get('blocked') else 'plan'

def after_validation(s):
    if not s.get('error'):
        return 'execute'
    if s['mode']=='llm' and not s.get('repaired') and not s.get('blocked'):
        return 'repair'
    return 'report'

def native_graph(s):
    """Reference Python orchestrator, using the same nodes as LangGraph."""
    s.update(input_policy(s))
    if not s.get('blocked'):
        s.update(planning(s))
        s.update(validation(s))
        if after_validation(s)=='repair':
            s.update(repair(s))
            s.update(validation(s))
        if after_validation(s)=='execute':
            s.update(execution(s))
    s.update(report(s))
    return s

@lru_cache(maxsize=1)
def compiled_graph():
    """Build the actual LangGraph StateGraph once; each invocation has fresh state."""
    graph=StateGraph(State)
    for name, fn in [('policy',input_policy),('plan',planning),('validate',validation),
                     ('repair',repair),('execute',execution)]:
        graph.add_node(name,fn)
    # A LangChain runnable produces the evidence-only report, with no external LLM.
    graph.add_node('report',RunnableLambda(report))
    graph.add_edge(START,'policy')
    graph.add_conditional_edges('policy',after_policy,{'plan':'plan','report':'report'})
    graph.add_edge('plan','validate')
    graph.add_conditional_edges('validate',after_validation,
                                {'repair':'repair','execute':'execute','report':'report'})
    graph.add_edge('repair','validate')
    graph.add_edge('execute','report')
    graph.add_edge('report',END)
    return graph.compile()

def langgraph_graph(s):
    return compiled_graph().invoke(s,config={'recursion_limit':12})

def analyze(question,frame,mode='local',engine='langgraph'):
    if mode not in ('local','baseline','llm','ml_only'): raise ValueError("Invalid planner mode.")
    if engine not in ('native','langgraph'): raise ValueError("Invalid graph engine.")
    start=perf_counter()
    state={'question':question,'frame':frame,'mode':mode,'trace':[]}
    state=(langgraph_graph(state) if engine=='langgraph' else native_graph(state))
    return clean({'status':state['status'],'question':question,'mode':mode,'engine':engine,
      'plan':asdict(state['plan']) if 'plan' in state else None,'confidence':state.get('confidence'),
      'planner_used':state.get('planner_used'),'selected_tool':state.get('selected_tool'),
      'trace':state['trace'],'error':state.get('error') or None,'repaired':state.get('repaired',False),
      'result':state.get('result') if state['status']=='ok' else None,'latency_ms':round((perf_counter()-start)*1000,2)})
