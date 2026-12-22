from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Literal
from src.data import wine,load_csv,schema
from src.agents import analyze

app=FastAPI(title='Agent-Based AI System for Automated Data Analysis',version='1.0.0')

class Request(BaseModel):
    question: str=Field(min_length=1,max_length=500)
    csv: str|None=Field(default=None,max_length=2_000_000)
    mode: Literal['local','baseline','llm']='local'
    engine: Literal['native','langgraph']='native'

@app.get('/',response_class=HTMLResponse)
def home():
    return (Path(__file__).parent/'index.html').read_text()

@app.get('/health')
def health():
    return {'status':'ok'}

@app.get('/dataset')
def dataset():
    frame=wine()
    return {'source':'UCI Wine Recognition (via scikit-learn)','rows':len(frame),'columns':schema(frame)}

@app.post('/analyze')
def endpoint(req:Request):
    try:
        frame=load_csv(req.csv) if req.csv is not None else wine()
        return analyze(req.question,frame,req.mode,req.engine)
    except ImportError as e:
        raise HTTPException(400,'Optional graph engine not installed. Install requirements-graph.txt.') from e
    except ValueError as e:
        raise HTTPException(400,str(e)) from e
