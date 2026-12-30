"""Command-line interface for reproducible queries."""
import argparse
import json
from pathlib import Path
from src.data import wine, load_csv
from src.agents import analyze

def main():
    parser=argparse.ArgumentParser(description='Agentic AI data analysis')
    parser.add_argument('question')
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--mode',choices=['local','baseline','ml_only','llm'],default='local')
    parser.add_argument('--engine',choices=['native','langgraph'],default='langgraph')
    args=parser.parse_args()
    frame=load_csv(args.csv.read_text(encoding='utf-8-sig')) if args.csv else wine()
    print(json.dumps(analyze(args.question,frame,args.mode,args.engine),indent=2))

if __name__=='__main__': main()
