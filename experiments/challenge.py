"""Exploratory paraphrase/ambiguity challenge: intentionally not used for tuning."""
import json
from pathlib import Path
from src.agents import analyze
from src.data import wine

CASES=[
 ("What's the typical alcohol reading?",'summary'),
 ("How does alcohol vary among cultivars?",'group'),
 ("Which cultivar has the greatest average alcohol?",'reject'), # superlative of group means not implemented
 ("Is there a link between magnesium and proline?",'correlation'),
 ("How many cultivars are there?",'reject'), # distinct count not implemented
 ("List the five lightest observations by proline",'top'),
 ("Report the median of malic acid",'summary'),
 ("Do class_0 and class_2 differ in mean alcohol by cultivar?",'test'),
 ("Give the mean of ash and alcohol",'reject'), # single measure summaries only
 ("Compute correlation between alcohol and proline where cultivar is class_2",'reject'),
 ("Compare mean hue across cultivar",'group'),
 ("Provide the number of records in this dataset",'count'),
]
def main():
    data=wine()
    rows=[]
    for q,expected in CASES:
        r=analyze(q,data)
        actual='reject' if r['status']!='ok' else r['plan']['intent']
        rows.append({'question':q,'expected':expected,'actual':actual,'correct':expected==actual,'error':r['error']})
    output={'method':'Intent/rejection only, not numerical accuracy; exploratory human-curated challenge','correct':sum(x['correct'] for x in rows),'total':len(rows),'records':rows}
    Path(__file__).with_name('challenge_results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))
if __name__=='__main__': main()
