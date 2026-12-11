"""Join results/published.csv with reproduced numbers and flag |diff| > 0.02.
Fill the 'Reproduced' column of results/comparison.csv (by hand or from eval_raw), then run:
  python scripts/compare.py
"""
import csv, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pub = {(r['Method'], r['Split'], r['Metric']): r['Published']
       for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'published.csv')))}
path = os.path.join(ROOT, 'results', 'comparison.csv')
rows = list(csv.DictReader(open(path)))
for r in rows:
    r['Published'] = pub.get((r['Method'], r['Split'], r['Metric']), r['Published'])
    try:
        d = float(r['Reproduced']) - float(r['Published'])
        r['Diff'] = f'{d:+.3f}'; r['Flag_gt_0.02'] = 'YES' if abs(d) > 0.02 else ''
    except ValueError:
        pass
with open(path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['Method'], r['Split'], r['Metric'], r['Published'], r['Reproduced'], r['Diff'], r['Flag_gt_0.02'])
