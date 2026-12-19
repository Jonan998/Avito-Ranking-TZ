"""Проверка поправки v16 по результатам запуска с --validate без повторного подбора модели."""
from pathlib import Path
import sys
import numpy as np
import polars as pl
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rerank.bands import detect, penalty
from src.models import split
from src.metric import evaluate

def category_audit(root):
    # День 0 входит во все обучающие выборки. Учитываем и выдачи без действий.
    d = pl.read_csv(root / 'train.csv.gz', columns=['day','search_id','item_id','category','pctr'],
                    schema_overrides={'search_id': pl.String, 'item_id': pl.String})
    d = d.filter(pl.col('day') == 0).sort('search_id', 'item_id')
    g = d['search_id'].rle().struct.field('len').to_numpy().astype(int)
    cat = d['category'].to_numpy()[g.cumsum()-g]
    mixed, _ = detect(g, d['pctr'])
    for k in np.unique(cat):
        take = cat == k
        if take.sum() >= 100 and mixed[take].mean() >= .10:
            print(f'Day 0 category {k}   mixed={mixed[take].sum()} / {take.sum()}')

def report():
    rows = pl.read_parquet('train_rows.parquet', columns=['query','pctr'])
    cat = pl.read_parquet('positive.parquet', columns=['category'])['category'].to_numpy()
    diffs, phrases, parts = [], [], []
    for name in ('check','dev'):
        _, va, _, g, y, _, days = split(name)
        start = g.cumsum()-g
        valid = rows.filter(va)
        v = np.load(name+'_validation.npz')['v15']
        shift = penalty(g, valid['pctr'], cat[va])
        eligible = np.maximum.reduceat(shift, start) > 0
        by_day = days[va][start]
        print('Days, searches, eligible, baseline, v16, delta')
        scores = np.stack([evaluate(g, y[va], v-weight*shift)
                           for weight in [0., 0.5, 1., 1.5, 2.]])
        for day in np.unique(by_day):
            take = by_day == day
            old, new = scores[[0,2]][:,take].mean(axis=1)
            print(f'{day} {take.sum()} {eligible[take].sum()} {old:.8f} {new:.8f} {new-old:+.8f}')
        parts.append(scores)
        diffs.append(scores[2]-scores[0])
        phrases.extend(' '.join(t.casefold().replace('ё','е').split())
                       for t in valid['query'].fill_null('').gather(start))
    scores = np.concatenate(parts,axis=1)
    delta = np.concatenate(diffs)
    print('Overall NDCG at offsets 0, 0.5, 1, 1.5, 2:', scores.mean(axis=1).round(8))
    _, idx, counts = np.unique(phrases, return_inverse=True, return_counts=True)
    total = np.bincount(idx, weights=delta)
    means = total / counts
    se = np.linalg.norm(total - counts*delta.mean()) * np.sqrt(len(counts)/(len(counts)-1)) / len(delta)
    print(f'Delta {delta.mean():+.8f}   query-cluster SE {se:.8f}   equal-query delta {means.mean():+.8f}')
    print('Wins, losses, ties:', (delta>0).sum(), (delta<0).sum(), (delta==0).sum())
    print('Zero to positive, positive to zero:', ((scores[0]==0)&(scores[2]>0)).sum(),
          ((scores[0]>0)&(scores[2]==0)).sum())
    rows = pl.read_parquet('test_rows.parquet', columns=['search_id','pctr'])
    cat = pl.read_parquet('test_x.parquet', columns=['category'])['category']
    sizes = rows['search_id'].rle().struct.field('len').to_numpy().astype(int)
    shift = penalty(sizes,rows['pctr'],cat)
    print('Test eligible:', int(np.maximum.reduceat(shift,sizes.cumsum()-sizes).sum()),
          'of', len(sizes), 'searches, modified scores:', int(shift.sum()))

if __name__ == '__main__':
    category_audit(Path(sys.argv[1]))
    report()
