"""Summarize recorded experiment results without images or model downloads."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds',type=int,nargs='+',default=list(range(620,625)))
    ap.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'reference_results')
    a=ap.parse_args()
    df=pd.read_csv(a.results/'main.csv')
    keep=(df['mode']=='test') & (df.stage=='final') & df.seed.isin(a.seeds) & (df.k>0)
    result=df[keep].groupby(['ds','k']).acc.agg(['mean','std']).round(2)
    print('Recorded accuracy (%); mean and sample standard deviation:')
    print(result.to_string())
    print('\nThese are archived experimental outputs, not a new evaluation.')


if __name__=='__main__':
    main()
