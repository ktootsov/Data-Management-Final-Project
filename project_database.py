"""SQLite schema, SQL feature construction, and fixed-model error diagnostics.
Run from the SEC-Project directory. Does not download data or fit models.
"""
from pathlib import Path
import sqlite3
from datetime import time as clock_time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix

ITEMS = ['2.02', '5.02', '7.01', '8.01', '9.01']
MARKET = ['previous_return', 'momentum_5d', 'momentum_20d', 'volatility_5d', 'volatility_20d', 'previous_volume', 'relative_volume']
BASE = ['date','close','high','low','open','volume','ticker','daily_return',*MARKET,'target']
SEC = ['filing_count', *['item_'+x.replace('.','_') for x in ITEMS], 'mean_sentiment','mean_sentiment_strength','mean_positive','mean_negative','mean_neutral','has_filing']
FINAL = BASE + SEC + ['absolute_return']
DDL = '''
CREATE TABLE companies(ticker TEXT PRIMARY KEY NOT NULL, cik TEXT NOT NULL UNIQUE);
CREATE TABLE prices(ticker TEXT NOT NULL REFERENCES companies(ticker), date TEXT NOT NULL,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume INTEGER NOT NULL,
    PRIMARY KEY(ticker,date));
CREATE TABLE filings(accession TEXT PRIMARY KEY NOT NULL, ticker TEXT NOT NULL, effective_date TEXT NOT NULL,
    accepted_utc TEXT NOT NULL, filing_date TEXT NOT NULL, primary_document TEXT NOT NULL,
    FOREIGN KEY(ticker,effective_date) REFERENCES prices(ticker,date));
CREATE TABLE filing_items(accession TEXT NOT NULL REFERENCES filings(accession), item_code TEXT NOT NULL,
    PRIMARY KEY(accession,item_code));
CREATE TABLE sentiment(accession TEXT PRIMARY KEY NOT NULL REFERENCES filings(accession),
    positive REAL NOT NULL CHECK(positive BETWEEN 0 AND 1), negative REAL NOT NULL CHECK(negative BETWEEN 0 AND 1),
    neutral REAL NOT NULL CHECK(neutral BETWEEN 0 AND 1), sentiment_score REAL NOT NULL,
    sentiment_strength REAL NOT NULL, num_chunks INTEGER NOT NULL, original_length INTEGER NOT NULL, cleaned_length INTEGER NOT NULL);
CREATE TABLE market_features(ticker TEXT NOT NULL, date TEXT NOT NULL, daily_return REAL NOT NULL,
    previous_return REAL NOT NULL, momentum_5d REAL NOT NULL, momentum_20d REAL NOT NULL,
    volatility_5d REAL NOT NULL, volatility_20d REAL NOT NULL, previous_volume REAL NOT NULL,
    relative_volume REAL NOT NULL, target INTEGER NOT NULL CHECK(target IN (0,1)),
    PRIMARY KEY(ticker,date), FOREIGN KEY(ticker,date) REFERENCES prices(ticker,date));
CREATE INDEX idx_filings_ticker_date ON filings(ticker,effective_date);
CREATE INDEX idx_items_code ON filing_items(item_code);
CREATE VIEW daily_sec AS
WITH flags AS (
    SELECT accession,
        MAX(CASE WHEN item_code='2.02' THEN 1 ELSE 0 END) AS item_2_02,
        MAX(CASE WHEN item_code='5.02' THEN 1 ELSE 0 END) AS item_5_02,
        MAX(CASE WHEN item_code='7.01' THEN 1 ELSE 0 END) AS item_7_01,
        MAX(CASE WHEN item_code='8.01' THEN 1 ELSE 0 END) AS item_8_01,
        MAX(CASE WHEN item_code='9.01' THEN 1 ELSE 0 END) AS item_9_01
    FROM filing_items GROUP BY accession
)
SELECT f.ticker, f.effective_date AS date, COUNT(*) AS filing_count,
    SUM(COALESCE(i.item_2_02,0)) AS item_2_02, SUM(COALESCE(i.item_5_02,0)) AS item_5_02,
    SUM(COALESCE(i.item_7_01,0)) AS item_7_01, SUM(COALESCE(i.item_8_01,0)) AS item_8_01,
    SUM(COALESCE(i.item_9_01,0)) AS item_9_01,
    AVG(s.sentiment_score) AS mean_sentiment, AVG(s.sentiment_strength) AS mean_sentiment_strength,
    AVG(s.positive) AS mean_positive, AVG(s.negative) AS mean_negative, AVG(s.neutral) AS mean_neutral
FROM filings f JOIN sentiment s ON s.accession=f.accession
LEFT JOIN flags i ON i.accession=f.accession GROUP BY f.ticker,f.effective_date;
'''
VIEW = '''CREATE VIEW modeling_data AS SELECT p.date,p.close,p.high,p.low,p.open,p.volume,p.ticker,
    m.daily_return,m.previous_return,m.momentum_5d,m.momentum_20d,m.volatility_5d,m.volatility_20d,
    m.previous_volume,m.relative_volume,m.target,
''' + ',\n'.join('    COALESCE(d.'+c+',0) AS '+c for c in SEC if c!='has_filing') + ''',
    CASE WHEN COALESCE(d.filing_count,0)>0 THEN 1 ELSE 0 END AS has_filing,
    ABS(m.daily_return)*100 AS absolute_return
FROM market_features m JOIN prices p ON p.ticker=m.ticker AND p.date=m.date
LEFT JOIN daily_sec d ON d.ticker=m.ticker AND d.date=m.date;
'''
PRED_DDL = '''CREATE TABLE selected_predictions(ticker TEXT NOT NULL,date TEXT NOT NULL,
    probability_up REAL NOT NULL CHECK(probability_up BETWEEN 0 AND 1), predicted_magnitude REAL NOT NULL,
    PRIMARY KEY(ticker,date), FOREIGN KEY(ticker,date) REFERENCES market_features(ticker,date));'''
ERR_VIEW = '''CREATE VIEW prediction_errors AS SELECT p.ticker,p.date,m.has_filing,m.target,m.absolute_return,
    p.probability_up,p.predicted_magnitude,
    CASE WHEN p.probability_up>0.5 THEN 1 ELSE 0 END AS predicted_direction,
    ABS(m.absolute_return-p.predicted_magnitude) AS magnitude_error
FROM selected_predictions p JOIN modeling_data m ON p.ticker=m.ticker AND p.date=m.date;'''

def iso(series):
    return pd.to_datetime(series).dt.strftime('%Y-%m-%d')

def build_database(stocks, filings, model_data, reference=None, path='data/sec_project_relational.db'):
    """Use fixed inputs and recreate a separate DB atomically; return SQL-built features."""
    p=stocks.copy(); f=filings.copy(); m=model_data.copy()
    p['date']=iso(p['date']); m['date']=iso(m['date']); f['effective_date']=iso(f['effective_date'])
    assert f['effective_date'].notna().all(), 'Unmatched filing dates'
    # Audit the information cutoff, including DST and weekends.
    accepted=pd.to_datetime(f['acceptanceDateTime'],utc=True)
    cutoffs=(pd.to_datetime(f['effective_date'])+pd.Timedelta(hours=9,minutes=15)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    assert (accepted<=cutoffs).all(), 'Filing after its assigned prediction cutoff'
    dates=pd.DatetimeIndex(pd.to_datetime(p['date'].unique())).sort_values()
    local=accepted.dt.tz_convert('America/New_York')
    candidate=local.dt.tz_localize(None).dt.normalize()+pd.to_timedelta((local.dt.time > clock_time(9,15)).astype(int),unit='D')
    idx=dates.searchsorted(candidate)
    assert (idx<len(dates)).all() and np.array_equal(dates[idx].strftime('%Y-%m-%d'), f['effective_date'].to_numpy()), 'Incorrect effective date'
    companies=f[['ticker','cik']].drop_duplicates().copy(); companies['cik']=companies['cik'].astype(str).str.zfill(10)
    assert set(companies.ticker)==set(p.ticker)
    raw=pd.DataFrame({'accession':f['accessionNumber'],'ticker':f['ticker'],'effective_date':f['effective_date'], 'accepted_utc':accepted.astype(str),'filing_date':iso(f['filingDate']),'primary_document':f['primaryDocument']})
    items=pd.DataFrame([(a,x.strip()) for a, codes in zip(f['accessionNumber'],f['items'].fillna('')) for x in str(codes).split(',') if x.strip()],columns=['accession','item_code']).drop_duplicates()
    scores=f[['accessionNumber','positive','negative','neutral','sentiment_score','sentiment_strength','num_chunks','original_length','cleaned_length']].rename(columns={'accessionNumber':'accession'})
    market=m[['ticker','date','daily_return',*MARKET,'target']]
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.building.db')
    if tmp.exists(): tmp.unlink()
    try:
        with sqlite3.connect(tmp) as db:
            db.execute('PRAGMA foreign_keys=ON'); db.executescript(DDL+VIEW+PRED_DDL+ERR_VIEW)
            for table,frame in [('companies',companies),('prices',p[['ticker','date','open','high','low','close','volume']]),('filings',raw),('filing_items',items),('sentiment',scores),('market_features',market)]:
                assert not frame.isna().any().any(), f'Missing values: {table}'
                frame.to_sql(table,db,if_exists='append',index=False)
            assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
            assert db.execute('PRAGMA foreign_key_check').fetchall()==[]
            data=pd.read_sql_query('SELECT * FROM modeling_data ORDER BY date,ticker',db,parse_dates=['date'])
            assert len(data)==len(m) and not data.isna().any().any()
            if reference is not None:
                expected=reference[FINAL].copy(); expected['date']=pd.to_datetime(expected['date']); expected=expected.sort_values(['date','ticker']).reset_index(drop=True)
                pd.testing.assert_frame_equal(data[FINAL],expected,check_dtype=False,rtol=1e-9,atol=1e-10)
            print('Database integrity and foreign-key checks passed.')
            for table in ['companies','prices','filings','filing_items','sentiment','market_features','daily_sec','modeling_data']:
                print(f'{table}: {db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]} rows')
    except Exception:
        tmp.unlink(missing_ok=True); raise
    finally:
        if 'db' in locals(): db.close()
    tmp.replace(path)
    if reference is not None: print('SQL/Pandas feature parity passed.')
    return data[FINAL]

def error_analysis(predictions, final_data, path='data/sec_project_relational.db', results_dir='results', direction_key=('Random Forest','Market + SEC + Sentiment'), magnitude_key=('Ridge Regression','Market + SEC')):
    """Diagnostics for the validation-selected models; no new fitting or model selection."""
    def column(prefix,key):
        return prefix+'_'+'_'.join(x.lower().replace(' ','_').replace('+','plus') for x in key)
    dcol=column('direction',direction_key)
    mcol=column('magnitude',magnitude_key)
    p=predictions[['ticker','date',dcol,mcol]].rename(columns={dcol:'probability_up',mcol:'predicted_magnitude'}).copy(); p['date']=iso(p['date'])
    assert len(p)==3000 and not p.duplicated(['ticker','date']).any()
    results=Path(results_dir); results.mkdir(exist_ok=True,parents=True)
    with sqlite3.connect(path) as db:
        db.execute('PRAGMA foreign_keys=ON'); db.execute('DELETE FROM selected_predictions')
        db.executemany('INSERT INTO selected_predictions VALUES (?,?,?,?)',p.itertuples(index=False,name=None))
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        detail=pd.read_sql_query('SELECT * FROM prediction_errors ORDER BY date,ticker',db)
        assert len(detail)==len(p)
        sql_company=pd.read_sql_query('''SELECT ticker, COUNT(*) AS observations, SUM(has_filing) AS filing_days,
            AVG(CASE WHEN predicted_direction=target THEN 1.0 ELSE 0.0 END) AS accuracy,
            AVG(magnitude_error) AS MAE FROM prediction_errors GROUP BY ticker ORDER BY ticker''',db)
        sql_filing=pd.read_sql_query('''SELECT has_filing,COUNT(*) AS observations,
            AVG(CASE WHEN predicted_direction=target THEN 1.0 ELSE 0.0 END) AS accuracy,
            AVG(magnitude_error) AS MAE FROM prediction_errors GROUP BY has_filing''',db)
        print('\nSQL query plan:'); print(pd.read_sql_query("EXPLAIN QUERY PLAN SELECT * FROM filings WHERE ticker='AAPL' AND effective_date='2025-01-02'",db).to_string(index=False))
    db.close()
    for frame,key in [(sql_company,'ticker'),(sql_filing,'has_filing')]:
        auc={k: roc_auc_score(g.target,g.probability_up) if g.target.nunique()==2 else np.nan for k,g in detail.groupby(key)}
        frame['ROC_AUC']=frame[key].map(auc)
    threshold=final_data.loc[pd.to_datetime(final_data.date)<'2025-01-01','absolute_return'].quantile(.9)
    detail['large_move']=detail.absolute_return>=threshold
    large=detail.groupby('large_move').agg(observations=('target','size'),MAE=('magnitude_error','mean'),mean_actual_magnitude=('absolute_return','mean')).reset_index()
    cm=pd.DataFrame(confusion_matrix(detail.target,detail.predicted_direction,labels=[0,1]),index=['Actual non-positive','Actual positive'],columns=['Predicted non-positive','Predicted positive'])
    for name,frame in [('error_by_company',sql_company),('error_by_filing_status',sql_filing),('error_by_move_size',large),('direction_confusion_matrix',cm)]:
        frame.to_csv(results/(name+'.csv'),index=name=='direction_confusion_matrix'); print('\n'+name); print(frame.round(4).to_string(index=name=='direction_confusion_matrix'))
    print(f'Large move cutoff (development 90th percentile): {threshold:.4f}%')
    return sql_company,sql_filing,large,cm

def main():
    stocks=pd.read_csv('data/stock_prices.csv',parse_dates=['date'])
    filings=pd.read_csv('data/sec_filings.csv',dtype={'cik':str,'accessionNumber':str})
    scores=pd.read_csv('data/sec_sentiment.csv',dtype={'accessionNumber':str})
    market=pd.read_csv('data/model_dataset.csv',parse_dates=['date'])
    ref=pd.read_csv('data/final_model_dataset.csv',parse_dates=['date'])
    dates=pd.DatetimeIndex(stocks.date.unique()).sort_values()
    local=pd.to_datetime(filings.acceptanceDateTime,utc=True).dt.tz_convert('America/New_York')
    candidate=local.dt.tz_localize(None).dt.normalize()+pd.to_timedelta((local.dt.time > clock_time(9,15)).astype(int),unit='D')
    idx=dates.searchsorted(candidate); assert (idx<len(dates)).all()
    filings['effective_date']=dates[idx]
    enhanced=filings.merge(scores,on=['accessionNumber','ticker'],validate='one_to_one',how='left')
    sql_data=build_database(stocks,enhanced,market,ref)
    predictions=pd.read_csv('results/final_test_predictions.csv',parse_dates=['date'])
    error_analysis(predictions,sql_data)

if __name__=='__main__': main()
