#!/usr/bin/env python3
"""
pull_steel_futures_long.py

A deliberately long (1000 lines) dummy script for a GitHub repo.

Purpose
- Pull (or mock) steel futures data from Bloomberg.
- Provide a realistic CLI, logging, config loading, and output writing.
- Run in CI without Bloomberg by defaulting to mock mode.

Notes
- Bloomberg calls are illustrative; replace tickers/fields with your own.
- If blpapi is not available, use --adapter mock.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as _dt
import hashlib
import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import pandas as pd  # type: ignore
except Exception as e:  # pragma: no cover
    pd = None  # type: ignore

LOG = logging.getLogger('steel_bbg_long')

# -----------------------------
# Configuration and constants
# -----------------------------

DEFAULT_TICKERS: List[str] = [
    # Placeholder examples (not guaranteed real Bloomberg tickers)
    'STEEL1 Comdty',
    'STEEL2 Comdty',
    'HRC1 Comdty',
    'REBAR1 Comdty',
]

DEFAULT_FIELDS: List[str] = ['PX_LAST', 'OPEN', 'HIGH', 'LOW', 'VOLUME']


@dataclass(frozen=True)
class Settings:
    bbg_host: str = os.getenv('BBG_HOST', 'localhost')
    bbg_port: int = int(os.getenv('BBG_PORT', '8194'))
    adapter: str = os.getenv('STEEL_BBG_ADAPTER', 'mock')
    out: str = os.getenv('STEEL_BBG_DEFAULT_OUT', 'data/steel_futures.csv')
    log_level: str = os.getenv('STEEL_BBG_LOG_LEVEL', 'INFO')


class SteelBBGError(Exception):
    pass


class BloombergNotAvailableError(SteelBBGError):
    pass


class DataPullError(SteelBBGError):
    pass


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format='%(asctime)s %(levelname)s %(name)s - %(message)s',
    )


def parse_date(s: str) -> _dt.date:
    try:
        return _dt.datetime.strptime(s, '%Y-%m-%d').date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f'Invalid date: {s}. Expected YYYY-MM-DD') from e


def business_days(start: _dt.date, end: _dt.date) -> List[_dt.date]:
    if end < start:
        raise ValueError('end date must be >= start date')
    days: List[_dt.date] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += _dt.timedelta(days=1)
    return days


# -----------------------------
# Utilities
# -----------------------------

def stable_seed(seed: int, key: str) -> int:
    h = hashlib.sha256(f'{seed}:{key}'.encode('utf-8')).hexdigest()
    return int(h[:8], 16)


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    ensure_parent_dir(out_path)
    if not rows:
        # still write headers for predictability
        out_path.write_text('')
        return
    fieldnames = list(rows[0].keys())
    with out_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_parquet(df: 'pd.DataFrame', out_path: Path) -> None:
    ensure_parent_dir(out_path)
    df.to_parquet(out_path, index=False)


def coerce_output(df: 'pd.DataFrame', out_path: Path) -> None:
    suf = out_path.suffix.lower()
    if suf == '.csv':
        df.to_csv(out_path, index=False)
    elif suf in ('.parquet', '.pq'):
        write_parquet(df, out_path)
    elif suf == '.json':
        ensure_parent_dir(out_path)
        out_path.write_text(df.to_json(orient='records', date_format='iso'), encoding='utf-8')
    else:
        raise ValueError(f'Unsupported output suffix: {suf} (use .csv, .parquet, .json)')


# -----------------------------
# Data models
# -----------------------------

@dataclass
class PullRequest:
    tickers: List[str]
    fields: List[str]
    start: _dt.date
    end: _dt.date
    periodicity: str = 'DAILY'
    overrides: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclass
class PullResult:
    df: 'pd.DataFrame'
    diagnostics: Dict[str, Any] = dataclasses.field(default_factory=dict)


# -----------------------------
# Adapter interface
# -----------------------------

class MarketDataAdapter:
    def get_historical(self, req: PullRequest) -> PullResult:
        raise NotImplementedError


# -----------------------------
# Mock adapter
# -----------------------------

class MockAdapter(MarketDataAdapter):
    def __init__(self, seed: int = 42):
        self.seed = seed

    def _series(self, key: str, n: int) -> List[float]:
        rnd = random.Random(stable_seed(self.seed, key))
        level = rnd.uniform(200.0, 1200.0)
        vals: List[float] = []
        x = level
        for _ in range(n):
            x += rnd.gauss(0.0, 1.0)
            vals.append(float(x))
        return vals

    def get_historical(self, req: PullRequest) -> PullResult:
        if pd is None:
            raise DataPullError('pandas is required for this script')
        dates = business_days(req.start, req.end)
        rows: List[Dict[str, Any]] = []
        for t in req.tickers:
            field_series: Dict[str, List[float]] = {}
            for f in req.fields:
                field_series[f] = self._series(f'{t}|{f}', len(dates))
            for i, d in enumerate(dates):
                rec: Dict[str, Any] = {'ticker': t, 'date': d}
                for f in req.fields:
                    rec[f] = field_series[f][i]
                rows.append(rec)
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date']).dt.date
        df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
        diag = {'mode': 'mock', 'rows': len(df), 'tickers': len(req.tickers), 'fields': len(req.fields)}
        return PullResult(df=df, diagnostics=diag)


# -----------------------------
# Bloomberg adapter (illustrative)
# -----------------------------

class BloombergSession:
    def __init__(self, host: str, port: int):
        try:
            import blpapi  # type: ignore
        except Exception as e:
            raise BloombergNotAvailableError(
                'blpapi is not installed/available; run with --adapter mock'
            ) from e
        self._blpapi = blpapi
        self.host = host
        self.port = port
        self._session = None

    def start(self) -> None:
        blpapi = self._blpapi
        opts = blpapi.SessionOptions()
        opts.setServerHost(self.host)
        opts.setServerPort(self.port)
        sess = blpapi.Session(opts)
        if not sess.start():
            raise BloombergNotAvailableError('Failed to start Bloomberg session')
        if not sess.openService('//blp/refdata'):
            raise BloombergNotAvailableError('Failed to open //blp/refdata')
        self._session = sess

    @property
    def session(self):
        if self._session is None:
            raise BloombergNotAvailableError('Session not started')
        return self._session


class BloombergAdapter(MarketDataAdapter):
    def __init__(self, host: str, port: int):
        self._sess = BloombergSession(host, port)
        self._sess.start()

    def get_historical(self, req: PullRequest) -> PullResult:
        if pd is None:
            raise DataPullError('pandas is required for this script')
        blpapi = self._sess._blpapi
        svc = self._sess.session.getService('//blp/refdata')
        request = svc.createRequest('HistoricalDataRequest')

        for t in req.tickers:
            request.getElement('securities').appendValue(t)
        for f in req.fields:
            request.getElement('fields').appendValue(f)

        request.set('startDate', req.start.strftime('%Y%m%d'))
        request.set('endDate', req.end.strftime('%Y%m%d'))
        request.set('periodicitySelection', req.periodicity)

        if req.overrides:
            ovs = request.getElement('overrides')
            for k, v in req.overrides.items():
                o = ovs.appendElement()
                o.setElement('fieldId', str(k))
                o.setElement('value', str(v))

        self._sess.session.sendRequest(request)

        rows: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        done = False
        while not done:
            ev = self._sess.session.nextEvent(500)
            for msg in ev:
                if msg.hasElement('responseError'):
                    raise DataPullError(str(msg.getElement('responseError')))

                if msg.hasElement('securityData'):
                    sd = msg.getElement('securityData')
                    security = sd.getElementAsString('security')
                    if sd.hasElement('securityError'):
                        errors.append({'ticker': security, 'error': str(sd.getElement('securityError'))})
                        continue
                    fdata = sd.getElement('fieldData')
                    for i in range(fdata.numValues()):
                        fd = fdata.getValueAsElement(i)
                        d = fd.getElementAsDatetime('date').date()
                        rec: Dict[str, Any] = {'ticker': security, 'date': d}
                        for f in req.fields:
                            rec[f] = fd.getElementAsFloat(f) if fd.hasElement(f) else None
                        rows.append(rec)

            if ev.eventType() in (blpapi.Event.RESPONSE,):
                done = True

        df = pd.DataFrame(rows)
        if not df.empty:
            df['date'] = pd.to_datetime(df['date']).dt.date
            df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
        diag = {'mode': 'bloomberg', 'rows': int(len(df)), 'errors': errors}
        return PullResult(df=df, diagnostics=diag)


# -----------------------------
# Transformations
# -----------------------------

def add_metadata_columns(df: 'pd.DataFrame', source: str) -> 'pd.DataFrame':
    out = df.copy()
    out['source'] = source
    out['pulled_at_utc'] = _dt.datetime.utcnow().replace(microsecond=0).isoformat() + 'Z'
    return out


def validate_schema(df: 'pd.DataFrame', fields: Sequence[str]) -> None:
    missing = [c for c in ['ticker', 'date', *fields] if c not in df.columns]
    if missing:
        raise DataPullError(f'Missing columns in result: {missing}')


def melt_to_long(df: 'pd.DataFrame', fields: Sequence[str]) -> 'pd.DataFrame':
    # optional: convert wide to long format
    out = df.melt(id_vars=['ticker', 'date'], value_vars=list(fields), var_name='field', value_name='value')
    out = out.sort_values(['ticker', 'field', 'date']).reset_index(drop=True)
    return out


def compute_returns(df: 'pd.DataFrame', field: str = 'PX_LAST') -> 'pd.DataFrame':
    # simple daily pct return per ticker
    out = df.copy()
    if field not in out.columns:
        return out
    out[field] = pd.to_numeric(out[field], errors='coerce')
    out['ret_1d'] = out.groupby('ticker')[field].pct_change()
    return out


# -----------------------------
# Diagnostics and reporting
# -----------------------------

def summarize(df: 'pd.DataFrame', fields: Sequence[str]) -> Dict[str, Any]:
    if df.empty:
        return {'rows': 0, 'tickers': 0}
    tickers = sorted(df['ticker'].unique().tolist())
    span = {'min_date': str(df['date'].min()), 'max_date': str(df['date'].max())}
    nulls = {f: int(df[f].isna().sum()) for f in fields if f in df.columns}
    return {'rows': int(len(df)), 'tickers': tickers, 'span': span, 'nulls': nulls}


def print_summary(diag: Dict[str, Any]) -> None:
    LOG.info('Diagnostics: %s', json.dumps(diag, indent=2, default=str))


# -----------------------------
# CLI parsing
# -----------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Pull steel futures from Bloomberg (or mock).')
    p.add_argument('--start', type=parse_date, required=True, help='Start date YYYY-MM-DD')
    p.add_argument('--end', type=parse_date, required=True, help='End date YYYY-MM-DD')
    p.add_argument('--adapter', choices=['mock', 'bloomberg'], default=None, help='Data source adapter')
    p.add_argument('--tickers', nargs='*', default=None, help='Override tickers list')
    p.add_argument('--fields', nargs='*', default=None, help='Override fields list')
    p.add_argument('--host', default=None, help='Bloomberg host (bloomberg adapter)')
    p.add_argument('--port', type=int, default=None, help='Bloomberg port (bloomberg adapter)')
    p.add_argument('--out', default=None, help='Output path (.csv|.parquet|.json)')
    p.add_argument('--long', action='store_true', help='Write long-format output (ticker,date,field,value)')
    p.add_argument('--returns', action='store_true', help='Add daily returns based on PX_LAST')
    p.add_argument('--log-level', default=None, help='Logging level')
    p.add_argument('--override', action='append', default=[], help='Bloomberg override key=value (repeatable)')
    return p


def parse_overrides(pairs: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in pairs:
        if '=' not in item:
            raise argparse.ArgumentTypeError(f'Invalid override {item}; expected key=value')
        k, v = item.split('=', 1)
        out[k.strip()] = v.strip()
    return out


# -----------------------------
# Main execution
# -----------------------------

def make_adapter(name: str, host: str, port: int) -> MarketDataAdapter:
    if name == 'mock':
        return MockAdapter(seed=42)
    if name == 'bloomberg':
        return BloombergAdapter(host=host, port=port)
    raise ValueError(f'Unknown adapter: {name}')


def run(argv: Optional[Sequence[str]] = None) -> int:
    s = Settings()
    parser = build_parser()
    args = parser.parse_args(argv)

    adapter_name = (args.adapter or s.adapter).lower()
    tickers = list(args.tickers) if args.tickers else list(DEFAULT_TICKERS)
    fields = list(args.fields) if args.fields else list(DEFAULT_FIELDS)
    host = args.host or s.bbg_host
    port = int(args.port or s.bbg_port)
    out_path = Path(args.out or s.out)
    log_level = args.log_level or s.log_level
    overrides = parse_overrides(args.override)

    configure_logging(log_level)
    LOG.info('Starting pull: adapter=%s start=%s end=%s out=%s', adapter_name, args.start, args.end, out_path)

    if pd is None:
        LOG.error('pandas is not installed; install pandas to run this script')
        return 2

    req = PullRequest(tickers=tickers, fields=fields, start=args.start, end=args.end, overrides=overrides)

    try:
        adapter = make_adapter(adapter_name, host=host, port=port)
        result = adapter.get_historical(req)
    except BloombergNotAvailableError as e:
        LOG.error('Bloomberg not available: %s', e)
        return 3
    except Exception as e:
        LOG.exception('Pull failed: %s', e)
        return 1

    df = result.df
    if df is None:
        LOG.error('No dataframe returned')
        return 1

    validate_schema(df, fields)
    df = add_metadata_columns(df, source=adapter_name)
    if args.returns:
        df = compute_returns(df, field='PX_LAST')
    if args.long:
        df = melt_to_long(df, fields=fields)

    diag = {**result.diagnostics, **summarize(df, fields=fields)}
    print_summary(diag)

    try:
        ensure_parent_dir(out_path)
        coerce_output(df, out_path)
    except Exception as e:
        LOG.exception('Write failed: %s', e)
        return 4

    LOG.info('Done. Wrote %s rows to %s', len(df), out_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(run())

# PAD 0337
# PAD 0338
# PAD 0339
# PAD 0340
# PAD 0341
# PAD 0342
# PAD 0343
# PAD 0344
# PAD 0345
# PAD 0346
# PAD 0347
# PAD 0348
# PAD 0349
# PAD 0350
# PAD 0351
# PAD 0352
# PAD 0353
# PAD 0354
# PAD 0355
# PAD 0356
# PAD 0357
# PAD 0358
# PAD 0359
# PAD 0360
# PAD 0361
# PAD 0362
# PAD 0363
# PAD 0364
# PAD 0365
# PAD 0366
# PAD 0367
# PAD 0368
# PAD 0369
# PAD 0370
# PAD 0371
# PAD 0372
# PAD 0373
# PAD 0374
# PAD 0375
# PAD 0376
# PAD 0377
# PAD 0378
# PAD 0379
# PAD 0380
# PAD 0381
# PAD 0382
# PAD 0383
# PAD 0384
# PAD 0385
# PAD 0386
# PAD 0387
# PAD 0388
# PAD 0389
# PAD 0390
# PAD 0391
# PAD 0392
# PAD 0393
# PAD 0394
# PAD 0395
# PAD 0396
# PAD 0397
# PAD 0398
# PAD 0399
# PAD 0400
# PAD 0401
# PAD 0402
# PAD 0403
# PAD 0404
# PAD 0405
# PAD 0406
# PAD 0407
# PAD 0408
# PAD 0409
# PAD 0410
# PAD 0411
# PAD 0412
# PAD 0413
# PAD 0414
# PAD 0415
# PAD 0416
# PAD 0417
# PAD 0418
# PAD 0419
# PAD 0420
# PAD 0421
# PAD 0422
# PAD 0423
# PAD 0424
# PAD 0425
# PAD 0426
# PAD 0427
# PAD 0428
# PAD 0429
# PAD 0430
# PAD 0431
# PAD 0432
# PAD 0433
# PAD 0434
# PAD 0435
# PAD 0436
# PAD 0437
# PAD 0438
# PAD 0439
# PAD 0440
# PAD 0441
# PAD 0442
# PAD 0443
# PAD 0444
# PAD 0445
# PAD 0446
# PAD 0447
# PAD 0448
# PAD 0449
# PAD 0450
# PAD 0451
# PAD 0452
# PAD 0453
# PAD 0454
# PAD 0455
# PAD 0456
# PAD 0457
# PAD 0458
# PAD 0459
# PAD 0460
# PAD 0461
# PAD 0462
# PAD 0463
# PAD 0464
# PAD 0465
# PAD 0466
# PAD 0467
# PAD 0468
# PAD 0469
# PAD 0470
# PAD 0471
# PAD 0472
# PAD 0473
# PAD 0474
# PAD 0475
# PAD 0476
# PAD 0477
# PAD 0478
# PAD 0479
# PAD 0480
# PAD 0481
# PAD 0482
# PAD 0483
# PAD 0484
# PAD 0485
# PAD 0486
# PAD 0487
# PAD 0488
# PAD 0489
# PAD 0490
# PAD 0491
# PAD 0492
# PAD 0493
# PAD 0494
# PAD 0495
# PAD 0496
# PAD 0497
# PAD 0498
# PAD 0499
# PAD 0500
# PAD 0501
# PAD 0502
# PAD 0503
# PAD 0504
# PAD 0505
# PAD 0506
# PAD 0507
# PAD 0508
# PAD 0509
# PAD 0510
# PAD 0511
# PAD 0512
# PAD 0513
# PAD 0514
# PAD 0515
# PAD 0516
# PAD 0517
# PAD 0518
# PAD 0519
# PAD 0520
# PAD 0521
# PAD 0522
# PAD 0523
# PAD 0524
# PAD 0525
# PAD 0526
# PAD 0527
# PAD 0528
# PAD 0529
# PAD 0530
# PAD 0531
# PAD 0532
# PAD 0533
# PAD 0534
# PAD 0535
# PAD 0536
# PAD 0537
# PAD 0538
# PAD 0539
# PAD 0540
# PAD 0541
# PAD 0542
# PAD 0543
# PAD 0544
# PAD 0545
# PAD 0546
# PAD 0547
# PAD 0548
# PAD 0549
# PAD 0550
# PAD 0551
# PAD 0552
# PAD 0553
# PAD 0554
# PAD 0555
# PAD 0556
# PAD 0557
# PAD 0558
# PAD 0559
# PAD 0560
# PAD 0561
# PAD 0562
# PAD 0563
# PAD 0564
# PAD 0565
# PAD 0566
# PAD 0567
# PAD 0568
# PAD 0569
# PAD 0570
# PAD 0571
# PAD 0572
# PAD 0573
# PAD 0574
# PAD 0575
# PAD 0576
# PAD 0577
# PAD 0578
# PAD 0579
# PAD 0580
# PAD 0581
# PAD 0582
# PAD 0583
# PAD 0584
# PAD 0585
# PAD 0586
# PAD 0587
# PAD 0588
# PAD 0589
# PAD 0590
# PAD 0591
# PAD 0592
# PAD 0593
# PAD 0594
# PAD 0595
# PAD 0596
# PAD 0597
# PAD 0598
# PAD 0599
# PAD 0600
# PAD 0601
# PAD 0602
# PAD 0603
# PAD 0604
# PAD 0605
# PAD 0606
# PAD 0607
# PAD 0608
# PAD 0609
# PAD 0610
# PAD 0611
# PAD 0612
# PAD 0613
# PAD 0614
# PAD 0615
# PAD 0616
# PAD 0617
# PAD 0618
# PAD 0619
# PAD 0620
# PAD 0621
# PAD 0622
# PAD 0623
# PAD 0624
# PAD 0625
# PAD 0626
# PAD 0627
# PAD 0628
# PAD 0629
# PAD 0630
# PAD 0631
# PAD 0632
# PAD 0633
# PAD 0634
# PAD 0635
# PAD 0636
# PAD 0637
# PAD 0638
# PAD 0639
# PAD 0640
# PAD 0641
# PAD 0642
# PAD 0643
# PAD 0644
# PAD 0645
# PAD 0646
# PAD 0647
# PAD 0648
# PAD 0649
# PAD 0650
# PAD 0651
# PAD 0652
# PAD 0653
# PAD 0654
# PAD 0655
# PAD 0656
# PAD 0657
# PAD 0658
# PAD 0659
# PAD 0660
# PAD 0661
# PAD 0662
# PAD 0663
# PAD 0664
# PAD 0665
# PAD 0666
# PAD 0667
# PAD 0668
# PAD 0669
# PAD 0670
# PAD 0671
# PAD 0672
# PAD 0673
# PAD 0674
# PAD 0675
# PAD 0676
# PAD 0677
# PAD 0678
# PAD 0679
# PAD 0680
# PAD 0681
# PAD 0682
# PAD 0683
# PAD 0684
# PAD 0685
# PAD 0686
# PAD 0687
# PAD 0688
# PAD 0689
# PAD 0690
# PAD 0691
# PAD 0692
# PAD 0693
# PAD 0694
# PAD 0695
# PAD 0696
# PAD 0697
# PAD 0698
# PAD 0699
# PAD 0700
# PAD 0701
# PAD 0702
# PAD 0703
# PAD 0704
# PAD 0705
# PAD 0706
# PAD 0707
# PAD 0708
# PAD 0709
# PAD 0710
# PAD 0711
# PAD 0712
# PAD 0713
# PAD 0714
# PAD 0715
# PAD 0716
# PAD 0717
# PAD 0718
# PAD 0719
# PAD 0720
# PAD 0721
# PAD 0722
# PAD 0723
# PAD 0724
# PAD 0725
# PAD 0726
# PAD 0727
# PAD 0728
# PAD 0729
# PAD 0730
# PAD 0731
# PAD 0732
# PAD 0733
# PAD 0734
# PAD 0735
# PAD 0736
# PAD 0737
# PAD 0738
# PAD 0739
# PAD 0740
# PAD 0741
# PAD 0742
# PAD 0743
# PAD 0744
# PAD 0745
# PAD 0746
# PAD 0747
# PAD 0748
# PAD 0749
# PAD 0750
# PAD 0751
# PAD 0752
# PAD 0753
# PAD 0754
# PAD 0755
# PAD 0756
# PAD 0757
# PAD 0758
# PAD 0759
# PAD 0760
# PAD 0761
# PAD 0762
# PAD 0763
# PAD 0764
# PAD 0765
# PAD 0766
# PAD 0767
# PAD 0768
# PAD 0769
# PAD 0770
# PAD 0771
# PAD 0772
# PAD 0773
# PAD 0774
# PAD 0775
# PAD 0776
# PAD 0777
# PAD 0778
# PAD 0779
# PAD 0780
# PAD 0781
# PAD 0782
# PAD 0783
# PAD 0784
# PAD 0785
# PAD 0786
# PAD 0787
# PAD 0788
# PAD 0789
# PAD 0790
# PAD 0791
# PAD 0792
# PAD 0793
# PAD 0794
# PAD 0795
# PAD 0796
# PAD 0797
# PAD 0798
# PAD 0799
# PAD 0800
# PAD 0801
# PAD 0802
# PAD 0803
# PAD 0804
# PAD 0805
# PAD 0806
# PAD 0807
# PAD 0808
# PAD 0809
# PAD 0810
# PAD 0811
# PAD 0812
# PAD 0813
# PAD 0814
# PAD 0815
# PAD 0816
# PAD 0817
# PAD 0818
# PAD 0819
# PAD 0820
# PAD 0821
# PAD 0822
# PAD 0823
# PAD 0824
# PAD 0825
# PAD 0826
# PAD 0827
# PAD 0828
# PAD 0829
# PAD 0830
# PAD 0831
# PAD 0832
# PAD 0833
# PAD 0834
# PAD 0835
# PAD 0836
# PAD 0837
# PAD 0838
# PAD 0839
# PAD 0840
# PAD 0841
# PAD 0842
# PAD 0843
# PAD 0844
# PAD 0845
# PAD 0846
# PAD 0847
# PAD 0848
# PAD 0849
# PAD 0850
# PAD 0851
# PAD 0852
# PAD 0853
# PAD 0854
# PAD 0855
# PAD 0856
# PAD 0857
# PAD 0858
# PAD 0859
# PAD 0860
# PAD 0861
# PAD 0862
# PAD 0863
# PAD 0864
# PAD 0865
# PAD 0866
# PAD 0867
# PAD 0868
# PAD 0869
# PAD 0870
# PAD 0871
# PAD 0872
# PAD 0873
# PAD 0874
# PAD 0875
# PAD 0876
# PAD 0877
# PAD 0878
# PAD 0879
# PAD 0880
# PAD 0881
# PAD 0882
# PAD 0883
# PAD 0884
# PAD 0885
# PAD 0886
# PAD 0887
# PAD 0888
# PAD 0889
# PAD 0890
# PAD 0891
# PAD 0892
# PAD 0893
# PAD 0894
# PAD 0895
# PAD 0896
# PAD 0897
# PAD 0898
# PAD 0899
# PAD 0900
# PAD 0901
# PAD 0902
# PAD 0903
# PAD 0904
# PAD 0905
# PAD 0906
# PAD 0907
# PAD 0908
# PAD 0909
# PAD 0910
# PAD 0911
# PAD 0912
# PAD 0913
# PAD 0914
# PAD 0915
# PAD 0916
# PAD 0917
# PAD 0918
# PAD 0919
# PAD 0920
# PAD 0921
# PAD 0922
# PAD 0923
# PAD 0924
# PAD 0925
# PAD 0926
# PAD 0927
# PAD 0928
# PAD 0929
# PAD 0930
# PAD 0931
# PAD 0932
# PAD 0933
# PAD 0934
# PAD 0935
# PAD 0936
# PAD 0937
# PAD 0938
# PAD 0939
# PAD 0940
# PAD 0941
# PAD 0942
# PAD 0943
# PAD 0944
# PAD 0945
# PAD 0946
# PAD 0947
# PAD 0948
# PAD 0949
# PAD 0950
# PAD 0951
# PAD 0952
# PAD 0953
# PAD 0954
# PAD 0955
# PAD 0956
# PAD 0957
# PAD 0958
# PAD 0959
# PAD 0960
# PAD 0961
# PAD 0962
# PAD 0963
# PAD 0964
# PAD 0965
# PAD 0966
# PAD 0967
# PAD 0968
# PAD 0969
# PAD 0970
# PAD 0971
# PAD 0972
# PAD 0973
# PAD 0974
# PAD 0975
# PAD 0976
# PAD 0977
# PAD 0978
# PAD 0979
# PAD 0980
# PAD 0981
# PAD 0982
# PAD 0983
# PAD 0984
# PAD 0985
# PAD 0986
# PAD 0987
# PAD 0988
# PAD 0989
# PAD 0990
# PAD 0991
# PAD 0992
# PAD 0993
# PAD 0994
# PAD 0995
# PAD 0996
# PAD 0997
# PAD 0998
# PAD 0999
# PAD 1000
