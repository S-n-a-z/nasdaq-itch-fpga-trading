# Market data

Historical market-data files are intentionally excluded from version control
because they are large and may be subject to licence or redistribution terms.

Place local Nasdaq ITCH files in this directory. Raw files, gzip archives and
generated CSV datasets are ignored by Git.

Record the trading date, source URL, checksum and any preprocessing steps in
research notes so experiments remain reproducible without redistributing the
underlying data.

## First QQQ training run

Source: [Nasdaq's TotalView-ITCH sample directory](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/),
`12302019.NASDAQ_ITCH50.gz`. The local `QQQ_2019-12-30_sample.itch` retained
the QQQ stock-locate messages and system events from the first 10,730,000
frames. The replay ran in strict mode from the start of the sample to build
the initial book. The model used reconstructed QQQ quotes between 09:30:00
and 09:32:45 ET on 30 December 2019.

If using the original full-session archive, replay from its beginning with
`--symbol QQQ --limit 10730000` to select the same feed prefix. Train on the
resulting CSV with the original run settings:

```powershell
python -m itch_pipeline.train data\QQQ_2019-12-30_bbo.csv --start 09:30 --end 09:32:45 --horizon 10 --threshold-price-4 50 --output results\qqq_2019-12-30_baseline.json
```

The report includes a checksum for the input CSV. The first run used Python
3.13 with scikit-learn 1.8.0. Data and model outputs are kept locally.
