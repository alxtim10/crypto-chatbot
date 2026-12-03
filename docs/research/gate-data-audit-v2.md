# Gate USDT-M Data Audit (v2.0 — T-16)

- **Audited at**: `2026-12-03T07:22:22.416541+00:00`
- **Processed dir**: `data/processed/gate`
- **Raw dir**: `data/raw/gate`
- **WS dir**: `data/raw/gate/ws`

## 1. Futures Trades Signed `size` Audit (CVD / Taker Flow)

- **Source**: `live_rest_sample` (`files=0`)
- **Trades count**: `100` (pos=`74`, neg=`26`, zero=`0`)
- **Range**: `[-4599.0, 4400.0]`
- **Status**: `PASS` -> Parity tag: **`BACKTESTED`**
- Note: No local trades archive files found; audited supplied REST sample rows.
- Note: Verified signed contract sizes (pos=74, neg=26, min=-4599.0, max=4400.0).

## 2. Orderbook Archive & WS OBU Quality Audit

- **Files audited**: `0` | Rows: `0` | Recorded days: `0`
- **Quality**: crossed=`0`, invalid_price=`0`, gap_resyncs=`0`, avg_spread_bps=`None`
- **Status**: `MISSING_ARCHIVE` -> Parity tag: **`FORWARD_ONLY`**
- **Live archive HTTP probe**: `{"candlesticks_1m": 200, "funding_applies": 200, "orderbook": 404, "orderbooks": 404, "trades": 200}`
- Note: No local WS `futures.obu` or raw `orderbooks` archives recorded yet; orderbook signals remain FORWARD_ONLY until >= 90 days are recorded.

## 3. Funding Settlement Intervals (`funding_applies`)

Contracts audited: **21**

| Contract | Files | Rows | Intervals (h) | Mode (h) | Gaps | Dupes | Pos% | Neg% |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `ADA_USDT` | 11 | 2377 | `1.0,8.0` | 1.0 | 5656 | 0 | 75.3% | 24.1% |
| `BNB_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 66.6% | 32.9% |
| `BTC_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 69.5% | 29.0% |
| `DOGE_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 65.0% | 34.3% |
| `ETH_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 65.2% | 33.7% |
| `HYPE_USDT` | 11 | 2009 | `4.0,8.0` | 4.0 | 1 | 0 | 68.8% | 30.5% |
| `INIT_USDT` | 11 | 1412 | `1.0,4.0,6.0,8.0,40.0` | 8.0 | 4 | 0 | 80.2% | 19.8% |
| `LTC_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 66.5% | 32.2% |
| `NEAR_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 71.0% | 28.9% |
| `PEPE_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 63.2% | 36.4% |
| `PUMP_USDT` | 11 | 2009 | `4.0,8.0` | 4.0 | 1 | 0 | 68.3% | 31.4% |
| `SOL_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 51.7% | 47.7% |
| `SUI_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 65.9% | 33.1% |
| `TRUMP_USDT` | 11 | 2010 | `4.0` | 4.0 | 0 | 0 | 41.4% | 58.3% |
| `UNI_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 65.6% | 34.1% |
| `WLD_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 55.5% | 44.0% |
| `WLFI_USDT` | 11 | 2009 | `4.0,8.0` | 4.0 | 1 | 0 | 63.9% | 35.7% |
| `XLM_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 58.3% | 41.4% |
| `XMR_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 94.5% | 5.4% |
| `XRP_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 63.2% | 35.8% |
| `ZEC_USDT` | 11 | 1005 | `8.0` | 8.0 | 0 | 0 | 61.1% | 38.6% |

## 4. Candle Coverage & Missing Days (`data/processed/gate/`)

Entries audited: **48**

| TF | Contract | Files | Rows | Exp Days | Obs Days | Missing Days | Missing Bars | Max Gap Bars |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1m` | `ADA_USDT` | 11 | 481378 | 335 | 335 | 0 | 1022 | 18 |
| `1m` | `BNB_USDT` | 11 | 476510 | 335 | 335 | 0 | 5890 | 18 |
| `1m` | `BTC_USDT` | 11 | 482377 | 335 | 335 | 0 | 23 | 12 |
| `1m` | `DOGE_USDT` | 11 | 482368 | 335 | 335 | 0 | 32 | 12 |
| `1m` | `ETH_USDT` | 11 | 482377 | 335 | 335 | 0 | 23 | 12 |
| `1m` | `HYPE_USDT` | 11 | 478233 | 335 | 335 | 0 | 4167 | 13 |
| `1m` | `INIT_USDT` | 11 | 107023 | 335 | 335 | 0 | 375374 | 699 |
| `1m` | `LTC_USDT` | 11 | 481294 | 335 | 335 | 0 | 1106 | 18 |
| `1m` | `NEAR_USDT` | 11 | 426802 | 335 | 335 | 0 | 55598 | 23 |
| `1m` | `PEPE_USDT` | 11 | 482034 | 335 | 335 | 0 | 366 | 18 |
| `1m` | `PUMP_USDT` | 11 | 412660 | 335 | 335 | 0 | 69740 | 27 |
| `1m` | `SOL_USDT` | 11 | 482304 | 335 | 335 | 0 | 96 | 13 |
| `1m` | `SUI_USDT` | 11 | 482306 | 335 | 335 | 0 | 94 | 14 |
| `1m` | `TRUMP_USDT` | 11 | 413468 | 335 | 335 | 0 | 68932 | 22 |
| `1m` | `UNI_USDT` | 11 | 429934 | 335 | 335 | 0 | 52466 | 22 |
| `1m` | `WLD_USDT` | 11 | 444253 | 335 | 335 | 0 | 38147 | 15 |
| `1m` | `WLFI_USDT` | 11 | 419639 | 335 | 335 | 0 | 62761 | 30 |
| `1m` | `XLM_USDT` | 11 | 416001 | 335 | 335 | 0 | 66399 | 32 |
| `1m` | `XMR_USDT` | 11 | 264755 | 335 | 335 | 0 | 217645 | 69 |
| `1m` | `XRP_USDT` | 11 | 482296 | 335 | 335 | 0 | 104 | 18 |
| `1m` | `ZEC_USDT` | 11 | 480351 | 335 | 335 | 0 | 2049 | 14 |
| `5m` | `ADA_USDT` | 11 | 96475 | 335 | 335 | 0 | 5 | 3 |
| `5m` | `BNB_USDT` | 11 | 96472 | 335 | 335 | 0 | 8 | 3 |
| `5m` | `BTC_USDT` | 11 | 96478 | 335 | 335 | 0 | 2 | 2 |
| `5m` | `DOGE_USDT` | 11 | 96478 | 335 | 335 | 0 | 2 | 2 |
| `5m` | `ETH_USDT` | 11 | 96478 | 335 | 335 | 0 | 2 | 2 |
| `5m` | `HYPE_USDT` | 11 | 96475 | 335 | 335 | 0 | 5 | 2 |
| `5m` | `INIT_USDT` | 11 | 47980 | 335 | 335 | 0 | 48500 | 139 |
| `5m` | `LTC_USDT` | 11 | 96463 | 335 | 335 | 0 | 17 | 3 |
| `5m` | `NEAR_USDT` | 11 | 95912 | 335 | 335 | 0 | 568 | 4 |
| `5m` | `PEPE_USDT` | 11 | 96476 | 335 | 335 | 0 | 4 | 3 |
| `5m` | `PUMP_USDT` | 11 | 95408 | 335 | 335 | 0 | 1072 | 5 |
| `5m` | `SOL_USDT` | 11 | 96478 | 335 | 335 | 0 | 2 | 2 |
| `5m` | `SUI_USDT` | 11 | 96477 | 335 | 335 | 0 | 3 | 2 |
| `5m` | `TRUMP_USDT` | 11 | 95772 | 335 | 335 | 0 | 708 | 3 |
| `5m` | `UNI_USDT` | 11 | 96063 | 335 | 335 | 0 | 417 | 4 |
| `5m` | `WLD_USDT` | 11 | 96246 | 335 | 335 | 0 | 234 | 3 |
| `5m` | `WLFI_USDT` | 11 | 95963 | 335 | 335 | 0 | 517 | 5 |
| `5m` | `XLM_USDT` | 11 | 95603 | 335 | 335 | 0 | 877 | 6 |
| `5m` | `XMR_USDT` | 11 | 86519 | 335 | 335 | 0 | 9961 | 13 |
| `5m` | `XRP_USDT` | 11 | 96476 | 335 | 335 | 0 | 4 | 3 |
| `5m` | `ZEC_USDT` | 11 | 96477 | 335 | 335 | 0 | 3 | 2 |
| `1h` | `BTC_USDT` | 1 | 744 | 31 | 31 | 0 | 0 | 0 |
| `1h` | `ETH_USDT` | 1 | 744 | 31 | 31 | 0 | 0 | 0 |
| `1h` | `SOL_USDT` | 1 | 744 | 31 | 31 | 0 | 0 | 0 |
| `4h` | `BTC_USDT` | 1 | 186 | 31 | 31 | 0 | 0 | 0 |
| `4h` | `ETH_USDT` | 1 | 186 | 31 | 31 | 0 | 0 | 0 |
| `4h` | `SOL_USDT` | 1 | 186 | 31 | 31 | 0 | 0 | 0 |

## 5. Summary Notes

- Contracts with non-8h funding intervals detected: ADA_USDT((1.0, 8.0)), HYPE_USDT((4.0, 8.0)), INIT_USDT((1.0, 4.0, 6.0, 8.0, 40.0)), PUMP_USDT((4.0, 8.0)), TRUMP_USDT((4.0,)), WLFI_USDT((4.0, 8.0)).
