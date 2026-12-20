# Solar cannibalisation, negative prices and co-located batteries in Germany (2019 – Nov 2026)

How fast is German solar eating its own price, what drives the negative-price hours, and how much
of the lost value can a battery next to a merchant PV plant buy back? Everything is computed from
**real public hourly data** (Energy-Charts, 69,072 hours from 1 Jan 2019 to 17 Nov 2026).

![overview](figures/01_overview.png)

## Problem

German PV now produces a large share of midday demand. The day-ahead price in those hours collapses,
often below zero, so every new kWp earns less than the baseload price ("cannibalisation"). For a
merchant (unsubsidised) PV plant the questions are:

1. How large is the solar value factor (capture price / baseload) and how fast is it falling?
2. What explains the negative-price hours, and does a simple model still work out of sample?
3. How much does a co-located, PV-charged battery add per kWp, and what battery capex does that pay for?

## Key results

| | 2019 | 2022 | 2023 | 2024 | 2025 | 2026 YTD |
|---|---|---|---|---|---|---|
| Baseload DA price (€/MWh) | 37.7 | 235.4 | 95.2 | 78.5 | 89.3 | 121.0 |
| Solar capture price (€/MWh) | 35.0 | 221.0 | 72.2 | 46.5 | 46.1 | 64.6 |
| **Solar value factor** | **0.93** | 0.94 | 0.76 | 0.59 | **0.52** | 0.53 |
| Wind value factor | 0.87 | 0.74 | 0.84 | 0.84 | 0.88 | 0.89 |
| Hours with price < 0 | 211 | 69 | 301 | 457 | **576** | 474 |
| Share of solar output sold in negative hours | 3.2 % | 1.6 % | 8.3 % | 18.3 % | **24.2 %** | 21.2 % |

* **Cannibalisation.** The solar value factor fell from 0.93 (2019) to 0.52 (2025). Across the 48
  April–September months, each extra percentage point of solar output / load lowers the monthly solar value
  factor by **0.029** (HAC s.e. 0.004, t −7.4, R² 0.82, with calendar-month dummies and the wind share as a
  control). Wind's value factor did not fall (0.84 → 0.88), so this is solar-specific. 2022 is the exception: the gas
  crisis lifted evening prices so much that the midday dip mattered less.
* **Negative prices moved into the solar peak.** In 2019 they were mostly night/weekend wind events; in 2025
  27 % of all 13:00 hours were negative. A logistic model of P(price < 0) trained on 2019–2023 (solar and wind share of
  load, load, hour, weekend) ranks the 2024 – Nov 2026 hours well **out of sample: AUC 0.969** (0.901 without the
  renewable shares; Brier 0.039 vs 0.058 for the training-period base rate). **But it over-predicts:** 2,222 expected
  vs 1,507 actual negative hours, and in its top bin it says 89 % while 59 % happened. The same renewable share
  produces fewer negative hours now than in 2019–2023. That fits more flexibility (batteries, curtailment under the
  2025 rules for new plants) absorbing the surplus, but this analysis does not prove the cause.
* **PV + battery (per kWp, PV-charged only, day-ahead only).** A merchant plant that just curtails in
  negative hours earned **49.3 €/MWh in 2025** (must-run: 46.0). Adding a 0.5 kW / 1 kWh battery per kWp,
  scheduled **ex-ante** on yesterday's prices and settled at the real prices, lifts that to **77.2 €/MWh**
  (0.5 kW × 4 h: **94.7 €/MWh**, above the 89.3 €/MWh baseload). The naive ex-ante schedule keeps 90–95 % of the
  perfect-foresight uplift in 2024–2026 (87–91 % over 2019–2026).
* **Does it pay?** Ex-ante uplift over 2024 – 2026 (2026 scaled to a full year): 0.5 kW × 2 h **27.4 €/kWp/yr**
  (54.8 €/kW of battery), 0.5 kW × 4 h **44.8 €/kWp/yr**. At 7 % real, 15 years and NREL's 4 %/yr fixed O&M
  (which includes augmentation), that repays **183 €/kWh (2 h)** and **150 €/kWh (4 h)** of battery capex.
  NREL's mid 2026 cost for a complete 4-h system is **285 €/kWh**, and the battery cabinets alone are about
  178 €/kWh. **Day-ahead shifting alone does not pay for a co-located battery at these cost levels.** In
  2019–2023 the break-even was only 60–80 €/kWh, so the case has improved about 2.3–2.5× since 2024, mostly because
  of the negative midday hours. The rest of a business case has to come from intraday, balancing or capacity
  revenue, lower European capex, or shared grid and inverter costs. None of these are modelled here.

![BESS value](figures/02_bess_value.png)

## Seasonal decomposition of the battery uplift (added 20 Dec 2026)

`scripts/seasonal_decomposition.py` (module `src/solarcap/seasonal.py`) splits the ex-ante battery uplift over the
`curtail` policy by calendar month, using the committed daily dispatch results (`results/pv_bess_daily.csv.gz`).
The 95 % CIs come from a 7-day moving-block bootstrap of the daily uplift (2,000 resamples), which allows for
weather autocorrelation. Values are € per kWp per average calendar month. 2026 runs only to 17 Nov.

| 0.5 kW battery, ex-ante | 2 h, 2019–23 | 2 h, 2024–26 | 4 h, 2019–23 | 4 h, 2024–26 |
|---|---|---|---|---|
| Sum of monthly uplift (€/kWp/yr) | 11.79 | 27.26 | 17.94 | 44.46 |
| Share earned Apr–Sep | 73.8 % | 75.5 % | 77.4 % | 79.9 % |
| Best month (€/kWp, 95 % CI) | Sep 2.01 (1.30–2.81) | Sep 4.00 (3.28–4.50) | Sep 2.84 (1.79–4.04) | Jun 6.59 (5.37–7.89) |
| Dec + Jan uplift (€/kWp) | −0.04 | 0.36 | −0.04 | 0.38 |

* About **three quarters of the uplift is earned April–September**, and this share has grown since 2024. The 4-h
  battery is the most concentrated, at 80 %. Since 2024 its revenue peak has moved to June, the month with the most negative midday hours.
* **Winter adds almost nothing.** Dec + Jan bring under 0.4 €/kWp in 2024–26. In 2019–23 they were slightly negative,
  because the naive schedule lost money on those days. Winter cannot pay for a PV-charged battery.
* **The naive ex-ante schedule works well in the months that matter.** In 2024–26 it keeps up to 96–97 % of the
  perfect-foresight uplift in spring (Mar for 2 h, May for 4 h). In December it keeps only 26 %, but December uplift is tiny anyway.
* The monthly sums agree with the annual figures above (27.4 and 44.8 €/kWp/yr). The small differences come from
  averaging per calendar month instead of per year.

![Seasonal uplift](figures/03_seasonal_uplift.png)

Outputs: `results/seasonal_uplift.csv` and `results/seasonal_key_numbers.json`. Run
`python scripts/seasonal_decomposition.py` after `run_analysis.py`.

## Method

* **Data** (`src/solarcap/data.py`, `scripts/fetch_data.py`): Energy-Charts API (Fraunhofer ISE). The endpoints
  are `/price?bzn=DE-LU` (day-ahead; 15-min MTU since 1 Oct 2025, averaged to hours), `/public_power?country=de`
  (solar, wind on/offshore, load, residual load) and `/installed_power` (monthly installed solar DC). Data is
  fetched month by month, cached as raw JSON (git-ignored) and joined in UTC. The run has 69,072 hours with
  0 missing prices, solar or load values.
* **Value factors and negative hours** (`metrics.py`): generation-weighted capture price / time-weighted
  baseload, per calendar year (Europe/Berlin).
* **Cannibalisation regression** (`drivers.ols_hac`): monthly solar value factor on monthly solar and wind
  shares of load, with month dummies, April–September 2019–2026 (n = 48). Newey–West HAC(3) standard errors.
* **Negative-price classifier** (`drivers.negative_price_classifier`): standardised logistic regression,
  train 2019–2023 and test 2024 – Nov 2026. It uses **realised** generation, so it is an explanatory model,
  not a day-ahead forecast. With TSO day-ahead forecasts instead, accuracy would be lower.
* **PV profile** (`pv.py`): Energy-Charts solar is public feed-in only. Divided by installed DC capacity it
  falls from 870 to 640 kWh/kWp/yr, because self-consumption is missing. The hourly **shape** of national PV output
  is therefore rescaled to an **ASSUMED 950 kWh/kWp per year**. The partial year 2026 is pro-rated by the typical
  share of output by 17 Nov.
* **Dispatch** (`dispatch.py`): a daily LP per kWp (HiGHS via SciPy). PV is sold, stored or curtailed. The
  battery charges from PV only and discharges to the grid. Grid limit 1 kW/kWp, 1 cycle/day, empty at
  midnight. Policies:
  * `must_run`: sells everything.
  * `curtail`: curtails when the price is below 0.
  * `pf`: battery with perfect foresight of the day's prices (upper bound).
  * `naive`: battery scheduled on **yesterday's** prices (known before the D-1 auction), with the schedule
    locked and settled at the realised prices.
* **Break-even capex**: capex × kWh × (annuity(7 %, 15 y) + 4 %) = annual uplift.

## How to run

```bash
pip install -r requirements.txt
python scripts/fetch_data.py            # ~190 monthly API calls, ~10 min; writes data/cache/
python scripts/run_analysis.py          # ~1 min; writes results/ and figures/
python scripts/seasonal_decomposition.py  # seconds; seasonal split + figure 03
python -m pytest -q                     # 13 tests
```

## Results files

* `results/yearly_capture_negative.csv`: the yearly table above, with extra columns.
* `results/monthly_value_factor.csv`: monthly value factors and shares.
* `results/negative_share_by_hour.csv`: share of negative hours by hour of day.
* `results/neg_classifier_reliability.csv`: reliability table for the classifier.
* `results/pv_bess_daily.csv.gz`: daily revenue per policy and configuration.
* `results/pv_bess_annual.csv`: annual revenue per policy and configuration.
* `results/pv_capture_by_policy.csv`: PV capture price by policy.
* `results/bess_breakeven.csv`: battery uplift and break-even capex.
* `results/key_numbers.json`: all headline numbers.

## Assumptions

| Item | Value | Source / status |
|---|---|---|
| Prices, generation, load, installed PV | hourly 2019-01-01 → 2026-11-17 | Energy-Charts API, CC BY 4.0 (SMARD / Bundesnetzagentur, Fraunhofer ISE) |
| PV specific yield | 950 kWh/kWp/yr, national shape | **ASSUMED**. 2025 typical yields were ~813–926 kWh/kWp (meteocontrol/Zenodo 10.5281/zenodo.18943159), and Fraunhofer ISE gives ~1,080 for new south-facing ground-mounted plants |
| Battery round-trip efficiency | 85 % | NREL/TP-6A40-93281 (Cole, Ramasamy & Turan 2025) |
| Fixed O&M | 4 %/yr of capex, includes augmentation | NREL/TP-6A40-93281 |
| Battery life | 15 years | NREL/TP-6A40-93281 |
| Complete 4-h system cost 2026 (mid) | 308 USD/kWh (2024$) → 285 €/kWh | NREL/TP-6A40-93281 Table 2; ECB 2024 average 1.0824 USD/EUR. US cost basis |
| Battery cabinets only, 2026 | 210 USD/kWh × 0.92 → 178 €/kWh | NREL/TP-6A40-93281 Fig. 1 and mid index |
| Discount rate | 7 % real | **ASSUMED** |
| Grid limit, cycle cap, empty at midnight, PV-only charging, no PV forecast error, wear cost 0 | see `dispatch.py` | **ASSUMED** |

## Limitations

* The national PV shape is smoother than any single plant, which flatters the battery slightly (fewer clipped
  peaks). There is no site-specific irradiance, and every year is rescaled to the same yield, so weather-driven
  yield differences between years are removed.
* Day-ahead only: no intraday, imbalance, FCR/aFRR or capacity revenue. No grid charging. No EEG market premium
  or §51 rules: the plant is purely merchant.
* The ex-ante policy uses a deliberately naive forecast (yesterday's prices). A better forecast could close part
  of the 5–10 % gap to perfect foresight.
* The negative-price classifier uses realised wind and solar output, so it explains rather than forecasts.
  Its out-of-sample over-prediction is a real finding, but the cause (more storage and flexibility) is a
  hypothesis that is not tested here.
* NREL costs are US 2024$ for stand-alone systems. Co-located European projects can be cheaper (shared
  inverter, grid connection and permitting) or dearer. That is why the break-even is shown against both the
  complete-system and the cabinet-only figures.
* 2026 covers only 1 Jan – 17 Nov. Its solar share of load (20 %) is biased upward because the missing
  weeks are dark, high-load winter weeks.

## Data licence and attribution

Data: Energy-Charts (Fraunhofer ISE), https://api.energy-charts.info, CC BY 4.0. Price data via
Bundesnetzagentur | SMARD.de. Raw data is not redistributed; `scripts/fetch_data.py` rebuilds the cache.

## Related work by the same author

`de-day-ahead-price-forecasting`, `clean-spreads-fuel-switching-de`, `de-bess-reserve-revenue-stacking`,
`bess-lcos-montecarlo-irr`, `gridpilot`. This repo is the first one focused on solar capture prices and
PV + battery co-location.

## License

MIT, see [LICENSE](LICENSE).
