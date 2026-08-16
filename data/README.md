# Data

**Source:** [UCI Appliances Energy Prediction dataset](https://github.com/LuisM78/Appliances-energy-prediction-data) (Candanedo et al., 2017) — public.

Neither `raw/` nor `processed/` is committed — regenerate with:

```bash
python src/fetch_data.py     # downloads energydata_complete.csv (~12 MB) into data/raw/
python src/clean_data.py     # parses dates, adds calendar features -> data/processed/
```

- 19,735 readings at 10-minute resolution, 2016-01-11 to 2016-05-27, from a real instrumented low-energy house
- `Appliances` (Wh, target) and `lights` (Wh), 9 rooms' temperature/humidity (`T1`-`T9`, `RH_1`-`RH_9`), outdoor weather (`T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`), and two random-noise control variables (`rv1`, `rv2`) included by the original researchers as a feature-selection sanity check
