# X Company Fleet Analytics — Used-Truck Market & Resale Valuation

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Regression%20Models-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning-150458?logo=pandas&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Asset%20Valuation-F2C811)

End-to-end Used-Truck Market Analysis, Machine Learning Price Estimation (`Linear`, `Lasso`, `Random Forest`), and Power BI Asset Valuation built for **X Company**.

## 1. Project Overview & Business Question

**X Company** operates a commercial Class-8 truck fleet and sought a transparent, data-backed valuation framework to understand used-truck market pricing and support upcoming fleet resale, lease-buyout, and replacement decisions:

> **Business Question:** *"How much could comparable trucks be advertised for in the used-truck market?"*

## 2. Data Sources & Quality Challenges

| Dataset | Worksheet | Raw Rows | Clean / Unique Scope | Key Quality Issues & Resolution |
| :--- | :--- | ---: | ---: | :--- |
| **[`data/truck-paper.xlsx`](data/truck-paper.xlsx)** | `tp_listings` | 5,366 | **5,325** clean listings | Standardized text casing; dropped `transmission_manufacturer` (`23.31%` missing + redundant vendor aliases); converted zero-coded missing specs (`210` rows `<150` HP and `688` rows with `0` speeds) to `NaN` for median imputation; removed `41` (`0.76%`) extreme price/year/mileage outliers; engineered `truck_age = max(0, 2025 - truck_year)`. |
| **[`data/truck-finance.xlsx`](data/truck-finance.xlsx)** | `truck_finance` | 968 | **955** unique `unit_id`s (`322` `ACTIVE`) | Deduplicated **13 repeated `unit_id`s** (retaining `ACTIVE` records with valid odometers); normalized mixed-case `status` (`ACTIVE` vs `active`); mapped `26` inconsistent `make` spellings (`FRHT`, `VOVLO`, `KW`, `PTRB`) to the 7 standard brands; flagged `66.94%` missing odometers overall and **`48.14%` missing financial fields** (plus `447` `$0` FMV placeholders). |

> **Strict Governance Rule — No Direct ID Join:** `truck-paper` and `truck-finance` share **no common truck ID**. Merging on `id` or `unit_id` is invalid; instead, machine learning models learn pricing patterns from external US listings and score X Company's trucks strictly via shared comparable attributes (`truck_brand`, `truck_age`, and `truck_mileage`). Both source `.xlsx` workbooks are included inside [`data/`](data/) for immediate end-to-end reproducibility.

## 3. Exploratory Data Analysis (EDA)

### 3.1 Distribution of Advertised Truck Prices
![Distribution of Advertised Truck Prices](images/01_price_distribution.png)
- Advertised prices are right-skewed: the **median price is $57,900** while the **mean is $63,840** (`+$5,940` higher due to newer 2023–2026 low-mileage tractors).
- Relying on median pricing alongside mean benchmarks prevents high-spec outliers from distorting fleet resale expectations.

### 3.2 Non-Linear Market Depreciation by Model Year
![Used-Truck Depreciation Curve by Model Year](images/02_price_vs_year_depreciation.png)
- Commercial trucks lose value steepest across their **first 4 to 5 years**, dropping from `~$175k+` on near-new units to `$51,000` median by model year 2020.
- Beyond age 8–10, depreciation flattens around a **`$25,000–$35,000` residual value floor** for operational workhorses.

### 3.3 Odometer Mileage Wear-and-Tear Trend
![Advertised Price vs Odometer Mileage](images/03_price_vs_mileage_trend.png)
- Mileage exhibits the strongest linear correlation with price ($r = -0.61$), declining by roughly **`-$11,206` per 100,000 miles** on average.
- Value drops sharply across the first **500,000 miles** (approaching major powertrain/emission warranty limits) before tapering at high mileage.

### 3.4 Brand Resale Value Comparison
![Average and Median Advertised Price by Brand](images/04_price_by_brand.png)
- **Peterbilt** (`$72,950` median / `$79,331` mean) and **Western Star** (`$69,900` median) retain substantial resale premiums across the secondary market.
- High-volume fleet staples like **Freightliner** (`$59,900` median, `n = 2,245`) outperform **International** (`$45,000` median, `n = 787`) by nearly `$15,000` at resale.

### 3.5 Numerical Feature Correlation Matrix
![Correlation Heatmap of Numerical Features](images/05_correlation_heatmap.png)
- **Mileage ($r = -0.61$)** and **Truck Age ($r = -0.53$)** are the dominant negative price drivers, while **Horsepower ($r = +0.42$)** and **Gear Speeds ($r = +0.42$)** add positive spec premiums.
- Because `truck_year` and `truck_age` are perfectly collinear ($r = -1.00$), only `truck_age` is passed into the regression pipeline.

## 4. Machine Learning Results (`80/20` Train-Test Split)

All models were trained inside a leakage-safe `scikit-learn` `Pipeline` and `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numericals; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categoricals) and evaluated on **1,065 unseen test listings** (`random_state=42`):

| Model | MAE ($) | MSE ($²) | RMSE ($) | Test R² | Key Interpretation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Random Forest Regressor** (`n_estimators=100, max_depth=12`) | **$6,917.19** | **115,007,274** | **$10,724.14** | **0.8778** | **Best Model:** Captures curved age/mileage depreciation & brand interactions |
| **Linear Regression** (Baseline OLS) | $10,703.66 | 234,727,209 | $15,320.81 | 0.7506 | Simple baseline, limited by constant straight-line depreciation |
| **Lasso Regression** (`L1, alpha=100`) | $10,800.13 | 246,100,352 | $15,687.59 | 0.7385 | Embedded selection: shrinks **6 of 21** redundant categories to exact `$0` |

### Plain-English Meaning for Management
- **`R² = 0.8778` (87.8%):** Vehicle age, mileage, horsepower, gear speeds, brand, engine, and transmission explain **87.8% of advertised price differences** across the market; the remaining `12.2%` reflects unrecorded physical condition, tire wear, sleeper trim, or overhaul history.
- **`MAE = $6,917.19`:** On an unseen truck, our Random Forest prediction lands within **`±$6,917`** of the dealer's actual asking price on average—reducing baseline Linear Regression error (`$10,704`) by **$3,787 per unit (`35%`)**.

### Actual vs. Predicted & Feature Importance Diagnostics
![Random Forest Actual vs Predicted Prices](images/06_actual_vs_predicted_rf.png)

![Top 10 Random Forest Price Drivers and Lasso L1 Shrinkage](images/07_feature_importance_and_lasso.png)
- **Random Forest Top Drivers:** Four numerical features account for **92.2%** of predictive power: **Truck Age (51.26%)**, **Truck Mileage (23.00%)**, **Horsepower (12.35%)**, and **Number of Speeds (5.59%)**.
- **Lasso (`L1`) Shrinkage:** Automatically shrank 6 redundant baseline categories (`Engine: CUMMINS`, `Brand: FREIGHTLINER`, `Transmission: Automatic`, `Brand: MACK`, `Brand: WESTERN STAR`, `Engine: MACK`) to `$0.00` while isolating clear brand adjustments (`Peterbilt +$8,962`, `International -$13,429`).

## 5. X Company Fleet Valuation Summary

Because `truck-finance` does not record horsepower, gear count, or transmission, a **3-Feature Comparable Random Forest** (`truck_brand`, `truck_age`, `truck_mileage`; held-out test `R² = 0.7149`, `MAE = $10,130`) was trained on clean market listings to value X Company's **322 unique active trucks**:

| Active Fleet Ownership Group (`status = ACTIVE`) | Total Active | Estimable Units | Missing Odometer | Median Est. Advertised Price | Positive Book FMV Units | Avg. Book FMV vs. Avg. Est. Market |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Company / Potential Ownership** (`Financed`, `Lease Purchase`) | 120 | **119 (99.2%)** | 1 | $140,319 | 40 | $73,021 vs. $82,665 (+$9,644) |
| **Operating Lease** | 124 | **115 (92.7%)** | 9 | $141,856 | 15 | $71,518 vs. $89,432 (+$17,914) |
| **Owner-Operator Owned** (External Drivers) | 78 | **74 (94.9%)** | 4 | $40,288 | 0 | No book FMV recorded |
| **Total Active Fleet** | **322** | **308 (95.7%)** | **14 (4.3%)** | **$105,638** | **55** | **$72,611 vs. $84,511 (+$11,899)** |

- **95.7% Active Coverage:** **308 active trucks** received preliminary market estimates, while **14 active trucks** lacked odometer readings and were flagged for immediate data verification (`636` of all `955` historical + active records lack odometers, primarily retired units).
- **Retail Asking vs. Accounting Book Spread (`+$11,899` / `+16.4%`):** Across the **55 active units** with positive recorded `fair_market_value > $0`, estimated advertised prices average **`$84,511`** vs. **`$72,611`** book FMV, reflecting dealer reconditioning, retail margin, and negotiation room above conservative accounting book value.

## 6. Power BI 3-Page Dashboard

The compiled 3-page interactive **Power BI Desktop workbook ([`powerbi/TRUCKS.pbix`](powerbi/TRUCKS.pbix))** is included directly in this repository alongside full DAX formulas and data-model notes in [`powerbi/DAX_Measures_and_Guide.md`](powerbi/DAX_Measures_and_Guide.md).

- **Page 1 — Market Overview:** Top KPI cards (`5,325` listings, `$57,900` median price, `$63,840` mean price, `477k` avg miles, `4.98` yrs avg age), brand resale bar chart, model-year depreciation curve, and Brand / Year / Transmission slicers.

![Page 1 - Market Overview](images/dashboard/page1_market.png)
- **Page 2 — Price Drivers & ML Insights:** Mileage vs. price scatter plot, horsepower & transmission price tiers, Top 10 feature importance visual, and ML accuracy cards (`R² = 87.8%`, `MAE = $6,917`).

![Page 2 - Price Drivers & ML Insights](images/dashboard/page2_ml.png)
- **Page 3 — X Company Fleet Valuation:** Active fleet register separating X Company's `120` Financed/Lease-Purchase units from external Owner-Operator rigs, comparing Book FMV against Estimated Market Price, and highlighting the `14` active units needing odometer verification.

![Page 3 - X Company Fleet Valuation](images/dashboard/page3_fleet.png)

## 7. Assumptions & Limitations

- **Advertised Asking Prices ≠ Final Sale Prices:** `truck-paper` reflects public dealer *asking* prices prior to buyer negotiation, fleet-lot discounts, or trade-in adjustments (closed transactions typically settle 5%–15% lower).
- **Preliminary Benchmarks, Not Formal Appraisals:** ML predictions do not inspect physical wear, tire tread, accident history, or engine/DPF condition; mechanical inspection is required before binding sale or buyout decisions.
- **US Market Data Scope:** Marketplace listings reflect US Class-8 commercial supply and regional demand, which may differ from local market liquidity and tax/import structures.
- **Incomplete Internal Financial Coverage:** Roughly **`48.14%`** of `truck-finance` financial fields are blank (plus `447` `$0` FMV placeholders) and horsepower/transmission specs are unrecorded, restricting fleet scoring to 3 shared attributes and FMV comparisons to 55 active units.

## 8. How to Run Locally (VS Code)

1. **Clone the repository and install Python libraries:**
   ```bash
   git clone https://github.com/VhmedSherif/used-truck-market-valuation.git
   cd used-truck-market-valuation
   python -m pip install -r requirements.txt
   ```
   *(On Windows, if `python` uses the Python Launcher, run `py -m pip install -r requirements.txt`.)*

2. **Open and run in VS Code:**
   - Both datasets ([`data/truck-paper.xlsx`](data/truck-paper.xlsx) and [`data/truck-finance.xlsx`](data/truck-finance.xlsx)) are pre-included inside `data/`.
   - Open the folder in **VS Code** (`code .`), open [`notebooks/Team4_Fleet_Valuation.ipynb`](notebooks/Team4_Fleet_Valuation.ipynb), select your Python interpreter in the top-right corner, and click **Run All**.
   - Open [`powerbi/TRUCKS.pbix`](powerbi/TRUCKS.pbix) in **Power BI Desktop** to explore the 3-page interactive dashboard.
