# Power BI Dashboard (`powerbi/TRUCKS.pbix`)

- **Workbook File:** [`TRUCKS.pbix`](TRUCKS.pbix) (3-page interactive Power BI Desktop report)

## 1. Data Model Architecture (Strict Disconnected Rule)
The semantic model imports the three clean outputs produced by `notebooks/Team4_Fleet_Valuation.ipynb`:
- `clean_truck_paper` (`5,325` cleaned US used-truck listings)
- `fleet_market_estimates` (`955` deduplicated X Company fleet units; `322` `ACTIVE`)
- `model_feature_importance` (`21` encoded features with Random Forest & Lasso L1 metrics)

In **Model View**, `clean_truck_paper` and `fleet_market_estimates` remain strictly disconnected on `id` and `unit_id`.

## 2. Three-Page Dashboard Overview
1. **1. Market Overview:** 5 KPI Cards (`5,325` listings, `$57,900` median price, `$63,840` average price, `477,028` average miles, `4.98` yrs average age), Brand Comparison Bar Chart, Model-Year Depreciation Line Chart, and Brand / Year / Transmission Slicers.
2. **2. Price Drivers & ML:** Best Model Accuracy Cards (`R² = 87.8%`, `MAE = $6,917`), Mileage vs. Price Scatter Plot, Price by Transmission Type, and Random Forest Feature Importance Bar Chart.
3. **3. X Company Fleet:** Active Fleet Coverage KPIs (`308` estimable units vs. `14` missing odometer units), Ownership Slicer separating `Company / Potential Ownership` (`120` units) from `Owner-Operator` (`78` units), Book FMV vs. Estimated Market Price comparison (`+$11,899` spread on `55` positive-FMV trucks), and Truck-Level Valuation Register.

## 3. Core DAX Measures
```dax
Total Market Listings = COUNTROWS('clean_truck_paper')
Median Advertised Price = MEDIAN('clean_truck_paper'[truck_price])
Average Advertised Price = AVERAGE('clean_truck_paper'[truck_price])
Average Market Mileage = AVERAGE('clean_truck_paper'[truck_mileage])
Average Market Age = AVERAGE('clean_truck_paper'[truck_age])

Active Fleet Count = CALCULATE(COUNTROWS('fleet_market_estimates'), 'fleet_market_estimates'[status] = "ACTIVE")
Estimable Active Trucks = CALCULATE(COUNTROWS('fleet_market_estimates'), 'fleet_market_estimates'[status] = "ACTIVE", 'fleet_market_estimates'[can_estimate] = TRUE())
Active Trucks Needing Odometer = [Active Fleet Count] - [Estimable Active Trucks]
Fleet Data Coverage % = DIVIDE([Estimable Active Trucks], [Active Fleet Count], 0)
Avg Estimated Market Price = CALCULATE(AVERAGE('fleet_market_estimates'[estimated_market_price]), 'fleet_market_estimates'[status] = "ACTIVE")
Avg Recorded Book FMV = CALCULATE(AVERAGE('fleet_market_estimates'[recorded_fmv_clean]), 'fleet_market_estimates'[status] = "ACTIVE")
Avg Market vs FMV Spread ($) = AVERAGEX(FILTER('fleet_market_estimates', 'fleet_market_estimates'[status] = "ACTIVE" && NOT(ISBLANK('fleet_market_estimates'[recorded_fmv_clean]))), 'fleet_market_estimates'[estimated_market_price] - 'fleet_market_estimates'[recorded_fmv_clean])
```
