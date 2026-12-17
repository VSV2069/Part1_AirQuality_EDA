# Part I — Data Preprocessing and Exploratory Data Analysis
## Air quality and weather in Armenian cities: when is the best time to go outside?

A Jupyter notebook that builds a dataset of **131,400 hourly observations for 15 Armenian cities**, cleans and preprocesses it, and explores at which hours, seasons and places the air is cleanest.

### Data sources
| Source | Method | Data |
|---|---|---|
| Wikipedia city pages | web scraping (infobox) | coordinates, population, elevation |
| Wikipedia "List of cities and towns in Armenia" | web scraping (HTML table) | province, population by census year (ArmStat) |
| worldpopulationreview.com | web scraping | population estimate, annual change |
| Open-Meteo Elevation | API | elevation (Copernicus DEM, 90 m) |
| Open-Meteo Air Quality | API | PM2.5, PM10, NO₂, SO₂, O₃, CO (hourly) |
| Open-Meteo Historical Weather | API | temperature, humidity, precipitation, wind, pressure |

### What the notebook does
1. **Data collection:** scraping (with `robots.txt` checks) and API calls, cached to CSV.
2. **Data understanding:** size, types, target (`pm2_5`), structure, statistics and quality issues.
3. **Data cleaning:** type and format fixes, duplicates, invalid values, logic checks, short-gap interpolation, second-source filling and IQR outlier flags. Every step has a justification.
4. **Transformation:** time features, cyclical encoding, log transform, one-hot encoding, scaling, daily aggregation and leakage-aware feature selection.
5. **EDA:** univariate, bivariate, multivariate, correlation, group, trend and cross-source analysis.
6. **Analytical findings** and implications for the ML stage.

### Key findings (29 Nov 2025 – 28 Nov 2026)
- **Valley vs mountains:** valley cities (Yerevan, Vagharshapat, Artashat) have about **twice** the PM2.5 of mountain towns (Gavar is the cleanest).
- **Best time to go outside:** around **14:00**, and spring is the cleanest season.
- **WHO daily limit:** exceeded on **38 %** of days in the Yerevan area vs **3 %** in Gavar.
- **Weather:** calm, high-pressure air traps pollution; rain and wind clean it.
- **Data quality:** some nearby cities have identical values because they share one cell of the air-quality model.

### Run
```bash
pip install -r requirements.txt
jupyter notebook Part1_AirQuality_EDA.ipynb
```
Run **Kernel → Restart & Run All**. The first run downloads the data and caches it next to the notebook (`cities_raw.csv`, `cities_extra_raw.csv`, `elevation_api.csv`, `air_weather_raw.csv`). Failed downloads are not cached, so the next run tries again. Outputs: `air_clean.csv` and `air_model_ready.csv`.

**Attribution:** Open-Meteo.com, Copernicus Atmosphere Monitoring Service (CAMS), Wikipedia, worldpopulationreview.com.
