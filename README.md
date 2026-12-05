# Part I — Data Preprocessing and Exploratory Data Analysis
## Air quality and weather in Armenian cities: when is the best time to go outside?

Jupyter notebook that collects data on Armenian cities (web scraping from Wikipedia and other sources, plus air-quality and weather data), cleans and preprocesses it, and explores at which hours and months the air is cleanest.

### Files
- `Part1_AirQuality_EDA.ipynb` — the full notebook (data collection, preprocessing, EDA, conclusions)

### Run
```bash
pip install -r requirements.txt
jupyter notebook Part1_AirQuality_EDA.ipynb
```
The notebook downloads its data on the first run and saves raw CSVs next to it (`cities_raw.csv`, `cities_extra_raw.csv`, `air_weather_raw.csv`).
