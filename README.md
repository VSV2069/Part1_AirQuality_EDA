<div align="center">

<img src="assets/banner.svg" alt="Air Quality in Armenian Cities" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458?logo=pandas&logoColor=white)
![BeautifulSoup](https://img.shields.io/badge/BeautifulSoup-web%20scraping-4B8BBE)
![Open-Meteo](https://img.shields.io/badge/Open--Meteo-API-f2a03d)
![seaborn](https://img.shields.io/badge/seaborn-visualisation-3b6ea5)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)

**At which hours, in which seasons and in which Armenian cities is the air cleanest — for walking, exercising or simply opening the windows?**

[Overview](#-overview) · [Pipeline](#-pipeline) · [Sources](#-data-sources) · [Cleaning](#-data-cleaning) · [Preprocessing](#-transformation--preprocessing) · [Findings](#-key-findings) · [Data quality](#-data-quality-lessons) · [Part II](#-implications-for-machine-learning) · [Run it](#-run-it-yourself)

</div>

---

## 📌 Overview

This is **Part I (Data Preprocessing and Exploratory Data Analysis)** of a two-part course project. The notebook builds its own dataset from **three web-scraping sources and three APIs**, cleans and preprocesses it with a justification for every step, and explores when the air is cleanest. Part II is [Parkinson's Voice Classification](https://github.com/VSV2069/Parkinsons_ML).

<table>
<tr>
<td align="center"><h2>131,400</h2>hourly rows</td>
<td align="center"><h2>15</h2>Armenian cities</td>
<td align="center"><h2>8,760</h2>hours per city<br/><sub>29 Nov 2025 – 28 Nov 2026</sub></td>
<td align="center"><h2>6</h2>data sources<br/><sub>3 scraped · 3 APIs</sub></td>
<td align="center"><h2>11</h2>pollutant & weather<br/>variables</td>
</tr>
</table>

> [!TIP]
> **The everyday answer:** go outside in the **early afternoon (≈ 14:00)**, ideally in **spring**. Avoid **calm winter evenings (20:00–22:00)** in valley cities like Yerevan.

---

## 🧭 Pipeline

```mermaid
flowchart LR
    subgraph S["🌐 Scraping (robots.txt checked)"]
        W1["Wikipedia<br/>city infoboxes"]
        W2["Wikipedia<br/>list of cities (ArmStat)"]
        W3["worldpopulationreview.com"]
    end
    subgraph A["🔌 APIs (JSON)"]
        E["Open-Meteo<br/>Elevation"]
        Q["Open-Meteo<br/>Air Quality"]
        H["Open-Meteo<br/>Historical Weather"]
    end
    S --> M["🔗 Merge<br/>city × hour panel"]
    A --> M
    M --> C["💾 Cache to CSV"]
    C --> U["🔍 Understand<br/>types · stats · issues"]
    U --> CL["🧹 Clean<br/>types · duplicates · invalid<br/>gaps ≤ 6 h · 2nd-source fill<br/>IQR peak flags"]
    CL --> T["⚙️ Transform<br/>time features · sin/cos<br/>log · one-hot · scaling<br/>daily aggregation"]
    T --> EDA["📊 EDA<br/>uni · bi · multivariate<br/>trends · cross-source"]
    EDA --> F["💡 Findings &<br/>ML implications"]
    T --> O[("air_clean.csv<br/>air_model_ready.csv")]

    style F fill:#dff3e6,stroke:#3fa66b
    style O fill:#e6f0fa,stroke:#3b6ea5
```

---

## 🌐 Data sources

| Source | Method | What it gives |
|---|---|---|
| Wikipedia — city pages | **scraping** (BeautifulSoup, infobox) | coordinates, population, elevation |
| Wikipedia — *List of cities and towns in Armenia* | **scraping** (HTML table, `rowspan`/`colspan` expanded) | province, population by census year (ArmStat) |
| worldpopulationreview.com | **scraping** (a different website) | population estimate, annual change |
| Open-Meteo Elevation | API | elevation from Copernicus DEM (90 m) |
| Open-Meteo Air Quality | API | PM2.5, PM10, NO₂, SO₂, O₃, CO — hourly |
| Open-Meteo Historical Weather | API | temperature, humidity, precipitation, wind, pressure |

<details>
<summary><b>🏙️ The 15 cities</b></summary>
<br/>

Yerevan · Gyumri · Vanadzor · Vagharshapat · Hrazdan · Abovyan · Kapan · Armavir · Gavar · Artashat · Ijevan · Sevan · Goris · Dilijan · Ashtarak

A Wikipedia page is accepted only if its coordinates fall **inside Armenia**, so places with the same name elsewhere are rejected.
</details>

**Target variable:** `pm2_5` — fine particulate matter (µg/m³), the pollutant most harmful to health and the one the **WHO daily guideline (≤ 15 µg/m³)** refers to. Modelling uses `log_pm2_5`.

---

## 🧹 Data cleaning

Every step has a reason, not just a line of code.

| Problem | Technique | Why |
|---|---|---|
| Wrong types | `time` → datetime; scraped text → numbers via regex | handles thousands separators, Unicode minus, ranges (Goris `1,250–1,520 m` → midpoint) |
| Inconsistent formats | strip names, remove `(Armenian)` / `[a]` footnotes, `"—"` → `"Yerevan"` | the same city from different sources must merge into one value |
| Duplicates | drop repeated `city` + `time` | one city has one value per hour |
| Invalid values | outside physical limits → NaN (humidity > 100 %, negative PM, temp outside −45…50 °C) | impossible values are not trusted |
| Logic errors | count rows where PM2.5 > PM10 | PM10 *contains* PM2.5 |
| Short gaps | time interpolation, **only ≤ 6 h, within one city** | air and weather change smoothly; long gaps would be invented data |
| Missing target | rows **dropped**, never filled | a model must not learn our guesses |
| Missing population / elevation | filled from a **second independent source**, median only as last resort, plus `_missing` flag | the median of other cities is very wrong for a capital or a valley city |
| Outliers | per-city IQR rule → **flagged** (`is_peak`), **not deleted** | peaks are real pollution episodes — exactly what people need to avoid |

```mermaid
flowchart LR
    P["Hour with high PM2.5"] --> Q{"Passes physical<br/>validity checks?"}
    Q -- no --> N["→ NaN<br/>(invalid)"]
    Q -- yes --> R{"> Q3 + 1.5·IQR<br/>of its own city?"}
    R -- no --> K["normal hour"]
    R -- yes --> F["🚩 flag is_peak = 1<br/>keep the row<br/>log transform softens it"]
    style F fill:#fff4dd,stroke:#f2a03d
```

---

## ⚙️ Transformation & preprocessing

| Technique | What | Why |
|---|---|---|
| Time features | `hour`, `month`, `weekday`, `weekend`, `season` | the question is *when* the air is cleaner |
| Cyclical encoding | `sin` / `cos` of hour and month | 23:00 is next to 00:00, December next to January |
| Log transform | `log_pm2_5 = log(1 + pm2_5)` | skew drops from **1.13 → −0.61** |
| One-hot encoding | `city` | no fake order between cities |
| Scaling | `StandardScaler` | CO ≈ 100s vs SO₂ ≈ 1 |
| Aggregation | hourly → daily (mean, max, rain sum), days with ≥ 18 h only | matches the WHO **daily** guideline |
| Feature selection | drop `pm10`, `pm_ratio` (leakage), constant and ID columns | PM10 would "give away" the target |

---

## 💡 Key findings

### 1 · Location matters most — valley vs mountains

<p align="center"><img src="assets/city_pm25.png" width="90%" alt="PM2.5 by city"/></p>

Low cities in the **Ararat valley** have almost **twice** the PM2.5 of higher and northern towns. At city level, elevation correlates with PM2.5 at **ρ ≈ −0.6**, while population barely matters (**ρ ≈ 0.08**): *terrain, not city size, decides the air.*

### 2 · When to go outside

<table>
<tr>
<td width="55%"><img src="assets/seasons.png" alt="PM2.5 by season"/></td>
<td>

| | Best | Worst |
|---|---|---|
| 🕑 **Hour** | **≈ 14:00**<br/><sub>12:00–15:00 by city — the ground-level air mixes most</sub> | **20:00–22:00** |
| 🌸 **Season** | **Spring** (median 7.9) | Summer typical level (9.7); winter peaks (mean 11.0) |
| 🌦️ **Weather** | rain, wind | calm, high-pressure air |
| 📍 **Place** | Gavar, Vanadzor | Yerevan area |

</td>
</tr>
</table>

### 3 · How often is the air unhealthy?

<p align="center"><img src="assets/who_exceedance.png" width="90%" alt="WHO exceedance"/></p>

### 4 · What drives PM2.5 hour to hour

<p align="center"><img src="assets/drivers.png" width="90%" alt="Spearman correlations"/></p>

- **SO₂ and NO₂** share combustion sources with PM2.5 — traffic, heating, industry.
- **High surface pressure** means calm, stable air that **traps** pollution.
- **Rain and wind clean** the air. No single variable explains pollution — the *combination* of calm air, high pressure and no rain does.
- **PM10 ≈ PM2.5** (ρ = 0.90) because PM10 contains PM2.5 → removed from the model-ready file as leakage.

### 5 · Peaks and episodes

About **2.2 % of hours** are peaks by the per-city IQR rule. The largest all happened on the evening of **25 Dec 2025** (PM2.5 **49.6 µg/m³** at 21:00) in Yerevan, Vagharshapat and Artashat, with wind of only 0.4–4.2 km/h — a real winter pollution episode, kept and flagged.

<details>
<summary><b>🏘️ Side finding: population change from the scraped data</b></summary>
<br/>
<p align="center"><img src="assets/population_change.png" width="85%" alt="Population change"/></p>
</details>

---

## 🧪 Data quality lessons

> [!WARNING]
> **The air data are model estimates, not sensor measurements.** Open-Meteo uses Copernicus CAMS on a ~45 km grid. Cities in the same grid cell have **identical PM2.5 series**:
> **Yerevan = Vagharshapat = Artashat** and **Hrazdan = Abovyan = Sevan** — they are not independent observations.

- The API data were complete: **0 missing, 0 duplicates, 0 invalid** values in the 11 pollutant and weather columns.
- The scraped data were not: missing infobox values (population of Yerevan and Artashat, elevation of Artashat), an elevation written as a range (Goris), and population figures that differ by **more than 10 %** between sources for some cities (different years and methods). All gaps were filled from a second source.
- **One year only**, so the seasonal pattern rests on a single cycle.

---

## 🤖 Implications for machine learning

```mermaid
flowchart TB
    T["🎯 Target: log_pm2_5 (regression)"]
    S["⏱️ Split by TIME, not randomly<br/>neighbouring hours are near-identical"]
    F["📏 Fit scaler & imputation on the training period only"]
    G["🧩 Treat cities in one grid cell as one group<br/>group-aware CV, or keep one city"]
    X["✅ Use: hour & month (sin/cos), elevation, SO₂, NO₂,<br/>pressure, wind, precipitation<br/>❌ Do not use: PM10"]
    T --> S --> F --> G --> X
```

---

## 🚀 Run it yourself

```bash
git clone https://github.com/VSV2069/Part1_AirQuality_EDA.git
cd Part1_AirQuality_EDA
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Part1_AirQuality_EDA.ipynb
```

Run **Kernel → Restart & Run All**.

- The **first run downloads** the data and caches it next to the notebook: `cities_raw.csv`, `cities_extra_raw.csv`, `elevation_api.csv`, `air_weather_raw.csv`.
- Failed downloads are **not** cached, so the next run tries again. Set `REFRESH = True` to force a fresh download.
- Outputs: **`air_clean.csv`** (cleaned panel) and **`air_model_ready.csv`** (encoded, scaled, leakage-free features).
- The time window is the **last 365 days** up to a week before today, so re-running later gives a different period — check the printed numbers in section 6.

<details>
<summary><b>📁 Notebook structure</b></summary>

```text
Part1_AirQuality_EDA.ipynb
├── 1. Data collection
│   ├── 1.1   Scraping — Wikipedia infoboxes
│   ├── 1.1b  Scraping — Wikipedia list of cities (ArmStat)
│   ├── 1.1c  Scraping — worldpopulationreview.com
│   ├── 1.1d  API — elevation
│   └── 1.2   API — hourly air quality + weather
├── 2. Data understanding
├── 3. Data cleaning (+ outliers)
├── 4. Transformation and preprocessing
├── 5. EDA
│   ├── 5.1 Univariate & distributions
│   ├── 5.2 Bivariate & group analysis
│   ├── 5.3 Correlation & multivariate
│   ├── 5.4 Trends — when to go outside?
│   └── 5.5 Cross-source validation
└── 6. Analytical conclusions
```
</details>

---

<div align="center">

**Attribution:** [Open-Meteo.com](https://open-meteo.com/) · Copernicus Atmosphere Monitoring Service (CAMS) · Wikipedia · worldpopulationreview.com
<sub>Open-Meteo data are free for non-commercial use.</sub>

Made by [**VSV2069**](https://github.com/VSV2069) · Part I of the ML course project · Part II: [Parkinson's Voice Classification](https://github.com/VSV2069/Parkinsons_ML)

</div>
