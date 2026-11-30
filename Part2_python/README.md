
# Part 2 - Python Traffic Analytics

## Project Overview
This project uses Python to clean, analyse and
visualise the Metro Interstate Traffic Volume dataset.

## Project Files
- pipeline.py - Data cleaning and validation
- feature_engineering.py - Feature creation
- visualizations.py - Traffic charts
- mini_app/traffic_app.py - Command-line application
- cleaned_traffic.csv - Cleaned dataset
- feature_engineered_traffic.csv - ML-ready dataset
- figures/ - Saved charts and interpretations
- pipeline.log - Processing logs

## Tools Used
Python, Pandas, NumPy, Matplotlib and GitHub.

## How to Run
Run the following commands from the main
smart-city-traffic-capstone folder:

python Part2_python/pipeline.py
python Part2_python/feature_engineering.py
python Part2_python/visualizations.py

## Mini Application
python Part2_python/mini_app/traffic_app.py date 2017-09-04
python Part2_python/mini_app/traffic_app.py busy
python Part2_python/mini_app/traffic_app.py compare

## Logging
The project uses Python's logging module.

- DEBUG: Intermediate calculations
- INFO: Successful processing steps
- WARNING: Data cleaning and corrections
- ERROR: Problems preventing normal execution

Logs are displayed in the console and recorded
in Part2_python/pipeline.log.

## Data Cleaning
The original dataset contains 48,204 records.
After removing 17 duplicate rows, 48,187 records
remain. Invalid temperature and rainfall values
were handled using monthly medians.

## Limitations
The dataset covers one traffic corridor.
Some timestamps are repeated, and historical
traffic patterns may not reflect current conditions.
