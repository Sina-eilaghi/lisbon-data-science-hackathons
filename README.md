# Lisbon Data Science Academy hackathons

Notebooks from four hackathons in the Data Science Bootcamp at Lisbon Data Science Academy. We worked
in teams, and these are my own versions of the notebooks.

Sina Eilaghi

| Hackathon | Task | Notebook |
|---|---|---|
| 1 | Binary classification of online-shop orders | [orders_classification](hackathon_1_binary_classification/orders_classification.ipynb) |
| 2 | Predict an hourly count from weather data that had to be collected from several sources | [hackathon_2_data_wrangling](hackathon_2_data_wrangling) |
| 3 | Forecast hourly power use one week ahead | [power_forecasting](hackathon_3_time_series/power_forecasting.ipynb) |
| 4 | Predict a song's genre from its lyrics | [genre_classification](hackathon_4_text_classification/genre_classification.ipynb) |

## What is in each one

**1. Binary classification.** Cleaning the orders, grouping rare categories of the address-check code
and the payment method, scaling the numeric fields, and ranking the features by importance.

**2. Data wrangling.** Four notebooks, in order. `01_collect_sources` pulls data from a SQL database,
an API and a web page. `02_merge_sources` joins them with the data files. `03_eda_and_baseline` is the
exploration and a first Random Forest baseline. `04_feature_engineering_and_model` adds weather
severity groups, season and month dummies, a weekend flag and rolling temperature, and fits a linear
regression.

**3. Time series.** Lagged and differenced features, rolling statistics and hour and month effects,
predicted one hour at a time over 168 hours. A grid search compared the feature sets and models, and
the final model is a gradient boosting regressor with two lags.

**4. Text classification.** spaCy processing, TF-IDF, and features I added by hand: repeated phrases,
punctuation counts and genre keyword counts. In my last run the validation F1 was about 0.67 and the
accuracy about 0.71.

## Notes

- The data is not included, and neither are the instructors' solutions. The notebooks expect the files
  the hackathons provided, in a `data` folder next to each notebook.
- Hackathons 3 and 4 started from the course's template, so the imports, the data loading and a few
  helper functions come from it. The features, the experiments and the models are ours.
- In `01_collect_sources` the database login and the addresses are replaced by placeholders. Outputs
  that listed individual orders or song lyrics, and error messages, have been removed.
- These are working notebooks, so some cells are rough.
