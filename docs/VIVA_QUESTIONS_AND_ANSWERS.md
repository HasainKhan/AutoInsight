# Viva questions and answers – AutoInsight AI

*Conceptual answers only. Wherever a question needs your actual numbers, use the values from your own
`results/` folder; none are filled in here because none exist until you run the pipeline on real data.*

**1. What problem does your project solve?**
It helps buyers, dealers and analysts judge used-car listing prices and understand market structure and
depreciation, using ML prediction, explanations and dashboards.

**2. Why did you predict the *listing* price and not the *selling* price?**
Public datasets contain asking prices from listing platforms; final transaction prices are not recorded. So the
model estimates what a similar car is *listed* at.

**3. Which datasets did you use and how did you verify them?**
Answer from your provenance table (`results/data_provenance.json`, `docs/DATASET_SOURCES.md`): source, licence,
file, row count. If Cars24 was not verified, say plainly that only CarDekho was integrated.

**4. How did you handle missing values?**
Cleaning never fills values. Imputation (median for numeric, a "missing" category for categorical) happens inside the
scikit-learn pipeline and is fitted on training data only.

**5. How did you prevent data leakage?**
Fixed rule-based cleaning; split before fitting; imputer/scaler/encoder inside the pipeline; hyper-parameter search with
cross-validation on the training split; model chosen by CV score, test set touched once for reporting; price-derived columns
never used as inputs (there is a unit test).

**6. Why a log-transformed target?**
Prices are right-skewed and effects are roughly multiplicative (a 10-year-old car loses a percentage of its value). Training
on log(1+price) stabilises variance; predictions are converted back to rupees and evaluated on the rupee scale.

**7. Explain MAE, RMSE, R² and MAPE.**
MAE = mean |error|; RMSE = square root of mean squared error (penalises big errors); R² = share of variance explained
(1 = perfect, 0 = no better than predicting the mean); MAPE = mean |error| / actual in %.

**8. How did you select the best model?**
By lowest mean cross-validated RMSE on the training split – not by test score – so the test set remains an unbiased estimate.

**9. Why compare Linear Regression, Decision Tree, Random Forest and XGBoost?**
Linear regression is an interpretable baseline; a single tree captures non-linearity but overfits; Random Forest averages many trees
(lower variance); XGBoost builds trees sequentially to correct errors with regularisation.

**10. How does a Random Forest work?**
It trains many decision trees on bootstrap samples with random feature subsets at each split and averages their predictions.

**11. How does gradient boosting (XGBoost) differ?**
Trees are added one after another, each fitted to the residual errors of the current ensemble, with shrinkage (learning rate) and regularisation.

**12. What is overfitting and how did you detect it?**
A model memorising training noise. Detected by a large gap between cross-validation/training performance and test performance;
reduced with depth limits, minimum leaf size and cross-validated tuning.

**13. What is cross-validation?**
The training data is split into K folds; the model is trained on K–1 and validated on the remaining fold, rotating K times.

**14. Why randomised search instead of grid search?**
It samples the parameter space and is usually far cheaper while finding comparably good settings (Bergstra and Bengio, 2012).

**15. What is SHAP?**
A method based on Shapley values that assigns each feature a contribution to a prediction relative to a baseline; contributions sum to the
difference between the prediction and the baseline.

**16. Are SHAP explanations causal?**
No. They explain how the model uses inputs, based on associations in listing data. Changing a car's fuel type would not necessarily change its real price as SHAP suggests.

**17. Why are SHAP values in log units in your project?**
The model predicts log price, so contributions add in log space; exp(value) – 1 approximates a percentage effect.

**18. How do you ensure the Streamlit app preprocesses like training?**
Both use the same `features/engineering.py` functions and the saved pipeline (imputer, encoder, model are inside it); a test asserts
identical outputs.

**19. What input validation does the app perform?**
Required fields, numeric type checks, allowed ranges (config), and warnings for unseen brands/models or values outside the training range.

**20. What does the Power BI star schema contain?**
One fact table (listings) and dimensions for brand, fuel, source, year and location, plus summary/ML tables. Relationships are one-to-many from dimension to fact.

**21. Difference between listing frequency and demand?**
Frequency counts how many ads exist; demand reflects buyers' behaviour (searches, sales), which these datasets do not measure.

**22. How did you handle outliers?**
Flagged with the IQR rule on log-price and kilometres but kept; only values violating domain rules (impossible years/prices/kms) were removed.

**23. How did you deal with price units (lakh vs rupees)?**
A declared or auto-detected multiplier converts to rupees; the decision is logged per file so it can be audited and overridden in config.

**24. What are the limitations of your system?**
Listing prices only; no condition/accident/service data; dataset snapshot; platform differences; possible duplicate listings of the same car; extrapolation risk.

**25. How would you improve it?**
Add listing dates and condition data, prediction intervals, variant-level features, time-based validation, deployment and monitoring.

**26. Why is a time-based split not used?**
The datasets have no reliable listing date. With dated data a time-based split would be preferable to avoid optimistic estimates.

**27. What is the role of `reference_year`?**
Vehicle age = reference year – manufacturing year. It is fixed in config for reproducibility.

**28. Why did you use one-hot encoding with a minimum frequency?**
Rare categories would create unstable columns; grouping them as "infrequent" improves robustness, and unseen categories at prediction time do not crash the model.

**29. How did you test the system?**
Unit tests for parsing, cleaning, features, validation, metrics; integration tests running the whole pipeline; tests for persistence, train/test disjointness,
leakage, reproducibility and Power BI export integrity.

**30. What would you do if XGBoost were not installed?**
The pipeline skips it, records the reason in `metrics.json`, and compares the remaining models – it never reports a result for a model that did not run.
