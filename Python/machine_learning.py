from statistical_analysis import *

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

# The columns each kind of preparation is applied to
text_column = "recall_text"
category_columns = ["unit", "channel"]
number_columns = ["log_quantity", "quantity_missing", "log_products"]

# 5-fold cross-validation (shuffled so the folds mix all years)
cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_preprocessor():
    """A new copy of the preparation step: text to TF-IDF, categories to one-hot, numbers scaled."""
    return ColumnTransformer([
        ("text", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_features=5000), text_column),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), category_columns),
        ("num", StandardScaler(), number_columns),
    ])


def make_text_pipeline():
    """A new copy of the text-only pipeline (used as the baseline and inside the stacked model)."""
    return Pipeline([
        ("prep", ColumnTransformer([("text", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_features=5000), text_column)])),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced")),
    ])


def make_structured_prep():
    """A new copy of the preparation for the structured columns only (used by the stacked model and a neural network)."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=5), category_columns),
        ("num", StandardScaler(), number_columns),
    ])

probs_time = {}
searches_time = {}

# 1. Baseline: text only
text_pipeline_time = make_text_pipeline()
text_pipeline_time.fit(train_events, y_train_time)
probs_time["Text only (baseline)"] = text_pipeline_time.predict_proba(test_events)[:, 1]

# 2. Logistic Regression pipeline, tuned with 5-fold cross-validation
lr_pipeline = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))])

lr_search_time = GridSearchCV(lr_pipeline, {"model__C": [0.1, 0.3, 1, 3]}, cv=cv_folds, scoring="average_precision", n_jobs=-1)
lr_search_time.fit(train_events, y_train_time)

probs_time["Logistic Regression"] = lr_search_time.predict_proba(test_events)[:, 1]
searches_time["Logistic Regression"] = lr_search_time

print("Logistic Regression: best settings", lr_search_time.best_params_)

# 3. Random Forest pipeline, tuned with cross-validation
rf_pipeline = Pipeline([("prep", make_preprocessor()), ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1))])

rf_search_time = GridSearchCV(rf_pipeline, {"model__min_samples_leaf": [1, 3]}, cv=cv_folds, scoring="average_precision", n_jobs=1)
rf_search_time.fit(train_events, y_train_time)

probs_time["Random Forest"] = rf_search_time.predict_proba(test_events)[:, 1]
searches_time["Random Forest"] = rf_search_time

print("Random Forest: best settings", rf_search_time.best_params_)

# 4. Stacked Gradient Boosting
# Step A: an honest text score for every training event (each score comes from a model that did not see that event)
text_score_train = cross_val_predict(make_text_pipeline(), train_events, y_train_time, cv=cv_folds, method="predict_proba")[:, 1]
text_score_test = text_pipeline_time.predict_proba(test_events)[:, 1]

# Step B: gradient boosting combines the text score with the structured features
structured_prep_time = make_structured_prep()

stack_train = np.column_stack([text_score_train, structured_prep_time.fit_transform(train_events)])
stack_test = np.column_stack([text_score_test, structured_prep_time.transform(test_events)])

boost_time = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=42)
boost_time.fit(stack_train, y_train_time)

probs_time["Stacked Gradient Boosting"] = boost_time.predict_proba(stack_test)[:, 1]

print("Stacked Gradient Boosting trained.")

probs_firm = {}
searches_firm = {}

text_pipeline_firm = make_text_pipeline()
text_pipeline_firm.fit(firm_train_events, y_train_firm)
probs_firm["Text only (baseline)"] = text_pipeline_firm.predict_proba(firm_test_events)[:, 1]

lr_search_firm = GridSearchCV(lr_pipeline, {"model__C": [0.1, 0.3, 1, 3]}, cv=cv_folds, scoring="average_precision", n_jobs=-1)
lr_search_firm.fit(firm_train_events, y_train_firm)

probs_firm["Logistic Regression"] = lr_search_firm.predict_proba(firm_test_events)[:, 1]
searches_firm["Logistic Regression"] = lr_search_firm

print("Logistic Regression: best settings", lr_search_firm.best_params_)

rf_search_firm = GridSearchCV(rf_pipeline, {"model__min_samples_leaf": [1, 3]}, cv=cv_folds, scoring="average_precision", n_jobs=1)
rf_search_firm.fit(firm_train_events, y_train_firm)

probs_firm["Random Forest"] = rf_search_firm.predict_proba(firm_test_events)[:, 1]
searches_firm["Random Forest"] = rf_search_firm

print("Random Forest: best settings", rf_search_firm.best_params_)

text_score_train_f = cross_val_predict(make_text_pipeline(), firm_train_events, y_train_firm, cv=cv_folds, method="predict_proba")[:, 1]
text_score_test_f = text_pipeline_firm.predict_proba(firm_test_events)[:, 1]

structured_prep_firm = make_structured_prep()

stack_train_f = np.column_stack([text_score_train_f, structured_prep_firm.fit_transform(firm_train_events)])
stack_test_f = np.column_stack([text_score_test_f, structured_prep_firm.transform(firm_test_events)])

boost_firm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=42)
boost_firm.fit(stack_train_f, y_train_firm)

probs_firm["Stacked Gradient Boosting"] = boost_firm.predict_proba(stack_test_f)[:, 1]

print("Stacked Gradient Boosting trained.")

cv_rows = []

all_searches = {
    "Logistic Regression (time split)": lr_search_time,
    "Random Forest (time split)": rf_search_time,
    "Logistic Regression (unseen-firm split)": lr_search_firm,
    "Random Forest (unseen-firm split)": rf_search_firm,
}

for name, search in all_searches.items():
    best = search.best_index_
    cv_rows.append({
        "Model": name,
        "Best settings": str(search.best_params_),
        "CV PR-AUC mean": round(search.cv_results_["mean_test_score"][best], 3),
        "CV PR-AUC std": round(search.cv_results_["std_test_score"][best], 3),
    })

pd.DataFrame(cv_rows)

from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, precision_recall_curve

# 300 bootstrap resamples of the test events (the same resamples are used for every model, so models are compared fairly)
rng = np.random.RandomState(42)

boot_index_time = rng.randint(0, len(y_test_time), (300, len(y_test_time)))
boot_index_firm = rng.randint(0, len(y_test_firm), (300, len(y_test_firm)))

rows = []

for model_name, p in probs_time.items():
    threshold = np.quantile(p, 1 - y_train_time.mean())
    predicted = (p >= threshold).astype(int)

    roc_scores = [roc_auc_score(y_test_time.values[i], p[i]) for i in boot_index_time]
    pr_scores = [average_precision_score(y_test_time.values[i], p[i]) for i in boot_index_time]

    rows.append({
        "Model": model_name,
        "ROC-AUC": roc_auc_score(y_test_time, p),
        "ROC-AUC 95% CI": f"{np.percentile(roc_scores, 2.5):.3f} to {np.percentile(roc_scores, 97.5):.3f}",
        "PR-AUC": average_precision_score(y_test_time, p),
        "PR-AUC 95% CI": f"{np.percentile(pr_scores, 2.5):.3f} to {np.percentile(pr_scores, 97.5):.3f}",
        "Accuracy": accuracy_score(y_test_time, predicted),
        "Balanced Accuracy": balanced_accuracy_score(y_test_time, predicted),
        "Precision": precision_score(y_test_time, predicted),
        "Recall": recall_score(y_test_time, predicted),
        "F1": f1_score(y_test_time, predicted),
    })

results_time = pd.DataFrame(rows).round(3)

print("Guessing level for PR-AUC (nationwide share in the test data):", round(y_test_time.mean(), 3))
print("Accuracy of always answering 'not nationwide':", round(1 - y_test_time.mean(), 3))
results_time

rows = []

for model_name, p in probs_firm.items():
    threshold = np.quantile(p, 1 - y_train_firm.mean())
    predicted = (p >= threshold).astype(int)

    roc_scores = [roc_auc_score(y_test_firm.values[i], p[i]) for i in boot_index_firm]
    pr_scores = [average_precision_score(y_test_firm.values[i], p[i]) for i in boot_index_firm]

    rows.append({
        "Model": model_name,
        "ROC-AUC": roc_auc_score(y_test_firm, p),
        "ROC-AUC 95% CI": f"{np.percentile(roc_scores, 2.5):.3f} to {np.percentile(roc_scores, 97.5):.3f}",
        "PR-AUC": average_precision_score(y_test_firm, p),
        "PR-AUC 95% CI": f"{np.percentile(pr_scores, 2.5):.3f} to {np.percentile(pr_scores, 97.5):.3f}",
        "Accuracy": accuracy_score(y_test_firm, predicted),
        "Balanced Accuracy": balanced_accuracy_score(y_test_firm, predicted),
        "Precision": precision_score(y_test_firm, predicted),
        "Recall": recall_score(y_test_firm, predicted),
        "F1": f1_score(y_test_firm, predicted),
    })

results_firm = pd.DataFrame(rows).round(3)

print("Guessing level for PR-AUC (nationwide share in the test data):", round(y_test_firm.mean(), 3))
print("Accuracy of always answering 'not nationwide':", round(1 - y_test_firm.mean(), 3))
results_firm

base_pr = np.array([average_precision_score(y_test_time.values[i], probs_time["Text only (baseline)"][i]) for i in boot_index_time])

for model_name in ["Logistic Regression", "Random Forest", "Stacked Gradient Boosting"]:
    model_pr = np.array([average_precision_score(y_test_time.values[i], probs_time[model_name][i]) for i in boot_index_time])
    difference = model_pr - base_pr

    print(model_name, "minus text-only baseline (PR-AUC)")
    print("  average gain:", round(difference.mean(), 3),
          "| 95% interval:", round(np.percentile(difference, 2.5), 3), "to", round(np.percentile(difference, 97.5), 3),
          "| share of resamples where it was NOT better:", round((difference <= 0).mean(), 3))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for model_name, p in probs_time.items():
    precision_values, recall_values, thresholds = precision_recall_curve(y_test_time, p)
    axes[0].plot(recall_values, precision_values, label=model_name)

axes[0].axhline(y_test_time.mean(), linestyle="--", color="gray", label="Guessing")
axes[0].set_title("Precision-Recall Curves")
axes[0].set_xlabel("Recall")
axes[0].set_ylabel("Precision")
axes[0].legend()

for model_name, p in probs_time.items():
    false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test_time, p)
    axes[1].plot(false_positive_rate, true_positive_rate, label=model_name)

axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Guessing")
axes[1].set_title("ROC Curves")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

plt.tight_layout()
plt.show()
