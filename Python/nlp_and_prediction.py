from deep_learning import *

from sklearn.metrics.pairwise import cosine_similarity

best_lr_time = lr_search_time.best_estimator_

feature_table = pd.DataFrame({
    "feature": best_lr_time.named_steps["prep"].get_feature_names_out(),
    "weight": best_lr_time.named_steps["model"].coef_[0]
}).sort_values("weight")

top_local = feature_table.head(12)
top_nationwide = feature_table.tail(12)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].barh(top_local["feature"], top_local["weight"])
axes[0].set_title("Features that point to a LOCAL recall")
axes[0].set_xlabel("Weight")

axes[1].barh(top_nationwide["feature"], top_nationwide["weight"])
axes[1].set_title("Features that point to a NATIONWIDE recall")
axes[1].set_xlabel("Weight")

plt.tight_layout()
plt.show()

# The TF-IDF step that was learned inside the Logistic Regression pipeline
tfidf_search = best_lr_time.named_steps["prep"].named_transformers_["text"]

X_all_text = tfidf_search.transform(events["recall_text"])

sample_query = "Listeria monocytogenes contamination found in fresh cheese and dairy products"

query_vector = tfidf_search.transform([sample_query])
similarity = cosine_similarity(query_vector, X_all_text).ravel()

top_five = similarity.argsort()[::-1][:5]

similar = events.iloc[top_five][["recall_year", "nationwide"]].copy()
similar["similarity"] = similarity[top_five].round(2)
similar["reason_for_recall"] = events.iloc[top_five]["reason_for_recall"].astype(str).str[:90].values

print("Query:", sample_query, "\n")
similar

ensemble_models = ["Logistic Regression", "Random Forest", "Stacked Gradient Boosting", "Neural Net (Embedding + features)"]

probs_time["Ensemble"] = np.mean([probs_time[name] for name in ensemble_models], axis=0)
probs_firm["Ensemble"] = np.mean([probs_firm[name] for name in ensemble_models], axis=0)

rows = []
pr_ci_time = {}

for model_name, p in probs_time.items():
    threshold = np.quantile(p, 1 - y_train_time.mean())
    predicted = (p >= threshold).astype(int)
    roc_scores = [roc_auc_score(y_test_time.values[i], p[i]) for i in boot_index_time]
    pr_scores = [average_precision_score(y_test_time.values[i], p[i]) for i in boot_index_time]
    pr_ci_time[model_name] = (np.percentile(pr_scores, 2.5), np.percentile(pr_scores, 97.5))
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

final_time = pd.DataFrame(rows).round(3)

rows = []
pr_ci_firm = {}

for model_name, p in probs_firm.items():
    threshold = np.quantile(p, 1 - y_train_firm.mean())
    predicted = (p >= threshold).astype(int)
    roc_scores = [roc_auc_score(y_test_firm.values[i], p[i]) for i in boot_index_firm]
    pr_scores = [average_precision_score(y_test_firm.values[i], p[i]) for i in boot_index_firm]
    pr_ci_firm[model_name] = (np.percentile(pr_scores, 2.5), np.percentile(pr_scores, 97.5))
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

final_firm = pd.DataFrame(rows).round(3)

print("TIME SPLIT (train up to 2023, test 2024 to 2026)")
display(final_time)
print("UNSEEN-FIRM SPLIT (test firms never seen in training)")
display(final_firm)

ensemble_pr = np.array([average_precision_score(y_test_time.values[i], probs_time["Ensemble"][i]) for i in boot_index_time])
baseline_pr = np.array([average_precision_score(y_test_time.values[i], probs_time["Text only (baseline)"][i]) for i in boot_index_time])

best_single_name = final_time[final_time["Model"].isin(ml_names + dl_names)].sort_values("PR-AUC", ascending=False).iloc[0]["Model"]
best_single_pr = np.array([average_precision_score(y_test_time.values[i], probs_time[best_single_name][i]) for i in boot_index_time])

gain_over_baseline = ensemble_pr - baseline_pr
gain_over_best = ensemble_pr - best_single_pr

print("Ensemble minus text-only baseline (PR-AUC)")
print("  average gain:", round(gain_over_baseline.mean(), 3), "| 95% interval:", round(np.percentile(gain_over_baseline, 2.5), 3), "to", round(np.percentile(gain_over_baseline, 97.5), 3))

print("\nEnsemble minus best single model (" + best_single_name + ")")
print("  average gain:", round(gain_over_best.mean(), 3), "| 95% interval:", round(np.percentile(gain_over_best, 2.5), 3), "to", round(np.percentile(gain_over_best, 97.5), 3))
print("  share of resamples where the ensemble was NOT better:", round((gain_over_best <= 0).mean(), 3))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Time split
names = list(final_time["Model"])
values = np.array(final_time["PR-AUC"])
lower = np.array([pr_ci_time[name][0] for name in names])
upper = np.array([pr_ci_time[name][1] for name in names])

axes[0].barh(names, values, xerr=[values - lower, upper - values], capsize=4)
axes[0].axvline(y_test_time.mean(), linestyle="--", color="gray", label="Guessing level")
axes[0].set_title("PR-AUC with 95% Confidence Interval (Time split)")
axes[0].set_xlabel("PR-AUC (higher is better)")
axes[0].legend()

# Unseen-firm split
names = list(final_firm["Model"])
values = np.array(final_firm["PR-AUC"])
lower = np.array([pr_ci_firm[name][0] for name in names])
upper = np.array([pr_ci_firm[name][1] for name in names])

axes[1].barh(names, values, xerr=[values - lower, upper - values], capsize=4)
axes[1].axvline(y_test_firm.mean(), linestyle="--", color="gray", label="Guessing level")
axes[1].set_title("PR-AUC with 95% Confidence Interval (Unseen-firm split)")
axes[1].set_xlabel("PR-AUC (higher is better)")
axes[1].legend()

plt.tight_layout()
plt.show()

cut_low = np.quantile(probs_time["Ensemble"], 0.4)
cut_high = np.quantile(probs_time["Ensemble"], 0.8)

band = pd.cut(probs_time["Ensemble"], bins=[-1, cut_low, cut_high, 2], labels=["Low", "Medium", "High"])

risk_table = pd.DataFrame({"Band": band, "Actual": y_test_time.values}).groupby("Band", observed=True).agg(
    Events=("Actual", "size"),
    Nationwide_Share=("Actual", "mean")
).round(3)

print("Score cut-offs: Low below", round(cut_low, 3), "| High from", round(cut_high, 3))
risk_table

plt.figure(figsize=(8, 6))

plt.bar(risk_table.index.astype(str), risk_table["Nationwide_Share"] * 100)
plt.axhline(y_test_time.mean() * 100, linestyle="--", color="gray", label="Overall nationwide share")

plt.xlabel("Risk Band")
plt.ylabel("Share of Recalls That Were Nationwide (%)")
plt.title("Risk Bands on the Test Data (2024 to 2026)")
plt.legend()

plt.tight_layout()
plt.show()

from sklearn.base import clone

y_all = events["nationwide"]

# Logistic Regression and Random Forest pipelines, with the best settings found by cross-validation
final_lr = clone(lr_search_time.best_estimator_).fit(events, y_all)
final_rf = clone(rf_search_time.best_estimator_).fit(events, y_all)

# Stacked Gradient Boosting
final_text_score = cross_val_predict(make_text_pipeline(), events, y_all, cv=cv_folds, method="predict_proba")[:, 1]

final_text_pipeline = make_text_pipeline().fit(events, y_all)
final_structured_prep = make_structured_prep()

final_stack_data = np.column_stack([final_text_score, final_structured_prep.fit_transform(events)])

final_boost = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=42)
final_boost.fit(final_stack_data, y_all)

print("Machine learning pipelines trained on", len(events), "events.")

keras.utils.set_random_seed(42)

all_text = np.array(events["recall_text"].tolist(), dtype=object)
all_struct = final_structured_prep.transform(events).astype("float32")

final_text_to_numbers = layers.TextVectorization(max_tokens=8000, output_sequence_length=80)
final_text_to_numbers.adapt(all_text)

final_text_input = keras.Input(shape=(1,), dtype="string")
final_text_branch = final_text_to_numbers(final_text_input)
final_text_branch = layers.Embedding(8000, 32)(final_text_branch)
final_text_branch = layers.GlobalAveragePooling1D()(final_text_branch)

final_struct_input = keras.Input(shape=(all_struct.shape[1],))
final_struct_branch = layers.Dense(16, activation="relu")(final_struct_input)

final_joined = layers.concatenate([final_text_branch, final_struct_branch])
final_joined = layers.Dense(32, activation="relu")(final_joined)
final_joined = layers.Dropout(0.4)(final_joined)
final_output = layers.Dense(1, activation="sigmoid")(final_joined)

final_nn = keras.Model(inputs=[final_text_input, final_struct_input], outputs=final_output)
final_nn.compile(optimizer="adam", loss="binary_crossentropy")

class_weights_all = {0: 1.0, 1: (1 - y_all.mean()) / y_all.mean()}
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

final_nn.fit(
    [all_text, all_struct], y_all.values,
    validation_split=0.15, epochs=30, batch_size=64,
    class_weight=class_weights_all, callbacks=[early_stop], verbose=0
)

print("Neural Net (Embedding + features) trained.")

final_tfidf_search = final_lr.named_steps["prep"].named_transformers_["text"]
X_all_search = final_tfidf_search.transform(events["recall_text"])


def predict_reach(reason, product, quantity="Not Reported", notification="Not Reported", products_in_event=1):
    """Estimate how likely a food recall is to be nationwide."""
    new_recall = pd.DataFrame({
        "reason_for_recall": [reason],
        "product_description": [product],
        "product_quantity": [quantity],
        "initial_firm_notification": [notification],
        "products_in_event": [products_in_event],
    })
    new_recall = build_features(new_recall)

    # Probability from each of the four models
    scores = []
    scores.append(final_lr.predict_proba(new_recall)[0, 1])
    scores.append(final_rf.predict_proba(new_recall)[0, 1])

    text_score = final_text_pipeline.predict_proba(new_recall)[:, 1]
    structured = final_structured_prep.transform(new_recall)
    scores.append(final_boost.predict_proba(np.column_stack([text_score, structured]))[0, 1])

    new_text = np.array(new_recall["recall_text"].tolist(), dtype=object)
    scores.append(final_nn.predict([new_text, structured.astype("float32")], verbose=0)[0, 0])

    score = float(np.mean(scores))

    # Risk band
    if score >= cut_high:
        risk = "High"
    elif score >= cut_low:
        risk = "Medium"
    else:
        risk = "Low"

    historical = risk_table.loc[risk, "Nationwide_Share"] * 100

    # Similar past recalls
    similarity = cosine_similarity(final_tfidf_search.transform(new_recall["recall_text"]), X_all_search).ravel()
    top_three = similarity.argsort()[::-1][:3]

    similar = events.iloc[top_three][["recall_year", "nationwide"]].copy()
    similar["similarity"] = similarity[top_three].round(2)
    similar["reason_for_recall"] = events.iloc[top_three]["reason_for_recall"].astype(str).str[:80].values

    print("Reason  :", reason)
    print("Product :", product)
    print("Size    :", quantity, "| Event size:", products_in_event, "product(s) | Notification:", notification)
    print("Reach score (average of 4 models):", round(score, 3))
    print("Risk band:", risk, "| on past test data,", round(historical, 1), "% of recalls in this band were nationwide")
    print("\nMost similar past recalls:")

    return similar

predict_reach(
    "Product contains undeclared peanut allergen not listed on the label",
    "Chocolate chip cookies sold in a local bakery",
    quantity="120 units",
    notification="Telephone",
    products_in_event=1
)

predict_reach(
    "Potential contamination with Listeria monocytogenes",
    "Fresh cut vegetable salad kits sold in grocery stores",
    quantity="8,500 cases",
    notification="E-Mail",
    products_in_event=4
)

predict_reach(
    "Dietary supplement contains undeclared drug ingredient",
    "Vitamin and weight loss supplement capsules sold online and in retail stores",
    quantity="300,000 bottles",
    notification="Press Release",
    products_in_event=12
)

import joblib

model_folder = os.path.join(project_folder, "Prediction_Model")
os.makedirs(model_folder, exist_ok=True)

joblib.dump(final_lr, os.path.join(model_folder, "logistic_regression_pipeline.joblib"))
joblib.dump(final_rf, os.path.join(model_folder, "random_forest_pipeline.joblib"))
joblib.dump(final_text_pipeline, os.path.join(model_folder, "text_pipeline.joblib"))
joblib.dump(final_structured_prep, os.path.join(model_folder, "structured_preparation.joblib"))
joblib.dump(final_boost, os.path.join(model_folder, "stacked_gradient_boosting.joblib"))

final_nn.save(os.path.join(model_folder, "neural_net_embedding.keras"))

# The event-level dataset with the nationwide label and the features
events.to_csv(os.path.join(model_folder, "Recall_Events_Labeled.csv"), index=False)

print("Models and the labeled event dataset saved in:", model_folder)
print("Files:", os.listdir(model_folder))
