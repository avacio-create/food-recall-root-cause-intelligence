from machine_learning import *

import keras
from keras import layers

keras.utils.set_random_seed(42)

nn_prep_time = make_preprocessor()

# Neural networks need ordinary arrays instead of sparse matrices
X_train_nn = nn_prep_time.fit_transform(train_events).toarray().astype("float32")
X_test_nn = nn_prep_time.transform(test_events).toarray().astype("float32")

nn1_model = keras.Sequential([
    layers.Input(shape=(X_train_nn.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])

nn1_model.compile(optimizer="adam", loss="binary_crossentropy")

class_weights = {0: 1.0, 1: (1 - y_train_time.mean()) / y_train_time.mean()}
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

history_nn1 = nn1_model.fit(
    X_train_nn, y_train_time.values,
    validation_split=0.15, epochs=30, batch_size=64,
    class_weight=class_weights, callbacks=[early_stop], verbose=0
)

probs_time["Neural Net (TF-IDF + features)"] = nn1_model.predict(X_test_nn, verbose=0).ravel()

print("Training stopped after", len(history_nn1.history["loss"]), "epochs.")

keras.utils.set_random_seed(42)

train_text = np.array(train_events["recall_text"].tolist(), dtype=object)
test_text = np.array(test_events["recall_text"].tolist(), dtype=object)

# The structured features prepared in the stacked model are reused
X_train_struct = structured_prep_time.transform(train_events).astype("float32")
X_test_struct = structured_prep_time.transform(test_events).astype("float32")

# Turns text into word numbers (the 8,000 most common words, 80 words per recall)
text_to_numbers = layers.TextVectorization(max_tokens=8000, output_sequence_length=80)
text_to_numbers.adapt(train_text)

# Branch 1: the text
text_input = keras.Input(shape=(1,), dtype="string")
text_branch = text_to_numbers(text_input)
text_branch = layers.Embedding(8000, 32)(text_branch)
text_branch = layers.GlobalAveragePooling1D()(text_branch)

# Branch 2: the structured features
struct_input = keras.Input(shape=(X_train_struct.shape[1],))
struct_branch = layers.Dense(16, activation="relu")(struct_input)

# Join the two branches
joined = layers.concatenate([text_branch, struct_branch])
joined = layers.Dense(32, activation="relu")(joined)
joined = layers.Dropout(0.4)(joined)
output = layers.Dense(1, activation="sigmoid")(joined)

nn2_model = keras.Model(inputs=[text_input, struct_input], outputs=output)
nn2_model.compile(optimizer="adam", loss="binary_crossentropy")

nn2_model.summary()

early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

history_nn2 = nn2_model.fit(
    [train_text, X_train_struct], y_train_time.values,
    validation_split=0.15, epochs=30, batch_size=64,
    class_weight=class_weights, callbacks=[early_stop], verbose=0
)

probs_time["Neural Net (Embedding + features)"] = nn2_model.predict([test_text, X_test_struct], verbose=0).ravel()

print("Training stopped after", len(history_nn2.history["loss"]), "epochs.")

# Training curves: if the validation loss rises while the training loss falls, the network is memorizing
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history_nn1.history["loss"], label="Training loss")
axes[0].plot(history_nn1.history["val_loss"], label="Validation loss")
axes[0].set_title("Neural Net (TF-IDF + features)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history_nn2.history["loss"], label="Training loss")
axes[1].plot(history_nn2.history["val_loss"], label="Validation loss")
axes[1].set_title("Neural Net (Embedding + features)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

plt.tight_layout()
plt.show()

keras.utils.set_random_seed(42)

nn_prep_firm = make_preprocessor()

X_train_nn_f = nn_prep_firm.fit_transform(firm_train_events).toarray().astype("float32")
X_test_nn_f = nn_prep_firm.transform(firm_test_events).toarray().astype("float32")

nn1_model_f = keras.Sequential([
    layers.Input(shape=(X_train_nn_f.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])

nn1_model_f.compile(optimizer="adam", loss="binary_crossentropy")

class_weights_f = {0: 1.0, 1: (1 - y_train_firm.mean()) / y_train_firm.mean()}
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

nn1_model_f.fit(
    X_train_nn_f, y_train_firm.values,
    validation_split=0.15, epochs=30, batch_size=64,
    class_weight=class_weights_f, callbacks=[early_stop], verbose=0
)

probs_firm["Neural Net (TF-IDF + features)"] = nn1_model_f.predict(X_test_nn_f, verbose=0).ravel()
print("Neural Net (TF-IDF + features) trained on the unseen-firm split.")

keras.utils.set_random_seed(42)

train_text_f = np.array(firm_train_events["recall_text"].tolist(), dtype=object)
test_text_f = np.array(firm_test_events["recall_text"].tolist(), dtype=object)

X_train_struct_f = structured_prep_firm.transform(firm_train_events).astype("float32")
X_test_struct_f = structured_prep_firm.transform(firm_test_events).astype("float32")

text_to_numbers_f = layers.TextVectorization(max_tokens=8000, output_sequence_length=80)
text_to_numbers_f.adapt(train_text_f)

text_input_f = keras.Input(shape=(1,), dtype="string")
text_branch_f = text_to_numbers_f(text_input_f)
text_branch_f = layers.Embedding(8000, 32)(text_branch_f)
text_branch_f = layers.GlobalAveragePooling1D()(text_branch_f)

struct_input_f = keras.Input(shape=(X_train_struct_f.shape[1],))
struct_branch_f = layers.Dense(16, activation="relu")(struct_input_f)

joined_f = layers.concatenate([text_branch_f, struct_branch_f])
joined_f = layers.Dense(32, activation="relu")(joined_f)
joined_f = layers.Dropout(0.4)(joined_f)
output_f = layers.Dense(1, activation="sigmoid")(joined_f)

nn2_model_f = keras.Model(inputs=[text_input_f, struct_input_f], outputs=output_f)
nn2_model_f.compile(optimizer="adam", loss="binary_crossentropy")

early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

nn2_model_f.fit(
    [train_text_f, X_train_struct_f], y_train_firm.values,
    validation_split=0.15, epochs=30, batch_size=64,
    class_weight=class_weights_f, callbacks=[early_stop], verbose=0
)

probs_firm["Neural Net (Embedding + features)"] = nn2_model_f.predict([test_text_f, X_test_struct_f], verbose=0).ravel()
print("Neural Net (Embedding + features) trained on the unseen-firm split.")

# Same evaluation as Phase 14, now with all five models
rows = []

for model_name, p in probs_time.items():
    threshold = np.quantile(p, 1 - y_train_time.mean())
    predicted = (p >= threshold).astype(int)
    rows.append({
        "Model": model_name,
        "ROC-AUC": roc_auc_score(y_test_time, p),
        "PR-AUC": average_precision_score(y_test_time, p),
        "Accuracy": accuracy_score(y_test_time, predicted),
        "Precision": precision_score(y_test_time, predicted),
        "Recall": recall_score(y_test_time, predicted),
        "F1": f1_score(y_test_time, predicted),
    })

results_time_all = pd.DataFrame(rows).round(3)

rows = []

for model_name, p in probs_firm.items():
    threshold = np.quantile(p, 1 - y_train_firm.mean())
    predicted = (p >= threshold).astype(int)
    rows.append({
        "Model": model_name,
        "ROC-AUC": roc_auc_score(y_test_firm, p),
        "PR-AUC": average_precision_score(y_test_firm, p),
        "Accuracy": accuracy_score(y_test_firm, predicted),
        "Precision": precision_score(y_test_firm, predicted),
        "Recall": recall_score(y_test_firm, predicted),
        "F1": f1_score(y_test_firm, predicted),
    })

results_firm_all = pd.DataFrame(rows).round(3)

print("TIME SPLIT")
display(results_time_all)
print("UNSEEN-FIRM SPLIT")
display(results_firm_all)

ml_names = ["Logistic Regression", "Random Forest", "Stacked Gradient Boosting"]
dl_names = ["Neural Net (TF-IDF + features)", "Neural Net (Embedding + features)"]

best_ml_time = results_time_all[results_time_all["Model"].isin(ml_names)]["PR-AUC"].max()
best_dl_time = results_time_all[results_time_all["Model"].isin(dl_names)]["PR-AUC"].max()

best_ml_firm = results_firm_all[results_firm_all["Model"].isin(ml_names)]["PR-AUC"].max()
best_dl_firm = results_firm_all[results_firm_all["Model"].isin(dl_names)]["PR-AUC"].max()

print("Time split        -> best machine learning PR-AUC:", best_ml_time, "| best deep learning PR-AUC:", best_dl_time)
print("Unseen-firm split -> best machine learning PR-AUC:", best_ml_firm, "| best deep learning PR-AUC:", best_dl_firm)

if best_dl_time > best_ml_time and best_dl_firm > best_ml_firm:
    print("\nDeep learning scored higher than machine learning on both splits.")
elif best_dl_time <= best_ml_time and best_dl_firm <= best_ml_firm:
    print("\nDeep learning did not beat machine learning on either split. With only a few thousand events, simple models are hard to beat.")
else:
    print("\nThe result is mixed: deep learning won on one split and machine learning on the other, so neither is clearly better.")
