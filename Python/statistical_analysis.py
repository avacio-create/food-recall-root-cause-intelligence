from feature_engineering import *

for feature in ["channel", "unit", "product_category", "root_cause"]:
    table = pd.crosstab(events[feature], events["nationwide"])
    chi2, p_value, dof, expected = stats.chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    print(feature, "| chi-square:", round(chi2, 1), "| p-value:", p_value, "| Cramer's V:", round(cramers_v, 3))

nationwide_events = events[events["nationwide"] == 1]
local_events = events[events["nationwide"] == 0]

for feature in ["log_quantity", "log_products"]:
    u_statistic, p_value = stats.mannwhitneyu(nationwide_events[feature], local_events[feature])
    print(feature, "| median nationwide:", round(nationwide_events[feature].median(), 2),
          "| median not nationwide:", round(local_events[feature].median(), 2), "| p-value:", p_value)

known_quantity = events[events["quantity_missing"] == 0]
correlation, p_value = stats.spearmanr(known_quantity["log_quantity"], known_quantity["states_named"])

print("\nSpearman correlation between recall quantity and number of states named:", round(correlation, 3), "| p-value:", p_value)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Nationwide share by recall quantity (five equal groups)
quantity_group = pd.qcut(known_quantity["log_quantity"], 5, labels=["Smallest", "Small", "Middle", "Large", "Largest"])
quantity_share = known_quantity.groupby(quantity_group, observed=True)["nationwide"].mean() * 100
axes[0].bar(quantity_share.index.astype(str), quantity_share.values)
axes[0].set_title("Nationwide Share by Recall Quantity")
axes[0].set_xlabel("Quantity group")
axes[0].set_ylabel("Nationwide recalls (%)")

# Nationwide share by event size
event_group = pd.cut(events["products_in_event"], bins=[0, 1, 3, 10, 1000], labels=["1 product", "2 to 3", "4 to 10", "More than 10"])
event_share = events.groupby(event_group, observed=True)["nationwide"].mean() * 100
axes[1].bar(event_share.index.astype(str), event_share.values)
axes[1].set_title("Nationwide Share by Event Size")
axes[1].set_xlabel("Products in the event")

# Nationwide share by notification channel
channel_share = events.groupby("channel")["nationwide"].mean().sort_values() * 100
axes[2].barh(channel_share.index, channel_share.values)
axes[2].set_title("Nationwide Share by Notification Channel")
axes[2].set_xlabel("Nationwide recalls (%)")

plt.tight_layout()
plt.show()
