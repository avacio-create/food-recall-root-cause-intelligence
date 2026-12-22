import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Change this to the location of the cleaned dataset
DATA_PATH = "../Dataset/Food_Recalls_Cleaned.csv"

clean_data = pd.read_csv(DATA_PATH, dtype={"event_id": str}, low_memory=False,
                         parse_dates=["recall_initiation_date"])

state_mapping = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "PR": "Puerto Rico",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

import os

# Folder where the prediction files are saved
project_folder = ".."

# The prediction phases start from the cleaned dataset created in Phase 9
review_data = clean_data.copy()

print("Cleaned dataset loaded successfully.")
print("Dataset Shape:", review_data.shape)

print("Total recall records:", len(review_data))
print("Distinct recall events:", review_data["event_id"].nunique())

print("\nClass I share (%):", round((review_data["classification"] == "Class I").mean() * 100, 1))
print("Median days to FDA classification:", review_data["classification_days"].median())
print("Recalls still ongoing:", (review_data["status"] == "Ongoing").sum())

print("\nTop 5 root causes:")
print(review_data["root_cause"].value_counts().head(5))

print("\nTop 5 product categories:")
print(review_data["product_category"].value_counts().head(5))

# Recalls per year: very early years are sparse
print("Recalls per year (first rows):")
print(review_data["recall_year"].value_counts().sort_index().head(8))

print("\nRecords with no initiation year:", review_data["recall_year"].isnull().sum())
print("Classification labels:")
print(review_data["classification"].value_counts())

# Keep 2012 onward
recalls = review_data[review_data["recall_year"] >= 2012].copy()

print("Rows from 2012 onward:", len(recalls))
print("Distinct events:", recalls["event_id"].nunique())

# How many product rows does each event have?
event_size = recalls["event_id"].value_counts()

print("\nProduct rows per event:")
print(event_size.describe())
print("\nLargest event has", event_size.max(), "product rows")

# Share of events by number of product rows
event_groups = pd.cut(
    event_size,
    bins=[0, 1, 3, 10, 1000],
    labels=["1 product", "2 to 3 products", "4 to 10 products", "More than 10 products"]
)

group_counts = event_groups.value_counts().reindex(
    ["1 product", "2 to 3 products", "4 to 10 products", "More than 10 products"]
)

plt.figure(figsize=(10, 6))

plt.bar(group_counts.index, group_counts.values)

plt.xlabel("Size of the Recall Event")
plt.ylabel("Number of Events")
plt.title("Recall Events by Number of Product Rows")

plt.tight_layout()
plt.show()

# Sort by recall start date, then keep the first row of every event
recalls = recalls.sort_values("recall_initiation_date")

events = recalls.drop_duplicates(subset="event_id", keep="first").copy()

# Remember how many product rows each event had (a measure of the size of the event)
events["products_in_event"] = events["event_id"].map(event_size)

print("Event-level dataset shape:", events.shape)
events[["event_id", "recall_number", "recall_year", "products_in_event", "reason_for_recall"]].head()

print("Events:", len(events))
print("Unique event IDs:", events["event_id"].nunique())
print("Missing event IDs:", events["event_id"].isnull().sum())
print("Year range:", events["recall_year"].min(), "to", events["recall_year"].max())

from scipy import stats

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

distribution = events["distribution_pattern"].fillna("")

# 1. Does the text say nationwide?
events["says_nationwide"] = distribution.str.lower().str.contains(
    "nationwide|nation wide|nation-wide|all 50|throughout the u|u.s. wide|us wide|united states"
)

# 2. How many states are named by abbreviation (case matters: CA, not ca)?
abbreviation_count = 0

for abbreviation in state_mapping.keys():
    abbreviation_count = abbreviation_count + distribution.str.contains(r"\b" + abbreviation + r"\b").astype(int)

# 3. How many states are named by full name?
name_count = 0

for state_name in state_mapping.values():
    name_count = name_count + distribution.str.lower().str.contains(state_name.lower()).astype(int)

events["states_named"] = np.maximum(abbreviation_count, name_count)

# 4. The label: nationwide = 1
events["nationwide"] = ((events["says_nationwide"]) | (events["states_named"] >= 25)).astype(int)

print("Nationwide events:", events["nationwide"].sum())
print("Not nationwide events:", (events["nationwide"] == 0).sum())
print("Nationwide share (%):", round(events["nationwide"].mean() * 100, 1))

print("Examples labeled NATIONWIDE (1):\n")
for text in events[events["nationwide"] == 1]["distribution_pattern"].sample(6, random_state=1):
    print("-", str(text)[:110])

print("\nExamples labeled NOT nationwide (0):\n")
for text in events[events["nationwide"] == 0]["distribution_pattern"].sample(6, random_state=1):
    print("-", str(text)[:110])

print("\nSaid nationwide in the text:", events["says_nationwide"].sum())
print("Named 25 or more states (without saying nationwide):", ((events["states_named"] >= 25) & (~events["says_nationwide"])).sum())

# Notification channels that are common enough to keep (the first 25 letters identify them)
channel_start = events["initial_firm_notification"].astype(str).str[:25]
channel_counts = channel_start.value_counts()
common_channels = list(channel_counts[channel_counts >= 50].index)

print("Notification channels kept:", common_channels)

def build_features(data):
    """Create the model features from the recall notice columns (used for the training data and for new recalls)."""
    data = data.copy()

    # Text: reason and product description in one lowercase text
    data["recall_text"] = (
        data["reason_for_recall"].astype(str) + " " + data["product_description"].astype(str)
    ).str.lower()

    # Quantity: the first number in the quantity text
    quantity_text = data["product_quantity"].astype(str).str.lower()
    quantity_number = quantity_text.str.extract(r"(\d[\d,]*\.?\d*)")[0].str.replace(",", "", regex=False)

    data["quantity"] = pd.to_numeric(quantity_number, errors="coerce")
    data.loc[data["quantity"] == 0, "quantity"] = np.nan   # a zero quantity is not a real size
    data["log_quantity"] = np.log1p(data["quantity"].fillna(0))
    data["quantity_missing"] = data["quantity"].isnull().astype(int)

    # Unit of the quantity
    data["unit"] = np.select(
        [quantity_text.str.contains("lb|pound|kg"),
         quantity_text.str.contains("case"),
         quantity_text.str.contains("carton|box|pack"),
         quantity_text.str.contains("bottle|can|jar"),
         quantity_text.str.contains("bag|pouch"),
         quantity_text.str.contains("unit|piece|each|count|item")],
        ["weight", "cases", "cartons", "bottles", "bags", "units"],
        default="other"
    )

    # Number of products in the event
    data["log_products"] = np.log1p(data["products_in_event"])

    # Notification channel (rare channels become "Other")
    data["channel"] = data["initial_firm_notification"].astype(str).str[:25]
    data["channel"] = data["channel"].where(data["channel"].isin(common_channels), "Other")

    return data

events = build_features(events)

events[["recall_text", "quantity", "log_quantity", "unit", "log_products", "channel", "nationwide"]].head()

for word in ["nationwide", "distributed", "states", "shipped", "retail"]:
    has_word = events["recall_text"].str.contains(word)
    print(word, "-> events containing it:", has_word.sum(), "| nationwide share among them:", round(events.loc[has_word, "nationwide"].mean(), 2))

print("\nOverall nationwide share:", round(events["nationwide"].mean(), 2))

# Time split
train_events = events[events["recall_year"] <= 2023]
test_events = events[events["recall_year"] >= 2024]

y_train_time = train_events["nationwide"]
y_test_time = test_events["nationwide"]

print("TIME SPLIT")
print("Training events:", len(train_events), "| nationwide share:", round(y_train_time.mean(), 3))
print("Test events:", len(test_events), "| nationwide share:", round(y_test_time.mean(), 3))

# Unseen-firm split: 20% of the firms go to the test data
np.random.seed(42)

firm_list = np.array(events["recalling_firm"].unique().tolist())
np.random.shuffle(firm_list)

test_firms = firm_list[: int(len(firm_list) * 0.2)]

firm_test_events = events[events["recalling_firm"].isin(test_firms)]
firm_train_events = events[~events["recalling_firm"].isin(test_firms)]

y_train_firm = firm_train_events["nationwide"]
y_test_firm = firm_test_events["nationwide"]

print("UNSEEN-FIRM SPLIT")
print("Training events:", len(firm_train_events), "| nationwide share:", round(y_train_firm.mean(), 3))
print("Test events:", len(firm_test_events), "| nationwide share:", round(y_test_firm.mean(), 3))
print("Firms in both train and test:", len(set(firm_train_events["recalling_firm"]) & set(firm_test_events["recalling_firm"])))
