import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn import preprocessing
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_curve, roc_auc_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import scipy.stats as stats

sns.set_theme(color_codes=True)
pd.set_option('display.max_columns', None)

# Load Dataset
df = pd.read_csv('fraud_oracle.csv')

# Explore categorical values
print(df.apply(lambda col: col.unique()))

# Remove unused columns
df.drop(columns=['MonthClaimed', 'Month'], inplace=True)

# Store label encoders
label_encoders = {}

def encode_column(col):
    le = preprocessing.LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Encode all categorical columns
categorical_cols = [
    'DayOfWeek', 'Make', 'AccidentArea', 'DayOfWeekClaimed', 'Sex',
    'MaritalStatus', 'Fault', 'VehicleCategory', 'VehiclePrice',
    'Days_Policy_Accident', 'Days_Policy_Claim', 'PastNumberOfClaims',
    'AgeOfVehicle', 'AgeOfPolicyHolder', 'PoliceReportFiled',
    'WitnessPresent', 'AgentType', 'NumberOfSuppliments',
    'AddressChange_Claim', 'NumberOfCars', 'PolicyType', 'BasePolicy'
]

for col in categorical_cols:
    encode_column(col)

# Upsample minority class
df_majority = df[df['FraudFound_P'] == 0]
df_minority = df[df['FraudFound_P'] == 1]

df_minority_upsampled = resample(df_minority, replace=True,
                                 n_samples=len(df_majority),
                                 random_state=0)

df_upsampled = pd.concat([df_majority, df_minority_upsampled])

# Remove outliers
z = np.abs(stats.zscore(df_upsampled))
data_clean = df_upsampled[(z < 3).all(axis=1)]

# Train-test split
X = data_clean.drop('FraudFound_P', axis=1)
y = data_clean['FraudFound_P']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Train Random Forest
rfc = RandomForestClassifier(random_state=0)
rfc.fit(X_train, y_train)

# Evaluate
y_pred = rfc.predict(X_test)
print("\nModel Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("F1 Score:", f1_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

# -----------------------------
#   USER INPUT PREDICTION
# -----------------------------

def get_user_input():
    print("\n=========== ENTER DETAILS FOR FRAUD PREDICTION ===========")

    user_data = {}

    for col in X.columns:
        if col in label_encoders:  # categorical column
            le = label_encoders[col]
            print(f"\n{col} (Choose one): {list(le.classes_)}")
            user_val = input("Enter value: ")
            while user_val not in le.classes_:
                print("❌ Invalid! Choose one from:", list(le.classes_))
                user_val = input("Enter value: ")
            user_data[col] = le.transform([user_val])[0]
        else:
            # numeric columns
            user_val = input(f"{col} (Enter number): ")
            user_data[col] = float(user_val)

    return pd.DataFrame([user_data])


def predict_fraud():
    user_df = get_user_input()

    prediction = rfc.predict(user_df)[0]
    probability = rfc.predict_proba(user_df)[0][1]

    print("\n================= RESULT =================")
    if prediction == 1:
        print("🚨 FRAUD DETECTED!")
    else:
        print("✔ NOT FRAUD")

    print("Fraud Probability:", round(probability, 4))
    print("==========================================")

# Run prediction
print("\nDo you want to predict insurance fraud? (yes/no)")
choice = input().lower()

if choice == "yes":
    predict_fraud()