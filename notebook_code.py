# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# -- CELL BOUNDARY -- 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix)

# -- CELL BOUNDARY -- 

df = pd.read_csv("urban_building_stock_datasets.csv")

# -- CELL BOUNDARY -- 

df.head()


# -- CELL BOUNDARY -- 

df.shape


# -- CELL BOUNDARY -- 

df.dtypes


# -- CELL BOUNDARY -- 

df.isnull().sum()


# -- CELL BOUNDARY -- 

df.duplicated().sum()


# -- CELL BOUNDARY -- 

df = df.drop_duplicates()


# -- CELL BOUNDARY -- 

Q1 = df['Energy_Use_Intensity'].quantile(0.25)
Q3 = df['Energy_Use_Intensity'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers_iqr = df[
    (df['Energy_Use_Intensity'] < lower_bound) |
    (df['Energy_Use_Intensity'] > upper_bound)
]

print("Number of outliers (IQR method):", outliers_iqr.shape[0])


# -- CELL BOUNDARY -- 

df.describe()


# -- CELL BOUNDARY -- 

missing_counts = df.isnull().sum()
missing_counts = missing_counts[missing_counts > 0]

plt.figure(figsize=(12, 6))
missing_counts.sort_values(ascending=False).plot(kind='bar')
plt.title("Missing Values per Feature")
plt.ylabel("Number of Missing Values")
plt.xlabel("Features")
plt.xticks(rotation=90)
plt.show()


# -- CELL BOUNDARY -- 

missing_counts = df.isnull().sum()

if missing_counts.sum() == 0:
    print("  No missing values found in the dataset.")
else:
    missing_counts = missing_counts[missing_counts > 0]

    plt.figure(figsize=(12, 6))
    missing_counts.sort_values(ascending=False).plot(kind='bar')
    plt.title("Missing Values per Feature")
    plt.ylabel("Number of Missing Values")
    plt.xlabel("Features")
    plt.xticks(rotation=90)
    plt.show()


# -- CELL BOUNDARY -- 

duplicate_count = int(df.duplicated().sum())

plt.figure(figsize=(5, 4))
plt.bar(
    ['Unique Records', 'Duplicate Records'],
    [len(df) - duplicate_count, duplicate_count]
)
plt.title("Duplicate vs Unique Records")
plt.ylabel("Number of Records")
plt.show()


# -- CELL BOUNDARY -- 

sns.countplot(x='Building_Type', data=df)
plt.title("Distribution of Building Types")
plt.show()


# -- CELL BOUNDARY -- 

sns.countplot(x='Simple_Building_Energy_Rating', data=df,
              order=sorted(df['Simple_Building_Energy_Rating'].unique()))
plt.title("Distribution of Simple Building Energy Ratings")
plt.show()


# -- CELL BOUNDARY -- 

sns.histplot(df['Energy_Use_Intensity'], bins=60, kde=True)
plt.title("Distribution of Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

sns.boxplot(x=df['Energy_Use_Intensity'])
plt.title("Outliers in Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

u_values = [
    'Wall_Insulation_U-Value',
    'Roof_Insulation_U-Value',
    'Window_Insulation_U-Value',
    'Floor_Insulation_U-Value'
]

for col in u_values:
    sns.scatterplot(x=col, y='Energy_Use_Intensity',
                    data=df.sample(5000), alpha=0.4)
    plt.title(f"{col} vs Energy Use Intensity")
    plt.show()


# -- CELL BOUNDARY -- 

sns.scatterplot(
    x='Total_Building_Area',
    y='Energy_Use_Intensity',
    data=df.sample(5000),
    alpha=0.4
)
plt.title("Building Area vs Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

fabric_features = [
    'Wall_Insulation_U-Value',
    'Roof_Insulation_U-Value',
    'Window_Insulation_U-Value'
]

sample = df.sample(5000, random_state=42)

for col in fabric_features:
    sns.scatterplot(
        x=col,
        y='Energy_Use_Intensity',
        data=sample,
        alpha=0.4
    )
    plt.title(f"{col} vs Energy Use Intensity")
    plt.show()


# -- CELL BOUNDARY -- 

sns.histplot(df['Energy_Use_Intensity'], bins=50, kde=True)
plt.title("Energy Use Intensity Distribution")
plt.show()


# -- CELL BOUNDARY -- 

sns.boxplot(
    x='Renewable_Energy_Usage',
    y='Energy_Use_Intensity',
    data=df
)
plt.title("Renewable Energy Impact")
plt.show()


# -- CELL BOUNDARY -- 

import seaborn as sns
import matplotlib.pyplot as plt

u_value_cols = [
    "Wall_Insulation_U-Value",
    "Roof_Insulation_U-Value",
    "Floor_Insulation_U-Value",
    "Window_Insulation_U-Value",
    "Door_Insulation_U-Value"
]

corr_u = df[u_value_cols].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr_u, annot=True, cmap="coolwarm")
plt.title("Correlation between building fabric U-values")
plt.show()

# -- CELL BOUNDARY -- 

heating_cols = [
    "Heating_Setpoint_Temperature",
    "Heating_Setback_Temperature",
    "Air_Change_Rate",
    "HVAC_Efficiency"
]

corr_heat = df[heating_cols].corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr_heat, annot=True, cmap="coolwarm")
plt.title("Heating system and control relationships")
plt.show()

# -- CELL BOUNDARY -- 

sns.boxplot(x='Building_Type', y='Energy_Use_Intensity', data=df)
plt.title("Building Type vs Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

sns.boxplot(x='Weather_File', y='Energy_Use_Intensity', data=df)
plt.title("Weather Scenario vs Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

sns.boxplot(x='Renewable_Energy_Usage', y='Energy_Use_Intensity', data=df)
plt.title("Renewables Impact on Energy")
plt.show()


# -- CELL BOUNDARY -- 

sns.scatterplot(
    x='HVAC_Efficiency',
    y='Energy_Use_Intensity',
    data=df.sample(5000),
    alpha=0.4
)
plt.title("HVAC Efficiency vs Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

sns.scatterplot(
    x='Total_Building_Area',
    y='Energy_Use_Intensity',
    data=df.sample(5000),
    alpha=0.4
)
plt.title("Building Area vs Energy Use Intensity")
plt.show()


# -- CELL BOUNDARY -- 

sample_corr = df.sample(10000, random_state=42)
corr = sample_corr.select_dtypes(include='number').corr()

plt.figure(figsize=(14, 10))
sns.heatmap(corr, cmap='coolwarm')
plt.title("Correlation Heatmap of Numerical Features")
plt.show()


# -- CELL BOUNDARY -- 

target = 'Energy_Use_Intensity'

leakage_cols = [
    'Energy_Use_Intensity',
    'Heating_Usage',
    'Total_Heating_Energy',
    'Total_Electricity_Energy',
    'Interior_Lighting_Energy',
    'Interior_Equipment_Energy',
    'Water_Systems_Energy'
]

X = df.drop(columns=leakage_cols)
y = df[target]


# -- CELL BOUNDARY -- 

X['Avg_Envelope_U'] = (
    X['Wall_Insulation_U-Value'] +
    X['Roof_Insulation_U-Value'] +
    X['Window_Insulation_U-Value'] +
    X['Floor_Insulation_U-Value']
) / 4

# -- CELL BOUNDARY -- 

X = pd.get_dummies(X, drop_first=True)


# -- CELL BOUNDARY -- 


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -- CELL BOUNDARY -- 

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred, squared=False))
print("R²:", r2_score(y_test, y_pred))

# -- CELL BOUNDARY -- 

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import ElasticNetCV

# -- CELL BOUNDARY -- 

# Elastic Net model with cross-validation
# Automatically selects the best alpha (regularization strength)
# and l1_ratio (balance between Lasso and Ridge)

model = ElasticNetCV(
    alphas=[0.001, 0.01, 0.1, 1, 10],
    l1_ratio=[0.1, 0.5, 0.7, 0.9, 1],
    cv=5,
    random_state=42
)

# -- CELL BOUNDARY -- 

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

# -- CELL BOUNDARY -- 

pipeline = Pipeline([
    ('elasticnet', model)
])

# -- CELL BOUNDARY -- 

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

from sklearn.metrics import r2_score, mean_squared_error

print("R2 Score:", r2_score(y_test, y_pred))
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)

# -- CELL BOUNDARY -- 



# -- CELL BOUNDARY -- 

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import StandardScaler

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define the MLP model
model_mlp = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1) # Output layer for regression
])

# Compile the model
model_mlp.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# Display model summary
model_mlp.summary()

# -- CELL BOUNDARY -- 

import matplotlib.pyplot as plt
import seaborn as sns

# Flatten y_pred_mlp if it's a 2D array
if y_pred_mlp.ndim > 1:
    y_pred_mlp_flat = y_pred_mlp.flatten()
else:
    y_pred_mlp_flat = y_pred_mlp

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred_mlp_flat, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Energy Use Intensity')
plt.ylabel('Predicted Energy Use Intensity')
plt.title('MLP Predictions vs. Actual Values')
plt.legend()
plt.grid(True)
plt.show()

# -- CELL BOUNDARY -- 

# Train the model
history = model_mlp.fit(
    X_train_scaled, y_train,
    epochs=50, # You can adjust the number of epochs
    batch_size=32, # You can adjust the batch size
    validation_split=0.2, # Use a portion of training data for validation
    verbose=1
)

# Evaluate the model
loss, mae = model_mlp.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss (MSE): {loss:.4f}")
print(f"Test MAE: {mae:.4f}")

# Predict on test data
y_pred_mlp = model_mlp.predict(X_test_scaled)

# Calculate R-squared
r2_mlp = r2_score(y_test, y_pred_mlp)
print(f"Test R² Score: {r2_mlp:.4f}")

# -- CELL BOUNDARY -- 

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Ensure y_pred_mlp is flattened for plotting if it's 2D
if y_pred_mlp.ndim > 1:
    y_pred_mlp_flat = y_pred_mlp.flatten()
else:
    y_pred_mlp_flat = y_pred_mlp

# Create a figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharex=True, sharey=True)

# Plot for MLP Model
sns.scatterplot(x=y_test, y=y_pred_mlp_flat, alpha=0.6, ax=axes[0])
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Energy Use Intensity')
axes[0].set_ylabel('Predicted Energy Use Intensity')
axes[0].set_title('MLP Predictions vs. Actual Values')
axes[0].legend()
axes[0].grid(True)

# Plot for Elastic Net Model
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, ax=axes[1])
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Energy Use Intensity')
axes[1].set_ylabel('Predicted Energy Use Intensity')
axes[1].set_title('Elastic Net Predictions vs. Actual Values')
axes[1].legend()
axes[1].grid(True)

plt.suptitle('Comparison of MLP and Elastic Net Model Predictions', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# -- CELL BOUNDARY -- 

plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('MLP Model Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True)
plt.show()

# -- CELL BOUNDARY -- 

