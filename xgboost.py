import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# Load color and shape data from generic paths
color_df = pd.read_csv('/path/to/color_ratios.csv')
shape_df = pd.read_csv('/path/to/shape_pca.csv')

# Define color features and target (first principal component of shape)
color_columns = [
    'Red', 'Purple', 'Blue', 'Green', 'White', 'Rufous',
    'Brown_Light', 'Brown_Dark', 'Yellow', 'Grey_Dark', 'Grey_Light', 'Black'
]
X = color_df[color_columns]
y = shape_df['PC1']

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to XGBoost DMatrix format for efficiency
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# XGBoost hyperparameters for regression
params = {
    'objective': 'reg:squarederror',   # Minimize squared error
    'eval_metric': 'rmse',             # Root mean squared error
    'eta': 0.05,                       # Learning rate
    'max_depth': 6,                    # Maximum tree depth
    'seed': 42
}

# Train model with early stopping to prevent overfitting
model = xgb.train(
    params,
    dtrain,
    num_boost_round=500,
    evals=[(dtest, 'eval')],
    early_stopping_rounds=20,
    verbose_eval=False  # Set to True to see training progress
)

# Make predictions on the test set
y_pred = model.predict(dtest)

# Evaluate model performance
r2 = r2_score(y_test, y_pred)
print(f'R² Score on Test Set: {r2:.3f}')


