
import json, os
from pathlib import Path
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ART = Path("artifacts"); DEP = Path("deployment"); DEP.mkdir(exist_ok=True)
X_train = pd.read_csv(ART/"X_train.csv"); X_test = pd.read_csv(ART/"X_test.csv")
y_train = pd.read_csv(ART/"y_train.csv").iloc[:,0]; y_test = pd.read_csv(ART/"y_test.csv").iloc[:,0]
cat = X_train.select_dtypes(include=["object"]).columns.tolist()
num = X_train.select_dtypes(include="number").columns.tolist()
prep = ColumnTransformer([
 ("num", Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]), num),
 ("cat", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]), cat)
])
if HAS_XGB:
    model = XGBRegressor(objective="reg:squarederror",random_state=42,n_jobs=1,verbosity=0)
    grid = {"model__n_estimators":[150,250],"model__max_depth":[3,5],"model__learning_rate":[0.03,0.08],"model__subsample":[0.8],"model__colsample_bytree":[0.8]}
else:
    model = RandomForestRegressor(random_state=42,n_jobs=-1)
    grid = {"model__n_estimators":[200,350],"model__max_depth":[None,12]}
pipe = Pipeline([("preprocessor",prep),("model",model)])
search = GridSearchCV(pipe,grid,scoring="neg_root_mean_squared_error",cv=KFold(3,shuffle=True,random_state=42),n_jobs=-1)
search.fit(X_train,y_train); best = search.best_estimator_
pred = best.predict(X_test)
metrics = {"MAE":float(mean_absolute_error(y_test,pred)),
"RMSE":float(mean_squared_error(y_test,pred)**0.5),"R2":float(r2_score(y_test,pred))}
joblib.dump(best,DEP/"superkart_sales_model.joblib")
(DEP/"model_metadata.json").write_text(json.dumps({"target":"Product_Store_Sales_Total","best_params":search.best_params_,"test_metrics":metrics},indent=2))
Path(ART/"test_metrics.json").write_text(json.dumps(metrics,indent=2))
try:
    import mlflow
    import mlflow.sklearn
    mlflow.set_experiment("SuperKart-Sales-Prediction-CI")
    with mlflow.start_run(run_name="github-actions-training"):
        mlflow.log_params(search.best_params_)
        mlflow.log_metric("cv_rmse", float(-search.best_score_))
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(f"test_{metric_name.lower()}", metric_value)
        mlflow.log_artifact(str(DEP/"model_metadata.json"))
        mlflow.sklearn.log_model(best, artifact_path="model")
except ImportError:
    print("MLflow is not installed; training completed without experiment tracking.")
print("Best params:",search.best_params_); print("Test metrics:",metrics)
