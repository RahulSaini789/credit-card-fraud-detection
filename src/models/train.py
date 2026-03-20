import pandas as pd
import mlflow
import mlflow.xgboost
import xgboost as xgb
import optuna
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, precision_recall_curve, fbeta_score

def load_data():
    train_df = pd.read_parquet("data/processed/train.parquet")
    val_df   = pd.read_parquet("data/processed/val.parquet")

    X_train = train_df.drop("Class", axis=1)
    y_train = train_df["Class"]

    X_val = val_df.drop("Class", axis=1)
    y_val = val_df["Class"]

    return X_train, y_train, X_val, y_val

def apply_smote(X_train, y_train):
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)[:2]
    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"After SMOTE:  {y_resampled.value_counts().to_dict()}")
    return X_resampled, y_resampled

def train_model(X_train, y_train):
    scale = (y_train == 0).sum() / (y_train == 1).sum()
    
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale,
        eval_metric="aucpr",
        random_state=42
    )
    
    model.fit(X_train, y_train)
    return model 

def evaluate(model, X_val, y_val):
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    auc_pr = average_precision_score(y_val, y_pred_proba)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    f2 = fbeta_score(y_val, y_pred, beta=2)
    print(f"Validation AUC-PR: {auc_pr:.4f}")
    print(f"Validation F2 Score: {f2:.4f}")
    return auc_pr, f2



def run_experiment(X_train, y_train, X_val, y_val):
    
    mlflow.set_experiment("fraud_detection")
    
    with mlflow.start_run():
        
        # Step 1: SMOTE lagao
        X_res, y_res = apply_smote(X_train, y_train)
        
        # Step 2: Model train karo
        model = train_model(X_res, y_res)
        
        # Step 3: Evaluate karo
        auc_pr, f2 = evaluate(model, X_val, y_val)
        
        # Step 4: MLflow mein log karo
        mlflow.log_param("n_estimators", 300)
        mlflow.log_param("learning_rate", 0.05)
        mlflow.log_param("max_depth", 6)
        mlflow.log_metric("auc_pr", auc_pr)
        mlflow.log_metric("f2_score", f2)
        mlflow.xgboost.log_model(model, "model")
        
        print(f"Run complete! AUC-PR={auc_pr:.4f}, F2={f2:.4f}")
    
    return model

def tune_hyperparameters(X_train_sm, y_train_sm, X_val, y_val):
    
    scale = (y_train_sm == 0).sum() / (y_train_sm == 1).sum()
    
    def objective(trial):
        n_estimators  = trial.suggest_int("n_estimators", 100, 500)
        max_depth     = trial.suggest_int("max_depth", 4, 6)
        learning_rate = trial.suggest_float("learning_rate", 0.001, 0.3)
        
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale,
            eval_metric="aucpr",
            random_state=42
        )
        
        model.fit(X_train_sm, y_train_sm)
        
        auc_pr = average_precision_score(
            y_val, model.predict_proba(X_val)[:, 1]
        )
        return auc_pr
    
    # Optuna study banao -- maximize AUC-PR
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    
    print(f"Best AUC-PR: {study.best_value:.4f}")
    print(f"Best Params: {study.best_params}")
    
    return study.best_params



if __name__ == "__main__":
    
    # Step 1: Data load karo
    X_train, y_train, X_val, y_val = load_data()
    
    # Step 2: SMOTE lagao
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)
    
    # Step 3: Best hyperparams dhundo
    best_params = tune_hyperparameters(X_train_sm, y_train_sm, X_val, y_val)
    
    # Step 4: Final model train karo best params se
    with mlflow.start_run():
        model = xgb.XGBClassifier(
            **best_params,
            scale_pos_weight=(y_train_sm == 0).sum() / (y_train_sm == 1).sum(),
            eval_metric="aucpr",
            random_state=42
        )
        model.fit(X_train_sm, y_train_sm)
        
        auc_pr, f2 = evaluate(model, X_val, y_val)
        
        mlflow.log_params(best_params)
        mlflow.log_metric("auc_pr", auc_pr)
        mlflow.log_metric("f2_score", f2)
        mlflow.xgboost.log_model(model, "model")
        
        print(f"Final Model -- AUC-PR: {auc_pr:.4f}, F2: {f2:.4f}")