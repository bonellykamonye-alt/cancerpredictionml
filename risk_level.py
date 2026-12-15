

import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline


CSV_PATH = 'cancer-risk-factors.csv'
TARGET = 'Risk_Level'
FEATURES = ['Age', 'Gender', 'Smoking', 'Alcohol_Use', 'Obesity',
            'Diet_Red_Meat', 'Diet_Salted_Processed', 'Fruit_Veg_Intake', 'Air_Pollution']
DROP_COLS = ['Gender']      
SEED = 30
MODEL_VERSION = 'v1'


df = pd.read_csv(CSV_PATH)
print(df.shape)
df.info()
print('\nMissing values:\n', df[FEATURES + [TARGET]].isna().sum())
print('\nClass share:\n', df[TARGET].value_counts(normalize=True).round(3))
print('\nNon-numeric features (need encoding):',
      df[FEATURES].select_dtypes(exclude=np.number).columns.tolist())


X, y = df[FEATURES], df[TARGET]
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print('\nTrain:', x_train.shape, 'Test:', x_test.shape)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def make_model(**rf_params):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median').set_output(transform='pandas')),
        ('rf', RandomForestClassifier(class_weight='balanced', random_state=SEED, **rf_params)),
    ])

def cv_f1(model, cols):
    """Average macro F1 over 5 folds, using TRAINING data only."""
    return cross_val_score(model, x_train[cols], y_train,
                           cv=cv, scoring='f1_macro', n_jobs=-1).mean()

lazy = cross_val_score(DummyClassifier(strategy='most_frequent'),
                       x_train, y_train, cv=cv, scoring='accuracy').mean()
print('\nAccuracy of always guessing the most common class:', round(lazy, 3))

base = make_model(n_estimators=300, max_depth=10, min_samples_leaf=4, max_features='sqrt')
base_score = cv_f1(base, FEATURES)
print('Baseline CV macro F1 (all features):', round(base_score, 4))


imp_model = clone(base).fit(x_train[FEATURES], y_train)
imp = pd.Series(imp_model.named_steps['rf'].feature_importances_, index=FEATURES)
print('\nFeature importances:\n', imp.sort_values(ascending=False).round(4))

rows = []
for c in FEATURES:                                   # drop ONE column at a time
    s = cv_f1(base, [f for f in FEATURES if f != c])
    rows.append({'dropped': c, 'cv_f1': round(s, 4), 'change': round(s - base_score, 4)})
print('\nLeave-one-out test (change >= -0.005 means the column is safe to drop):')
print(pd.DataFrame(rows).sort_values('change', ascending=False).to_string(index=False))

USE_COLS = [c for c in FEATURES if c not in DROP_COLS]
print('\nFeatures used:', USE_COLS)
print('CV macro F1 with DROP_COLS removed:', round(cv_f1(base, USE_COLS), 4))


param_dist = {
    'rf__n_estimators': [100, 200, 300, 400, 500],
    'rf__max_depth': [None, 5, 10, 15, 20, 30, 40],
    'rf__min_samples_split': [2, 5, 10],
    'rf__min_samples_leaf': [1, 2, 3, 4, 6, 8],
    'rf__max_features': ['sqrt', 'log2', None],
}
search = RandomizedSearchCV(
    estimator=make_model(), param_distributions=param_dist,
    n_iter=50, cv=cv, scoring='f1_macro',
    n_jobs=-1, verbose=1, random_state=SEED)
search.fit(x_train[USE_COLS], y_train)

print('\nBest params:', search.best_params_)
print('Best CV macro F1:', round(search.best_score_, 4))
final_model = search.best_estimator_


y_pred = final_model.predict(x_test[USE_COLS])
test_acc = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred, average='macro')
print('\nTest accuracy:', round(test_acc, 4))
print('Test macro F1:', round(test_f1, 4))
print('\nClassification report:\n', classification_report(y_test, y_pred))

classes = final_model.classes_
cm = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=classes), index=classes, columns=classes)
print('Confusion matrix (rows = actual, columns = predicted):\n', cm)
print('\nRow percentages (the diagonal is recall):\n',
      cm.div(cm.sum(axis=1), axis=0).mul(100).round(1))

final_imp = pd.Series(final_model.named_steps['rf'].feature_importances_, index=USE_COLS)
print('\nFinal feature importances:\n', final_imp.sort_values(ascending=False).round(4))

os.makedirs('models', exist_ok=True)
joblib.dump(final_model, f'models/risk_model_{MODEL_VERSION}.joblib', compress=3)
joblib.dump(USE_COLS, 'models/feature_columns.joblib')
meta = {
    'version': MODEL_VERSION, 'features': USE_COLS, 'classes': [str(c) for c in classes],
    'sklearn_version': sklearn.__version__, 'trained_on': str(date.today()),
    'best_params': search.best_params_, 'cv_f1_macro': float(search.best_score_),
    'test_macro_f1': float(test_f1), 'test_accuracy': float(test_acc),
}
with open(f'models/risk_model_{MODEL_VERSION}.json', 'w') as f:
    json.dump(meta, f, indent=2, default=str)
print('\nSaved model, columns and metadata in the models folder.')

