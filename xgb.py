import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report



df= pd.read_csv('cleaned.csv')
# print(df.columns)
x=df[['Term', 'NoEmp', 'NewExist', 'CreateJob','RetainedJob',
       'UrbanRural', 'RevLineCr', 'LowDoc',
       'DisbursementGross', 'GrAppv', 'SBA_Appv',
        'is_Franchise','NAICS_Sector', 'RealEstate',
       'Recession', 'portion', ]]
y=df['MIS_Status']
print('data loaded')
model=xgb.XGBClassifier()
print('model created')
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2)

print('data split')
model.fit(x_train, y_train)
print('model fitted')
y_pred = model.predict(x_test)
print('prediction done')
print(accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


