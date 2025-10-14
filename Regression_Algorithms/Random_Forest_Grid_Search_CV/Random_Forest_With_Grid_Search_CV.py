import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import warnings

#ignore the warnings
warnings.filterwarnings('ignore')

#import the data set and preprocessing
dataset=pd.read_csv('insurance_pre.csv')
dataset=pd.get_dummies(dataset, drop_first=True).astype(int)

#splitting the input and output
independent=dataset[['age', 'bmi', 'children', 'sex_male', 'smoker_yes']]
dependent=dataset[['charges']]

#grid parameters for random forest
param_grid={
    'criterion':['squared_error','friedman_mse','absolute_error','poisson'],
    'max_features':[None,'sqrt','log2'],
    'n_estimators':[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
}

#creating random forest model with grid search cv
grid=GridSearchCV(RandomForestRegressor(), param_grid=param_grid, refit=True, verbose=3, n_jobs=-1)
grid.fit(independent, dependent)
print("The r score value for best parameters are {}".format(grid.best_params_)+ " and the r score is {}".format(grid.best_score_))

#storing the result and converting it to dataframe for better readability
result=grid.cv_results_
table=pd.DataFrame.from_dict(result)
print(table)
table.to_csv('insurance_grid_search.csv', index=False)

#inputs to predict
age_input=float(input("Age:"))
bmi_input=float(input("BMI:"))
children_input=float(input("Children: "))
sex_male_input=int(input("Sex Male 0 or 1:"))
smoker_yes_input=int(input("Smoker Yes 0 or 1:"))

#output predicted from random forest with grid search cv
future_prediction=grid.predict([[age_input, bmi_input, children_input, sex_male_input, smoker_yes_input]])
print("The predicted value is {}".format(future_prediction))