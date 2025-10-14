import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV
import warnings

warnings.filterwarnings('ignore')

dataset=pd.read_csv('insurance_pre.csv')
dataset=pd.get_dummies(dataset, drop_first=True)

independent=dataset[['age', 'bmi', 'children', 'sex_male', 'smoker_yes']]
dependent=dataset[['charges']]

param_grid={
    'criterion': ['squared_error','friedman_mse','absolute_error','poisson'],
    'splitter': ['best', 'random'],
    'max_features':[None,'sqrt','log2']
}

grid=GridSearchCV(DecisionTreeRegressor(),param_grid=param_grid, refit=True, verbose=3, n_jobs=-1)
grid.fit(independent,dependent)
print("The r score value for best parameters are {}".format(grid.best_params_)+ " and the r score is {}".format(grid.best_score_))

#storing the result and converting it to dataframe for better readability
result=grid.cv_results_
table=pd.DataFrame.from_dict(result)
print(table)
table.to_csv('insurance_grid_search.csv', index=False)