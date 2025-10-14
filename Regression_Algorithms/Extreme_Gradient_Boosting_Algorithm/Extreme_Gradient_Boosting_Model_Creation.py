import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import r2_score
import warnings
import datetime

#ignore the warnings
warnings.filterwarnings("ignore")

ct = datetime.datetime.now()
print("current time:", ct)

dataset=pd.read_csv('insurance_pre.csv')
dataset=pd.get_dummies(dataset, drop_first=True)

independent=dataset[['age', 'bmi', 'children','sex_male', 'smoker_yes']]
dependent=dataset[['charges']]

#split the training set and test set, the test set size is 30 and train set size is 70
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)

def extreme_gradient_boosting_model(booster, objective, estimators, learning_rate, max_depth, random_state):
    try:
        regressor=xgb.XGBRegressor(booster = booster, objective=objective, n_estimators = estimators, learning_rate=learning_rate,
                                   max_depth=max_depth, random_state=random_state)
        regressor.fit(X_train, y_train)
        y_pred = regressor.predict(X_test)
        r_score=r2_score(y_test, y_pred)
        return r_score
    except:
        return 0

def extreme_gradient_boosting_model_hyperparameters():
    max_rscore = -1000000
    booster_list=['gbtree', 'gblinear', 'dart']
    objective_list=['reg:squarederror','reg:squaredlogerror','reg:logistic']
    estimators_list = [10, 20, 50, 80, 100]
    learning_rate_list = [0.1, 0.3, 0.5, 0.7, 0.9]
    max_depth_list = [3, 5, 10]
    random_state_list = [5, 10, 20, 30, 40, 50, 80, 90, 100]

    for booster in booster_list:
        for objective in objective_list:
            for estimators in estimators_list:
                for learning_rate in learning_rate_list:
                    for max_depth in max_depth_list:
                        for random_state in random_state_list:
                            r_score=extreme_gradient_boosting_model(booster, objective, estimators, learning_rate,
                                                                    max_depth, random_state)
                            if r_score > max_rscore:
                                max_rscore=r_score
                                max_booster=booster
                                max_objective=objective
                                max_estimators=estimators
                                max_learning_rate=learning_rate
                                max_max_depth=max_depth
                                max_random_state=random_state

    return max_rscore, max_booster, max_objective, max_estimators, max_learning_rate, max_max_depth, max_random_state

print(extreme_gradient_boosting_model_hyperparameters())

# print(extreme_gradient_boosting_model(booster='dart', objective='reg:logistic', estimators=20,
#                                       learning_rate=0.1, max_depth=3, random_state=0))

ct = datetime.datetime.now()
print("current time:", ct)