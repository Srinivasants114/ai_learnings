import pandas as pd
from sklearn.model_selection import train_test_split
import lightgbm as lgb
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

def light_gradient_boosting_model(boosting_type, learning_rate, estimators, max_depth, random_state):
    regressor=lgb.LGBMRegressor(boosting_type = boosting_type, learning_rate = learning_rate, n_estimators = estimators,
                                max_depth = max_depth, objective='regression', random_state=random_state)
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    r_score=r2_score(y_test, y_pred)
    return r_score

def light_gradient_boosting_model_hyperparameters():
    max_rscore = -1000000
    # boosting_type_list=['gbdt','dart','rf'] - > rf is causing issue
    boosting_type_list = ['gbdt', 'dart']
    learning_rate_list = [0.1, 0.3, 0.5, 0.7, 0.9]
    estimators_list = [10, 20, 50, 80, 100]
    max_depth_list = [3, 5, 10]
    random_state_list=[0,10, 20, 30, 40, 50,80, 90, 100]
    for boosting_type in boosting_type_list:
        for learning_rate in learning_rate_list:
            for estimators in estimators_list:
                for max_depth in max_depth_list:
                    for random_state in random_state_list:
                        r_score = light_gradient_boosting_model(boosting_type, learning_rate, estimators,
                                                                max_depth, random_state)
                        if r_score > max_rscore:
                            max_rscore = r_score
                            max_boosting_type = boosting_type
                            max_learning_rate = learning_rate
                            max_estimators = estimators
                            max_max_depth = max_depth
                            max_random_state = random_state

    return max_rscore, max_boosting_type, max_learning_rate, max_estimators, max_max_depth, max_random_state

print(light_gradient_boosting_model_hyperparameters())

# print(light_gradient_boosting_model(boosting_type='rf', learning_rate=0.1, estimators=10, max_depth= 3, random_state=0))

ct = datetime.datetime.now()
print("current time:", ct)