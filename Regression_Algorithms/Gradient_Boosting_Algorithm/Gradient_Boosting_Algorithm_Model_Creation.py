import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
import warnings
import datetime

# data = {'age': [23, 31, 35, 35, 42, 43, 45, 46, 46, 51],
#         'likes goats': [0, 1, 0, 0, 0, 1, 1, 1, 0, 1],
#         'likes height': [0, 1, 1, 0, 0, 1, 0, 1, 1, 1],
#         'climbed meters': [200, 700, 600, 300, 200, 700, 300, 700, 600, 700]}
#
# dataset = pd.DataFrame(data)
#
# independent = dataset[['age', 'likes goats', 'likes height']].values
# dependent = dataset[['climbed meters']].values.reshape(-1,)

#ignore the warnings
warnings.filterwarnings("ignore")

ct = datetime.datetime.now()
print("current time:", ct)
dataset=pd.read_csv('insurance_pre.csv')
dataset=pd.get_dummies(dataset, drop_first=True)
# print(dataset.columns)

independent=dataset[['age', 'bmi', 'children','sex_male', 'smoker_yes']]
dependent=dataset[['charges']]


#split the training set and test set, the test set size is 30 and train set size is 70
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)

def gradient_boosting_regressor_model(loss, learning_rate, estimators, max_depth, criterion, max_features, random_state):
    try:
        regressor=GradientBoostingRegressor(loss=loss,learning_rate=learning_rate,n_estimators=estimators,
                                            max_depth=max_depth, criterion=criterion, max_features=max_features,
                                            random_state=random_state)
        regressor.fit(X_train, y_train)
        y_pred = regressor.predict(X_test)
        r_score = r2_score(y_test, y_pred)
        # print("The value of r_score: " + str(r_score) + " for the loss = " + loss + " learning rate " + str(learning_rate)
        #       + " estimators = " + str(estimators) + " max depth " + str(max_depth) + " crtierion " + criterion +
        #       " max_features = " + max_features)
        return r_score
    except Exception as e:
        print(e)

def gradient_boosting_regressor_model_hyperparameters():
    max_rscore = -1000000
    loss_list=['squared_error', 'absolute_error', 'huber', 'quantile']
    learning_rate_list=[0.1, 0.3, 0.5, 0.7, 0.9]
    estimators_list=[10, 20, 50, 80, 100]
    max_depth_list=[3, 5, 10]
    criterion_list=['squared_error', 'friedman_mse']
    max_features_list=['sqrt', 'log2']
    random_state_list=[5,10, 20, 30, 40, 50,80, 90, 100]

    for loss in loss_list:
        for learning_rate in learning_rate_list:
            for estimators in estimators_list:
                for max_depth in max_depth_list:
                    for criterion in criterion_list:
                        for max_features in max_features_list:
                            for random_state in random_state_list:
                                r_score = gradient_boosting_regressor_model(loss,
                                                                            learning_rate,
                                                                            estimators,
                                                                            max_depth,
                                                                            criterion,
                                                                            max_features,
                                                                            random_state)
                                if r_score > max_rscore:
                                    max_rscore = r_score
                                    max_loss = loss
                                    max_learning_rate = learning_rate
                                    max_estimators = estimators
                                    max_max_depth = max_depth
                                    max_criterion = criterion
                                    max_max_features = max_features
                                    max_random_state = random_state

    return (max_rscore, max_loss, max_learning_rate, max_estimators, max_max_depth, max_criterion,
            max_max_features, max_random_state)

print(gradient_boosting_regressor_model_hyperparameters())

ct = datetime.datetime.now()
print("current time:", ct)

# regressor = GradientBoostingRegressor(
#     loss='squared_error',
#     criterion='squared_error',
# 	n_estimators=10,
# 	max_depth=6,
# 	learning_rate=0.5,
# 	random_state=10,
#     max_features='sqrt'
# 	)
# regressor.fit(X_train, y_train)
# y_pred = regressor.predict(X_test)
# r_score = r2_score(y_test, y_pred)
# print("The value of r_score: " + str(r_score))