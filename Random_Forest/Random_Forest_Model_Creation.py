import pandas as pd
dataset=pd.read_csv('50_Startups.csv')
dataset=pd.get_dummies(dataset, drop_first=True)
# print(dataset.columns)
independent=dataset[['R&D Spend', 'Administration', 'Marketing Spend', 'State_Florida', 'State_New York']]
dependent=dataset[['Profit']]
# print(independent, dependent)

#split the training set and test set, the test set size is 30 and train set size is 70
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)

#creating model with parameters to iterate through to find the best hypertuning parameters
def random_forest_model(estimators,criterion, max_features):
    from sklearn.ensemble import RandomForestRegressor
    regressor=RandomForestRegressor(max_features=max_features, n_estimators=estimators, criterion=criterion, random_state=0)
    regressor.fit(X_train, y_train)
    y_pred=regressor.predict(X_test)
    from sklearn.metrics import r2_score
    r_score=r2_score(y_test, y_pred)
    print("The value of r_score: " + str(r_score) + " for the criterion = " + criterion + " estimators = " +
          str(estimators) + " max_features = " + str(max_features))
    return r_score

max_rscore=-1000000

#creating the hypertuning list parameters
estimators_list=[10,20,50,80,100]
criterion_list=['squared_error','friedman_mse','absolute_error','poisson']
max_features_list=[None,'sqrt','log2']

#iterating through the list with differnt hypertuning parameters combination
for estimators in estimators_list:
    for criterion in criterion_list:
        for max_features in max_features_list:
            r_score=random_forest_model(estimators,criterion,max_features)
            if r_score > max_rscore:
                max_rscore=r_score
                max_criterion=criterion
                max_estimators=estimators
                max_feature=max_features

#printing the best hypertuning parameter with max rscore
print("****************************************************************************************************")
print("The value of max_rscore: " + str(max_rscore) + " for the criterion = " + max_criterion + " estimator = "
      + str(max_estimators) + " max_features = " + str(max_feature))
print("****************************************************************************************************")