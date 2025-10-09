import pandas as pd
dataset=pd.read_csv('insurance_pre.csv')
dataset=pd.get_dummies(dataset, drop_first=True)
# print(dataset.columns)

independent=dataset[['age', 'bmi', 'children','sex_male', 'smoker_yes']]
dependent=dataset[['charges']]

#split the training set and test set, the test set size is 30 and train set size is 70
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)

#random forest model
#creating random forest model with parameters to iterate through to find the best hyper tuning parameters
def random_forest_model(estimators,criterion, max_features):
    from sklearn.ensemble import RandomForestRegressor
    regressor=RandomForestRegressor(max_features=max_features, n_estimators=estimators, criterion=criterion, random_state=0)
    regressor.fit(X_train, y_train)
    y_pred=regressor.predict(X_test)
    from sklearn.metrics import r2_score
    r_score=r2_score(y_test, y_pred)
    # print("The value of r_score: " + str(r_score) + " for the criterion = " + criterion + " estimators = " +
    #       str(estimators) + " max_features = " + str(max_features))
    return r_score

#random forest model with hyper tuning parameters
def random_forest_model_hyperparameters():
    max_rscore = -1000000

    # creating the hyper tuning list parameters
    estimators_list = [10, 20, 50, 80, 100]
    criterion_list = ['squared_error', 'friedman_mse', 'absolute_error', 'poisson']
    max_features_list = [None, 'sqrt', 'log2']

    # iterating through the list with different hyper tuning parameters combination
    for estimators in estimators_list:
        for criterion in criterion_list:
            for max_features in max_features_list:
                r_score = random_forest_model(estimators, criterion, max_features)
                if r_score > max_rscore:
                    max_rscore = r_score
                    max_criterion = criterion
                    max_estimators = estimators
                    max_feature = max_features

    return max_rscore, max_criterion, max_estimators, max_feature


rf_max_rscore, rf_max_criterion, rf_max_estimators, rf_max_feature= random_forest_model_hyperparameters()
# print(rf_max_rscore, rf_max_criterion, rf_max_estimators, rf_max_feature)

#decision tree model
#creating decision tree model with parameters to iterate through to find the best hyper tuning parameters
def decision_tree_model(criterion, max_features, splitter):
    try:
        from sklearn.tree import DecisionTreeRegressor
        regressor = DecisionTreeRegressor(criterion=criterion, splitter=splitter, max_features=max_features)
        regressor = regressor.fit(X_train, y_train)
        y_pred = regressor.predict(X_test)
        from sklearn.metrics import r2_score
        r_score = r2_score(y_test, y_pred)
        # print("The value of r_score: " + str(r_score) + " for the criterion = " + criterion + " splitter = " +
        #       splitter + " max_features = " + str(max_features))
        return r_score
    except Exception as e:
        print(e)

def decision_tree_model_hyperparameters():
    max_rscore = -1000000
    # creating the hypertuning parameters list
    criterion_list = ['squared_error', 'friedman_mse', 'absolute_error', 'poisson']
    max_features_list = [None, 'sqrt', 'log2']
    splitter_list = ['best', 'random']
    # iterating through the list with differnt hypertuning parameters combination
    for criterion in criterion_list:
        for max_features in max_features_list:
            for splitter in splitter_list:
                r_score = decision_tree_model(criterion, max_features, splitter)
                if r_score > max_rscore:
                    max_rscore = r_score
                    max_criterion = criterion
                    max_splitter = splitter
                    max_feature = max_features
    return max_rscore, max_criterion, max_splitter, max_feature

dt_max_rscore, dt_max_criterion, dt_max_splitter, dt_max_feature=decision_tree_model_hyperparameters()
#print(dt_max_rscore, dt_max_criterion, dt_max_splitter, dt_max_feature)

def svm_model(kernel, C):
    from sklearn.svm import SVR
    regressor = SVR(kernel=kernel, C=C)  # other kernel options -> ‘poly’, ‘rbf’, ‘sigmoid’, ‘precomputed’
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    from sklearn.metrics import r2_score
    r_score = r2_score(y_test, y_pred)
    #print("The value of r_score is: " + str(r_score) + "for the kernel: " + kernel + " and C: " + str(C))
    return r_score

def svm_model_hyperparameters():
    max_rscore = -1000000
    kernel_list = ['poly', 'rbf', 'linear', 'sigmoid']
    C = [0.1, 1, 10, 100, 500, 1000, 2000, 3000]
    for kernel in kernel_list:
        for c in C:
            r_score = svm_model(kernel, c)
            if r_score > max_rscore:
                max_rscore = r_score
                max_kernel = kernel
                max_C = c
    return max_rscore, max_kernel, max_C

svm_max_rscore, svm_max_kernel, svm_max_C=svm_model_hyperparameters()
#print(svm_max_rscore, svm_max_kernel, svm_max_C)

def mutiple_linear_model():
    from sklearn.linear_model import LinearRegression
    regressor = LinearRegression()
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    from sklearn.metrics import r2_score
    r_score = r2_score(y_test, y_pred)
    return r_score
ml_max_rscore=mutiple_linear_model()
#print(ml_max_rscore)

max_rscore_list=[ml_max_rscore, svm_max_rscore, rf_max_rscore, dt_max_rscore]
#print(max_rscore_list)
max_rscore_list.sort()
ml_model_max_rscore = max_rscore_list[-1]
#print(ml_model_max_rscore)

if ml_max_rscore == ml_model_max_rscore:
    print("The multiple linear regression model has the highest rscore : " + str(ml_max_rscore))
elif svm_max_rscore == ml_model_max_rscore:
    print("The support vector machine model has the highest rscore : " + str(svm_max_rscore) + " the kernel used is : "
          + svm_max_kernel + " and the C value used is : " +  str(svm_max_C))
elif dt_max_rscore == ml_model_max_rscore:
    print("The decision tree model has the highest rscore : " + str(dt_max_rscore) + " the criterion used is : " +
          dt_max_criterion + " and the splitter used is : " + str(dt_max_splitter) + " and the max_features used is : "
          + str(dt_max_feature))
elif rf_max_rscore == ml_model_max_rscore:
    print("The random forest model has the highest rscore : " + str(rf_max_rscore) + " the criterion used is : " +
          rf_max_criterion + " and the max_features used is : " + str(rf_max_feature) + " and the estimator used is : "
          + str(rf_max_estimators))
else:
    print("This is weird, It didn't match any of the models max score")