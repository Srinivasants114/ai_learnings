import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

dataset=pd.read_csv("50_Startups.csv")
dataset=pd.get_dummies(dataset, drop_first=True)
independent=dataset[['R&D Spend', 'Administration', 'Marketing Spend','State_Florida', 'State_New York']]
dependent=dataset[['Profit']]

#split the training set and test set, the test set size is 30 and train set size is 70
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)
#creating model with parameters to iterate through to find the best hypertuning parameters
def decision_tree_model(criterion, max_features, splitter):
    try:
        regressor = DecisionTreeRegressor(criterion=criterion, splitter=splitter, max_features=max_features)
        regressor = regressor.fit(X_train, y_train)
        y_pred = regressor.predict(X_test)
        r_score = r2_score(y_test, y_pred)
        print("The value of r_score: " + str(r_score) + " for the criterion = " + criterion + " splitter = " +
              splitter + " max_features = " + str(max_features))
        return r_score
    except Exception as e:
        print(e)

max_rscore=-1000000
#creating the hypertuning parameters list
criterion_list=['squared_error','friedman_mse','absolute_error','poisson']
max_features_list=[None,'sqrt','log2']
splitter_list=['best','random']
#iterating through the list with differnt hypertuning parameters combination
for criterion in criterion_list:
    for max_features in max_features_list:
        for splitter in splitter_list:
            r_score=decision_tree_model(criterion, max_features, splitter)
            if r_score > max_rscore:
                max_rscore=r_score
                max_criterion=criterion
                max_splitter=splitter
                max_feature=max_features
#printing the best hypertuning parameter with max rscore
print("****************************************************************************************************")
print("The value of max_rscore: " + str(max_rscore) + " for the criterion = " + max_criterion + " splitter = "
      + max_splitter + " max_features = " + str(max_feature))
print("****************************************************************************************************")


# import matplotlib.pyplot as plt
# from sklearn import tree
# tree.plot_tree(regressor)
# plt.show()



