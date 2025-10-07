import pandas as pd
dataset=pd.read_csv("50_Startups.csv")
dataset=pd.get_dummies(dataset, drop_first=True)
print(dataset.columns)
independent=dataset[['R&D Spend', 'Administration', 'Marketing Spend','State_Florida', 'State_New York']]
dependent=dataset[['Profit']]

#split the training set and test set, the test set size is 30 and train set size is 70
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)

# from sklearn.preprocessing import StandardScaler
# sc=StandardScaler()
# X_train=sc.fit_transform(X_train)
# X_test=sc.transform(X_test)

# from sklearn.svm import SVR
# #refer here for more information about SVR
# #https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html
# regressor=SVR(kernel='linear',C=0.1) #other kernel options -> ‘poly’, ‘rbf’, ‘sigmoid’, ‘precomputed’
# regressor.fit(X_train, y_train)
#
# y_pred=regressor.predict(X_test)
#
# bias=regressor.intercept_
# print(regressor.n_support_)
# print(regressor.support_)
#
# #validating the prediction with r square score to determine the model performed well or not
# from sklearn.metrics import r2_score
# r_score=r2_score(y_test,y_pred)
# print(r_score)


def svm_model(kernel, C):
    from sklearn.svm import SVR
    regressor = SVR(kernel=kernel, C=C)  # other kernel options -> ‘poly’, ‘rbf’, ‘sigmoid’, ‘precomputed’
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    from sklearn.metrics import r2_score
    r_score = r2_score(y_test, y_pred)
    print("The value of r_score is: " + str(r_score) + "for the kernel: " + kernel + " and C: " + str(C))
    return r_score

kernel_list=['poly','rbf','linear','sigmoid']
C=[0.1,1,10,100,500,1000,2000,3000]
max_rscore = 0
for kernel in kernel_list:
    for c in C:
        r_score=svm_model(kernel, c)
        if r_score > max_rscore:
            max_rscore=r_score
            max_kernel=kernel
            max_C=c

print("The value of max_rscore is: " + str(max_rscore) + " for the kernel: " + kernel + " and C: " + str(max_C))