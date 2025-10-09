import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle

#read the csv file in to data variable
data=pd.read_csv("Salary_Data.csv")
#storing the Input values to the variable
independent=data[["YearsExperience"]]
#storing the output values to the variable
dependent=data[["Salary"]]
# plt.scatter(independent,dependent)
# plt.xlabel('YearsExperience',fontsize=20)
# plt.ylabel('Salary',fontsize=20)
# plt.show()

#split the training set and test set, the test set size is 30 and train set size is 70
X_train, X_test, y_train, y_test = train_test_split(independent, dependent, test_size=0.30, random_state=0)

#training the model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

#finding the weight and bias of the model
weight=regressor.coef_
print("Weight of the model ={}".format(weight))
bias=regressor.intercept_
print("Intercept of the model ={}".format(bias))

#predicting the value for test set
y_pred=regressor.predict(X_test)

#validating the prediction with r square score to determine the model performed well or not
r_score=r2_score(y_test,y_pred)
print(r_score)

#using pickle library to save the model
filename="finalized_model_linear.sav"
pickle.dump(regressor, open(filename, 'wb'))

#using the saved model to predict for the given value
loaded_model=pickle.load(open(filename, 'rb'))
result=loaded_model.predict([[13]])
print(result)