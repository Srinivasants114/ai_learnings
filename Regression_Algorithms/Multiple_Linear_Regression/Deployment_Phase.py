import pickle
filename="finalized_model_multiple_linear.sav"

#using the saved model to predict for the given value
loaded_model=pickle.load(open(filename, 'rb'))
result=loaded_model.predict([[170000,140000,500000,False,True]])
print(result)