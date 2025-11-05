import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

housing  = pd.read_csv("housing.csv")
# print(housing)
housing['income_cat'] = pd.cut(housing['median_income'],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
split = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index,test_index in split.split(housing,housing['income_cat']):
    train_set = housing.iloc[train_index].drop("income_cat",axis= 1)
    test_set = housing.iloc[test_index].drop("income_cat",axis = 1)

# for train_index, test_index in split.split(housing, housing['income_cat']):
#     train_set = housing.iloc[train_index].drop("income_cat", axis=1)
#     test_set = housing.iloc[test_index].drop("income_cat", axis=1)


 
housing = train_set.copy()
# print(housing)
housing_labels  = housing['median_house_value'].copy()
housing = housing.drop('median_house_value',axis= 1)
# print(housing_labels)

num_attribs  = housing.drop("ocean_proximity", axis = 1).columns.tolist()
cat_attribs = ["ocean_proximity"]
# print(num_attribs)
# print(housing)

num_pipline  = Pipeline(
    [
        ("imputer",SimpleImputer(strategy = "median")),
        ("scaler",StandardScaler())
    ]
)

cat_pipline  = Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

full_pipline  = ColumnTransformer ([
    ("num",num_pipline,num_attribs),
    ("cat",cat_pipline,cat_attribs)
])

housing_prepaired  = full_pipline.fit_transform(housing)

# housing_prepaired = pd.DataFrame(housing_prepaired,columns=[
#     "longitude",
#     "latitude",
#     "housing_median_age",
#     "total_rooms",
#     "total_bedrooms",
#     "population",
#     "households",
#     "median_income",
#     "<1H OCEAN",
#     "INLAND",
#     "ISLAND",
#     "NEAR BAY",
#     "NEAR OCEAN"
# ]
# ,index=housing.index)
# housing_prepaired.to_csv("Numaric_data.csv",index=False)
# print(type(housing_prepaired))
# print(housing_labels)

# Train the model
# Liner model
print("Liner model")
lin_reg = LinearRegression()
lin_reg.fit(housing_prepaired,housing_labels)
lin_preds  = lin_reg.predict(housing_prepaired)
lin_rmse  = root_mean_squared_error(housing_labels,lin_preds)
lin_rmses = - cross_val_score(lin_reg,housing_prepaired,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(lin_rmses).describe())

# Decision Tree Model
print("Decision Tree Model")
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepaired,housing_labels)
dec_preds  = dec_reg.predict(housing_prepaired)
dec_rmse  = root_mean_squared_error(housing_labels,dec_preds)
dec_rmses = - cross_val_score(dec_reg,housing_prepaired,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(dec_rmses).describe())

# Random Forest Model
print("Random Forest Model")
random_forest_reg = RandomForestRegressor()
random_forest_reg.fit(housing_prepaired,housing_labels)
random_forest_preds  = random_forest_reg.predict(housing_prepaired)
random_forest_rmse  = root_mean_squared_error(housing_labels,random_forest_preds)
random_forest_rmses = - cross_val_score(random_forest_reg,housing_prepaired,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(random_forest_rmses).describe())

 