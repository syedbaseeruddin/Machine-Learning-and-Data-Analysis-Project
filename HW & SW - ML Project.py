#!/usr/bin/env python
# coding: utf-8

# In[16]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV, StratifiedKFold
from sklearn.metrics import r2_score, mean_squared_error


# # importing dataset

# In[17]:


df = pd.read_csv(r'housing.csv')
df.head()


# In[19]:


df.info()


# # catering null with mean

# In[20]:


df = df.fillna(df.mean())
df.isna().sum()


# In[21]:


df.describe()


#  ## histogram visualization

# In[22]:


df.hist(bins=50, figsize=(10, 10))


# ## boxplot visualization

# In[23]:


df.boxplot(['median_house_value'], figsize=(5, 5)) 


# # count values of 'ocean_proximity'

# In[37]:


ocean_prox = df['ocean_proximity'].value_counts() 
plt.figure(figsize=(8,5))


# ## put the count on a barplot

# In[39]:


sns.barplot(ocean_prox.index, ocean_prox.values, alpha=0.7) 
plt.title('Number of houses - Ocean Proximity')
plt.ylabel('Number of houses')
plt.xlabel('Ocean Proximity')
plt.show()


# ## plotting data according to longitude and latitude

# In[25]:



df.plot(kind='scatter', x='longitude', y='latitude', alpha=0.4, 
    s=df['population']/100, #size of the circle based on population/100
        label='population', figsize=(10,7), 
    c='median_house_value',
        cmap=plt.get_cmap('jet'), colorbar=True)

plt.xticks()
plt.yticks()
plt.title('Population number by area colored according to house values')


# ## print heatmap for correlation

# In[26]:


plt.figure(figsize=(10,10))
sns.heatmap(df.corr(), annot=True) 


# In[27]:


df_ocean = pd.get_dummies(df.ocean_proximity) #with the value of the 'ocean_proximity' we create columns
df[df_ocean.columns] = df_ocean #join new columns to dataset
df = df.drop('ocean_proximity', axis=1) #deleting column ocean_proximity
df.head()


# # separating data

# In[29]:


X = df.drop ('median_house_value', axis=1)
y = df.median_house_value


# # splitting data

# In[42]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=8)
kfold = KFold(n_splits=10, random_state=100, shuffle=True) #cross validation with 10 split


# # decision tree regressor

# In[31]:



params= {
    
    'max_depth':[10], #9,10,11,12,13,14,15
    'min_samples_split':[6], #4,5,6,7,8
    'min_samples_leaf':[4], #2,3,4,5,6,7
    'max_features':[10] #6,7,8,9,10,11,12
        }

reg_tree = DecisionTreeRegressor()
gs = GridSearchCV(estimator=reg_tree, param_grid=params, cv=5, n_jobs=-1) #validate model with his parameters
gs.fit(X_train, y_train) #fitting training set

reg_tree = gs.best_estimator_
print(reg_tree) #printing best estimator values

pred_tree = reg_tree.predict (X_test)

#printing scores
dt_score = r2_score(y_test, pred_tree)
dt_mse = mean_squared_error(y_test, pred_tree)
print('Mean Sqaured Error: %.2f' %dt_mse)
print('Score: %.2f' %dt_score)


# # random forest regressor

# In[32]:


params = {'n_estimators':[1000], #[200,500,1000],
              'max_features': [10],
              'max_depth': [15], #[2,3,4,5,6,7,8,9],
          'min_samples_leaf': [2], #[3,4,5,6,7],
             }

reg_forest = RandomForestRegressor()
gs = GridSearchCV(reg_forest,params, cv=5, n_jobs=-1) #validation for Random Forest
gs.fit (X_train, y_train)
reg_forest=gs.best_estimator_
print(reg_forest)


pred_forest = reg_forest.predict (X_test)
rf_score = r2_score(y_test, pred_forest) 
rf_mse = mean_squared_error(y_test, pred_forest)
print('Mean Sqaured Error: %.2f' %rf_mse)
print('Score: %.2f' %rf_score)


# # scaling data for KNN model

# In[33]:


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train) #fitting and transform training data
X_test = scaler.transform(X_test) #transform test data


# # k neighbors regressor

# In[34]:


params={'n_neighbors': [11], #[3,4,5,6,7,8,9,10,11,12,13,14,15],
       'weights': ['distance'], #['uniform', 'distance'],
        'p':[1] #manhattan_distance, euclidean_distance
       }


reg_knn = KNeighborsRegressor()
gs = GridSearchCV(estimator=reg_knn, param_grid=params,cv=10, n_jobs=-1) #validate model with his parameters
gs.fit(X_train, y_train)

reg_knn = gs.best_estimator_
print(reg_knn) #printing best estimator values

pred_knn =reg_knn.predict(X_test)

knn_score = r2_score(y_test,pred_knn)
knn_mse = mean_squared_error(y_test, pred_knn)
print('Mean Sqaured Error: %.2f' %knn_mse)
print('Score: %.2f' %knn_score)


# In[ ]:




