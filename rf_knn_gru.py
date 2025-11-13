#!/usr/bin/env python
# coding: utf-8

# Student Name: Lucas Marques Balbi
# 
# Email: lb278@njit.edu
# 
# Course: CS634 - Data Mining
# 
# Instructor: Dr. Yasser Adbduallah
# 
# GitHub Repository: XXXX

# # Introduction

# ## Problem Statement

# The project goal is to determine if a patient has a heart disease or not, where 0 represents no disease and 1, 2, 3, 4 are patients with heart disease in different levels. We will use three different binary classification algorithms and implement 10-fold cross validation. The performance metrics will be computed manually (from scratch) 

# ## Project Goals and Scope

# Implementation of random forest, KNN and GRU algorithms to predict which patient has heart disease or not. We will also be using 10-fold cross validation during training and the majority of the metric parameters will be computed from scratch.

# ## Methodology Overview

# We will go over in details about the following procedures:
# 
# *   Loading data
# *   Data Cleaning
# *   Data Visualization
# *   Preprocessing Data
# *   Performace Metrics
# *   Random Forest Algorithm
# *   KNN Algorithm
# *   GRU Algorithm
# *   10-fold Cross Validation & Training
# *   Testing data on ROC curve graph
# *   Results & Conclusion

# ## System packages requirements

# It is necessary to install the following language code and libraries in your system before running the code
# 
# 
# *   Python 3.9+
# 
# 
# *   Pandas
#     * pip install pandas
# *   Numpy
#     * pip install numpy
# *   Matplotlib
#     * pip install matplotlib
# *   Seaborn
#     * pip install seaborn
# *   Scikit-learn
#     * pip install scikit-learn
# *   PyTorch
#     * pip install torch

# ## GitHub Repository Structure

# * **`Running_all_the_algorithms.ipynb`** - The main Jupyter Notebook for the project.
# * **`Midterm_Project_Report.pdf`** - A detailed report and tutorial for the project.
# * **`readme.txt`** - Contains setup instructions and project requirements.
# * **Standalone Scripts:**
#     * `BruteForce.py` - Runs only the Brute-Force algorithm from the command line.
#     * `Apriori.py` - Runs only the Apriori algorithm from the command line.
#     * `FPGrowth.py` - Runs only the FP-Growth algorithm from the command line.
# * **`/Data/`** - Folder containing the datasets.
#     * `amazon.csv`
#     * `bestbuy.csv`
#     * `kmart.csv`
#     * `nike.csv`
#     * `walmart.csv`
# * **`/Screenshots/`** - Folder containing relevant screenshots.
#     * `01_DataCreation01.png`
#     * `01_DataCreation02.png`
#     * `02_Standalone_BruteForce_Script.png`
#     * `02_Standalone_Apriori_Script.png`
#     * `02_Standalone_FPGrowth_Script.png`

# # Dataset 

# ## Downloading dataset

# We are going to use the dataset from the UCI Machine Learning Repository. You can also download the dataset from the link below
# 
# https://archive.ics.uci.edu/dataset/45/heart+disease
# 
# For this project we will pick the **cleveland dataset** but the user can also work on a different dataset from the same source. There are four databases avaliable in the zip file ( Cleveland, Hungary, Switzerland, and the VA Long Beach). We are going to use the dataset from the UCI Machine Learning Repository. The cleveland dataset has been attached to the uploaded file in case you dont want to acess the UCI website.
# 
# Please make sure you have the dataset on the same folder of this file before you run the code.

# ## Loading data

# We are going to start loading the data and having a first look at the data that we are importing

# In[606]:


import pandas as pd
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_curve, auc, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import SubsetRandomSampler
from sklearn.metrics import roc_curve


# In[503]:


#define file path
file_path = os.path.join('processed.cleveland.data')

#load dataset
db_hear_disease_noheader = pd.read_csv(file_path)


# In[504]:


#as we can see the above dataset has no header
#from the 'heart-disease.names' file we can find the description of the features
#define the header of the dataset
header = ['age', 
         'sex', #0=female 1=male
         'cp', #chest pain type 1=typical angina, 2=atypical angina, 3=non-anginal pain, 4=asymptomatic
         'trestbps', #resting blood pressure ( mmHg)
         'chol', #serum chlestoral (mg/dl)
         'fbs', #fasting blood sugar > 0 (1=T and 0=F)
         'restecg', #resting electrocardiographic results; 
                    #Value 0: normal, 
                    #Value 1: having ST-T wave abnormality (T wave inversions and/or ST elevation or depression of > 0.05 mV)
                    #Value 2: showing probable or definite left ventricular hypertrophy by Estes' criteria

         'thalach', #maximum heart rate achieved
         'exang', #exercise induced angina (1 = yes; 0 = no)
         'oldpeak', #ST depression induced by exercise relative to rest
         'slope', #the slope of the peak exercise ST segment
                  # Value 1: upsloping
                  # Value 2: flat
                  # Value 3: downsloping
         'ca', #number of major vessels (0-3) colored by flourosopy
         'thal', #3 = normal; 6 = fixed defect; 7 = reversable defect
         'target'
         ]



# In[505]:


#lets add the header to the dataset
df_raw = pd.read_csv(file_path, header=None, names=header)


# In[506]:


#we want to work with binary classification algorithms so lets convert the target data to 0/1
#everything that is not zero should be 1
df_raw['target'] = df_raw['target'].apply(lambda x: 1.0 if x > 0 else 0.0)



# Great! Now that we have a dataset with the header we will proced to the preprocessing stage

# ## Data Cleaning

# In this part we will clean the data and make sure there is no missing values

# In[510]:


#first lets collect general info from the dataset
# df_raw.info()


# we have 14 features and 303 data points in the dataset

# In[512]:


#since we have two features that have format of 'objects' lets try to find why it is not 'float64'
# print(df_raw['ca'].value_counts(dropna=False))


# In[513]:


#now lets find all the different values for thal feature
# print(df_raw['thal'].value_counts(dropna=False))


# It was found '?' for both features.

# In[515]:


#Lets replace the '?' with NaN
df_raw.replace('?', np.nan, inplace=True)

#lets check if there are more NaN
# df_raw.isnull().sum()


# In[516]:


#ok we have 6 datapoints with missing info. we could define a syntetic value for it or just delete it
#we are going to just delete them since they represent just 2% of the whole dataset (6/303)
df = df_raw.dropna().copy()
# df.info()


# Now we reduced the dataset to 297 data points

# In[518]:


#lets convert the ca and thal values to float64
df['ca'] = df['ca'].astype(float)
df['thal'] = df['thal'].astype(float)
# df.info()


# We took care of missing values now we are ready to go for the next step which is data visualization

# ## Data Visualization

# We are going to investigate more in details each feature from the dataset

# In[522]:


#we can have some stats from the dataset
# df.describe()


# In[523]:


#plot histogram age vs heart disease
# plt.figure(figsize=(10, 6))
# sns.histplot(
#     data=df, 
#     x='age', 
#     hue='target', 
#     multiple='stack',
#     bins=10 # Group into 10 bins
# )
# plt.title('Age Distribution by Heart Disease')
# plt.xlabel('Age')
# plt.ylabel('Number of patients')
# plt.legend(title='Heart Disease', labels=['Heart Disease', 'No Disease'])
# plt.show()


# In[524]:


# #plot graph sex vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='sex', hue='target', data=df)
# plt.title('Sex vs Heart Disease')
# plt.xlabel('Sex')
# plt.ylabel('Number of patients')

# #where it is zero should be female and 1 should be male
# ax.set_xticks([0, 1])
# ax.set_xticklabels(['Female (0)', 'Male (1)'])

# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()
# plt.show()


# In[525]:


# #plot graph cp vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='cp', hue='target', data=df)
# plt.title('Chest Pain Type vs Heart Disease')
# plt.xlabel('Chest Pain Type')
# plt.ylabel('Number of patients')

# #define each number what represents
# ax.set_xticks([0, 1, 2, 3])
# ax.set_xticklabels(['Typical Angina (0)', 
#                     'Atypical Angina (1)', 
#                     'Non-anginal Pain (2)', 
#                     'Asymptomatic (3)'])
# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()
# plt.show()



# In[526]:


# #plot histogram trestbps vs target
# plt.figure(figsize=(10, 6))
# sns.histplot(
#     data=df, 
#     x='trestbps', 
#     hue='target', 
#     multiple='stack',
#     bins=10 # Group into 10 bins
# )
# plt.title('Resting Blood Pressure Distribution by Heart Disease')
# plt.xlabel('Resting Blood Pressure (mmHg)')
# plt.ylabel('Number of patients')
# plt.legend(title='Heart Disease', labels=['Heart Disease', 'No Disease'])
# plt.show()


# In[527]:


# #plot histograph chol vs target
# plt.figure(figsize=(10,5))
# sns.histplot(
#     data=df, 
#     x='chol', 
#     hue='target', 
#     multiple='stack',
#     bins=10 # Group into 10 bins
# )
# plt.title('Cholesterol Distribution by Heart Disease')
# plt.xlabel('Cholesterol (mg/dl)')
# plt.ylabel('Number of patients')
# plt.legend(title='Heart Disease', labels=['Heart Disease', 'No Disease'])
# plt.show()


# In[528]:


# #plot graph fbs vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='fbs', hue='target', data=df)
# plt.title('Fasting Blood Sugar > 120 mg/dl vs Heart Disease')
# plt.xlabel('Fasting Blood Sugar > 120 mg/dl')
# plt.ylabel('Number of patients')

# #where it is zero should be false and 1=true
# ax.set_xticks([0, 1])
# ax.set_xticklabels(['False (0)', 'True (1)'])
# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()
# plt.show()


# In[529]:


# #plot graph restecg vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='restecg', hue='target', data=df)
# plt.title('Resting Electrocardiographic Results vs Heart Disease')
# plt.xlabel('Resting Electrocardiographic Results')
# plt.ylabel('Number of patients')

# #where it is zero should be normal, 1=wave abnormality, 2=left ventricular hypertrophy
# ax.set_xticks([0, 1, 2])
# ax.set_xticklabels(['Normal (0)', 'ST-T Wave Abnormality (1)', 'Left Ventricular Hypertrophy (2)'])
# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()
# plt.show()


# In[530]:


# #plot histogram thalach vs target
# plt.figure(figsize=(10,5))
# sns.histplot(
#     data=df, 
#     x='thalach', 
#     hue='target', 
#     multiple='stack',
#     bins=10 # Group into 10 bins
# )
# plt.title('Maximum Heart Rate Achieved Distribution by Heart Disease')
# plt.xlabel('Maximum Heart Rate Achieved')
# plt.ylabel('Number of patients')
# plt.legend(title='Heart Disease', labels=['Heart Disease', 'No Disease'])
# plt.show()


# In[531]:


# #plot graph exang vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='exang', hue='target', data=df)
# plt.title('Exercise Induced Angina vs Heart Disease')
# plt.xlabel('Exercise Induced Angina')
# plt.ylabel('Number of patients')

# #where it is zero should be false and 1=true
# ax.set_xticks([0, 1])
# ax.set_xticklabels(['No (0)', 'Yes (1)'])
# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()


# In[532]:


# #plot graph oldpeak vs target
# plt.figure(figsize=(10,5))
# sns.histplot(
#     data=df, 
#     x='oldpeak', 
#     hue='target', 
#     multiple='stack',
#     bins=10 # Group into 10 bins
# )
# plt.title('ST Depression Induced by Exercise Relative to Rest Distribution by Heart Disease')
# plt.xlabel('ST Depression Induced by Exercise Relative to Rest')
# plt.ylabel('Number of patients')
# plt.legend(title='Heart Disease', labels=['Heart Disease', 'No Disease'])
# plt.show()


# In[533]:


# #plot graph slope vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='slope', hue='target', data=df)
# plt.title('Slope of the Peak Exercise ST Segment vs Heart Disease')
# plt.xlabel('Slope of the Peak Exercise ST Segment')
# plt.ylabel('Number of patients')

# #where 1= upsloping, 2=flat, 3=downsloping
# ax.set_xticks([0, 1, 2])
# ax.set_xticklabels(['Upsloping (1)', 'Flat (2)', 'Downsloping (3)'])

# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()
# plt.show()


# In[534]:


# #plot graph ca vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='ca', hue='target', data=df)
# plt.title('Number of Major Vessels Colored by Flouroscopy vs Heart Disease')
# plt.xlabel('Number of Major Vessels Colored by Flouroscopy')
# plt.ylabel('Number of patients')

# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()
# plt.show()


# In[535]:


# #plot graph thal vs target
# plt.figure(figsize=(10,5))
# plt.grid(True)
# ax = sns.countplot(x='thal', hue='target', data=df)
# plt.title('Thalium Stress Test Result vs Heart Disease')
# plt.xlabel('Thalium Stress Test Result')
# plt.ylabel('Number of patients')

# #where 3=normal, 6=fixed, 7=reversable defect
# ax.set_xticks([0, 1, 2])
# ax.set_xticklabels(['Normal (3)', 'Fixed Defect (6)', 'Reversable Defect (7)'])

# plt.legend(['No Disease', 'Heart Disease'])
# plt.tight_layout()


# In[536]:


# #plot correlation matrix
# corr_matrix = df.corr()
# plt.figure(figsize=(10, 8))
# sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
# plt.title('Correlation Matrix')
# plt.tight_layout()
# plt.show()


# The features thal (0.53), oldpeak(0.42), exang(0.42), thalach(0.42) and cp(0.41) are the top 5 features more related to the target

# ## Preprocessing Data

# We will normalize the data to improve the eficiency and optimize the training time

# In[540]:


#normalize the data (continuous features only)
scaler = StandardScaler()
df_scaled = df.copy()

#define continuous features
continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
df_scaled[continuous_features] = scaler.fit_transform(df[continuous_features])

# df_scaled.describe()


# ## Performace Metrics

# In this section, we will define the metrics that will used the following:
# 
# - Values:
#     - TP (True Positive): Correct prediction of patient with heart disease
#     - TN (True Negative): Correct prediction of patient with no heart disease
#     - FP (False Positive): Wrong prediction of patient with heart disease
#     - FN (False Negative): Wrong prediction of patient with no heart disease
#     - P (Positive): Total number of patients with heart disease
#     - N (Negative): Total number of patients with no heart disease
# - Percentages:
#     - TPR (True Positive Rate): The percentage of the prediction of patients with heart disease that are the patients who actually have heart disease
#     - TNR (True Negative Rate): The percentage of the prediction of healthy patients that are the patients who actually are healthy
#     - FPR (False Positive Rate): The percentage of the predictions of patients with heart disease that are the patients who actually are healthy
#     - FNR (False Negative Rate): The percentage of the predictions of healthy patients that are the patients who actually have heart disease.
# - Performance scores (overall quality)
#     - Accuracy: The percentage of all the predictions that are corrected
#     - Balanced Accuracy: It uses the average of TPR and TNR to avoid problems if we have more healthy patients than patients with heart disease for example
#     - Precision: quality of positive predictions by checking the percentage of all the patients who got predicted as with heart disease out of all the patients who actually have heart disease 
#     - Recall: same as TPR
#     - F1 Score: it is special average of precision and recall that computes a number that balances these two parameters
#     - Error Rate: percentage of all predictions that were computed wrong
# - Performance scores (Threshold and probability scores)
#     - ROC (Receiver Operating Characteristic) Curve: A graph that shows how good the model is at separating the two classes across all possible decision thresholds.
#     - AUC (Area Under the Curve): A single number from 0 to 1 that summarizes the entire ROC curve. 1.0 is a perfect classifier, and 0.5 is as bad as a random guess.
#     - BS (Brier Score): Measures the accuracy of the model's probability predictions. It is the mean squared error between expected probabilities and the predicted proabilities.
#     - BSS (Brier Skill Score): Measures how much better the Brier Score is compared to a simple baseline guess. Measures the likelyhood of an event to happen
# - Performance scores (skill scores):
#     - TSS (True Skill Statistic): A simple score that measures how well the model separates the two classes. It's just TPR - FPR.
#     - HSS (Heidke Skill Score): Measures the model's accuracy improvement over a random guess.

# In[543]:


#import metric performance function from py file
from metrics_file import metrics_performance


# ## Random Forest Algorithm

# Random forest algorithm is an ensemble algorithm(bagging) which can be used for classification and regression. The name forest comes from an algorithm that generates multiple decision trees and 'random' comes from for being an algorithm that uses random subset of the data with random subset of features. It uses gini impurity to measure how often a randomly chosen element from the set would be incorrectly labeled 

# In[546]:


#separate features from target
X = df_scaled.drop('target', axis=1)
y = df_scaled['target']

#split data into train and test (20% to be test data and 80% training data)
#later we will split the training data into validation and training data (10foldvalidation)
#therefore our final split will be test(20%), val(8%), training(72%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#lets set all the parameters of the random forest algorithm and run a grid search to find the best parameters
parameters_rf = {
    'n_estimators': [100, 200, 300], #number of trees in the forest
    'max_depth': [5, 10, 15],        #number of sliplts for a single tree
    'min_samples_leaf': [1, 2, 4]    #number of datapoints to be in a final leaf node
}

#define random forest model
rf_model = RandomForestClassifier(random_state=42)

#define grid search
grid_search_rf = GridSearchCV(estimator=rf_model, param_grid=parameters_rf, 
                              cv=10, scoring='accuracy')
grid_search_rf.fit(X_train, y_train)

#print best parameters
print("Best parameters on Random Forest Algorithm: ", grid_search_rf.best_params_)

#store best parameters
n_estimators_rf = grid_search_rf.best_params_['n_estimators']
max_depth_rf = grid_search_rf.best_params_['max_depth']
min_samples_leaf_rf = grid_search_rf.best_params_['min_samples_leaf']


# ## KNN algorithm

# KNN is a algorithm that pick 'k' number of neighbors (data points) that are closest to it. It can use manthan or eucliden distance to measure which data points are closer to the unseen data.

# In[549]:


#we will now define the parameters for KNN and run the grid search
parameters_knn = {
    'n_neighbors': [3, 5, 7, 9, 11, 15, 19, 21], #number of neighbors
    'weights': ['uniform', 'distance'],          #uniform=vote by neighbor; distance=vote by distance
    'p': [1, 2]                                  #1=manhattan distance; 2=euclidean distance
}

#define KNN model
knn_model = KNeighborsClassifier

#define grid search
grid_search_knn = GridSearchCV(estimator=knn_model(), param_grid=parameters_knn, 
                               cv=10, scoring='accuracy')
grid_search_knn.fit(X_train, y_train)

#print best parameters
print("Best parameters on KNN Algorithm: ", grid_search_knn.best_params_)

#store best parameters
n_neighbors_knn = grid_search_knn.best_params_['n_neighbors']
weights_knn = grid_search_knn.best_params_['weights']
p_knn = grid_search_knn.best_params_['p']


# ## GRU Algorithm

# It is a type of RNN (recurrent neural network) that works well on sequence data like word sentence, time series or audio analysis. It works with a small memory from the previous elements from the sequence. For example, it can remember the information from the previous word. The dynamic of this algorithm is to remember important information from previous elements and forget the ones not relevant. In our project, we have tabular data so we are already expecting the GRU model to have a poor performance.

# In[552]:


#we will now prepare the data to use on GRU model
#our current data is on the 2D format (datapoints, features)
#we will need to convert it to 3D tensor(batchsize, sequencelength, features)
#sequence_length would be the number of words in a sequence or number of days for time series data
#in our case we will force our data to have a length sequence of 1
#therefore, each patient has 13 features and sequence of one step

#prepare X data
#define batch size
#we will train about 214 datapoints for each training so 10% of that would 22
#I just picked the next values that is 2^n
batch_size = 32 

#define input size
input_size = X_train.shape[1] #13 features

#convert numpy to pytorch tensor (297*.8= 237, so X_train shape should be (237,13))
#and tensor X_train shape (237,1,13)
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32)

#reshape X (datapoints, features) to (datapoints, 1, features)
X_train_tensor = X_train_tensor.view(-1, 1, input_size)
X_test_tensor = X_test_tensor.view(-1, 1, input_size)

#reshape y from (datapoints, ) to (datapoints, 1)
y_train_tensor = y_train_tensor.view(-1, 1)
y_test_tensor = y_test_tensor.view(-1, 1)

#create dataloaders
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

#print shape of outputs
print("Shape of X_train: ", X_train.shape)
print("Shape of X_train_tensor: ", X_train_tensor.shape)
print("Shape of y_train: ", y_train.shape)
print("Shape of y_train_tensor: ", y_train_tensor.shape)


# In[553]:


#define GRUmodel
#it will have one hidden layer and one linear output layer

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        #GRU layer
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)

        #linear layer
        self.fc = nn.Linear(hidden_size, 1)

        #define sigmoid for binary classification
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        #initialize hidden state
        hidden_layer_initial = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
    
        #data going thru GRU
        gru_out, _ = self.gru(x, hidden_layer_initial)
    
        #collect data from the last time step (for us it is going to be 1)
        out = gru_out[:, -1, :]
    
        #pass the last output thru linear layer
        out = self.fc(out)
    
        #pass the output thru sigmoid
        out = self.sigmoid(out)

        return out

print("GRU model has been created")


# Grid Search does not work on pytorch, so we could create one from scratch but the propurse of this project is not to go deep into that. Therefore, we will set the hyperparameters for the GRU model

# In[555]:


#set hyperparamters
hidden_size = 64
n_layers = 1
learning_rate = 0.001
n_epochs = 100

#define gru
model_GRU = GRUModel(input_size, hidden_size, n_layers)
criterion_GRU = nn.BCELoss() #binary cross entropy loss (for 0-1 sigmoid)
optimizer_GRU = torch.optim.Adam(model_GRU.parameters(), lr=learning_rate)

#create function for training
def train_model_GRU(model, dataloader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    for inputs, labels in dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

#create evaluation function
def evaluate_model_GRU(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    all_true_targets = []
    all_predictions_probs = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            #store results and send them to cpu
            all_predictions_probs.append(outputs.cpu().numpy())
            all_true_targets.append(labels.cpu().numpy())

    #combine all batches together
    all_predictions_probs = np.concatenate(all_predictions_probs).flatten()
    all_true_targets = np.concatenate(all_true_targets).flatten()

    #convert predictions to binary
    all_predictions = np.where(all_predictions_probs > 0.5, 1, 0)

    #run metrics function
    metrics = metrics_performance(all_true_targets, all_predictions, all_predictions_probs)

    #add the average loss to the dictionary
    metrics['average_loss'] = total_loss / len(dataloader)

    return metrics


print("Hyperparameters were defined; training and evaluation functions were created")


# ## 10-Fold Cross Validation & Training

# We are going to use the 10-Fold Cross validation technique to split the data into 10 parts. We will use one of the 10 folds as the test data and we will train the tree algorithms using the other 9 folds of the data. Then, we will collect the metrics for all the three algorithms and start the process again for the next fold of the data. The second fold will become the unseen data and we will repeat the same steps mentioned until we get to use the last fold as the unseen data. At the end, we will have 10 different metrics one for each fold and we will compute the average of the metrics for each algorithm. Finally, we will plot the graph with ROC curve and AUC. 
# 
# Important notice is that we are going to use stratified kfold to prevent to have a fold with a lot of datapoints with the same classification. For example, if we just use the regular kfold we may have a fold with so many patients with heart disease that would impact the model evaluation. The trick from the stratified kfold is to keep the same percentage of datapoints with heart disease and healthy inside each fold. Therefore, the average score will not be drastically impacted by a fold with poor evaluation.

# In[558]:


#define kfold
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

#define metric columns
metric_cols = ['TP', 'TN', 'FP', 'FN', 'P', 'N', 
               'TPR', 'TNR', 'FPR', 'FNR', 'accuracy', 'balanced_accuracy', 
               'precision', 'recall', 'f1score', 'error_rate', 
               'AUC', 'BS', 'BSS', 'TSS', 'HSS', 'average_loss']

#create empty dataframe to store results
results_df = pd.DataFrame(columns=metric_cols, index=['Random Forest', 'KNN', 'GRU'])


#create empty list to store metrics for each algorithm
metrics_rf = []
metrics_knn = []
metrics_gru = []

#create a variable to compute the total training time for each algorithm
total_training_time_rf = 0.0
total_training_time_knn = 0.0
total_training_time_gru = 0.0

#start kfold loop
for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train, y_train)):
    print(f"\nFold {fold + 1}")

    #define RF
    rf_model = RandomForestClassifier(n_estimators=n_estimators_rf, 
                                      max_depth=max_depth_rf, 
                                      min_samples_leaf=min_samples_leaf_rf)
    
    #define KNN
    knn_model = KNeighborsClassifier(n_neighbors=n_neighbors_knn, 
                                      weights=weights_knn, 
                                      p=p_knn)
    
    #define GRU
    model_GRU = GRUModel(input_size, hidden_size, n_layers)

    #split the data for scikitlearn
    X_train_fold, X_val_fold = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]

    #split the data for pytorch using subsetrandomsampler
    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler = SubsetRandomSampler(val_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)
    val_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=val_sampler)



    #random forest training
    print("Training Random Forest has started")
    start_time_rf = time.time()
    rf_model.fit(X_train_fold, y_train_fold)
    end_time_rf = time.time()
    print("Training Random Forest has finished")

    #compute predicted and probs
    y_pred_rf = rf_model.predict(X_val_fold)
    y_pred_prob_rf = rf_model.predict_proba(X_val_fold)[:, 1]

    #compute metrics
    metrics_rf.append(metrics_performance(y_val_fold, y_pred_rf, y_pred_prob_rf))


    #KNN training
    print("Training KNN has started")
    start_time_knn = time.time()
    knn_model.fit(X_train_fold, y_train_fold)
    end_time_knn = time.time()
    print("Training KNN has finished")

    #compute predicted and probs
    y_pred_knn = knn_model.predict(X_val_fold)
    y_pred_prob_knn = knn_model.predict_proba(X_val_fold)[:, 1]

    #compute metrics
    metrics_knn.append(metrics_performance(y_val_fold, y_pred_knn, y_pred_prob_knn))



    #GRU training
    print("Training GRU has started")
    start_time_gru = time.time()
    for epoch in range(n_epochs):
        train_loss = train_model_GRU(model_GRU, train_loader, criterion_GRU, optimizer_GRU)
    end_time_gru = time.time()
    print("Training GRU has finished")

    #compute metrics
    metrics_gru.append(evaluate_model_GRU(model_GRU, val_loader, criterion_GRU))

    print(f"Fold {fold + 1} has finished")

    #print results for each fold using results table
    results_df_fold = {
        'Random Forest': pd.Series(metrics_rf[-1]),
        'KNN': pd.Series(metrics_knn[-1]),
        'GRU': pd.Series(metrics_gru[-1])
    }

    results_df_fold = pd.DataFrame(results_df_fold)
    print(results_df_fold.reindex(metric_cols).round(decimals=2))

    #add each algorithm training time to total trainign time
    total_training_time_rf += end_time_rf - start_time_rf
    total_training_time_knn += end_time_knn - start_time_knn
    total_training_time_gru += end_time_gru - start_time_gru

print("Kfold validation has finished")

#create table with average of the 10 folds
df_rf = pd.DataFrame(metrics_rf)
df_knn = pd.DataFrame(metrics_knn)
df_gru = pd.DataFrame(metrics_gru)

#compute average and replace values
results_df.loc['Random Forest'] = df_rf.mean()
results_df.loc['KNN'] = df_knn.mean()
results_df.loc['GRU'] = df_gru.mean()

#force all the values to be float (NaN was not letting me round up)
results_df = results_df.astype(float)

print("\n\nAverage 10-Fold Results")
print(results_df.round(decimals=2).T)



# ## Testing data on ROC curve graph

# In[610]:


#predict prob for the test set for random forest
y_pred_prob_rf = rf_model.predict_proba(X_test)[:, 1]

#random forest ROC and AUC scores
FPR_rf, TPR_rf, thresholds_rf = roc_curve(y_test, y_pred_prob_rf)
AUC_rf = auc(FPR_rf, TPR_rf)

#plot ROC curve and AUC area
plt.figure(figsize=(8, 6))
plt.plot(FPR_rf, TPR_rf, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % AUC_rf)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Random Forest (ROC) Curve')
plt.legend(loc="lower right")
plt.show()


# In[612]:


#predict prob for the test set for KNN
y_pred_prob_knn = knn_model.predict_proba(X_test)[:, 1]

#KNN ROC and AUC scores
FPR_knn, TPR_knn, thresholds_knn = roc_curve(y_test, y_pred_prob_knn)
AUC_knn = auc(FPR_knn, TPR_knn)

#plot ROC and AUC graph
plt.figure(figsize=(8, 6))
plt.plot(FPR_knn, TPR_knn, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % AUC_knn)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('KNN (ROC) Curve')
plt.legend(loc="lower right")
plt.show()


# In[614]:


#predict prob for GRU
y_pred_prob_gru = model_GRU(X_test_tensor).detach().numpy().flatten()

#ROC and AUC score for GRU
FPR_gru, TPR_gru, thresholds_gru = roc_curve(y_test, y_pred_prob_gru, pos_label=1)
AUC_gru = auc(FPR_gru, TPR_gru)

#plot ROC and AUC graph
plt.figure(figsize=(8, 6))
plt.plot(FPR_gru, TPR_gru, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % AUC_gru)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('GRU (ROC) Curve')
plt.legend(loc="lower right")
plt.show()  


# # Results & Conclusion

# The project successfully implemented Random Forest, KNN and GRU algorithms to predict if a patient has heart disease or not.
# 
# The output was expected to be a better performance for KNN and Random Forest because the dataset has a low number of datapoints. GRU had a low accuracy because it is an algorithm designed for larger dataset where the order of datapoints matter like in sequences of words or stock prices over time. Therefore, our dataset does not have sequential or temporal relation data, so the GRU was already expected to have lower accuracy compared to the other two algorithms. For a future project, it is recommended to use neural network algorithm instead of GRU.
# 
# The cross validation method used in the project was a specific type that also ensures that each fold has the same amount of target values in the folds avoiding we have a few folds that will perform poorly compared to others. Without the implementation of the stratified kfold, we would have a lower average accuracy at the end.
# 
# Below you can also find the total training time for each algorithm
# 

# In[561]:


print("Total time for Random Forest Algorithm: ", total_training_time_rf, "seconds")
print("Total time for KNN Algorithm: ", total_training_time_knn, "seconds")
print("Total time for GRU Algorithm: ", total_training_time_gru, "seconds")


# The GRU method takes more time take more time compared to the other two which was expected since it is an algorithm used for heavy dataset and working on neural network.
# 
# However, the Random Forest is the algorithm that came out with the best results. KNN did also performed well. Comparing the Random Forest and KNN algorithms we can say the following:
# - Random forest got a little better accuracy and balance accuracy than KNN (81% vs 79%) and f1 score (79% vs 77%).
# - When it comes to distinguish which patient has heart disease or not, Random Forest also got a better ability to classify the patients in the training data, because the AUC score is higher (94% vs 93%).
# - Random forest got better precision value so it is better to predict that a patient has a heart disease (86% vs 81%).
# - Both algorithm got the same value for recall, so both can find 75% patients who really have heart disease out of all positive cases.
# - Random forest will be less likely to get say that a patient has heart disease but actually the person is healthy because the FPR is smaller(13% and 17%)
# 
# Finally, this project was a great opportunity to get some hands-on experience with machine learning and deep learning algorithms. It also helped me get more familiar with performance metrics and different ways to validate a model before testing it on the data. A future project could be using real data on a greater scale.

# # Running each algorithm as standalone scripts

# Make sure you have the Data folder saved in the folder where you have the script files

# ## Random Forest

# ![Third data creation screenshot](screenshots/02_Standalone_BruteForce_Script.png)

# ## KNN

# ![Fourth data creation screenshot](screenshots/02_Standalone_Apriori_Script.png)

# ## GRU

# ![Fifth data creation screenshot](screenshots/02_Standalone_FPGrowth_Script.png)
