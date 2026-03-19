#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 29 13:02:01 2023

@author: devyanirastogi
"""
# import packages required for the project
import random 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
from scipy import stats 
from sklearn.linear_model import LinearRegression 
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans 
from sklearn.metrics import silhouette_samples 
from sklearn.metrics import r2_score
from sklearn.decomposition import PCA 
import statsmodels.api as sm 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score 

# Set the random seed as N- number (N10399674)  
random.seed(10399674) 

# Download the data from Desktop
the_data = np.genfromtxt('/Users/devyanirastogi/Desktop/theData.csv',delimiter=',')
the_art = pd.read_csv('/Users/devyanirastogi/Desktop/theArt.csv', delimiter=',') 

#%% QUESTION 1 
# Is classical art more well liked than modern art? 
# select the columns in dataset "theArt.csv" that correspond to classical and modern art  
random.seed(10399674) 

# .index() is a very helpful function. It would give us the row numbers which correspond to classical and modern art. 
classical_art = the_art[the_art["Source (1 = classical, 2 = modern, 3 = nonhuman)"] == 1].index
modern_art    = the_art[the_art["Source (1 = classical, 2 = modern, 3 = nonhuman)"] == 2].index
  
# preference ratings for classical and modern art. The row numbers found above are now the column numbers for "theData.csv" dataset.
# in running the following code, we get an array of the preference ratings for the classical and modern art by 300 users 
classical_ratings = the_data[:,classical_art] 
modern_ratings    = the_data[:,modern_art] 


# cleaning the data 
# getting rid of the missing values ("Nan") 

# Pruning data row wise
#Create a temporary array that represents where the nans are, in the 3 arrays 
temp = np.array([np.isnan(classical_ratings),np.isnan(modern_ratings)],dtype=bool) 
# convert boolean to int, because either it is nan, or not (true or false), so we can compute - there are ways to use the booleans straight up, but this is easier
temp2 = temp*1 
# take sum of nans that represent missing values for each user 
temp3 = sum(temp2) 
#We can get away with naming these variables "temp" here, because they are just waypoints, we don't need them for anything outside of this computation. We might even package this logic as a function later, if we want to reuse it. 
# find the indices of participants with any missing data (who have at least 1 missing rating)
missingData = np.where(temp3>0) 
#"where" is a very helpful function. It finds the indices of elements of an array that fulfill certain logical conditions
#Now we can use this index to remove data row-wise
classical_ratings = np.delete(classical_ratings,missingData) 
modern_ratings = np.delete(modern_ratings,missingData) 

# Mention the number of specifications
num_specs = 2 

# 2D array 
combinedData1 = np.transpose(np.array([classical_ratings,modern_ratings])) 

# Descriptive statistics - we are looking for very special numbers that
# capture the essence of the entire dataset 
#(central tendency) and the dispersion. Usually median and SD. 

# Initialize container to store descriptives:
descriptivesContainer1 = np.empty([num_specs,4]) #Initialize as empty
descriptivesContainer1[:] = np.NaN  #Filling them with nans to begin with

for ii in range(num_specs):
        descriptivesContainer1[ii,0] = np.median(combinedData1[:,ii]) # Median
        descriptivesContainer1[ii,1] = np.std(combinedData1[:,ii]) # SD
        descriptivesContainer1[ii,2] = len(combinedData1[:,ii]) # n
        descriptivesContainer1[ii,3] = descriptivesContainer1[ii,1]/np.sqrt(descriptivesContainer1[ii,2]) # sem

#Visualizing the two arrays in a histogram before we proceed with hypothesis testing 
bins = np.linspace(0, 8 , 8)
plt.hist(classical_ratings, bins, alpha=0.5, label="Ratings for Classical Art")
plt.hist(modern_ratings, bins, alpha=0.5, label= "Ratings for Modern Art" )
plt.legend(loc='upper left')
plt.title ("Preference ratings for Classical and Modern Art") 
plt.xlabel("Preference Ratings")
plt.ylabel("Frequency")
plt.show()

# As seen from the descriptive statistics and its visualization, the median for classical art ratings is higher than modern art ratings. 

# Conducting the Mann-Whitney U Test
'''
One-Tailed Test 
H0: The median of classical ratings is the same as the median of modern ratings
H1: The median of classical ratings is greater than the median of modern ratings
We have assumed a significance level of 0.05 
'''
u1,p1 = stats.mannwhitneyu(combinedData1[:,0],combinedData1[:,1]) #Conducting Mann-Whitney U Test
print(u1) 
print (p1)  
#Based on the p-value, we can reject the null hypothesis. We have statistically significant evidence to show that the median of classical art ratings is higher than that of modern art ratings.


#%% QUESTION 2 
#Is there a difference in the preference ratings for modern art vs. non-human (animals and computers) generated art? 
# select the columns in dataset "theArt.csv" that correspond to classical and modern art  
random.seed(10399674) 

# .index() is a very helpful function. It would give us the row numbers which correspond to classical and modern art. 
modern_art   = the_art[the_art["Source (1 = classical, 2 = modern, 3 = nonhuman)"] == 2].index
nonhuman_art = the_art[the_art["Source (1 = classical, 2 = modern, 3 = nonhuman)"] == 3].index 
  
# preference ratings for classical and modern art. The row numbers found above are now the column numbers for "theData.csv" dataset.
# in running the following code, we get an array of the preference ratings for the classical and modern art by 300 users 
modern_ratings = the_data[:,modern_art] 
# The sample size of modern art ratings > non human art ratings. 
# Therefore, we randomly draw "n" samples from modern_ratings such that n = sample size of non human art ratings 
random.seed(10399674) 
random_columns = np.random.randint(1,len(modern_art),len(nonhuman_art))
modern_ratings = modern_ratings[:,random_columns] 

nonhuman_ratings = the_data[:,nonhuman_art] 


# cleaning the data 
# getting rid of the missing values ("Nan") 

# Pruning data row wise
#Create a temporary array that represents where the nans are, in the 3 arrays 
temp = np.array([np.isnan(modern_ratings),np.isnan(nonhuman_ratings)],dtype=bool) 
# convert boolean to int, because either it is nan, or not (true or false), so we can compute - there are ways to use the booleans straight up, but this is easier
temp2 = temp*1 
# take sum of nans that represent missing values for each user 
temp3 = sum(temp2) 
#We can get away with naming these variables "temp" here, because they are just waypoints, we don't need them for anything outside of this computation. We might even package this logic as a function later, if we want to reuse it. 
# find the indices of participants with any missing data (who have at least 1 missing rating)
missingData = np.where(temp3>0) 
#"where" is a very helpful function. It finds the indices of elements of an array that fulfill certain logical conditions
#Now we can use this index to remove data row-wise
modern_ratings = np.delete(modern_ratings,missingData) 
nonhuman_ratings = np.delete(nonhuman_ratings,missingData) 

# Mention the number of specifications
num_specs2 = 2 

# 2D array 
combinedData2 = np.transpose(np.array([modern_ratings,nonhuman_ratings])) 

# Descriptive statistics - we are looking for very special numbers that
# capture the essence of the entire dataset - the expected value or typical number 
#(central tendency) and the dispersion. Usually mean and SD. 

# Initialize container to store descriptives:
descriptivesContainer2 = np.empty([num_specs,4]) #Initialize as empty
descriptivesContainer2[:] = np.NaN  #Filling them with nans to begin with

for ii in range(num_specs2):
    descriptivesContainer2[ii,0] = np.median(combinedData2[:,ii]) # Median
    descriptivesContainer2[ii,1] = np.std(combinedData2[:,ii]) # SD
    descriptivesContainer2[ii,2] = len(combinedData2[:,ii]) # n
    descriptivesContainer2[ii,3] = descriptivesContainer2[ii,1]/np.sqrt(descriptivesContainer2[ii,2]) # sem

#Visualizing the two arrays in a histogram before we proceed with hypothesis testing 
bins = np.linspace(0, 8 , 8)
plt.hist(classical_ratings, bins, alpha=0.5, label="Ratings for Modern Art")
plt.hist(modern_ratings, bins, alpha=0.5, label= "Ratings for Non-Human Art" )
plt.legend(loc='upper left')
plt.title ("Preference ratings for Modern and Non-Human Art") 
plt.xlabel("Preference Ratings")
plt.ylabel("Frequency")
plt.show()

# As seen from the descriptive statistics and its visualization, the median for modern art ratings is higher than non-human art ratings. 

# Conducting the Mann-Whitney U Test
'''
Two-Tailed Test 
H0: The median of modern art ratings is the same as the median of non- human ratings
H1: The median of modern art ratings is not the same as the median of non- human ratings
We have assumed a significance level of 0.05 
'''
u2,p2 = stats.mannwhitneyu(combinedData2[:,0],combinedData2[:,1]) #Conducting Mann-Whitney U Test
print(u2) 
print (p2)  
#Based on the p-value, we can reject the null hypothesis. We have statistically significant evidence to show that the median of modern art ratings is higher than that of non-human art ratings.

#%% QUESTION 3
# Do women give higher art preference ratings than men?
#Creating subsets for men and women ratings
random.seed(10399674) 

male_ratings   = the_data[np.where(the_data[:,216]==1)]
female_ratings = the_data[np.where(the_data[:,216]==2)] 

# cleaning the data 
# getting rid of the missing values ("Nan") 

#Cleaning data and only keep the finite elements (not infinity or NaN)
male_ratings   = male_ratings[np.isfinite(male_ratings)] 
female_ratings = female_ratings[np.isfinite(female_ratings)]

# Mention the number of specifications
num_specs3 = 2 

# 2D array 
combinedData3 = np.transpose(np.array([male_ratings,female_ratings])) 

# Descriptive statistics - we are looking for very special numbers that
# capture the essence of the entire dataset - the expected value or typical number 
#(central tendency) and the dispersion. Usually mean and SD. 

# Initialize container to store descriptives:
descriptivesContainer3 = np.empty([num_specs3,4]) #Initialize as empty
descriptivesContainer3[:] = np.NaN  #Filling them with nans to begin with

for ii in range(num_specs3):
    descriptivesContainer3[ii,0] = np.median(combinedData3[ii]) # Median
    descriptivesContainer3[ii,1] = np.std(combinedData3[ii]) # SD
    descriptivesContainer3[ii,2] = len(combinedData3[ii]) # n
    descriptivesContainer3[ii,3] = descriptivesContainer3[ii,1]/np.sqrt(descriptivesContainer3[ii,2]) # sem

#Visualizing the two arrays in a histogram before we proceed with hypothesis testing 
bins = np.linspace(0, 8 , 8)
plt.hist(male_ratings, bins, alpha=0.5, label=" Male Ratings")
plt.hist(female_ratings, bins, alpha=0.5, label= "Female Ratings" ) 
plt.legend(loc='upper left')
plt.title (" Male and Female Preference Ratings ") 
plt.xlabel("Preference Ratings")
plt.ylabel("Frequency")
plt.show()

# As seen from the descriptive statistics and its visualization, the median for female art ratings is higher than male art ratings. 

# Conducting the Mann-Whitney U Test
'''
One- Tailed Test: 
H0: Median ratings of women is the same as that of men.
H1: Median ratings of women is greater than that of men. 
We have assumed a significance level of 0.05 
'''

u3,p3 = stats.mannwhitneyu(combinedData3[0],combinedData3[1]) #Conducting Mann-Whitney U Test
print(u3) 
print(p3)

#%% QUESTION 4
#Is there a difference in the preference ratings of users with some art background (some art education) vs. none?
#Creating subsets for men and women ratings
random.seed(10399674) 

no_art_background   =  the_data[np.where(the_data[:,218] == 0)]
art_background = the_data[np.where(the_data[:,216] != 0)] 

# cleaning the data 
# getting rid of the missing values ("Nan") 

#Cleaning data and only keep the finite elements (not infinity or NaN)
no_art_background   = no_art_background[np.isfinite(no_art_background)] 
art_background = art_background[np.isfinite(art_background)] 

# Mention the number of specifications
num_specs4 = 2 

# 2D array 
combinedData4 = np.transpose(np.array([no_art_background,art_background])) 

# Descriptive statistics - we are looking for very special numbers that
# capture the essence of the entire dataset - the expected value or typical number 
#(central tendency) and the dispersion. Usually mean and SD. 

# Initialize container to store descriptives:
descriptivesContainer4 = np.empty([num_specs4,4]) #Initialize as empty
descriptivesContainer4[:] = np.NaN  #Filling them with nans to begin with

for ii in range(num_specs4):
    descriptivesContainer4[ii,0] = np.median(combinedData4[ii]) # Median
    descriptivesContainer4[ii,1] = np.std(combinedData4[ii]) # SD
    descriptivesContainer4[ii,2] = len(combinedData4[ii]) # n
    descriptivesContainer4[ii,3] = descriptivesContainer4[ii,1]/np.sqrt(descriptivesContainer4[ii,2]) # sem

#Visualizing the two arrays in a histogram before we proceed with hypothesis testing 
bins = np.linspace(0, 8 , 8)
plt.hist(no_art_background, bins, alpha=0.5, label= "No Art Background")
plt.hist(art_background, bins, alpha=0.5, label= "Some Art Background" ) 
plt.legend(loc='upper left')
plt.title ("Preference Ratings of users with varying art backgrounds") 
plt.xlabel("Preference Ratings")
plt.ylabel("Frequency")
plt.show() 

'''
Two- Tailed Test: 
H0: Median ratings of users with no art background is the same as median ratings of users with some art background
H1: Median ratings of users with no art background is not the same as median ratings of users with some art background 
'''

#Mann-Whitney U Test:
u4,p4 = stats.mannwhitneyu(combinedData4[0],combinedData4[1]) #Conducting Mann-Whitney U Test
print (u4)
print (p4) 


#%% QUESTION 5 
# Build a regression model to predict art preference ratings from energy ratings only. 

random.seed(10399674) 

# Isolate preference ratings and energy ratings
y_art_ratings_5 = the_data[:, :91] 
x_energy_ratings = the_data[:, 91:182] 

# Remove rows with NaN values
y_art_ratings_5 = y_art_ratings_5 [~np.isnan(y_art_ratings_5).any(axis=1)] 
x_energy_ratings = x_energy_ratings[~np.isnan(x_energy_ratings).any(axis=1)] 

# Calculate row-wise means
av_array_y = np.mean(y_art_ratings_5, axis=1)
av_array_x = np.mean(x_energy_ratings, axis=1)

x = av_array_x #This is our independent variable (energy ratings) 
y = av_array_y #This is our dependent variable (art preference ratings) 
 
# Linear Regression
# Using the betas from the first (training) dataset, but measuring the error with the second (test) dataset
xTrain, xTest , yTrain, yTest = train_test_split(x, y, test_size= 0.5, random_state = 10399674) 


#Reshaping the dependent variable arrays
xTrain = xTrain.reshape(len(xTrain),1) 
xTest = xTest.reshape(len(xTest),1) 

#Performing linear regression:
    
#Creating model using training set
reg_model = LinearRegression().fit(xTrain,yTrain) 
b0, b1 = reg_model.intercept_, reg_model.coef_ # Reach into the model object and get the betas and intercept out
print (b0)
print (b1) 

# Cross-validation. Using the betas from the first (training) dataset, but measuring the error with the second (test) dataset
yHat1 = b1[0]*xTrain[:,0] + b0
yHat2 = b1[0]*xTest[:,0]  + b0 
rmse = np.sqrt(np.mean((yHat2 - yTest)**2)) #Determining how good model is which has been trained by comparing with the yTest values

print (rmse) 
#We are getting an rmse value of 0.6417105210705905. This implies that the standard deviation of the unexplained variance is 0.6417105210705905. However we must take into consideration that it is univariate. 

# Compute R-squared score
r2 = r2_score(yTest, yHat2) 
print(f"R-squared score: {r2:.4f}") 

#Visualising our regression
plt.scatter(xTest,yTest,c='b')
plt.plot(xTest,yHat2,c='g')
plt.xlabel('Average Energy Ratings')
plt.ylabel('Average Art Ratings')
plt.show()  


#%% Question 6
#Build a regression model to predict art preference ratings from energy ratings and demographic information.

random.seed(10399674)

#Creating dataset for regression: 
num_people =300
num_paintings=91 

 #Extracting data from dataset
y_art_ratings_6 = the_data[:,0:91]
ratings_x1_energy=the_data[:,91:182]
age_x2 = the_data[:,215]
gender_x3 = the_data[:,216]

#converting to pandas data frame 
y_art_ratings_6 = pd.DataFrame(y_art_ratings_6)
ratings_x1_energy = pd.DataFrame(ratings_x1_energy)
age_x2 = pd.DataFrame(age_x2)
gender_x3 = pd.DataFrame(gender_x3)

cum_ratings = pd.concat([y_art_ratings_6,ratings_x1_energy, age_x2, gender_x3 ], axis=1)
cum_ratings = cum_ratings.dropna()

y_art_ratings_6 = cum_ratings.iloc[:,:91]
ratings_x1_energy = cum_ratings.iloc[:,91:182]
age_x2 = cum_ratings.iloc[:,182]
gender_x3 = cum_ratings.iloc[:,183]

av_row1 = y_art_ratings_6.mean(axis=1)  #art average
av_row2 = ratings_x1_energy.mean(axis=1) #energy average

av_array_y = av_row1.to_numpy() #art average
av_array_x1 = av_row2.to_numpy() #energy average
av_array_x2 = age_x2.to_numpy() #age 
av_array_x3 = gender_x3.to_numpy() #gender

regression_set=np.stack((av_array_y,av_array_x1,av_array_x2,av_array_x3),axis=1) #Regrouping arrays


x=regression_set[:,1:] #This gives us the array of independent variables to be used for regression
y=av_array_y #This gives us the array of art preference ratings to be used in the regressiomn

#Now, performing the regression

#Creating a test set and a train set so as to cross validate model and avoid overfitting
xTrain, xTest , yTrain, yTest = train_test_split(x, y, test_size=0.5, random_state=10399674) 

#Reshaping the dependent variable arrays
xTrain=xTrain.reshape(len(xTrain),3) 
xTest=xTest.reshape(len(xTest),3)

#Performing linear regression:
    
#Creating model using training set
regr = LinearRegression().fit(xTrain,yTrain) 
betas1 = regr.coef_ 
yInt1 = regr.intercept_

# Cross-validation. Using the betas from the first (training) dataset, but
#    measuring the error with the second (test) dataset
yHat2 = betas1[0]*xTest[:,0] + betas1[1]*xTest[:,1] + betas1[2]*xTest[:,2] + yInt1 #Determining how good model is which has been trained by comparing with the yTest values
rmse = np.sqrt(np.mean((yHat2 - yTest)**2))

print (rmse)
#We get an rmse of 0.5843977180560163, which is lower than that in the previous case. Hence, adding demographic profiles has decreased the errors of our model. 


#Comparing our predicted values with the actual values visually
plt.scatter(yHat2,yTest)
plt.xlabel('Predicted Mean Art Preference Ratings')
plt.ylabel('Actual Mean Art Preference Ratings') 
plt.show()

#%% QUESTION 7
# Considering the 2D space of average preference ratings vs. average energy rating, how many clusters can you – algorithmically - identify in this space? Make sure to comment on the identity of the clusters – do they correspond to particular types of art?

random.seed(10399674) 

y_art_ratings_7 = the_data[:, 0:91]
ratings_energy_7 = the_data[:, 91:182] 

# Remove rows with NaN values
valid_rows = ~np.isnan(y_art_ratings_7).any(axis=1)
y_art_ratings_7 = y_art_ratings_7[valid_rows]
ratings_energy_7 = ratings_energy_7[valid_rows]

# Calculate column-wise means
av_art_col = np.mean(y_art_ratings_7, axis=0)
av_energy_col = np.mean(ratings_energy_7, axis=0)

x_7 = np.column_stack((av_art_col, av_energy_col)) 

# Init:
numClusters = 9 # how many clusters are we looping over? (from 2 to 10)
sSum = np.empty([numClusters,1])*np.NaN # init container to store sums

# Compute kMeans for each k:
for ii in range(2, numClusters+2): # Loop through each cluster (from 2 to 10)
    kMeans = KMeans(n_clusters = int(ii)).fit(x_7) # compute kmeans using scikit
    cId = kMeans.labels_ # vector of cluster IDs that the row belongs to
    cCoords = kMeans.cluster_centers_ # coordinate location for center of each cluster
    s = silhouette_samples(x_7,cId) # compute the mean silhouette coefficient of all samples
    sSum[ii-2] = sum(s) # take the sum
    # Plot data:
    plt.subplot(3,3,ii-1) 
    plt.hist(s,bins=20) 
    plt.xlim(-0.2,1)
    plt.ylim(0,250)
    plt.xlabel('Silhouette score')
    plt.ylabel('Count')
    plt.title('Sum: {}'.format(int(sSum[ii-2]))) # sum rounded to nearest integer
    plt.tight_layout() # adjusts subplot 

# Plot the sum of the silhouette scores as a function of the number of clusters, to make it clearer what is going on
plt.plot(np.linspace(2,numClusters,9),sSum)
plt.xlabel('Number of clusters')
plt.ylabel('Sum of silhouette scores')
plt.show()

#When the number of clusters is 4, we get the highest silhouette score. Hence we use k=4. 
numClusters = 4
kMeans = KMeans(n_clusters = numClusters).fit(x_7) 
cId = kMeans.labels_ 
cCoords = kMeans.cluster_centers_ 

# Plot the color-coded data:
for ii in range(numClusters):
    plotIndex = np.argwhere(cId == int(ii))
    plt.plot(x_7[plotIndex,0],x_7[plotIndex,1],'o',markersize=1)
    plt.plot(cCoords[int(ii-1),0],cCoords[int(ii-1),1],'o',markersize=5,color='black')  
    plt.xlabel('Average Art Ratings')
    plt.ylabel('Average Energy Ratings')

plt.show()

#%% QUESTION 8 
# Considering only the first principal component of the self-image ratings as inputs to a
# regression model – how well can you predict art preference ratings from that factor alone? 

random.seed(10399674) 

#Cleaning data after converting to dataframe
y_art_ratings_8 = the_data[:,0:91]
y_art_ratings_8 = pd.DataFrame(y_art_ratings_8)

self_image_ratings=the_data[:,205:215]
self_image_ratings= pd.DataFrame(self_image_ratings)

all_ratings = pd.concat([y_art_ratings_8,self_image_ratings], axis=1)
all_ratings = all_ratings.dropna()

y_art_ratings_8 = all_ratings.iloc[:,:91]
self_image_ratings = all_ratings.iloc[:,91:]


df3=self_image_ratings.to_numpy() #Converting back to numpy array

#We need to perform dimensionality reduction through PCA
#Compute and visualize the correlation matrix
corrMatrix = np.corrcoef(df3,rowvar=False) #Compute the correlation matrix

# Plot the data:
plt.imshow(corrMatrix) 
plt.xlabel('Self Image Statement')
plt.ylabel('Self Image Statement')
plt.colorbar()
plt.show()
#Variables are correlated with each other, but not at that large a magnitude

# 1. Z-score the data:
zscoredData = stats.zscore(df3) 

# 2. Initialize PCA object and fit to our data:
pca = PCA().fit(zscoredData)

# 3a. Eigenvalues: Single vector of eigenvalues in decreasing order of magnitude
eigVals = pca.explained_variance_

# 3b. "Loadings" (eigenvectors): Weights per factor in terms of the original data. 
loadings = pca.components_

# 3c. Rotated Data: 
rotatedData = pca.fit_transform(zscoredData)

# 4. For the purposes of this, you can think of eigenvalues in terms of 
# variance explained:
varExplained = eigVals/sum(eigVals)*100

# Now let's display this for each factor: 
for ii in range(len(varExplained)):
    print(varExplained[ii].round(3))

#The first principal component explains 43.13% of the variance, the second explains 14.183% and so on. 

#Making a scree plot:
no_of_stmts = 10 
x = np.linspace(1,no_of_stmts,no_of_stmts) 
plt.bar(x, eigVals, color='gray')
plt.plot([0,no_of_stmts],[1,1],color='orange') # Orange Kaiser criterion line
plt.xlabel('Principal component') 
plt.ylabel('Eigenvalue')
plt.show()

# 3) Number of factors that account for 90% of the variance (Eigenvalues that 
# add up to 90% of the Eigensum) 
threshold = 90
eigSum = np.cumsum(varExplained)
print('Number of factors to account for at least 90% variance:', np.count_nonzero(eigSum < threshold) + 1)

#8 factors account for 90% of the variance in total


#Interpreting the factors 
whichPrincipalComponent = 0 # Select and look at one factor at a time 
plt.bar(x,loadings[whichPrincipalComponent,:]*-1) # note: eigVecs multiplied by -1 because the direction is arbitrary
plt.xlabel('Statement on Self Image') 
plt.ylabel('Loading')
plt.show() # Show bar plot


av_row = y_art_ratings_8.mean(axis=1) #We are taking the average ratings of each person
comp1=rotatedData[:,0] #These are the values of the first principle component 

x = comp1 #This is our independent variable - 1st component of the self image ratings
y = av_row #This is our dependent variable - average ratings of each person 


#Now, performing the regression

#Creating a test set and a train set so as to cross validate model and avoid overfitting
xTrain, xTest , yTrain, yTest = train_test_split(x, y, test_size=0.5, random_state=10399674) 

#Reshaping the dependent variable arrays 
xTrain=xTrain.reshape(len(xTrain),1) 
xTest=xTest.reshape(len(xTest),1)

#Performing linear regression:
    
#Creating model using training set
regr = LinearRegression().fit(xTrain,yTrain) 
betas1 = regr.coef_ 
yInt1 = regr.intercept_

# Cross-validation. Using the betas from the first (training) dataset, but
#    measuring the error with the second (test) dataset
yHat2 = betas1[0]*xTest[:,0] + yInt1 #Determining how good model is which has been trained by comparing with the yTest values
rmse = np.sqrt(np.mean((yHat2 - yTest)**2))

print(rmse) 
#The RMSE is 0.6558949422012696  

#Comparing our predicted values with the actual values visually
plt.scatter(yHat2,yTest)
plt.xlabel('Predicted Mean Art Preference Ratings')
plt.ylabel('Actual Mean Art Preference Ratings') 
plt.show() 



#%% QUESTION 9 
# Consider the first 3 principal components of the “dark personality” traits – use these as inputs
# to a regression model to predict art preference ratings. 
# Which of these components significantly predict art preference ratings? Comment on the likely identity of these factors. 

random.seed(10399674) 

# Data Cleaning 
#Cleaning data 

#Cleaning data 
y_art_ratings_9 = the_data[:,0:91]
y_art_ratings_9 = pd.DataFrame(y_art_ratings_9)

dark_ratings = the_data[:,182:194]
dark_ratings = pd.DataFrame(dark_ratings)

cum_ratings_9 = pd.concat([y_art_ratings_9,dark_ratings], axis=1) #Concatenating dataframes to go ahead with cumulative cleaning
cum_ratings_9 = cum_ratings_9.dropna()

y_art_ratings_9 = cum_ratings_9.iloc[:,:91]
dark_ratings = cum_ratings_9.iloc[:,91:]

df4=dark_ratings.to_numpy() #Converting back to numpy array 

#We need to perform dimensionality reduction through PCA
#Compute and visualize the correlation matrix
corrMatrix2 = np.corrcoef(df4,rowvar=False) #Compute the correlation matrix

#Variables of dark personality traits are not highly correlated. 

#We need to perform dimensionality reduction through PCA
#Compute and visualize the correlation matrix
corrMatrix2 = np.corrcoef(df4,rowvar=False) #Compute the correlation matrix

#Variables of dark personality traits are not highly correlated. 
# Plot the data:
plt.imshow(corrMatrix2) 
plt.xlabel('Self Image Statement')
plt.ylabel('Self Image Statement')
plt.colorbar()
plt.show()

# 1. Z-score the data:
zscoredData_9 = stats.zscore(df4)

# 2. Initialize PCA object and fit to our data:
pca_9 = PCA().fit(zscoredData_9)

# 3a. Eigenvalues: Single vector of eigenvalues in decreasing order of magnitude
eigVals_9 = pca_9.explained_variance_

# 3b. "Loadings" (eigenvectors): Weights per factor in terms of the original data. 
loadings_9 = pca_9.components_

# 3c. Rotated Data: 
rotatedData_9 = pca_9.fit_transform(zscoredData_9)

# 4. For the purposes of this, you can think of eigenvalues in terms of 
# variance explained:
varExplained_9 = eigVals_9/sum(eigVals_9)*100

#The first principal component explains 29.86% of the variance, the second explains 13.90%, the third explains 9.23% and so on. 

#Making a scree plot:
num_statements = 12
x = np.linspace(1,num_statements,num_statements)
plt.bar(x, eigVals_9, color='gray')
plt.plot([0,num_statements],[1,1],color='orange') # Orange Kaiser criterion line
plt.xlabel('Principal component')
plt.ylabel('Eigenvalue')
plt.show() 

# 3) Number of factors that account for 90% of the variance (Eigenvalues that 
# add up to 90% of the Eigensum. To account for at least 90% of the variability 
# in this data, we need 3 factors.
threshold = 90
eigSum_9 = np.cumsum(varExplained_9)
print('Number of factors to account for at least 90% variance:', np.count_nonzero(eigSum_9 < threshold) + 1)

#10 factors account for 90% of the variance in total 

#Interpreting the factors 
whichPrincipalComponent = 0 # Select and look at one factor at a time 
plt.bar(x,loadings_9[whichPrincipalComponent,:]*-1) # note: eigVecs multiplied by -1 because the direction is arbitrary
plt.xlabel('Dark Peronality Statement')
plt.ylabel('Loading')
plt.show() # Show bar plot


av_row = y_art_ratings_9.mean(axis=1) #We are taking the average ratings of each person
#Array of each person's average art ratings

comp1=rotatedData_9[:,0:3] #These are the values of the first 3 principle components of dark personality traits 

x=comp1 #This is our independent variable - first 3 components of the dark personality traita
y=av_row #This is our dependent variable - average ratings of each person
av_array = av_row.to_numpy() 

#Creating a test set and a train set so as to cross validate model and avoid overfitting
xTrain, xTest , yTrain, yTest = train_test_split(x, y, test_size=0.6, random_state=10399674) 

#Reshaping the dependent variable arrays
xTrain=xTrain.reshape(len(xTrain),3) 
xTest=xTest.reshape(len(xTest),3)

#Performing linear regression:
    
#Creating model using training set
regr = LinearRegression().fit(xTrain,yTrain) 
betas9 = regr.coef_ 
yInt1 = regr.intercept_

# Cross-validation. Using the betas from the first (training) dataset, but
#    measuring the error with the second (test) dataset
yHat2 = betas9[0]*xTest[:,0] + betas9[1]*xTest[:,1] + betas9[2]*xTest[:,2] + yInt1 #Determining how good model is which has been trained by comparing with the yTest values
rmse9 = np.sqrt(np.mean((yHat2 - yTest)**2))

print(rmse9) 
#The RMSE 0.6760, which implies that the first three components of Dark Personality Traits do a worse job than Self Image Ratings' first component to predict art ratings. 

#Plotting predicted values against actual values
plt.scatter(yHat2,yTest)
plt.xlabel('Predicted Mean Art Preference Ratings')
plt.ylabel('Actual Mean Art Preference Ratings')
plt.show() 

#We want to perform the significance testing of our regression model. Hence the statsmodel package is imported, which can be used to get a summary of the model. 
#defining dependent variable
y = yTrain

#defining independent variables
x = xTrain

#Using yTrain and XTrain since our model is based on the training data. 
#adding constant to independent variables
x = sm.add_constant(x)

#fitting linear regression model
model = sm.OLS(y, x).fit()

#view model summary
print(model.summary())


#%% QUESTION 10 
#First, I created a random variable which takes the value of 1 if political orientation is progressive or liberal.
#This random variable takes the value 0 otherwise. 

#Now I will have to replace values '1' (progressive) and '2' (liberal) with 1 and other values with 0 in column 218. 

random.seed(10399674)

print ()
#Creating a copy of the original data before making this change. 
politic_align=the_data.copy()
politic_align= pd.DataFrame(politic_align) #Converting to dataframe

#name of column
politic_align_cName= politic_align.columns[217] #Assigning name to column

#Allocating values according to our random variable rule. Left - 1 ; Non-Left - 0. 
politic_align.loc[politic_align[politic_align_cName] == 1, politic_align_cName] = 1
politic_align.loc[politic_align[politic_align_cName] == 2, politic_align_cName] = 1
politic_align.loc[politic_align[politic_align_cName] == 3, politic_align_cName] = 0
politic_align.loc[politic_align[politic_align_cName] == 4, politic_align_cName] = 0
politic_align.loc[politic_align[politic_align_cName] == 5, politic_align_cName] = 0
politic_align.loc[politic_align[politic_align_cName] == 6, politic_align_cName] = 0

politic_align=politic_align.dropna() #Cleaning data by removing nan values

#Creating predictor and predicted value datasets for random forest classification. We are not using Logistic Regression as our predictors might be correlated. 
X_10= politic_align
XcName= X_10.columns[217]

X_10 = X_10.drop(XcName, axis=1) #Our predictors are all the variables, except the political orientation column. 
Y_classification=politic_align.iloc[:,217]

#Creating a test-train split to avoid overfitting and proceed with cross-validation ahead.
xTrain, xTest , yTrain, yTest = train_test_split(X_10, Y_classification, test_size=0.5, random_state= 10399674) 

#Random Forest Classification:
numTrees = 100 # need more than 20 for CLT reasons
clf = RandomForestClassifier(n_estimators=numTrees).fit(xTrain,yTrain) #bagging numTrees trees, training our model using train set

# Use model to make predictions on test set:
predictions = clf.predict(xTest) 

# Assess model accuracy:
modelAccuracy = accuracy_score(yTest,predictions) #Comparing actual orientation with predicted orientation
print('Random forest model accuracy:',modelAccuracy)

#The model accuracy is 0.6521739130434783 













