import pandas
import matplotlib.pyplot
import category_encoders
import sklearn

#Loading our data
data = pandas.read_csv("Salary Data.csv")


#Data Exploration
"""
print(data.head())
print(data.info())
print(data.describe())
"""
#print(data.isnull().sum())
#print(data.duplicated().sum())

#Clean our data
data = data.drop_duplicates()
data = data.dropna()

#review data
#print(data.isna().sum())
#print(data.duplicated().sum())

#Data Visulization
"""
matplotlib.pyplot.scatter(data['Years of Experience'], data['Salary'])
matplotlib.pyplot.xlabel('Years of Experience')
matplotlib.pyplot.ylabel('Salary')
matplotlib.pyplot.title('Salary vs Experience')
matplotlib.pyplot.show()"""

#Data preprocessing
#Categorical data to be categorised
#see the categories
#print(data["Job Title"].unique())
#Drop irrelevant columns
data = data.drop("Gender", axis=1)
data = data.drop("Age", axis=1)
encoder = category_encoders.BinaryEncoder(cols=["Job Title"])
data = encoder.fit_transform(data)

#levels lowest:degree, netx:masters, highest:phd
#print(data["Education Level"].unique())
sklearn.preprocessing.OrdinalEncoder(categories=[["Bachelor's", "Master's", "PhD"]]).fit_transform(data[["Education Level"]])

print(data[:5])