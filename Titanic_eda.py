import pandas as pd 
import matplotlib.pyplot as plt


df =pd.read_csv("train.csv")

df["Age"]= df["Age"].fillna(df["Age"].median())
df= df.drop("Cabin", axis=1)
df["Embarked"]= df["Embarked"].fillna(df["Embarked"].mode()[0])
print(df.isnull().sum())

df["Survived"].value_counts().plot(kind="bar")
plt.title("Survived vs Dead")
plt.xlabel("0=Dead,1=Survived" )

plt.ylabel("Count")
plt.show()


df.groupby("Sex")["Survived"].mean().plot(kind="bar")
plt.title("Sex survival rate ")
plt.ylabel("Surivel rate")
plt.show()

plt.hist(df["Age"],bins=10)
plt.title("Age distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

df.groupby("Pclass")["Survived"].sum().plot(kind="bar")
plt.title("Classvise servival ")
plt.xlabel("Class")
plt.ylabel("Survived  ")
plt.show()