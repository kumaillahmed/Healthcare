import pandas as pd
import numpy as np
from sklearn import preprocessing, feature_selection

le = preprocessing.LabelEncoder()
sc = preprocessing.MinMaxScaler()
le0 = preprocessing.LabelEncoder()

df_train =  pd.read_csv('./data/train.csv')

train_y = df_train[['UTILIZATION', 'TOT_MED_EXP']]

train_y['UTILIZATION'] = le0.fit_transform(train_y['UTILIZATION'])

train_x = df_train.drop(columns=['UTILIZATION','TOT_MED_EXP'])

train_x['RACE'] = le.fit_transform(train_x['RACE'])

train_x = train_x.to_numpy()

# train_x = sc.fit_transform(train_x)

test_x = pd.read_csv('./data/test_public.csv')

test_x['RACE'] = le.transform(test_x['RACE'])

test_x = test_x.to_numpy()

# test_x = sc.transform(test_x)


# pf = preprocessing.PolynomialFeatures(2)

# train_x = pf.fit_transform(train_x)
# test_x = pf.transform(test_x)

# fs = feature_selection.SelectKBest(feature_selection.f_regression, k=100)

# train_x = fs.fit_transform(train_x, train_y['TOT_MED_EXP'])
# test_x = fs.transform(test_x)

np.save('./data/train_x.npy', train_x)
np.save('./data/train_y.npy', train_y)
np.save('./data/test_x.npy', test_x)
