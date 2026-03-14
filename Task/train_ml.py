from sklearn.model_selection import train_test_split
import numpy as np
from sklearn import linear_model, ensemble, neural_network

full_x = np.load('./data/train_x_lowdim.npy')
full_y = np.load('./data/train_y.npy')[:, 1]

train_x, val_x, train_y, val_y = train_test_split(full_x, full_y, test_size=0.1, random_state=42)

reg = ensemble.BaggingRegressor(estimator=ensemble.RandomForestRegressor(), n_estimators=100).fit(train_x, train_y)

import sklearn.metrics as skm
import numpy as np

datasets = {
    "training data": [train_x, train_y],
    "validation data": [val_x, val_y]
}

for split_name, dataset in datasets.items():
    print(f'Split: {split_name}\n')

    X_i, y_i = dataset
    y_pred = reg.predict(X_i)

    rmse = np.sqrt(skm.mean_squared_error(y_i, y_pred))
    print(f"\tRMSE: {rmse:.2f}")

    mae = skm.mean_absolute_error(y_i, y_pred)
    print(f"\tMAE: {mae:.2f}")

    # These might also be helpful to look at. Think about why!
    print("\tsqrt(median((y-pred)**2)):",np.sqrt(np.median((y_i-y_pred)**2)))
    print("\tmedian(abs(y-pred)):",np.median(abs(y_i-y_pred)))

    print('\n\n')