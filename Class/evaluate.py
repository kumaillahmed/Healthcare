from sklearn.metrics import classification_report
import torch
import numpy as np

def evaluate_model(model_path, test_x_path, test_y_path):
    # Load the model
    model = MLPClass(input_dims=108)
    model.load_state_dict(torch.load(model_path)['model_state_dict'])
    model.eval()

    # Load the test data
    X_test = np.load(test_x_path)
    y_test = np.load(test_y_path)[:, 0]

    X_test = torch.tensor(X_test, dtype=torch.float32)

    # Make predictions
    with torch.no_grad():
        y_pred = model(X_test).argmax(dim=1).numpy()

    # Print classification report
    print(classification_report(y_test, y_pred))

# Example usage
evaluate_model('./model_weights/net.pth', './data/test_x.npy', './data/test_y.npy')
