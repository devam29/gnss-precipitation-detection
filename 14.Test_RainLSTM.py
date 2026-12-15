import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report, confusion_matrix, roc_curve)
import joblib
import seaborn as sns
import matplotlib.pyplot as plt


class RainLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super(RainLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)

        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Reshape input for LSTM (batch_size, seq_len=1, input_size)
        x = x.unsqueeze(1)

        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # LSTM forward pass
        lstm_out, _ = self.lstm(x, (h0, c0))

        # Attention mechanism
        attention_weights = self.attention(lstm_out)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)

        # Classifier
        output = self.classifier(context_vector)
        return output.squeeze()


def load_resources(model_dir):
    """Load model, scaler and identify required features"""
    # Load scaler
    scaler = joblib.load(os.path.join(model_dir, 'lstm_scaler.pkl'))

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Determine input size from scaler
    input_size = scaler.n_features_in_
    model = RainLSTM(input_size=input_size).to(device)
    model.load_state_dict(torch.load(os.path.join(model_dir, 'best_lstm_model.pth')))
    model.eval()

    # Get feature names from training results
    features = []
    results_file = os.path.join(model_dir, 'lstm_results.txt')
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            for line in f:
                if line.startswith('Input features:'):
                    features = line.split(': ')[1].strip().split(', ')
                    break

    return model, scaler, features, device


def prepare_test_data(test_dir, features):
    """Load and prepare test data"""
    # Load test files
    test_files = {
        'precip': os.path.join(test_dir, "test_precip.h5"),
        'zwd': os.path.join(test_dir, "test_zwd.h5"),
        'temp': os.path.join(test_dir, "test_temp.h5")
    }

    # Load datasets
    def load_hdf(path):
        with pd.HDFStore(path, mode='r') as store:
            return store['data']

    print("Loading test data...")
    df_precip = load_hdf(test_files['precip'])
    df_zwd = load_hdf(test_files['zwd'])
    df_temp = load_hdf(test_files['temp'])

    # Merge data
    test_data = df_zwd.join(df_precip[['Threshold']], how='inner')
    test_data = test_data.join(df_temp[['temperature_c']], how='inner')

    # Feature engineering (must match training)
    def create_features(df):
        if all(col in df.columns for col in ['Max_ZWD', 'temperature_c']):
            df['ZWD_x_Temp'] = df['Max_ZWD'] * df['temperature_c']
        if all(col in df.columns for col in ['ZWD_Anomaly', 'temperature_c']):
            df['ZWD_Anomaly_x_Temp'] = df['ZWD_Anomaly'] * df['temperature_c']
        if 'Month' in df.columns:
            df['Is_Summer'] = df['Month'].isin([6, 7, 8]).astype(int)
        return df

    test_data = create_features(test_data)

    # Filter available features
    available_features = [f for f in features if f in test_data.columns]
    X_test = test_data[available_features].values
    y_test = test_data['Threshold'].values

    return X_test, y_test, test_data.index, test_data[
        'Station_Name'].values if 'Station_Name' in test_data.columns else None


def generate_predictions(model, device, X_test, batch_size=256):
    """Generate predictions using the trained model"""
    dataset = TensorDataset(torch.FloatTensor(X_test))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    test_preds = []
    with torch.no_grad():
        for inputs in loader:
            inputs = inputs[0].to(device)
            outputs = model(inputs).squeeze().cpu().numpy()
            test_preds.extend(outputs)

    return np.array(test_preds)


def evaluate_results(y_true, y_pred, output_dir):
    """Calculate and save evaluation metrics"""
    # Calculate metrics
    roc_auc = roc_auc_score(y_true, y_pred)
    auprc = average_precision_score(y_true, y_pred)

    # Find optimal threshold
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    y_pred_binary = (y_pred >= optimal_threshold).astype(int)

    # Generate reports
    report = classification_report(y_true, y_pred_binary)
    conf_matrix = confusion_matrix(y_true, y_pred_binary)

    # Save results
    results = [
        f"Test Set Performance:",
        f"Optimal Threshold: {optimal_threshold:.4f}",
        f"AUPRC: {auprc:.4f}",
        f"ROC AUC: {roc_auc:.4f}",
        "\nClassification Report:",
        report,
        "\nConfusion Matrix:",
        str(conf_matrix)
    ]

    with open(os.path.join(output_dir, 'test_results_lstm.txt'), 'w') as f:
        f.write("\n".join(results))

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(output_dir, 'test_confusion_matrix_lstm.png'))
    plt.close()

    return optimal_threshold


def save_predictions(output_dir, indices, station_names, y_true, y_pred, y_pred_binary):
    """Save predictions to CSV"""
    predictions_df = pd.DataFrame({
        'Epoch_Time': indices,
        'true_label': y_true,
        'predicted_prob': y_pred,
        'predicted_binary': y_pred_binary
    })

    if station_names is not None:
        predictions_df['Station_Name'] = station_names

    predictions_df.to_csv(os.path.join(output_dir, 'test_predictions_lstm.csv'), index=False)


if __name__ == "__main__":
    # CONFIGURATION - UPDATE THESE PATHS
    MODEL_DIR = "/scratch2/dsaini/dataset"  # Directory with trained model
    TEST_DATA_DIR = "/scratch2/dsaini/dataset"  # Directory with test data
    OUTPUT_DIR = "/scratch2/dsaini/results"  # Where to save predictions

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("1. Loading trained model and resources...")
    model, scaler, features, device = load_resources(MODEL_DIR)

    print("2. Preparing test data...")
    X_test, y_test, test_indices, station_names = prepare_test_data(TEST_DATA_DIR, features)

    # Scale features
    X_test = scaler.transform(X_test)

    print("3. Generating predictions...")
    test_preds = generate_predictions(model, device, X_test)

    print("4. Evaluating results...")
    optimal_threshold = evaluate_results(y_test, test_preds, OUTPUT_DIR)

    print("5. Saving predictions...")
    test_preds_binary = (test_preds >= optimal_threshold).astype(int)
    save_predictions(OUTPUT_DIR, test_indices, station_names, y_test, test_preds, test_preds_binary)

    print("\nPrediction completed successfully!")
    print(f"Results saved to: {OUTPUT_DIR}")