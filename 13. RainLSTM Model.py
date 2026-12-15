import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
import matplotlib
import datetime
import joblib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_results(output_dir, filename, content):
    """Save results to a text file"""
    with open(os.path.join(output_dir, filename), 'a') as f:
        f.write(content + "\n")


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


def load_and_prepare_data(output_dir):
    # File paths
    train_precip_file = os.path.join(output_dir, "train_precip.h5")
    train_zwd_file = os.path.join(output_dir, "train_zwd.h5")
    train_temp_file = os.path.join(output_dir, "train_temp.h5")
    val_precip_file = os.path.join(output_dir, "val_precip.h5")
    val_zwd_file = os.path.join(output_dir, "val_zwd.h5")
    val_temp_file = os.path.join(output_dir, "val_temp.h5")

    # Load datasets
    def load_hdf(path, key='data'):
        with pd.HDFStore(path, mode='r') as store:
            return store[key]

    print("Loading data...")
    df_precip_train = load_hdf(train_precip_file)
    df_zwd_train = load_hdf(train_zwd_file)
    df_temp_train = load_hdf(train_temp_file)

    df_precip_val = load_hdf(val_precip_file)
    df_zwd_val = load_hdf(val_zwd_file)
    df_temp_val = load_hdf(val_temp_file)

    # Merge data
    def merge_data(precip_df, zwd_df, temp_df):
        merged = zwd_df.join(precip_df[['Threshold']], how='inner')
        merged = merged.join(temp_df[['temperature_c']], how='inner')
        return merged

    print("Merging data...")
    train_data = merge_data(df_precip_train, df_zwd_train, df_temp_train)
    val_data = merge_data(df_precip_val, df_zwd_val, df_temp_val)

    # Feature engineering
    def create_features(df):
        if all(col in df.columns for col in ['Max_ZWD', 'temperature_c']):
            df['ZWD_x_Temp'] = df['Max_ZWD'] * df['temperature_c']
        if all(col in df.columns for col in ['ZWD_Anomaly', 'temperature_c']):
            df['ZWD_Anomaly_x_Temp'] = df['ZWD_Anomaly'] * df['temperature_c']
        df['Is_Summer'] = df['Month'].isin([6, 7, 8]).astype(int)
        return df

    print("Creating features...")
    train_data = create_features(train_data)
    val_data = create_features(val_data)

    # Define features
    features = [
        'Max_ZWD', 'ZWD_Slope', 'Max_dZWD', 'ZWD_Anomaly',
        'temperature_c', 'height', 'lat', 'lon', 'Is_Summer',
        'Month', 'ZWD_x_Temp', 'ZWD_Anomaly_x_Temp', 'Hod_cyclic'
    ]
    features = [f for f in features if f in train_data.columns]

    # Extract features and targets
    X_train = train_data[features].values
    y_train = train_data['Threshold'].values
    X_val = val_data[features].values
    y_val = val_data['Threshold'].values

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Save the scaler for later use
    joblib.dump(scaler, os.path.join(output_dir, 'lstm_scaler.pkl'))

    return X_train, y_train, X_val, y_val, features


def train_model(output_dir, n_epochs=100, batch_size=256):
    # Set the number of threads for PyTorch
    torch.set_num_threads(40)

    # Load and prepare data
    X_train, y_train, X_val, y_val, features = load_and_prepare_data(output_dir)

    # Create results file
    results_file = "lstm_results.txt"
    if os.path.exists(os.path.join(output_dir, results_file)):
        os.remove(os.path.join(output_dir, results_file))

    save_results(output_dir, results_file, "=" * 50)
    save_results(output_dir, results_file, f"LSTM Model Training - {datetime.datetime.now()}")
    save_results(output_dir, results_file, f"Input features: {', '.join(features)}")
    save_results(output_dir, results_file, "=" * 50 + "\n")

    # Convert to PyTorch tensors
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val)
    )

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            num_workers=4, pin_memory=True)

    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = RainLSTM(input_size=len(features)).to(device)

    # Training setup
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5)

    # Training loop
    best_val_auprc = 0
    early_stopping_counter = 0
    patience = 10

    train_losses = []
    val_losses = []

    for epoch in range(n_epochs):
        model.train()
        train_loss = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_losses.append(train_loss / len(train_loader))

        # Validation
        model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                outputs = model(inputs).cpu().numpy()
                val_preds.extend(outputs)
                val_labels.extend(labels.cpu().numpy())
                outputs_tensor = torch.tensor(outputs, dtype=labels.dtype, device=labels.device)
                val_loss += criterion(outputs_tensor, labels).item()

        val_losses.append(val_loss / len(val_loader))
        val_auprc = average_precision_score(val_labels, val_preds)
        scheduler.step(val_auprc)

        # Save best model
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            torch.save(model.state_dict(), os.path.join(output_dir, 'best_lstm_model.pth'))
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1

        # Logging
        log_msg = (f"Epoch {epoch + 1}/{n_epochs}: "
                   f"Train Loss: {train_loss / len(train_loader):.4f}, "
                   f"Val Loss: {val_loss / len(val_loader):.4f}, "
                   f"Val AUPRC: {val_auprc:.4f}")
        print(log_msg)
        save_results(output_dir, results_file, log_msg)

        # Early stopping
        if early_stopping_counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            save_results(output_dir, results_file, f"Early stopping at epoch {epoch + 1}")
            break

    print("\nTraining completed successfully!")
    print(f"Best validation AUPRC: {best_val_auprc:.4f}")
    print(f"Model and resources saved to: {output_dir}")


if __name__ == "__main__":
    output_dir = "/scratch2/dsaini/dataset"
    train_model(output_dir, n_epochs=100, batch_size=256)