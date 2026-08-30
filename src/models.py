"""
Machine Learning and Deep Learning Model Architectures for Alzheimer's Detection.
"""

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


class ConvBlock1D(nn.Module):
    """
    1D Convolutional block with Batch Normalization, ReLU activation, and Max Pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, padding=3, pool_size=2):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


class ECG_CNN_BiLSTM(nn.Module):
    """
    Deep Neural Network combining 1D-CNN for localized waveform representation
    and Bidirectional LSTM for long-range temporal beat-to-beat sequence learning.
    """
    def __init__(self, in_channels=1, num_classes=2, lstm_hidden_dim=64, lstm_layers=2, dropout_rate=0.3):
        super().__init__()
        
        # 1D Convolutional Backbone
        self.conv1 = ConvBlock1D(in_channels, 32, kernel_size=7, padding=3, pool_size=2)
        self.conv2 = ConvBlock1D(32, 64, kernel_size=5, padding=2, pool_size=2)
        self.conv3 = ConvBlock1D(64, 128, kernel_size=3, padding=1, pool_size=2)

        # Bidirectional LSTM Layer
        # Transpose conv output from (B, C, L) to (B, L, C) for LSTM
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_layers > 1 else 0.0,
        )

        # Classification Head
        lstm_out_dim = lstm_hidden_dim * 2  # Bidirectional doubles output dimension
        self.fc1 = nn.Linear(lstm_out_dim, 64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.4)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (Batch, Channels, Sequence_Length)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        # Permute to (Batch, Seq_Len, Channels) for LSTM
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)

        # Global Average Pooling over temporal dimension
        pooled = torch.mean(lstm_out, dim=1)

        # Dense classification
        out = self.fc1(pooled)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.classifier(out)

        return logits


def get_ml_models(random_state=42):
    """
    Initialize and return a dictionary of standard supervised ML classifiers.
    
    Parameters:
        random_state (int): Random state for reproducibility.
        
    Returns:
        dict: Mapping of model names to Scikit-Learn estimator instances.
    """
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=4,
            random_state=random_state,
        ),
        "SVM (RBF Kernel)": SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=5,
            random_state=random_state,
        ),
    }
    return models
