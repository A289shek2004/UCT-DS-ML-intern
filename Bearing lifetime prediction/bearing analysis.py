import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class BearingAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.features_df = None
        self.health_indicators = {}
        
    def load_bearing_data(self, file_path):
        """Load individual bearing vibration data file"""
        try:
            data = pd.read_csv(file_path, sep='\t', header=None)
            return data.values.flatten()
        except:
            # If tab-separated doesn't work, try other separators
            data = pd.read_csv(file_path, sep=' ', header=None)
            return data.values.flatten()
    
    def extract_time_domain_features(self, signal_data):
        """Extract time domain features from vibration signal"""
        features = {}
        
        # Basic statistical features
        features['mean'] = np.mean(signal_data)
        features['std'] = np.std(signal_data)
        features['rms'] = np.sqrt(np.mean(signal_data**2))
        features['peak_to_peak'] = np.max(signal_data) - np.min(signal_data)
        features['max'] = np.max(signal_data)
        features['min'] = np.min(signal_data)
        
        # Shape features
        features['skewness'] = skew(signal_data)
        features['kurtosis'] = kurtosis(signal_data)
        
        # Energy features
        features['variance'] = np.var(signal_data)
        features['energy'] = np.sum(signal_data**2)
        
        # Crest factor and other ratios
        features['crest_factor'] = np.max(np.abs(signal_data)) / features['rms']
        features['clearance_factor'] = np.max(np.abs(signal_data)) / (np.mean(np.sqrt(np.abs(signal_data)))**2)
        features['shape_factor'] = features['rms'] / np.mean(np.abs(signal_data))
        features['impulse_factor'] = np.max(np.abs(signal_data)) / np.mean(np.abs(signal_data))
        
        return features
    
    def extract_frequency_domain_features(self, signal_data, sampling_rate=20000):
        """Extract frequency domain features using FFT"""
        features = {}
        
        # Compute FFT
        fft_vals = np.fft.fft(signal_data)
        fft_mag = np.abs(fft_vals[:len(fft_vals)//2])
        freqs = np.fft.fftfreq(len(signal_data), 1/sampling_rate)[:len(fft_vals)//2]
        
        # Frequency domain features
        features['spectral_centroid'] = np.sum(freqs * fft_mag) / np.sum(fft_mag)
        features['spectral_spread'] = np.sqrt(np.sum(((freqs - features['spectral_centroid'])**2) * fft_mag) / np.sum(fft_mag))
        features['spectral_rolloff'] = freqs[np.where(np.cumsum(fft_mag) >= 0.85 * np.sum(fft_mag))[0][0]]
        features['spectral_flux'] = np.sum(np.diff(fft_mag)**2)
        
        # Peak frequency
        features['peak_frequency'] = freqs[np.argmax(fft_mag)]
        features['peak_magnitude'] = np.max(fft_mag)
        
        # Frequency band energies
        low_freq = (freqs <= 1000)
        mid_freq = (freqs > 1000) & (freqs <= 5000)
        high_freq = (freqs > 5000)
        
        features['low_freq_energy'] = np.sum(fft_mag[low_freq]**2)
        features['mid_freq_energy'] = np.sum(fft_mag[mid_freq]**2)
        features['high_freq_energy'] = np.sum(fft_mag[high_freq]**2)
        
        # Total power
        total_power = np.sum(fft_mag**2)
        features['low_freq_ratio'] = features['low_freq_energy'] / total_power
        features['mid_freq_ratio'] = features['mid_freq_energy'] / total_power
        features['high_freq_ratio'] = features['high_freq_energy'] / total_power
        
        return features
    
    def create_health_indicator(self, features_df, method='rms_trend'):
        """Create health indicator for degradation monitoring"""
        if method == 'rms_trend':
            # Simple RMS-based health indicator
            rms_values = features_df['rms'].values
            # Normalize to 0-1 scale
            hi = (rms_values - np.min(rms_values)) / (np.max(rms_values) - np.min(rms_values))
            return hi
        
        elif method == 'pca_based':
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            
            # Select key features for PCA
            feature_cols = ['rms', 'std', 'kurtosis', 'skewness', 'peak_frequency', 'spectral_centroid']
            feature_data = features_df[feature_cols].fillna(0)
            
            # Standardize features
            scaler = StandardScaler()
            scaled_features = scaler.fit_transform(feature_data)
            
            # Apply PCA
            pca = PCA(n_components=1)
            hi = pca.fit_transform(scaled_features).flatten()
            
            # Normalize to 0-1 scale
            hi = (hi - np.min(hi)) / (np.max(hi) - np.min(hi))
            return hi
        
    def calculate_rul(self, health_indicator, failure_threshold=0.8):
        """Calculate Remaining Useful Life based on health indicator"""
        rul = []
        for i, hi_val in enumerate(health_indicator):
            if hi_val >= failure_threshold:
                remaining = 0
            else:
                # Find when threshold will be crossed (simple linear extrapolation)
                if i > 10:  # Need some history for trend estimation
                    recent_trend = np.polyfit(range(max(0, i-10), i+1), 
                                            health_indicator[max(0, i-10):i+1], 1)
                    if recent_trend[0] > 0:  # Positive trend (degrading)
                        remaining = max(0, (failure_threshold - hi_val) / recent_trend[0])
                    else:
                        remaining = len(health_indicator) - i  # Conservative estimate
                else:
                    remaining = len(health_indicator) - i
            
            rul.append(remaining)
        
        return np.array(rul)

# Example usage for data analysis
def analyze_bearing_dataset(data_folder_path):
    """Complete analysis pipeline for bearing dataset"""
    import os
    from datetime import datetime
    
    analyzer = BearingAnalyzer(data_folder_path)
    all_features = []
    
    # Get all data files
    files = [f for f in os.listdir(data_folder_path) if f.endswith('.txt')]
    files.sort()  # Ensure chronological order
    
    print(f"Processing {len(files)} files...")
    
    for i, filename in enumerate(files):
        try:
            # Extract timestamp from filename (assuming format like '2003.10.22.12.06.24')
            timestamp_str = filename.replace('.txt', '')
            timestamp = datetime.strptime(timestamp_str, '%Y.%m.%d.%H.%M.%S')
            
            # Load vibration data
            file_path = os.path.join(data_folder_path, filename)
            signal_data = analyzer.load_bearing_data(file_path)
            
            # Extract features
            time_features = analyzer.extract_time_domain_features(signal_data)
            freq_features = analyzer.extract_frequency_domain_features(signal_data)
            
            # Combine all features
            all_features_dict = {
                'timestamp': timestamp,
                'file_index': i,
                **time_features,
                **freq_features
            }
            all_features.append(all_features_dict)
            
            if i % 100 == 0:
                print(f"Processed {i+1}/{len(files)} files")
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue
    
    # Create DataFrame
    features_df = pd.DataFrame(all_features)
    features_df = features_df.sort_values('timestamp').reset_index(drop=True)
    
    # Create health indicators
    health_indicator = analyzer.create_health_indicator(features_df, method='rms_trend')
    features_df['health_indicator'] = health_indicator
    
    # Calculate RUL
    rul = analyzer.calculate_rul(health_indicator)
    features_df['rul'] = rul
    
    return features_df

# Visualization functions
def plot_degradation_trends(features_df):
    """Plot key degradation trends"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Bearing Degradation Trends', fontsize=16)
    
    # RMS trend
    axes[0,0].plot(features_df.index, features_df['rms'])
    axes[0,0].set_title('RMS Trend')
    axes[0,0].set_xlabel('Time Index')
    axes[0,0].set_ylabel('RMS Value')
    
    # Kurtosis trend
    axes[0,1].plot(features_df.index, features_df['kurtosis'], color='orange')
    axes[0,1].set_title('Kurtosis Trend')
    axes[0,1].set_xlabel('Time Index')
    axes[0,1].set_ylabel('Kurtosis')
    
    # Health Indicator
    axes[1,0].plot(features_df.index, features_df['health_indicator'], color='red')
    axes[1,0].set_title('Health Indicator')
    axes[1,0].set_xlabel('Time Index')
    axes[1,0].set_ylabel('Health Index (0-1)')
    
    # RUL
    axes[1,1].plot(features_df.index, features_df['rul'], color='green')
    axes[1,1].set_title('Remaining Useful Life')
    axes[1,1].set_xlabel('Time Index')
    axes[1,1].set_ylabel('RUL (time units)')
    
    plt.tight_layout()
    plt.show()

# Machine Learning Pipeline
class BearingRULPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def prepare_features(self, features_df, target_col='rul'):
        """Prepare features for ML training"""
        # Select relevant features (exclude timestamp and target)
        exclude_cols = ['timestamp', 'file_index', target_col, 'health_indicator']
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        X = features_df[feature_cols].fillna(0)
        y = features_df[target_col]
        
        self.feature_columns = feature_cols
        return X, y
    
    def train_model(self, X, y, model_type='random_forest'):
        """Train RUL prediction model"""
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        mse_scores = []
        
        for train_idx, test_idx in tscv.split(X_scaled):
            X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            self.model.fit(X_train, y_train)
            y_pred = self.model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            mse_scores.append(mse)
        
        print(f"Cross-validation RMSE: {np.sqrt(np.mean(mse_scores)):.2f} ± {np.sqrt(np.std(mse_scores)):.2f}")
        
        # Train final model on all data
        self.model.fit(X_scaled, y)
        
    def predict_rul(self, X):
        """Predict RUL for new data"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

# Example usage:
if __name__ == "__main__":
    # This would be run with actual data
    print("Bearing Lifetime Prediction Analysis Framework")
    print("=" * 50)
    print("Key Features:")
    print("- Time and frequency domain feature extraction")
    print("- Health indicator creation")
    print("- RUL prediction using machine learning")
    print("- Comprehensive visualization tools")
    print("- Cross-validation for time series data")
    
    # Uncomment when you have actual data:
    # data_path = "path/to/bearing/data"
    # features_df = analyze_bearing_dataset(data_path)
    # plot_degradation_trends(features_df)
    
    # predictor = BearingRULPredictor()
    # X, y = predictor.prepare_features(features_df)
    # predictor.train_model(X, y)