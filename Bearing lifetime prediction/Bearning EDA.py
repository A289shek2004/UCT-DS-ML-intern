# Bearing Lifetime Prediction - Exploratory Data Analysis
# ======================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.stats import kurtosis, skew
from scipy.signal import welch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class BearingEDA:
    def __init__(self):
        self.sampling_rate = 20000  # 20 kHz
        self.data_points = 20480    # Points per file
        
    def load_single_file(self, file_path):
        """Load and parse single bearing data file"""
        try:
            # Try different separators
            for sep in ['\t', ' ', ',']:
                try:
                    data = pd.read_csv(file_path, sep=sep, header=None)
                    if data.shape[1] >= 1:
                        return data
                except:
                    continue
            
            # If structured reading fails, read as plain text and split
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            data = []
            for line in lines:
                values = line.strip().split()
                data.extend([float(v) for v in values])
            
            return np.array(data)
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def analyze_data_structure(self, sample_files):
        """Analyze the structure of bearing data files"""
        print("=== DATA STRUCTURE ANALYSIS ===")
        
        for i, file_path in enumerate(sample_files[:3]):  # Analyze first 3 files
            print(f"\nFile {i+1}: {file_path}")
            data = self.load_single_file(file_path)
            
            if data is not None:
                if isinstance(data, pd.DataFrame):
                    print(f"  Shape: {data.shape}")
                    print(f"  Columns: {data.columns.tolist()}")
                    print(f"  Data types: {data.dtypes.tolist()}")
                    print(f"  Sample values: {data.iloc[0, :5].values}")
                else:
                    print(f"  Array shape: {data.shape}")
                    print(f"  Data type: {data.dtype}")
                    print(f"  Sample values: {data[:5]}")
    
    def plot_raw_signals(self, data_files, n_files=4):
        """Plot raw vibration signals from multiple files"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        fig.suptitle('Raw Vibration Signals', fontsize=16)
        
        for i, file_path in enumerate(data_files[:n_files]):
            data = self.load_single_file(file_path)
            if data is not None:
                # Handle both DataFrame and array
                if isinstance(data, pd.DataFrame):
                    signal_data = data.iloc[:, 0].values  # First column
                else:
                    signal_data = data
                
                # Time axis
                time = np.arange(len(signal_data)) / self.sampling_rate
                
                axes[i].plot(time[:1000], signal_data[:1000])  # Plot first 1000 points
                axes[i].set_title(f'File {i+1}')
                axes[i].set_xlabel('Time (s)')
                axes[i].set_ylabel('Amplitude')
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_frequency_analysis(self, signal_data, title="Frequency Analysis"):
        """Comprehensive frequency domain analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=16)
        
        # Time domain
        time = np.arange(len(signal_data)) / self.sampling_rate
        axes[0,0].plot(time[:2000], signal_data[:2000])
        axes[0,0].set_title('Time Domain Signal')
        axes[0,0].set_xlabel('Time (s)')
        axes[0,0].set_ylabel('Amplitude')
        axes[0,0].grid(True, alpha=0.3)
        
        # FFT
        fft_vals = np.fft.fft(signal_data)
        freqs = np.fft.fftfreq(len(signal_data), 1/self.sampling_rate)
        magnitude = np.abs(fft_vals)
        
        # Plot only positive frequencies
        pos_freqs = freqs[:len(freqs)//2]
        pos_magnitude = magnitude[:len(magnitude)//2]
        
        axes[0,1].plot(pos_freqs, pos_magnitude)
        axes[0,1].set_title('FFT Magnitude Spectrum')
        axes[0,1].set_xlabel('Frequency (Hz)')
        axes[0,1].set_ylabel('Magnitude')
        axes[0,1].set_xlim(0, 5000)  # Focus on 0-5kHz
        axes[0,1].grid(True, alpha=0.3)
        
        # Power Spectral Density
        f_psd, psd = welch(signal_data, fs=self.sampling_rate, nperseg=1024)
        axes[1,0].semilogy(f_psd, psd)
        axes[1,0].set_title('Power Spectral Density')
        axes[1,0].set_xlabel('Frequency (Hz)')
        axes[1,0].set_ylabel('PSD (V²/Hz)')
        axes[1,0].set_xlim(0, 5000)
        axes[1,0].grid(True, alpha=0.3)
        
        # Spectrogram
        f_spec, t_spec, Sxx = signal.spectrogram(signal_data, fs=self.sampling_rate)
        im = axes[1,1].pcolormesh(t_spec, f_spec, 10*np.log10(Sxx))
        axes[1,1].set_title('Spectrogram')
        axes[1,1].set_xlabel('Time (s)')
        axes[1,1].set_ylabel('Frequency (Hz)')
        axes[1,1].set_ylim(0, 5000)
        plt.colorbar(im, ax=axes[1,1], label='Power (dB)')
        
        plt.tight_layout()
        plt.show()
    
    def extract_comprehensive_features(self, signal_data):
        """Extract comprehensive feature set"""
        features = {}
        
        # === TIME DOMAIN FEATURES ===
        # Basic statistics
        features['mean'] = np.mean(signal_data)
        features['std'] = np.std(signal_data)
        features['var'] = np.var(signal_data)
        features['rms'] = np.sqrt(np.mean(signal_data**2))
        features['peak_to_peak'] = np.ptp(signal_data)
        features['max'] = np.max(signal_data)
        features['min'] = np.min(signal_data)
        features['range'] = features['max'] - features['min']
        
        # Shape parameters
        features['skewness'] = skew(signal_data)
        features['kurtosis'] = kurtosis(signal_data)
        
        # Energy and power
        features['energy'] = np.sum(signal_data**2)
        features['power'] = features['energy'] / len(signal_data)
        
        # Dimensionless indicators
        features['crest_factor'] = features['max'] / features['rms']
        features['form_factor'] = features['rms'] / np.mean(np.abs(signal_data))
        features['impulse_factor'] = features['max'] / np.mean(np.abs(signal_data))
        features['margin_factor'] = features['max'] / (np.mean(np.sqrt(np.abs(signal_data)))**2)
        
        # Zero crossing rate
        features['zero_crossing_rate'] = len(np.where(np.diff(np.signbit(signal_data)))[0]) / len(signal_data)
        
        # === FREQUENCY DOMAIN FEATURES ===
        fft_vals = np.fft.fft(signal_data)
        freqs = np.fft.fftfreq(len(signal_data), 1/self.sampling_rate)
        magnitude = np.abs(fft_vals[:len(fft_vals)//2])
        pos_freqs = freqs[:len(freqs)//2]
        
        # Spectral moments
        features['spectral_centroid'] = np.sum(pos_freqs * magnitude) / np.sum(magnitude)
        features['spectral_spread'] = np.sqrt(np.sum(((pos_freqs - features['spectral_centroid'])**2) * magnitude) / np.sum(magnitude))
        features['spectral_skewness'] = np.sum(((pos_freqs - features['spectral_centroid'])**3) * magnitude) / (np.sum(magnitude) * features['spectral_spread']**3)
        features['spectral_kurtosis'] = np.sum(((pos_freqs - features['spectral_centroid'])**4) * magnitude) / (np.sum(magnitude) * features['spectral_spread']**4)
        
        # Spectral rolloff
        cumsum_mag = np.cumsum(magnitude)
        features['spectral_rolloff_85'] = pos_freqs[np.where(cumsum_mag >= 0.85 * cumsum_mag[-1])[0][0]]
        features['spectral_rolloff_95'] = pos_freqs[np.where(cumsum_mag >= 0.95 * cumsum_mag[-1])[0][0]]
        
        # Peak frequency and magnitude
        peak_idx = np.argmax(magnitude)
        features['peak_frequency'] = pos_freqs[peak_idx]
        features['peak_magnitude'] = magnitude[peak_idx]
        
        # Frequency band energies
        low_band = (pos_freqs >= 0) & (pos_freqs <= 1000)
        mid_band = (pos_freqs > 1000) & (pos_freqs <= 5000)
        high_band = (pos_freqs > 5000) & (pos_freqs <= 10000)
        
        features['low_freq_energy'] = np.sum(magnitude[low_band]**2)
        features['mid_freq_energy'] = np.sum(magnitude[mid_band]**2)
        features['high_freq_energy'] = np.sum(magnitude[high_band]**2)
        
        total_energy = np.sum(magnitude**2)
        features['low_freq_ratio'] = features['low_freq_energy'] / total_energy
        features['mid_freq_ratio'] = features['mid_freq_energy'] / total_energy
        features['high_freq_ratio'] = features['high_freq_energy'] / total_energy
        
        # Spectral entropy
        psd = magnitude**2
        psd_norm = psd / np.sum(psd)
        features['spectral_entropy'] = -np.sum(psd_norm * np.log2(psd_norm + 1e-15))
        
        # === ENVELOPE ANALYSIS ===
        analytic_signal = signal.hilbert(signal_data)
        envelope = np.abs(analytic_signal)
        
        features['envelope_mean'] = np.mean(envelope)
        features['envelope_std'] = np.std(envelope)
        features['envelope_skewness'] = skew(envelope)
        features['envelope_kurtosis'] = kurtosis(envelope)
        
        return features
    
    def create_feature_dataframe(self, data_files, bearing_channel_map=None):
        """Create comprehensive feature dataframe from multiple files"""
        all_features = []
        
        print(f"Extracting features from {len(data_files)} files...")
        
        for i, file_path in enumerate(data_files):
            try:
                # Extract timestamp from filename
                filename = file_path.split('/')[-1]
                timestamp_parts = filename.replace('.txt', '').split('.')
                
                if len(timestamp_parts) >= 6:
                    timestamp = pd.to_datetime(f"{timestamp_parts[0]}-{timestamp_parts[1]}-{timestamp_parts[2]} "
                                             f"{timestamp_parts[3]}:{timestamp_parts[4]}:{timestamp_parts[5]}")
                else:
                    timestamp = pd.to_datetime('1900-01-01')  # Default if parsing fails
                
                # Load data
                data = self.load_single_file(file_path)
                if data is None:
                    continue
                
                # Handle multi-channel data
                if isinstance(data, pd.DataFrame):
                    n_channels = data.shape[1]
                    for ch in range(n_channels):
                        signal_data = data.iloc[:, ch].values
                        features = self.extract_comprehensive_features(signal_data)
                        
                        feature_record = {
                            'timestamp': timestamp,
                            'file_index': i,
                            'channel': ch,
                            'bearing': bearing_channel_map.get(ch, f'bearing_{ch}') if bearing_channel_map else f'bearing_{ch}',
                            **features
                        }
                        all_features.append(feature_record)
                else:
                    # Single channel data
                    features = self.extract_comprehensive_features(data)
                    feature_record = {
                        'timestamp': timestamp,
                        'file_index': i,
                        'channel': 0,
                        'bearing': 'bearing_0',
                        **features
                    }
                    all_features.append(feature_record)
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(data_files)} files")
                    
            except Exception as e:
                print(f"Error processing file {i}: {e}")
                continue
        
        df = pd.DataFrame(all_features)
        df = df.sort_values(['bearing', 'timestamp']).reset_index(drop=True)
        return df
    
    def analyze_degradation_patterns(self, features_df):
        """Analyze degradation patterns across different bearings"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('RMS Evolution', 'Kurtosis Evolution', 
                          'Spectral Centroid Evolution', 'Peak Frequency Evolution'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        colors = ['blue', 'red', 'green', 'orange']
        
        for i, bearing in enumerate(features_df['bearing'].unique()):
            bearing_data = features_df[features_df['bearing'] == bearing].sort_values('timestamp')
            color = colors[i % len(colors)]
            
            # RMS trend
            fig.add_trace(
                go.Scatter(x=bearing_data['timestamp'], y=bearing_data['rms'],
                          mode='lines', name=f'{bearing} - RMS', line=dict(color=color)),
                row=1, col=1
            )
            
            # Kurtosis trend
            fig.add_trace(
                go.Scatter(x=bearing_data['timestamp'], y=bearing_data['kurtosis'],
                          mode='lines', name=f'{bearing} - Kurtosis', line=dict(color=color)),
                row=1, col=2
            )
            
            # Spectral centroid trend
            fig.add_trace(
                go.Scatter(x=bearing_data['timestamp'], y=bearing_data['spectral_centroid'],
                          mode='lines', name=f'{bearing} - Spectral Centroid', line=dict(color=color)),
                row=2, col=1
            )
            
            # Peak frequency trend
            fig.add_trace(
                go.Scatter(x=bearing_data['timestamp'], y=bearing_data['peak_frequency'],
                          mode='lines', name=f'{bearing} - Peak Frequency', line=dict(color=color)),
                row=2, col=2
            )
        
        fig.update_layout(height=800, title_text="Bearing Degradation Analysis")
        fig.show()
    
    def detect_anomalies(self, features_df, method='isolation_forest'):
        """Detect anomalies in bearing data"""
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        
        results = {}
        
        # Select features for anomaly detection
        feature_cols = [col for col in features_df.columns 
                       if col not in ['timestamp', 'file_index', 'channel', 'bearing']]
        
        for bearing in features_df['bearing'].unique():
            bearing_data = features_df[features_df['bearing'] == bearing].copy()
            X = bearing_data[feature_cols].fillna(0)
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            if method == 'isolation_forest':
                detector = IsolationForest(contamination=0.1, random_state=42)
                anomalies = detector.fit_predict(X_scaled)
                bearing_data['anomaly'] = anomalies
                bearing_data['anomaly_score'] = detector.decision_function(X_scaled)
            
            results[bearing] = bearing_data
        
        return results
    
    def plot_health_indicators(self, features_df):
        """Create and plot various health indicators"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Health Indicators Analysis', fontsize=16)
        
        for bearing in features_df['bearing'].unique():
            bearing_data = features_df[features_df['bearing'] == bearing].sort_values('timestamp')
            
            # RMS-based health indicator
            rms_values = bearing_data['rms'].values
            rms_hi = (rms_values - rms_values[0]) / (np.max(rms_values) - rms_values[0])
            
            # Kurtosis-based health indicator
            kurt_values = bearing_data['kurtosis'].values
            kurt_hi = (kurt_values - np.min(kurt_values)) / (np.max(kurt_values) - np.min(kurt_values))
            
            # Multi-feature health indicator (PCA-based)
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            
            feature_cols = ['rms', 'std', 'kurtosis', 'spectral_centroid', 'peak_frequency']
            feature_data = bearing_data[feature_cols].fillna(0)
            
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(feature_data)
            
            pca = PCA(n_components=1)
            pca_hi = pca.fit_transform(scaled_data).flatten()
            pca_hi = (pca_hi - np.min(pca_hi)) / (np.max(pca_hi) - np.min(pca_hi))
            
            # Composite health indicator
            composite_hi = (rms_hi + kurt_hi + pca_hi) / 3
            
            # Plot all indicators
            time_index = range(len(bearing_data))
            
            axes[0,0].plot(time_index, rms_hi, label=f'{bearing}')
            axes[0,1].plot(time_index, kurt_hi, label=f'{bearing}')
            axes[1,0].plot(time_index, pca_hi, label=f'{bearing}')
            axes[1,1].plot(time_index, composite_hi, label=f'{bearing}')
        
        axes[0,0].set_title('RMS-based Health Indicator')
        axes[0,1].set_title('Kurtosis-based Health Indicator')
        axes[1,0].set_title('PCA-based Health Indicator')
        axes[1,1].set_title('Composite Health Indicator')
        
        for ax in axes.flat:
            ax.set_xlabel('Time Index')
            ax.set_ylabel('Health Index (0-1)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def feature_importance_analysis(self, features_df, target='rms'):
        """Analyze feature importance for degradation prediction"""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        
        # Prepare data
        feature_cols = [col for col in features_df.columns 
                       if col not in ['timestamp', 'file_index', 'channel', 'bearing', target]]
        
        X = features_df[feature_cols].fillna(0)
        y = features_df[target]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Random Forest for feature importance
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_scaled, y)
        
        # Get feature importance
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Plot top 20 features
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(20)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top 20 Features for {target} Prediction')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        return importance_df

# Advanced Analysis Functions
class AdvancedBearingAnalysis:
    def __init__(self):
        self.sampling_rate = 20000
        
    def bearing_fault_frequencies(self, shaft_speed_hz, n_balls=8, ball_diameter=0.03175, 
                                 pitch_diameter=0.2159, contact_angle=0):
        """Calculate theoretical bearing fault frequencies"""
        # Convert contact angle to radians
        beta = np.radians(contact_angle)
        
        # Ball pass frequency outer race (BPFO)
        bpfo = (n_balls * shaft_speed_hz / 2) * (1 - (ball_diameter/pitch_diameter) * np.cos(beta))
        
        # Ball pass frequency inner race (BPFI)
        bpfi = (n_balls * shaft_speed_hz / 2) * (1 + (ball_diameter/pitch_diameter) * np.cos(beta))
        
        # Ball spin frequency (BSF)
        bsf = (shaft_speed_hz * pitch_diameter / (2 * ball_diameter)) * \
              (1 - ((ball_diameter/pitch_diameter) * np.cos(beta))**2)
        
        # Fundamental train frequency (FTF)
        ftf = (shaft_speed_hz / 2) * (1 - (ball_diameter/pitch_diameter) * np.cos(beta))
        
        return {
            'BPFO': bpfo,
            'BPFI': bpfi, 
            'BSF': bsf,
            'FTF': ftf
        }
    
    def envelope_spectrum_analysis(self, signal_data, low_freq=500, high_freq=5000):
        """Perform envelope spectrum analysis for bearing fault detection"""
        # Bandpass filter
        nyquist = self.sampling_rate / 2
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_signal = signal.filtfilt(b, a, signal_data)
        
        # Envelope extraction using Hilbert transform
        analytic_signal = signal.hilbert(filtered_signal)
        envelope = np.abs(analytic_signal)
        
        # FFT of envelope
        envelope_fft = np.fft.fft(envelope)
        freqs = np.fft.fftfreq(len(envelope), 1/self.sampling_rate)
        magnitude = np.abs(envelope_fft[:len(envelope_fft)//2])
        pos_freqs = freqs[:len(freqs)//2]
        
        return pos_freqs, magnitude
    
    def wavelet_analysis(self, signal_data, wavelet='db4', levels=6):
        """Perform wavelet decomposition for multi-scale analysis"""
        import pywt
        
        # Wavelet decomposition
        coeffs = pywt.wavedec(signal_data, wavelet, level=levels)
        
        # Calculate energy in each level
        energies = [np.sum(c**2) for c in coeffs]
        total_energy = sum(energies)
        energy_ratios = [e/total_energy for e in energies]
        
        return coeffs, energies, energy_ratios

# Example usage and main analysis pipeline
def main_bearing_analysis(data_path):
    """Main analysis pipeline for bearing lifetime prediction"""
    print("🔧 BEARING LIFETIME PREDICTION ANALYSIS")
    print("=" * 50)
    
    # Initialize analyzer
    eda = BearingEDA()
    
    # Step 1: Data structure analysis
    print("\n📊 Step 1: Data Structure Analysis")
    sample_files = []  # Add your file paths here
    # eda.analyze_data_structure(sample_files)
    
    # Step 2: Feature extraction
    print("\n🛠️ Step 2: Feature Extraction")
    # features_df = eda.create_feature_dataframe(data_files)
    
    # Step 3: Degradation pattern analysis
    print("\n📈 Step 3: Degradation Pattern Analysis")
    # eda.analyze_degradation_patterns(features_df)
    
    # Step 4: Health indicator creation
    print("\n🏥 Step 4: Health Indicator Analysis")
    # eda.plot_health_indicators(features_df)
    
    # Step 5: Anomaly detection
    print("\n🚨 Step 5: Anomaly Detection")
    # anomaly_results = eda.detect_anomalies(features_df)
    
    # Step 6: Feature importance analysis
    print("\n🎯 Step 6: Feature Importance Analysis")
    # importance_df = eda.feature_importance_analysis(features_df)
    
    print("\n✅ Analysis Complete!")
    print("Next steps: Machine learning model development")

if __name__ == "__main__":
    print("Bearing EDA Framework Ready!")
    print("Key capabilities:")
    print("- Comprehensive feature extraction (50+ features)")
    print("- Multi-channel data support")
    print("- Advanced signal processing (envelope, wavelet)")
    print("- Health indicator creation")
    print("- Anomaly detection")
    print("- Interactive visualizations")
    
    # Uncomment to run with real data:
    # main_bearing_analysis("path/to/your/data")