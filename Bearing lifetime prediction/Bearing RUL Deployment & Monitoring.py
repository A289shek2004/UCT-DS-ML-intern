"""
Bearing RUL Prediction - Deployment & Real-time Monitoring System
================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
from datetime import datetime, timedelta
import sqlite3
from pathlib import Path
import logging
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bearing_monitor.log'),
        logging.StreamHandler()
    ]
)

class BearingRULDeployment:
    """Production deployment system for bearing RUL prediction"""
    
    def __init__(self, model_path: str, scaler_path: str, config_path: str):
        self.model = None
        self.scaler = None
        self.config = None
        self.db_path = "bearing_monitoring.db"
        self.logger = logging.getLogger(__name__)
        
        # Load model artifacts
        self.load_model_artifacts(model_path, scaler_path, config_path)
        
        # Initialize database
        self.init_database()
    
    def load_model_artifacts(self, model_path: str, scaler_path: str, config_path: str):
        """Load trained model, scaler, and configuration"""
        try:
            # Load model
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            # Load scaler
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Load configuration
            with open(config_path, 'r') as f:
                self.config = json.load(f)
            
            self.logger.info("Model artifacts loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Error loading model artifacts: {e}")
            raise
    
    def init_database(self):
        """Initialize SQLite database for storing predictions and alerts"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create tables
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    bearing_id TEXT,
                    predicted_rul REAL,
                    health_status TEXT,
                    confidence REAL,
                    features TEXT
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    bearing_id TEXT,
                    alert_type TEXT,
                    message TEXT,
                    predicted_rul REAL,
                    threshold REAL,
                    acknowledged BOOLEAN DEFAULT FALSE
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS maintenance_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    bearing_id TEXT,
                    maintenance_type TEXT,
                    description TEXT,
                    technician TEXT,
                    cost REAL
                )
            ''')
            
            conn.commit()
            conn.close()
            self.logger.info("Database initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error initializing database: {e}")
            raise
    
    def extract_features_from_signal(self, signal_data: np.ndarray, sampling_rate: int = 20000) -> Dict:
        """Extract features from raw vibration signal"""
        features = {}
        
        # Time domain features
        features['mean'] = float(np.mean(signal_data))
        features['std'] = float(np.std(signal_data))
        features['rms'] = float(np.sqrt(np.mean(signal_data**2)))
        features['peak_to_peak'] = float(np.ptp(signal_data))
        features['skewness'] = float(self._calculate_skewness(signal_data))
        features['kurtosis'] = float(self._calculate_kurtosis(signal_data))
        features['crest_factor'] = float(np.max(np.abs(signal_data)) / features['rms'])
        
        # Frequency domain features
        fft_vals = np.fft.fft(signal_data)
        freqs = np.fft.fftfreq(len(signal_data), 1/sampling_rate)
        magnitude = np.abs(fft_vals[:len(fft_vals)//2])
        pos_freqs = freqs[:len(freqs)//2]
        
        features['spectral_centroid'] = float(np.sum(pos_freqs * magnitude) / np.sum(magnitude))
        features['peak_frequency'] = float(pos_freqs[np.argmax(magnitude)])
        features['spectral_energy'] = float(np.sum(magnitude**2))
        
        # Band energy ratios
        low_band = (pos_freqs <= 1000)
        mid_band = (pos_freqs > 1000) & (pos_freqs <= 5000)
        high_band = (pos_freqs > 5000)
        
        total_energy = np.sum(magnitude**2)
        features['low_freq_ratio'] = float(np.sum(magnitude[low_band]**2) / total_energy)
        features['mid_freq_ratio'] = float(np.sum(magnitude[mid_band]**2) / total_energy)
        features['high_freq_ratio'] = float(np.sum(magnitude[high_band]**2) / total_energy)
        
        return features
    
    def _calculate_skewness(self, data):
        """Calculate skewness"""
        n = len(data)
        mean = np.mean(data)
        std = np.std(data, ddof=0)
        skewness = np.sum(((data - mean) / std) ** 3) / n
        return skewness
    
    def _calculate_kurtosis(self, data):
        """Calculate kurtosis"""
        n = len(data)
        mean = np.mean(data)
        std = np.std(data, ddof=0)
        kurtosis = np.sum(((data - mean) / std) ** 4) / n - 3
        return kurtosis
    
    def predict_rul(self, signal_data: np.ndarray, bearing_id: str) -> Dict:
        """Predict RUL from vibration signal"""
        try:
            # Extract features
            features = self.extract_features_from_signal(signal_data)
            
            # Prepare feature vector (ensure correct order)
            feature_vector = []
            for feature_name in self.config['feature_names']:
                feature_vector.append(features.get(feature_name, 0.0))
            
            feature_vector = np.array(feature_vector).reshape(1, -1)
            
            # Scale features
            feature_vector_scaled = self.scaler.transform(feature_vector)
            
            # Predict RUL
            predicted_rul = float(self.model.predict(feature_vector_scaled)[0])
            
            # Calculate confidence (simplified approach)
            confidence = self._calculate_confidence(feature_vector_scaled, predicted_rul)
            
            # Determine health status
            health_status = self._determine_health_status(predicted_rul)
            
            # Create prediction result
            result = {
                'timestamp': datetime.now(),
                'bearing_id': bearing_id,
                'predicted_rul': predicted_rul,
                'health_status': health_status,
                'confidence': confidence,
                'features': features
            }
            
            # Store in database
            self._store_prediction(result)
            
            # Check for alerts
            self._check_and_create_alerts(result)
            
            self.logger.info(f"RUL prediction for {bearing_id}: {predicted_rul:.1f} ({health_status})")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in RUL prediction: {e}")
            raise
    
    def _calculate_confidence(self, feature_vector: np.ndarray, prediction: float) -> float:
        """Calculate prediction confidence (simplified approach)"""
        # This is a simplified confidence calculation
        # In practice, you might use prediction intervals or ensemble methods
        
        # Check if features are within training range
        feature_ranges = self.config.get('feature_ranges', {})
        in_range_count = 0
        total_features = len(feature_vector[0])
        
        for i, value in enumerate(feature_vector[0]):
            feature_name = self.config['feature_names'][i]
            if feature_name in feature_ranges:
                min_val, max_val = feature_ranges[feature_name]
                if min_val <= value <= max_val:
                    in_range_count += 1
        
        # Base confidence on feature coverage
        base_confidence = in_range_count / total_features
        
        # Adjust based on prediction value (lower confidence for extreme values)
        if prediction < 0 or prediction > 1000:
            base_confidence *= 0.7
        
        return min(max(base_confidence, 0.1), 0.95)  # Clamp between 0.1 and 0.95
    
    def _determine_health_status(self, predicted_rul: float) -> str:
        """Determine health status based on predicted RUL"""
        thresholds = self.config.get('health_thresholds', {
            'healthy': 100,
            'monitor': 50,
            'warning': 20,
            'critical': 5
        })
        
        if predicted_rul > thresholds['healthy']:
            return 'HEALTHY'
        elif predicted_rul > thresholds['monitor']:
            return 'MONITOR'
        elif predicted_rul > thresholds['warning']:
            return 'WARNING'
        elif predicted_rul > thresholds['critical']:
            return 'CRITICAL'
        else:
            return 'IMMEDIATE'
    
    def _store_prediction(self, result: Dict):
        """Store prediction in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO predictions 
                (timestamp, bearing_id, predicted_rul, health_status, confidence, features)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                result['timestamp'],
                result['bearing_id'],
                result['predicted_rul'],
                result['health_status'],
                result['confidence'],
                json.dumps(result['features'])
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error storing prediction: {e}")
    
    def _check_and_create_alerts(self, result: Dict):
        """Check conditions and create alerts if necessary"""
        predicted_rul = result['predicted_rul']
        bearing_id = result['bearing_id']
        health_status = result['health_status']
        
        alert_thresholds = self.config.get('alert_thresholds', {
            'WARNING': 30,
            'CRITICAL': 10,
            'IMMEDIATE': 2
        })
        
        # Check if alert should be triggered
        alert_triggered = False
        alert_message = ""
        threshold_used = 0
        
        if health_status == 'IMMEDIATE':
            alert_triggered = True
            alert_message = f"IMMEDIATE ACTION REQUIRED: Bearing {bearing_id} predicted to fail within {predicted_rul:.1f} time units"
            threshold_used = alert_thresholds['IMMEDIATE']
        elif health_status == 'CRITICAL':
            alert_triggered = True
            alert_message = f"CRITICAL: Bearing {bearing_id} requires urgent maintenance (RUL: {predicted_rul:.1f})"
            threshold_used = alert_thresholds['CRITICAL']
        elif health_status == 'WARNING':
            alert_triggered = True
            alert_message = f"WARNING: Bearing {bearing_id} showing signs of degradation (RUL: {predicted_rul:.1f})"
            threshold_used = alert_thresholds['WARNING']
        
        if alert_triggered:
            self._create_alert(bearing_id, health_status, alert_message, predicted_rul, threshold_used)
    
    def _create_alert(self, bearing_id: str, alert_type: str, message: str, 
                     predicted_rul: float, threshold: float):
        """Create alert in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO alerts 
                (timestamp, bearing_id, alert_type, message, predicted_rul, threshold)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                datetime.now(),
                bearing_id,
                alert_type,
                message,
                predicted_rul,
                threshold
            ))
            
            conn.commit()
            conn.close()
            
            self.logger.warning(f"ALERT CREATED: {message}")
            
        except Exception as e:
            self.logger.error(f"Error creating alert: {e}")
    
    def get_bearing_history(self, bearing_id: str, days: int = 30) -> pd.DataFrame:
        """Get prediction history for a bearing"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT * FROM predictions 
                WHERE bearing_id = ? AND timestamp > datetime('now', '-{} days')
                ORDER BY timestamp
            '''.format(days)
            
            df = pd.read_sql_query(query, conn, params=(bearing_id,))
            conn.close()
            
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error retrieving bearing history: {e}")
            return pd.DataFrame()
    
    def get_active_alerts(self) -> pd.DataFrame:
        """Get all unacknowledged alerts"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT * FROM alerts 
                WHERE acknowledged = FALSE
                ORDER BY timestamp DESC
            '''
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error retrieving alerts: {e}")
            return pd.DataFrame()
    
    def acknowledge_alert(self, alert_id: int):
        """Acknowledge an alert"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('UPDATE alerts SET acknowledged = TRUE WHERE id = ?', (alert_id,))
            conn.commit()
            conn.close()
            
            self.logger.info(f"Alert {alert_id} acknowledged")
            
        except Exception as e:
            self.logger.error(f"Error acknowledging alert: {e}")
    
    def record_maintenance(self, bearing_id: str, maintenance_type: str, 
                          description: str, technician: str, cost: float = 0.0):
        """Record maintenance activity"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO maintenance_records 
                (timestamp, bearing_id, maintenance_type, description, technician, cost)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                datetime.now(),
                bearing_id,
                maintenance_type,
                description,
                technician,
                cost
            ))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Maintenance recorded for {bearing_id}: {maintenance_type}")
            
        except Exception as e:
            self.logger.error(f"Error recording maintenance: {e}")

class BearingDashboard:
    """Dashboard for bearing monitoring system"""
    
    def __init__(self, deployment_system: BearingRULDeployment):
        self.deployment = deployment_system
    
    def create_bearing_status_plot(self, bearing_ids: List[str]) -> None:
        """Create current status plot for multiple bearings"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Bearing Health Dashboard', fontsize=16)
        
        # Get latest predictions for each bearing
        latest_predictions = []
        for bearing_id in bearing_ids:
            history = self.deployment.get_bearing_history(bearing_id, days=1)
            if not history.empty:
                latest = history.iloc[-1]
                latest_predictions.append({
                    'bearing_id': bearing_id,
                    'predicted_rul': latest['predicted_rul'],
                    'health_status': latest['health_status'],
                    'confidence': latest['confidence']
                })
        
        if not latest_predictions:
            print("No recent predictions found")
            return
        
        # Current RUL status
        bearing_names = [p['bearing_id'] for p in latest_predictions]
        rul_values = [p['predicted_rul'] for p in latest_predictions]
        confidence_values = [p['confidence'] for p in latest_predictions]
        
        colors = ['green' if rul > 100 else 'yellow' if rul > 50 else 'orange' if rul > 20 else 'red' 
                 for rul in rul_values]
        
        axes[0,0].bar(bearing_names, rul_values, color=colors)
        axes[0,0].set_title('Current RUL Status')
        axes[0,0].set_ylabel('Predicted RUL')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Confidence levels
        axes[0,1].bar(bearing_names, confidence_values, color='skyblue')
        axes[0,1].set_title('Prediction Confidence')
        axes[0,1].set_ylabel('Confidence')
        axes[0,1].set_ylim(0, 1)
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # Health status distribution
        status_counts = {}
        for p in latest_predictions:
            status = p['health_status']
            status_counts[status] = status_counts.get(status, 0) + 1
        
        axes[1,0].pie(status_counts.values(), labels=status_counts.keys(), autopct='%1.1f%%')
        axes[1,0].set_title('Health Status Distribution')
        
        # RUL trend for first bearing (if available)
        if bearing_ids:
            trend_data = self.deployment.get_bearing_history(bearing_ids[0], days=7)
            if not trend_data.empty:
                axes[1,1].plot(trend_data['timestamp'], trend_data['predicted_rul'])
                axes[1,1].set_title(f'RUL Trend - {bearing_ids[0]} (7 days)')
                axes[1,1].set_xlabel('Time')
                axes[1,1].set_ylabel('Predicted RUL')
                axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def create_alert_summary(self) -> None:
        """Create alert summary visualization"""
        alerts_df = self.deployment.get_active_alerts()
        
        if alerts_df.empty:
            print("✅ No active alerts")
            return
        
        print(f"🚨 {len(alerts_df)} Active Alerts:")
        print("-" * 60)
        
        for _, alert in alerts_df.iterrows():
            status_icon = {
                'WARNING': '⚠️',
                'CRITICAL': '🔥',
                'IMMEDIATE': '🚨'
            }.get(alert['alert_type'], '❓')
            
            print(f"{status_icon} {alert['alert_type']}: {alert['bearing_id']}")
            print(f"   Time: {alert['timestamp']}")
            print(f"   RUL: {alert['predicted_rul']:.1f}")
            print(f"   Message: {alert['message']}")
            print()
    
    def generate_maintenance_report(self, bearing_id: str, days: int = 30) -> Dict:
        """Generate maintenance report for a bearing"""
        try:
            conn = sqlite3.connect(self.deployment.db_path)
            
            # Get prediction history
            pred_query = '''
                SELECT * FROM predictions 
                WHERE bearing_id = ? AND timestamp > datetime('now', '-{} days')
                ORDER BY timestamp
            '''.format(days)
            predictions_df = pd.read_sql_query(pred_query, conn, params=(bearing_id,))
            
            # Get maintenance records
            maint_query = '''
                SELECT * FROM maintenance_records 
                WHERE bearing_id = ? AND timestamp > datetime('now', '-{} days')
                ORDER BY timestamp
            '''.format(days)
            maintenance_df = pd.read_sql_query(maint_query, conn, params=(bearing_id,))
            
            # Get alerts
            alert_query = '''
                SELECT * FROM alerts 
                WHERE bearing_id = ? AND timestamp > datetime('now', '-{} days')
                ORDER BY timestamp
            '''.format(days)
            alerts_df = pd.read_sql_query(alert_query, conn, params=(bearing_id,))
            
            conn.close()
            
            # Calculate statistics
            report = {
                'bearing_id': bearing_id,
                'report_period': f'{days} days',
                'total_predictions': len(predictions_df),
                'total_alerts': len(alerts_df),
                'total_maintenance_activities': len(maintenance_df),
                'current_rul': None,
                'rul_trend': None,
                'maintenance_cost': 0.0,
                'health_summary': {},
                'recommendations': []
            }
            
            if not predictions_df.empty:
                predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
                
                # Current RUL
                report['current_rul'] = float(predictions_df.iloc[-1]['predicted_rul'])
                
                # RUL trend
                if len(predictions_df) > 1:
                    recent_rul = predictions_df['predicted_rul'].tail(10).values
                    trend_slope = np.polyfit(range(len(recent_rul)), recent_rul, 1)[0]
                    if trend_slope < -2:
                        report['rul_trend'] = 'Rapidly Declining'
                    elif trend_slope < -0.5:
                        report['rul_trend'] = 'Slowly Declining'
                    elif trend_slope > 0.5:
                        report['rul_trend'] = 'Improving'
                    else:
                        report['rul_trend'] = 'Stable'
                
                # Health status distribution
                health_counts = predictions_df['health_status'].value_counts().to_dict()
                report['health_summary'] = health_counts
            
            if not maintenance_df.empty:
                report['maintenance_cost'] = float(maintenance_df['cost'].sum())
            
            # Generate recommendations
            if report['current_rul'] and report['current_rul'] < 20:
                report['recommendations'].append("Schedule immediate maintenance inspection")
            
            if report['rul_trend'] == 'Rapidly Declining':
                report['recommendations'].append("Increase monitoring frequency")
                report['recommendations'].append("Prepare replacement parts")
            
            if len(alerts_df) > 5:
                report['recommendations'].append("Review alert thresholds - may be too sensitive")
            
            return report
            
        except Exception as e:
            self.deployment.logger.error(f"Error generating maintenance report: {e}")
            return {}
    
    def plot_maintenance_report(self, report: Dict) -> None:
        """Plot maintenance report visualization"""
        if not report:
            print("No report data available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f"Maintenance Report - {report['bearing_id']}", fontsize=16)
        
        # Health status distribution
        if report['health_summary']:
            axes[0,0].pie(report['health_summary'].values(), 
                         labels=report['health_summary'].keys(), 
                         autopct='%1.1f%%')
            axes[0,0].set_title('Health Status Distribution')
        
        # Current status indicator
        current_rul = report.get('current_rul', 0)
        status_color = 'green' if current_rul > 100 else 'yellow' if current_rul > 50 else 'orange' if current_rul > 20 else 'red'
        
        axes[0,1].bar(['Current RUL'], [current_rul], color=status_color)
        axes[0,1].set_title('Current RUL Status')
        axes[0,1].set_ylabel('Predicted RUL')
        
        # Summary metrics
        metrics = [
            report['total_predictions'],
            report['total_alerts'],
            report['total_maintenance_activities']
        ]
        metric_labels = ['Predictions', 'Alerts', 'Maintenance\nActivities']
        
        axes[1,0].bar(metric_labels, metrics, color=['blue', 'orange', 'green'])
        axes[1,0].set_title(f'Activity Summary ({report["report_period"]})')
        axes[1,0].set_ylabel('Count')
        
        # Recommendations text
        recommendations_text = '\n'.join([f"• {rec}" for rec in report['recommendations']])
        if not recommendations_text:
            recommendations_text = "• No specific recommendations at this time"
        
        axes[1,1].text(0.1, 0.5, f"Recommendations:\n\n{recommendations_text}", 
                      transform=axes[1,1].transAxes, fontsize=10,
                      verticalalignment='center', wrap=True)
        axes[1,1].set_title('Recommendations')
        axes[1,1].axis('off')
        
        plt.tight_layout()
        plt.show()

class BearingMonitoringAPI:
    """REST API interface for bearing monitoring system"""
    
    def __init__(self, deployment_system: BearingRULDeployment):
        self.deployment = deployment_system
    
    def process_vibration_data_endpoint(self, data: Dict) -> Dict:
        """API endpoint for processing vibration data"""
        try:
            bearing_id = data.get('bearing_id')
            signal_data = np.array(data.get('signal_data', []))
            
            if not bearing_id or len(signal_data) == 0:
                return {
                    'status': 'error',
                    'message': 'Missing bearing_id or signal_data'
                }
            
            # Process the signal
            result = self.deployment.predict_rul(signal_data, bearing_id)
            
            return {
                'status': 'success',
                'data': {
                    'bearing_id': result['bearing_id'],
                    'predicted_rul': result['predicted_rul'],
                    'health_status': result['health_status'],
                    'confidence': result['confidence'],
                    'timestamp': result['timestamp'].isoformat()
                }
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def get_bearing_status_endpoint(self, bearing_id: str) -> Dict:
        """API endpoint to get bearing status"""
        try:
            history = self.deployment.get_bearing_history(bearing_id, days=1)
            
            if history.empty:
                return {
                    'status': 'error',
                    'message': f'No recent data for bearing {bearing_id}'
                }
            
            latest = history.iloc[-1]
            
            return {
                'status': 'success',
                'data': {
                    'bearing_id': bearing_id,
                    'predicted_rul': float(latest['predicted_rul']),
                    'health_status': latest['health_status'],
                    'confidence': float(latest['confidence']),
                    'last_update': latest['timestamp']
                }
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def get_alerts_endpoint(self) -> Dict:
        """API endpoint to get active alerts"""
        try:
            alerts_df = self.deployment.get_active_alerts()
            
            alerts_list = []
            for _, alert in alerts_df.iterrows():
                alerts_list.append({
                    'id': int(alert['id']),
                    'bearing_id': alert['bearing_id'],
                    'alert_type': alert['alert_type'],
                    'message': alert['message'],
                    'predicted_rul': float(alert['predicted_rul']),
                    'timestamp': alert['timestamp']
                })
            
            return {
                'status': 'success',
                'data': {
                    'total_alerts': len(alerts_list),
                    'alerts': alerts_list
                }
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }

def create_deployment_package():
    """Create deployment package with all necessary files"""
    deployment_config = {
        "feature_names": [
            "mean", "std", "rms", "peak_to_peak", "skewness", "kurtosis",
            "crest_factor", "spectral_centroid", "peak_frequency", 
            "spectral_energy", "low_freq_ratio", "mid_freq_ratio", "high_freq_ratio"
        ],
        "health_thresholds": {
            "healthy": 100,
            "monitor": 50,
            "warning": 20,
            "critical": 5
        },
        "alert_thresholds": {
            "WARNING": 30,
            "CRITICAL": 10,
            "IMMEDIATE": 2
        },
        "feature_ranges": {
            # These would be populated from training data
            "rms": [0.01, 2.0],
            "std": [0.01, 1.5],
            "kurtosis": [1.5, 10.0],
            "spectral_centroid": [100, 5000]
        },
        "monitoring_interval": 600,  # seconds
        "model_version": "1.0.0",
        "deployment_date": datetime.now().isoformat()
    }
    
    # Save configuration
    with open('deployment_config.json', 'w') as f:
        json.dump(deployment_config, f, indent=2)
    
    print("✅ Deployment package created!")
    print("Files generated:")
    print("- deployment_config.json")
    print("- bearing_monitor.log (will be created on first run)")
    print("- bearing_monitoring.db (will be created on first run)")

# Example usage and testing
def demo_deployment_system():
    """Demonstrate the deployment system"""
    print("🚀 BEARING RUL PREDICTION DEPLOYMENT DEMO")
    print("=" * 50)
    
    # Create configuration
    create_deployment_package()
    
    print("\n📦 Deployment Package Components:")
    print("1. Model artifacts (model.pkl, scaler.pkl)")
    print("2. Configuration file (deployment_config.json)")
    print("3. Database schema (SQLite)")
    print("4. API endpoints")
    print("5. Monitoring dashboard")
    print("6. Alerting system")
    
    print("\n🔧 Key Features:")
    print("- Real-time RUL prediction")
    print("- Automated alert generation")
    print("- Historical data storage")
    print("- Maintenance record tracking")
    print("- REST API interface")
    print("- Interactive dashboard")
    print("- Configurable thresholds")
    
    print("\n📊 Monitoring Capabilities:")
    print("- Current bearing health status")
    print("- RUL trend analysis")
    print("- Prediction confidence tracking")
    print("- Alert management")
    print("- Maintenance reporting")
    
    print("\n🏭 Production Deployment Steps:")
    print("1. Train and save ML model")
    print("2. Configure thresholds and parameters")
    print("3. Deploy monitoring system")
    print("4. Set up data ingestion pipeline")
    print("5. Configure alerting (email, SMS, etc.)")
    print("6. Train maintenance staff")
    print("7. Monitor and optimize")
    
    return True

if __name__ == "__main__":
    demo_deployment_system()
    
    # Example of how to use the system:
    # deployment = BearingRULDeployment(
    #     model_path='trained_model.pkl',
    #     scaler_path='feature_scaler.pkl', 
    #     config_path='deployment_config.json'
    # )
    # 
    # dashboard = BearingDashboard(deployment)
    # api = BearingMonitoringAPI(deployment)
    # 
    # # Process new vibration data
    # signal_data = np.random.randn(20480)  # Example signal
    # result = deployment.predict_rul(signal_data, 'bearing_001')
    # 
    # # View dashboard
    # dashboard.create_bearing_status_plot(['bearing_001', 'bearing_002'])
    # dashboard.create_alert_summary()
    # 
    # # Generate maintenance report
    # report = dashboard.generate_maintenance_report('bearing_001')
    # dashboard.plot_maintenance_report(report)