"""
Comparative Efficiency Matrix for OCR Engines
"""
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import time


class EfficiencyMatrix:
    """Generate comparative efficiency matrix for OCR engines"""
    
    def __init__(self):
        """Initialize the efficiency matrix generator"""
        self.results_history = []
    
    def add_result(self, image_name: str, ocr_results: Dict[str, Dict[str, any]], 
                   ground_truth: Optional[str] = None):
        """
        Add OCR result to history
        
        Args:
            image_name: Name/identifier of the image
            ocr_results: Dictionary with OCR results from OCREngineManager
            ground_truth: Optional ground truth text for accuracy calculation
        """
        result_entry = {
            'image': image_name,
            'ground_truth': ground_truth,
            'results': ocr_results
        }
        self.results_history.append(result_entry)
    
    def calculate_accuracy(self, predicted: str, ground_truth: str) -> float:
        """
        Calculate accuracy between predicted and ground truth text
        
        Args:
            predicted: Predicted text from OCR
            ground_truth: Ground truth text
            
        Returns:
            Accuracy score (0-1)
        """
        if not ground_truth:
            return None
        
        # Normalize strings (remove spaces, convert to uppercase)
        pred_normalized = ''.join(predicted.replace(' ', '').upper())
        gt_normalized = ''.join(ground_truth.replace(' ', '').upper())
        
        if not gt_normalized:
            return None
        
        # Character-level accuracy
        correct_chars = sum(1 for p, g in zip(pred_normalized, gt_normalized) if p == g)
        max_len = max(len(pred_normalized), len(gt_normalized))
        
        if max_len == 0:
            return 1.0
        
        accuracy = correct_chars / max_len
        
        # Also check exact match
        exact_match = 1.0 if pred_normalized == gt_normalized else 0.0
        
        # Combined accuracy (weighted: 70% character, 30% exact match)
        combined_accuracy = 0.7 * accuracy + 0.3 * exact_match
        
        return combined_accuracy
    
    def generate_matrix(self) -> pd.DataFrame:
        """
        Generate efficiency matrix DataFrame
        
        Returns:
            DataFrame with comparative metrics
        """
        data = []
        
        for entry in self.results_history:
            image_name = entry['image']
            ocr_results = entry['results']
            ground_truth = entry['ground_truth']
            
            for engine_name, engine_result in ocr_results.items():
                text = engine_result['text']
                time_taken = engine_result['time']
                accuracy = self.calculate_accuracy(text, ground_truth) if ground_truth else None
                
                data.append({
                    'Image': image_name,
                    'OCR Engine': engine_name,
                    'Extracted Text': text,
                    'Time (seconds)': round(time_taken, 4),
                    'Accuracy': round(accuracy, 4) if accuracy else None,
                    'Ground Truth': ground_truth
                })
        
        df = pd.DataFrame(data)
        return df
    
    def generate_summary_statistics(self) -> pd.DataFrame:
        """
        Generate summary statistics for each OCR engine
        
        Returns:
            DataFrame with summary statistics
        """
        if not self.results_history:
            return pd.DataFrame()
        
        summary_data = []
        engine_names = ['EasyOCR', 'Tesseract', 'Google Vision']
        
        for engine_name in engine_names:
            times = []
            accuracies = []
            
            for entry in self.results_history:
                if engine_name in entry['results']:
                    times.append(entry['results'][engine_name]['time'])
                    if entry['ground_truth']:
                        accuracy = self.calculate_accuracy(
                            entry['results'][engine_name]['text'],
                            entry['ground_truth']
                        )
                        if accuracy is not None:
                            accuracies.append(accuracy)
            
            summary_data.append({
                'OCR Engine': engine_name,
                'Avg Time (s)': round(sum(times) / len(times), 4) if times else None,
                'Min Time (s)': round(min(times), 4) if times else None,
                'Max Time (s)': round(max(times), 4) if times else None,
                'Avg Accuracy': round(sum(accuracies) / len(accuracies), 4) if accuracies else None,
                'Min Accuracy': round(min(accuracies), 4) if accuracies else None,
                'Max Accuracy': round(max(accuracies), 4) if accuracies else None,
                'Total Images': len(times)
            })
        
        return pd.DataFrame(summary_data)
    
    def plot_comparison(self, output_path: Optional[str] = None):
        """
        Create visualization plots for comparison
        
        Args:
            output_path: Optional path to save the plot
        """
        if not self.results_history:
            print("No results to plot")
            return
        
        summary_df = self.generate_summary_statistics()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Time comparison
        if summary_df['Avg Time (s)'].notna().any():
            axes[0].bar(summary_df['OCR Engine'], summary_df['Avg Time (s)'], 
                       color=['#FF6B6B', '#4ECDC4', '#95E1D3'])
            axes[0].set_title('Average Processing Time Comparison', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('OCR Engine', fontsize=12)
            axes[0].set_ylabel('Time (seconds)', fontsize=12)
            axes[0].grid(axis='y', alpha=0.3)
        
        # Accuracy comparison
        if summary_df['Avg Accuracy'].notna().any():
            axes[1].bar(summary_df['OCR Engine'], summary_df['Avg Accuracy'], 
                       color=['#FF6B6B', '#4ECDC4', '#95E1D3'])
            axes[1].set_title('Average Accuracy Comparison', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('OCR Engine', fontsize=12)
            axes[1].set_ylabel('Accuracy Score', fontsize=12)
            axes[1].set_ylim([0, 1])
            axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def print_comparison_table(self):
        """Print formatted comparison table"""
        df = self.generate_matrix()
        
        if df.empty:
            print("No results available")
            return
        
        print("\n" + "="*100)
        print("COMPARATIVE EFFICIENCY MATRIX")
        print("="*100)
        print(df.to_string(index=False))
        print("="*100)
        
        print("\n" + "="*100)
        print("SUMMARY STATISTICS")
        print("="*100)
        summary_df = self.generate_summary_statistics()
        print(summary_df.to_string(index=False))
        print("="*100 + "\n")
    
    def export_to_csv(self, filepath: str):
        """
        Export results to CSV file
        
        Args:
            filepath: Path to save CSV file
        """
        df = self.generate_matrix()
        df.to_csv(filepath, index=False)
        print(f"Results exported to {filepath}")

