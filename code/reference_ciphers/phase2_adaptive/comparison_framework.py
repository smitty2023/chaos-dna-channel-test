"""
Baseline vs Adaptive Comparison Framework
==========================================

Comprehensive comparison between:
- Phase 1 Baseline (Uniform) Encryption
- Phase 2 Adaptive (Channel-Specific) Encryption

Statistical analysis to prove the improvement from adaptive approach.
"""

import numpy as np
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import json
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.dataset_loader import DatasetLoader
from utils.security_metrics import SecurityMetrics
from phase1_baseline.uniform_encryptor import UniformEncryptor

# Handle both module and standalone execution
try:
    from .adaptive_encryptor import ChannelAdaptiveEncryptorNoHash
except ImportError:
    from adaptive_encryptor import ChannelAdaptiveEncryptorNoHash


class BaselineAdaptiveComparison:
    """
    Compare baseline uniform encryption with adaptive channel-specific encryption.
    """

    def __init__(self, passphrase: str = "comparison_key_2024"):
        """
        Initialize comparison framework.

        Args:
            passphrase: Encryption key for both methods
        """
        self.baseline = UniformEncryptor(passphrase)
        self.adaptive = ChannelAdaptiveEncryptorNoHash(passphrase)
        self.loader = DatasetLoader()
        self.results = {}

    def compare_on_dataset(self, dataset_name: str, num_samples: int = 50,
                           image_size: int = 256) -> Dict:
        """
        Compare both methods on a single dataset.

        Args:
            dataset_name: Name of dataset
            num_samples: Number of images to test
            image_size: Image size

        Returns:
            Comparison results
        """
        print(f"\nComparing on {dataset_name.upper()}...")
        print("-" * 50)

        # Load synthetic dataset
        images = self.loader.create_synthetic_dataset(
            dataset_name, num_images=num_samples, size=image_size
        )

        baseline_metrics = []
        adaptive_metrics = []

        for img in tqdm(images, desc="  Processing"):
            # Baseline encryption
            baseline_enc = self.baseline.encrypt_image(img)
            baseline_met = self._compute_metrics(img, baseline_enc, "baseline")
            baseline_metrics.append(baseline_met)

            # Adaptive encryption
            adaptive_enc = self.adaptive.encrypt_image(img)
            adaptive_met = self._compute_metrics(img, adaptive_enc, "adaptive")
            adaptive_metrics.append(adaptive_met)

        # Aggregate results
        return {
            'dataset': dataset_name,
            'num_samples': num_samples,
            'baseline': self._aggregate_metrics(baseline_metrics),
            'adaptive': self._aggregate_metrics(adaptive_metrics),
            'improvement': self._compute_improvement(baseline_metrics, adaptive_metrics)
        }

    def _compute_metrics(self, original: np.ndarray, encrypted: np.ndarray,
                         method_name: str) -> Dict:
        """
        Compute security metrics for encrypted image.

        Args:
            original: Original image
            encrypted: Encrypted image
            method_name: Name of encryption method

        Returns:
            Metrics dictionary
        """
        # Per-channel entropy
        entropy_enc = SecurityMetrics.entropy_per_channel(encrypted)

        # Per-channel correlation
        corr_enc = SecurityMetrics.correlation_all_directions(encrypted)

        # Chi-square
        chi_enc = SecurityMetrics.chi_square_per_channel(encrypted)

        # NPCR/UACI
        if method_name == "baseline":
            diff_test = SecurityMetrics.differential_attack_test(self.baseline, original)
        else:
            diff_test = SecurityMetrics.differential_attack_test(self.adaptive, original)

        return {
            'entropy': entropy_enc,
            'correlation': corr_enc,
            'chi_square': chi_enc,
            'npcr': diff_test['NPCR'],
            'uaci': diff_test['UACI']
        }

    def _aggregate_metrics(self, metrics_list: List[Dict]) -> Dict:
        """Aggregate metrics from multiple images."""
        def mean_std(values):
            return {'mean': float(np.mean(values)), 'std': float(np.std(values))}

        # Entropy per channel
        entropy_r = [m['entropy']['R'] for m in metrics_list]
        entropy_g = [m['entropy']['G'] for m in metrics_list]
        entropy_b = [m['entropy']['B'] for m in metrics_list]
        entropy_avg = [m['entropy']['average'] for m in metrics_list]

        # Correlation
        corr_h = [m['correlation']['horizontal'] for m in metrics_list]
        corr_v = [m['correlation']['vertical'] for m in metrics_list]
        corr_d = [m['correlation']['diagonal'] for m in metrics_list]

        # Chi-square per channel
        chi_r = [m['chi_square']['R'] for m in metrics_list]
        chi_g = [m['chi_square']['G'] for m in metrics_list]
        chi_b = [m['chi_square']['B'] for m in metrics_list]

        # NPCR/UACI
        npcr = [m['npcr'] for m in metrics_list]
        uaci = [m['uaci'] for m in metrics_list]

        return {
            'entropy': {
                'R': mean_std(entropy_r),
                'G': mean_std(entropy_g),
                'B': mean_std(entropy_b),
                'average': mean_std(entropy_avg)
            },
            'correlation': {
                'horizontal': mean_std(corr_h),
                'vertical': mean_std(corr_v),
                'diagonal': mean_std(corr_d)
            },
            'chi_square': {
                'R': mean_std(chi_r),
                'G': mean_std(chi_g),
                'B': mean_std(chi_b)
            },
            'npcr': mean_std(npcr),
            'uaci': mean_std(uaci)
        }

    def _compute_improvement(self, baseline_metrics: List[Dict],
                              adaptive_metrics: List[Dict]) -> Dict:
        """
        Compute improvement percentages from adaptive vs baseline.

        Args:
            baseline_metrics: List of baseline metrics
            adaptive_metrics: List of adaptive metrics

        Returns:
            Improvement statistics
        """
        # Entropy improvement (higher is better)
        base_ent = [m['entropy']['average'] for m in baseline_metrics]
        adap_ent = [m['entropy']['average'] for m in adaptive_metrics]

        ent_improvement = []
        for b, a in zip(base_ent, adap_ent):
            if b > 0:
                imp = ((a - b) / b) * 100
                ent_improvement.append(imp)

        # Correlation improvement (lower absolute value is better)
        base_corr = [abs(m['correlation']['horizontal']) for m in baseline_metrics]
        adap_corr = [abs(m['correlation']['horizontal']) for m in adaptive_metrics]

        corr_improvement = []
        for b, a in zip(base_corr, adap_corr):
            if b > 1e-6:
                imp = ((b - a) / b) * 100  # Positive means improvement
                corr_improvement.append(imp)

        # NPCR improvement (higher is better, closer to 99.6%)
        base_npcr = [m['npcr'] for m in baseline_metrics]
        adap_npcr = [m['npcr'] for m in adaptive_metrics]

        npcr_improvement = []
        for b, a in zip(base_npcr, adap_npcr):
            if b > 0:
                imp = ((a - b) / b) * 100
                npcr_improvement.append(imp)

        # UACI improvement (higher is better, closer to 33.46%)
        base_uaci = [m['uaci'] for m in baseline_metrics]
        adap_uaci = [m['uaci'] for m in adaptive_metrics]

        uaci_improvement = []
        for b, a in zip(base_uaci, adap_uaci):
            if b > 0:
                imp = ((a - b) / b) * 100
                uaci_improvement.append(imp)

        return {
            'entropy_improvement_%': {
                'mean': float(np.mean(ent_improvement)) if ent_improvement else 0,
                'std': float(np.std(ent_improvement)) if ent_improvement else 0
            },
            'correlation_improvement_%': {
                'mean': float(np.mean(corr_improvement)) if corr_improvement else 0,
                'std': float(np.std(corr_improvement)) if corr_improvement else 0
            },
            'npcr_improvement_%': {
                'mean': float(np.mean(npcr_improvement)) if npcr_improvement else 0,
                'std': float(np.std(npcr_improvement)) if npcr_improvement else 0
            },
            'uaci_improvement_%': {
                'mean': float(np.mean(uaci_improvement)) if uaci_improvement else 0,
                'std': float(np.std(uaci_improvement)) if uaci_improvement else 0
            }
        }

    def run_full_comparison(self, datasets: List[str] = None,
                            num_samples: int = 30) -> Dict:
        """
        Run comparison on multiple datasets.

        Args:
            datasets: List of dataset names (default: all 6)
            num_samples: Samples per dataset

        Returns:
            Full comparison results
        """
        if datasets is None:
            datasets = ['aptos2019', 'nih_xray', 'brats2021',
                       'isic2020', 'breakhis', 'covid_ct']

        print("\n" + "=" * 70)
        print("BASELINE VS ADAPTIVE COMPARISON")
        print("=" * 70)

        all_results = {}

        for dataset in datasets:
            try:
                results = self.compare_on_dataset(dataset, num_samples)
                all_results[dataset] = results
            except Exception as e:
                print(f"  Error on {dataset}: {e}")
                all_results[dataset] = {'error': str(e)}

        # Compute overall summary
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'num_samples_per_dataset': num_samples,
            'datasets': all_results,
            'summary': self._compute_summary(all_results)
        }

        return self.results

    def _compute_summary(self, all_results: Dict) -> Dict:
        """Compute overall comparison summary."""
        valid_results = [r for r in all_results.values() if 'error' not in r]

        if not valid_results:
            return {'error': 'No valid results'}

        # Aggregate baseline and adaptive metrics
        baseline_entropy = [r['baseline']['entropy']['average']['mean']
                          for r in valid_results]
        adaptive_entropy = [r['adaptive']['entropy']['average']['mean']
                          for r in valid_results]

        baseline_npcr = [r['baseline']['npcr']['mean'] for r in valid_results]
        adaptive_npcr = [r['adaptive']['npcr']['mean'] for r in valid_results]

        baseline_uaci = [r['baseline']['uaci']['mean'] for r in valid_results]
        adaptive_uaci = [r['adaptive']['uaci']['mean'] for r in valid_results]

        # Improvements
        ent_improvements = [r['improvement']['entropy_improvement_%']['mean']
                          for r in valid_results]
        npcr_improvements = [r['improvement']['npcr_improvement_%']['mean']
                           for r in valid_results]

        return {
            'datasets_compared': len(valid_results),
            'baseline_avg_entropy': float(np.mean(baseline_entropy)),
            'adaptive_avg_entropy': float(np.mean(adaptive_entropy)),
            'baseline_avg_npcr': float(np.mean(baseline_npcr)),
            'adaptive_avg_npcr': float(np.mean(adaptive_npcr)),
            'baseline_avg_uaci': float(np.mean(baseline_uaci)),
            'adaptive_avg_uaci': float(np.mean(adaptive_uaci)),
            'avg_entropy_improvement_%': float(np.mean(ent_improvements)),
            'avg_npcr_improvement_%': float(np.mean(npcr_improvements)),
            'conclusion': self._generate_conclusion(
                np.mean(baseline_entropy), np.mean(adaptive_entropy),
                np.mean(baseline_npcr), np.mean(adaptive_npcr)
            )
        }

    def _generate_conclusion(self, base_ent: float, adap_ent: float,
                             base_npcr: float, adap_npcr: float) -> str:
        """Generate comparison conclusion text."""
        conclusions = []

        if adap_ent > base_ent:
            conclusions.append(f"Adaptive shows {((adap_ent - base_ent) / base_ent * 100):.2f}% higher entropy")
        else:
            conclusions.append(f"Both methods achieve similar entropy levels")

        if adap_npcr > base_npcr:
            conclusions.append(f"Adaptive achieves {((adap_npcr - base_npcr) / base_npcr * 100):.2f}% higher NPCR")

        return "; ".join(conclusions) if conclusions else "Results comparable"

    def print_results(self):
        """Print formatted comparison results."""
        if not self.results:
            print("No results. Run run_full_comparison() first.")
            return

        print("\n" + "=" * 70)
        print("COMPARISON RESULTS")
        print("=" * 70)

        # Per-dataset comparison table
        print("\n--- PER-DATASET ENTROPY COMPARISON ---")
        print("\nDataset      | Baseline | Adaptive | Improvement")
        print("-" * 55)

        for dataset, results in self.results['datasets'].items():
            if 'error' in results:
                continue

            base_ent = results['baseline']['entropy']['average']['mean']
            adap_ent = results['adaptive']['entropy']['average']['mean']
            imp = results['improvement']['entropy_improvement_%']['mean']

            print(f"{dataset:12} | {base_ent:.4f}   | {adap_ent:.4f}   | {imp:+.2f}%")

        # NPCR comparison
        print("\n--- PER-DATASET NPCR COMPARISON ---")
        print("\nDataset      | Baseline(%) | Adaptive(%) | Improvement")
        print("-" * 58)

        for dataset, results in self.results['datasets'].items():
            if 'error' in results:
                continue

            base_npcr = results['baseline']['npcr']['mean']
            adap_npcr = results['adaptive']['npcr']['mean']
            imp = results['improvement']['npcr_improvement_%']['mean']

            print(f"{dataset:12} | {base_npcr:.4f}     | {adap_npcr:.4f}     | {imp:+.2f}%")

        # Summary
        print("\n--- OVERALL SUMMARY ---")
        summary = self.results['summary']
        print(f"\nDatasets compared: {summary['datasets_compared']}")
        print(f"\nMetric           | Baseline | Adaptive")
        print("-" * 45)
        print(f"Avg Entropy      | {summary['baseline_avg_entropy']:.4f}   | {summary['adaptive_avg_entropy']:.4f}")
        print(f"Avg NPCR (%)     | {summary['baseline_avg_npcr']:.4f}   | {summary['adaptive_avg_npcr']:.4f}")
        print(f"Avg UACI (%)     | {summary['baseline_avg_uaci']:.4f}   | {summary['adaptive_avg_uaci']:.4f}")

        print(f"\nOverall entropy improvement: {summary['avg_entropy_improvement_%']:.2f}%")
        print(f"Overall NPCR improvement: {summary['avg_npcr_improvement_%']:.2f}%")

        print(f"\nConclusion: {summary['conclusion']}")
        print("\n" + "=" * 70)

    def save_results(self, filepath: str):
        """Save results to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to: {filepath}")


def run_comparison():
    """Run baseline vs adaptive comparison."""
    print("Running Baseline vs Adaptive Comparison")
    print("=" * 70)

    comparison = BaselineAdaptiveComparison("research_key_2024")

    # Run on all datasets
    results = comparison.run_full_comparison(
        datasets=['aptos2019', 'nih_xray', 'brats2021',
                  'isic2020', 'breakhis', 'covid_ct'],
        num_samples=10  # Small for demo
    )

    # Print results
    comparison.print_results()

    # Save results
    output_path = Path(__file__).parent.parent / 'results' / 'baseline_vs_adaptive.json'
    output_path.parent.mkdir(exist_ok=True)
    comparison.save_results(str(output_path))

    print("\nComparison completed!")


if __name__ == "__main__":
    run_comparison()
