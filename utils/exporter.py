import csv
import os

class Exporter:
    """
    Utility class for exporting metrology results and spectral data to external formats.
    """

    @staticmethod
    def save_results(filepath, data_dict):
        """
        Exports measurement summaries and Power Spectral Density (PSD) data to a CSV file.

        Args:
            filepath (str): Destination file path.
            data_dict (dict): Dictionary containing 'summary' (metrics) and 'psd_data' (spectral values).

        Returns:
            tuple: (success_status, message)
        """
        try:
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Write Report Header
                writer.writerow(["=== SEM Metrology Report ==="])
                writer.writerow([])
                
                # Write Summary Metrics (CD, LER, etc.)
                writer.writerow(["[Summary Metrics]"])
                summary = data_dict.get('summary', {})
                for key, value in summary.items():
                    writer.writerow([key, value])
                    
                writer.writerow([])
                
                # Write PSD Spectrum Data for post-processing/plotting
                psd_data = data_dict.get('psd_data')
                if psd_data:
                    freqs, psd_val, fit_val = psd_data
                    writer.writerow(["[PSD Spectrum Data]"])
                    
                    # Define column headers
                    header = ["Frequency (1/nm)", "Measured PSD (nm^3)"]
                    if fit_val is not None:
                        header.append("Fitted Model (nm^3)")
                    writer.writerow(header)
                    
                    # Write spectral data rows
                    for i in range(len(freqs)):
                        row = [f"{freqs[i]:.6e}", f"{psd_val[i]:.6e}"]
                        if fit_val is not None:
                            row.append(f"{fit_val[i]:.6e}")
                        writer.writerow(row)
                        
            return True, "Export successful."
            
        except Exception as e:
            return False, f"Export failed: {str(e)}"