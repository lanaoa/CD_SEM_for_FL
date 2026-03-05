import csv
import os

class Exporter:
    @staticmethod
    def save_results(filepath, data_dict):
        """
        导出测量结果到 CSV
        :param filepath: 保存路径
        :param data_dict: 包含 'summary' (dict) 和 'psd' (tuple) 的数据包
        """
        try:
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # 1. 写入头部信息 (Summary)
                writer.writerow(["=== SMILE-Python Metrology Report ==="])
                writer.writerow([])
                writer.writerow(["[Summary Metrics]"])
                
                summary = data_dict.get('summary', {})
                for key, value in summary.items():
                    writer.writerow([key, value])
                    
                writer.writerow([])
                
                # 2. 写入 PSD 频谱数据 (方便去 Origin 作图)
                psd_data = data_dict.get('psd_data')
                if psd_data:
                    freqs, psd_val, fit_val = psd_data
                    writer.writerow(["[PSD Spectrum Data]"])
                    # 表头
                    header = ["Frequency (1/nm)", "Measured PSD (nm^3)"]
                    if fit_val is not None:
                        header.append("Fitted Model (nm^3)")
                    writer.writerow(header)
                    
                    # 数据行
                    for i in range(len(freqs)):
                        row = [f"{freqs[i]:.6e}", f"{psd_val[i]:.6e}"]
                        if fit_val is not None:
                            row.append(f"{fit_val[i]:.6e}")
                        writer.writerow(row)
                        
            return True, "Export successful."
            
        except Exception as e:
            return False, f"Export failed: {str(e)}"